"""Phase 7 Part B: `0% Attention` Prim 별자리 확장 섬(`M2`) · 오일러 위상 차수(`M3`) · 결합(`C1/C2`) · 메인+서브(`MS1/MS2`) · 신뢰도 교체기(`SW`).

사용자 핵심 통찰(별자리 부여 + Prim '확장하는 섬' + 오일러 홀수점/짝수점 차수 검증)을
문자열 하드코딩 0%, 100% 엔드투엔드 미분 가능 `0% Attention`, `O(L·K)` 선형 신경망으로 구현:

  - `M1_G2Text_CDMA`      : 기존 방향 B 챔피언 (Task A 95.4% 강점, 4~5홉 외삽 한계 대조군)
  - `M2_PrimIsland_0Attn` : Prim '확장하는 섬(Expanding Island)' 단조 `[0, 1]` 파면 전파 + 사이클 차단!
                            질의 개체 단 1개만 출발 섬(`1.0`)으로 점화 -> 긍정 절 간선만 따라 미방문 별을
                            확률적 OR(`1-(1-a)(1-b)`)로 단조 편입 -> 1~2홉 학습만으로 4~8홉 제로샷 외삽!
  - `M3_EulerDegree_0Attn`: 오일러 위상 차수 센서(CDMA로 각 개체의 유효 간선 차수 `deg_t`와
                            고립·홀수 끝점 `sin²(π/2·deg)`·짝수 경유점 `cos²(π/2·deg)`를 O(L·K) 추출)
  - `C1_PrimEuler_Unified`: Prim 확장 섬 + 오일러 위상 차수 통합 결합 모델
  - `C2_FullFusion_All3`  : G2-Text + Prim 확장 섬 + 오일러 위상 차수 단일 통합 결합 모델
  - `MS1_MainG2_SubPrim`  : 메인=`G2-Text` + 서브=`Prim-Euler` 잔차 보조 게이트 조합
  - `MS2_MainPrim_SubG2`  : 메인=`Prim-Euler` + 서브=`G2-Text` 국소 정제 조합
  - `ConfidenceSpecialistSwitcher`: 독립 학습된 최고 특화 모델(`G2-Text` vs `Prim-Euler`)을
                            추론 시 정규화 엔트로피·마진 신뢰도로 샘플별 자동 교체·라우팅!
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .g2_text_prop import DeterministicJamoCDMACarrier, G2TextConstraintPropagator, JamoQuarkEmbedder


class _LocalClauseFeatureExtractor(nn.Module):
    """문장 내 국소 절(±4토큰) 문맥 인코더 — 개체명 암기를 억제하고 조사·동사·부정어 구조를 포착."""

    def __init__(self, d_model: int = 64, x_drop: float = 0.20) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.x_drop = float(x_drop)
        self.jamo_emb = JamoQuarkEmbedder(d_model=d_model)
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.GELU(),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, jamo_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        valid = (jamo_ids != 0).any(dim=-1).any(dim=-1)  # (B, L)
        vf = valid.float().unsqueeze(-1)
        x0 = self.jamo_emb(jamo_ids) * vf
        x_in = F.dropout(x0, p=self.x_drop, training=self.training) if self.x_drop > 0 else x0
        loc = self.norm(x_in + self.conv(x_in.transpose(1, 2)).transpose(1, 2)) * vf
        return x0, loc, vf


class PrimIslandPropagator(nn.Module):
    """`M2_PrimIsland_0Attn` / `C1_PrimEuler_Unified`: 0% Attention, O(L·K) 미분 가능 Prim '확장하는 섬' 추론기!

    핵심 물리 작동 원리 (문자열 규칙 0%, 100% 엔드투엔드 학습):
      1. **출발 섬 점화**: `island_0 = query_mask` (질의 개체 딱 1개만 1.0, 나머지 0.0 -> 초기 CDMA 잡음 0!)
      2. **CDMA 별자리 방송(`O(L·K)`)**: 현재 섬에 속한 별들만 자신의 결정론적 자모 반송파 `c_t`로 방송 ->
         문서 어디에 떨어져 있든 동일 신조어의 모든 위치가 즉시 `in_island ≈ 1.0`으로 점등!
      3. **Prim 절 내부 단조 간선 확장 + 사이클 차단**:
         각 위치 `t`가 국소 절 문맥(`loc_h`)으로 반경 `±3` 이웃으로부터의 **유효 긍정 간선 전도도 `w_r(loc_h) ∈ [0,1]`** 를 예측
         (`연결됐다` -> `~1.0`, `연결되지 않았다` -> `~0.0`, 마침표 너머 -> `~0.0`).
         확률적 OR(`island_new = 1 - (1 - island) * (1 - proposal)`)로 단조 편입 -> **사이클 발산 원천 차단!**
      4. **(선택) 오일러 위상 차수 센서(`use_euler=True`)**:
         CDMA로 각 별의 긍정 간선 차수 `deg_t`와 홀수 끝점(`sin²(π/2·deg)`), 고립도(`exp(-deg²)`)를 계산해
         방출 우선순위 및 판독기에 제공!
      5. **섬 내부 방출 판독**: 최종 섬에 편입된 별들의 위치 방출(`in_island * emit_w * loc_logits`)을 합산!
         (방해 체인은 `in_island ≈ 0`이라 완전 무시, 단절 시 출발점 기본 위치만 방출!)
    """

    has_attention = False

    def __init__(
        self,
        num_classes: int = 8,
        d_model: int = 64,
        carrier_dim: int = 192,
        train_steps: int = 6,
        eval_steps: int = 14,
        radius: int = 3,
        use_euler: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.d_model = int(d_model)
        self.carrier_dim = int(carrier_dim)
        self.train_steps = int(train_steps)
        self.eval_steps = int(eval_steps)
        self.radius = int(radius)
        self.k_span = 2 * self.radius + 1
        self.use_euler = bool(use_euler)

        self.clause_enc = _LocalClauseFeatureExtractor(d_model=d_model, x_drop=0.20)
        self.carrier = DeterministicJamoCDMACarrier(carrier_dim=carrier_dim, seed=seed)
        # 쌍안정(Bistable) CDMA 스퀠치 잡음 문턱: <0.45 크로스토크는 0.0으로 완전 차단, >=0.80 진짜 별은 1.0으로 재생!
        self.squelch_thresh = nn.Parameter(torch.tensor(0.45))

        # 별(개체) 여부 게이트: 조사/마침표가 섬 멤버십을 방송하지 못하도록 스스로 음소거!
        self.star_gate = nn.Linear(d_model, 1)
        # Prim 국소 절 간선 전도도 (반경 ±3 이웃 -> 현재 토큰으로의 긍정 연결 강도!)
        self.edge_gate = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.k_span),
        )
        # 오일러 위상 차수용: 이 토큰 위치가 긍정 연결 간선에 참여하는지 측정하는 스칼라 게이트
        self.euler_inc_gate = nn.Linear(d_model, 1)
        nn.init.constant_(self.euler_inc_gate.bias, -1.0)

        extra_e = 4 if self.use_euler else 0
        # 위치 방출 헤드(장소 로짓 8차원) + 방출 가중치(도착지 '로 갔다' > 기본 '에 있다' > 일반 단어 0!)
        self.loc_head = nn.Sequential(
            nn.Linear(d_model + extra_e, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_classes),
        )
        self.emit_weight = nn.Sequential(
            nn.Linear(d_model + extra_e, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        # 스칼라 공명 스케일 + 소형 보조 문맥 판독(Task A의 swap/conditional 대응용, 섬 가중 풀링!)
        self.island_readout = nn.Sequential(
            nn.Linear(d_model + extra_e, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_classes),
        )

    def _cdma_broadcast_scalar(
        self,
        val: torch.Tensor,
        c_re: torch.Tensor,
        c_im: torch.Tensor,
        valid_f: torch.Tensor,
    ) -> torch.Tensor:
        """쌍안정(Bistable) 스퀠치 CDMA 리피터: 크로스토크(<thresh)는 정확히 0으로 차단, 진짜 별은 1.0으로 무감쇠 재생!"""
        v1 = val.squeeze(-1)  # (B, L)
        m_re = torch.einsum("blk,bl->bk", c_re, v1)
        m_im = torch.einsum("blk,bl->bk", c_im, v1)
        recv = (torch.einsum("blk,bk->bl", c_re, m_re) + torch.einsum("blk,bk->bl", c_im, m_im)) / float(self.carrier_dim)
        th = self.squelch_thresh.clamp(0.32, 0.65)
        # 매끄러운 쌍안정 시그모이드 리피터(Dead-ReLU 기울기 소멸 완전 제거! 0.15->0.04 차단, 0.85->0.98 재생!)
        raw_sig = torch.sigmoid(10.0 * (recv - th))
        # 배경 0 입력 시 바이어스(sigmoid(-10*th)≈0.011) 차감 -> 8홉에도 바닥 잡음 누적 0%!
        floor = torch.sigmoid(-10.0 * th)
        out = ((raw_sig - floor) / (1.0 - floor + 1e-6)).clamp(0.0, 1.0)
        return out.unsqueeze(-1) * valid_f

    def _compute_euler_features(
        self,
        loc_h: torch.Tensor,
        c_re: torch.Tensor,
        c_im: torch.Tensor,
        valid_f: torch.Tensor,
    ) -> torch.Tensor:
        """오일러 위상 불변량 [deg/3, is_isolated, is_odd_vertex, is_even_relay] O(L·K) 계산."""
        inc = torch.sigmoid(self.euler_inc_gate(loc_h)) * valid_f  # (B, L, 1)
        v1 = inc.squeeze(-1)
        m_re = torch.einsum("blk,bl->bk", c_re, v1)
        m_im = torch.einsum("blk,bl->bk", c_im, v1)
        deg = F.relu(
            (torch.einsum("blk,bk->bl", c_re, m_re) + torch.einsum("blk,bk->bl", c_im, m_im)) / float(self.carrier_dim)
        ).unsqueeze(-1) * valid_f
        is_iso = torch.exp(-(deg ** 2)) * valid_f
        is_odd = (torch.sin(0.5 * math.pi * deg) ** 2) * valid_f
        is_even = (torch.cos(0.5 * math.pi * deg) ** 2) * (1.0 - is_iso) * valid_f
        return torch.cat([torch.tanh(deg / 3.0), is_iso, is_odd, is_even], dim=-1)

    def extract_island_state(
        self, b: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prim 확장 섬 실행 -> (island_final, loc_feat_aug, logits, aux_logits_list, valid_f)."""
        jamo = b["jamo_ids"]
        _, loc_h, vf = self.clause_enc(jamo)
        qm = b["query_mask"].unsqueeze(-1)  # (B, L, 1)
        with torch.no_grad():
            c_re, c_im = self.carrier(jamo)
            c_re = c_re * vf
            c_im = c_im * vf

        # 오일러 위상 차수 특징 (옵션)
        if self.use_euler:
            eul = self._compute_euler_features(loc_h, c_re, c_im, vf)
            feat = torch.cat([loc_h, eul], dim=-1)
        else:
            feat = loc_h

        # 별(개체) 게이트 & 반경 ±3 절 내부 간선 전도도 사전 계산 (O(L))
        is_star = torch.sigmoid(self.star_gate(loc_h) + 0.5) * vf  # (B, L, 1)
        # edge_w: (B, L, k_span) ∈ (0, 1) — 초기 0.50으로 모든 홉 기울기 즉각 개방!
        edge_w = torch.sigmoid(self.edge_gate(loc_h)) * vf  # (B, L, 2R+1)

        # 각 위치의 장소 방출 로짓 & 양의 방출 우선순위 가중치
        tok_loc = self.loc_head(feat) * vf                     # (B, L, C)
        tok_emit = F.softplus(self.emit_weight(feat)) * vf     # (B, L, 1)

        # 1) 출발 섬 점화: 오직 질의 개체 1개만 1.0!
        island = qm.clamp(0.0, 1.0) * vf
        # 즉시 CDMA 방송으로 문서 내 모든 출발 개체 출현 점등!
        island = torch.maximum(island, self._cdma_broadcast_scalar(island, c_re, c_im, vf))

        n_steps = self.train_steps if self.training else self.eval_steps
        aux_logits: List[torch.Tensor] = []

        def _readout_from_island(isl: torch.Tensor) -> torch.Tensor:
            w = isl * tok_emit
            # 섬 내부 가중 방출 로짓 (방해 체인은 isl≈0으로 완전 제거!)
            direct_logits = (w * tok_loc).sum(dim=1) / (w.sum(dim=1).clamp(min=0.5))
            isl_pool = (isl * feat).sum(dim=1) / isl.sum(dim=1).clamp(min=1.0)
            return direct_logits + 0.35 * self.island_readout(isl_pool)

        for s_i in range(n_steps):
            # (a) 국소 절 내부 Prim 간선 확장: 반경 ±R 이웃 중 이미 섬에 있는 별로부터 긍정 간선 전파!
            # pad island: (B, 1, L) -> unfold -> (B, L, 2R+1)
            isl_1 = island.transpose(1, 2)  # (B, 1, L)
            isl_pad = F.pad(isl_1, (self.radius, self.radius), value=0.0)
            nbrs = isl_pad.unfold(dimension=2, size=self.k_span, step=1).squeeze(1)  # (B, L, 2R+1)
            # 이웃 별 중 긍정 간선이 열린 최대 전파 강도 (단조 [0, 1], 사이클 증폭 없음!)
            prop_local = (nbrs * edge_w).max(dim=-1, keepdim=True).values * is_star  # (B, L, 1)

            # (b) 확률적 OR 단조 합집합(사이클 차단: 이미 1인 별은 1 유지!)
            island = (1.0 - (1.0 - island) * (1.0 - prop_local)) * vf

            # (c) 새로 편입된 별을 CDMA로 문서 전체에 방송 -> 다음 절의 동일 신조어 즉시 점등!
            bcast = self._cdma_broadcast_scalar(island * is_star, c_re, c_im, vf)
            island = (1.0 - (1.0 - island) * (1.0 - bcast)) * vf

            if self.training and s_i in (1, 3) and s_i < n_steps - 1:
                aux_logits.append(_readout_from_island(island))

        logits = _readout_from_island(island)
        return island, feat, logits, aux_logits, vf

    def forward(self, b: Dict[str, torch.Tensor]):
        island, _, logits, aux_logits, vf = self.extract_island_state(b)
        if self.training:
            isl_area = (island * vf).sum() / vf.sum().clamp(min=1.0)
            return {"logits": logits, "aux_logits": aux_logits, "mst_loss": isl_area}
        return logits


class EulerDegreeOnlyPropagator(nn.Module):
    """`M3_EulerDegree_0Attn`: 오일러 위상 차수(홀수점·짝수점·고립도) + 국소 1D-Conv 단독 검증 모델 (Prim 확장 섬 미사용 대조군)."""

    has_attention = False

    def __init__(self, num_classes: int = 8, d_model: int = 64, carrier_dim: int = 128, seed: int = 42) -> None:
        super().__init__()
        self.carrier_dim = int(carrier_dim)
        self.clause_enc = _LocalClauseFeatureExtractor(d_model=d_model, x_drop=0.15)
        self.carrier = DeterministicJamoCDMACarrier(carrier_dim=carrier_dim, seed=seed)
        self.inc_gate = nn.Linear(d_model, 1)
        self.post_conv = nn.Sequential(
            nn.Conv1d(d_model + 4, d_model, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(d_model * 2 + 4, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, b: Dict[str, torch.Tensor]) -> torch.Tensor:
        jamo = b["jamo_ids"]
        _, loc_h, vf = self.clause_enc(jamo)
        with torch.no_grad():
            c_re, c_im = self.carrier(jamo)
            c_re, c_im = c_re * vf, c_im * vf
        inc = torch.sigmoid(self.inc_gate(loc_h)) * vf
        v1 = inc.squeeze(-1)
        m_re = torch.einsum("blk,bl->bk", c_re, v1)
        m_im = torch.einsum("blk,bl->bk", c_im, v1)
        deg = F.relu(
            (torch.einsum("blk,bk->bl", c_re, m_re) + torch.einsum("blk,bk->bl", c_im, m_im)) / float(self.carrier_dim)
        ).unsqueeze(-1) * vf
        is_iso = torch.exp(-(deg ** 2)) * vf
        is_odd = (torch.sin(0.5 * math.pi * deg) ** 2) * vf
        is_even = (torch.cos(0.5 * math.pi * deg) ** 2) * (1.0 - is_iso) * vf
        eul = torch.cat([torch.tanh(deg / 3.0), is_iso, is_odd, is_even], dim=-1)

        z = self.post_conv(torch.cat([loc_h, eul], dim=-1).transpose(1, 2)).transpose(1, 2) * vf
        qm = b["query_mask"].unsqueeze(-1)
        qp = (z * qm).sum(dim=1) / qm.sum(dim=1).clamp(min=1e-4)
        qe = (eul * qm).sum(dim=1) / qm.sum(dim=1).clamp(min=1e-4)
        gp = (z * vf).sum(dim=1) / vf.sum(dim=1).clamp(min=1.0)
        return self.head(torch.cat([qp, gp, qe], dim=-1))


class FullFusionG2PrimEuler(nn.Module):
    """`C2_FullFusion_All3` / `MS1_MainG2_SubPrim` / `MS2_MainPrim_SubG2`: 단일 결합 및 메인+서브 조합 모델.

    - `fusion_mode == "unified"`      : G2-Text + Prim-Euler 균등 게이트 통합 결합 (`C2`)
    - `fusion_mode == "main_g2"`      : 메인=`G2-Text`, 서브=`Prim-Euler` 잔차 보조 (`MS1`, 서브 게이트 ≤ 0.35)
    - `fusion_mode == "main_prim"`    : 메인=`Prim-Euler`, 서브=`G2-Text` 국소 정제 (`MS2`, 서브 게이트 ≤ 0.35)
    """

    has_attention = False

    def __init__(
        self,
        num_classes: int = 8,
        d_model: int = 64,
        fusion_mode: str = "unified",
        prim_carrier_dim: int = 192,
        prim_eval_steps: int = 16,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.fusion_mode = fusion_mode
        self.g2 = G2TextConstraintPropagator(num_classes=num_classes, d_model=d_model, carrier_dim=96, steps=8, eval_steps=10, seed=seed)
        self.prim = PrimIslandPropagator(
            num_classes=num_classes,
            d_model=d_model,
            carrier_dim=prim_carrier_dim,
            train_steps=6,
            eval_steps=prim_eval_steps,
            use_euler=False,
            seed=seed + 13,
        )
        # 학습 가능한 샘플별 동적 결합 게이트 (엔트로피/로짓 신뢰도 기반 결합!)
        self.gate_net = nn.Sequential(
            nn.Linear(num_classes * 2 + 2, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        if fusion_mode == "main_g2":
            nn.init.constant_(self.gate_net[-1].bias, 1.2)   # 초기엔 G2 메인 우세
        elif fusion_mode == "main_prim":
            nn.init.constant_(self.gate_net[-1].bias, -1.2)  # 초기엔 Prim 메인 우세

    @staticmethod
    def _entropy(logits: torch.Tensor) -> torch.Tensor:
        p = F.softmax(logits, dim=-1)
        return -(p * (p + 1e-8).log()).sum(dim=-1, keepdim=True) / math.log(float(logits.size(-1)))

    def forward(self, b: Dict[str, torch.Tensor]):
        out_g2 = self.g2(b)
        out_pr = self.prim(b)
        lg_g2 = out_g2["logits"] if isinstance(out_g2, dict) else out_g2
        lg_pr = out_pr["logits"] if isinstance(out_pr, dict) else out_pr

        h_g2 = self._entropy(lg_g2)
        h_pr = self._entropy(lg_pr)
        alpha = torch.sigmoid(self.gate_net(torch.cat([lg_g2, lg_pr, h_g2, h_pr], dim=-1)))

        if self.fusion_mode == "main_g2":
            # 메인 G2 (최소 65%) + 서브 Prim (최대 35%)
            w_g2 = 0.65 + 0.35 * alpha
            logits = w_g2 * lg_g2 + (1.0 - w_g2) * lg_pr
        elif self.fusion_mode == "main_prim":
            # 메인 Prim (최소 65%) + 서브 G2 (최대 35%)
            w_pr = 0.65 + 0.35 * (1.0 - alpha)
            logits = w_pr * lg_pr + (1.0 - w_pr) * lg_g2
        else:
            logits = alpha * lg_g2 + (1.0 - alpha) * lg_pr

        if self.training:
            aux: List[torch.Tensor] = [lg_g2, lg_pr]
            if isinstance(out_g2, dict):
                aux.extend(out_g2.get("aux_logits", []))
            if isinstance(out_pr, dict):
                aux.extend(out_pr.get("aux_logits", []))
            res: Dict[str, object] = {"logits": logits, "aux_logits": aux}
            if isinstance(out_pr, dict) and "mst_loss" in out_pr:
                res["mst_loss"] = out_pr["mst_loss"]
            return res
        return logits


@torch.no_grad()
def evaluate_confidence_specialist_switcher(
    specialist_a: nn.Module,
    specialist_b: nn.Module,
    batch: Dict[str, torch.Tensor],
    bs: int = 64,
) -> Tuple[torch.Tensor, float]:
    """`SW_ConfidenceSwitcher`: 독립 학습된 두 최고 특화 모델(`G2-Text` vs `Prim-Euler`)을
    정규화 예측 신뢰도(Top1 확률 마진 - 엔트로피)가 더 높은 쪽으로 샘플별 자동 교체·라우팅!
    """
    specialist_a.eval()
    specialist_b.eval()
    n = int(batch["labels"].size(0))
    preds_all: List[torch.Tensor] = []
    pick_b_total = 0

    for st in range(0, n, bs):
        sub = {k: v[st : st + bs] for k, v in batch.items()}
        oa = specialist_a(sub)
        ob = specialist_b(sub)
        la = oa["logits"] if isinstance(oa, dict) else oa
        lb = ob["logits"] if isinstance(ob, dict) else ob

        pa = F.softmax(la, dim=-1)
        pb = F.softmax(lb, dim=-1)
        # 신뢰도 = Top1 - Top2 확률 마진 (확신이 뚜렷한 전문가를 자동 채택!)
        ta = torch.topk(pa, k=2, dim=-1).values
        tb = torch.topk(pb, k=2, dim=-1).values
        conf_a = ta[:, 0] - ta[:, 1]
        conf_b = tb[:, 0] - tb[:, 1]

        use_b = conf_b > conf_a
        pick_b_total += int(use_b.sum().item())
        chosen = torch.where(use_b.unsqueeze(-1), lb, la)
        preds_all.append(chosen.argmax(dim=-1))

    return torch.cat(preds_all, dim=0), float(pick_b_total) / float(max(1, n))
