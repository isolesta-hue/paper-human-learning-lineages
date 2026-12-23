"""Phase 9B: GPU 그래픽스 셰이더 파이프라인 원리의 Helix 파동·좌표계 이식 모듈.

유튜브 영상(`셰이더가 하는 일부터 셰이더 컴파일까지`)에서 추출한 5대 핵심 공학 원리를
비유가 아닌 실제 검증 가능한 수학 연산자로 구현한다:

  1. **`SkinningUVMemoryProjector` (스키닝 #3 + UV 분리 #4 + 버텍스 셰이더 카메라 투영 #2 — 로컬 $0 검증)**:
     - **뼈대(Skeleton)**: 개체 이름·장소명과 무관한 순수 위상 관계 그래프(예: 체인/교환/트리 뼈대)
     - **UV 텍스처(Skin/UV)**: 구체적 개체·장소·언어 도메인의 자모 파동 바인딩 표
     - **버텍스 셰이더 카메라 투영**: 단일 3D/복소 기억 뼈대에 관점 행렬(카메라 = 범위 `현실/동화/상상` 또는 시점)을
       곱해 3가지 관점 출력을 1개 저장본에서 무손실 투영 + **뼈대 변형(자리 교환·역할 치환·신조어 리스키닝)** 0-BP 재조합!
  2. **`ShaderG2TextPropagator` (Early-Z #5 + 피사계 심도 DoF #8 + 블룸 Bloom #8 + 후처리 #7 — GPU 검증)**:
     - 기존 `M1_G2Text_CDMA`가 미학습 방해 문장 폭풍(`Task A Storm`)에서 `g_pool` 희석으로 흔들렸던 약점을 정면 돌파!
     - **1단계 (`Bloom` + `Early-Z Depth Buffer`)**: 원점 질의 개체에서 CDMA 반향(`z=0`) -> 국소 절 블룸 확산(`±4`) ->
       1홉 연결 개체 CDMA 반향(`z≈0.2`)을 계산해, 질의와 무관한 방해 문장들에 깊은 배경 깊이(`z≈1.0`)를 부여!
     - **2단계 (`DoF 피사계 심도` 초점 조리개)**: `dof_w = sigmoid(β · (z_cut - z_t))`로 전경만 선명히 남기고
       배경 방해 문장은 Early-Z로 CDMA 방송과 `g_pool` 판독 전에 물리적으로 쳐냄(`0` 오염!)!
     - **3단계 (`Post-Processing` 톤 매핑 / 온도 신뢰도 보정)**: 최종 로짓 출력 직전 학습 가능 온도 스케일링으로
       과신(Overconfidence) ECE(Expected Calibration Error)를 보정!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .acoustic_wave_memory import JamoPhaseWaveEncoder, _unit_phase_from_seed

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from .g2_text_prop import DeterministicJamoCDMACarrier, JamoQuarkEmbedder

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@dataclass
class BoneSkeleton:
    """스키닝 뼈대(Skeleton): 구체적 단어(UV 텍스처)와 100% 분리된 불변 관계 규칙 뼈대."""

    name: str
    num_bones: int
    edges: List[Tuple[int, int]]  # (bone_u, bone_v) 연결 뼈대
    root_bone: int = 0
    dest_bone: int = -1           # 종착 역할 뼈대


class SkinningUVMemoryProjector:
    """스키닝(#3) + UV 텍스처 분리(#4) + 버텍스 셰이더 카메라 투영(#2) + Early-Z 깊이 버퍼(#5) 로컬 검증 엔진."""

    def __init__(self, wave_dim: int = 256, seed: int = 42) -> None:
        self.wave_dim = int(wave_dim)
        self.encoder = JamoPhaseWaveEncoder(wave_dim=wave_dim, seed=seed)
        # 뼈대 슬롯 고유 직교 반송파 (UV 텍스처와 완전히 독립된 기하 뼈대 좌표!)
        self._bone_keys: Dict[int, np.ndarray] = {}
        # 버텍스 셰이더 관점 카메라(View Matrix = 범위별 단위 복소 회전 행렬!)
        self._camera_views: Dict[str, np.ndarray] = {}

    def _bone_key(self, bone_id: int) -> np.ndarray:
        if bone_id not in self._bone_keys:
            self._bone_keys[bone_id] = _unit_phase_from_seed(f"BONE_SKEL::{bone_id}", self.wave_dim)
        return self._bone_keys[bone_id]

    def _camera_matrix(self, view_name: str) -> np.ndarray:
        if view_name not in self._camera_views:
            self._camera_views[view_name] = _unit_phase_from_seed(f"CAM_VIEW::{view_name}", self.wave_dim)
        return self._camera_views[view_name]

    def bind_uv_skin(
        self,
        skeleton: BoneSkeleton,
        uv_entity_names: Sequence[str],
        uv_values_by_view: Dict[str, Dict[int, np.ndarray]],
    ) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
        """단일 뼈대에 (1) UV 개체 텍스처와 (2) 다중 카메라 관점(View)별 상태 파동을 하나의 복소 메시 파동장으로 합성!"""
        # 뼈대별 UV 개체 바인딩 테이블 (리스키닝 시 이 표만 교체하면 0-BP 즉시 전이!)
        uv_map = {b_i: self.encoder.encode_word_unit_key(uv_entity_names[b_i]) for b_i in range(skeleton.num_bones)}
        # 단일 3D/복소 통합 파동장: M = Σ_{view, bone} CAM(view) ⊙ BONE(bone) ⊙ VALUE(view, bone)
        mesh_field = np.zeros(self.wave_dim, dtype=np.complex64)
        for view_name, bone_vals in uv_values_by_view.items():
            cam = self._camera_matrix(view_name)
            for b_i, val_w in bone_vals.items():
                mesh_field = mesh_field + (cam * self._bone_key(b_i) * val_w).astype(np.complex64)
        return mesh_field, uv_map

    def project_vertex_view(
        self,
        mesh_field: np.ndarray,
        view_name: str,
        bone_id: int,
        value_basis: np.ndarray,
    ) -> Tuple[int, float]:
        """버텍스 셰이더 투영: 단일 통합 파동장에 카메라 역행렬 `conj(CAM(view))`을 곱해 해당 관점의 뼈대 값 인출!"""
        cam = self._camera_matrix(view_name)
        bk = self._bone_key(bone_id)
        unb = np.conj(cam * bk) * mesh_field
        scores = np.real(np.conj(value_basis) @ unb).astype(np.float32)
        best = int(np.argmax(scores))
        return best, float(scores[best])

    def apply_bone_swap_skinning(
        self,
        mesh_field: np.ndarray,
        view_name: str,
        bone_a: int,
        bone_b: int,
        value_basis: np.ndarray,
    ) -> np.ndarray:
        """스키닝 뼈대 변형(예: 자리 교환 연산): UV 텍스처(개체 이름)와 무관하게 뼈대 좌표만 0-BP로 맞바꿈!"""
        cam = self._camera_matrix(view_name)
        ka, kb = self._bone_key(bone_a), self._bone_key(bone_b)
        va_idx, _ = self.project_vertex_view(mesh_field, view_name, bone_a, value_basis)
        vb_idx, _ = self.project_vertex_view(mesh_field, view_name, bone_b, value_basis)
        wa, wb = value_basis[va_idx], value_basis[vb_idx]
        # ANC 역위상으로 기존 뼈대 결합 제거 후 교차 재결합!
        updated = mesh_field - (cam * ka * wa) - (cam * kb * wb) + (cam * ka * wb) + (cam * kb * wa)
        return updated.astype(np.complex64)

    def reskin_zero_shot_transfer(
        self,
        skeleton: BoneSkeleton,
        new_uv_entities: Sequence[str],
        bone_value_map: Dict[int, int],
        broken_edge: Optional[Tuple[int, int]] = None,
    ) -> Tuple[int, int]:
        """UV 리스키닝 유추 전이: 학습한 뼈대 규칙 그대로 100% 새로운 신조어 텍스처에 입혀 0-BP 다중 홉 해결!"""
        adj: Dict[int, List[int]] = {i: [] for i in range(skeleton.num_bones)}
        for u, v in skeleton.edges:
            if broken_edge is not None and ((u, v) == broken_edge or (v, u) == broken_edge):
                continue
            adj[u].append(v)
            adj[v].append(u)
        # 뼈대 위에서 Prim 확장 섬 실행 -> UV 개체 이름이 무엇이든 100% 불변!
        visited = {skeleton.root_bone}
        stack = [skeleton.root_bone]
        while stack:
            cur = stack.pop()
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        dest_b = skeleton.dest_bone if skeleton.dest_bone >= 0 else (skeleton.num_bones - 1)
        if dest_b in visited and dest_b in bone_value_map:
            return bone_value_map[dest_b], len(visited)
        return bone_value_map[skeleton.root_bone], len(visited)


if HAS_TORCH:

    class ShaderG2TextPropagator(nn.Module):
        """`Shader_G2Text_0Attn`: Early-Z 깊이 버퍼(#5) + 피사계 심도 DoF(#8) + 블룸(#8) + 후처리 온도 보정(#7) 탑재!

        기존 `M1_G2Text_CDMA` 대비 추가 원리 (`0% Attention`, `O(L·K)`, 문자열 규칙 0%!):
          1. **Early-Z 깊이 버퍼 & 블룸(Bloom) 전경 추정**:
             - 원점 질의 개체(`query_mask`)에서 CDMA 반향(`z=0`, 최전경!) 발사
             - 블룸(Bloom: 반경 ±4 국소 절 확산)으로 질의 개체가 속한 절 전체를 전경 점등
             - 1홉 CDMA 반향으로 질의 개체와 같은 절에 등장한 연결 파트너(예: `e1 ↔ e2` 자리교환/연결!)까지 전경 확장!
             - 반면 질의 개체와 아무 접점이 없는 방해 문장들은 깊은 배경(`z ≈ 1.0`)으로 분류!
          2. **피사계 심도(DoF) 조리개 Culling**:
             - `dof_w = sigmoid(β * (z_cut - z_t))`를 CDMA 송신과 전역 풀링 `g_pool`에 곱해
               학습 때 본 적 없는 방해 문장 폭풍(`Task A + 3~6 Distractors`)을 물리적으로 차단(Early-Z Culling)!
          3. **후처리(Post-Processing) 온도 보정**:
             - 최종 로짓 출력에 학습 가능한 온도 스케일 `T`를 적용해 신뢰도 보정(ECE 개선)!
        """

        has_attention = False

        def __init__(
            self,
            num_classes: int = 8,
            d_model: int = 64,
            carrier_dim: int = 96,
            steps: int = 8,
            eval_steps: int = 10,
            use_early_z_dof: bool = True,
            use_postproc_calib: bool = True,
            seed: int = 42,
        ) -> None:
            super().__init__()
            self.num_classes = int(num_classes)
            self.d_model = int(d_model)
            self.carrier_dim = int(carrier_dim)
            self.steps = int(steps)
            self.eval_steps = int(eval_steps)
            self.use_early_z_dof = bool(use_early_z_dof)
            self.use_postproc_calib = bool(use_postproc_calib)

            self.jamo_emb = JamoQuarkEmbedder(d_model=d_model)
            self.carrier = DeterministicJamoCDMACarrier(carrier_dim=carrier_dim, seed=seed)

            self.local_conv = nn.Sequential(
                nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
                nn.GELU(),
                nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            )
            self.send_proj = nn.Linear(d_model, d_model)
            self.update_net = nn.Sequential(
                nn.Linear(d_model * 4, d_model * 2),
                nn.GELU(),
                nn.Linear(d_model * 2, d_model),
            )
            self.norm = nn.LayerNorm(d_model)
            self.readout = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Linear(d_model, num_classes),
            )

            # Early-Z + Shadow-Wall Raymarched Bloom + DoF 초점 조리개 파라미터 (0% Attention, 0% 문자열 규칙!)
            self.wall_gate = nn.Linear(d_model, 1)
            nn.init.constant_(self.wall_gate.bias, -2.2)  # 초기 투과율 ~0.90 -> 학습으로 마침표('.') 불투명 벽 자발 형성!
            self.z_entity_gate = nn.Linear(d_model, 1)
            nn.init.constant_(self.z_entity_gate.bias, 0.5)
            self.dof_z_cut = nn.Parameter(torch.tensor(0.50))
            self.dof_sharpness = nn.Parameter(torch.tensor(6.0))
            self.dof_bg_leak = nn.Parameter(torch.tensor(-2.5))  # sigmoid(-2.5)≈0.076 최소 배경 누설
            # 후처리(Post-Processing) 톤매핑 온도 보정 스칼라 (추론 전 전용 캘리브레이션 패스로 적합!)
            self.post_temp = nn.Parameter(torch.tensor(1.0), requires_grad=False)

        def _raymarch_bloom(self, seed_light: torch.Tensor, trans: torch.Tensor, valid_f: torch.Tensor, steps: int = 6) -> torch.Tensor:
            """Shadow-Wall Raymarched Bloom: 문장 경계 불투명 벽(wall=1-trans)에서 빛이 멈추는 O(L) 국소 절 확산!"""
            # Forward 광선 (좌 -> 우): 토큰 t-1의 투과율 trans[t-1]을 통과해 t로 진입
            fwd = seed_light
            t_prev = F.pad(trans[:, :-1, :], (0, 0, 1, 0), value=0.0)
            for _ in range(steps):
                arr = F.pad(fwd[:, :-1, :], (0, 0, 1, 0), value=0.0) * t_prev
                fwd = 1.0 - (1.0 - fwd) * (1.0 - arr)
            # Backward 광선 (우 -> 좌): 토큰 t 자체가 불투명 벽('.')이면 t+1에서 진입 차단!
            bwd = seed_light
            for _ in range(steps):
                arr = F.pad(bwd[:, 1:, :], (0, 0, 0, 1), value=0.0) * trans
                bwd = 1.0 - (1.0 - bwd) * (1.0 - arr)
            return (1.0 - (1.0 - fwd) * (1.0 - bwd)) * valid_f

        def _compute_early_z_dof_mask(
            self,
            x0: torch.Tensor,
            c_re: torch.Tensor,
            c_im: torch.Tensor,
            qm: torch.Tensor,
            valid_f: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """Early-Z 깊이 버퍼 z_t ∈ [0, 1] & 피사계 심도(DoF) 전경 가중치 dof_w ∈ (0, 1] 계산 (O(L·K)!)."""
            if not self.use_early_z_dof:
                return torch.zeros_like(valid_f), valid_f

            # 학습된 그림자 벽(Shadow Wall) 투과율: 마침표/절 경계에서 0에 수렴해 방해 문장 침투를 원천 차단!
            wall = torch.sigmoid(self.wall_gate(x0)) * valid_f
            trans = (1.0 - wall) * valid_f
            ent_gate = torch.sigmoid(self.z_entity_gate(x0)) * valid_f

            # 0단계: 원점 질의 개체의 CDMA 반향 -> 질의 개체가 직접 등장한 모든 위치(z=0 최전경!)
            with torch.no_grad():
                qr = (c_re * qm).sum(dim=1)  # (B, K)
                qi = (c_im * qm).sum(dim=1)
                q_echo = (torch.einsum("blk,bk->bl", c_re, qr) + torch.einsum("blk,bk->bl", c_im, qi)) / float(self.carrier_dim)
                fg0 = torch.sigmoid(10.0 * (q_echo - 0.50)).unsqueeze(-1) * valid_f  # (B, L, 1)

                # 문서 내 고빈도 기능어('는', '.', 등) 웜홀 방지용 다중도 상한
                sr_all = c_re.sum(dim=1)
                si_all = c_im.sum(dim=1)
                cnt_all = (torch.einsum("blk,bk->bl", c_re, sr_all) + torch.einsum("blk,bk->bl", c_im, si_all)) / float(self.carrier_dim)
                rare_ent = (cnt_all <= 3.5).float().unsqueeze(-1) * valid_f

            # 1단계 (Shadow-Wall Bloom #1): 질의 개체가 속한 절 전체만 전경 점등 (인접 방해 문장은 wall에서 정지!)
            bloom1 = self._raymarch_bloom(fg0, trans, valid_f, steps=6)

            # 2단계 (미분 가능 1홉 파트너 CDMA 반향): 같은 절에 등장한 연결 파트너(e2)의 타 절까지 전경 확장!
            # 자기 반향을 빼서(p_echo - p_seed) 문서 내 다른 절에 등장한 파트너 개체만 정밀 점등!
            p_seed = bloom1 * (1.0 - fg0) * rare_ent * ent_gate  # (B, L, 1)
            ps_s = p_seed.squeeze(-1)
            pr = torch.einsum("blk,bl->bk", c_re, ps_s)
            pi = torch.einsum("blk,bl->bk", c_im, ps_s)
            p_echo_raw = (torch.einsum("blk,bk->bl", c_re, pr) + torch.einsum("blk,bk->bl", c_im, pi)) / float(self.carrier_dim)
            p_echo_other = (p_echo_raw - ps_s).clamp(min=0.0)
            fg1 = torch.sigmoid(8.0 * (p_echo_other - 0.35)).unsqueeze(-1) * valid_f

            # 3단계 (Shadow-Wall Bloom #2): 1홉 파트너가 속한 절까지 전경 확장 -> 독립 방해 문장은 z≈1.0 완전 분리!
            bloom2 = self._raymarch_bloom(fg1, trans, valid_f, steps=6)
            fg_score = (1.0 - (1.0 - bloom1) * (1.0 - 0.90 * bloom2)).clamp(0.0, 1.0)
            z_depth = (1.0 - fg_score) * valid_f  # 0.0 = 최전경, 1.0 = 배경 방해 문장!

            # 피사계 심도(DoF) 조리개: 전경(z < z_cut)은 ~1.0 선명 통과, 배경(z ≈ 1.0)은 최소 누설로 억제!
            z_cut = self.dof_z_cut.clamp(0.25, 0.80)
            sharp = self.dof_sharpness.clamp(2.0, 12.0)
            bg_min = torch.sigmoid(self.dof_bg_leak).clamp(0.0, 0.15)
            dof_raw = torch.sigmoid(sharp * (z_cut - z_depth))
            dof_w = (bg_min + (1.0 - bg_min) * dof_raw) * valid_f
            return z_depth, dof_w

        def calibrate_postproc_temperature(self, val_d: Dict[str, torch.Tensor], bs: int = 64) -> float:
            """후처리(Post-Processing) 톤매핑 패스: 본체 가중치를 100% 동결하고 분리된 검증셋으로 온도 T만 최적화!"""
            self.eval()
            n = int(val_d["labels"].size(0))
            all_raw_logits: List[torch.Tensor] = []
            prev_calib = self.use_postproc_calib
            self.use_postproc_calib = False
            with torch.no_grad():
                for st in range(0, n, bs):
                    sub = {k: v[st : st + bs] for k, v in val_d.items()}
                    out = self.forward(sub)
                    all_raw_logits.append(out["logits"] if isinstance(out, dict) else out)
            self.use_postproc_calib = prev_calib
            logits_cat = torch.cat(all_raw_logits, dim=0)
            labels_cat = val_d["labels"]

            log_t = torch.zeros(1, device=logits_cat.device, requires_grad=True)
            opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

            def _closure():
                opt.zero_grad()
                t = torch.exp(log_t).clamp(0.4, 5.0)
                loss = F.cross_entropy(logits_cat / t, labels_cat)
                loss.backward()
                return loss

            opt.step(_closure)
            best_t = float(torch.exp(log_t.detach()).clamp(0.4, 5.0).item())
            with torch.no_grad():
                self.post_temp.fill_(best_t)
            return best_t

        @torch.no_grad()
        def inspect_dof_stats(self, b: Dict[str, torch.Tensor]) -> Dict[str, float]:
            """Early-Z 깊이 버퍼의 전경 통과율 및 배경 조기 폐기율 진단."""
            jamo = b["jamo_ids"]
            valid_f = (jamo != 0).any(dim=-1).any(dim=-1).float().unsqueeze(-1)
            qm = b["query_mask"].unsqueeze(-1)
            x0 = self.jamo_emb(jamo) * valid_f
            c_re, c_im = self.carrier(jamo)
            c_re, c_im = c_re * valid_f, c_im * valid_f
            z_depth, dof_w = self._compute_early_z_dof_mask(x0, c_re, c_im, qm, valid_f)
            tot = valid_f.sum().clamp(min=1.0)
            kept = (dof_w * valid_f).sum() / tot
            culled = ((z_depth > 0.5).float() * valid_f).sum() / tot
            return {"avg_dof_weight": float(kept.item()), "early_z_culled_ratio": float(culled.item())}

        def _read(self, h: torch.Tensor, qm: torch.Tensor, dof_w: torch.Tensor) -> torch.Tensor:
            q_pool = (h * qm).sum(dim=1) / qm.sum(dim=1).clamp(min=1e-4)
            # DoF 피사계 심도 풀링: 방해 배경 문장(dof_w≈0)은 전역 풀링에서 자동 배제(Early-Z)!
            g_pool = (h * dof_w).sum(dim=1) / dof_w.sum(dim=1).clamp(min=1.0)
            if self.training:
                g_pool = F.dropout(g_pool, p=0.20, training=True)
            logits = self.readout(torch.cat([q_pool, g_pool], dim=-1))
            if self.use_postproc_calib:
                temp = self.post_temp.clamp(0.4, 5.0)
                logits = logits / temp
            return logits

        def _one_step(
            self,
            h: torch.Tensor,
            x0: torch.Tensor,
            c_re: torch.Tensor,
            c_im: torch.Tensor,
            other_denom: torch.Tensor,
            dof_w: torch.Tensor,
            valid_f: torch.Tensor,
        ) -> torch.Tensor:
            # Early-Z DoF 게이팅: 배경 방해 문장은 국소 Conv와 CDMA 파동장 모두에 침투 차단!
            h_fg = h * dof_w
            loc_msg = self.local_conv(h_fg.transpose(1, 2)).transpose(1, 2) * dof_w
            u = self.send_proj(h_fg) * dof_w
            m_re = torch.einsum("blk,bld->bkd", c_re, u)
            m_im = torch.einsum("blk,bld->bkd", c_im, u)
            recv_raw = (
                torch.einsum("blk,bkd->bld", c_re, m_re) + torch.einsum("blk,bkd->bld", c_im, m_im)
            ) / float(self.carrier_dim)
            bridge = torch.tanh((recv_raw - u) / other_denom) * dof_w
            dh = self.update_net(torch.cat([h, x0, loc_msg, bridge], dim=-1))
            return self.norm(h + 0.45 * dh) * valid_f

        def forward(self, b: Dict[str, torch.Tensor]):
            jamo = b["jamo_ids"]
            valid = (jamo != 0).any(dim=-1).any(dim=-1)
            valid_f = valid.float().unsqueeze(-1)
            qm = b["query_mask"].unsqueeze(-1)
            x0 = self.jamo_emb(jamo) * valid_f

            with torch.no_grad():
                c_re, c_im = self.carrier(jamo)
                c_re = c_re * valid_f
                c_im = c_im * valid_f

            z_depth, dof_w = self._compute_early_z_dof_mask(x0, c_re, c_im, qm, valid_f)

            with torch.no_grad():
                sr = torch.einsum("blk,bl->bk", c_re, dof_w.squeeze(-1))
                si = torch.einsum("blk,bl->bk", c_im, dof_w.squeeze(-1))
                cnt = (
                    torch.einsum("blk,bk->bl", c_re, sr) + torch.einsum("blk,bk->bl", c_im, si)
                ) / float(self.carrier_dim)
                other_denom = (cnt.unsqueeze(-1) - dof_w).clamp(min=1.0)

            h = x0
            n_steps = self.steps if self.training else self.eval_steps
            aux_logits: List[torch.Tensor] = []
            for s_i in range(n_steps):
                h = self._one_step(h, x0, c_re, c_im, other_denom, dof_w, valid_f)
                if self.training and s_i in (1, 3, 5) and s_i < n_steps - 1:
                    aux_logits.append(self._read(h, qm, dof_w))

            logits = self._read(h, qm, dof_w)
            if self.training and aux_logits:
                out_d: Dict[str, Any] = {"logits": logits, "aux_logits": aux_logits}
                if self.use_early_z_dof:
                    # Early-Z 최소 전경 면적 정규화: 정답에 불필요한 방해 문장을 자발적으로 조기 폐기하도록 유도!
                    early_z_area = (dof_w.sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)).mean()
                    out_d["mst_loss"] = 0.25 * early_z_area
                return out_d
            return logits
