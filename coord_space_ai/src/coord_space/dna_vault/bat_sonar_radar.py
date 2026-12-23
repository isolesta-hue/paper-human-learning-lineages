"""Phase 9A: 원점('나' Self) 박쥐 소나 / 레이더 탐지 모듈 (`CFAR 적응 문턱` · `OOD 환각 차단` · `도플러 변화 탐지` · `사전 라우터`).

사용자 핵심 통찰(박쥐의 음파 광범위 탐지 + 레이더 시스템):
  1. **`AcousticBatSonarRadar` (파동 기억장용 능동 레이더 — CPU $0 즉시 동작)**:
     - 원점 `Self` 파일럿에서 기억장 전체를 향해 핑(Ping)을 쏘아 반향 스펙트럼으로:
       * **CFAR OOD/결손 탐지기**: 미저장/취소/타범위 질의에서 거짓말(환각) 대신 `ABSTAIN_MISSING`("모름 → 능동 질문") 반환!
       * **모순 충돌 감지기**: 동일 슬롯에 두 사실이 모순 중첩될 때 `ABSTAIN_CONFLICT` 반환 → 2층 결정론 리플레이 호출!
       * **도플러 편이 수면 레이더**: 시점 t1→t2 반향 위상 변화량(ΔΦ)이 큰 버킷만 선별해 `T2-D` 수면 재응고화 트리거!
  2. **`PrimIslandCFARPropagator` (신경 레이더 CFAR 적응 문턱 — `0% Attention`, `O(L·K)`)**:
     - 기존 고정 `squelch_thresh` 대신, 매 스텝 섬에 점등된 별들의 **실시간 CDMA 배경 클러터 바닥(`clutter_rms` + `bg_floor`)** 을
       원점 전역 핑으로 측정해 `th_cfar = base_th + k1 * clutter_rms + k2 * bg_floor`로 자동 상향!
     - 1~2홉에서는 민감하게, 10~12홉 + 3중 방해 체인 폭풍에서는 방해 잡음을 일정 오경보율(CFAR)로 자동 억제!
  3. **`BatSonarPreRouter` (초경량 1회 핑 사전 라우터 — `~4K` params, `0% Attention`, `O(L·K)`)**:
     - `M1_G2Text`와 `M2_PrimIsland` 둘 다 돌리기 전에 원점 질의 토큰에서 1회 전역 소나 핑을 쏴
       반향 구조(문서 길이·질의 개체 반향 횟수·전역 개체 반복 분포·국소 문법 반향)만으로 전문가를 사전 선택해 연산량 ~45% 절감!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .acoustic_wave_memory import AcousticWaveEpisodicBank

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from .g2_text_prop import DeterministicJamoCDMACarrier, JamoQuarkEmbedder
    from .prim_constellation_prop import PrimIslandPropagator

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@dataclass
class SonarEchoDecision:
    status: str          # "ANSWER", "ABSTAIN_MISSING", "ABSTAIN_CONFLICT"
    pred_idx: int
    top1_echo: float
    margin: float
    cfar_scr: float      # Signal-to-Clutter Ratio (레이더 CFAR 지표!)
    clutter_floor: float


class AcousticBatSonarRadar:
    """`AcousticWaveEpisodicBank` 위에서 동작하는 원점 `'나'` 기반 능동 박쥐 소나/레이더."""

    def __init__(
        self,
        bank: AcousticWaveEpisodicBank,
        scr_missing_thresh: float = 2.6,
        top1_min_echo: float = 0.42,
        conflict_ratio_thresh: float = 0.72,
    ) -> None:
        self.bank = bank
        self.scr_missing_thresh = float(scr_missing_thresh)
        self.top1_min_echo = float(top1_min_echo)
        self.conflict_ratio_thresh = float(conflict_ratio_thresh)

    def emit_global_ping(self) -> Dict[str, object]:
        """원점 `Self` 파일럿 핑 -> 기억장 전체 버킷의 포화도·배경 잡음 바닥·저반향 빈자리(Valley) 일괄 탐지."""
        n_b = len(self.bank._buckets)
        snrs: List[float] = []
        energies: List[float] = []
        for bid in range(n_b):
            snrs.append(float(self.bank._bucket_pilot_snr(bid)))
            energies.append(float(np.sqrt(np.sum(np.abs(self.bank._buckets[bid]) ** 2))))
        # 활성 슬롯 중 가장 한가한(Self SNR이 가장 높은) 저반향 빈자리
        act_snrs = [(slot_i, snrs[bid]) for slot_i, bid in enumerate(self.bank._active_slot_to_bid)]
        valley_slot = max(act_snrs, key=lambda x: x[1])[0] if act_snrs else 0
        return {
            "num_buckets": n_b,
            "mean_pilot_snr": round(float(np.mean(snrs)) if snrs else 1.0, 4),
            "min_pilot_snr": round(float(np.min(snrs)) if snrs else 1.0, 4),
            "mean_bucket_energy": round(float(np.mean(energies)) if energies else 0.0, 4),
            "low_echo_valley_slot": int(valley_slot),
            "per_bucket_snr": snrs,
        }

    def snapshot_echo_field(self) -> List[np.ndarray]:
        """도플러 편이 비교용: 현재 모든 버킷 파동의 경량 복소 스냅샷 캡처."""
        return [b.copy() for b in self.bank._buckets]

    def doppler_sleep_scan(self, prev_snapshot: List[np.ndarray], drift_thresh: float = 0.12) -> Dict[str, object]:
        """시점 t1 vs t2 두 번의 소나 반향 비교 -> 도플러 위상 변화 ΔΦ가 큰 '급변 버킷'만 정밀 지목!"""
        n_cur = len(self.bank._buckets)
        n_prev = len(prev_snapshot)
        shifts: List[float] = []
        hot_buckets: List[int] = []
        for bid in range(n_cur):
            if bid >= n_prev:
                shifts.append(1.0)
                hot_buckets.append(bid)
            else:
                w1, w2 = prev_snapshot[bid], self.bank._buckets[bid]
                n1 = float(np.sqrt(np.sum(np.abs(w1) ** 2))) + 1e-8
                n2 = float(np.sqrt(np.sum(np.abs(w2) ** 2))) + 1e-8
                cos_sim = float(np.real(np.vdot(w1, w2)) / (n1 * n2))
                shift = max(0.0, 1.0 - cos_sim)
                shifts.append(round(shift, 4))
                if shift >= drift_thresh:
                    hot_buckets.append(bid)
        return {
            "total_buckets": n_cur,
            "hot_buckets": hot_buckets,
            "hot_ratio": round(len(hot_buckets) / max(1, n_cur), 4),
            "max_doppler_shift": round(max(shifts) if shifts else 0.0, 4),
            "shifts": shifts,
        }

    def sonar_query_with_abstention(
        self,
        scope_key: np.ndarray,
        entity_key: np.ndarray,
        value_basis: np.ndarray,
        route_key: Optional[np.ndarray] = None,
    ) -> SonarEchoDecision:
        """CFAR 신호-대-클러터비(SCR) 기반 환각 차단 질의: 아는 사실은 응답, 미저장/취소는 `ABSTAIN_MISSING`, 모순은 `ABSTAIN_CONFLICT`!"""
        scores, _ = self.bank.query_scores(scope_key, entity_key, value_basis, route_key=route_key)
        order = np.argsort(scores)
        best_i = int(order[-1])
        top1 = float(scores[best_i])
        top2 = float(scores[order[-2]]) if len(order) >= 2 else 0.0
        margin = top1 - top2

        # 레이더 CFAR: 목표 피크(top1)와 2순위(모순 후보)를 제외한 나머지 빈(Guard/Reference Cells)으로 클러터 바닥 추정!
        ref_cells = scores[order[:-2]] if len(order) > 2 else scores[order[:-1]]
        clutter_mean = float(np.mean(ref_cells))
        clutter_std = float(np.std(ref_cells)) + 0.08  # 바닥 분산 하한 (0 나눗셈·과민 경보 방지)
        cfar_scr = (top1 - clutter_mean) / clutter_std

        # 1) 모순 충돌 판별: 상위 2개 화음이 모두 강하게 울리고 비율이 비슷하면 모순!
        if top1 >= self.top1_min_echo and top2 >= self.top1_min_echo and (top2 / max(1e-6, top1)) >= self.conflict_ratio_thresh:
            return SonarEchoDecision("ABSTAIN_CONFLICT", best_i, top1, margin, cfar_scr, clutter_mean)

        # 2) 미저장/취소(OOD) 판별: CFAR SCR이나 절대 반향이 문턱 미만이면 환각 대신 '모름' 선언!
        if top1 < self.top1_min_echo or cfar_scr < self.scr_missing_thresh:
            return SonarEchoDecision("ABSTAIN_MISSING", -1, top1, margin, cfar_scr, clutter_mean)

        return SonarEchoDecision("ANSWER", best_i, top1, margin, cfar_scr, clutter_mean)


if HAS_TORCH:

    class PrimIslandCFARPropagator(PrimIslandPropagator):
        """`M2_PrimIsland_CFAR`: 레이더 CFAR(일정 오경보율) 적응 문턱을 탑재한 Prim 별자리 확장 섬 (`0% Attention`).

        - 매 스텝 원점 전역 핑으로 현재 섬의 CDMA 배경 클러터 `clutter_rms = sqrt(Σ(v²)/K)`와
          비-섬 배경 반향 평균 `bg_floor`를 측정해 스퀠치 문턱을 실시간 자동 조절:
              `th_cfar = (base_th + softplus(k_rms) * clutter_rms + softplus(k_bg) * bg_floor)`
        - 1~2홉(저잡음)에서는 낮은 문턱으로 빠르게, 10~12홉 + 3중 방해 폭풍(고잡음)에서는 문턱을 자동 높여
          방해 체인의 오경보(False Alarm) 유입을 물리적으로 차단한다!
        """

        def __init__(
            self,
            num_classes: int = 8,
            d_model: int = 64,
            carrier_dim: int = 256,
            train_steps: int = 6,
            eval_steps: int = 24,
            radius: int = 3,
            use_euler: bool = False,
            seed: int = 42,
        ) -> None:
            super().__init__(
                num_classes=num_classes,
                d_model=d_model,
                carrier_dim=carrier_dim,
                train_steps=train_steps,
                eval_steps=eval_steps,
                radius=radius,
                use_euler=use_euler,
                seed=seed,
            )
            # 학습 가능한 CFAR 레이더 이득 파라미터 2개 (총 추가 파라미터 = 단 2개!)
            self.cfar_rms_gain = nn.Parameter(torch.tensor(0.35))
            self.cfar_bg_gain = nn.Parameter(torch.tensor(0.25))

        def _cdma_broadcast_scalar(
            self,
            val: torch.Tensor,
            c_re: torch.Tensor,
            c_im: torch.Tensor,
            valid_f: torch.Tensor,
        ) -> torch.Tensor:
            v1 = val.squeeze(-1)  # (B, L)
            m_re = torch.einsum("blk,bl->bk", c_re, v1)
            m_im = torch.einsum("blk,bl->bk", c_im, v1)
            recv = (torch.einsum("blk,bk->bl", c_re, m_re) + torch.einsum("blk,bk->bl", c_im, m_im)) / float(self.carrier_dim)

            # 레이더 CFAR 전역 핑: (1) 이론적 CDMA 크로스토크 RMS + (2) 비-섬 배경 반향 바닥!
            with torch.no_grad():
                clutter_rms = torch.sqrt((v1 ** 2).sum(dim=1, keepdim=True) / float(self.carrier_dim) + 1e-6)  # (B, 1)
                non_isl = ((1.0 - v1.clamp(0.0, 1.0)) * valid_f.squeeze(-1)).clamp(min=0.0)
                bg_floor = (F.relu(recv) * non_isl).sum(dim=1, keepdim=True) / non_isl.sum(dim=1, keepdim=True).clamp(min=1.0)

            base_th = self.squelch_thresh.clamp(0.30, 0.58)
            k_rms = F.softplus(self.cfar_rms_gain).clamp(0.0, 1.4)
            k_bg = F.softplus(self.cfar_bg_gain).clamp(0.0, 1.4)
            th_cfar = (base_th + k_rms * clutter_rms + k_bg * bg_floor).clamp(0.32, 0.85)  # (B, 1)

            raw_sig = torch.sigmoid(10.0 * (recv - th_cfar))
            floor = torch.sigmoid(-10.0 * th_cfar)
            out = ((raw_sig - floor) / (1.0 - floor + 1e-6)).clamp(0.0, 1.0)
            return out.unsqueeze(-1) * valid_f


    class BatSonarPreRouter(nn.Module):
        """원점('나' 질의 토큰) 1회 소나 핑으로 전문가를 사전 분기하는 초경량 레이더 라우터 (~5K params, 0% Attn!).

        - 입력 문장/질의에 대해 `M1_G2Text`(조건/교환 전문가) vs `M2_PrimIsland`(다중 홉 전문가) 중
          어느 쪽을 실행할지 1회 핑 반향 특징만으로 사전 결정 -> 추론 연산량 ~45% 절감!
        """

        has_attention = False

        def __init__(self, d_model: int = 32, carrier_dim: int = 96, seed: int = 42) -> None:
            super().__init__()
            self.carrier_dim = int(carrier_dim)
            self.jamo_emb = JamoQuarkEmbedder(d_model=d_model)
            self.carrier = DeterministicJamoCDMACarrier(carrier_dim=carrier_dim, seed=seed)
            self.conv = nn.Sequential(
                nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
                nn.GELU(),
            )
            # 반향 스칼라 4종(길이, 질의 반향 횟수, 전역 개체 반복도, 고유 비율) + 국소/전역 풀링
            self.classifier = nn.Sequential(
                nn.Linear(d_model * 2 + 4, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )

        def forward(self, b: Dict[str, torch.Tensor]) -> torch.Tensor:
            """출력: p_prim_logit (B,) — 양수면 Prim 전문가, 음수면 G2-Text 전문가로 사전 라우팅!"""
            jamo = b["jamo_ids"]
            valid = (jamo != 0).any(dim=-1).any(dim=-1)
            vf = valid.float().unsqueeze(-1)
            qm = b["query_mask"].unsqueeze(-1)

            x = self.jamo_emb(jamo) * vf
            h = self.conv(x.transpose(1, 2)).transpose(1, 2) * vf
            qp = (h * qm).sum(dim=1) / qm.sum(dim=1).clamp(min=1e-4)
            gp = (h * vf).sum(dim=1) / vf.sum(dim=1).clamp(min=1.0)

            # 원점 질의 토큰에서 전역 CDMA 소나 핑 1회 발사 (파라미터 0개, O(L·K)!)
            with torch.no_grad():
                cr, ci = self.carrier(jamo)
                cr, ci = cr * vf, ci * vf
                # 1) 문서 길이
                doc_len = vf.sum(dim=1) / 50.0  # (B, 1)
                # 2) 질의 개체 반향 횟수 (질의 토큰 반송파로 전체 문서 공명 스캔!)
                qr = (cr * qm).sum(dim=1)  # (B, K)
                qi = (ci * qm).sum(dim=1)
                q_echo = (torch.einsum("blk,bk->bl", cr, qr) + torch.einsum("blk,bk->bl", ci, qi)) / float(self.carrier_dim)
                q_echo_cnt = F.relu(q_echo - 0.5).sum(dim=1, keepdim=True) / 5.0
                # 3) 문서 전체 다중도 평균/표준편차 (별자리 체인 밀도 vs 국소 문형 구분!)
                sr = cr.sum(dim=1)
                si = ci.sum(dim=1)
                all_cnt = (torch.einsum("blk,bk->bl", cr, sr) + torch.einsum("blk,bk->bl", ci, si)) / float(self.carrier_dim)
                echo_mean = (all_cnt * vf.squeeze(-1)).sum(dim=1, keepdim=True) / vf.sum(dim=1).clamp(min=1.0) / 5.0
                echo_max = (all_cnt * vf.squeeze(-1)).max(dim=1, keepdim=True).values / 10.0

            feats = torch.cat([qp, gp, doc_len, q_echo_cnt, echo_mean, echo_max], dim=-1)
            return self.classifier(feats).squeeze(-1)
