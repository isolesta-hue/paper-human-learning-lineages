r"""Dami `v17.0` — `Prism-Field 3.5` 정식 통합 아키텍처 (`0% Attention · 0% Softmax · P1~P11 래칫 채택 코어 합체`).

Track 1~3 (`P1 ~ P11`) 전 11단계 GPU 단독·조합 실측의 래칫 게이트(`docs/DAMI_SPATIAL_GEOMETRY_UPGRADE_ROADMAP.md` §7)를
통과한 핵심 공간·기하·위상 변환을 다미 본체(`v17.0`)에 정식 통합한다:

1. **핵심 본선 백본 (`Core Stack`)**:
   - **`P2` (위상·위치 채널 한정)**: 연속 위치 위상 채널 전용 4-옥타브 복소지수 등각 사상 ($2\pi$ 말림 충돌 해소 · 이산 토큰 DC 오프셋 `0%`).
   - **`P5` (`FastWaveletOpticalLayer`)**: 순수 $O(T)$ 직교 Haar 웨이블릿 + Donoho–Johnstone 연성 임계치 잡음 절단 + $O(T)$ 광학 2차 교차 간섭($G^{(2)}$).
   - **`pre-RMSNorm + P4` (`SymplecticLeapfrogWaveLayer`)**: 리우빌 부피 보존 가역 해밀턴 심플렉틱층 (전 층 활력 `3×~38×` 보장 + `0.05×` 속삭임 보존).
   - **`P7` (`TopologicalPhaseVortexLayer`, `P3` 직전 병렬 분기)**: OAM `K=8` 위상 소용돌이 노이즈·표류 방패.
   - **`P10` (`RelationalOpticalLensLayer`)**: 페르마 원리 기반 가변 굴절률 $n(t)$ 광학 렌즈 (질문·선지 교차 공진 시 어텐션 `0%` 동적 단서 집속!).
   - **`P3` (`RiemannProjectiveMobiusLayer`, $\mathbb{CP}^1$ `2×2`)**: 출력 경계 3D 리만 구면 (특이점 `NaN 0` · `500×` 폭주 봉인 · 남극 정직 기권 `S_z → -1` ↔ 적도 `180° ANC` ↔ 북극 확신 `S_z → +1`).
2. **적재적소 전용 기관 (로컬 4GB PC 순수 NumPy 런타임 `PrismField35NumpyRuntime` 통합)**:
   - **`P6`** 쌍곡(`-1`) 계층 트리 메모리 · **`P8`** `Sheaf Laplacian` 모순 검증기 · **`P9`** `SU(2)` 화자/반사실 격리기 · **`P11`** 요네다 `O(4)` 연산자 & 단자론 `DAS` 3계보 공유 우주.
3. **1:1 공정 비교 기준선 (`PrismField20ControlModel`)**:
   - 동일 파라미터(`~33M`) · 동일 토크나이저 · 동일 데이터 · 동일 옵티마이저에서 `Prism-Field 2.0` 기준선 vs `Prism-Field 3.5 (v17.0)`을 정면 비교.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from coord_space.encoder.spatial_geometry_operators import (
    ConformalMultiOctaveExpNumpy,
    RiemannProjectiveMobiusNumpy,
    SymplecticLeapfrogNumpy,
)
from coord_space.encoder.spatial_geometry_track2_operators import (
    CellularSheafLaplacianNumpy,
    FastWaveletOpticalNumpy,
    HyperbolicPoincareNumpy,
    TopologicalVortexNumpy,
)
from coord_space.encoder.spatial_geometry_track3_operators import (
    FiberBundleSU2Numpy,
    RelationalOpticalLensNumpy,
    YonedaOperatorMonadNumpy,
)

PRISM_FIELD_35_VERSION = "v17.0-PrismField3.5"
PRISM_FIELD_35_V171_VERSION = "v17.1-PF35-Bio-Veto"


@dataclass(frozen=True)
class PrismField35Spec:
    tier_id: str = "tier2_33m"
    vocab_size: int = 32768
    wave_dim: int = 384          # 복소 차원 (실수 768채널, 384 % 8 == 0)
    n_layers: int = 8            # 4×P5(웨이블릿) + 4×P4(심플렉틱) 교차 스택
    max_seq_len: int = 384
    ring_k: int = 8              # P7 OAM 고리 크기
    wavelet_levels: int = 3      # P5 Haar 다중해상도 깊이
    n_octaves: int = 4           # P2 위치 채널 옥타브 수
    n_roles: int = 8             # 역할 임베딩 (내용/부정/예외/숫자/규칙/선지)


# ======================================================================
# 1. 로컬 4GB PC 네이티브 순수 NumPy 런타임 (torch 0% · P2~P11 통합)
# ======================================================================

class PrismField35NumpyRuntime:
    r"""4GB 저사양 PC에서 `torch` 없이 즉시 구동되는 `Prism-Field 3.5 (v17.0)` 순수 NumPy 통합 런타임."""

    def __init__(self, d: int = 64, *, seed: int = 202635) -> None:
        self.d = int(d)
        self.p2_pos = ConformalMultiOctaveExpNumpy(d, n_octaves=4)
        self.p3_riemann = RiemannProjectiveMobiusNumpy(d)
        self.p4_symp = SymplecticLeapfrogNumpy(d, dt=0.25, seed=seed)
        self.p5_wavelet = FastWaveletOpticalNumpy(d, levels=3, thresh=0.20)
        self.p6_hyperbolic = HyperbolicPoincareNumpy(curvature=1.0)
        self.p7_vortex = TopologicalVortexNumpy(ring_k=8)
        self.p8_sheaf = CellularSheafLaplacianNumpy(eta=0.35, steps=36)
        self.p9_fiber = FiberBundleSU2Numpy()
        self.p10_lens = RelationalOpticalLensNumpy(lens_gain=5.0, thresh=0.20)
        self.p11_yoneda = YonedaOperatorMonadNumpy()

    def forward_wave(
        self,
        psi_in: np.ndarray,
        *,
        query_probe: Optional[np.ndarray] = None,
        world_alpha: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        r"""입력 복소 파동 `psi_in (T, D)`를 `P2(위치) → P9(선택 세계) → P5(웨이블릿) → pre-RMSNorm + P4(심플렉틱) → P7(OAM 분기) → P10(광학 렌즈) → P3(리만 구면)` 파이프라인으로 통과시킨다."""
        arr = np.asarray(psi_in, dtype=np.complex64)
        T, D = arr.shape

        # P2 (위치·위상 채널 전용 — 이산 토큰 임베딩 DC 오프셋 0%!)
        pos_ang = np.linspace(0.0, 4.0 * math.pi, T, dtype=np.float32)[:, None]
        pos_wave = self.p2_pos.map_conformal(np.broadcast_to(1j * pos_ang, (T, D)))
        psi = (arr + np.float32(0.08) * pos_wave).astype(np.complex64)

        # P9 (선택적 비가환 SU(2) 세계 프레임 평행 이동)
        if world_alpha is not None:
            psi = self.p9_fiber.transport(psi, world_alpha)

        # P5 (O(T) 직교 Haar 웨이블릿 임계치 잡음 절단)
        psi_w = self.p5_wavelet.shrink_and_reconstruct(psi, thresh=0.12)

        # pre-RMSNorm + P4 (리우빌 에너지 보존 심플렉틱)
        rms = np.sqrt(np.mean(psi_w.real ** 2 + psi_w.imag ** 2, axis=-1, keepdims=True) + np.float32(1e-6))
        q_in = (psi_w.real / rms).astype(np.float32)
        p_in = (psi_w.imag / rms).astype(np.float32)
        q_out, p_out = self.p4_symp.forward(q_in, p_in)
        psi_s = (q_out + 1j * p_out).astype(np.complex64)

        # P7 (P3 직전 병렬 분기 OAM 위상 소용돌이 치유)
        n_grp = D // 8
        rings = psi_s.reshape(T, n_grp, 8)
        healed_rings, winding_ints = self.p7_vortex.heal_vortex(rings)
        psi_v = (np.float32(0.70) * psi_s + np.float32(0.30) * healed_rings.reshape(T, D)).astype(np.complex64)

        # P10 (질의 탐침 존재 시 가변 굴절률 n(t) 동적 광학 집속)
        n_field = np.ones((T,), dtype=np.float32)
        if query_probe is not None:
            psi_v, n_field, u_prob = self.p10_lens.focus_wave(psi_v, query_probe)
        else:
            en = np.sum(psi_v.real ** 2 + psi_v.imag ** 2, axis=-1).astype(np.float32) + np.float32(1e-6)
            u_prob = en / (np.sum(en) + np.float32(1e-8))

        # P3 (출력 경계 리만 구면 CP¹: NaN 0% · 남극 기권 ↔ 적도 ANC ↔ 북극 확신)
        sx, sy, sz = self.p3_riemann.to_riemann_sphere(psi_v)
        pool_re = np.sum(sx * u_prob[:, None], axis=0)
        pool_im = np.sum(sy * u_prob[:, None], axis=0)
        pool_sz = float(np.mean(sz * u_prob[:, None]) * T)

        # P11 (단자론 3계보 공유 우주 동시 사영)
        monad = self.p11_yoneda.monad_project_three_lineages(psi_v)

        return {
            "version": PRISM_FIELD_35_VERSION,
            "wave_out": psi_v,
            "riemann_vec": (pool_re + 1j * pool_im).astype(np.complex64),
            "riemann_sz": round(pool_sz, 5),
            "vortex_mean_winding": round(float(np.mean(np.abs(winding_ints))), 4),
            "optical_n_max": round(float(np.max(n_field)), 4),
            "monad_3lineage": monad,
        }

    def check_contradiction_sheaf(self, n_nodes: int, edges: List[Tuple[int, int, float]]) -> Dict[str, Any]:
        r"""P8 전용 기관: 외장 규칙 `0%`로 진술 그래프의 전역 모순($H^1 \neq 0$)을 즉시 판정한다."""
        return self.p8_sheaf.detect_obstruction(n_nodes, edges)


def verify_prism_field_35_numpy_smoke() -> Dict[str, Any]:
    r"""로컬 4GB PC에서 1초 만에 `Prism-Field 3.5 (v17.0)` 통합 런타임 전 기관 정상 작동을 검증한다."""
    rng = np.random.default_rng(202635)
    rt = PrismField35NumpyRuntime(d=64, seed=202635)
    T, D = 64, 64
    psi = (rng.standard_normal((T, D)) + 1j * rng.standard_normal((T, D))).astype(np.complex64)
    q = psi[23].copy()

    # 1) 정상 추론 + 동적 광학 집속
    out_norm = rt.forward_wave(psi, query_probe=q)
    # 2) 500× 극단 충격 NaN=0 & 리만 구면 봉인
    out_surge = rt.forward_wave(psi * np.float32(500.0), query_probe=q)
    surge_nan = int(np.sum(~np.isfinite(out_surge["riemann_vec"])))
    surge_norm = float(np.sqrt(np.mean(np.abs(out_surge["riemann_vec"]) ** 2)))
    # 3) P8 Sheaf 모순 탐지
    c_ok = rt.check_contradiction_sheaf(3, [(0, 1, +1.0), (1, 2, +1.0), (2, 0, +1.0)])
    c_bad = rt.check_contradiction_sheaf(3, [(0, 1, +1.0), (1, 2, +1.0), (2, 0, -1.0)])

    checks = {
        "pf35_normal_finite_and_lens_active": np.all(np.isfinite(out_norm["riemann_vec"])) and out_norm["optical_n_max"] > 1.5,
        "pf35_500x_surge_zero_nan_bounded": surge_nan == 0 and surge_norm <= 1.05,
        "pf35_p8_sheaf_contradiction_gate": (not c_ok["is_contradiction"]) and c_bad["is_contradiction"],
        "pf35_p11_monad_3lineage_present": all(k in out_norm["monad_3lineage"] for k in ("dami_monad", "ara_monad", "sia_monad")),
    }
    return {
        "version": PRISM_FIELD_35_VERSION,
        "all_passed": all(checks.values()),
        "passed": sum(checks.values()),
        "total": len(checks),
        "checks": checks,
        "metrics": {
            "normal_optical_n_max": out_norm["optical_n_max"],
            "normal_riemann_sz": out_norm["riemann_sz"],
            "surge_500x_nan": surge_nan,
            "surge_500x_riemann_rms": round(surge_norm, 5),
            "sheaf_consistent_E": c_ok["normalized_obstruction_energy"],
            "sheaf_contradiction_E": c_bad["normalized_obstruction_energy"],
        },
    }


# ======================================================================
# 2. PyTorch GPU/CPU 학습·평가 모델 (`PF 2.0 Control` vs `PF 3.5 / Dami v17.0`)
# ======================================================================

def build_dami_v170_torch_models(spec: PrismField35Spec, *, arch: str = "pf35"):
    r"""`arch='pf35'` (`Dami v17.0 / Prism-Field 3.5 Core Stack`) 또는
    `arch='pf20'` (`Dami v16.0 / Prism-Field 2.0` 동일 체급 기준선) PyTorch 모델을 생성한다.
    두 모델 모두 `0% Attention · 0% Softmax`이며 파라미터 체급(`~33M`)을 1:1 정합한다.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from coord_space.encoder.spatial_geometry_torch import (
        BaselineOTRWaveLayer,
        ConformalMultiOctaveExpMap,
        RiemannProjectiveMobiusLayer,
        SymplecticLeapfrogWaveLayer,
        _complex_rms_norm,
    )
    from coord_space.encoder.spatial_geometry_track2_torch import (
        FastWaveletOpticalLayer,
        TopologicalPhaseVortexLayer,
    )
    from coord_space.encoder.spatial_geometry_track3_torch import (
        RelationalOpticalLensLayer,
    )
    from coord_space.cross_lineage_fusion import compute_wireless_ach_ne_torch

    class ComplexFFNBlock(nn.Module):
        r"""PF 2.0 기준선 체급 매칭용 복소 FFN (`0% Attention · 0% Softmax`)."""

        def __init__(self, d: int, n_layers: int) -> None:
            super().__init__()
            self.w1_r = nn.Linear(d, d, bias=False)
            self.w1_i = nn.Linear(d, d, bias=False)
            self.w2_r = nn.Linear(d, d, bias=False)
            self.w2_i = nn.Linear(d, d, bias=False)
            self.scale = nn.Parameter(torch.tensor(0.25))
            std = 0.02 / math.sqrt(max(1.0, float(2 * n_layers)))
            for lin in (self.w1_r, self.w1_i, self.w2_r, self.w2_i):
                nn.init.normal_(lin.weight, 0.0, std)

        def forward(self, re: torch.Tensor, im: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            r0, i0 = _complex_rms_norm(re, im)
            hr = torch.tanh(self.w1_r(r0) - self.w1_i(i0))
            hi = torch.tanh(self.w1_r(i0) + self.w1_i(r0))
            s = torch.clamp(self.scale, 0.05, 0.75)
            return re + s * (self.w2_r(hr) - self.w2_i(hi)), im + s * (self.w2_r(hi) + self.w2_i(hr))

    class DamiPrismFieldModel(nn.Module):
        r"""통합 `Dami v17.0 (Prism-Field 3.5)` / `PF 2.0 Control` 이중 공진(Bi + Cross) 인코더 (`0% Attention · 0% Softmax`)."""

        def __init__(self, cfg: PrismField35Spec, mode: str) -> None:
            super().__init__()
            self.cfg = cfg
            self.mode = mode  # "pf35" or "pf20"
            D = int(cfg.wave_dim)
            L = int(cfg.n_layers)

            # 공유 복소 서브워드 어휘 임베딩 (MWM 헤드와 가중치 공유 가능!)
            self.emb_re = nn.Embedding(cfg.vocab_size, D, padding_idx=0)
            self.emb_im = nn.Embedding(cfg.vocab_size, D, padding_idx=0)
            self.role_re = nn.Embedding(cfg.n_roles, D)
            self.role_im = nn.Embedding(cfg.n_roles, D)
            nn.init.normal_(self.emb_re.weight, 0.0, 0.25)
            nn.init.normal_(self.emb_im.weight, 0.0, 0.25)
            self.emb_re.weight.data[0].zero_()
            self.emb_im.weight.data[0].zero_()
            nn.init.normal_(self.role_re.weight, 0.0, 0.08)
            nn.init.normal_(self.role_im.weight, 0.0, 0.08)

            # 국소 부정(ROLE_NEG=1) 위상 반전 게이트 (180° ANC 자연 학습 지원!)
            self.neg_rot_alpha = nn.Parameter(torch.tensor(0.85))

            # 위치 채널: PF 3.5 / v17.1은 P2 4-옥타브 등각 사상(위치 채널 전용!), PF 2.0은 단일 주파수
            self.pos_freq = nn.Parameter(torch.linspace(0.5, 6.0, D).view(1, 1, D))
            if mode in ("pf35", "pf35_v171"):
                self.p2_pos_map = ConformalMultiOctaveExpMap(D, n_octaves=cfg.n_octaves, log_radius_cap=0.5)
                self.pos_scale = nn.Parameter(torch.tensor(0.10))
                # 8층 교차 스택: 짝수층 = P5 웨이블릿 O(T) + G^(2), 홀수층 = pre-RMSNorm + P4 심플렉틱!
                self.wave_layers = nn.ModuleList()
                self.layer_kinds: List[str] = []
                for li in range(L):
                    if li % 2 == 0:
                        self.wave_layers.append(FastWaveletOpticalLayer(D, levels=cfg.wavelet_levels, use_g2=True))
                        self.layer_kinds.append("p5")
                    else:
                        self.wave_layers.append(SymplecticLeapfrogWaveLayer(D, n_layers=L, dt_init=0.22))
                        self.layer_kinds.append("p4")
                # P7 OAM 위상 소용돌이 (P3 직전 병렬 분기!)
                self.p7_vortex = TopologicalPhaseVortexLayer(D, ring_k=cfg.ring_k)
                self.p7_branch_gate = nn.Parameter(torch.tensor(0.25))
                # P3 리만 구면 CP¹ (출력 경계 봉인 + 남극 기권 ↔ 북극 확신)
                self.p3_out = RiemannProjectiveMobiusLayer(D)
                # P10 관계적 가변 굴절률 n(t) 광학 렌즈 (Question × Choice 교차 공진 2단 집속!)
                self.p10_lens1 = RelationalOpticalLensLayer(D)
                self.p10_lens2 = RelationalOpticalLensLayer(D)
                self.p3_cross = RiemannProjectiveMobiusLayer(D)
                # v17.1 (3계보 융합): 아라 Micro-Veto 앵커 + 시아 무선 ACh×NE 광학 변조 게이트 (0% Attention · 0% Softmax!)
                self.veto_pool_gate = nn.Parameter(torch.tensor(0.32))
                # 교차 판독 헤드 (0% Attention · 0% Softmax!)
                self.cross_head = nn.Sequential(
                    nn.Linear(D * 5, D),
                    nn.Tanh(),
                    nn.Linear(D, 1),
                )
            else:
                # PF 2.0 기준선 (v16.0 아키텍처, 동일 파라미터 체급 매칭!)
                self.p2_pos_map = None
                self.pos_scale = nn.Parameter(torch.tensor(0.15))
                self.wave_layers = nn.ModuleList([BaselineOTRWaveLayer(D, n_layers=L) for _ in range(L)])
                self.ffn_layers = nn.ModuleList([ComplexFFNBlock(D, n_layers=L) for _ in range(L)])
                self.layer_kinds = ["pf20"] * L
                self.p7_vortex = None
                self.p3_out = None
                self.p10_lens1 = None
                self.p10_lens2 = None
                # PF 2.0 결합 공진기(Question + [SEP] + Choice) 판독 헤드
                self.cross_head = nn.Sequential(
                    nn.Linear(D * 4, D),
                    nn.Tanh(),
                    nn.Linear(D, 1),
                )

            # 이중 Bi-Encoder + Cross 통합 스케일/게이트 (Gemma-2 소프트 캡 15.0)
            self.bi_logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
            self.comb_bi_w = nn.Parameter(torch.tensor(1.0))
            self.comb_cr_w = nn.Parameter(torch.tensor(1.0))
            self.mwm_proj_re = nn.Linear(D, D, bias=False)
            self.mwm_proj_im = nn.Linear(D, D, bias=False)

        def _encode_sequence(
            self,
            ids: torch.Tensor,
            roles: torch.Tensor,
            valid: torch.Tensor,
            *,
            channel_noise_sigma: float = 0.0,
            input_scale: float = 1.0,
            return_trace: bool = False,
        ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Dict[str, Any]]:
            B, T = ids.shape
            v_mask = valid.float().unsqueeze(-1)

            re = self.emb_re(ids).float() + self.role_re(roles).float()
            im = self.emb_im(ids).float() + self.role_im(roles).float()

            # 국소 부정어(role == 1)에 위상 반전 힌트 부여 (전역 패리티 폭탄 없이 국소 스코프만!)
            is_neg = (roles == 1).float().unsqueeze(-1)
            if is_neg.any():
                # 부정어 바로 인접(+/-1) 및 자체에 부드러운 국소 위상 반전 시드
                neg_a = torch.clamp(self.neg_rot_alpha, 0.0, 1.0)
                sgn = 1.0 - 2.0 * neg_a * is_neg
                re = re * sgn
                im = im * sgn

            # 위치 채널: PF 3.5 / v17.1은 P2 4-옥타브 등각 사상(연속 위치 채널 전용!), PF 2.0은 단일 위상
            pos = torch.linspace(0.0, 4.0 * math.pi, T, device=ids.device, dtype=torch.float32).view(1, T, 1)
            ps = torch.clamp(self.pos_scale, 0.01, 0.35)
            if self.mode in ("pf35", "pf35_v171") and self.p2_pos_map is not None:
                p_x = torch.zeros((1, T, self.cfg.wave_dim), device=ids.device, dtype=torch.float32)
                p_y = pos * self.pos_freq.float() * 0.25
                pr, pi = self.p2_pos_map.map_conformal(p_x, p_y)
                re = re + ps * pr
                im = im + ps * pi
            else:
                re = re + ps * torch.cos(pos * self.pos_freq.float() * 0.25)
                im = im + ps * torch.sin(pos * self.pos_freq.float() * 0.25)

            if input_scale != 1.0:
                re = re * float(input_scale)
                im = im * float(input_scale)
            if channel_noise_sigma > 0.0:
                re = re + torch.randn_like(re) * float(channel_noise_sigma)
                im = im + torch.randn_like(im) * float(channel_noise_sigma)

            re = re * v_mask
            im = im * v_mask

            trace: Dict[str, Any] = {"layer_rms": [], "layer_delta": []}
            for li, (ly, kind) in enumerate(zip(self.wave_layers, self.layer_kinds)):
                r_in, i_in = re, im
                if kind == "p5":
                    if self.mode == "pf35_v171":
                        re_n, im_n = _complex_rms_norm(re, im)
                        re, im = ly(re_n, im_n)
                    else:
                        re, im = ly(re, im)
                elif kind == "p4":
                    # Track 1 발견 ①: pre-RMSNorm + P4 심플렉틱 (0.05× 속삭임 보존 + 16L 활력 3×!)
                    re_n, im_n = _complex_rms_norm(re, im)
                    re, im = ly(re_n, im_n)
                else:
                    re, im = ly(re, im)
                    re, im = self.ffn_layers[li](re, im)
                re = re * v_mask
                im = im * v_mask
                if return_trace:
                    with torch.no_grad():
                        cur_rms = float(torch.sqrt((re.pow(2) + im.pow(2)).mean() + 1e-12).item())
                        dn = float(torch.sqrt(((re - r_in).pow(2) + (im - i_in).pow(2)).sum() + 1e-12).item())
                        dd = float(torch.sqrt((r_in.pow(2) + i_in.pow(2)).sum() + 1e-12).item())
                        trace["layer_rms"].append(round(cur_rms, 4))
                        trace["layer_delta"].append(round(dn / max(dd, 1e-8), 4))

            sz_field: Optional[torch.Tensor] = None
            if self.mode in ("pf35", "pf35_v171"):
                # P7 OAM 위상 소용돌이 (P3 직전 병렬 분기 — 노이즈·위상 표류 방패!)
                vr, vi = self.p7_vortex(re, im)
                vg = torch.clamp(self.p7_branch_gate, 0.0, 0.65)
                re = (re + vg * vr) * v_mask
                im = (im + vg * vi) * v_mask
                # P3 출력 경계 리만 구면 CP¹
                re, im, sz_field = self.p3_out(re, im)
                re = re * v_mask
                im = im * v_mask

            return re, im, sz_field, trace

        def encode_text_vec(
            self,
            ids: torch.Tensor,
            roles: torch.Tensor,
            c_mask: torch.Tensor,
            valid: torch.Tensor,
            *,
            channel_noise_sigma: float = 0.0,
            input_scale: float = 1.0,
            return_trace: bool = False,
        ) -> Any:
            with torch.amp.autocast(device_type=ids.device.type, enabled=False):
                re, im, sz, trace = self._encode_sequence(
                    ids, roles, valid,
                    channel_noise_sigma=channel_noise_sigma,
                    input_scale=input_scale,
                    return_trace=return_trace,
                )
                en = (re.pow(2) + im.pow(2)).sum(dim=-1) * valid.float() + 1e-6 * valid.float()
                w = (en / (en.sum(dim=-1, keepdim=True) + 1e-8)).unsqueeze(-1)
                pr = (re * w).sum(dim=1)
                pi = (im * w).sum(dim=1)
                if self.mode == "pf35_v171":
                    # [아라 Micro-Veto + 시아 무선 NE 이식, 0% Attention · 0% Softmax]
                    # 핵심 단서(부정/예외/숫자/규칙) Born 에너지 앵커를 별도 보존 후 무선 NE 강도로 합성!
                    _, ne = compute_wireless_ach_ne_torch(roles, valid)
                    vm_veto = (((roles == 1) | (roles == 2) | (roles == 3) | (roles == 4)).float() * valid.float())
                    has_v = (vm_veto.sum(dim=-1, keepdim=True) > 0.5).float()
                    en_v = (re.pow(2) + im.pow(2)).sum(dim=-1) * vm_veto + 1e-6 * vm_veto
                    w_v = (en_v / (en_v.sum(dim=-1, keepdim=True) + 1e-8)).unsqueeze(-1)
                    vg = torch.clamp(self.veto_pool_gate, 0.05, 0.65) * (0.75 + 0.65 * ne.unsqueeze(-1)) * has_v
                    pr = pr + vg * (re * w_v).sum(dim=1)
                    pi = pi + vg * (im * w_v).sum(dim=1)
                vec = torch.cat([pr, pi], dim=-1)
                vec = F.normalize(vec, dim=-1)
                if return_trace:
                    return vec, trace, (sz * w).sum(dim=1).mean(dim=-1) if sz is not None else None
                return vec

        def mwm_loss(self, ids: torch.Tensor, roles: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
            r"""15% Masked Wave Modeling (어휘 임베딩·파동층 고밀도 학습, 0% Softmax over sequence — 어휘 CE만 표준 학습용)."""
            with torch.amp.autocast(device_type=ids.device.type, enabled=False):
                mask = (valid > 0.5) & (ids >= 16) & (torch.rand_like(valid.float()) < 0.15)
                if not mask.any():
                    return torch.tensor(0.0, device=ids.device)
                masked_ids = torch.where(mask, torch.full_like(ids, 4), ids)
                re, im, _, _ = self._encode_sequence(masked_ids, roles, valid)
                # 마스킹된 위치의 복소 파동을 타깃 토큰 복소 임베딩과 대조 (배치 내 음샘플 대조 — 초고속!)
                sel_r = self.mwm_proj_re(re[mask])
                sel_i = self.mwm_proj_im(im[mask])
                pred = F.normalize(torch.cat([sel_r, sel_i], dim=-1), dim=-1)
                tgt_ids = ids[mask]
                if len(tgt_ids) > 128:
                    perm = torch.randperm(len(tgt_ids), device=ids.device)[:128]
                    pred = pred[perm]
                    tgt_ids = tgt_ids[perm]
                tgt = F.normalize(torch.cat([self.emb_re(tgt_ids).float(), self.emb_im(tgt_ids).float()], dim=-1), dim=-1)
                logits = torch.matmul(pred, tgt.T) * 10.0
                return F.cross_entropy(logits, torch.arange(len(tgt_ids), device=ids.device))

        def score_cross_pairs(
            self,
            q_ids: torch.Tensor,
            q_roles: torch.Tensor,
            q_valid: torch.Tensor,
            c_ids: torch.Tensor,
            c_roles: torch.Tensor,
            c_valid: torch.Tensor,
            pair_ids: Optional[torch.Tensor] = None,
            pair_roles: Optional[torch.Tensor] = None,
            pair_cmask: Optional[torch.Tensor] = None,
            pair_valid: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, Dict[str, Any]]:
            r"""질문 × 선지 교차 공진 점수 (`0% Attention · 0% Softmax`, Gemma-2 소프트 캡 ±15.0):
              - **`PF 3.5 (v17.0)`**: 선지 파동이 **P10 가변 굴절률 $n(t)$ 광학 렌즈**로 질문 지문(`T=384`) 속 핵심 근거에 동적 집속 + **P3 리만 구면** 확신/기권 판독!
              - **`PF 2.0 (Control)`**: 기존 다미 `v16.0` 방식의 `[Q] [SEP] [C]` 결합 공진기 `[C]` 구간 Born 풀링!
            """
            with torch.amp.autocast(device_type=q_ids.device.type, enabled=False):
                if self.mode in ("pf35", "pf35_v171"):
                    qr, qi, q_sz, _ = self._encode_sequence(q_ids, q_roles, q_valid)
                    cr, ci, c_sz, _ = self._encode_sequence(c_ids, c_roles, c_valid)
                    c_en = (cr.pow(2) + ci.pow(2)).sum(dim=-1) * c_valid.float() + 1e-6 * c_valid.float()
                    c_w = (c_en / (c_en.sum(dim=-1, keepdim=True) + 1e-8)).unsqueeze(-1)
                    cp_r = (cr * c_w).sum(dim=1, keepdim=True)
                    cp_i = (ci * c_w).sum(dim=1, keepdim=True)

                    fr, fi, n1 = self.p10_lens1(qr, qi, query_re=cp_r, query_im=cp_i)
                    fr = fr * q_valid.float().unsqueeze(-1)
                    fi = fi * q_valid.float().unsqueeze(-1)
                    fr, fi, n2 = self.p10_lens2(fr, fi, query_re=cp_r, query_im=cp_i)
                    fr = fr * q_valid.float().unsqueeze(-1)
                    fi = fi * q_valid.float().unsqueeze(-1)
                    fr, fi, f_sz = self.p3_cross(fr, fi)

                    # v17.1: 시아 무선 ACh(굴절률 집중 지수 변조) + 아라 Micro-Veto 단서 가중치 (0% Softmax!)
                    if self.mode == "pf35_v171":
                        ach, ne = compute_wireless_ach_ne_torch(q_roles, q_valid)
                        veto_boost = 1.0 + (0.65 * ne.unsqueeze(-1)) * (((q_roles == 1) | (q_roles == 2) | (q_roles == 3) | (q_roles == 4)).float())
                        u_opt = (((n2.pow(2) - 1.0).pow(2) * (0.75 + 0.60 * ach.unsqueeze(-1))) + 1e-4) * veto_boost * q_valid.float()
                    else:
                        u_opt = ((n2.pow(2) - 1.0).pow(2) + 1e-4) * q_valid.float()
                    w_opt = (u_opt / (u_opt.sum(dim=-1, keepdim=True) + 1e-8)).unsqueeze(-1)
                    ev_r = (fr * w_opt).sum(dim=1)
                    ev_i = (fi * w_opt).sum(dim=1)
                    ev_sz = (f_sz * w_opt).sum(dim=1)

                    c_vec_r = cp_r.squeeze(1)
                    c_vec_i = cp_i.squeeze(1)
                    # 복소 간섭 공명항 (Re(ev * conj(c)) = 동위상 +1 / 180° ANC -1!) + 위상차
                    inter_r = ev_r * c_vec_r + ev_i * c_vec_i
                    inter_i = ev_i * c_vec_r - ev_r * c_vec_i
                    feat = torch.cat([ev_r, ev_i, inter_r, inter_i, ev_sz], dim=-1)
                    raw_logit = self.cross_head(feat).squeeze(-1)
                    logit = 15.0 * torch.tanh(raw_logit / 15.0)
                    return logit, {"n_max": float(n2.detach().max().item()), "sz_mean": float(ev_sz.detach().mean().item())}
                else:
                    assert pair_ids is not None and pair_roles is not None and pair_cmask is not None and pair_valid is not None
                    pr, pi, _, _ = self._encode_sequence(pair_ids, pair_roles, pair_valid)
                    # [C] 선지 구간 Born 풀링 + 전체 문맥 Born 풀링 결합
                    cm = pair_cmask.float() * pair_valid.float()
                    qm = (1.0 - pair_cmask.float()) * pair_valid.float()
                    en_all = (pr.pow(2) + pi.pow(2)).sum(dim=-1)
                    w_c = ((en_all * cm + 1e-6 * cm) / ((en_all * cm + 1e-6 * cm).sum(dim=-1, keepdim=True) + 1e-8)).unsqueeze(-1)
                    w_q = ((en_all * qm + 1e-6 * qm) / ((en_all * qm + 1e-6 * qm).sum(dim=-1, keepdim=True) + 1e-8)).unsqueeze(-1)
                    cr_p, ci_p = (pr * w_c).sum(dim=1), (pi * w_c).sum(dim=1)
                    qr_p, qi_p = (pr * w_q).sum(dim=1), (pi * w_q).sum(dim=1)
                    inter_r = qr_p * cr_p + qi_p * ci_p
                    inter_i = qi_p * cr_p - qr_p * ci_p
                    feat = torch.cat([cr_p, ci_p, inter_r, inter_i], dim=-1)
                    raw_logit = self.cross_head(feat).squeeze(-1)
                    logit = 15.0 * torch.tanh(raw_logit / 15.0)
                    return logit, {}

        def score_cross_broadcast(
            self,
            q_ids: torch.Tensor,
            q_roles: torch.Tensor,
            q_valid: torch.Tensor,
            c_ids: torch.Tensor,
            c_roles: torch.Tensor,
            c_valid: torch.Tensor,
            q_exp_idx: torch.Tensor,
        ) -> Tuple[torch.Tensor, Dict[str, Any]]:
            r"""`PF 3.5` 전용 초고속 1× 지문 인코딩 + `P10` 광학 렌즈 브로드캐스트 교차 공진 (학습·평가 100% 동일 경로!)."""
            with torch.amp.autocast(device_type=q_ids.device.type, enabled=False):
                qr_p, qi_p, _, _ = self._encode_sequence(q_ids, q_roles, q_valid)
                cr_p, ci_p, _, _ = self._encode_sequence(c_ids, c_roles, c_valid)
                c_en = (cr_p.pow(2) + ci_p.pow(2)).sum(dim=-1) * c_valid.float() + 1e-6 * c_valid.float()
                c_w = (c_en / (c_en.sum(dim=-1, keepdim=True) + 1e-8)).unsqueeze(-1)
                cp_r = (cr_p * c_w).sum(dim=1, keepdim=True)
                cp_i = (ci_p * c_w).sum(dim=1, keepdim=True)

                qr_e = qr_p[q_exp_idx]
                qi_e = qi_p[q_exp_idx]
                qv_e = q_valid[q_exp_idx].float()
                qrol_e = q_roles[q_exp_idx]
                fr, fi, _ = self.p10_lens1(qr_e, qi_e, query_re=cp_r, query_im=cp_i)
                fr = fr * qv_e.unsqueeze(-1); fi = fi * qv_e.unsqueeze(-1)
                fr, fi, n2 = self.p10_lens2(fr, fi, query_re=cp_r, query_im=cp_i)
                fr = fr * qv_e.unsqueeze(-1); fi = fi * qv_e.unsqueeze(-1)
                fr, fi, f_sz = self.p3_cross(fr, fi)

                if self.mode == "pf35_v171":
                    ach, ne = compute_wireless_ach_ne_torch(qrol_e, qv_e)
                    veto_boost = 1.0 + (0.65 * ne.unsqueeze(-1)) * (((qrol_e == 1) | (qrol_e == 2) | (qrol_e == 3) | (qrol_e == 4)).float())
                    u_opt = (((n2.pow(2) - 1.0).pow(2) * (0.75 + 0.60 * ach.unsqueeze(-1))) + 1e-4) * veto_boost * qv_e
                else:
                    u_opt = ((n2.pow(2) - 1.0).pow(2) + 1e-4) * qv_e
                w_opt = (u_opt / (u_opt.sum(dim=-1, keepdim=True) + 1e-8)).unsqueeze(-1)
                ev_r = (fr * w_opt).sum(dim=1)
                ev_i = (fi * w_opt).sum(dim=1)
                ev_sz = (f_sz * w_opt).sum(dim=1)

                cvr, cvi = cp_r.squeeze(1), cp_i.squeeze(1)
                inter_r = ev_r * cvr + ev_i * cvi
                inter_i = ev_i * cvr - ev_r * cvi
                feat = torch.cat([ev_r, ev_i, inter_r, inter_i, ev_sz], dim=-1)
                raw_logit = self.cross_head(feat).squeeze(-1)
                logit = 15.0 * torch.tanh(raw_logit / 15.0)
                return logit, {"n_max": float(n2.detach().max().item()), "sz_mean": float(ev_sz.detach().mean().item())}

        def combine_bi_and_cross(self, bi_cos: torch.Tensor, cross_logit: torch.Tensor) -> torch.Tensor:
            w_b = torch.clamp(self.comb_bi_w, 0.1, 4.0)
            w_c = torch.clamp(self.comb_cr_w, 0.1, 4.0)
            s_b = torch.clamp(self.bi_logit_scale.float().exp(), 2.0, 20.0)
            return w_b * (bi_cos.float() * s_b) + w_c * cross_logit.float()

    return DamiPrismFieldModel(spec, mode=arch)
