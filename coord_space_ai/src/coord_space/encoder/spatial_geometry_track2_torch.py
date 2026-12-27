r"""Prism-Field 3.0 — Track 2 공간·기하·위상 변환 연산자 (PyTorch CUDA/CPU 학습·조합 검증용, `0% Attention · 0% Softmax`).

`docs/DAMI_SPATIAL_GEOMETRY_UPGRADE_ROADMAP.md`의 Track 2 4대 공간 변환(`P5 ~ P8`)과
Track 1 채택 드림팀(`pre-RMSNorm + P3 리만 CP¹ + P4 심플렉틱`)의 결합 아키텍처를 구현한다.
- **P5 (`FastWaveletOpticalLayer`)**: 순수 $O(T)$ 직교 Haar 웨이블릿 다중해상도 + Donoho–Johnstone 연성 임계치 잡음 절단 + $O(T)$ 광학 2차 교차 간섭($G^{(2)}$).
- **P6 (`HyperbolicPoincareTriCurvatureLayer`)**: 푸앵카레 공(`-1` 쌍곡) + 유클리드(`0`) + 리만 구면(`+1`) 3대 상수곡률 곱공간 & 비가환 뫼비우스 계층 누적기.
- **P7 (`TopologicalPhaseVortexLayer`)**: 닫힌 `K`-고리 정수 감김수($W \in \mathbb{Z}$) 솔리톤 보호층 & 위상 융합 대수(`STE` 미분 가능).
- **P8 (`NeuralCellularSheafLayer`)**: 대수적 위상학 `O(2)` 제한 사상 기반 정규화 `Sheaf Laplacian` 확산 + $H^1$ 전역 모순 에너지 탐지층.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from coord_space.encoder.spatial_geometry_torch import (
    BaselineOTRWaveLayer,
    RiemannProjectiveMobiusLayer,
    SymplecticLeapfrogWaveLayer,
    _complex_rms_norm,
)


def _seq_level_rms_norm(re: torch.Tensor, im: torch.Tensor, eps: float = 1e-6) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""시퀀스 전체 평균 RMS로만 정규화하여 토큰 간 에너지 대비(핵심 신호 vs 잡음 바닥)를 100% 보존한다."""
    mag2 = (re.float().pow(2) + im.float().pow(2)).mean(dim=(1, 2), keepdim=True)
    inv = torch.rsqrt(mag2 + eps).to(re.dtype)
    return re * inv, im * inv


# ----------------------------------------------------------------------
# P5: Fast Multi-Resolution Wavelet O(T) + Optical G^(2) Cross-Interference
# ----------------------------------------------------------------------

class FastWaveletOpticalLayer(nn.Module):
    r"""P5 (`Fast Wavelet O(T)`): FFT `0%`, Attention `0%`, Softmax `0%` 순수 $O(T)$ 직교 Haar 다중해상도 + 임계치 잡음 절단."""

    def __init__(self, d: int, *, levels: int = 3, use_g2: bool = True) -> None:
        super().__init__()
        self.d = int(d)
        self.levels = int(max(1, levels))
        self.use_g2 = bool(use_g2)
        self.inv_sqrt2 = 1.0 / math.sqrt(2.0)

        # 스케일별 학습 가능 임계치(잡음 절단) 및 위상 회전
        self.det_thresh_raw = nn.Parameter(torch.full((self.levels, d), -1.2))
        self.det_phase = nn.Parameter(torch.zeros(self.levels, d))
        self.det_gain = nn.Parameter(torch.ones(self.levels, d))
        self.approx_phase = nn.Parameter(torch.zeros(d))
        self.approx_gain = nn.Parameter(torch.ones(d))

        # 국소 현미경(인접 돌발 신호 포착용 Depthwise Conv3) + 희소 G^(2) 임계치
        self.local_re = nn.Conv1d(d, d, kernel_size=3, padding=1, groups=d)
        self.local_im = nn.Conv1d(d, d, kernel_size=3, padding=1, groups=d)
        self.sparse_gate = nn.Linear(d * 2, 1)
        nn.init.zeros_(self.sparse_gate.weight)
        nn.init.constant_(self.sparse_gate.bias, -0.5)

        if self.use_g2:
            self.g2_proj_re = nn.Linear(d, d, bias=False)
            self.g2_proj_im = nn.Linear(d, d, bias=False)
            self.g2_out_re = nn.Linear(d, d, bias=False)
            self.g2_out_im = nn.Linear(d, d, bias=False)
            self.g2_scale = nn.Parameter(torch.tensor(0.35))

        self.mix_re = nn.Linear(d, d, bias=False)
        self.mix_im = nn.Linear(d, d, bias=False)
        self.res_scale = nn.Parameter(torch.tensor(0.45))

    def dwt_exact(
        self, re: torch.Tensor, im: torch.Tensor
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], List[Tuple[torch.Tensor, torch.Tensor]], int]:
        r"""정확 직교 Haar DWT (속도 $O(T)$, 파르세발 에너지 보존)."""
        B, T, D = re.shape
        mult = 1 << self.levels
        pad = (mult - (T % mult)) % mult
        if pad > 0:
            re = F.pad(re, (0, 0, 0, pad))
            im = F.pad(im, (0, 0, 0, pad))
        cr, ci = re, im
        details: List[Tuple[torch.Tensor, torch.Tensor]] = []
        s = self.inv_sqrt2
        for _ in range(self.levels):
            r_pair = cr.view(B, -1, 2, D)
            i_pair = ci.view(B, -1, 2, D)
            ar = (r_pair[:, :, 0] + r_pair[:, :, 1]) * s
            ai = (i_pair[:, :, 0] + i_pair[:, :, 1]) * s
            dr = (r_pair[:, :, 0] - r_pair[:, :, 1]) * s
            di = (i_pair[:, :, 0] - i_pair[:, :, 1]) * s
            details.append((dr, di))
            cr, ci = ar, ai
        return (cr, ci), details, T

    def idwt_exact(
        self,
        approx: Tuple[torch.Tensor, torch.Tensor],
        details: List[Tuple[torch.Tensor, torch.Tensor]],
        orig_t: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""정확 가역 역 Haar IDWT."""
        cr, ci = approx
        B, _, D = cr.shape
        s = self.inv_sqrt2
        for dr, di in reversed(details):
            er = (cr + dr) * s
            or_ = (cr - dr) * s
            ei = (ci + di) * s
            oi = (ci - di) * s
            cr = torch.stack([er, or_], dim=2).reshape(B, -1, D)
            ci = torch.stack([ei, oi], dim=2).reshape(B, -1, D)
        return cr[:, :orig_t, :], ci[:, :orig_t, :]

    def forward(self, re: torch.Tensor, im: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        r0, i0 = _seq_level_rms_norm(re, im)
        # 1) 순수 O(T) 다중해상도 Haar DWT
        (ar, ai), details, orig_t = self.dwt_exact(r0, i0)

        # 2) 스케일별 Donoho-Johnstone 연성 임계치 잡음 절단 + 위상 회전
        proc_details: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for j, (dr, di) in enumerate(details):
            tau = F.softplus(self.det_thresh_raw[j]).view(1, 1, self.d) * 0.5
            mag = torch.sqrt(dr.pow(2) + di.pow(2) + 1e-8)
            shrink = F.relu(mag - tau) / (mag + 1e-8)
            g = torch.clamp(self.det_gain[j], 0.1, 2.5).view(1, 1, self.d)
            ph = self.det_phase[j].view(1, 1, self.d)
            c, sn = torch.cos(ph), torch.sin(ph)
            sr, si = dr * shrink * g, di * shrink * g
            proc_details.append((sr * c - si * sn, sr * sn + si * c))

        ag = torch.clamp(self.approx_gain, 0.1, 2.5).view(1, 1, self.d)
        aph = self.approx_phase.view(1, 1, self.d)
        ac, asn = torch.cos(aph), torch.sin(aph)
        ar2 = (ar * ac - ai * asn) * ag
        ai2 = (ar * asn + ai * ac) * ag

        # 3) 순수 O(T) IDWT 복원 + 국소 현미경
        wr, wi = self.idwt_exact((ar2, ai2), proc_details, orig_t)
        wr = wr + 0.35 * self.local_re(wr.transpose(1, 2)).transpose(1, 2)
        wi = wi + 0.35 * self.local_im(wi.transpose(1, 2)).transpose(1, 2)

        # 4) O(T) 희소 광학 2차 교차 간섭 G^(2): 배경 잡음은 0으로 절단하고 생존한 핵심 파동쌍의 정확 곱(A*B)을 O(T)로 생성!
        if self.use_g2:
            # 비-Softmax 독립 시그모이드 희소 필터 (핵심 토큰만 통과)
            sal = torch.sigmoid(self.sparse_gate(torch.cat([wr, wi], dim=-1)))
            sal_sparse = F.relu(sal - 0.35) / 0.65  # 임계치 미만 잡음은 정확 0.0으로 절단!
            pr = self.g2_proj_re(wr) - self.g2_proj_im(wi)
            pi = self.g2_proj_re(wi) + self.g2_proj_im(wr)
            sr_t = pr * sal_sparse
            si_t = pi * sal_sparse
            # (Σ z_t)^2 - Σ (z_t^2) = 2 Σ_{t1<t2} z_{t1} z_{t2} (순수 O(T)!)
            sum_r = sr_t.sum(dim=1, keepdim=True)
            sum_i = si_t.sum(dim=1, keepdim=True)
            sq_sum_r = sum_r * sum_r - sum_i * sum_i
            sq_sum_i = 2.0 * sum_r * sum_i
            sum_sq_r = (sr_t * sr_t - si_t * si_t).sum(dim=1, keepdim=True)
            sum_sq_i = (2.0 * sr_t * si_t).sum(dim=1, keepdim=True)
            g2_r = 0.5 * (sq_sum_r - sum_sq_r)
            g2_i = 0.5 * (sq_sum_i - sum_sq_i)
            # 켤레 차주파수 간섭도 포함하여 위상차/부호 반전 모두 보존
            g2_out_r = torch.tanh(self.g2_out_re(g2_r))
            g2_out_i = torch.tanh(self.g2_out_im(g2_i))
            gs = torch.clamp(self.g2_scale, 0.05, 1.0)
            wr = wr + gs * g2_out_r
            wi = wi + gs * g2_out_i

        s = torch.clamp(self.res_scale, 0.05, 0.90)
        out_re = re + s * torch.tanh(self.mix_re(wr))
        out_im = im + s * torch.tanh(self.mix_im(wi))
        return out_re, out_im


# ----------------------------------------------------------------------
# P6: Hyperbolic Geometry (Poincaré Ball, Curvature -c) & 3-Curvature Manifold
# ----------------------------------------------------------------------

class HyperbolicPoincareTriCurvatureLayer(nn.Module):
    r"""P6 (`Hyperbolic Poincaré Ball` `-1` + `Euclidean 0` + `Spherical +1` 3곡률 곱공간, `0% Attention`)."""

    def __init__(self, d: int, *, c_init: float = 1.0, tri_curvature: bool = True) -> None:
        super().__init__()
        self.d = int(d)
        self.tri_curvature = bool(tri_curvature)
        self.c_raw = nn.Parameter(torch.tensor(math.log(math.exp(c_init) - 1.0)))
        self.eps = 1e-4

        self.tan_proj = nn.Linear(d * 2, d)
        self.depth_gate = nn.Linear(d * 2, 1)
        self.bias_h = nn.Parameter(torch.randn(d) * 0.05)
        self.out_re = nn.Linear(d, d, bias=False)
        self.out_im = nn.Linear(d, d, bias=False)
        if self.tri_curvature:
            self.sph = RiemannProjectiveMobiusLayer(d)
            self.curv_mix = nn.Parameter(torch.tensor([0.35, 0.30, 0.35]))  # [hyp -1, euc 0, sph +1]
        self.res_scale = nn.Parameter(torch.tensor(0.45))

    @property
    def curvature(self) -> torch.Tensor:
        return torch.clamp(F.softplus(self.c_raw), 0.1, 4.0)

    def project_ball(self, x: torch.Tensor) -> torch.Tensor:
        c = self.curvature
        sqrt_c = torch.sqrt(c)
        max_nrm = (1.0 - self.eps) / sqrt_c
        nrm = torch.sqrt(x.pow(2).sum(dim=-1, keepdim=True) + 1e-12)
        factor = torch.clamp(max_nrm / nrm, max=1.0)
        return x * factor

    def exp_map_0(self, v: torch.Tensor) -> torch.Tensor:
        c = self.curvature
        sqrt_c = torch.sqrt(c)
        nrm = torch.sqrt(v.pow(2).sum(dim=-1, keepdim=True) + 1e-12)
        sc_nrm = torch.clamp(sqrt_c * nrm, min=1e-6, max=12.0)
        return self.project_ball(torch.tanh(sc_nrm) * v / sc_nrm)

    def log_map_0(self, x: torch.Tensor) -> torch.Tensor:
        x = self.project_ball(x)
        c = self.curvature
        sqrt_c = torch.sqrt(c)
        nrm = torch.sqrt(x.pow(2).sum(dim=-1, keepdim=True) + 1e-12)
        sc_nrm = torch.clamp(sqrt_c * nrm, min=1e-6, max=1.0 - self.eps)
        return torch.atanh(sc_nrm) * x / sc_nrm

    def mobius_add(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = self.project_ball(x)
        y = self.project_ball(y)
        c = self.curvature
        x2 = x.pow(2).sum(dim=-1, keepdim=True)
        y2 = y.pow(2).sum(dim=-1, keepdim=True)
        xy = (x * y).sum(dim=-1, keepdim=True)
        num = (1.0 + 2.0 * c * xy + c * y2) * x + (1.0 - c * x2) * y
        den = torch.clamp(1.0 + 2.0 * c * xy + (c * c) * x2 * y2, min=1e-5)
        return self.project_ball(num / den)

    def einstein_midpoint(self, x: torch.Tensor) -> torch.Tensor:
        r"""로렌츠 인자 $\gamma_t = 1/(1 - c\|x_t\|^2)$ 가중 쌍곡 중점 (`0% Softmax` 계층 풀링)."""
        c = self.curvature
        x = self.project_ball(x)
        x2 = x.pow(2).sum(dim=-1, keepdim=True)
        gamma = 1.0 / torch.clamp(1.0 - c * x2, min=self.eps)
        w = gamma / (gamma.sum(dim=1, keepdim=True) + 1e-8)
        return self.project_ball((x * w).sum(dim=1, keepdim=True))

    def forward(self, re: torch.Tensor, im: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        r0, i0 = _complex_rms_norm(re, im)
        feat = torch.cat([r0, i0], dim=-1)

        # 계층 깊이 누적기 (중첩 괄호/트리 깊이가 깊을수록 쌍곡 경계 ||x||->1로 지수 확장!)
        d_step = torch.tanh(self.depth_gate(feat))
        depth_acc = torch.cumsum(d_step, dim=1) * 0.25
        v_tan = torch.tanh(self.tan_proj(feat)) * (0.6 + torch.sigmoid(depth_acc))

        # 푸앵카레 공 사상 + 비가환 뫼비우스 계층 결합 + 로렌츠 쌍곡 중점 문맥
        h_node = self.exp_map_0(v_tan)
        h_bias = self.exp_map_0(self.bias_h.view(1, 1, -1))
        h_shifted = self.mobius_add(h_node, h_bias)
        h_mid = self.einstein_midpoint(h_shifted)
        h_hier = self.mobius_add(h_mid, h_shifted)
        v_out = self.log_map_0(h_hier)

        hyp_r = torch.tanh(self.out_re(v_out))
        hyp_i = torch.tanh(self.out_im(v_out))

        if self.tri_curvature:
            sph_r, sph_i, _ = self.sph(r0, i0)
            w = torch.sigmoid(self.curv_mix)
            w = w / (w.sum() + 1e-8)
            comb_r = w[0] * hyp_r + w[1] * r0 + w[2] * sph_r
            comb_i = w[0] * hyp_i + w[1] * i0 + w[2] * sph_i
        else:
            comb_r, comb_i = hyp_r, hyp_i

        s = torch.clamp(self.res_scale, 0.05, 0.90)
        return re + s * comb_r, im + s * comb_i


# ----------------------------------------------------------------------
# P7: Topological Phase Vortex / Winding Number Discrete Protector
# ----------------------------------------------------------------------

class TopologicalPhaseVortexLayer(nn.Module):
    r"""P7 (`Topological Phase Vortex / OAM Winding Number`): 닫힌 `K`-고리 궤도각운동량(OAM) 정수 감김수($W \in \mathbb{Z}$) 솔리톤 보호층 (`0% Attention · 0% Softmax`)."""

    def __init__(self, d: int, *, ring_k: int = 8) -> None:
        super().__init__()
        assert d % ring_k == 0, f"wave_dim({d}) must be divisible by ring_k({ring_k})"
        self.d = int(d)
        self.ring_k = int(ring_k)
        self.n_groups = d // ring_k
        half = ring_k // 2
        site = torch.arange(ring_k, dtype=torch.float32)
        modes = torch.arange(-half + 1, half + 1, dtype=torch.float32)  # (K,)
        ang = 2.0 * math.pi * modes.unsqueeze(1) * site.unsqueeze(0) / float(ring_k)
        self.register_buffer("site_idx", site)
        self.register_buffer("modes", modes)
        self.register_buffer("basis_re", torch.cos(ang) / float(ring_k))   # (K_m, K)
        self.register_buffer("basis_im", -torch.sin(ang) / float(ring_k))  # conj: e^{-i 2πmk/K}
        self.heal_blend = nn.Parameter(torch.tensor(0.65))
        # OAM 모드 Born 확률 스펙트럼(G * K) + 감김수 투영
        self.spec_proj_re = nn.Linear(d, d)
        self.spec_proj_im = nn.Linear(d, d)
        self.res_scale = nn.Parameter(torch.tensor(0.45))

    def oam_born_spectrum(self, re: torch.Tensor, im: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""각 고리 그룹(`G = D // K`)의 직교 OAM 모드 계수 및 Born 확률 스펙트럼(`0% Softmax`) 산출."""
        B, T, D = re.shape
        rg = re.view(B, T, self.n_groups, self.ring_k)
        ig = im.view(B, T, self.n_groups, self.ring_k)
        br = self.basis_re.to(re.dtype)
        bi = self.basis_im.to(re.dtype)
        # C_m = (1/K) Σ_k (rg + i ig)(br + i bi)
        cr = torch.einsum("btgk,mk->btgm", rg, br) - torch.einsum("btgk,mk->btgm", ig, bi)
        ci = torch.einsum("btgk,mk->btgm", rg, bi) + torch.einsum("btgk,mk->btgm", ig, br)
        power = cr.pow(2) + ci.pow(2)
        prob = power / (power.sum(dim=-1, keepdim=True) + 1e-8)
        return prob, cr, ci

    def measure_winding(self, re: torch.Tensor, im: torch.Tensor, *, discrete: bool = True) -> torch.Tensor:
        r"""OAM 직교 고유모드 투영으로 정수 감김수 $W \in \mathbb{Z}$ 측정 (전역 위상 게이지 불변, 노이즈 `K`배 억제)."""
        prob, _, _ = self.oam_born_spectrum(re, im)
        modes = self.modes.to(re.dtype)
        w_soft = (prob * modes.view(1, 1, 1, -1)).sum(dim=-1)
        if not discrete:
            return w_soft
        idx = prob.argmax(dim=-1)
        w_hard = modes[idx]
        return w_soft + (w_hard - w_soft).detach()  # STE 미분 가능 정수 양자화!

    def heal_rings(self, re: torch.Tensor, im: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""OAM 정수 감김수 위상 잠금 복구(Soliton Healing): 가장 강한 OAM 고유모드만 살리고 나머지 노이즈 모드는 제거!"""
        B, T, D = re.shape
        prob, cr, ci = self.oam_born_spectrum(re, im)  # (B, T, G, K)
        # 첨예화 Born 필터 p_m^2 / Σ p_j^2 (0% Softmax! 지배 솔리톤 모드만 통과, 잡음 모드 제곱 억제)
        p2 = prob.pow(2)
        w_filt = p2 / (p2.sum(dim=-1, keepdim=True) + 1e-8)
        # 역 OAM 변환: Σ_m (w_filt_m * C_m) * K * e^{+i 2πmk/K}
        br = self.basis_re.to(re.dtype) * float(self.ring_k)
        bi = -self.basis_im.to(re.dtype) * float(self.ring_k)  # +sin
        cr_f = cr * w_filt * float(self.ring_k)
        ci_f = ci * w_filt * float(self.ring_k)
        hr = (torch.einsum("btgm,mk->btgk", cr_f, br) - torch.einsum("btgm,mk->btgk", ci_f, bi)).reshape(B, T, D)
        hi = (torch.einsum("btgm,mk->btgk", cr_f, bi) + torch.einsum("btgm,mk->btgk", ci_f, br)).reshape(B, T, D)
        return hr, hi, prob.reshape(B, T, D), w_filt.reshape(B, T, D)

    def forward(self, re: torch.Tensor, im: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hr, hi, prob_flat, _ = self.heal_rings(re, im)
        b = torch.sigmoid(self.heal_blend)
        clean_r = (1.0 - b) * re + b * hr
        clean_i = (1.0 - b) * im + b * hi
        # 게이지 불변 OAM 감김수 스펙트럼 특성 주입
        s = torch.clamp(self.res_scale, 0.05, 0.85)
        out_r = clean_r + s * torch.tanh(self.spec_proj_re(prob_flat))
        out_i = clean_i + s * torch.tanh(self.spec_proj_im(prob_flat))
        return out_r, out_i


# ----------------------------------------------------------------------
# P8: Neural Cellular Sheaf & Sheaf Laplacian Contradiction Layer (H¹)
# ----------------------------------------------------------------------

class NeuralCellularSheafLayer(nn.Module):
    r"""P8 (`Cellular Sheaf Laplacian` $L_{\mathcal{F}} = \delta^\top \delta$, `0% Attention · 0% Softmax`).

    각 관계 엣지 `(u, v, edge_feat)`에 대해 직교/반사 `O(2)` 제한 사상 $\mathcal{F}_{u \to e}$ 를 예측하고,
    정규화 `Sheaf Laplacian` 확산으로 전역 조화 단면($H^0$)을 탐색해
    **전역 모순 장애물 에너지($H^1$ Obstruction Energy)** 를 외장 규칙 `0%`로 직접 산출한다.
    """

    def __init__(self, edge_feat_dim: int, *, stalk_dim: int = 8, diff_steps: int = 16, eta: float = 0.35) -> None:
        super().__init__()
        assert stalk_dim % 2 == 0
        self.stalk_dim = int(stalk_dim)
        self.n_pairs = stalk_dim // 2
        self.diff_steps = int(max(4, diff_steps))
        self.eta = float(eta)
        # 엣지 특성 → 2x2 직교/반사 제한 사상 O(2) 파라미터 (각도 θ, 반사 부호 s ∈ [-1, +1])
        self.edge_to_angle = nn.Sequential(
            nn.Linear(edge_feat_dim, 32),
            nn.Tanh(),
            nn.Linear(32, self.n_pairs),
        )
        self.edge_to_refl = nn.Sequential(
            nn.Linear(edge_feat_dim, 32),
            nn.Tanh(),
            nn.Linear(32, self.n_pairs),
        )
        # 잔차 항등 초기화(Identity Prior): 초기 제한 사상 F ≈ +I 근처에서 출발하여 짝수/홀수 사이클 반전 국소최소 회피!
        nn.init.zeros_(self.edge_to_angle[2].weight)
        nn.init.zeros_(self.edge_to_angle[2].bias)
        nn.init.constant_(self.edge_to_refl[2].bias, 0.5)
        # 초기 탐침 단면 (모든 노드에서 동일 시작 후 비대칭성 방지를 위해 소량 기저 혼합)
        self.init_probe = nn.Parameter(torch.randn(1, 1, self.stalk_dim) * 0.5)

    def _apply_o2(self, x: torch.Tensor, theta: torch.Tensor, refl: torch.Tensor) -> torch.Tensor:
        r"""블록 대각 `2×2` 부호 회전($\pm SO(2)$) 제한 사상 적용: `refl=-1`일 때 2축 모두 반전(`-I`)해 도피 축을 원천 제거!"""
        # x: (B, E, 2*P), theta/refl: (B, E, P)
        B, E, _ = x.shape
        xp = x.view(B, E, self.n_pairs, 2)
        c = torch.cos(theta)
        s = torch.sin(theta)
        x0 = xp[..., 0]
        x1 = xp[..., 1]
        y0 = refl * (c * x0 - s * x1)
        y1 = refl * (s * x0 + c * x1)
        return torch.stack([y0, y1], dim=-1).reshape(B, E, self.stalk_dim)

    def _apply_o2_t(self, y: torch.Tensor, theta: torch.Tensor, refl: torch.Tensor) -> torch.Tensor:
        r"""$\pm SO(2)$ 제한 사상의 정확 전치($\mathcal{F}^\top$)."""
        B, E, _ = y.shape
        yp = y.view(B, E, self.n_pairs, 2)
        c = torch.cos(theta)
        s = torch.sin(theta)
        y0 = refl * yp[..., 0]
        y1 = refl * yp[..., 1]
        x0 = c * y0 + s * y1
        x1 = -s * y0 + c * y1
        return torch.stack([x0, x1], dim=-1).reshape(B, E, self.stalk_dim)

    def forward(
        self,
        n_nodes: int,
        u_idx: torch.Tensor,
        v_idx: torch.Tensor,
        edge_feat: torch.Tensor,
        edge_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""입력:
          - `u_idx, v_idx`: `(B, E)` 엣지 양 끝 노드 인덱스
          - `edge_feat`: `(B, E, F)` 각 진술 엣지의 특징
          - `edge_mask`: `(B, E)` 유효 엣지 마스크 (`1.0` 또는 `0.0`)
        출력:
          - `norm_energy`: `(B,)` 정규화 `Sheaf Laplacian` 모순 에너지 ($H^1$ 장애물, 일관≈0 / 모순≫0)
          - `edge_energy`: `(B, E)` 각 엣지별 국소 불일치 에너지 (모순 진술 지목!)
          - `x_harm`: `(B, N, stalk_dim)` 수렴된 전역 단면
        """
        B, E = u_idx.shape
        device = edge_feat.device
        if edge_mask is None:
            edge_mask = torch.ones((B, E), device=device, dtype=edge_feat.dtype)
        m3 = edge_mask.unsqueeze(-1)  # (B, E, 1)

        theta = self.edge_to_angle(edge_feat) * math.pi  # (B, E, P)
        # 반사 부호 s ∈ [-1, +1] (1.0=동치/일관, -1.0=부정/모순)
        refl = torch.tanh(self.edge_to_refl(edge_feat) * 2.5)

        # 노드 차수 계산
        deg = torch.zeros((B, n_nodes), device=device, dtype=edge_feat.dtype)
        deg.scatter_add_(1, u_idx, edge_mask)
        deg.scatter_add_(1, v_idx, edge_mask)
        inv_deg = (1.0 / torch.clamp(deg, min=1.0)).unsqueeze(-1)  # (B, N, 1)

        # 초기 탐침 단면 (노드별 고유 위상 시드로 대칭 고정점 회피)
        node_pos = torch.linspace(0.2, 2.7, n_nodes, device=device, dtype=edge_feat.dtype).view(1, n_nodes, 1)
        x = self.init_probe.expand(B, n_nodes, self.stalk_dim) + 0.35 * torch.cos(node_pos * torch.arange(1, self.stalk_dim + 1, device=device, dtype=edge_feat.dtype).view(1, 1, -1))
        x = x / (torch.sqrt(x.pow(2).sum(dim=(1, 2), keepdim=True) + 1e-8))

        u_exp = u_idx.unsqueeze(-1).expand(B, E, self.stalk_dim)
        v_exp = v_idx.unsqueeze(-1).expand(B, E, self.stalk_dim)

        # 정규화 Sheaf Laplacian 확산 (재정규화 거듭제곱 반복 → 최소 고유값 λ_min 수렴!)
        for _ in range(self.diff_steps):
            xu = torch.gather(x, 1, u_exp)
            xv = torch.gather(x, 1, v_exp)
            fxu = self._apply_o2(xu, theta, refl)
            delta = (fxu - xv) * m3
            ft_delta = self._apply_o2_t(delta, theta, refl)

            lx = torch.zeros_like(x)
            lx.scatter_add_(1, u_exp, ft_delta)
            lx.scatter_add_(1, v_exp, -delta)
            lx = lx * inv_deg

            x = x - self.eta * lx
            x = x / (torch.sqrt(x.pow(2).sum(dim=(1, 2), keepdim=True) + 1e-8))

        # 최종 정규화 모순 장애물 에너지 E_F(x) = Σ_e ||F x_u - x_v||^2 / Σ_u deg_u ||x_u||^2
        xu = torch.gather(x, 1, u_exp)
        xv = torch.gather(x, 1, v_exp)
        delta = (self._apply_o2(xu, theta, refl) - xv) * m3
        edge_e = delta.pow(2).sum(dim=-1)  # (B, E)
        tot_e = edge_e.sum(dim=-1)
        denom = (deg * x.pow(2).sum(dim=-1)).sum(dim=-1) + 1e-6
        norm_energy = tot_e / denom
        return norm_energy, edge_e, x


# ----------------------------------------------------------------------
# Prism-Field 3.0 Unified Sequence Encoder (Track 1 Winners + Track 2 P5/P6/P7)
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class PrismField30Config:
    vocab_size: int = 128
    wave_dim: int = 64
    n_layers: int = 6
    n_classes: int = 4
    use_p3_riemann: bool = False
    use_p4_symplectic: bool = False
    use_p4_pre_rmsnorm: bool = True
    use_p5_wavelet: bool = False
    use_p6_hyperbolic: bool = False
    use_p7_vortex: bool = False


class PrismField30WaveEncoder(nn.Module):
    r"""Track 1 채택 드림팀(`pre-RMSNorm + P3 + P4`) + Track 2(`P5 웨이블릿 · P6 쌍곡 · P7 위상 소용돌이`) 통합 인코더."""

    def __init__(self, cfg: PrismField30Config) -> None:
        super().__init__()
        self.cfg = cfg
        D = int(cfg.wave_dim)
        L = int(cfg.n_layers)

        self.emb_re = nn.Embedding(cfg.vocab_size, D, padding_idx=0)
        self.emb_im = nn.Embedding(cfg.vocab_size, D, padding_idx=0)
        self.pos_freq = nn.Parameter(torch.randn(1, 1, D) * 0.15)
        nn.init.normal_(self.emb_re.weight, 0.0, 0.35)
        nn.init.normal_(self.emb_im.weight, 0.0, 0.35)
        self.emb_re.weight.data[0].zero_()
        self.emb_im.weight.data[0].zero_()

        self.base_layers = nn.ModuleList()
        self.symp_layers = nn.ModuleList()
        self.p5_layers = nn.ModuleList()
        self.p6_layers = nn.ModuleList()
        self.p7_layers = nn.ModuleList()

        for _ in range(L):
            if cfg.use_p5_wavelet:
                self.p5_layers.append(FastWaveletOpticalLayer(D, levels=3, use_g2=True))
            elif not cfg.use_p4_symplectic:
                self.base_layers.append(BaselineOTRWaveLayer(D, n_layers=L))
            if cfg.use_p4_symplectic:
                self.symp_layers.append(SymplecticLeapfrogWaveLayer(D, n_layers=L))
            if cfg.use_p6_hyperbolic:
                self.p6_layers.append(HyperbolicPoincareTriCurvatureLayer(D, tri_curvature=cfg.use_p3_riemann))
            if cfg.use_p7_vortex:
                self.p7_layers.append(TopologicalPhaseVortexLayer(D, ring_k=8))

        self.p3_out = RiemannProjectiveMobiusLayer(D) if cfg.use_p3_riemann else None
        feat_dim = D * 3 if cfg.use_p3_riemann else D * 2
        self.head = nn.Sequential(
            nn.Linear(feat_dim, D),
            nn.Tanh(),
            nn.Linear(D, cfg.n_classes),
        )

    def encode_wave(
        self,
        ids: torch.Tensor,
        *,
        neg_mask: Optional[torch.Tensor] = None,
        channel_noise_sigma: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        B, T = ids.shape
        pos = torch.linspace(0.0, 1.0, T, device=ids.device, dtype=torch.float32).view(1, T, 1)
        pos_w = 0.05 if self.cfg.use_p5_wavelet else 0.25
        re = self.emb_re(ids) + pos_w * torch.cos(pos * 6.283185 * self.pos_freq)
        im = self.emb_im(ids) + pos_w * torch.sin(pos * 6.283185 * self.pos_freq)
        valid = (ids != 0).float().unsqueeze(-1)
        re = re * valid
        im = im * valid

        if neg_mask is not None:
            sgn = torch.where(neg_mask > 0.5, -1.0, 1.0).unsqueeze(-1).to(re.dtype)
            re = re * sgn
            im = im * sgn

        if channel_noise_sigma > 0.0:
            re = re + torch.randn_like(re) * channel_noise_sigma
            im = im + torch.randn_like(im) * channel_noise_sigma

        if self.cfg.use_p4_symplectic and self.cfg.use_p4_pre_rmsnorm and not self.cfg.use_p5_wavelet:
            re, im = _complex_rms_norm(re, im)

        for li in range(self.cfg.n_layers):
            if len(self.base_layers) > 0:
                re, im = self.base_layers[li](re, im)
            if len(self.p5_layers) > 0:
                re, im = self.p5_layers[li](re, im)
            if len(self.symp_layers) > 0:
                re, im = self.symp_layers[li](re, im)
            if len(self.p6_layers) > 0:
                re, im = self.p6_layers[li](re, im)
            if len(self.p7_layers) > 0:
                re, im = self.p7_layers[li](re, im)
            re = re * valid
            im = im * valid

        sz_field = None
        if self.p3_out is not None:
            re, im, sz_field = self.p3_out(re, im)
            re = re * valid
            im = im * valid
        return re, im, sz_field

    def forward(
        self,
        ids: torch.Tensor,
        *,
        neg_mask: Optional[torch.Tensor] = None,
        channel_noise_sigma: float = 0.0,
    ) -> torch.Tensor:
        re, im, sz = self.encode_wave(ids, neg_mask=neg_mask, channel_noise_sigma=channel_noise_sigma)
        valid = (ids != 0).float()
        energy = (re.pow(2) + im.pow(2)).sum(dim=-1) * valid + 1e-6 * valid
        w_born = (energy / (energy.sum(dim=-1, keepdim=True) + 1e-8)).unsqueeze(-1)
        pool_re = (re * w_born).sum(dim=1)
        pool_im = (im * w_born).sum(dim=1)
        if self.cfg.use_p3_riemann and sz is not None:
            pool_sz = (sz * w_born).sum(dim=1)
            feat = torch.cat([pool_re, pool_im, pool_sz], dim=-1)
        else:
            feat = torch.cat([pool_re, pool_im], dim=-1)
        return self.head(feat)
