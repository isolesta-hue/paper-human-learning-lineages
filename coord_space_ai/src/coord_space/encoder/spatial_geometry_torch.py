r"""Prism-Field 2.5 — Track 1 공간·기하·위상 변환 연산자 (PyTorch CUDA/CPU 학습·스케일링 검증용, `0% Attention · 0% Softmax`).

`docs/DAMI_SPATIAL_GEOMETRY_UPGRADE_ROADMAP.md`의 최우선 4대 공간 변환(`P1 ~ P4`)을
단일 변수 단독 검증 및 임의 조합 테스트가 가능하도록 순수 PyTorch 모듈로 구현한다.
(4GB PC 네이티브 추론용 순수 NumPy 버전은 `spatial_geometry_operators.py` 참조.)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _complex_rms_norm(re: torch.Tensor, im: torch.Tensor, eps: float = 1e-6) -> Tuple[torch.Tensor, torch.Tensor]:
    mag2 = (re.float().pow(2) + im.float().pow(2)).mean(dim=-1, keepdim=True)
    inv = torch.rsqrt(mag2 + eps).to(re.dtype)
    return re * inv, im * inv


class BaselineOTRWaveLayer(nn.Module):
    r"""고정 기준선(`Prism-Field 2.0`): 단일 FFT 켤레 대칭 양방향 OTR + Conv3 + 일반 잔차."""

    def __init__(self, d: int, n_layers: int = 4) -> None:
        super().__init__()
        self.d = int(d)
        self.local_re = nn.Conv1d(d, d, kernel_size=3, padding=1, groups=d)
        self.local_im = nn.Conv1d(d, d, kernel_size=3, padding=1, groups=d)
        self.mix_re = nn.Linear(d, d, bias=False)
        self.mix_im = nn.Linear(d, d, bias=False)
        self.decay = nn.Parameter(torch.full((d,), 0.35))
        self.res_scale = nn.Parameter(torch.tensor(0.30))
        res_std = 0.02 / math.sqrt(max(1.0, float(n_layers)))
        nn.init.normal_(self.mix_re.weight, 0.0, res_std)
        nn.init.normal_(self.mix_im.weight, 0.0, res_std)

    def forward(self, re: torch.Tensor, im: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = re.shape
        r0, i0 = _complex_rms_norm(re, im)
        r_loc = r0 + 0.5 * self.local_re(r0.transpose(1, 2)).transpose(1, 2)
        i_loc = i0 + 0.5 * self.local_im(i0.transpose(1, 2)).transpose(1, 2)
        psi = torch.complex(r_loc.float(), i_loc.float())
        freqs = torch.fft.fftfreq(T, device=psi.device, dtype=torch.float32).view(1, T, 1)
        ker_fwd = torch.exp(-F.softplus(self.decay.float()).view(1, 1, D) * (freqs ** 2) - 1j * 1.2 * freqs)
        ker_bi = 0.25 * ker_fwd + 0.20 * torch.conj(ker_fwd)
        disp = torch.fft.ifft(torch.fft.fft(psi, dim=1) * ker_bi, dim=1)
        out = 0.55 * psi + disp
        s = torch.clamp(self.res_scale, 0.05, 0.85)
        n_re = re + s * torch.tanh(self.mix_re(out.real.to(re.dtype)))
        n_im = im + s * torch.tanh(self.mix_im(out.imag.to(im.dtype)))
        return n_re, n_im


class MaxwellQEDSwitchLayer(nn.Module):
    r"""P1 (`Maxwell–QED Mode Switch`): 고전 선형 WDM 무간섭 보존(OFF) ↔ 비선형 QED 교차 결합(ON) 동적 전환."""

    def __init__(self, d: int, n_layers: int = 4, *, mode: str = "auto") -> None:
        super().__init__()
        self.d = int(d)
        self.mode = str(mode)
        self.wdm_decay = nn.Parameter(torch.linspace(0.08, 0.45, d))
        self.wdm_vel = nn.Parameter(torch.linspace(0.4, 2.2, d))
        self.wdm_phase = nn.Parameter(torch.zeros(d))

        self.qed_local_re = nn.Conv1d(d, d, kernel_size=3, padding=1, groups=d)
        self.qed_local_im = nn.Conv1d(d, d, kernel_size=3, padding=1, groups=d)
        self.qed_a_re = nn.Linear(d, d, bias=False)
        self.qed_a_im = nn.Linear(d, d, bias=False)
        self.qed_b_re = nn.Linear(d, d, bias=False)
        self.qed_b_im = nn.Linear(d, d, bias=False)
        self.qed_out_re = nn.Linear(d, d, bias=False)
        self.qed_out_im = nn.Linear(d, d, bias=False)

        self.switch_proj = nn.Linear(d * 2, 1)
        nn.init.zeros_(self.switch_proj.weight)
        nn.init.constant_(self.switch_proj.bias, -0.4)

        self.qed_scale = nn.Parameter(torch.tensor(0.32))
        res_std = 0.04 / math.sqrt(max(1.0, float(n_layers)))
        for lin in (self.qed_a_re, self.qed_a_im, self.qed_b_re, self.qed_b_im, self.qed_out_re, self.qed_out_im):
            nn.init.normal_(lin.weight, 0.0, res_std)
        self._last_switch_mean: float = 0.0

    def forward(
        self,
        re: torch.Tensor,
        im: torch.Tensor,
        *,
        force_mode: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = re.shape
        eff_mode = force_mode or self.mode

        psi = torch.complex(re.float(), im.float())
        freqs = torch.fft.fftfreq(T, device=psi.device, dtype=torch.float32).view(1, T, 1)
        ker_fwd = torch.exp(
            -0.15 * F.softplus(self.wdm_decay.float()).view(1, 1, D) * (freqs ** 2)
            - 1j * self.wdm_vel.float().view(1, 1, D) * freqs
        )
        ker_bi = 0.50 * ker_fwd + 0.50 * torch.conj(ker_fwd)
        rot = torch.exp(1j * self.wdm_phase.float()).view(1, 1, D)
        psi_maxwell = torch.fft.ifft(torch.fft.fft(psi, dim=1) * ker_bi, dim=1) * rot
        max_re = psi_maxwell.real.to(re.dtype)
        max_im = psi_maxwell.imag.to(im.dtype)

        if eff_mode == "maxwell":
            self._last_switch_mean = 0.0
            return max_re, max_im

        r_n, i_n = _complex_rms_norm(max_re, max_im)
        r_loc = r_n + 0.5 * self.qed_local_re(r_n.transpose(1, 2)).transpose(1, 2)
        i_loc = i_n + 0.5 * self.qed_local_im(i_n.transpose(1, 2)).transpose(1, 2)
        # QED 광학 공진기 Born 정상파(Standing-Wave Cavity Overlap, O(T), 0% Attention · 0% Softmax!):
        # 에너지 밀도(|ψ|² / Σ|ψ|²)가 높은 핵심 파동(A, B)이 공진기 정상파를 지배하여
        # 멀리 떨어진 토큰 A(t1)와 B(t2)가 잡음 희석 없이 물리적으로 충돌·합차 주파수(A ⊗ B)를 생성!
        en = (max_re.pow(2) + max_im.pow(2)).sum(dim=-1, keepdim=True) + 1e-6
        w_born = en / (en.sum(dim=1, keepdim=True) + 1e-8)
        cav_r = (r_n * w_born).sum(dim=1, keepdim=True)
        cav_i = (i_n * w_born).sum(dim=1, keepdim=True)
        r_cav = 0.35 * r_loc + 0.65 * cav_r
        i_cav = 0.35 * i_loc + 0.65 * cav_i

        a_r = self.qed_a_re(r_loc) - self.qed_a_im(i_loc)
        a_i = self.qed_a_re(i_loc) + self.qed_a_im(r_loc)
        b_r = torch.tanh(self.qed_b_re(r_cav) - self.qed_b_im(i_cav))
        b_i = torch.tanh(self.qed_b_re(i_cav) + self.qed_b_im(r_cav))
        prod_r = a_r * b_r - a_i * b_i
        prod_i = a_r * b_i + a_i * b_r
        kerr_mag = torch.tanh(r_loc.pow(2) + i_loc.pow(2))
        qed_r = torch.tanh(self.qed_out_re(prod_r + 0.35 * kerr_mag * r_loc))
        qed_i = torch.tanh(self.qed_out_im(prod_i + 0.35 * kerr_mag * i_loc))

        if eff_mode == "qed":
            gate = torch.ones((B, T, 1), device=re.device, dtype=re.dtype)
        else:
            amp = torch.sqrt(max_re.pow(2) + max_im.pow(2) + 1e-6)
            diff_amp = torch.zeros_like(amp)
            if T > 1:
                diff_amp[:, 1:, :] = torch.abs(amp[:, 1:, :] - amp[:, :-1, :])
            sw_feat = torch.cat([amp, diff_amp], dim=-1)
            gate = torch.sigmoid(self.switch_proj(sw_feat))

        self._last_switch_mean = float(gate.detach().mean().item())
        s = torch.clamp(self.qed_scale, 0.05, 0.85)
        out_re = max_re + (s * gate) * qed_r
        out_im = max_im + (s * gate) * qed_i
        return out_re, out_im


class ConformalMultiOctaveExpMap(nn.Module):
    r"""P2 (`Complex-Exponential Conformal Map` $f(z)=e^{x+iy}=e^x e^{iy}$ & 다중 옥타브 위상 풀림)."""

    def __init__(self, d: int, *, n_octaves: int = 4, log_radius_cap: float = 1.25) -> None:
        super().__init__()
        self.d = int(d)
        self.n_octaves = int(max(1, n_octaves))
        self.log_radius_cap = float(log_radius_cap)
        scales = []
        chunk = max(1, d // self.n_octaves)
        for idx in range(d):
            oct_i = min(self.n_octaves - 1, idx // chunk)
            scales.append(1.0 / float(2 ** oct_i))
        self.register_buffer("octave_scales", torch.tensor(scales, dtype=torch.float32))
        self.phase_gain = nn.Parameter(torch.ones(d))
        self.rad_gain = nn.Parameter(torch.full((d,), 0.45))
        self.blend = nn.Parameter(torch.tensor(0.55))

    def map_conformal(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""순수 복소지수 등각 사상: $(x, y) \mapsto (e^{x_c} \cos(\gamma y), e^{x_c} \sin(\gamma y))$."""
        cap = self.log_radius_cap
        x_c = cap * torch.tanh((x * self.rad_gain) / max(cap, 1e-4))
        rad = torch.exp(x_c)
        theta = y * self.octave_scales.to(y.dtype) * torch.clamp(self.phase_gain, 0.25, 2.5)
        return rad * torch.cos(theta), rad * torch.sin(theta)

    def forward(self, re: torch.Tensor, im: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c_re, c_im = self.map_conformal(re, im)
        w = torch.sigmoid(self.blend)
        return (1.0 - w) * re + w * c_re, (1.0 - w) * im + w * c_im


class RiemannProjectiveMobiusLayer(nn.Module):
    r"""P3 (`Riemann/Bloch Sphere` $\hat{\mathbb{C}}$ + `Projective` $\mathbb{CP}^1$ `2×2` 행렬 뫼비우스 엔진)."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.d = int(d)
        self.a_re = nn.Parameter(torch.ones(d))
        self.a_im = nn.Parameter(torch.zeros(d))
        self.b_re = nn.Parameter(torch.zeros(d))
        self.b_im = nn.Parameter(torch.zeros(d))
        self.c_re = nn.Parameter(torch.zeros(d))
        self.c_im = nn.Parameter(torch.zeros(d))
        self.d_re = nn.Parameter(torch.ones(d))
        self.d_im = nn.Parameter(torch.zeros(d))
        self.lat_gain = nn.Parameter(torch.full((d,), 0.35))
        self._last_sz_mean: float = 0.0

    def to_riemann_sphere(
        self,
        re: torch.Tensor,
        im: torch.Tensor,
        *,
        v_re: Optional[torch.Tensor] = None,
        v_im: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""동차 좌표 $\mathbb{CP}^1$ `2×2` 행렬 뫼비우스 변환 후 3D 단위 구면 $(S_x, S_y, S_z)$ 반환."""
        u_r, u_i = re.float(), im.float()
        vr = torch.ones_like(u_r) if v_re is None else v_re.float()
        vi = torch.zeros_like(u_i) if v_im is None else v_im.float()

        ar, ai = self.a_re.float(), self.a_im.float()
        br, bi = self.b_re.float(), self.b_im.float()
        cr, ci = self.c_re.float(), self.c_im.float()
        dr, di = self.d_re.float(), self.d_im.float()

        up_r = (ar * u_r - ai * u_i) + (br * vr - bi * vi)
        up_i = (ar * u_i + ai * u_r) + (br * vi + bi * vr)
        vp_r = (cr * u_r - ci * u_i) + (dr * vr - di * vi)
        vp_i = (cr * u_i + ci * u_r) + (dr * vi + di * vr)

        u2 = up_r.pow(2) + up_i.pow(2)
        v2 = vp_r.pow(2) + vp_i.pow(2)
        denom = u2 + v2 + 1e-8
        uv_re = up_r * vp_r + up_i * vp_i
        uv_im = up_i * vp_r - up_r * vp_i

        sx = (2.0 * uv_re) / denom
        sy = (2.0 * uv_im) / denom
        sz = (u2 - v2) / denom
        return sx.to(re.dtype), sy.to(im.dtype), sz.to(re.dtype)

    def forward(self, re: torch.Tensor, im: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sx, sy, sz = self.to_riemann_sphere(re, im)
        self._last_sz_mean = float(sz.detach().mean().item())
        gain = 1.0 + torch.clamp(self.lat_gain, -0.5, 0.8) * sz
        nrm = torch.sqrt(re.pow(2) + im.pow(2) + 1e-6)
        unit_r, unit_i = re / nrm, im / nrm
        pole_w = torch.clamp(sz, 0.0, 1.0).pow(2)
        out_re = ((1.0 - pole_w) * sx + pole_w * unit_r) * gain
        out_im = ((1.0 - pole_w) * sy + pole_w * unit_i) * gain
        return out_re, out_im, sz


class SymplecticLeapfrogWaveLayer(nn.Module):
    r"""P4 (`Symplectic Leapfrog Phase-Space Conservation Layer`, 리우빌 부피 보존 $\det J \equiv 1$)."""

    def __init__(self, d: int, n_layers: int = 4, *, dt_init: float = 0.28) -> None:
        super().__init__()
        self.d = int(d)
        self.dt_raw = nn.Parameter(torch.tensor(float(dt_init)))
        self.w_v = nn.Parameter(torch.randn(d, d) * (0.25 / math.sqrt(float(d))))
        self.w_t = nn.Parameter(torch.randn(d, d) * (0.25 / math.sqrt(float(d))))
        self.disp_vel = nn.Parameter(torch.linspace(0.2, 1.5, d))

    def _unitary_fft_disp(self, q: torch.Tensor, p: torch.Tensor, sign: float = +1.0) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""순수 위상 회전 FFT 분산 ($|H(\omega)| \equiv 1.0$ → 엄격 에너지 보존 & 정확 가역!)."""
        B, T, D = q.shape
        psi = torch.complex(q.float(), p.float())
        freqs = torch.fft.fftfreq(T, device=psi.device, dtype=torch.float32).view(1, T, 1)
        phase = sign * self.disp_vel.float().view(1, 1, D) * (freqs ** 2) * 3.14159265
        ker = torch.exp(-1j * phase)
        out = torch.fft.ifft(torch.fft.fft(psi, dim=1) * ker, dim=1)
        return out.real.to(q.dtype), out.imag.to(p.dtype)

    def _grad_v(self, q: torch.Tensor) -> torch.Tensor:
        return F.linear(torch.tanh(F.linear(q, self.w_v)), self.w_v.t())

    def _grad_t(self, p: torch.Tensor) -> torch.Tensor:
        return F.linear(torch.tanh(F.linear(p, self.w_t)), self.w_t.t())

    def forward(self, q: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.clamp(self.dt_raw, 0.05, 0.45)
        q0, p0 = self._unitary_fft_disp(q, p, sign=+0.5)
        p_half = p0 - 0.5 * h * self._grad_v(q0)
        q1 = q0 + h * self._grad_t(p_half)
        p1 = p_half - 0.5 * h * self._grad_v(q1)
        q2, p2 = self._unitary_fft_disp(q1, p1, sign=+0.5)
        return q2, p2

    def inverse(self, q2: torch.Tensor, p2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.clamp(self.dt_raw, 0.05, 0.45)
        q1, p1 = self._unitary_fft_disp(q2, p2, sign=-0.5)
        p_half = p1 + 0.5 * h * self._grad_v(q1)
        q0 = q1 - h * self._grad_t(p_half)
        p0 = p_half + 0.5 * h * self._grad_v(q0)
        q, p = self._unitary_fft_disp(q0, p0, sign=-0.5)
        return q, p


@dataclass(frozen=True)
class PrismField25Config:
    vocab_size: int = 128
    wave_dim: int = 64
    n_layers: int = 8
    n_classes: int = 5
    use_p1_maxwell_qed: bool = False
    use_p2_conformal_exp: bool = False
    use_p3_riemann_cp1: bool = False
    use_p4_symplectic: bool = False


class PrismField25WaveEncoder(nn.Module):
    r"""단일 변수(`P1..P4`) 및 임의 조합 검증용 통합 `Prism-Field 2.5` 복소 파동 인코더 (`0% Attention · 0% Softmax`)."""

    def __init__(self, cfg: PrismField25Config) -> None:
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

        self.p2_map = ConformalMultiOctaveExpMap(D, n_octaves=4) if cfg.use_p2_conformal_exp else None

        self.layers = nn.ModuleList()
        self.symp_layers = nn.ModuleList()
        for _ in range(L):
            if cfg.use_p1_maxwell_qed:
                self.layers.append(MaxwellQEDSwitchLayer(D, n_layers=L, mode="auto"))
            elif not cfg.use_p4_symplectic:
                self.layers.append(BaselineOTRWaveLayer(D, n_layers=L))
            if cfg.use_p4_symplectic:
                self.symp_layers.append(SymplecticLeapfrogWaveLayer(D, n_layers=L))

        self.p3_mid = RiemannProjectiveMobiusLayer(D) if cfg.use_p3_riemann_cp1 else None
        self.p3_out = RiemannProjectiveMobiusLayer(D) if cfg.use_p3_riemann_cp1 else None

        feat_dim = D * 3 if cfg.use_p3_riemann_cp1 else D * 2
        self.head_fc1 = nn.Linear(feat_dim, D)
        self.head_fc2 = nn.Linear(D, cfg.n_classes)
        self.conf_head = nn.Linear(feat_dim, 1)

    def encode_wave(
        self,
        ids: torch.Tensor,
        *,
        neg_mask: Optional[torch.Tensor] = None,
        return_trace: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Dict[str, Any]]:
        B, T = ids.shape
        pos = torch.linspace(0.0, 1.0, T, device=ids.device, dtype=torch.float32).view(1, T, 1)
        re = self.emb_re(ids) + 0.25 * torch.cos(pos * 6.283185 * self.pos_freq)
        im = self.emb_im(ids) + 0.25 * torch.sin(pos * 6.283185 * self.pos_freq)
        valid = (ids != 0).float().unsqueeze(-1)
        re = re * valid
        im = im * valid

        if neg_mask is not None:
            sgn = torch.where(neg_mask > 0.5, -1.0, 1.0).unsqueeze(-1).to(re.dtype)
            re = re * sgn
            im = im * sgn

        if self.p2_map is not None:
            re, im = self.p2_map(re, im)
            re = re * valid
            im = im * valid

        trace: Dict[str, Any] = {"layer_rms": [], "layer_delta": []}
        sz_field: Optional[torch.Tensor] = None
        L = self.cfg.n_layers
        mid_idx = max(0, (L // 2) - 1)

        for li in range(L):
            r_in, i_in = re, im
            if len(self.layers) > 0:
                re, im = self.layers[li](re, im)
            if len(self.symp_layers) > 0:
                re, im = self.symp_layers[li](re, im)
            if self.p3_mid is not None and li == mid_idx:
                re, im, sz_field = self.p3_mid(re, im)
            re = re * valid
            im = im * valid

            if return_trace:
                with torch.no_grad():
                    cur_rms = float(torch.sqrt((re.pow(2) + im.pow(2)).mean() + 1e-12).item())
                    d_num = float(torch.sqrt(((re - r_in).pow(2) + (im - i_in).pow(2)).sum() + 1e-12).item())
                    d_den = float(torch.sqrt((r_in.pow(2) + i_in.pow(2)).sum() + 1e-12).item())
                    trace["layer_rms"].append(round(cur_rms, 4))
                    trace["layer_delta"].append(round(d_num / max(d_den, 1e-8), 4))

        if self.p3_out is not None:
            re, im, sz_field = self.p3_out(re, im)
            re = re * valid
            im = im * valid

        return re, im, sz_field, trace

    def forward(
        self,
        ids: torch.Tensor,
        *,
        neg_mask: Optional[torch.Tensor] = None,
        return_trace: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        re, im, sz_field, trace = self.encode_wave(ids, neg_mask=neg_mask, return_trace=return_trace)
        valid = (ids != 0).float()

        energy = (re.pow(2) + im.pow(2)).sum(dim=-1) * valid + 1e-6 * valid
        w_born = (energy / (energy.sum(dim=-1, keepdim=True) + 1e-8)).unsqueeze(-1)
        pool_re = (re * w_born).sum(dim=1)
        pool_im = (im * w_born).sum(dim=1)

        if self.cfg.use_p3_riemann_cp1 and sz_field is not None:
            pool_sz = (sz_field * w_born).sum(dim=1)
            feat = torch.cat([pool_re, pool_im, pool_sz], dim=-1)
        else:
            feat = torch.cat([pool_re, pool_im], dim=-1)

        h = torch.tanh(self.head_fc1(feat))
        logits = self.head_fc2(h)
        conf_logit = self.conf_head(feat).squeeze(-1)
        return logits, conf_logit, trace
