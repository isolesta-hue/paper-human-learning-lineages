r"""Prism-Field 3.5 — Track 3 기하·광학·범주론·형이상학 공간 변환 연산자 (PyTorch CUDA/CPU, `0% Attention · 0% Softmax`).

`docs/DAMI_SPATIAL_GEOMETRY_UPGRADE_ROADMAP.md`의 Track 3 최종 3대 변환(`P9 ~ P11`):
- **P9 (`FiberBundleSU2GaugeLayer`)**: 주 파이버 번들 & 비가환 `SU(2)` 게이지 접속 평행 이동 + 말루스 편광 필터(화자/반사실 세계 격리).
- **P10 (`RelationalOpticalLensLayer`)**: 페르마의 원리 기반 가변 굴절률 $n(x)$ 광학 도파로/핀셋 동적 집속층 (`0% Attention · 0% Softmax`, $O(T)$).
- **P11 (`YonedaOperatorLayer` & `MonadThreeLineageCosmos`)**: `O(4)` 케일리 직교 연산자 비가환 합성기 + 단자론 다미·아라·시아 3계보 공유 우주 사영기.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------
# P9: Principal Fiber Bundle & Non-Abelian SU(2) Gauge Connection
# ----------------------------------------------------------------------

class FiberBundleSU2GaugeLayer(nn.Module):
    r"""P9 (`Fiber Bundle & SU(2) Gauge Connection`, `0% Attention · 0% Softmax`).

    기저 공간(화자/가정/현실 세계 `frame_ids`)의 게이지 접속 $A_\mu \in \mathfrak{su}(2)$ 로
    복소 파이버 파동을 유니타리 평행 이동시키고, 질의 시 역 평행 이동 $U^\dagger(b_q)$ 과
    말루스 편광 정렬도 $\cos^4(\theta_{\text{rel}})$ 로 타 세계 간섭을 원천 차단한다.
    """

    def __init__(self, d: int, *, n_frames: int = 16) -> None:
        super().__init__()
        assert d % 2 == 0
        self.d = int(d)
        self.n_pairs = d // 2
        self.n_frames = int(n_frames)
        # 각 세계/화자 프레임별 SU(2) 게이지 축-각도 (n_frames, n_pairs, 3)
        self.frame_gauge = nn.Parameter(torch.randn(n_frames, self.n_pairs, 3) * 1.1)
        # 프레임 0 (현실 기본 기준좌표계)은 항등(0) 근처 초기화
        with torch.no_grad():
            self.frame_gauge.data[0].zero_()
        self.malus_sharp = nn.Parameter(torch.tensor(2.0))

    @staticmethod
    def su2_mats(alpha: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""`alpha (..., 3)` → 정확 `SU(2)` 행렬 4원소의 `(re, im)` 8개 텐서."""
        ax, ay, az = alpha[..., 0], alpha[..., 1], alpha[..., 2]
        norm = torch.sqrt(ax * ax + ay * ay + az * az + 1e-10)
        half = 0.5 * norm
        c = torch.cos(half)
        s = torch.sin(half) / norm
        # U = [[c + i*s*az,  s*ay + i*s*ax], [-s*ay + i*s*ax,  c - i*s*az]]
        u00_r, u00_i = c, s * az
        u01_r, u01_i = s * ay, s * ax
        u10_r, u10_i = -s * ay, s * ax
        u11_r, u11_i = c, -s * az
        return u00_r, u00_i, u01_r, u01_i, u10_r, u10_i, u11_r, u11_i

    @classmethod
    def compose_su2_two_frames(cls, alpha_a: torch.Tensor, alpha_b: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        r"""비가환 중첩 세계 `U_A @ U_B` (예: '철수가 믿는 영희의 말' ≠ '영희가 믿는 철수의 말'!)."""
        a00r, a00i, a01r, a01i, a10r, a10i, a11r, a11i = cls.su2_mats(alpha_a)
        b00r, b00i, b01r, b01i, b10r, b10i, b11r, b11i = cls.su2_mats(alpha_b)

        def cmul(xr, xi, yr, yi):
            return xr * yr - xi * yi, xr * yi + xi * yr

        p00r1, p00i1 = cmul(a00r, a00i, b00r, b00i)
        p00r2, p00i2 = cmul(a01r, a01i, b10r, b10i)
        p01r1, p01i1 = cmul(a00r, a00i, b01r, b01i)
        p01r2, p01i2 = cmul(a01r, a01i, b11r, b11i)
        p10r1, p10i1 = cmul(a10r, a10i, b00r, b00i)
        p10r2, p10i2 = cmul(a11r, a11i, b10r, b10i)
        p11r1, p11i1 = cmul(a10r, a10i, b01r, b01i)
        p11r2, p11i2 = cmul(a11r, a11i, b11r, b11i)
        return (
            p00r1 + p00r2, p00i1 + p00i2,
            p01r1 + p01r2, p01i1 + p01i2,
            p10r1 + p10r2, p10i1 + p10i2,
            p11r1 + p11r2, p11i1 + p11i2,
        )

    @staticmethod
    def apply_su2_mat(re: torch.Tensor, im: torch.Tensor, mats: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = re.shape
        G = D // 2
        r0, r1 = re.view(B, T, G, 2)[..., 0], re.view(B, T, G, 2)[..., 1]
        i0, i1 = im.view(B, T, G, 2)[..., 0], im.view(B, T, G, 2)[..., 1]
        u00r, u00i, u01r, u01i, u10r, u10i, u11r, u11i = mats
        y0r = (u00r * r0 - u00i * i0) + (u01r * r1 - u01i * i1)
        y0i = (u00r * i0 + u00i * r0) + (u01r * i1 + u01i * r1)
        y1r = (u10r * r0 - u10i * i0) + (u11r * r1 - u11i * i1)
        y1i = (u10r * i0 + u10i * r0) + (u11r * i1 + u11i * r1)
        return torch.stack([y0r, y1r], dim=-1).reshape(B, T, D), torch.stack([y0i, y1i], dim=-1).reshape(B, T, D)

    @staticmethod
    def adjoint_su2_mat(mats: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, ...]:
        u00r, u00i, u01r, u01i, u10r, u10i, u11r, u11i = mats
        return u00r, -u00i, u10r, -u10i, u01r, -u01i, u11r, -u11i

    def transport_and_filter(
        self,
        re: torch.Tensor,
        im: torch.Tensor,
        frame_outer: torch.Tensor,
        frame_inner: torch.Tensor,
        query_outer: torch.Tensor,
        query_inner: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""중첩 화자/가정 세계 `(frame_outer, frame_inner)`를 비가환 `SU(2)` 곱 `U_out @ U_in`으로 번들에 태우고,
        질의 세계 `(query_outer, query_inner)`의 역접속 `U_q^†`과 말루스 편광 필터로 정확히 해당 세계만 격리 추출한다.
        """
        # 각 토큰의 중첩 게이지 행렬 U_tok = U(outer) @ U(inner)
        a_out = self.frame_gauge[frame_outer]  # (B, T, G, 3)
        a_in = self.frame_gauge[frame_inner]   # (B, T, G, 3)
        u_tok = self.compose_su2_two_frames(a_out, a_in)

        # 질의 세계의 중첩 게이지 행렬 U_q = U(q_outer) @ U(q_inner)
        aq_out = self.frame_gauge[query_outer].unsqueeze(1)  # (B, 1, G, 3)
        aq_in = self.frame_gauge[query_inner].unsqueeze(1)   # (B, 1, G, 3)
        u_q = self.compose_su2_two_frames(aq_out, aq_in)
        u_q_adj = self.adjoint_su2_mat(u_q)

        # 1) 번들 평행 이동 후 질의 프레임으로 역 평행 이동: U_q^† (U_tok psi)
        br, bi = self.apply_su2_mat(re, im, u_tok)
        tr, ti = self.apply_su2_mat(br, bi, u_q_adj)

        # 2) SU(2) 윌슨 홀로노미 정렬도 = (1/2) Re Tr(U_q^† U_tok) ∈ [-1, 1] (0% Softmax, 순수 O(T)!)
        # U_q^† U_tok의 대각합 실수부:
        q00r, q00i, q01r, q01i, q10r, q10i, q11r, q11i = u_q_adj
        t00r, t00i, t01r, t01i, t10r, t10i, t11r, t11i = u_tok
        tr00 = (q00r * t00r - q00i * t00i) + (q01r * t10r - q01i * t10i)
        tr11 = (q10r * t01r - q10i * t01i) + (q11r * t11r - q11i * t11i)
        holo = 0.5 * (tr00 + tr11)  # (B, T, G) ∈ [-1, 1]
        # 평균 홀로노미 + 말루스 편광 필터 (같은 세계=1.0, 다른 세계/순서바뀐 세계≈0.0!)
        holo_mean = holo.mean(dim=-1, keepdim=True)  # (B, T, 1)
        p_exp = torch.clamp(F.softplus(self.malus_sharp), 1.0, 6.0)
        malus = F.relu(holo_mean).pow(p_exp)
        return tr * malus, ti * malus, holo_mean.squeeze(-1)

    def forward(self, re: torch.Tensor, im: torch.Tensor, *, frame_ids: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = re.shape
        if frame_ids is None:
            f0 = torch.zeros((B, T), device=re.device, dtype=torch.long)
            fq = torch.zeros((B,), device=re.device, dtype=torch.long)
        else:
            f0 = frame_ids
            fq = frame_ids[:, -1]
        z0 = torch.zeros_like(f0)
        zq = torch.zeros_like(fq)
        out_r, out_i, _ = self.transport_and_filter(re, im, f0, z0, fq, zq)
        return out_r, out_i


# ----------------------------------------------------------------------
# P10: Relational Adaptive-Metric Optical Space n(x) (Fermat's Principle)
# ----------------------------------------------------------------------

class RelationalOpticalLensLayer(nn.Module):
    r"""P10 (`Relational Adaptive-Metric Optical Space n(x)`, `0% Attention · 0% Softmax`, 순수 $O(T)$).

    질의 파동과 공간 내 각 위치의 국소 공명이 가변 굴절률 $n(t) = 1 + \Delta n(t)$ 을 동적 생성하고,
    페르마의 원리(광학 위상 렌즈 + 인접 도파로 핀셋 집속 + 맥스웰 유전체 에너지 밀도 $(n^2-1)^2|E|^2$)로
    어텐션 행렬 `0%`로 장문 속 동적 단서를 정밀 집속한다.
    """

    def __init__(self, d: int) -> None:
        super().__init__()
        self.d = int(d)
        self.key_re = nn.Linear(d, d, bias=False)
        self.key_im = nn.Linear(d, d, bias=False)
        self.qry_re = nn.Linear(d, d, bias=False)
        self.qry_im = nn.Linear(d, d, bias=False)
        self.val_re = nn.Linear(d, d, bias=False)
        self.val_im = nn.Linear(d, d, bias=False)
        # 굴절률 감도 및 임계치 (학습 가능)
        self.lens_gain = nn.Parameter(torch.tensor(3.5))
        self.n_thresh = nn.Parameter(torch.tensor(0.20))
        # 인접(t-1, t, t+1) 광학 도파로 결합 가중치 (KEY 위치의 고굴절률이 옆 VALUE를 포획!)
        self.wg_prev = nn.Parameter(torch.tensor(0.25))
        self.wg_self = nn.Parameter(torch.tensor(0.50))
        self.wg_next = nn.Parameter(torch.tensor(0.75))
        self.out_re = nn.Linear(d, d, bias=False)
        self.out_im = nn.Linear(d, d, bias=False)
        self.res_scale = nn.Parameter(torch.tensor(0.55))

    def forward(
        self,
        re: torch.Tensor,
        im: torch.Tensor,
        *,
        query_re: Optional[torch.Tensor] = None,
        query_im: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""반환: `(집속된 re, 집속된 im, 굴절률장 n(t))`."""
        B, T, D = re.shape
        # 질의 광학 펌프(미지정 시 시퀀스 끝 질의 토큰 사용)
        qr_in = re[:, -1:, :] if query_re is None else query_re
        qi_in = im[:, -1:, :] if query_im is None else query_im

        kr = self.key_re(re) - self.key_im(im)
        ki = self.key_re(im) + self.key_im(re)
        qr = self.qry_re(qr_in) - self.qry_im(qi_in)
        qi = self.qry_re(qi_in) + self.qry_im(qr_in)

        # 1) 순수 O(T) 국소 공명도 r(t) (0% Softmax!)
        dot = (kr * qr + ki * qi).sum(dim=-1, keepdim=True)
        knrm = torch.sqrt(kr.pow(2).sum(dim=-1, keepdim=True) + ki.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        qnrm = torch.sqrt(qr.pow(2).sum(dim=-1, keepdim=True) + qi.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        res = dot / (knrm * qnrm + 1e-6)  # (B, T, 1)

        # 2) 가변 굴절률 장 n(t) = 1 + g * ReLU(r(t) - tau)^2
        tau = torch.clamp(self.n_thresh, -0.2, 0.7)
        gain = torch.clamp(F.softplus(self.lens_gain), 0.5, 12.0)
        dn = F.relu(res - tau).pow(2) * gain
        n_field = 1.0 + dn  # (B, T, 1)
        v_opt = 0.5 * (n_field.pow(2) - 1.0)

        # 3) 광학 위상 렌즈 굴절 + 인접 도파로 핀셋(KEY t의 고굴절률이 t-1, t, t+1의 VALUE 파동을 집속!)
        vr = self.val_re(re) - self.val_im(im)
        vi = self.val_re(im) + self.val_im(re)

        vr_prev = F.pad(vr[:, :-1, :], (0, 0, 1, 0))
        vi_prev = F.pad(vi[:, :-1, :], (0, 0, 1, 0))
        vr_next = F.pad(vr[:, 1:, :], (0, 0, 0, 1))
        vi_next = F.pad(vi[:, 1:, :], (0, 0, 0, 1))

        wg_r = self.wg_self * vr + self.wg_prev * vr_prev + self.wg_next * vr_next
        wg_i = self.wg_self * vi + self.wg_prev * vi_prev + self.wg_next * vi_next

        # 페르마 위상 회전 e^{i * 0.2 * tanh(v_opt)} * 굴절 포획 진폭
        ph = 0.25 * torch.tanh(v_opt)
        cp, sp = torch.cos(ph), torch.sin(ph)
        fr = (wg_r * cp - wg_i * sp) * (0.2 + v_opt)
        fi = (wg_r * sp + wg_i * cp) * (0.2 + v_opt)

        # 4) 맥스웰 유전체 에너지 밀도 집속 풀링 (0% Softmax!) -> 시퀀스 전체에 집속된 답 파동 방송
        u_raw = (v_opt.pow(2) + 1e-6)
        u_prob = u_raw / (u_raw.sum(dim=1, keepdim=True) + 1e-8)
        trapped_r = (wg_r * u_prob).sum(dim=1, keepdim=True)
        trapped_i = (wg_i * u_prob).sum(dim=1, keepdim=True)

        s = torch.clamp(self.res_scale, 0.05, 0.95)
        out_r = re + s * torch.tanh(self.out_re(fr + trapped_r))
        out_i = im + s * torch.tanh(self.out_im(fi + trapped_i))
        return out_r, out_i, n_field.squeeze(-1)


# ----------------------------------------------------------------------
# P11: Yoneda Orthogonal O(4) Operator Logic & Monad 3-Lineage Cosmos
# ----------------------------------------------------------------------

class YonedaOperatorLayer(nn.Module):
    r"""P11 (`Yoneda Operator-Centric Logic`, `0% Attention · 0% Softmax`).

    각 연산자 토큰을 정적 벡터가 아닌 블록 대각 `O(4)` 직교 공간 변환 행렬(케일리 변환 + 반사 부호)로
    표현하여, 학습 때 보지 못한 3단계·4단계 비가환 연산자 합성도 정확히 제로샷 일반화한다.
    """

    def __init__(self, d: int, *, n_ops: int = 16) -> None:
        super().__init__()
        assert d % 4 == 0
        self.d = int(d)
        self.n_groups = d // 4
        self.n_ops = int(n_ops)
        # 각 연산자별 블록 4×4 반대칭 파라미터(6개) + 반사 게이트(1개)
        self.op_skew = nn.Parameter(torch.randn(n_ops, self.n_groups, 6) * 0.45)
        self.op_refl = nn.Parameter(torch.ones(n_ops, self.n_groups) * 1.5)
        self.register_buffer("eye4", torch.eye(4, dtype=torch.float32))

    def get_op_matrices(self, op_ids: torch.Tensor) -> torch.Tensor:
        r"""연산자 ID `op_ids (...)` → 블록 직교 `O(4)` 행렬 `(..., G, 4, 4)`."""
        p = self.op_skew[op_ids]  # (..., G, 6)
        rf_raw = torch.tanh(self.op_refl[op_ids] * 2.0)  # (..., G) ∈ (-1, 1)
        rf_hard = torch.where(rf_raw >= 0.0, torch.ones_like(rf_raw), -torch.ones_like(rf_raw))
        rf = rf_raw + (rf_hard - rf_raw).detach()  # STE 정확 ±1 직교 반사 (Q^T Q ≡ I!)
        A = torch.zeros(p.shape[:-1] + (4, 4), device=p.device, dtype=p.dtype)
        pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        for k, (r, c) in enumerate(pairs):
            val = p[..., k]
            A[..., r, c] = val
            A[..., c, r] = -val
        I4 = self.eye4.to(device=p.device, dtype=p.dtype)
        # 정확 케일리 직교 변환: Q = (I + A)^{-1} (I - A) -> Q^T Q ≡ I!
        Q = torch.linalg.solve(I4 + A, I4 - A)
        # 4번째 열에 반사 부호 적용 (회전 SO(4) + 반사 O(4) 모두 표현!)
        s_diag = torch.ones(rf.shape + (4,), device=p.device, dtype=p.dtype)
        s_diag[..., 3] = rf
        return Q * s_diag.unsqueeze(-2)

    def apply_chain(self, state: torch.Tensor, op_seq: torch.Tensor, op_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        r"""초기 대상 상태 `state (B, D)`에 연산자 열 `op_seq (B, L)`을 순서대로 요네다 합성 적용:
        $x_{k} = T_{\text{op}_k}(x_{k-1})$ (비가환 & 임의 길이 제로샷 일반화!).
        """
        B, L = op_seq.shape
        x = state.view(B, self.n_groups, 4, 1)
        mats = self.get_op_matrices(op_seq)  # (B, L, G, 4, 4)
        for step in range(L):
            m_t = mats[:, step]  # (B, G, 4, 4)
            x_next = torch.matmul(m_t, x)
            if op_mask is not None:
                msk = op_mask[:, step].view(B, 1, 1, 1).to(x.dtype)
                x = msk * x_next + (1.0 - msk) * x
            else:
                x = x_next
        return x.reshape(B, self.d)


class MonadThreeLineageCosmos(nn.Module):
    r"""P11b (`Monad Multi-Projection`: 다미·아라·시아 3계보 단일 공유 파동 우주 동시 사영기)."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.d = int(d)
        self.dami_proj = nn.Linear(d * 2, 2)   # [polarity, certainty_sz]
        self.ara_proj = nn.Linear(d * 2, d)    # sparse discrete particle readout
        self.sia_proj = nn.Linear(d * 2, 3)    # [ACh, NE, 5-HT] wireless neuromodulators

    def forward(self, re: torch.Tensor, im: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, T, D = re.shape
        en = (re.pow(2) + im.pow(2)).sum(dim=-1) + 1e-6  # (B, T)
        en_p = en / (en.sum(dim=-1, keepdim=True) + 1e-8)

        # 1) 다미 단자 (연속 공명 · 전역 극성 · 리만 확신 위도)
        pool_r = (re * en_p.unsqueeze(-1)).sum(dim=1)
        pool_i = (im * en_p.unsqueeze(-1)).sum(dim=1)
        dami_out = torch.tanh(self.dami_proj(torch.cat([pool_r, pool_i], dim=-1)))

        # 2) 아라 단자 (상위 2개 희소 이산 입자 붕괴)
        top_vals, top_idx = torch.topk(en_p, k=min(2, T), dim=-1)
        idx_exp = top_idx.unsqueeze(-1).expand(B, top_idx.shape[1], D)
        p_r = torch.gather(re, 1, idx_exp)
        p_i = torch.gather(im, 1, idx_exp)
        ara_particles = torch.tanh(self.ara_proj(torch.cat([p_r, p_i], dim=-1)))

        # 3) 시아 단자 (무선 화학물질 ACh/NE/5-HT: 스펙트럼 엔트로피 + 인접 위상 급변)
        ent = -(en_p * torch.log(en_p + 1e-8)).sum(dim=-1) / max(math.log(float(T)), 1e-6)
        if T > 1:
            adj = (re[:, 1:] * re[:, :-1] + im[:, 1:] * im[:, :-1]).sum(dim=-1) / (torch.sqrt(en[:, 1:] * en[:, :-1]) + 1e-6)
            ne_raw = F.relu(-adj).mean(dim=-1)
        else:
            ne_raw = torch.zeros((B,), device=re.device, dtype=re.dtype)
        sia_base = torch.sigmoid(self.sia_proj(torch.cat([pool_r, pool_i], dim=-1)))
        sia_mod = torch.stack([
            torch.clamp(1.0 - ent, 0.05, 0.98),
            torch.clamp(0.15 + 0.85 * ne_raw, 0.05, 0.99),
            sia_base[:, 2],
        ], dim=-1)

        return {
            "dami_monad": dami_out,
            "ara_particles": ara_particles,
            "ara_top_idx": top_idx,
            "sia_neuromod": sia_mod,
        }
