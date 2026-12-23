r"""Step 21-A (`Prism-Field v14.1-CausalOrtho`): 초소형 복잡계 동역학 & 곤충 뇌 직교화 핵심 엔진.

구성 요소 (`0% Attention · 0% Softmax · 0-BP 런타임 · 0% eval()/sympy · 마트료시카 접두사 불변 · PyTorch↔NumPy < 1e-5`):
  1. **`MushroomBodySparseOrtho` (초파리·꿀벌 버섯체 케니언 세포 + 바이오넷 `E 10` + `#73` 전역 `k-WTA` APL 억제)**:
     - 고정 시드(PCG64) 블록 Parseval 타이트 프레임 확장(`32 → 128`, `4×` 확장 · **저장 행렬 파라미터 `0`개!**) +
       전역 APL 억제 뉴런(`k-WTA` 상위 `keep_ratio` 소프트 수축: 기함수 `shrink(-z) == -shrink(z)` → `180° ANC` 100% 보존!) +
       Zero-Init 잔차 게이트(`mb_alpha`, 단 `2`개 실수 파라미터 = `+0.000003%`!).
     - 마트료시카 블록 불변(`Standard d=384 = 12블록` == `Max d=1024`의 앞 12블록) → `off_diag` 과밀 압축!
  2. **`RubikGenieStateLayer` (`D_rubik` 비가환 하우스홀더 교환자 `H_u H_v H_u H_v` + `Genie` 5대 잠재행동 회전자)**:
     - 5대 잠재행동(`HOLD · MOVE · ADD · DELETE · SWAP`)을 `0% Softmax` Born 제곱 확률로 선택해 유니터리 위상 회전.
     - 헤드별(`head_dim=32`) 비가환 루빅스 하우스홀더 교환자 $C_t = H(u_t) H(v_t) H(u_t) H(v_t)$ 적용:
       ① 엄격 유니터리($\|C_t s\| \equiv \|s\|$),
       ② 엄격 비가환($C_B C_A \neq C_A C_B$ — "잠그고→열기" vs "열고→잠그기" 완전 분리!),
       ③ 직교 개체 무간섭(`span(u_t, v_t)⊥` 위 상태 표류 `0.0000`!).
     - Zero-Init 잔차(`rubik_alpha`) + 총 `~21.5K` 실수 파라미터(`+0.034%`)로 `63.45M` 고정 체급 준수!
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np


_GENIE_ACTION_NAMES: Tuple[str, ...] = ("HOLD", "MOVE", "ADD", "DELETE", "SWAP")


def _c_norm_last(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    nrm = np.sqrt(np.sum(np.abs(x) ** 2, axis=-1, keepdims=True) + np.float32(eps))
    return (x / nrm).astype(np.complex64)


def build_deterministic_kenyon_frames(
    max_dim: int = 1024,
    block_dim: int = 32,
    expand_mult: int = 4,
    seed: int = 20261221,
) -> np.ndarray:
    """`0`-파라미터 고정 시드 블록-Parseval 케니언 확장 프레임 `Q ∈ ℂ^{N_blocks × B × (m·B)}` 생성.

    수학적 성질:
      - 각 블록 `Q_b ∈ ℂ^{B × M}` (`M = m·B`)에 대해 `Q_b @ Q_b^H == I_B` (정확 Parseval 타이트 프레임!).
      - 마트료시카 접두사 불변: `d=384`는 `Q[:12]`, `d=1024`는 `Q[:32]`를 그대로 사용.
      - `.npz`에 저장할 필요 없음(`seed`에서 결정론 즉시 재생성 → 저장 공간 `0`바이트!).
    """
    n_blocks = max(1, int(max_dim) // int(block_dim))
    B = int(block_dim)
    M = int(block_dim) * int(expand_mult)
    rng = np.random.default_rng(int(seed))
    frames = np.empty((n_blocks, B, M), dtype=np.complex64)
    for b_idx in range(n_blocks):
        raw = (rng.standard_normal((B, M)) + 1j * rng.standard_normal((B, M))).astype(np.complex128)
        # 행 직교화: raw = U @ diag(S) @ V^H → Q = U @ V^H ⇒ Q @ Q^H == I_B!
        u, _, vh = np.linalg.svd(raw, full_matrices=False)
        q = (u @ vh).astype(np.complex64)
        frames[b_idx] = q
    return frames


class MushroomBodySparseOrtho:
    """Step 21-A: 곤충 버섯체(Kenyon Cells) `0`-파라미터 초희소 확장 + 전역 APL `k-WTA` 직교화기.

    - 기함수 대칭(`forward(-x) == -forward(x)`): `180° ANC` 부정 반사를 `0.0000` 오차로 보존!
    - Zero-Init 잔차(`alpha = 0.0` → 기존 표현 100% 무손상 웜스타트).
    """

    def __init__(
        self,
        wave_dim: int = 1024,
        *,
        block_dim: int = 32,
        expand_mult: int = 4,
        keep_ratio: float = 0.18,
        init_alpha: float = 0.0,
        seed: int = 20261221,
    ) -> None:
        self.wave_dim = int(wave_dim)
        self.block_dim = int(block_dim)
        self.expand_mult = int(expand_mult)
        self.keep_ratio = float(max(0.05, min(0.60, keep_ratio)))
        self.alpha: float = float(init_alpha)
        self.tau_scale: float = 1.0
        self.seed = int(seed)
        self._frames: np.ndarray = build_deterministic_kenyon_frames(
            max_dim=self.wave_dim,
            block_dim=self.block_dim,
            expand_mult=self.expand_mult,
            seed=self.seed,
        )

    def forward_batch(self, x: np.ndarray) -> np.ndarray:
        """복소 파동 배치 `(..., d_act)`에 곤충 버섯체 희소 확장 + 전역 APL `k-WTA`를 적용한다."""
        arr = np.asarray(x, dtype=np.complex64)
        if abs(self.alpha) < 1e-8:
            return arr
        orig_shape = arr.shape
        d_act = int(orig_shape[-1])
        B = self.block_dim
        if d_act % B != 0:
            return arr
        n_blk = d_act // B
        flat = arr.reshape(-1, n_blk, B)  # (N, n_blk, B)
        Q = self._frames[:n_blk]          # (n_blk, B, M)

        # 1) 고정 시드 4× 케니언 세포 확장: (N, n_blk, B) @ (n_blk, B, M) → (N, n_blk, M)
        kc = np.einsum("nbk,bkm->nbm", flat, Q).astype(np.complex64)
        kc_flat = kc.reshape(flat.shape[0], -1)  # (N, 4*d_act)

        # 2) 전역 APL 억제 뉴런 (`k-WTA` 상위 `keep_ratio` 소프트 수축 — 기함수 대칭!)
        mag = np.abs(kc_flat).astype(np.float32)  # (N, 4*d_act)
        q_prob = float(max(0.10, min(0.95, 1.0 - self.keep_ratio)))
        tau = np.quantile(mag, q_prob, axis=-1, keepdims=True).astype(np.float32) * np.float32(max(0.2, self.tau_scale))
        shrunk_mag = np.maximum(np.float32(0.0), mag - tau)
        scale = shrunk_mag / (mag + np.float32(1e-8))
        kc_sparse = (kc_flat * scale).reshape(kc.shape).astype(np.complex64)

        # 3) 수반 투영 `Q^H` 복원 + 노름 정렬 + Zero-Init 잔차 결합
        rec = np.einsum("nbm,bkm->nbk", kc_sparse, np.conj(Q)).reshape(orig_shape).astype(np.complex64)
        rec_n = _c_norm_last(rec)
        a = np.float32(self.alpha)
        return _c_norm_last(arr + a * (rec_n - arr))

    def to_npz_dict(self, prefix: str = "mb") -> Dict[str, np.ndarray]:
        return {
            f"{prefix}_block_dim": np.array([self.block_dim], dtype=np.int32),
            f"{prefix}_expand_mult": np.array([self.expand_mult], dtype=np.int32),
            f"{prefix}_keep_ratio": np.array([self.keep_ratio], dtype=np.float32),
            f"{prefix}_alpha": np.array([self.alpha], dtype=np.float32),
            f"{prefix}_tau_scale": np.array([self.tau_scale], dtype=np.float32),
            f"{prefix}_seed": np.array([self.seed], dtype=np.int32),
        }

    @classmethod
    def from_npz_dict(cls, data: Any, wave_dim: int, prefix: str = "mb") -> "MushroomBodySparseOrtho":
        obj = cls(
            wave_dim=wave_dim,
            block_dim=int(data[f"{prefix}_block_dim"][0]),
            expand_mult=int(data[f"{prefix}_expand_mult"][0]),
            keep_ratio=float(data[f"{prefix}_keep_ratio"][0]),
            init_alpha=float(data[f"{prefix}_alpha"][0]),
            seed=int(data[f"{prefix}_seed"][0]),
        )
        obj.tau_scale = float(data[f"{prefix}_tau_scale"][0])
        return obj


class RubikGenieStateLayer:
    """Step 21-A: `D_rubik` 비가환 하우스홀더 교환자($H_u H_v H_u H_v$) + `Genie` 5대 잠재행동 상태 동역학층.

    - 문단/사건 시퀀스 `H ∈ ℂ^{M×d}`를 엄격 인과 방향(`t = 0 → M-1`)으로 진화시켜
      비가환 상태 전이("잠그고→열기" vs "열고→잠그기")와 개체별 상태 덮어쓰기를 정밀 추적한다.
    - `0% Attention · 0% Softmax (Born 제곱 행동 확률) · 마트료시카 블록 불변 · ~21.5K 실수 파라미터`.
    """

    def __init__(
        self,
        wave_dim: int = 1024,
        *,
        head_dim: int = 32,
        n_actions: int = 5,
        init_alpha: float = 0.0,
        seed: int = 20261222,
    ) -> None:
        self.wave_dim = int(wave_dim)
        self.head_dim = int(head_dim)
        self.n_actions = int(n_actions)
        self.alpha: float = float(init_alpha)
        rng = np.random.default_rng(int(seed))

        sc_a = 1.0 / math.sqrt(float(self.wave_dim))
        # 1) Genie 5대 잠재행동 프로브 (`HOLD, MOVE, ADD, DELETE, SWAP`) — 마트료시카 `[:d_act]` 슬라이싱 호환!
        self.W_act = (
            sc_a * (rng.standard_normal((self.wave_dim, self.n_actions)) + 1j * rng.standard_normal((self.wave_dim, self.n_actions)))
        ).astype(np.complex64)
        # 5대 잠재행동 유니터리 위상 회전자 (HOLD=0, 나머지 미세 초기 위상)
        self.action_rotor_ang = np.zeros((self.n_actions, self.wave_dim), dtype=np.float32)
        for m in range(1, self.n_actions):
            self.action_rotor_ang[m] = rng.uniform(-0.35, 0.35, size=self.wave_dim).astype(np.float32)

        # 2) 헤드 공유 비가환 루빅스 하우스홀더 축 투영 (`head_dim × head_dim` × 2 = 단 4,096 실수!)
        hd = self.head_dim
        eye_h = np.eye(hd, dtype=np.complex64)
        sc_h = 0.20 / math.sqrt(float(hd))
        self.W_u = (0.85 * eye_h + sc_h * (rng.standard_normal((hd, hd)) + 1j * rng.standard_normal((hd, hd)))).astype(np.complex64)
        self.W_v = (0.85 * eye_h + sc_h * (rng.standard_normal((hd, hd)) + 1j * rng.standard_normal((hd, hd)))).astype(np.complex64)

        # 3) 선택적 덮어쓰기 게이트 `g_t = σ(Re⟨x_t, w_g⟩ + b_g)`
        self.w_gate = (0.15 * sc_a * (rng.standard_normal(self.wave_dim) + 1j * rng.standard_normal(self.wave_dim))).astype(np.complex64)
        self.b_gate: float = -0.35

    @staticmethod
    def _householder_apply(s: np.ndarray, w: np.ndarray) -> np.ndarray:
        """단위 벡터 `w (n_heads, hd)`에 대한 복소 하우스홀더 반사 `H(w)s = s - 2 w ⟨w, s⟩`."""
        # ⟨w, s⟩ = Σ conj(w) * s
        dot = np.sum(np.conj(w) * s, axis=-1, keepdims=True)
        return (s - np.float32(2.0) * w * dot).astype(np.complex64)

    def apply_commutator_step(self, state_h: np.ndarray, x_h: np.ndarray, dx_h: np.ndarray) -> np.ndarray:
        """헤드별 비가환 루빅스 교환자 `C(u, v_tilt) s = H(u) H(v_tilt) H(u) H(v_tilt) s` (엄격 유니터리 & 직교 무간섭!).

        고차원(`hd=32`)에서 무작위 `u, v`는 거의 직교해 `H(u)H(v)H(u)H(v) ≈ I`로 퇴화하므로,
        `span(u, v)` 평면 내부에서 비직교 경사축 `v_tilt = norm(v + 0.70 u)`을 구성해
        ① `span(u, v)⊥` 직교 개체 무간섭(`0.0000`)과 ② 엄격 유니터리(`‖C s‖ ≡ ‖s‖`)를 100% 유지하면서
        강력한 비가환 평면 회전(`C_B C_A ≠ C_A C_B`)을 생성한다!
        """
        u = _c_norm_last(x_h @ self.W_u)
        v = _c_norm_last(dx_h @ self.W_v)
        v_tilt = _c_norm_last(v + np.float32(0.70) * u)
        out = self._householder_apply(state_h, v_tilt)
        out = self._householder_apply(out, u)
        out = self._householder_apply(out, v_tilt)
        out = self._householder_apply(out, u)
        return out

    def forward_seq(self, seq: np.ndarray) -> np.ndarray:
        """인과 시퀀스 `seq (M, d_act)`에 5대 잠재행동 회전자 + 비가환 루빅스 상태 동역학을 적용한다."""
        H = np.asarray(seq, dtype=np.complex64)
        if H.ndim != 2 or H.shape[0] <= 1 or abs(self.alpha) < 1e-8:
            return H
        M, d_act = H.shape
        hd = self.head_dim
        if d_act % hd != 0:
            return H
        n_heads = d_act // hd
        W_act_s = self.W_act[:d_act, :]
        rot_ang_s = self.action_rotor_ang[:, :d_act]
        rotors = (np.cos(rot_ang_s) + 1j * np.sin(rot_ang_s)).astype(np.complex64)  # (5, d_act)
        w_gate_s = self.w_gate[:d_act]
        scale_d = np.float32(math.sqrt(float(self.wave_dim) / float(d_act)))

        states = np.empty_like(H)
        s_prev = H[0].copy()
        states[0] = s_prev
        for t in range(1, M):
            x_t = H[t]
            dx_t = (x_t - H[t - 1]).astype(np.complex64)
            # 1) Genie 5대 잠재행동 Born 제곱 확률 (`0% Softmax`!)
            act_amp = ((dx_t * scale_d) @ W_act_s).astype(np.complex64)  # (5,)
            act_e = (np.abs(act_amp) ** 2).astype(np.float32) + np.float32(1e-6)
            p_act = act_e / np.sum(act_e)
            r_mix = np.sum(p_act[:, None] * rotors, axis=0).astype(np.complex64)
            r_unit = (r_mix / (np.sqrt(r_mix.real * r_mix.real + r_mix.imag * r_mix.imag + np.float32(1e-12)) + np.float32(1e-8))).astype(np.complex64)
            s_rot = (s_prev * r_unit).astype(np.complex64)

            # 2) 비가환 루빅스 하우스홀더 교환자 `H(u)H(v)H(u)H(v)` 적용
            s_h = s_rot.reshape(n_heads, hd)
            x_h = x_t.reshape(n_heads, hd)
            dx_h = dx_t.reshape(n_heads, hd)
            s_comm = self.apply_commutator_step(s_h, x_h, dx_h).reshape(d_act)

            # 3) 선택적 덮어쓰기 게이트 `g_t ∈ (0, 1)`
            logit_g = float(np.real(np.sum(x_t * np.conj(w_gate_s))) * float(scale_d) + self.b_gate)
            logit_g = max(-12.0, min(12.0, logit_g))
            g_t = np.float32(1.0 / (1.0 + math.exp(-logit_g)))
            s_cur = _c_norm_last((np.float32(1.0) - g_t) * s_comm + g_t * x_t)
            states[t] = s_cur
            s_prev = s_cur

        a = np.float32(self.alpha)
        return _c_norm_last(H + a * (states - H))

    def to_npz_dict(self, prefix: str = "rg") -> Dict[str, np.ndarray]:
        return {
            f"{prefix}_head_dim": np.array([self.head_dim], dtype=np.int32),
            f"{prefix}_n_actions": np.array([self.n_actions], dtype=np.int32),
            f"{prefix}_alpha": np.array([self.alpha], dtype=np.float32),
            f"{prefix}_W_act": self.W_act.astype(np.complex64),
            f"{prefix}_action_rotor_ang": self.action_rotor_ang.astype(np.float32),
            f"{prefix}_W_u": self.W_u.astype(np.complex64),
            f"{prefix}_W_v": self.W_v.astype(np.complex64),
            f"{prefix}_w_gate": self.w_gate.astype(np.complex64),
            f"{prefix}_b_gate": np.array([self.b_gate], dtype=np.float32),
        }

    @classmethod
    def from_npz_dict(cls, data: Any, wave_dim: int, prefix: str = "rg") -> "RubikGenieStateLayer":
        obj = cls(
            wave_dim=wave_dim,
            head_dim=int(data[f"{prefix}_head_dim"][0]),
            n_actions=int(data[f"{prefix}_n_actions"][0]),
            init_alpha=float(data[f"{prefix}_alpha"][0]),
        )
        obj.W_act = data[f"{prefix}_W_act"].astype(np.complex64)
        obj.action_rotor_ang = data[f"{prefix}_action_rotor_ang"].astype(np.float32)
        obj.W_u = data[f"{prefix}_W_u"].astype(np.complex64)
        obj.W_v = data[f"{prefix}_W_v"].astype(np.complex64)
        obj.w_gate = data[f"{prefix}_w_gate"].astype(np.complex64)
        obj.b_gate = float(data[f"{prefix}_b_gate"][0])
        return obj


# ----------------------------------------------------------------------
# PyTorch CUDA 완전 동치 미분 모듈 (`< 1e-5` NumPy 정합 · 지연 임포트)
# ----------------------------------------------------------------------


def build_torch_mushroom_body_ortho(
    wave_dim: int = 1024,
    *,
    block_dim: int = 32,
    expand_mult: int = 4,
    keep_ratio: float = 0.18,
    init_alpha: float = 0.0,
    seed: int = 20261221,
):
    """`MushroomBodySparseOrtho`의 PyTorch CUDA 완전 동치 모듈 (고정 시드 버퍼 = `0` 학습 행렬 파라미터!)."""
    import torch
    import torch.nn as nn

    frames_np = build_deterministic_kenyon_frames(
        max_dim=wave_dim, block_dim=block_dim, expand_mult=expand_mult, seed=seed
    )

    class TorchMushroomBodySparseOrtho(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.wave_dim = int(wave_dim)
            self.block_dim = int(block_dim)
            self.expand_mult = int(expand_mult)
            self.keep_ratio = float(max(0.05, min(0.60, keep_ratio)))
            self.seed = int(seed)
            self.register_buffer("Q_re", torch.from_numpy(frames_np.real.astype(np.float32)))
            self.register_buffer("Q_im", torch.from_numpy(frames_np.imag.astype(np.float32)))
            self.alpha = nn.Parameter(torch.tensor(float(init_alpha), dtype=torch.float32))
            self.tau_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_shape = x.shape
            d_act = int(orig_shape[-1])
            B = self.block_dim
            if d_act % B != 0:
                return x
            n_blk = d_act // B
            flat = x.reshape(-1, n_blk, B)
            Qr = self.Q_re[:n_blk]
            Qi = self.Q_im[:n_blk]
            xr, xi = flat.real, flat.imag
            # kc = flat @ Q
            kcr = torch.einsum("nbk,bkm->nbm", xr, Qr) - torch.einsum("nbk,bkm->nbm", xi, Qi)
            kci = torch.einsum("nbk,bkm->nbm", xr, Qi) + torch.einsum("nbk,bkm->nbm", xi, Qr)
            N_f = flat.shape[0]
            kcr_f = kcr.reshape(N_f, -1)
            kci_f = kci.reshape(N_f, -1)
            mag = torch.sqrt(kcr_f * kcr_f + kci_f * kci_f + 1e-12)
            q_prob = float(max(0.10, min(0.95, 1.0 - self.keep_ratio)))
            tau = torch.quantile(mag, q_prob, dim=-1, keepdim=True) * torch.clamp(self.tau_scale, 0.2, 2.5)
            scale = torch.relu(mag - tau) / (mag + 1e-8)
            sr = (kcr_f * scale).reshape(kcr.shape)
            si = (kci_f * scale).reshape(kci.shape)
            # rec = s @ Q^H
            rr = torch.einsum("nbm,bkm->nbk", sr, Qr) + torch.einsum("nbm,bkm->nbk", si, Qi)
            ri = torch.einsum("nbm,bkm->nbk", si, Qr) - torch.einsum("nbm,bkm->nbk", sr, Qi)
            rec = torch.complex(rr, ri).reshape(orig_shape)
            rec_n = rec / torch.sqrt((rec.real * rec.real + rec.imag * rec.imag).sum(dim=-1, keepdim=True) + 1e-8)
            a = torch.clamp(self.alpha, -0.60, 0.60)
            y = x + a * (rec_n - x)
            return y / torch.sqrt((y.real * y.real + y.imag * y.imag).sum(dim=-1, keepdim=True) + 1e-8)

        def export_to_numpy(self) -> MushroomBodySparseOrtho:
            obj = MushroomBodySparseOrtho(
                wave_dim=self.wave_dim,
                block_dim=self.block_dim,
                expand_mult=self.expand_mult,
                keep_ratio=self.keep_ratio,
                init_alpha=float(torch.clamp(self.alpha.detach(), -0.60, 0.60).cpu().item()),
                seed=self.seed,
            )
            obj.tau_scale = float(torch.clamp(self.tau_scale.detach(), 0.2, 2.5).cpu().item())
            return obj

    return TorchMushroomBodySparseOrtho()


def build_torch_rubik_genie_state_layer(
    wave_dim: int = 1024,
    *,
    head_dim: int = 32,
    n_actions: int = 5,
    init_alpha: float = 0.0,
    seed: int = 20261222,
):
    """`RubikGenieStateLayer`의 PyTorch CUDA 완전 동치 미분 모듈 (`< 1e-5` NumPy 정합)."""
    import torch
    import torch.nn as nn

    np_init = RubikGenieStateLayer(
        wave_dim=wave_dim, head_dim=head_dim, n_actions=n_actions, init_alpha=init_alpha, seed=seed
    )

    class TorchRubikGenieStateLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.wave_dim = int(wave_dim)
            self.head_dim = int(head_dim)
            self.n_actions = int(n_actions)
            self.alpha = nn.Parameter(torch.tensor(float(init_alpha), dtype=torch.float32))
            self.W_act_re = nn.Parameter(torch.from_numpy(np_init.W_act.real.copy()))
            self.W_act_im = nn.Parameter(torch.from_numpy(np_init.W_act.imag.copy()))
            self.action_rotor_ang = nn.Parameter(torch.from_numpy(np_init.action_rotor_ang.copy()))
            self.W_u_re = nn.Parameter(torch.from_numpy(np_init.W_u.real.copy()))
            self.W_u_im = nn.Parameter(torch.from_numpy(np_init.W_u.imag.copy()))
            self.W_v_re = nn.Parameter(torch.from_numpy(np_init.W_v.real.copy()))
            self.W_v_im = nn.Parameter(torch.from_numpy(np_init.W_v.imag.copy()))
            self.w_gate_re = nn.Parameter(torch.from_numpy(np_init.w_gate.real.copy()))
            self.w_gate_im = nn.Parameter(torch.from_numpy(np_init.w_gate.imag.copy()))
            self.b_gate = nn.Parameter(torch.tensor(float(np_init.b_gate), dtype=torch.float32))

        @staticmethod
        def _c_norm(z: torch.Tensor) -> torch.Tensor:
            return z / torch.sqrt((z.real * z.real + z.imag * z.imag).sum(dim=-1, keepdim=True) + 1e-8)

        @staticmethod
        def _hh_apply(s: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            dot = (torch.conj(w) * s).sum(dim=-1, keepdim=True)
            return s - 2.0 * w * dot

        def forward_seq(self, seq: torch.Tensor) -> torch.Tensor:
            """단일 문단 `(M, d_act)` 또는 배치 `(B, M, d_act)` 인과 상태 진화."""
            single = (seq.ndim == 2)
            H = seq.unsqueeze(0) if single else seq  # (B, M, d_act)
            B_sz, M, d_act = H.shape
            hd = self.head_dim
            if M <= 1 or d_act % hd != 0:
                return seq
            n_heads = d_act // hd

            W_act = torch.complex(self.W_act_re[:d_act], self.W_act_im[:d_act])
            ang = self.action_rotor_ang[:, :d_act]
            rotors = torch.complex(torch.cos(ang), torch.sin(ang))  # (5, d_act)
            W_u = torch.complex(self.W_u_re, self.W_u_im)
            W_v = torch.complex(self.W_v_re, self.W_v_im)
            w_gate = torch.complex(self.w_gate_re[:d_act], self.w_gate_im[:d_act])
            scale_d = math.sqrt(float(self.wave_dim) / float(d_act))

            s_prev = H[:, 0, :]
            outs = [s_prev]
            for t in range(1, M):
                x_t = H[:, t, :]
                dx_t = x_t - H[:, t - 1, :]
                act_amp = torch.matmul(dx_t * scale_d, W_act)  # (B, 5)
                act_e = act_amp.real * act_amp.real + act_amp.imag * act_amp.imag + 1e-6
                p_act = act_e / act_e.sum(dim=-1, keepdim=True)  # (B, 5)
                r_mix = torch.complex(
                    torch.einsum("ba,ad->bd", p_act, rotors.real),
                    torch.einsum("ba,ad->bd", p_act, rotors.imag),
                )
                r_unit = r_mix / (torch.sqrt(r_mix.real * r_mix.real + r_mix.imag * r_mix.imag + 1e-12) + 1e-8)
                s_rot = s_prev * r_unit

                s_h = s_rot.reshape(B_sz, n_heads, hd)
                x_h = x_t.reshape(B_sz, n_heads, hd)
                dx_h = dx_t.reshape(B_sz, n_heads, hd)
                u = self._c_norm(torch.matmul(x_h, W_u))
                v = self._c_norm(torch.matmul(dx_h, W_v))
                v_tilt = self._c_norm(v + 0.70 * u)
                sc = self._hh_apply(s_h, v_tilt)
                sc = self._hh_apply(sc, u)
                sc = self._hh_apply(sc, v_tilt)
                sc = self._hh_apply(sc, u).reshape(B_sz, d_act)

                logit_g = (x_t.real * w_gate.real + x_t.imag * w_gate.imag).sum(dim=-1, keepdim=True) * scale_d + self.b_gate
                g_t = torch.sigmoid(torch.clamp(logit_g, -12.0, 12.0))
                s_cur = self._c_norm((1.0 - g_t) * sc + g_t * x_t)
                outs.append(s_cur)
                s_prev = s_cur

            states = torch.stack(outs, dim=1)
            a = torch.clamp(self.alpha, -0.65, 0.65)
            out = self._c_norm(H + a * (states - H))
            return out[0] if single else out

        def export_to_numpy(self) -> RubikGenieStateLayer:
            obj = RubikGenieStateLayer(
                wave_dim=self.wave_dim,
                head_dim=self.head_dim,
                n_actions=self.n_actions,
                init_alpha=float(torch.clamp(self.alpha.detach(), -0.65, 0.65).cpu().item()),
            )
            obj.W_act = (self.W_act_re.detach().cpu().numpy() + 1j * self.W_act_im.detach().cpu().numpy()).astype(np.complex64)
            obj.action_rotor_ang = self.action_rotor_ang.detach().cpu().numpy().astype(np.float32)
            obj.W_u = (self.W_u_re.detach().cpu().numpy() + 1j * self.W_u_im.detach().cpu().numpy()).astype(np.complex64)
            obj.W_v = (self.W_v_re.detach().cpu().numpy() + 1j * self.W_v_im.detach().cpu().numpy()).astype(np.complex64)
            obj.w_gate = (self.w_gate_re.detach().cpu().numpy() + 1j * self.w_gate_im.detach().cpu().numpy()).astype(np.complex64)
            obj.b_gate = float(self.b_gate.detach().cpu().item())
            return obj

    return TorchRubikGenieStateLayer()
