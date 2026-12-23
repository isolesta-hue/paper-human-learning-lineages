r"""Step 19 (Option A): 최신 수치선형대수 기반 복소 파동 연산 효율화 엔진 (`wave_math_opt.py`).

`0% Attention · 0% Softmax · 0-BP 런타임 · 0% eval()/exec()/sympy · 0% 체급 강제 증가`:
  1. **가우스 3M 복소 행렬곱 (`Gauss3MComplexGEMM`)** — 재학습 `0%` · 실수 행렬곱 `4회 → 3회 (-25% FLOPs)`:
     - `P1 = Ar @ Br`, `P2 = Ai @ Bi`, `P3 = (Ar + Ai) @ (Br + Bi)`
     - `Re = P1 - P2`, `Im = P3 - P1 - P2`
     - Rust `ABI 8080` 단일 패스 SIMD 분리/결합(`helix_rs_split_gauss3m_f32`, `helix_rs_combine_gauss3m_f32`) +
       호스트 RAM 예산(4GB PC `<= 48 MB`, 고사양/클라우드 `<= 384 MB`) 내 읽기전용 동결 가중치 안전 캐시!
  2. **무나눗셈 Compact WY 청크 병렬 하우스홀더-델타 (`compact_wy_selective_delta_torch` / `_np`)**:
     - 순차 루프 $S_t = \lambda_t (S_{t-1} - \beta_t (S_{t-1} k_t) k_t^H) + \eta_t v_t k_t^H$ 를
       나눗셈 0회의 쌍별 감쇠 $\Gamma_{j, r} = \prod_{p=r+1}^j \lambda_p$ 와 단위 하삼각 WY 시스템
       $(I + M)[W_{\text{wy}} \mid U_{\text{wy}}] = [\text{diag}(\beta \odot \Gamma_{:,-1}) K \mid \text{diag}(\eta) V]$ 로
       **수학적으로 100% 동치(`오차 < 1e-5`)** 청크 병렬 행렬곱(GEMM)으로 변환!
     - GPU 학습 시 시퀀스 루프를 `L → L/C` (예: `48 → 3`, `sd_doc`은 `1` 청크 루프 0회!)로 압축하면서,
       추론 시에는 기존의 `O(1)` 고정 메모리 Rust `ABI 8070/8080` 순환을 100% 그대로 보존한다.
  3. **`ComplexMuon` 극분해 직교 옵티마이저 (`complex_newton_schulz5_torch` / `build_complex_muon_adamw`)**:
     - 5단계 에르미트 Newton-Schulz 다항식 $(a, b, c) = (3.4445, -4.7750, 2.0315)$ 로
       2D/3D 복소 가중치 행렬 `(w_re, w_im)`의 모멘텀을 유니터리/직교 행렬 $U V^H$ 방향으로 정렬해
       학습 효율(`~2×`)과 초구면 특이값 균일성(`off_diag` 자연 억제)을 동시 강화하고,
       1D 벡터·스칼라·하우스홀더 반사 벡터는 `AdamW`로 정밀 분리한다.
"""

from __future__ import annotations

import ctypes
import math
import os
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..rust_accel import get_rust_core


# ----------------------------------------------------------------------
# 1. 가우스 3M 복소 행렬곱 (`Gauss3MComplexGEMM`, 재학습 0% · -25% FLOPs)
# ----------------------------------------------------------------------


def _detect_host_ram_gb() -> float:
    """외부 의존성 없이 호스트 총 물리 RAM(GB)을 경량 조회한다 (4GB 저사양 PC 자동 보호!)."""
    try:
        if os.name == "nt":
            class _MEMSTAT(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MEMSTAT()
            st.dwLength = ctypes.sizeof(_MEMSTAT)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return float(st.ullTotalPhys) / (1024.0 ** 3)
        elif hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_sz = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_sz > 0:
                return float(pages * page_sz) / (1024.0 ** 3)
    except Exception:
        pass
    return 4.0


class Gauss3MComplexGEMM:
    """적응형 가우스 3M 복소 행렬곱 엔진 (`P1=ArBr`, `P2=AiBi`, `P3=(Ar+Ai)(Br+Bi)`).

    - **무결성 보장**: `weight.flags.writeable == False` 인 동결 가중치만 `(Wr, Wi, Ws)` 캐시에 등록해
      학습/변경 중 구버전 캐시 오염 위험을 원천 차단(`0%`).
    - **4GB 저사양 PC 메모리 보호**: 물리 RAM `<= 6 GB` 호스트에서는 캐시 한도를 `48 MB`로 제한해
      `v13 Standard (D=384, 6L+6FFN ≈ 21 MB)` 전 층을 수용하면서 OOM을 방지하고,
      클라우드/고사양 호스트(`> 6 GB`)에서는 `384 MB`까지 허용해 `v13 Max-Scale (D=1024, 12L+12FFN ≈ 288 MB)`
      전 층을 100% 캐시 가속한다.
    """

    def __init__(self, max_cache_mb: Optional[float] = None) -> None:
        self.host_ram_gb = _detect_host_ram_gb()
        env_mb = os.environ.get("HELIX_GAUSS3M_CACHE_MB", "").strip()
        if max_cache_mb is not None:
            cap_mb = float(max_cache_mb)
        elif env_mb:
            try:
                cap_mb = float(env_mb)
            except Exception:
                cap_mb = 48.0 if self.host_ram_gb <= 6.5 else 384.0
        else:
            cap_mb = 48.0 if self.host_ram_gb <= 6.5 else 384.0
        self.max_cache_bytes: int = max(0, int(cap_mb * 1024 * 1024))
        self._cache: "OrderedDict[Tuple[int, Tuple[int, int], Tuple[int, int]], Tuple[np.ndarray, np.ndarray, np.ndarray, int]]" = OrderedDict()
        self._cache_bytes: int = 0
        self.stats: Dict[str, int] = {"calls_3m": 0, "calls_cgemm": 0, "cache_hits": 0, "cache_misses": 0}

    @property
    def enabled(self) -> bool:
        return os.environ.get("HELIX_DISABLE_GAUSS3M", "").strip().lower() not in ("1", "true", "yes")

    def clear_cache(self) -> None:
        self._cache.clear()
        self._cache_bytes = 0

    @staticmethod
    def _split_c64(arr: np.ndarray, use_rust: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if use_rust:
            rc = get_rust_core()
            if rc.has_gauss3m_kernel:
                return rc.split_gauss3m(arr)
        re = np.ascontiguousarray(arr.real, dtype=np.float32)
        im = np.ascontiguousarray(arr.imag, dtype=np.float32)
        sm = np.empty_like(re)
        np.add(re, im, out=sm)
        return re, im, sm

    @staticmethod
    def _combine_3m(
        p1: np.ndarray,
        p2: np.ndarray,
        p3: np.ndarray,
        bias: Optional[np.ndarray],
        use_rust: bool,
    ) -> np.ndarray:
        if use_rust:
            rc = get_rust_core()
            if rc.has_gauss3m_kernel:
                return rc.combine_gauss3m(p1, p2, p3, bias=bias)
        out = np.empty(p1.shape, dtype=np.complex64)
        re = p1 - p2
        im = p3 - p1
        im -= p2
        if bias is not None:
            re += bias.real
            im += bias.imag
        out.real = re
        out.imag = im
        return out

    def _get_cached_w(
        self,
        weight: np.ndarray,
        use_rust: bool,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if self.max_cache_bytes <= 0 or weight.flags.writeable:
            return None
        key = (int(weight.ctypes.data), (int(weight.shape[0]), int(weight.shape[1])), (int(weight.strides[0]), int(weight.strides[1])))
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            self.stats["cache_hits"] += 1
            return hit[0], hit[1], hit[2]
        need_bytes = int(weight.size) * 4 * 3  # Wr, Wi, Ws (float32)
        if need_bytes > self.max_cache_bytes:
            return None
        self.stats["cache_misses"] += 1
        wr, wi, ws = self._split_c64(weight, use_rust=use_rust)
        while self._cache and (self._cache_bytes + need_bytes > self.max_cache_bytes):
            _, old = self._cache.popitem(last=False)
            self._cache_bytes -= old[3]
        self._cache[key] = (wr, wi, ws, need_bytes)
        self._cache_bytes += need_bytes
        return wr, wi, ws

    def matmul(
        self,
        x: np.ndarray,
        weight: np.ndarray,
        bias: Optional[np.ndarray] = None,
        *,
        use_rust: bool = True,
        force_3m: bool = False,
    ) -> np.ndarray:
        """복소 선형 투영 `x @ weight + bias` — 실측 이득 구간에서 가우스 3M SGEMM 자동 가속."""
        if (not self.enabled and not force_3m) or weight.ndim != 2 or x.ndim < 1:
            self.stats["calls_cgemm"] += 1
            y = (x @ weight).astype(np.complex64)
            return (y + bias).astype(np.complex64) if bias is not None else y

        single_1d = (x.ndim == 1)
        x2 = x[None, :] if single_1d else x.reshape(-1, x.shape[-1])
        m, k = int(x2.shape[0]), int(x2.shape[1])
        n = int(weight.shape[1])

        w_split = self._get_cached_w(weight, use_rust=use_rust)
        # 실측 분기점: 캐시 히트 시 M==1 또는 M>=32 & K>=256, 미캐시 시 M>=160 & K>=384에서 3M이 CGEMM 우세!
        should_3m = force_3m or (
            (w_split is not None and k >= 256 and n >= 256 and (m == 1 or m >= 32))
            or (w_split is None and m >= 160 and k >= 384 and n >= 384)
        )
        if not should_3m:
            self.stats["calls_cgemm"] += 1
            y = (x @ weight).astype(np.complex64)
            return (y + bias).astype(np.complex64) if bias is not None else y

        self.stats["calls_3m"] += 1
        if w_split is None:
            wr, wi, ws = self._split_c64(weight, use_rust=use_rust)
        else:
            wr, wi, ws = w_split
        xr, xi, xs = self._split_c64(x2, use_rust=use_rust)
        p1 = xr @ wr
        p2 = xi @ wi
        p3 = xs @ ws
        out2 = self._combine_3m(p1, p2, p3, bias=bias, use_rust=use_rust)
        if single_1d:
            return out2[0]
        return out2.reshape((*x.shape[:-1], n))


_GLOBAL_GAUSS3M: Optional[Gauss3MComplexGEMM] = None


def get_gauss3m_gemm() -> Gauss3MComplexGEMM:
    global _GLOBAL_GAUSS3M
    if _GLOBAL_GAUSS3M is None:
        _GLOBAL_GAUSS3M = Gauss3MComplexGEMM()
    return _GLOBAL_GAUSS3M


def torch_complex_matmul_3m(a: Any, b: Any) -> Any:
    """PyTorch `complex64` 가우스 3M 행렬곱 (`4→3` 실수 GEMM, `-25%` FLOPs, GPU TensorCore 친화)."""
    import torch

    ar, ai = a.real, a.imag
    br, bi = b.real, b.imag
    p1 = torch.matmul(ar, br)
    p2 = torch.matmul(ai, bi)
    p3 = torch.matmul(ar + ai, br + bi)
    return torch.complex(p1 - p2, p3 - p1 - p2)


# ----------------------------------------------------------------------
# 2. 무나눗셈 Compact WY 청크 병렬 하우스홀더-델타 (`I + Y T Y^H`)
#    순차 루프 `S_t = λ_t (S_{t-1} - β_t (S_{t-1} k_t) k_t^H) + η_t v_t k_t^H` 와
#    수학적으로 100% 동치 (`< 1e-5` 오차, 나눗셈 0회, 추론 O(1) 순환 완전 보존!)
# ----------------------------------------------------------------------


def compact_wy_selective_delta_np(
    q_h: np.ndarray,
    k_h: np.ndarray,
    v_h: np.ndarray,
    lam: np.ndarray,
    beta: np.ndarray,
    eta: np.ndarray,
    valid_mask: np.ndarray,
    *,
    reverse: bool = False,
    chunk_size: int = 16,
) -> np.ndarray:
    """순수 NumPy 검증용 무나눗셈 Compact WY 청크 병렬 하우스홀더-델타 (`PyTorch` 버전과 100% 동일 수식!).

    Shapes:
      - `q_h, k_h, v_h`: `(B, L, H, dh)` complex64
      - `lam`: `(B, L, H)` complex64
      - `beta, eta`: `(B, L, H)` float32
      - `valid_mask`: `(B, L)` float32
    Returns:
      - `y`: `(B, L, H, dh)` complex64
    """
    B, L, H, dh = q_h.shape
    if L == 0:
        return np.zeros_like(q_h, dtype=np.complex64)

    q = np.conj(q_h[:, ::-1]) if reverse else q_h.copy()
    k = np.conj(k_h[:, ::-1]) if reverse else k_h.copy()
    v = np.conj(v_h[:, ::-1]) if reverse else v_h.copy()
    lm = lam[:, ::-1].copy() if reverse else lam.copy()
    bt = beta[:, ::-1].copy() if reverse else beta.copy()
    et = eta[:, ::-1].copy() if reverse else eta.copy()
    mk = (valid_mask[:, ::-1] > 0.5) if reverse else (valid_mask > 0.5)

    # 패딩 스텝(mask==0)은 λ=1, β=0, η=0 으로 고정 -> S_t = S_{t-1} 정확 불변!
    mk_h = mk[:, :, None]
    lm = np.where(mk_h, lm, np.complex64(1.0 + 0.0j)).astype(np.complex64)
    bt = np.where(mk_h, bt, np.float32(0.0)).astype(np.float32)
    et = np.where(mk_h, et, np.float32(0.0)).astype(np.float32)

    C = min(max(1, int(chunk_size)), L)
    pad = (C - (L % C)) % C
    L_pad = L + pad
    n_chunks = L_pad // C

    if pad > 0:
        q = np.pad(q, ((0, 0), (0, pad), (0, 0), (0, 0)))
        k = np.pad(k, ((0, 0), (0, pad), (0, 0), (0, 0)))
        v = np.pad(v, ((0, 0), (0, pad), (0, 0), (0, 0)))
        lm = np.pad(lm, ((0, 0), (0, pad), (0, 0)), constant_values=np.complex64(1.0 + 0.0j))
        bt = np.pad(bt, ((0, 0), (0, pad), (0, 0)), constant_values=np.float32(0.0))
        et = np.pad(et, ((0, 0), (0, pad), (0, 0)), constant_values=np.float32(0.0))

    # (B, H, n_chunks, C, dh)
    q_c = q.transpose(0, 2, 1, 3).reshape(B, H, n_chunks, C, dh)
    k_c = k.transpose(0, 2, 1, 3).reshape(B, H, n_chunks, C, dh)
    v_c = v.transpose(0, 2, 1, 3).reshape(B, H, n_chunks, C, dh)
    lm_c = lm.transpose(0, 2, 1).reshape(B, H, n_chunks, C)
    bt_c = bt.transpose(0, 2, 1).reshape(B, H, n_chunks, C)
    et_c = et.transpose(0, 2, 1).reshape(B, H, n_chunks, C)

    # 무나눗셈 쌍별 감쇠 Γ_{j, r} = ∏_{p=r+1}^j λ_p (0 <= r <= j < C) 및 Γ_{j, -1} = ∏_{p=0}^j λ_p
    log_rho = (0.5 * np.log(lm_c.real * lm_c.real + lm_c.imag * lm_c.imag + 1e-12)).astype(np.float32)
    ang = np.arctan2(lm_c.imag, lm_c.real).astype(np.float32)
    cs_lr = np.cumsum(log_rho, axis=-1)
    cs_ang = np.cumsum(ang, axis=-1)

    tril_mask = np.tril(np.ones((C, C), dtype=bool))
    strict_tril = np.tril(np.ones((C, C), dtype=bool), k=-1)

    diff_lr = np.where(tril_mask, cs_lr[..., :, None] - cs_lr[..., None, :], -30.0)
    diff_ang = np.where(tril_mask, cs_ang[..., :, None] - cs_ang[..., None, :], 0.0)
    gamma_mag = np.exp(diff_lr) * tril_mask.astype(np.float32)
    gamma = (gamma_mag * (np.cos(diff_ang) + 1j * np.sin(diff_ang))).astype(np.complex64)
    gamma_init = (np.exp(cs_lr) * (np.cos(cs_ang) + 1j * np.sin(cs_ang))).astype(np.complex64)  # Γ_{j,-1}
    gamma_end = gamma_init[..., -1]  # Γ_{C-1,-1}
    gamma_tail = gamma[..., -1, :]   # Γ_{C-1, r}

    # 청크 내 그람 행렬: (K K^H)_{j, r} = k_r^H k_j, (Q K^H)_{j, r} = k_r^H q_j
    kk = np.matmul(k_c, np.conj(np.swapaxes(k_c, -1, -2)))
    qk = np.matmul(q_c, np.conj(np.swapaxes(k_c, -1, -2)))

    # 단위 하삼각 WY 계수 행렬 (I + M), M_{j, r} = β_j Γ_{j, r} (k_r^H k_j) for r < j
    M = (bt_c[..., :, None] * gamma * kk) * strict_tril.astype(np.float32)
    eye_c = np.eye(C, dtype=np.complex64)
    L_mat = eye_c + M  # (B, H, n_chunks, C, C)

    rhs_w = (bt_c * gamma_init)[..., :, None] * k_c
    rhs_u = et_c[..., :, None] * v_c
    rhs = np.concatenate([rhs_w, rhs_u], axis=-1)  # (B, H, n_chunks, C, 2*dh)
    sol = np.linalg.solve(L_mat, rhs).astype(np.complex64)
    W_wy = sol[..., :dh]
    U_wy = sol[..., dh:]
    A_intra = (gamma * qk).astype(np.complex64)

    # 청크 간 O(1)-상태 GEMM 전파 (L/C 회!)
    S = np.zeros((B, H, dh, dh), dtype=np.complex64)
    y_chunks: List[np.ndarray] = []
    for c_idx in range(n_chunks):
        S_T = np.swapaxes(S, -1, -2)
        U_c = U_wy[:, :, c_idx] - np.matmul(W_wy[:, :, c_idx], S_T)
        Y_c = (
            gamma_init[:, :, c_idx, :, None] * np.matmul(q_c[:, :, c_idx], S_T)
            + np.matmul(A_intra[:, :, c_idx], U_c)
        )
        y_chunks.append(Y_c)
        kt_scaled = gamma_tail[:, :, c_idx, :, None] * np.conj(k_c[:, :, c_idx])
        S = gamma_end[:, :, c_idx, None, None] * S + np.matmul(np.swapaxes(U_c, -1, -2), kt_scaled)

    Y = np.stack(y_chunks, axis=2).reshape(B, H, L_pad, dh)[:, :, :L, :].transpose(0, 2, 1, 3)
    Y = Y * mk[:, :, None, None].astype(np.float32)
    if reverse:
        Y = Y[:, ::-1].copy()
    return Y.astype(np.complex64)


def compact_wy_selective_delta_torch(
    q_h: Any,
    k_h: Any,
    v_h: Any,
    lam: Any,
    beta: Any,
    eta: Any,
    valid_mask: Any,
    *,
    reverse: bool = False,
    chunk_size: int = 16,
) -> Any:
    """PyTorch 미분 가능 무나눗셈 Compact WY 청크 병렬 하우스홀더-델타 (`I + Y T Y^H`).

    GPU 학습 시 기존 `for t in range(L)` 순차 루프를 `L/C`개 청크 GEMM으로 압축(`sd_doc`은 1청크·루프 0회!)하면서도
    순차 점화식 및 추론용 Rust `ABI 8070/8080` $O(1)$ 상태 커널과 `< 1e-5` 수학적 동치를 보장한다.
    """
    import torch
    import torch.nn.functional as F

    B, L, H, dh = q_h.shape
    if L == 0:
        return torch.zeros_like(q_h)

    if reverse:
        q = torch.conj(torch.flip(q_h, dims=[1]))
        k = torch.conj(torch.flip(k_h, dims=[1]))
        v = torch.conj(torch.flip(v_h, dims=[1]))
        lm = torch.flip(lam, dims=[1])
        bt = torch.flip(beta, dims=[1])
        et = torch.flip(eta, dims=[1])
        mk = torch.flip(valid_mask, dims=[1])
    else:
        q, k, v, lm, bt, et, mk = q_h, k_h, v_h, lam, beta, eta, valid_mask

    mk_bool = (mk > 0.5)
    mk_h = mk_bool.unsqueeze(-1)
    one_c = torch.ones((), dtype=torch.complex64, device=q.device)
    zero_f = torch.zeros((), dtype=torch.float32, device=q.device)
    lm = torch.where(mk_h, lm, one_c)
    bt = torch.where(mk_h, bt, zero_f)
    et = torch.where(mk_h, et, zero_f)

    C = min(max(1, int(chunk_size)), L)
    pad = (C - (L % C)) % C
    L_pad = L + pad
    n_chunks = L_pad // C

    if pad > 0:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        lm_pad = torch.ones((B, pad, H), dtype=torch.complex64, device=q.device)
        lm = torch.cat([lm, lm_pad], dim=1)
        bt = F.pad(bt, (0, 0, 0, pad))
        et = F.pad(et, (0, 0, 0, pad))

    # (B, H, n_chunks, C, dh)
    q_c = q.transpose(1, 2).reshape(B, H, n_chunks, C, dh)
    k_c = k.transpose(1, 2).reshape(B, H, n_chunks, C, dh)
    v_c = v.transpose(1, 2).reshape(B, H, n_chunks, C, dh)
    lm_c = lm.transpose(1, 2).reshape(B, H, n_chunks, C)
    bt_c = bt.transpose(1, 2).reshape(B, H, n_chunks, C)
    et_c = et.transpose(1, 2).reshape(B, H, n_chunks, C)

    # 무나눗셈 쌍별 감쇠 Γ_{j, r} (`diff_lr <= 0` -> exp 오버플로·NaN 기울기 원천 차단!)
    log_rho = 0.5 * torch.log(lm_c.real * lm_c.real + lm_c.imag * lm_c.imag + 1e-12)
    ang = torch.atan2(lm_c.imag, lm_c.real)
    cs_lr = torch.cumsum(log_rho, dim=-1)
    cs_ang = torch.cumsum(ang, dim=-1)

    tril_mask = torch.tril(torch.ones((C, C), dtype=torch.bool, device=q.device))
    strict_tril = torch.tril(torch.ones((C, C), dtype=torch.bool, device=q.device), diagonal=-1)

    diff_lr = (cs_lr.unsqueeze(-1) - cs_lr.unsqueeze(-2)).masked_fill(~tril_mask, -30.0)
    diff_ang = (cs_ang.unsqueeze(-1) - cs_ang.unsqueeze(-2)).masked_fill(~tril_mask, 0.0)
    gamma_mag = torch.exp(diff_lr) * tril_mask.to(diff_lr.dtype)
    gamma = torch.complex(gamma_mag * torch.cos(diff_ang), gamma_mag * torch.sin(diff_ang))

    g_init_mag = torch.exp(cs_lr)
    gamma_init = torch.complex(g_init_mag * torch.cos(cs_ang), g_init_mag * torch.sin(cs_ang))
    gamma_end = gamma_init[..., -1]
    gamma_tail = gamma[..., -1, :]

    # 전 청크 동시 병렬 그람 행렬 + 융합 단위 하삼각 WY 해법 (I + M)[W_wy | U_wy] = [RHS_W | RHS_U]
    kk = torch.matmul(k_c, k_c.mH)
    qk = torch.matmul(q_c, k_c.mH)

    M = (bt_c.unsqueeze(-1) * gamma * kk) * strict_tril.to(bt_c.dtype)
    eye_c = torch.eye(C, dtype=torch.complex64, device=q.device).view(1, 1, 1, C, C)
    L_mat = eye_c + M

    rhs_w = (bt_c * gamma_init).unsqueeze(-1) * k_c
    rhs_u = et_c.unsqueeze(-1) * v_c
    rhs = torch.cat([rhs_w, rhs_u], dim=-1)  # (B, H, n_chunks, C, 2*dh)
    sol = torch.linalg.solve_triangular(L_mat, rhs, upper=False, unitriangular=True)
    W_wy = sol[..., :dh]
    U_wy = sol[..., dh:]
    A_intra = gamma * qk

    # 청크 간 상태 전파 (n_chunks = L_pad // C, 단 1~3회 GEMM!)
    S = torch.zeros((B, H, dh, dh), dtype=torch.complex64, device=q.device)
    y_chunks: List[Any] = []
    for c_idx in range(n_chunks):
        S_T = S.transpose(-1, -2)
        U_c = U_wy[:, :, c_idx] - torch.matmul(W_wy[:, :, c_idx], S_T)
        Y_c = (
            gamma_init[:, :, c_idx].unsqueeze(-1) * torch.matmul(q_c[:, :, c_idx], S_T)
            + torch.matmul(A_intra[:, :, c_idx], U_c)
        )
        y_chunks.append(Y_c)
        if c_idx + 1 < n_chunks:
            kt_scaled = gamma_tail[:, :, c_idx].unsqueeze(-1) * torch.conj(k_c[:, :, c_idx])
            S = gamma_end[:, :, c_idx].unsqueeze(-1).unsqueeze(-1) * S + torch.matmul(U_c.transpose(-1, -2), kt_scaled)

    Y = torch.stack(y_chunks, dim=2).reshape(B, H, L_pad, dh)[:, :, :L, :].transpose(1, 2)
    Y = Y * mk.unsqueeze(-1).unsqueeze(-1)
    if reverse:
        Y = torch.flip(Y, dims=[1])
    return Y


# ----------------------------------------------------------------------
# 3. Complex-Muon 극분해 직교 옵티마이저 (`5-step Hermitian Newton-Schulz`)
#    복소 2D/3D 가중치 `(w_re, w_im)` -> 유니터리 방향 `U V^H` 최급강하
#    1D 벡터·스칼라·하우스홀더 반사 벡터 -> 정밀 `AdamW`
# ----------------------------------------------------------------------


def complex_newton_schulz5_np(g_c: np.ndarray, steps: int = 5, eps: float = 1e-7) -> np.ndarray:
    """순수 NumPy 검증용 5단계 복소 에르미트 Newton-Schulz 극분해 직교화 (`X -> U V^H`)."""
    a, b, c = np.float32(3.4445), np.float32(-4.7750), np.float32(2.0315)
    x = np.asarray(g_c, dtype=np.complex64)
    transposed = (x.shape[-2] > x.shape[-1])
    if transposed:
        x = np.conj(np.swapaxes(x, -1, -2))
    nrm = np.sqrt(np.sum(x.real * x.real + x.imag * x.imag, axis=(-2, -1), keepdims=True)) + np.float32(eps)
    x = (x / nrm).astype(np.complex64)
    for _ in range(max(1, int(steps))):
        A = np.matmul(x, np.conj(np.swapaxes(x, -1, -2)))
        B = b * A + c * np.matmul(A, A)
        x = (a * x + np.matmul(B, x)).astype(np.complex64)
    if transposed:
        x = np.conj(np.swapaxes(x, -1, -2))
    return x


def complex_newton_schulz5_torch(g_c: Any, steps: int = 5, eps: float = 1e-7) -> Any:
    """PyTorch 5단계 복소 에르미트 Newton-Schulz 극분해 직교화 (`(*, m, n)` complex64 -> `U V^H`)."""
    import torch

    a, b, c = 3.4445, -4.7750, 2.0315
    x = g_c.to(torch.complex64)
    transposed = (x.shape[-2] > x.shape[-1])
    if transposed:
        x = x.mH
    nrm = torch.sqrt(torch.sum(x.real * x.real + x.imag * x.imag, dim=(-2, -1), keepdim=True)) + eps
    x = x / nrm
    for _ in range(max(1, int(steps))):
        A = torch.matmul(x, x.mH)
        B = b * A + c * torch.matmul(A, A)
        x = a * x + torch.matmul(B, x)
    if transposed:
        x = x.mH
    return x


def build_complex_muon_adamw(
    model: Any,
    lr_by_param_id: Dict[int, float],
    *,
    weight_decay: float = 1e-4,
    muon_momentum: float = 0.90,
    muon_ns_steps: int = 5,
    muon_lr_mult: float = 1.0,
    muon_rms_scale: float = 0.20,
    adamw_betas: Tuple[float, float] = (0.9, 0.999),
) -> Tuple[Any, Dict[str, Any]]:
    """모델의 2D/3D 쌍 복소 행렬 `(w_re, w_im)`은 **Complex-Muon**, 1D·스칼라·하우스홀더 벡터는 **AdamW**로 자동 분리하는 통합 옵티마이저.

    `CosineAnnealingLR` 등 표준 PyTorch 스케줄러와 100% 호환되는 단일 `torch.optim.Optimizer` 서브클래스를 반환한다.
    """
    import torch

    named_params = dict(model.named_parameters())

    # 1) 2D/3D 복소 가중치 행렬 쌍(`*_re` / `*_im` 또는 `*.w_re` / `*.w_im`) 자동 매칭
    #    하우스홀더 반사 벡터(`u_ded_vecs_*`, `u_doc_vecs_*`)와 게이트 1D/2D 벡터(`gd_*`, `go_*`, `gb_*`, `ge_*`)는
    #    행렬 곱 가중치가 아니므로 정밀 `AdamW`에 유지!
    skip_muon_substr = (
        "u_ded_", "u_doc_", "u_ded_vecs", "u_doc_vecs",
        ".gd_", ".go_", ".gb_", ".ge_",
        ".b_", "b_re", "b_im",
    )
    muon_pairs: List[Tuple[str, Any, Any, float]] = []
    used_ids: set[int] = set()

    for name, p_re in named_params.items():
        if id(p_re) in used_ids:
            continue
        im_name: Optional[str] = None
        if name.endswith("_re"):
            cand = name[:-3] + "_im"
            if cand in named_params:
                im_name = cand
        if im_name is None:
            continue
        p_im = named_params[im_name]
        if p_re.ndim < 2 or p_re.shape != p_im.shape:
            continue
        if min(int(p_re.shape[-2]), int(p_re.shape[-1])) < 8:
            continue
        if any(s in name for s in skip_muon_substr):
            continue
        lr_p = float(lr_by_param_id.get(id(p_re), 1e-3))
        muon_pairs.append((name[:-3], p_re, p_im, lr_p))
        used_ids.add(id(p_re))
        used_ids.add(id(p_im))

    # 2) 파라미터 그룹 구성 (Muon 그룹 + AdamW 그룹을 동일 LR 버킷별로 묶어 스케줄러 100% 호환)
    muon_buckets: Dict[float, List[Any]] = {}
    muon_pair_meta: Dict[int, Tuple[Any, Any]] = {}
    for _, p_re, p_im, lr_p in muon_pairs:
        muon_buckets.setdefault(lr_p, []).extend([p_re, p_im])
        muon_pair_meta[id(p_re)] = (p_re, p_im)

    adam_buckets: Dict[float, List[Any]] = {}
    for name, p in named_params.items():
        if id(p) in used_ids:
            continue
        lr_p = float(lr_by_param_id.get(id(p), 1e-3))
        adam_buckets.setdefault(lr_p, []).append(p)

    param_groups: List[Dict[str, Any]] = []
    for lr_val, plist in sorted(muon_buckets.items(), key=lambda kv: -kv[0]):
        param_groups.append({
            "params": plist,
            "lr": lr_val * float(muon_lr_mult),
            "weight_decay": float(weight_decay),
            "use_muon": True,
            "momentum": float(muon_momentum),
            "ns_steps": int(muon_ns_steps),
            "rms_scale": float(muon_rms_scale),
        })
    for lr_val, plist in sorted(adam_buckets.items(), key=lambda kv: -kv[0]):
        param_groups.append({
            "params": plist,
            "lr": lr_val,
            "weight_decay": float(weight_decay),
            "use_muon": False,
            "betas": tuple(adamw_betas),
            "eps": 1e-8,
        })

    class ComplexMuonAdamW(torch.optim.Optimizer):
        """Paired Complex-Muon (5-step Hermitian Newton-Schulz) + AdamW hybrid optimizer."""

        def __init__(self, groups: List[Dict[str, Any]], pair_map: Dict[int, Tuple[Any, Any]]) -> None:
            super().__init__(groups, defaults={})
            self._pair_map = pair_map

        @torch.no_grad()
        def step(self, closure: Any = None) -> Any:
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()

            for group in self.param_groups:
                lr = float(group["lr"])
                wd = float(group.get("weight_decay", 0.0))
                if group.get("use_muon", False):
                    mom = float(group.get("momentum", 0.90))
                    ns_steps = int(group.get("ns_steps", 5))
                    rms_s = float(group.get("rms_scale", 0.20))
                    plist = group["params"]
                    # plist is stored as [p_re0, p_im0, p_re1, p_im1, ...]
                    for idx in range(0, len(plist), 2):
                        p_re, p_im = plist[idx], plist[idx + 1]
                        if (not p_re.requires_grad) or (not p_im.requires_grad):
                            continue
                        if p_re.grad is None and p_im.grad is None:
                            continue
                        g_re = p_re.grad if p_re.grad is not None else torch.zeros_like(p_re)
                        g_im = p_im.grad if p_im.grad is not None else torch.zeros_like(p_im)
                        g_c = torch.complex(g_re.float(), g_im.float())

                        st = self.state[p_re]
                        if "buf_c" not in st:
                            st["buf_c"] = torch.zeros_like(g_c)
                        buf_c = st["buf_c"]
                        buf_c.mul_(mom).add_(g_c)
                        # Nesterov complex momentum -> 5-step Hermitian Newton-Schulz orthogonal update
                        g_nes = g_c + mom * buf_c
                        orth_c = complex_newton_schulz5_torch(g_nes, steps=ns_steps)

                        # Moonlight RMS-matched scale: 0.2 * sqrt(max(m, n))
                        m_dim, n_dim = int(p_re.shape[-2]), int(p_re.shape[-1])
                        eff_scale = rms_s * math.sqrt(float(max(m_dim, n_dim)))
                        if wd > 0.0:
                            decay = 1.0 - lr * wd
                            p_re.mul_(decay)
                            p_im.mul_(decay)
                        p_re.add_(orth_c.real.to(p_re.dtype), alpha=-lr * eff_scale)
                        p_im.add_(orth_c.imag.to(p_im.dtype), alpha=-lr * eff_scale)
                else:
                    b1, b2 = group.get("betas", (0.9, 0.999))
                    eps = float(group.get("eps", 1e-8))
                    for p in group["params"]:
                        if (not p.requires_grad) or p.grad is None:
                            continue
                        g = p.grad
                        st = self.state[p]
                        if "step" not in st:
                            st["step"] = 0
                            st["exp_avg"] = torch.zeros_like(p)
                            st["exp_avg_sq"] = torch.zeros_like(p)
                        st["step"] += 1
                        step_t = int(st["step"])
                        ea, eas = st["exp_avg"], st["exp_avg_sq"]
                        ea.mul_(b1).add_(g, alpha=1.0 - b1)
                        eas.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                        bc1 = 1.0 - (b1 ** step_t)
                        bc2 = 1.0 - (b2 ** step_t)
                        if wd > 0.0:
                            p.mul_(1.0 - lr * wd)
                        denom = (eas.sqrt() / math.sqrt(bc2)).add_(eps)
                        p.addcdiv_(ea, denom, value=-lr / bc1)
            return loss

    opt = ComplexMuonAdamW(param_groups, muon_pair_meta)
    n_muon_tensors = len(muon_pairs) * 2
    n_muon_params = sum(int(pr.numel() + pi.numel()) for _, pr, pi, _ in muon_pairs)
    n_adam_tensors = sum(len(v) for v in adam_buckets.values())
    n_adam_params = sum(int(p.numel()) for v in adam_buckets.values() for p in v)
    info = {
        "muon_complex_pairs": len(muon_pairs),
        "muon_tensors": n_muon_tensors,
        "muon_real_params": n_muon_params,
        "adamw_tensors": n_adam_tensors,
        "adamw_real_params": n_adam_params,
        "muon_param_share": round(n_muon_params / max(1, n_muon_params + n_adam_params), 4),
    }
    return opt, info
