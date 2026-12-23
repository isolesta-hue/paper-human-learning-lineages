r"""Step 13 (Phase 5A): 네이티브 Rust 복소 파동 코어 브리지 (`HelixRustCore`, `0% Attention · 0% Softmax`).

`crates/helix_core_rs/` 에서 컴파일된 네이티브 바이너리(`helix_core_rs.dll` on Windows / `libhelix_core_rs.so` on Linux)를
파이썬 표준 `ctypes` 로 제로-카피(Zero-Copy) 로드하여:
  1. `optical_mix_packed`: 패딩 낭비 `0%` CSR 압축 `(total_tokens, D)` 광학 시간 반사 + `rustfft` + 포인팅 `J_grad`
  2. `phase_gate_res_norm`: `phase_gate(z)` + `base + alpha * act` + 행별 단위 초구면 정규화 단일 캐시 패스 융합
  3. `born_pool_packed`: `0% Softmax` Born-Rule `|ψ|²` 에너지 풀링 (CSR 무패딩)
  4. `norm_sign_batch`: 단위 정규화 + 고정단 경계 위상 반전(`e^{iπ}`) 배치 가속
  5. `complex_sonar_scan`: 무분기 실수 투영 `Re(bank @ conj(queries.T))` (켤레 할당 0회 · 연산량 50% 절감)

바이너리가 없는 호스트에서도 경고나 오류 없이 패딩-제거 CSR NumPy 백엔드로 100% 투명 폴백한다.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

_F32_P = ctypes.POINTER(ctypes.c_float)
_I32_P = ctypes.POINTER(ctypes.c_int32)
_C_SIZE = ctypes.c_size_t


def _c_f32_ptr(arr: Optional[np.ndarray]) -> Any:
    if arr is None:
        return ctypes.cast(0, _F32_P)
    return arr.ctypes.data_as(_F32_P)


def _c_i32_ptr(arr: np.ndarray) -> Any:
    return arr.ctypes.data_as(_I32_P)


class HelixRustCore:
    """`crates/helix_core_rs` 네이티브 Rust SIMD 복소 파동 코어 핸들 (제로-카피 `ctypes`)."""

    def __init__(self, explicit_path: Optional[Path] = None) -> None:
        self._lib: Optional[ctypes.CDLL] = None
        self.lib_path: Optional[str] = None
        self.abi_version: int = 0
        self.load_error: Optional[str] = None
        if os.environ.get("HELIX_DISABLE_RUST", "").strip().lower() in ("1", "true", "yes"):
            self.load_error = "disabled_by_env"
            return
        self._try_load(explicit_path)

    @property
    def available(self) -> bool:
        return self._lib is not None and self.abi_version >= 8051

    @property
    def has_unitary_kernel(self) -> bool:
        return self._lib is not None and self.abi_version >= 8060

    @property
    def has_selective_delta_kernel(self) -> bool:
        return self._lib is not None and self.abi_version >= 8070

    @property
    def has_gauss3m_kernel(self) -> bool:
        return self._lib is not None and self.abi_version >= 8080

    @property
    def has_wavelet_kernel(self) -> bool:
        return self._lib is not None and self.abi_version >= 8090

    def _candidate_paths(self, explicit_path: Optional[Path]) -> list[Path]:
        cands: list[Path] = []
        if explicit_path is not None:
            cands.append(Path(explicit_path))
        env_p = os.environ.get("HELIX_RUST_LIB", "").strip()
        if env_p:
            cands.append(Path(env_p))
        here = Path(__file__).resolve().parent
        repo_root = here.parent.parent
        if sys.platform.startswith("win"):
            names = ("helix_core_rs.dll", "libhelix_core_rs.dll")
        elif sys.platform == "darwin":
            names = ("libhelix_core_rs.dylib",)
        else:
            names = ("libhelix_core_rs.so",)
        for nm in names:
            cands.append(here / "native" / nm)
            cands.append(repo_root / "crates" / "helix_core_rs" / "target" / "release" / nm)
            cands.append(repo_root / "crates" / "helix_core_rs" / "target" / "x86_64-pc-windows-gnu" / "release" / nm)
        return cands

    def _try_load(self, explicit_path: Optional[Path]) -> None:
        for p in self._candidate_paths(explicit_path):
            if not p.is_file():
                continue
            try:
                lib = ctypes.CDLL(str(p))
                lib.helix_rs_version.restype = ctypes.c_uint32
                lib.helix_rs_version.argtypes = []
                ver = int(lib.helix_rs_version())
                if ver < 8051:
                    continue

                lib.helix_rs_phase_gate_res_norm_f32.argtypes = [
                    _F32_P, _F32_P, _F32_P, _F32_P, _C_SIZE, _C_SIZE, ctypes.c_float,
                ]
                lib.helix_rs_phase_gate_res_norm_f32.restype = ctypes.c_int32

                lib.helix_rs_optical_mix_packed_f32.argtypes = [
                    _F32_P, _F32_P, _I32_P, _F32_P, _F32_P, _F32_P, _F32_P, _F32_P,
                    _C_SIZE, _C_SIZE, _C_SIZE, ctypes.c_float, ctypes.c_float, ctypes.c_int32,
                ]
                lib.helix_rs_optical_mix_packed_f32.restype = ctypes.c_int32

                lib.helix_rs_born_pool_packed_f32.argtypes = [
                    _F32_P, _I32_P, _F32_P, _C_SIZE, _C_SIZE, _C_SIZE,
                ]
                lib.helix_rs_born_pool_packed_f32.restype = ctypes.c_int32

                lib.helix_rs_norm_sign_batch_f32.argtypes = [
                    _F32_P, _F32_P, _F32_P, _C_SIZE, _C_SIZE,
                ]
                lib.helix_rs_norm_sign_batch_f32.restype = ctypes.c_int32

                lib.helix_rs_complex_sonar_scan_f32.argtypes = [
                    _F32_P, _F32_P, _F32_P, _C_SIZE, _C_SIZE, _C_SIZE,
                ]
                lib.helix_rs_complex_sonar_scan_f32.restype = ctypes.c_int32

                if ver >= 8060:
                    lib.helix_rs_unitary_householder_f32.argtypes = [
                        _F32_P, _F32_P, _F32_P, _F32_P,
                        _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, ctypes.c_int32,
                    ]
                    lib.helix_rs_unitary_householder_f32.restype = ctypes.c_int32

                if ver >= 8070:
                    lib.helix_rs_selective_delta_packed_f32.argtypes = [
                        _F32_P, _F32_P, _F32_P, _I32_P, _F32_P, _F32_P, _F32_P, _F32_P,
                        _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, ctypes.c_int32,
                    ]
                    lib.helix_rs_selective_delta_packed_f32.restype = ctypes.c_int32

                if ver >= 8080:
                    lib.helix_rs_split_gauss3m_f32.argtypes = [
                        _F32_P, _F32_P, _F32_P, _F32_P, _C_SIZE,
                    ]
                    lib.helix_rs_split_gauss3m_f32.restype = ctypes.c_int32
                    lib.helix_rs_combine_gauss3m_f32.argtypes = [
                        _F32_P, _F32_P, _F32_P, _F32_P, _F32_P, _C_SIZE, _C_SIZE,
                    ]
                    lib.helix_rs_combine_gauss3m_f32.restype = ctypes.c_int32

                if ver >= 8090:
                    lib.helix_rs_multiscale_observe_f32.argtypes = [
                        _F32_P, _F32_P, _F32_P, _F32_P, _C_SIZE, _C_SIZE, _C_SIZE,
                    ]
                    lib.helix_rs_multiscale_observe_f32.restype = ctypes.c_int32

                self._lib = lib
                self.lib_path = str(p)
                self.abi_version = ver
                self.load_error = None
                return
            except Exception as e:
                self.load_error = f"{type(e).__name__}: {e}"

    def info(self) -> dict[str, Any]:
        return {
            "rust_available": self.available,
            "has_unitary_kernel": self.has_unitary_kernel,
            "has_selective_delta_kernel": self.has_selective_delta_kernel,
            "has_gauss3m_kernel": self.has_gauss3m_kernel,
            "has_wavelet_kernel": self.has_wavelet_kernel,
            "abi_version": self.abi_version,
            "lib_path": self.lib_path,
            "load_error": self.load_error,
        }

    # ------------------------------------------------------------------
    # 제로-카피 네이티브 Rust 커널 호출 API (CSR 무패딩)
    # ------------------------------------------------------------------
    def phase_gate_res_norm(
        self,
        base: np.ndarray,
        z: np.ndarray,
        alpha: float,
        mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        assert self._lib is not None
        orig_shape = base.shape
        dim = orig_shape[-1]
        n_rows = int(base.size // dim)
        b_c = np.ascontiguousarray(base, dtype=np.complex64)
        z_c = np.ascontiguousarray(z, dtype=np.complex64)
        out = np.empty(orig_shape, dtype=np.complex64)
        m_c = np.ascontiguousarray(mask.reshape(-1), dtype=np.float32) if mask is not None else None
        rc = int(
            self._lib.helix_rs_phase_gate_res_norm_f32(
                _c_f32_ptr(b_c),
                _c_f32_ptr(z_c),
                _c_f32_ptr(out),
                _c_f32_ptr(m_c),
                n_rows,
                dim,
                float(alpha),
            )
        )
        if rc != 0:
            raise RuntimeError(f"helix_rs_phase_gate_res_norm_f32 failed: rc={rc}")
        return out

    def optical_mix_packed(
        self,
        x_packed: np.ndarray,
        offsets: np.ndarray,
        b_signs: np.ndarray,
        delta_omega: np.ndarray,
        decay_fwd: float,
        decay_refl: float,
        *,
        bare_packed: Optional[np.ndarray] = None,
        gate_fwd: Optional[np.ndarray] = None,
        gate_refl: Optional[np.ndarray] = None,
        use_time_reflection: bool = True,
    ) -> np.ndarray:
        assert self._lib is not None
        x_c = np.ascontiguousarray(x_packed, dtype=np.complex64)
        total_tokens, dim = x_c.shape
        off_c = np.ascontiguousarray(offsets, dtype=np.int32)
        b_sz = int(off_c.shape[0] - 1)
        bare_c = np.ascontiguousarray(bare_packed, dtype=np.complex64) if bare_packed is not None else None
        sgn_c = np.ascontiguousarray(b_signs, dtype=np.float32)
        gf_c = np.ascontiguousarray(gate_fwd, dtype=np.complex64) if gate_fwd is not None else None
        gr_c = np.ascontiguousarray(gate_refl, dtype=np.complex64) if gate_refl is not None else None
        dw_c = np.ascontiguousarray(delta_omega, dtype=np.float32)
        out = np.empty((total_tokens, dim), dtype=np.complex64)
        rc = int(
            self._lib.helix_rs_optical_mix_packed_f32(
                _c_f32_ptr(x_c),
                _c_f32_ptr(bare_c),
                _c_i32_ptr(off_c),
                _c_f32_ptr(sgn_c),
                _c_f32_ptr(gf_c),
                _c_f32_ptr(gr_c),
                _c_f32_ptr(dw_c),
                _c_f32_ptr(out),
                b_sz,
                total_tokens,
                dim,
                float(decay_fwd),
                float(decay_refl),
                1 if use_time_reflection else 0,
            )
        )
        if rc != 0:
            raise RuntimeError(f"helix_rs_optical_mix_packed_f32 failed: rc={rc}")
        return out

    def born_pool_packed(self, h_packed: np.ndarray, offsets: np.ndarray) -> np.ndarray:
        assert self._lib is not None
        h_c = np.ascontiguousarray(h_packed, dtype=np.complex64)
        total_tokens, dim = h_c.shape
        off_c = np.ascontiguousarray(offsets, dtype=np.int32)
        b_sz = int(off_c.shape[0] - 1)
        out = np.empty((b_sz, dim), dtype=np.complex64)
        rc = int(
            self._lib.helix_rs_born_pool_packed_f32(
                _c_f32_ptr(h_c),
                _c_i32_ptr(off_c),
                _c_f32_ptr(out),
                b_sz,
                total_tokens,
                dim,
            )
        )
        if rc != 0:
            raise RuntimeError(f"helix_rs_born_pool_packed_f32 failed: rc={rc}")
        return out

    def norm_sign_batch(self, u_batch: np.ndarray, b_signs: np.ndarray) -> np.ndarray:
        assert self._lib is not None
        u_c = np.ascontiguousarray(u_batch, dtype=np.complex64)
        b_sz, dim = u_c.shape
        sgn_c = np.ascontiguousarray(b_signs, dtype=np.float32)
        out = np.empty((b_sz, dim), dtype=np.complex64)
        rc = int(
            self._lib.helix_rs_norm_sign_batch_f32(
                _c_f32_ptr(u_c),
                _c_f32_ptr(sgn_c),
                _c_f32_ptr(out),
                b_sz,
                dim,
            )
        )
        if rc != 0:
            raise RuntimeError(f"helix_rs_norm_sign_batch_f32 failed: rc={rc}")
        return out

    def complex_sonar_scan(self, bank: np.ndarray, queries: np.ndarray) -> np.ndarray:
        assert self._lib is not None
        b_c = np.ascontiguousarray(bank, dtype=np.complex64)
        q_c = np.ascontiguousarray(queries, dtype=np.complex64)
        single_q = q_c.ndim == 1
        if single_q:
            q_c = q_c[None, :]
        n_bank, dim = b_c.shape
        n_q = q_c.shape[0]
        out = np.empty((n_bank, n_q), dtype=np.float32)
        rc = int(
            self._lib.helix_rs_complex_sonar_scan_f32(
                _c_f32_ptr(b_c),
                _c_f32_ptr(q_c),
                _c_f32_ptr(out),
                n_bank,
                n_q,
                dim,
            )
        )
        if rc != 0:
            raise RuntimeError(f"helix_rs_complex_sonar_scan_f32 failed: rc={rc}")
        return out[:, 0] if single_q else out

    def unitary_householder(
        self,
        x: np.ndarray,
        vecs: np.ndarray,
        phase: np.ndarray,
        *,
        inverse: bool = False,
    ) -> np.ndarray:
        """ABI 8060 네이티브 Rust 복소 하우스홀더 유니터리 변환 `U = Φ H_K ... H_1` 및 정확 역변환 `U†`."""
        assert self._lib is not None and self.has_unitary_kernel
        arr = np.asarray(x, dtype=np.complex64)
        single = (arr.ndim == 1)
        if single:
            arr = arr[None, :]
        orig_shape = arr.shape
        dim = int(orig_shape[-1])
        n_rows = int(arr.size // dim)
        x_c = np.ascontiguousarray(arr.reshape(n_rows, dim), dtype=np.complex64)
        v_c = np.ascontiguousarray(vecs, dtype=np.complex64)
        p_c = np.ascontiguousarray(phase[:dim], dtype=np.float32)
        k_cnt = int(v_c.shape[0])
        vec_stride = int(v_c.shape[1])
        out = np.empty((n_rows, dim), dtype=np.complex64)
        rc = int(
            self._lib.helix_rs_unitary_householder_f32(
                _c_f32_ptr(x_c),
                _c_f32_ptr(v_c),
                _c_f32_ptr(p_c),
                _c_f32_ptr(out),
                n_rows,
                dim,
                k_cnt,
                vec_stride,
                1 if inverse else 0,
            )
        )
        if rc != 0:
            raise RuntimeError(f"helix_rs_unitary_householder_f32 failed: rc={rc}")
        out = out.reshape(orig_shape)
        return out[0] if single else out

    def selective_delta_packed(
        self,
        q_packed: np.ndarray,
        k_packed: np.ndarray,
        v_packed: np.ndarray,
        offsets: np.ndarray,
        lam_packed: np.ndarray,
        beta_packed: np.ndarray,
        eta_packed: np.ndarray,
        *,
        reverse: bool = False,
    ) -> np.ndarray:
        """ABI 8070 네이티브 Rust Mamba 선택적 복소 감쇠 + RWKV-7 복소 하우스홀더-델타 2D 상태 커널."""
        assert self._lib is not None and self.has_selective_delta_kernel
        q_c = np.ascontiguousarray(q_packed, dtype=np.complex64)
        k_c = np.ascontiguousarray(k_packed, dtype=np.complex64)
        v_c = np.ascontiguousarray(v_packed, dtype=np.complex64)
        total_tokens, n_heads, head_dim = q_c.shape
        off_c = np.ascontiguousarray(offsets, dtype=np.int32)
        b_sz = int(off_c.shape[0] - 1)
        lam_c = np.ascontiguousarray(lam_packed, dtype=np.complex64)
        beta_c = np.ascontiguousarray(beta_packed, dtype=np.float32)
        eta_c = np.ascontiguousarray(eta_packed, dtype=np.float32)
        out = np.empty((total_tokens, n_heads, head_dim), dtype=np.complex64)
        rc = int(
            self._lib.helix_rs_selective_delta_packed_f32(
                _c_f32_ptr(q_c),
                _c_f32_ptr(k_c),
                _c_f32_ptr(v_c),
                _c_i32_ptr(off_c),
                _c_f32_ptr(lam_c),
                _c_f32_ptr(beta_c),
                _c_f32_ptr(eta_c),
                _c_f32_ptr(out),
                b_sz,
                total_tokens,
                n_heads,
                head_dim,
                1 if reverse else 0,
            )
        )
        if rc != 0:
            raise RuntimeError(f"helix_rs_selective_delta_packed_f32 failed: rc={rc}")
        return out

    def split_gauss3m(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """ABI 8080 단일 패스 SIMD 복소 분리 `(re, im, re+im)` (Gauss 3M Complex GEMM용)."""
        assert self._lib is not None and self.has_gauss3m_kernel
        c_arr = np.ascontiguousarray(arr, dtype=np.complex64)
        re = np.empty(c_arr.shape, dtype=np.float32)
        im = np.empty(c_arr.shape, dtype=np.float32)
        sm = np.empty(c_arr.shape, dtype=np.float32)
        rc = int(
            self._lib.helix_rs_split_gauss3m_f32(
                _c_f32_ptr(c_arr),
                _c_f32_ptr(re),
                _c_f32_ptr(im),
                _c_f32_ptr(sm),
                int(c_arr.size),
            )
        )
        if rc != 0:
            raise RuntimeError(f"helix_rs_split_gauss3m_f32 failed: rc={rc}")
        return re, im, sm

    def combine_gauss3m(
        self,
        p1: np.ndarray,
        p2: np.ndarray,
        p3: np.ndarray,
        bias: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """ABI 8080 단일 패스 SIMD Gauss 3M 결합 `Complex(p1-p2+br, p3-p1-p2+bi)`."""
        assert self._lib is not None and self.has_gauss3m_kernel
        p1_c = np.ascontiguousarray(p1, dtype=np.float32)
        p2_c = np.ascontiguousarray(p2, dtype=np.float32)
        p3_c = np.ascontiguousarray(p3, dtype=np.float32)
        orig_shape = p1_c.shape
        n = int(orig_shape[-1])
        m = int(p1_c.size // n)
        b_c = np.ascontiguousarray(bias, dtype=np.complex64) if bias is not None else None
        out = np.empty(orig_shape, dtype=np.complex64)
        rc = int(
            self._lib.helix_rs_combine_gauss3m_f32(
                _c_f32_ptr(p1_c),
                _c_f32_ptr(p2_c),
                _c_f32_ptr(p3_c),
                _c_f32_ptr(b_c),
                _c_f32_ptr(out),
                m,
                n,
            )
        )
        if rc != 0:
            raise RuntimeError(f"helix_rs_combine_gauss3m_f32 failed: rc={rc}")
        return out

    def multiscale_observe(
        self,
        psi: np.ndarray,
        h_mat: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """ABI 8090 L1-캐시 단일 패스 다중 옥타브 타이트 프레임 웨이블릿 관측 `(K, T, D)` & `psi_fft (T, D)`."""
        assert self._lib is not None and self.has_wavelet_kernel
        psi_c = np.ascontiguousarray(psi, dtype=np.complex64)
        h_c = np.ascontiguousarray(h_mat, dtype=np.float32)
        t_len, dim = int(psi_c.shape[0]), int(psi_c.shape[1])
        n_scales = int(h_c.shape[0])
        out_scales = np.empty((n_scales, t_len, dim), dtype=np.complex64)
        out_fft = np.empty((t_len, dim), dtype=np.complex64)
        rc = int(
            self._lib.helix_rs_multiscale_observe_f32(
                _c_f32_ptr(psi_c),
                _c_f32_ptr(h_c),
                _c_f32_ptr(out_scales),
                _c_f32_ptr(out_fft),
                t_len,
                dim,
                n_scales,
            )
        )
        if rc != 0:
            raise RuntimeError(f"helix_rs_multiscale_observe_f32 failed: rc={rc}")
        return out_scales, out_fft


_GLOBAL_RUST_CORE: Optional[HelixRustCore] = None


def get_rust_core(reload: bool = False) -> HelixRustCore:
    """전역 네이티브 Rust 코어 싱글톤 핸들을 반환한다."""
    global _GLOBAL_RUST_CORE
    if _GLOBAL_RUST_CORE is None or reload:
        _GLOBAL_RUST_CORE = HelixRustCore()
    return _GLOBAL_RUST_CORE
