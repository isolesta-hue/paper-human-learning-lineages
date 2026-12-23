r"""Step 13 (Phase 2A): 하드웨어 적응형 CPU/GPU 이중 연산 백엔드 (`HelixComputeBackend`, `0% Attention · 0% Softmax`).

사용자 하드웨어 원칙 구현:
  - **일반 모드 (`standard`)**: 4GB 저사양 로컬 PC에 맞춰 **100% 순수 NumPy CPU**만 사용 (PyTorch 미설치 환경에서도 무결성 가동).
  - **최대전력 모드 (`max_scale`)**: 미래 고사양 GPU PC 또는 클라우드 GPU(`CUDA` / Apple `MPS`)를 자동 탐지해
    ① `Signal-Wave JEPA` 복소 FFT(`cuFFT`) · 광학 시간 반사 합성곱,
    ② `ACTIVE_CORE` `D=2048~8192` 박쥐 소나 대규모 복소 내적(`Re(M @ conj(q))`),
    ③ 배치 문단 파동 인코딩 및 다중 궤적 시뮬레이션을 GPU로 자동 오프로드한다.
  - GPU가 없는 호스트에서는 경고나 오류 없이 멀티코어 NumPy CPU로 투명 폴백한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from .rust_accel import get_rust_core

try:
    import torch as _torch  # type: ignore
except Exception:
    _torch = None


@dataclass(frozen=True)
class ComputeCapabilities:
    """현재 호스트의 CPU/GPU/Rust 가용 능력 스냅샷."""

    torch_available: bool
    cuda_available: bool
    mps_available: bool
    gpu_name: str
    vram_gb: float
    active_profile: str   # "standard" | "max_scale"
    active_device: str    # "cpu_rust" | "cpu_numpy" | "cuda" | "mps"
    rust_core_active: bool = False
    rust_abi_version: int = 0
    active_tier: str = "tier1_standard"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "torch_available": self.torch_available,
            "cuda_available": self.cuda_available,
            "mps_available": self.mps_available,
            "gpu_name": self.gpu_name,
            "vram_gb": round(float(self.vram_gb), 2),
            "active_profile": self.active_profile,
            "active_tier": self.active_tier,
            "active_device": self.active_device,
            "rust_core_active": self.rust_core_active,
            "rust_abi_version": self.rust_abi_version,
        }


class HelixComputeBackend:
    """일반 모드(CPU 전용) vs 최대전력 모드(GPU 자동 가속) 통합 복소 파동 연산 엔진."""

    def __init__(self, profile: str = "standard", device_preference: str = "cpu") -> None:
        self._profile: str = "standard"
        self._active_tier: str = "tier1_standard"
        self._device_preference: str = "cpu"  # "cpu" (4GB PC 기본) | "gpu" (명시 가속) | "auto"
        self._device_str: str = "cpu_numpy"
        self._torch_device: Any = None
        self.set_device_preference(device_preference)
        self.set_profile(profile)

    @property
    def profile(self) -> str:
        return self._profile

    @property
    def active_tier(self) -> str:
        return self._active_tier

    @property
    def device_preference(self) -> str:
        return self._device_preference

    @property
    def device(self) -> str:
        return self._device_str

    def set_device_preference(self, pref: str) -> str:
        """명시적 연산 장치 선택 (`cpu` 기본 / `gpu` 강제 가속 / `auto` max_scale 자동 GPU)."""
        p = str(pref or "cpu").strip().lower()
        if p in ("gpu", "cuda", "mps", "fast_gpu"):
            self._device_preference = "gpu"
        elif p == "auto":
            self._device_preference = "auto"
        else:
            self._device_preference = "cpu"
        return self._refresh_device()

    def _refresh_device(self) -> str:
        want_gpu = (
            self._device_preference == "gpu"
            or (self._device_preference == "auto" and self._profile == "max_scale")
        )
        if want_gpu and _torch is not None:
            if _torch.cuda.is_available():
                self._device_str = "cuda"
                self._torch_device = _torch.device("cuda")
                return self._device_str
            if hasattr(_torch.backends, "mps") and _torch.backends.mps.is_available():
                self._device_str = "mps"
                self._torch_device = _torch.device("mps")
                return self._device_str
        rust = get_rust_core()
        self._device_str = "cpu_rust" if rust.available else "cpu_numpy"
        self._torch_device = None
        return self._device_str

    def capabilities(self) -> ComputeCapabilities:
        t_ok = _torch is not None
        cuda_ok = bool(t_ok and _torch.cuda.is_available())
        mps_ok = bool(t_ok and hasattr(_torch.backends, "mps") and _torch.backends.mps.is_available())
        rust = get_rust_core()
        gpu_name = "CPU (Rust Native SIMD + NumPy)" if rust.available else "CPU (Pure NumPy)"
        vram_gb = 0.0
        if cuda_ok:
            try:
                gpu_name = str(_torch.cuda.get_device_name(0))
                props = _torch.cuda.get_device_properties(0)
                vram_gb = float(getattr(props, "total_memory", 0)) / (1024.0 ** 3)
            except Exception:
                gpu_name = "CUDA GPU"
        elif mps_ok:
            gpu_name = "Apple Silicon MPS"
        return ComputeCapabilities(
            torch_available=t_ok,
            cuda_available=cuda_ok,
            mps_available=mps_ok,
            gpu_name=gpu_name,
            vram_gb=vram_gb,
            active_profile=self._profile,
            active_tier=self._active_tier,
            active_device=self._device_str,
            rust_core_active=rust.available,
            rust_abi_version=rust.abi_version,
        )

    def set_profile(self, profile: str) -> str:
        """5단계 전력 모드(`tier1_standard`..`tier5_scale16x`) 및 레거시(`standard`/`max_scale`) 전환."""
        from .power_tiers import is_standard_tier, normalize_power_tier

        norm = normalize_power_tier(profile)
        self._active_tier = "tier2_max" if norm == "max_scale" else norm
        self._profile = "standard" if is_standard_tier(norm) else "max_scale"
        return self._refresh_device()

    def use_gpu(self) -> bool:
        return self._torch_device is not None and _torch is not None

    def use_rust(self) -> bool:
        """CPU 측 NumPy 경로에서는 GPU 유무와 무관하게 항상 Rust SIMD 커널을 활성화한다(순수 Python 폴백 버그 원천 차단!)."""
        return bool(get_rust_core().available)

    # ------------------------------------------------------------------
    # 핵심 GPU/Rust/무분기 행렬 가속 복소 파동 프리미티브 (0% Attention · 0% Softmax)
    # ------------------------------------------------------------------
    def complex_sonar_resonance(self, bank: np.ndarray, query: np.ndarray) -> np.ndarray:
        """대규모 복소 파동 은행 `(N, D)`과 질의 파동 `(D,)`의 실수 위상 공명 `Re(bank @ conj(query))`.

        무분기 실수 투영 최적화: `Re(<b, q>) == b.view(f32) @ q.view(f32)` (켤레 할당 0회 · FLOPs 50% 절감!).
        """
        if self.use_gpu() and bank.shape[0] >= 256:
            with _torch.no_grad():
                b_t = _torch.as_tensor(bank, dtype=_torch.complex64, device=self._torch_device)
                q_t = _torch.as_tensor(query, dtype=_torch.complex64, device=self._torch_device)
                res = _torch.real(b_t @ _torch.conj(q_t))
                return res.detach().cpu().numpy().astype(np.float32)
        b_c = np.ascontiguousarray(bank, dtype=np.complex64)
        q_c = np.ascontiguousarray(query, dtype=np.complex64)
        if self.use_rust() and b_c.shape[0] <= 2048:
            return get_rust_core().complex_sonar_scan(b_c, q_c)
        # 제로-카피 인터리브 실수 BLAS SGEMV: 연산량 정확히 50% 절감 + 비트 동일!
        b_f = b_c.view(np.float32).reshape(b_c.shape[0], -1)
        q_f = q_c.view(np.float32).reshape(-1)
        return (b_f @ q_f).astype(np.float32)

    def complex_sonar_resonance_batch(self, bank: np.ndarray, queries: np.ndarray) -> np.ndarray:
        """배치 다중 질의 복소 위상 공명 `Re(bank @ conj(queries.T))` → `(N, Q)` 단일 BLAS3/Rust 행렬곱."""
        if self.use_gpu() and bank.shape[0] * queries.shape[0] >= 1024:
            with _torch.no_grad():
                b_t = _torch.as_tensor(bank, dtype=_torch.complex64, device=self._torch_device)
                q_t = _torch.as_tensor(queries, dtype=_torch.complex64, device=self._torch_device)
                res = _torch.real(b_t @ _torch.conj(q_t).T)
                return res.detach().cpu().numpy().astype(np.float32)
        b_c = np.ascontiguousarray(bank, dtype=np.complex64)
        q_c = np.ascontiguousarray(queries, dtype=np.complex64)
        if self.use_rust() and b_c.shape[0] * q_c.shape[0] <= 4096:
            return get_rust_core().complex_sonar_scan(b_c, q_c)
        b_f = b_c.view(np.float32).reshape(b_c.shape[0], -1)
        q_f = q_c.view(np.float32).reshape(q_c.shape[0], -1)
        return (b_f @ q_f.T).astype(np.float32)

    def phase_gate_res_norm(
        self,
        base: np.ndarray,
        z: np.ndarray,
        alpha: float,
        mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """`c_norm(base + alpha * phase_gate(z)) * mask` 단일 패스 Rust SIMD 또는 무분기 NumPy 실행."""
        if self.use_rust():
            return get_rust_core().phase_gate_res_norm(base, z, float(alpha), mask=mask)
        mag = np.abs(z).astype(np.float32)
        scale = (np.float32(alpha) * np.tanh(mag)) / (mag + np.float32(1e-6))
        out = (base + z * scale).astype(np.complex64)
        nrm = np.sqrt(np.sum(np.abs(out) ** 2, axis=-1, keepdims=True) + np.float32(1e-8))
        out = (out / nrm).astype(np.complex64)
        if mask is not None:
            out = (out * mask[..., None]).astype(np.complex64)
        return out

    def complex_fft_convolve(self, seq: np.ndarray, kernel_fft: np.ndarray, n_fft: int) -> np.ndarray:
        """`O(L log L)` 복소 장거리 파동 합성곱 (`cuFFT` on GPU / `np.fft` on CPU)."""
        L = seq.shape[0]
        if self.use_gpu() and L >= 32:
            with _torch.no_grad():
                x_t = _torch.as_tensor(seq, dtype=_torch.complex64, device=self._torch_device)
                k_t = _torch.as_tensor(kernel_fft, dtype=_torch.complex64, device=self._torch_device)
                out = _torch.fft.ifft(_torch.fft.fft(x_t, n=n_fft, dim=0) * k_t, dim=0)[:L]
                return out.detach().cpu().numpy().astype(np.complex64)
        out_np = np.fft.ifft(np.fft.fft(seq, n=n_fft, axis=0) * kernel_fft, axis=0)[:L]
        return out_np.astype(np.complex64)

    def complex_linear_batch(self, x: np.ndarray, weight: np.ndarray, bias: Optional[np.ndarray] = None) -> np.ndarray:
        """복소 선형 투영 `x @ weight + bias` (Step 23: 레이어별 PCIe 매회 복사 폐지 → CPU Rust/Gauss3M 고속 처리; GPU는 PersistentGPUPrismAccelerator에서 VRAM 상주 일괄 처리)."""
        from .encoder.wave_math_opt import get_gauss3m_gemm

        return get_gauss3m_gemm().matmul(x, weight, bias=bias, use_rust=self.use_rust())

    def unitary_householder(
        self,
        x: np.ndarray,
        vecs: np.ndarray,
        phase: np.ndarray,
        *,
        inverse: bool = False,
    ) -> np.ndarray:
        """복소 하우스홀더 유니터리 `U = Φ H_K ... H_1` 및 정확 역변환 `U†` (Rust ABI 8060 L1-캐시 가속)."""
        rust = get_rust_core()
        if self.use_rust() and rust.has_unitary_kernel:
            return rust.unitary_householder(x, vecs, phase, inverse=inverse)
        arr = np.asarray(x, dtype=np.complex64)
        single = (arr.ndim == 1)
        if single:
            arr = arr[None, :]
        orig_shape = arr.shape
        d = int(orig_shape[-1])
        y = arr.reshape(-1, d).copy()
        k_cnt = int(vecs.shape[0])
        phi = np.exp(1j * phase[:d].astype(np.float32)).astype(np.complex64)
        if inverse:
            y = (y * np.conj(phi)[None, :]).astype(np.complex64)
            for k in range(k_cnt - 1, -1, -1):
                v = vecs[k, :d]
                vn = np.float32(np.linalg.norm(v))
                if vn > np.float32(1e-7):
                    vh = (v / vn).astype(np.complex64)
                    proj = y @ np.conj(vh)
                    y = (y - np.float32(2.0) * proj[:, None] * vh[None, :]).astype(np.complex64)
        else:
            for k in range(k_cnt):
                v = vecs[k, :d]
                vn = np.float32(np.linalg.norm(v))
                if vn > np.float32(1e-7):
                    vh = (v / vn).astype(np.complex64)
                    proj = y @ np.conj(vh)
                    y = (y - np.float32(2.0) * proj[:, None] * vh[None, :]).astype(np.complex64)
            y = (y * phi[None, :]).astype(np.complex64)
        y = y.reshape(orig_shape)
        return y[0] if single else y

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
        """Step 16 (`ABI 8070`): Mamba 선택적 복소 감쇠 + RWKV-7 복소 하우스홀더-델타 2D 상태 전이 (Rust SIMD + NumPy 비트 동치 폴백)."""
        rust = get_rust_core()
        if self.use_rust() and rust.has_selective_delta_kernel:
            return rust.selective_delta_packed(
                q_packed, k_packed, v_packed, offsets, lam_packed, beta_packed, eta_packed, reverse=reverse
            )
        q_c = np.asarray(q_packed, dtype=np.complex64)
        k_c = np.asarray(k_packed, dtype=np.complex64)
        v_c = np.asarray(v_packed, dtype=np.complex64)
        off = np.asarray(offsets, dtype=np.int32)
        lam = np.asarray(lam_packed, dtype=np.complex64)
        beta = np.asarray(beta_packed, dtype=np.float32)
        eta = np.asarray(eta_packed, dtype=np.float32)
        total_tokens, n_heads, dh = q_c.shape
        b_sz = int(off.shape[0] - 1)
        out = np.zeros((total_tokens, n_heads, dh), dtype=np.complex64)

        for b in range(b_sz):
            s0 = int(off[b])
            s1 = int(off[b + 1])
            if s1 <= s0:
                continue
            S = np.zeros((n_heads, dh, dh), dtype=np.complex64)
            t_iter = range(s1 - 1, s0 - 1, -1) if reverse else range(s0, s1)
            for t in t_iter:
                qt = np.conj(q_c[t]) if reverse else q_c[t]
                kt = np.conj(k_c[t]) if reverse else k_c[t]
                vt = np.conj(v_c[t]) if reverse else v_c[t]
                lt = lam[t]
                bt = beta[t]
                et = eta[t]
                old = np.einsum("hij,hj->hi", S, kt)
                dv = (et[:, None] * vt - (lt * bt)[:, None] * old).astype(np.complex64)
                S = (lt[:, None, None] * S + dv[:, :, None] * np.conj(kt)[:, None, :]).astype(np.complex64)
                out[t] = np.einsum("hij,hj->hi", S, qt).astype(np.complex64)
        return out


_GLOBAL_BACKEND: Optional[HelixComputeBackend] = None


def get_compute_backend(profile: Optional[str] = None) -> HelixComputeBackend:
    """전역 하드웨어 적응형 연산 백엔드 핸들을 반환한다."""
    global _GLOBAL_BACKEND
    if _GLOBAL_BACKEND is None:
        _GLOBAL_BACKEND = HelixComputeBackend(profile=profile or "standard")
    elif profile is not None:
        _GLOBAL_BACKEND.set_profile(profile)
    return _GLOBAL_BACKEND
