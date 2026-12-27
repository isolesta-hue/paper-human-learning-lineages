r"""Prism-Field 2.5 — Track 1 공간·기하·위상 변환 연산자 (Pure NumPy · 4GB PC 네이티브 · `0% Attention · 0% Softmax`).

`docs/DAMI_SPATIAL_GEOMETRY_UPGRADE_ROADMAP.md`의 Track 1 4대 공간 변환(`P1~P4`)을
다미(`Prism-Field 2.0` NumPy 엔진)와 100% 호환되는 순수 NumPy(`complex64`/`float32`)로 구현한다.
대규모 학습·GPU 대조 검증은 `spatial_geometry_torch.py`와 수학적으로 동등(parity `< 1e-5`)하다.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np


def _c_rms_norm_np(psi: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    arr = np.asarray(psi, dtype=np.complex64)
    mag2 = np.mean(arr.real * arr.real + arr.imag * arr.imag, axis=-1, keepdims=True)
    inv = (1.0 / np.sqrt(mag2 + np.float32(eps))).astype(np.float32)
    return (arr * inv).astype(np.complex64)


class MaxwellQEDSwitchNumpy:
    """P1 (`Maxwell–QED Mode Switch`, Pure NumPy): 선형 WDM 무간섭 보존(OFF) ↔ 비선형 QED 결합(ON)."""

    def __init__(self, d: int, *, seed: int = 202625) -> None:
        self.d = int(d)
        rng = np.random.default_rng(seed)
        self.wdm_decay = np.linspace(0.08, 0.45, d, dtype=np.float32)
        self.wdm_vel = np.linspace(0.4, 2.2, d, dtype=np.float32)
        self.wdm_phase = np.zeros(d, dtype=np.float32)
        sc = np.float32(0.15 / math.sqrt(float(d)))
        self.W_a = (sc * (rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d)))).astype(np.complex64)
        self.W_b = (sc * (rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d)))).astype(np.complex64)
        self.W_out = (sc * (rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d)))).astype(np.complex64)
        self.qed_scale = np.float32(0.32)

    def forward(self, psi: np.ndarray, *, mode: str = "auto") -> Tuple[np.ndarray, float]:
        arr = np.asarray(psi, dtype=np.complex64)
        single = arr.ndim == 2
        if single:
            arr = arr[None, :, :]
        B, T, D = arr.shape
        freqs = np.fft.fftfreq(T).astype(np.float32)[None, :, None]
        ker_fwd = np.exp(
            -0.15 * self.wdm_decay[None, None, :] * (freqs ** 2)
            - 1j * self.wdm_vel[None, None, :] * freqs
        ).astype(np.complex64)
        ker_bi = (0.50 * ker_fwd + 0.50 * np.conj(ker_fwd)).astype(np.complex64)
        rot = np.exp(1j * self.wdm_phase).astype(np.complex64)[None, None, :]
        psi_max = (np.fft.ifft(np.fft.fft(arr, axis=1) * ker_bi, axis=1) * rot).astype(np.complex64)
        if mode == "maxwell":
            return (psi_max[0] if single else psi_max), 0.0

        pn = _c_rms_norm_np(psi_max)
        # QED 광학 공진기 Born 정상파 중첩 (원거리 토큰 A, B 물리적 충돌·합차 주파수 생성, O(T), 0% Softmax!)
        en = np.sum(psi_max.real ** 2 + psi_max.imag ** 2, axis=-1, keepdims=True) + np.float32(1e-6)
        w_born = en / (np.sum(en, axis=1, keepdims=True) + np.float32(1e-8))
        p_cav = (np.float32(0.35) * pn + np.float32(0.65) * np.sum(pn * w_born, axis=1, keepdims=True)).astype(np.complex64)
        a = pn @ self.W_a
        b_raw = p_cav @ self.W_b
        b = (np.tanh(b_raw.real) + 1j * np.tanh(b_raw.imag)).astype(np.complex64)
        prod = (a * b).astype(np.complex64)
        kerr = (np.tanh(pn.real * pn.real + pn.imag * pn.imag) * pn).astype(np.complex64)
        qed_raw = (prod + np.float32(0.35) * kerr) @ self.W_out
        qed = (np.tanh(qed_raw.real) + 1j * np.tanh(qed_raw.imag)).astype(np.complex64)

        if mode == "qed":
            gate = np.ones((B, T, 1), dtype=np.float32)
        else:
            amp = np.sqrt(psi_max.real ** 2 + psi_max.imag ** 2 + 1e-6)
            energy_z = np.mean(amp, axis=-1, keepdims=True)
            gate = (1.0 / (1.0 + np.exp(-(energy_z - 1.0)))).astype(np.float32)
        out = (psi_max + (self.qed_scale * gate) * qed).astype(np.complex64)
        return (out[0] if single else out), float(np.mean(gate))


class ConformalMultiOctaveExpNumpy:
    """P2 (`Complex-Exponential Conformal Map` $f(z)=e^z$ & 다중 옥타브 위상 풀림, Pure NumPy)."""

    def __init__(self, d: int, *, n_octaves: int = 4, log_radius_cap: float = 1.25) -> None:
        self.d = int(d)
        self.n_octaves = int(max(1, n_octaves))
        self.log_radius_cap = float(log_radius_cap)
        chunk = max(1, d // self.n_octaves)
        self.octave_scales = np.array(
            [1.0 / float(2 ** min(self.n_octaves - 1, idx // chunk)) for idx in range(d)],
            dtype=np.float32,
        )

    def map_conformal(self, psi: np.ndarray) -> np.ndarray:
        arr = np.asarray(psi, dtype=np.complex64)
        cap = np.float32(self.log_radius_cap)
        x_c = cap * np.tanh(arr.real / max(float(cap), 1e-4))
        rad = np.exp(x_c).astype(np.float32)
        theta = (arr.imag * self.octave_scales).astype(np.float32)
        return (rad * (np.cos(theta) + 1j * np.sin(theta))).astype(np.complex64)


class RiemannProjectiveMobiusNumpy:
    """P3 (`Riemann/Bloch Sphere` + 사영 $\\mathbb{CP}^1$ 나눗셈 0% `2×2` 뫼비우스, Pure NumPy)."""

    def __init__(self, d: int) -> None:
        self.d = int(d)
        self.a = np.ones(d, dtype=np.complex64)
        self.b = np.zeros(d, dtype=np.complex64)
        self.c = np.zeros(d, dtype=np.complex64)
        self.dd = np.ones(d, dtype=np.complex64)

    def to_riemann_sphere(self, psi: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        u = np.asarray(psi, dtype=np.complex64)
        v = np.ones_like(u, dtype=np.complex64)
        up = (self.a * u + self.b * v).astype(np.complex64)
        vp = (self.c * u + self.dd * v).astype(np.complex64)
        u2 = (up.real * up.real + up.imag * up.imag).astype(np.float32)
        v2 = (vp.real * vp.real + vp.imag * vp.imag).astype(np.float32)
        denom = u2 + v2 + np.float32(1e-8)
        uv = up * np.conj(vp)
        sx = (2.0 * uv.real / denom).astype(np.float32)
        sy = (2.0 * uv.imag / denom).astype(np.float32)
        sz = ((u2 - v2) / denom).astype(np.float32)
        return sx, sy, sz


class SymplecticLeapfrogNumpy:
    """P4 (`Symplectic Leapfrog` 해밀턴 위상 공간 에너지 보존층, Pure NumPy, 정확 가역)."""

    def __init__(self, d: int, *, dt: float = 0.25, seed: int = 202625) -> None:
        self.d = int(d)
        self.dt = np.float32(dt)
        rng = np.random.default_rng(seed)
        sc = np.float32(0.25 / math.sqrt(float(d)))
        self.W_v = (sc * rng.standard_normal((d, d))).astype(np.float32)
        self.W_t = (sc * rng.standard_normal((d, d))).astype(np.float32)
        self.disp_vel = np.linspace(0.2, 1.5, d, dtype=np.float32)

    def _unitary_disp(self, q: np.ndarray, p: np.ndarray, sign: float) -> Tuple[np.ndarray, np.ndarray]:
        T = q.shape[-2]
        psi = (q + 1j * p).astype(np.complex64)
        freqs = np.fft.fftfreq(T).astype(np.float32)
        if q.ndim == 3:
            freqs = freqs[None, :, None]
            vel = self.disp_vel[None, None, :]
        else:
            freqs = freqs[:, None]
            vel = self.disp_vel[None, :]
        ker = np.exp(-1j * np.float32(sign * math.pi) * vel * (freqs ** 2)).astype(np.complex64)
        out = np.fft.ifft(np.fft.fft(psi, axis=-2) * ker, axis=-2)
        return out.real.astype(np.float32), out.imag.astype(np.float32)

    def _grad_v(self, q: np.ndarray) -> np.ndarray:
        return (np.tanh(q @ self.W_v.T) @ self.W_v).astype(np.float32)

    def _grad_t(self, p: np.ndarray) -> np.ndarray:
        return (np.tanh(p @ self.W_t.T) @ self.W_t).astype(np.float32)

    def forward(self, q: np.ndarray, p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h = self.dt
        q0, p0 = self._unitary_disp(q, p, +0.5)
        p_half = p0 - np.float32(0.5) * h * self._grad_v(q0)
        q1 = q0 + h * self._grad_t(p_half)
        p1 = p_half - np.float32(0.5) * h * self._grad_v(q1)
        return self._unitary_disp(q1, p1, +0.5)

    def inverse(self, q2: np.ndarray, p2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h = self.dt
        q1, p1 = self._unitary_disp(q2, p2, -0.5)
        p_half = p1 + np.float32(0.5) * h * self._grad_v(q1)
        q0 = q1 - h * self._grad_t(p_half)
        p0 = p_half + np.float32(0.5) * h * self._grad_v(q0)
        return self._unitary_disp(q0, p0, -0.5)


def verify_track1_numpy_invariants() -> Dict[str, Any]:
    """로컬 4GB PC에서 2초 만에 Track 1 (`P1~P4`) 4대 물리·기하 불변식을 전수 검증한다."""
    rng = np.random.default_rng(202625)
    D, T = 64, 128

    # P1: Maxwell 무간섭(0.0) vs QED 교차 결합
    p1 = MaxwellQEDSwitchNumpy(D)
    t_ax = np.linspace(0.0, 2.0 * math.pi, T, dtype=np.float32)[:, None]
    psi = np.zeros((T, D), dtype=np.complex64)
    psi[:, 0::2] = np.cos(3.0 * t_ax) + 1j * np.sin(3.0 * t_ax)
    m_out, _ = p1.forward(psi, mode="maxwell")
    q_out, _ = p1.forward(psi, mode="qed")
    p1_leak = float(np.max(np.abs(m_out[:, 1::2])))
    p1_coup = float(np.mean(np.abs(q_out[:, 1::2])))

    # P2: 6π 위상 말림 충돌 해소
    p2 = ConformalMultiOctaveExpNumpy(D, n_octaves=4)
    vecs = [p2.map_conformal(np.full((1, D), 1j * (0.5 + 2.0 * math.pi * k), dtype=np.complex64)).ravel() for k in range(4)]
    p2_max_cos = max(
        float(np.real(np.vdot(vecs[i], vecs[j])) / (np.linalg.norm(vecs[i]) * np.linalg.norm(vecs[j]) + 1e-12))
        for i in range(4) for j in range(i + 1, 4)
    )

    # P3: CP¹ 특이점 cz+d=0 NaN=0 & 남극/적도/북극 & S² 노름=1.0
    p3 = RiemannProjectiveMobiusNumpy(8)
    p3.a[:] = 1.0; p3.b[:] = 1.0; p3.c[:] = 1.0; p3.dd[:] = -1.0
    sx, sy, sz = p3.to_riemann_sphere(np.ones((4, 8), dtype=np.complex64))
    p3_nan = int(np.sum(~np.isfinite(sx)) + np.sum(~np.isfinite(sy)) + np.sum(~np.isfinite(sz)))
    p3_norm_err = float(np.max(np.abs(np.sqrt(sx * sx + sy * sy + sz * sz) - 1.0)))

    # P4: 16층 심플렉틱 에너지 안정성 + 정확 시간 역추적 가역성
    layers = [SymplecticLeapfrogNumpy(D, seed=202625 + i) for i in range(16)]
    q0 = rng.standard_normal((T, D)).astype(np.float32)
    p0 = rng.standard_normal((T, D)).astype(np.float32)
    q, p = q0.copy(), p0.copy()
    rms_list = []
    for lyr in layers:
        q, p = lyr.forward(q, p)
        rms_list.append(float(np.sqrt(np.mean(q * q + p * p))))
    rq, rp = q.copy(), p.copy()
    for lyr in reversed(layers):
        rq, rp = lyr.inverse(rq, rp)
    p4_rev_err = float(max(np.max(np.abs(rq - q0)), np.max(np.abs(rp - p0))))

    checks = {
        "P1_maxwell_zero_leak": p1_leak < 1e-6 and p1_coup > 0.005,
        "P2_6pi_unwrap_no_collision": p2_max_cos < 0.75,
        "P3_cp1_singularity_free_sphere": p3_nan == 0 and float(np.mean(sz)) > 0.9999 and p3_norm_err < 1e-5,
        "P4_16L_symplectic_reversible": p4_rev_err < 1e-4 and (max(rms_list) / min(rms_list)) < 1.25,
    }
    return {
        "all_passed": all(checks.values()),
        "passed": sum(checks.values()),
        "total": len(checks),
        "checks": checks,
        "metrics": {
            "p1_maxwell_leak": p1_leak,
            "p1_qed_coupling": round(p1_coup, 4),
            "p2_6pi_max_cos": round(p2_max_cos, 4),
            "p3_singularity_nan": p3_nan,
            "p3_singularity_sz": round(float(np.mean(sz)), 6),
            "p3_sphere_norm_err": p3_norm_err,
            "p4_16L_rms_min_max": [round(min(rms_list), 4), round(max(rms_list), 4)],
            "p4_16L_rev_max_err": p4_rev_err,
        },
    }
