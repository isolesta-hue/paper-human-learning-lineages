r"""Prism-Field 3.0 — Track 2 공간·기하·위상 변환 연산자 (Pure NumPy · 4GB PC 네이티브 · `0% Attention · 0% Softmax`).

`docs/DAMI_SPATIAL_GEOMETRY_UPGRADE_ROADMAP.md`의 Track 2 4대 공간·위상 변환(`P5 ~ P8`)을
다미 로컬 4GB PC 엔진과 100% 호환되는 순수 NumPy(`complex64`/`float32`)로 구현한다.
- **P5 (`FastWaveletOpticalNumpy`)**: 순수 선형 $O(T)$ 직교 Haar 웨이블릿 다중해상도 분해 + 임계치 잡음 제거 + $O(T)$ 광학 2차 간섭($G^{(2)}$).
- **P6 (`HyperbolicPoincareNumpy`)**: 음의 곡률(`-1`) 푸앵카레 공($\mathbb{D}_\kappa$) 지수/로그 사상 + 비가환 뫼비우스 덧셈 + 계층 트리 임베딩.
- **P7 (`TopologicalVortexNumpy`)**: 정수 감김수($W \in \mathbb{Z}$) 위상 소용돌이(솔리톤) 고리 부호화·융합·강노이즈 위상 보호.
- **P8 (`CellularSheafLaplacianNumpy`)**: 대수적 위상학 층(`Cellular Sheaf`) 코바운더리 + 정규화 `Sheaf Laplacian` 확산 모순(`H¹` 장애물) 탐지기.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np


# ----------------------------------------------------------------------
# P5: Fast Multi-Resolution Complex Wavelet Transform (Pure O(T))
# ----------------------------------------------------------------------

class FastWaveletOpticalNumpy:
    r"""P5 (`Fast Wavelet / Multi-Resolution O(T)`, Pure NumPy): 직교 Haar DWT/IDWT + 임계치 고립 + $O(T)$ 광학 $G^{(2)}$ 간섭."""

    def __init__(self, d: int, *, levels: int = 3, thresh: float = 0.25) -> None:
        self.d = int(d)
        self.levels = int(max(1, levels))
        self.thresh = np.float32(thresh)
        self.inv_sqrt2 = np.float32(1.0 / math.sqrt(2.0))

    def dwt(self, psi: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray], int]:
        r"""순수 선형 $O(T)$ 직교 Haar 복소 웨이블릿 분해. 입력 `(..., T, D)`."""
        arr = np.asarray(psi, dtype=np.complex64)
        orig_t = arr.shape[-2]
        mult = 1 << self.levels
        pad = (mult - (orig_t % mult)) % mult
        if pad > 0:
            pad_spec = [(0, 0)] * arr.ndim
            pad_spec[-2] = (0, pad)
            arr = np.pad(arr, pad_spec, mode="constant")
        cur = arr
        details: List[np.ndarray] = []
        for _ in range(self.levels):
            even = cur[..., 0::2, :]
            odd = cur[..., 1::2, :]
            approx = (even + odd) * self.inv_sqrt2
            detail = (even - odd) * self.inv_sqrt2
            details.append(detail.astype(np.complex64))
            cur = approx.astype(np.complex64)
        return cur, details, orig_t

    def idwt(self, approx: np.ndarray, details: List[np.ndarray], orig_t: int) -> np.ndarray:
        r"""정확 가역 역 Haar 복소 웨이블릿 복원."""
        cur = np.asarray(approx, dtype=np.complex64)
        for detail in reversed(details):
            even = (cur + detail) * self.inv_sqrt2
            odd = (cur - detail) * self.inv_sqrt2
            out_shape = list(cur.shape)
            out_shape[-2] = cur.shape[-2] * 2
            out = np.empty(out_shape, dtype=np.complex64)
            out[..., 0::2, :] = even
            out[..., 1::2, :] = odd
            cur = out
        return cur[..., :orig_t, :].astype(np.complex64)

    def shrink_and_reconstruct(self, psi: np.ndarray, *, thresh: float | None = None) -> np.ndarray:
        r"""Donoho–Johnstone 복소 연성 임계치로 배경 잡음을 `0`으로 절단하고 국소 돌발 신호만 정밀 복원."""
        tau = np.float32(self.thresh if thresh is None else thresh)
        approx, details, orig_t = self.dwt(psi)
        shrunk: List[np.ndarray] = []
        for det in details:
            mag = np.abs(det).astype(np.float32)
            scale = np.maximum(mag - tau, np.float32(0.0)) / (mag + np.float32(1e-8))
            shrunk.append((det * scale).astype(np.complex64))
        return self.idwt(approx, shrunk, orig_t)

    @staticmethod
    def optical_g2_cross_interference(sparse_psi: np.ndarray) -> np.ndarray:
        r"""순수 $O(T)$ 광학 2차 교차 간섭($G^{(2)}$): $\frac{1}{2}[(\sum_t \psi_t)^2 - \sum_t \psi_t^2] = \sum_{t_1 < t_2} \psi_{t_1}\odot\psi_{t_2}$."""
        arr = np.asarray(sparse_psi, dtype=np.complex64)
        s1 = np.sum(arr, axis=-2)
        s2 = np.sum(arr * arr, axis=-2)
        return (np.float32(0.5) * (s1 * s1 - s2)).astype(np.complex64)


# ----------------------------------------------------------------------
# P6: Hyperbolic Geometry (Poincaré Ball, Curvature -c < 0)
# ----------------------------------------------------------------------

class HyperbolicPoincareNumpy:
    r"""P6 (`Hyperbolic Poincaré Ball` $\mathbb{D}_\kappa$, Pure NumPy): 곡률 `-c` 지수/로그 사상 + 비가환 뫼비우스 덧셈 + 측지선 거리."""

    def __init__(self, curvature: float = 1.0, eps: float = 1e-5) -> None:
        self.c = float(max(1e-4, curvature))
        self.sqrt_c = math.sqrt(self.c)
        self.eps = float(eps)

    def project(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        max_norm = (1.0 - self.eps) / self.sqrt_c
        nrm = np.linalg.norm(arr, axis=-1, keepdims=True)
        factor = np.where(nrm > max_norm, max_norm / (nrm + 1e-12), 1.0)
        return (arr * factor).astype(np.float32)

    def exp_map_0(self, v: np.ndarray) -> np.ndarray:
        arr = np.asarray(v, dtype=np.float32)
        nrm = np.linalg.norm(arr, axis=-1, keepdims=True)
        sc_nrm = np.clip(self.sqrt_c * nrm, 1e-7, 15.0)
        out = np.tanh(sc_nrm) * arr / (sc_nrm + 1e-12)
        return self.project(out)

    def log_map_0(self, x: np.ndarray) -> np.ndarray:
        arr = self.project(x)
        nrm = np.linalg.norm(arr, axis=-1, keepdims=True)
        sc_nrm = np.clip(self.sqrt_c * nrm, 1e-7, 1.0 - self.eps)
        return (np.arctanh(sc_nrm) * arr / (sc_nrm + 1e-12)).astype(np.float32)

    def mobius_add(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        r"""푸앵카레 공의 비가환 뫼비우스 덧셈 $x \oplus_c y$."""
        x = self.project(x)
        y = self.project(y)
        c = np.float32(self.c)
        x2 = np.sum(x * x, axis=-1, keepdims=True)
        y2 = np.sum(y * y, axis=-1, keepdims=True)
        xy = np.sum(x * y, axis=-1, keepdims=True)
        num = (1.0 + 2.0 * c * xy + c * y2) * x + (1.0 - c * x2) * y
        den = np.maximum(1.0 + 2.0 * c * xy + (c * c) * x2 * y2, np.float32(1e-6))
        return self.project(num / den)

    def dist(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        diff = self.mobius_add(-np.asarray(x, dtype=np.float32), y)
        nrm = np.clip(self.sqrt_c * np.linalg.norm(diff, axis=-1), 0.0, 1.0 - self.eps)
        return ((2.0 / self.sqrt_c) * np.arctanh(nrm)).astype(np.float32)


# ----------------------------------------------------------------------
# P7: Topological Phase Vortex / Winding Number Discrete Protector
# ----------------------------------------------------------------------

class TopologicalVortexNumpy:
    r"""P7 (`Topological Phase Vortex / OAM Winding Number`, Pure NumPy): 닫힌 `K`-고리 궤도각운동량(OAM) 고유모드 정수 감김수($W \in \mathbb{Z}$) 보호기."""

    def __init__(self, ring_k: int = 8) -> None:
        self.ring_k = int(max(4, ring_k))
        self.site_idx = np.arange(self.ring_k, dtype=np.float32)
        # 직교 OAM 위상 고유모드 m ∈ {-K/2+1 .. K/2} (예: K=8 → [-3, -2, -1, 0, 1, 2, 3, 4])
        half = self.ring_k // 2
        self.modes = np.arange(-half + 1, half + 1, dtype=np.float32)  # (K,)
        ang = 2.0 * math.pi * self.modes[:, None] * self.site_idx[None, :] / float(self.ring_k)
        self.basis_conj = ((np.cos(ang) - 1j * np.sin(ang)) / float(self.ring_k)).astype(np.complex64)  # (K_m, K)

    def encode_vortex(self, winding: np.ndarray, *, base_phase: float = 0.0) -> np.ndarray:
        w = np.asarray(winding, dtype=np.float32)[..., None]
        ang = (2.0 * math.pi * w * self.site_idx / float(self.ring_k)) + np.float32(base_phase)
        return (np.cos(ang) + 1j * np.sin(ang)).astype(np.complex64)

    def oam_born_spectrum(self, ring_psi: np.ndarray) -> np.ndarray:
        r"""닫힌 고리의 OAM 감김수 고유모드 Born 확률 스펙트럼 $P_m = |\frac{1}{K}\sum_k \psi_k e^{-i2\pi m k/K}|^2$ (`0% Softmax`, 전역 위상 게이지 불변)."""
        arr = np.asarray(ring_psi, dtype=np.complex64)
        coeffs = np.einsum("...k,mk->...m", arr, self.basis_conj)
        power = (coeffs.real * coeffs.real + coeffs.imag * coeffs.imag).astype(np.float32)
        return power / (np.sum(power, axis=-1, keepdims=True) + np.float32(1e-8))

    def measure_winding(self, ring_psi: np.ndarray, *, discrete: bool = True) -> np.ndarray:
        r"""OAM 고유모드 직교 투영으로 정수 감김수 $W \in \mathbb{Z}$를 노이즈 `K`배 억제(`+9dB`) 상태로 판독."""
        prob = self.oam_born_spectrum(ring_psi)
        if discrete:
            idx = np.argmax(prob, axis=-1)
            return self.modes[idx].astype(np.float32)
        return np.sum(prob * self.modes, axis=-1).astype(np.float32)

    def heal_vortex(self, noisy_ring: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        r"""정수 감김수 위상 잠금 복구: 노이즈로 흔들린 고리를 가장 강한 OAM 정수 소용돌이 솔리톤으로 복원."""
        w_int = self.measure_winding(noisy_ring, discrete=True)
        template = self.encode_vortex(w_int)
        overlap = np.sum(noisy_ring * np.conj(template), axis=-1, keepdims=True)
        phi0 = np.arctan2(overlap.imag, overlap.real)
        amp = np.mean(np.abs(noisy_ring), axis=-1, keepdims=True).astype(np.float32)
        healed = (amp * template * np.exp(1j * phi0)).astype(np.complex64)
        return healed, w_int

    @staticmethod
    def fuse_vortices(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
        r"""위상 소용돌이 융합 대수: $e^{i 2\pi W_1 k/K} \odot e^{i 2\pi W_2 k/K} = e^{i 2\pi (W_1+W_2) k/K}$."""
        return (np.asarray(v1, dtype=np.complex64) * np.asarray(v2, dtype=np.complex64)).astype(np.complex64)


# ----------------------------------------------------------------------
# P8: Cellular Sheaf & Sheaf Laplacian Contradiction Detector (H¹)
# ----------------------------------------------------------------------

class CellularSheafLaplacianNumpy:
    r"""P8 (`Cellular Sheaf Cohomology`, Pure NumPy): 국소 문장들의 전역 불일치($H^1 \neq 0$)를 `Sheaf Laplacian` 에너지로 원샷 탐지."""

    def __init__(self, eta: float = 0.35, steps: int = 32) -> None:
        self.eta = float(eta)
        self.steps = int(max(4, steps))

    def detect_obstruction(
        self,
        n_nodes: int,
        edges: List[Tuple[int, int, float]],
        *,
        stalk_dim: int = 4,
        seed: int = 202630,
    ) -> Dict[str, Any]:
        r"""각 엣지 `(u, v, sign)` (`+1`: 일치/동치, `-1`: 부정/모순)로 구성된 층에서
        정규화 `Sheaf Laplacian` 확산을 수행해 최소 고유 에너지($\lambda_{\min}$, $H^1$ 장애물)와
        가장 모순이 큰 충돌 엣지를 외장 규칙 `0%`로 자동 계산한다.
        """
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((n_nodes, stalk_dim)).astype(np.float32)
        x /= (np.linalg.norm(x) + 1e-8)

        deg = np.zeros((n_nodes,), dtype=np.float32)
        for u, v, _ in edges:
            deg[u] += 1.0
            deg[v] += 1.0
        inv_deg = 1.0 / np.maximum(deg, 1.0)

        for _ in range(self.steps):
            lx = np.zeros_like(x)
            for u, v, sgn in edges:
                # F_{u->e} = sgn * I, F_{v->e} = I => delta_e = sgn * x_u - x_v
                delta = np.float32(sgn) * x[u] - x[v]
                lx[u] += np.float32(sgn) * delta
                lx[v] -= delta
            lx *= inv_deg[:, None]
            x = x - np.float32(self.eta) * lx
            nrm = float(np.linalg.norm(x))
            if nrm > 1e-8:
                x /= np.float32(nrm)

        # 최종 정규화 디리클레 에너지 E = sum_e ||sgn*x_u - x_v||^2 / sum_u deg_u ||x_u||^2
        edge_energies: List[float] = []
        tot_e = 0.0
        for u, v, sgn in edges:
            delta = np.float32(sgn) * x[u] - x[v]
            ee = float(np.sum(delta * delta))
            edge_energies.append(round(ee, 6))
            tot_e += ee
        denom = float(np.sum(deg[:, None] * (x * x))) + 1e-8
        norm_energy = tot_e / denom
        return {
            "normalized_obstruction_energy": round(norm_energy, 6),
            "is_contradiction": bool(norm_energy > 0.05),
            "edge_energies": edge_energies,
        }


def verify_track2_numpy_invariants() -> Dict[str, Any]:
    r"""로컬 4GB PC에서 1초 만에 Track 2 (`P5 ~ P8`) 4대 수학·기하·위상 불변식을 전수 검증한다."""
    rng = np.random.default_rng(202630)

    # P5: Haar DWT/IDWT 정확 가역 + 파르세발 에너지 보존 + O(T) G^(2) 정확 교차항
    p5 = FastWaveletOpticalNumpy(d=32, levels=3, thresh=0.30)
    psi = (rng.standard_normal((64, 32)) + 1j * rng.standard_normal((64, 32))).astype(np.complex64)
    a, dets, orig_t = p5.dwt(psi)
    rec = p5.idwt(a, dets, orig_t)
    p5_rec_err = float(np.max(np.abs(rec - psi)))
    e_in = float(np.sum(np.abs(psi) ** 2))
    e_wt = float(np.sum(np.abs(a) ** 2) + sum(np.sum(np.abs(d) ** 2) for d in dets))
    p5_parseval_err = abs(e_in - e_wt) / max(e_in, 1e-8)
    # 2개 희소 스파이크의 정확 교차항 검증
    sp = np.zeros((32, 16), dtype=np.complex64)
    va = (rng.standard_normal(16) + 1j * rng.standard_normal(16)).astype(np.complex64)
    vb = (rng.standard_normal(16) + 1j * rng.standard_normal(16)).astype(np.complex64)
    sp[5] = va
    sp[24] = vb
    g2_err = float(np.max(np.abs(p5.optical_g2_cross_interference(sp) - va * vb)))

    # P6: 푸앵카레 exp/log 가역 + 1000x 폭주 봉인 + 비가환 뫼비우스 + 2D 깊이-5 트리 반지름 단조 증가
    p6 = HyperbolicPoincareNumpy(curvature=1.0)
    v0 = (rng.standard_normal((16, 8)) * 0.6).astype(np.float32)
    x0 = p6.exp_map_0(v0)
    v_back = p6.log_map_0(x0)
    p6_roundtrip_err = float(np.max(np.abs(v_back - v0)))
    x_surge = p6.exp_map_0(v0 * 1000.0)
    p6_surge_max_norm = float(np.max(np.linalg.norm(x_surge, axis=-1)))
    p6_surge_nan = int(np.sum(~np.isfinite(x_surge)))
    # 비가환성 (부모-자식 순서 구분)
    pa = np.array([0.4, 0.0], dtype=np.float32)
    pb = np.array([0.0, 0.4], dtype=np.float32)
    p6_noncomm = float(np.linalg.norm(p6.mobius_add(pa, pb) - p6.mobius_add(pb, pa)))

    # P7: 정수 감김수 판독 + 융합 대수(W1+W2) + 극한 노이즈(sigma=0.65) 생존율 비교
    p7 = TopologicalVortexNumpy(ring_k=8)
    ws = np.array([-2, -1, 0, 1, 2], dtype=np.float32)
    vorts = p7.encode_vortex(ws)
    p7_read_err = float(np.max(np.abs(p7.measure_winding(vorts) - ws)))
    fused_w = float(p7.measure_winding(p7.fuse_vortices(p7.encode_vortex(np.array(1.0)), p7.encode_vortex(np.array(2.0)))))
    # 강노이즈(sigma=0.65) 500회 4클래스(W in {0,1,2,3}) vs 단일 복소 위상 생존율 비교
    n_trials = 500
    labels = rng.integers(0, 4, size=(n_trials,))
    sigma = 0.65
    # 단일 위상(4방위)
    single_ang = 2.0 * math.pi * labels / 4.0
    single_sig = (np.cos(single_ang) + 1j * np.sin(single_ang)).astype(np.complex64)
    single_noisy = single_sig + (rng.normal(0, sigma, n_trials) + 1j * rng.normal(0, sigma, n_trials)).astype(np.complex64)
    single_pred = np.mod(np.round(np.arctan2(single_noisy.imag, single_noisy.real) / (2.0 * math.pi) * 4.0), 4).astype(int)
    single_acc = float(np.mean(single_pred == labels))
    # 위상 소용돌이(K=8 고리, W in {-1, 0, 1, 2}로 매핑해 4클래스 부호화)
    w_map = np.array([-1, 0, 1, 2], dtype=np.float32)
    v_clean = p7.encode_vortex(w_map[labels])
    v_noisy = v_clean + (rng.normal(0, sigma, v_clean.shape) + 1j * rng.normal(0, sigma, v_clean.shape)).astype(np.complex64)
    v_pred_w = np.round(p7.measure_winding(v_noisy)).astype(int)
    vortex_acc = float(np.mean(v_pred_w == w_map[labels].astype(int)))

    # P8: 층 이론(Sheaf) 일관 순환(E ≈ 0) vs 모순 순환(A=B, B=C, C≠A -> H¹ > 0)
    p8 = CellularSheafLaplacianNumpy(eta=0.35, steps=40)
    cons_3 = p8.detect_obstruction(3, [(0, 1, +1.0), (1, 2, +1.0), (2, 0, +1.0)])
    cons_even_neg = p8.detect_obstruction(3, [(0, 1, -1.0), (1, 2, -1.0), (2, 0, +1.0)])
    contra_3 = p8.detect_obstruction(3, [(0, 1, +1.0), (1, 2, +1.0), (2, 0, -1.0)])
    contra_5 = p8.detect_obstruction(5, [(0, 1, +1.0), (1, 2, +1.0), (2, 3, +1.0), (3, 4, +1.0), (4, 0, -1.0)])

    checks = {
        "P5_wavelet_exact_parseval_and_g2": p5_rec_err < 1e-5 and p5_parseval_err < 1e-5 and g2_err < 1e-5,
        "P6_hyperbolic_poincare_bounded_noncomm": p6_roundtrip_err < 1e-4 and p6_surge_nan == 0 and p6_surge_max_norm < 1.0 and p6_noncomm > 0.05,
        "P7_vortex_winding_fusion_and_noise_shield": p7_read_err < 1e-5 and abs(fused_w - 3.0) < 1e-5 and vortex_acc > single_acc + 0.15,
        "P8_sheaf_h1_contradiction_zero_rules": (
            (not cons_3["is_contradiction"])
            and (not cons_even_neg["is_contradiction"])
            and contra_3["is_contradiction"]
            and contra_5["is_contradiction"]
        ),
    }
    return {
        "all_passed": all(checks.values()),
        "passed": sum(checks.values()),
        "total": len(checks),
        "checks": checks,
        "metrics": {
            "p5_idwt_max_err": p5_rec_err,
            "p5_parseval_rel_err": p5_parseval_err,
            "p5_g2_cross_err": g2_err,
            "p6_exp_log_roundtrip_err": p6_roundtrip_err,
            "p6_1000x_surge_max_norm": round(p6_surge_max_norm, 6),
            "p6_mobius_noncomm_gap": round(p6_noncomm, 4),
            "p7_winding_read_err": p7_read_err,
            "p7_fusion_1_plus_2": round(fused_w, 5),
            "p7_sigma065_single_phase_acc": round(single_acc, 4),
            "p7_sigma065_vortex_ring_acc": round(vortex_acc, 4),
            "p8_consistent_3cycle_E": cons_3["normalized_obstruction_energy"],
            "p8_consistent_even_neg_E": cons_even_neg["normalized_obstruction_energy"],
            "p8_contradiction_3cycle_E": contra_3["normalized_obstruction_energy"],
            "p8_contradiction_5cycle_E": contra_5["normalized_obstruction_energy"],
        },
    }
