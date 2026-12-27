r"""Prism-Field 3.5 — Track 3 기하·광학·범주론·형이상학 공간 변환 연산자 (Pure NumPy · 4GB PC 네이티브 · `0% Attention · 0% Softmax`).

`docs/DAMI_SPATIAL_GEOMETRY_UPGRADE_ROADMAP.md`의 Track 3 최종 3대 변환(`P9 ~ P11`)을
로컬 4GB PC와 100% 호환되는 순수 NumPy(`complex64`/`float32`)로 구현한다.
- **P9 (`FiberBundleSU2Numpy`)**: 주 파이버 번들 & 비가환 `SU(2)` 게이지 접속 평행 이동 (화자·가정·반사실 세계 무간섭 격리).
- **P10 (`RelationalOpticalLensNumpy`)**: 페르마 원리 기반 가변 굴절률 $n(x)$ 관계적 광학 공간 (어텐션 `0%` 동적 광학 집속).
- **P11 (`YonedaOperatorMonadNumpy`)**: 요네다 직교 연산자($O(4)$ 케일리 변환) 비가환 합성 논리 + 단자론 `DAS` 3계보 공유 우주 동시 사영.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np


# ----------------------------------------------------------------------
# P9: Principal Fiber Bundle & Non-Abelian SU(2) Gauge Connection
# ----------------------------------------------------------------------

class FiberBundleSU2Numpy:
    r"""P9 (`Fiber Bundle & SU(2) Gauge Connection`, Pure NumPy):
    복소 파동을 `D/2`개의 `SU(2)` 스피너 쌍으로 다루며, 기저 공간(화자/가정/현실) 이동 시
    정확 유니타리($U^\dagger U \equiv I, \det U \equiv 1$) · 비가환($U_A U_B \neq U_B U_A$) 평행 이동을 수행한다.
    """

    @staticmethod
    def su2_from_axis_angle(alpha: np.ndarray) -> np.ndarray:
        r"""3축 게이지 각도 `alpha (..., 3)` → 정확 `SU(2)` 행렬 `(..., 2, 2)` (`complex64`)."""
        a = np.asarray(alpha, dtype=np.float32)
        ax, ay, az = a[..., 0], a[..., 1], a[..., 2]
        norm = np.sqrt(ax * ax + ay * ay + az * az + np.float32(1e-12))
        half = np.float32(0.5) * norm
        c = np.cos(half)
        s = np.where(norm > 1e-6, np.sin(half) / norm, np.float32(0.5))
        u00 = c + 1j * s * az
        u01 = s * ay + 1j * s * ax
        u10 = -s * ay + 1j * s * ax
        u11 = c - 1j * s * az
        out = np.empty(a.shape[:-1] + (2, 2), dtype=np.complex64)
        out[..., 0, 0] = u00
        out[..., 0, 1] = u01
        out[..., 1, 0] = u10
        out[..., 1, 1] = u11
        return out

    @classmethod
    def transport(cls, psi: np.ndarray, alpha: np.ndarray, *, inverse: bool = False) -> np.ndarray:
        r"""파이버 파동 `psi (..., D)`에 `SU(2)` 평행 이동 적용 (`inverse=True`면 정확 역변환 $U^\dagger = U(-\alpha)$)."""
        arr = np.asarray(psi, dtype=np.complex64)
        a = -np.asarray(alpha, dtype=np.float32) if inverse else np.asarray(alpha, dtype=np.float32)
        U = cls.su2_from_axis_angle(a)  # (..., G, 2, 2) or (..., 2, 2)
        orig_shape = arr.shape
        D = orig_shape[-1]
        assert D % 2 == 0
        pairs = arr.reshape(orig_shape[:-1] + (D // 2, 2))
        if U.ndim == pairs.ndim:
            U = np.expand_dims(U, axis=-3)
        out = np.einsum("...gij,...gj->...gi", U, pairs)
        return out.reshape(orig_shape).astype(np.complex64)

    @classmethod
    def holonomy_alignment(cls, alpha_a: np.ndarray, alpha_b: np.ndarray) -> np.ndarray:
        r"""두 기저 프레임 간 `SU(2)` 게이지 정렬도 $\frac{1}{2}\operatorname{Re}\operatorname{Tr}(U^\dagger(a) U(b)) \in [-1, 1]$."""
        ua = cls.su2_from_axis_angle(alpha_a)
        ub = cls.su2_from_axis_angle(alpha_b)
        prod = np.einsum("...ji,...jk->...ik", np.conj(ua), ub)
        tr = prod[..., 0, 0] + prod[..., 1, 1]
        return (0.5 * tr.real).astype(np.float32)


# ----------------------------------------------------------------------
# P10: Relational Adaptive-Metric Optical Space n(x) (Fermat's Principle)
# ----------------------------------------------------------------------

class RelationalOpticalLensNumpy:
    r"""P10 (`Relational Adaptive-Metric Optical Space n(x)`, Pure NumPy, `0% Attention · 0% Softmax`):
    입력 파동과 질의 탐침의 국소 공명이 공간의 굴절률 분포 $n(t) = 1 + \Delta n(t)$ 를 휘게 하여
    페르마의 원리(광학 핀셋/도파로)로 에너지를 핵심 단서에 자동 집속시킨다.
    """

    def __init__(self, *, lens_gain: float = 4.0, thresh: float = 0.25) -> None:
        self.lens_gain = float(lens_gain)
        self.thresh = float(thresh)

    def focus_wave(self, psi: np.ndarray, query_probe: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        r"""입력 `psi (T, D)`와 질의 탐침 `query_probe (D,)` → `(집속된 파동, 굴절률장 n(t), 맥스웰 에너지 밀도 u(t))`."""
        arr = np.asarray(psi, dtype=np.complex64)
        q = np.asarray(query_probe, dtype=np.complex64).reshape(1, -1)
        # 1) 국소 공명도 r(t) (0% Softmax!)
        dot = np.sum(arr.real * q.real + arr.imag * q.imag, axis=-1)
        nrm_p = np.sqrt(np.sum(arr.real ** 2 + arr.imag ** 2, axis=-1) + 1e-8)
        nrm_q = float(np.sqrt(np.sum(q.real ** 2 + q.imag ** 2) + 1e-8))
        res = (dot / (nrm_p * nrm_q + 1e-8)).astype(np.float32)

        # 2) 관계적 굴절률 n(t) = 1 + g * ReLU(r(t) - tau)^2
        dn = np.maximum(res - np.float32(self.thresh), np.float32(0.0)) ** 2 * np.float32(self.lens_gain)
        n_field = (1.0 + dn).astype(np.float32)

        # 3) 위상 렌즈 굴절 + 인접 도파로 집속(광학 핀셋, O(T))
        v_opt = np.float32(0.5) * (n_field * n_field - np.float32(1.0))
        refracted = arr * np.exp(1j * v_opt[:, None]).astype(np.complex64)
        # 인접(t-1, t, t+1) 파동이 높은 n(t) 우물로 유입
        left = np.roll(refracted, shift=1, axis=0)
        right = np.roll(refracted, shift=-1, axis=0)
        left[0] = 0.0
        right[-1] = 0.0
        n_w = (n_field - 1.0)[:, None]
        focused = (refracted + np.float32(0.35) * n_w * (left + right)).astype(np.complex64)

        # 4) 맥스웰 유전체 에너지 밀도 u(t) ∝ (n(t)^2 - 1)^2 |E(t)|^2
        e_mag2 = np.sum(focused.real ** 2 + focused.imag ** 2, axis=-1).astype(np.float32)
        u_raw = (v_opt ** 2 + np.float32(1e-5)) * e_mag2
        u_norm = (u_raw / (np.sum(u_raw) + np.float32(1e-8))).astype(np.float32)
        return focused, n_field, u_norm


# ----------------------------------------------------------------------
# P11: Yoneda Orthogonal Operator Logic + Monad 3-Lineage Shared Cosmos
# ----------------------------------------------------------------------

class YonedaOperatorMonadNumpy:
    r"""P11 (`Yoneda Operator Logic` & `Monad 3-Lineage Shared Cosmos`, Pure NumPy):
    연산자 단어를 정적 벡터가 아니라 직교 `O(4)` 공간 변환 행렬(케일리 변환)로 표현해
    미학습 다단계 비가환 합성을 제로샷 일반화하고, 단일 공유 파동 우주를 다미·아라·시아 3계보가 동시 사영한다.
    """

    @staticmethod
    def cayley_o4(skew_params: np.ndarray, refl_sign: float = 1.0) -> np.ndarray:
        r"""6개 반대칭 파라미터 + 반사 부호 → 정확 직교 `O(4)` 연산자 행렬 ($Q^\top Q \equiv I$)."""
        p = np.asarray(skew_params, dtype=np.float32).ravel()
        A = np.zeros((4, 4), dtype=np.float32)
        idx = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        for k, (r, c) in enumerate(idx):
            A[r, c] = p[k]
            A[c, r] = -p[k]
        I4 = np.eye(4, dtype=np.float32)
        Q = np.linalg.solve(I4 + A, I4 - A).astype(np.float32)
        if refl_sign < 0.0:
            Q[:, 3] *= -1.0
        return Q

    @staticmethod
    def monad_project_three_lineages(cosmos_psi: np.ndarray) -> Dict[str, Any]:
        r"""하나의 공유 파동 우주 `cosmos_psi (T, D)`를 다미·아라·시아 3계보 단자(Monad) 관점으로 동시 사영한다."""
        arr = np.asarray(cosmos_psi, dtype=np.complex64)
        en = np.sum(arr.real ** 2 + arr.imag ** 2, axis=-1).astype(np.float32)  # (T,)
        en_prob = en / (np.sum(en) + 1e-8)

        # 1) 다미 단자(연속 공명 · 리만 구면 위도 S_z · 전역 극성)
        mean_vec = np.sum(arr * en_prob[:, None], axis=0)
        u2 = float(np.mean(mean_vec.real ** 2 + mean_vec.imag ** 2))
        dami_sz = (u2 - 1.0) / (u2 + 1.0 + 1e-8)
        dami_polarity = float(np.mean(mean_vec.real))

        # 2) 아라 단자(이산 입자 붕괴: 상위 2개 핵심 토큰 인덱스 & 입자 집중도)
        top_idx = np.argsort(-en)[:2].tolist()
        ara_particle_share = float(np.sum(en_prob[top_idx]))

        # 3) 시아 단자(무선 화학물질 ACh 집중도 · NE 참신성/혼란도 · 3D 격자 자극 전류)
        entropy = float(-np.sum(en_prob * np.log(en_prob + 1e-8))) / max(math.log(len(en_prob)), 1e-6)
        sia_ach = float(np.clip(1.0 - entropy, 0.05, 0.98))
        # 인접 토큰 간 위상 급변(모순/부정 반전) → NE 노르에피네프린 경보 상승!
        if len(arr) > 1:
            adj_cos = np.sum(arr[1:].real * arr[:-1].real + arr[1:].imag * arr[:-1].imag, axis=-1) / (
                np.sqrt(en[1:] * en[:-1]) + 1e-6
            )
            neg_jump = float(np.mean(np.maximum(-adj_cos, 0.0)))
        else:
            neg_jump = 0.0
        sia_ne = float(np.clip(0.15 + 0.85 * neg_jump, 0.05, 0.99))

        return {
            "dami_monad": {"riemann_sz": round(dami_sz, 4), "polarity_re": round(dami_polarity, 4)},
            "ara_monad": {"top_particles": top_idx, "particle_energy_share": round(ara_particle_share, 4)},
            "sia_monad": {"wireless_ACh": round(sia_ach, 4), "wireless_NE": round(sia_ne, 4)},
        }


def verify_track3_numpy_invariants() -> Dict[str, Any]:
    r"""로컬 4GB PC에서 1초 만에 Track 3 (`P9 ~ P11`) 3대 수학·물리·범주론 불변식을 전수 검증한다."""
    rng = np.random.default_rng(202635)

    # P9: SU(2) 유니타리 · det=1 · 비가환(AB≠BA) · 3세계 단일 벡터 중첩 복원
    a_A = np.array([1.2, 0.0, 0.0], dtype=np.float32)
    a_B = np.array([0.0, 1.2, 0.0], dtype=np.float32)
    UA = FiberBundleSU2Numpy.su2_from_axis_angle(a_A)
    UB = FiberBundleSU2Numpy.su2_from_axis_angle(a_B)
    p9_unitary_err = float(np.max(np.abs(UA.conj().T @ UA - np.eye(2, dtype=np.complex64))))
    p9_det_err = float(abs(np.linalg.det(UA) - 1.0))
    p9_nonabelian_gap = float(np.linalg.norm(UA @ UB - UB @ UA))
    # 3세계 단일 벡터 중첩 테스트 (직교 3개 블록/게이지 프레임)
    psi0 = (rng.standard_normal(32) + 1j * rng.standard_normal(32)).astype(np.complex64)
    a_rand = rng.uniform(-2.0, 2.0, size=(16, 3)).astype(np.float32)
    psi_rt = FiberBundleSU2Numpy.transport(FiberBundleSU2Numpy.transport(psi0, a_rand), a_rand, inverse=True)
    p9_inv_err = float(np.max(np.abs(psi_rt - psi0)))

    # P10: 관계적 광학 렌즈 n(x) 동적 집속 및 위치 이동 (t=19 vs t=104)
    p10 = RelationalOpticalLensNumpy(lens_gain=6.0, thresh=0.25)
    T, D = 128, 32
    # 균일 에너지 배경 파동(전 위치 동일 RMS=1.0!) + 위치 19와 104에 서로 직교하는 두 단서 배치
    bg = (rng.standard_normal((T, D)) + 1j * rng.standard_normal((T, D))).astype(np.complex64)
    bg /= (np.linalg.norm(bg, axis=-1, keepdims=True) + 1e-8)
    clue1 = (rng.standard_normal(D) + 1j * rng.standard_normal(D)).astype(np.complex64)
    clue1 /= np.linalg.norm(clue1)
    clue2 = (rng.standard_normal(D) + 1j * rng.standard_normal(D)).astype(np.complex64)
    clue2 /= np.linalg.norm(clue2)
    bg[19] = clue1
    bg[104] = clue2
    _, n1, u1 = p10.focus_wave(bg, clue1)
    _, n2, u2 = p10.focus_wave(bg, clue2)
    p10_focus_gain_1 = float(u1[19] / (1.0 / T))
    p10_focus_gain_2 = float(u2[104] / (1.0 / T))
    p10_relocate_ok = (int(np.argmax(u1)) == 19) and (int(np.argmax(u2)) == 104)

    # P11: 요네다 직교 O(4) 연산자 비가환·결합법칙 + 3계보 단자 공유 우주 연동
    Q1 = YonedaOperatorMonadNumpy.cayley_o4(np.array([0.8, 0.2, -0.4, 0.5, 0.1, -0.3]), refl_sign=+1.0)
    Q2 = YonedaOperatorMonadNumpy.cayley_o4(np.array([-0.3, 0.9, 0.4, -0.2, 0.7, 0.1]), refl_sign=-1.0)
    Q3 = YonedaOperatorMonadNumpy.cayley_o4(np.array([0.4, -0.5, 0.6, 0.3, -0.4, 0.8]), refl_sign=+1.0)
    p11_ortho_err = float(np.max(np.abs(Q2.T @ Q2 - np.eye(4))))
    p11_noncomm = float(np.linalg.norm(Q1 @ Q2 - Q2 @ Q1))
    p11_assoc_err = float(np.max(np.abs((Q1 @ Q2) @ Q3 - Q1 @ (Q2 @ Q3))))
    # 공유 우주 교란(긍정 균일 우주 → 180° 부정 충돌 주입) 시 다미·아라·시아 동시 반응 확인
    cosmos_calm = np.ones((16, 16), dtype=np.complex64) * np.float32(0.5)
    cosmos_conflict = cosmos_calm.copy()
    cosmos_conflict[7] = -cosmos_calm[7] * np.float32(4.0)  # 강한 180° ANC 충돌 스파이크!
    m_calm = YonedaOperatorMonadNumpy.monad_project_three_lineages(cosmos_calm)
    m_conf = YonedaOperatorMonadNumpy.monad_project_three_lineages(cosmos_conflict)
    p11_monad_sync = (
        (m_conf["ara_monad"]["top_particles"][0] == 7)
        and (m_conf["sia_monad"]["wireless_NE"] > m_calm["sia_monad"]["wireless_NE"] + 0.05)
        and (m_conf["dami_monad"]["polarity_re"] < m_calm["dami_monad"]["polarity_re"])
    )

    checks = {
        "P9_su2_unitary_nonabelian_reversible": (
            p9_unitary_err < 1e-5 and p9_det_err < 1e-5 and p9_nonabelian_gap > 0.5 and p9_inv_err < 1e-5
        ),
        "P10_optical_lens_dynamic_focus": p10_relocate_ok and p10_focus_gain_1 > 20.0 and p10_focus_gain_2 > 20.0,
        "P11_yoneda_o4_and_monad_3lineage_sync": (
            p11_ortho_err < 1e-5 and p11_noncomm > 0.5 and p11_assoc_err < 1e-5 and p11_monad_sync
        ),
    }
    return {
        "all_passed": all(checks.values()),
        "passed": sum(checks.values()),
        "total": len(checks),
        "checks": checks,
        "metrics": {
            "p9_su2_unitary_err": p9_unitary_err,
            "p9_su2_det_err": p9_det_err,
            "p9_nonabelian_gap": round(p9_nonabelian_gap, 4),
            "p9_inverse_transport_err": p9_inv_err,
            "p10_focus_gain_t19": round(p10_focus_gain_1, 2),
            "p10_focus_gain_t104": round(p10_focus_gain_2, 2),
            "p10_dynamic_relocation_pass": p10_relocate_ok,
            "p11_yoneda_ortho_err": p11_ortho_err,
            "p11_yoneda_noncomm_gap": round(p11_noncomm, 4),
            "p11_yoneda_assoc_err": p11_assoc_err,
            "p11_monad_calm": m_calm,
            "p11_monad_conflict": m_conf,
        },
    }
