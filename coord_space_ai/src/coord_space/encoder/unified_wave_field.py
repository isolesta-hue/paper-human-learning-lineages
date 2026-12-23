r"""Step 20: Helix 단일 연속 파동장 · 다중 옥타브 동시 관측 엔진 (`Unified Wave Field v14.0`).

핵심 물리·수학 원리 (`0% Attention · 0% Softmax · O(T log T) / O(T) 선형 스트리밍 · 0-BP 런타임 · 0% eval()/sympy · D139_clean = True`):
  1. **단일 연속 복소 파동장 (One Unified Field `Ψ ∈ ℂ^{T×D}`)**:
     - 기존 `토큰 → 점 압축(폐기) → 문장 재건 → 점 압축` 단절을 철폐하고, 텍스트·수식·1D·2D가 단 하나의 연속 복소 파동장으로 공존한다.
  2. **멜린 로그-주파수 수치·소인수 위상 결합 (`MellinNumberPhaseEncoder`)**:
     - `ψ(n) = exp(i ω_d ln|n|) · exp(iπ · 1_{n<0})` → `ψ(210) = ψ(6) ⊗ ψ(35) = ψ(2) ⊗ ψ(3) ⊗ ψ(5) ⊗ ψ(7)` 정확 성립!
     - `210` vs `330`은 공통 인수(`30`)는 동위상(`0°`)이지만 마지막 소인수(`7` vs `11`)에서 선명한 입자 위상 불일치 발생.
  3. **무손실 타이트 프레임 다중 옥타브 동시 관측 뱅크 (`DyadicWaveletLensBank`)**:
     - Parseval 에너지 보존 항등식 `Σ_k |H_k(ξ)|² ≡ 1` (복원 오차 `< 1e-5`, 정보 손실 `0%`)을 만족하는 해석적 다중 눈금 관측 렌즈.
     - `S1(4) · S2(6) · S3(7) · S4(9) · S5(12) · S6(16)` 임의 옥타브 개수·간격을 사전 대조 실험으로 실증 탐색 가능.
  4. **비파괴 층간 간섭 결합 (`CrossScaleWaveCoupler`)**:
     - 상향(입자→거시 `180° ANC` 전파) + 하향(거시→입자 문맥/예외 위상 변조)을 Zero-Init 잔차(`α=0`)로 무손실 웜스타트 접목.
  5. **인간+LLM 통합 10대 순수 파동 판정 제어기 (`MultiScaleDecisionController`, `C1..C10`)**:
     - `C1` 눈금별 FFT 정합필터 유사도 & 세기차 · `C2` CFAR Z-Score 중요도 · `C3` Born 제곱 비중
     - `C4` 규칙 오버레이 하향 가중 · `C5` 단일 입자 미세 거부권(Micro-Veto) · `C6` 눈금 간 일관성 & AC 역률 `PF_scale`
     - `C7` 측방억제 고유차이 대조 · `C8` 시간반전 방향 가역성 검증 · `C9` Born 엔트로피 정직 기권 · `C10` 비대칭 안전·윤리·`'나'` 앵커 최우선 필터.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..rust_accel import get_rust_core


def _get_uwf_gpu_device() -> Optional[Any]:
    """클라우드 GPU 활성 시 PyTorch CUDA 디바이스를 반환 (4GB CPU PC에서는 `torch` 미임포트·0 MB)."""
    try:
        from ..compute_backend import get_compute_backend

        be = get_compute_backend()
        if not be.use_gpu():
            return None
        return getattr(be, "_torch_device", None)
    except Exception:
        return None


# ----------------------------------------------------------------------
# 0. 보편 옥타브 후보 프리셋 (`S1..S6`: 4눈금 ~ 16눈금 상한까지 체계적 탐색!)
# ----------------------------------------------------------------------

OCTAVE_CANDIDATE_PRESETS: Dict[str, Tuple[float, ...]] = {
    "S1_4_quad": (1.0, 4.0, 16.0, 64.0),
    "S2_6_dyadic": (1.0, 2.0, 4.0, 8.0, 16.0, 32.0),
    "S3_7_dyadic": (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0),
    "S4_9_halfoct": (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 16.0, 32.0),
    "S5_12_thirdoct": (1.0, 1.25, 1.6, 2.0, 2.5, 3.2, 4.0, 6.0, 8.0, 12.0, 16.0, 32.0),
    "S6_16_quarteroct": (
        1.0, 1.2, 1.4, 1.7, 2.0, 2.4, 3.0, 3.6,
        4.5, 5.5, 7.0, 9.0, 12.0, 16.0, 24.0, 32.0,
    ),
}

# Step 21-A (`Prism-Field v14.1`): 상대 로그-스케일 커널 기저 중심 (Δ = log2(s_i / s_j))
_ADAPTIVE_LOG_SCALE_CENTERS: Tuple[float, ...] = (-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0)
_ADAPTIVE_LOG_SCALE_SIGMA: float = 0.85


def build_adaptive_scales(
    seq_len: int,
    base_scales: Sequence[float] = OCTAVE_CANDIDATE_PRESETS["S4_9_halfoct"],
    *,
    min_scales: int = 7,
    max_scales: Optional[int] = None,
) -> Tuple[float, ...]:
    """Step 21-A/27 (`Prism-Field`): 입력 길이 `T`에 따라 가보르 한계 내에서 옥타브 개수 `K(T)`를 무상한 자동 조정한다.

    - 단문 (`T ≤ 16`): `K=7` (`{1, 1.5, 2, 3, 4, 6, 8}`) — 문장보다 긴 헛눈금 생략으로 속도↑·SNR 보호.
    - 표준 문단·수능 지문 (`16 < T ≤ 160`): 기본 `K=9` (`{1, 1.5, 2, 3, 4, 6, 8, 16, 32}`).
    - 장문·초장문 (`T > 160`): `{64, 128, 256, 512, ... ≤ T/2}`를 인공 상한 없이 O(log₂ T)로 자동 확장!
    """
    T = max(1, int(seq_len))
    base = tuple(sorted(set(float(s) for s in base_scales if float(s) >= 1.0)))
    if not base:
        base = OCTAVE_CANDIDATE_PRESETS["S4_9_halfoct"]
    if T <= 16:
        # 단문은 문장 길이를 과도하게 넘는 거시 눈금을 자동 축소 (최소 min_scales 유지)
        trimmed = [s for s in base if s <= max(8.0, float(T))]
        if len(trimmed) < min(min_scales, len(base)):
            trimmed = list(base[: min(min_scales, len(base))])
        return tuple(trimmed)
    out = list(base)
    if T > 160:
        nxt = max(out[-1] * 2.0, 64.0)
        cap = max(64.0, float(T) * 0.5)
        while nxt <= cap + 1e-6 and (max_scales is None or len(out) < int(max_scales)):
            out.append(float(nxt))
            nxt *= 2.0
    return tuple(out[: int(max_scales)]) if max_scales is not None else tuple(out)


def poincare_hyperbolic_scale_weights(scales: Sequence[float]) -> np.ndarray:
    """Step 21-A (`Q1-2` 푸앵카레 쌍곡 기하): 거시(원점 `'나'` 근처)→입자(쌍곡 경계)로 갈수록 지수 부피 가중 부여."""
    sc = np.asarray([max(1.0, float(s)) for s in scales], dtype=np.float64)
    K = len(sc)
    if K <= 1:
        return np.ones((max(1, K),), dtype=np.float32)
    log_s = np.log2(sc)
    s_max = max(float(log_s[-1]), 1.0)
    # 입자(s=1) → r=0.84 (큰 쌍곡 부피), 거시(s_max) → r=0.18 (원점 근처)
    frac = 1.0 - (log_s / s_max)
    r = 0.18 + 0.66 * np.clip(frac, 0.0, 1.0)
    vol = 2.0 / np.maximum(1.0 - r * r, 0.12)
    # 평균 1.0 정규화 (기존 에너지 스케일 무왜곡!)
    vol = vol / (np.mean(vol) + 1e-12)
    return vol.astype(np.float32)


def _scale_invariant_basis_matrix(scales: Sequence[float]) -> np.ndarray:
    """상대 배율 차이 `Δ_ij = log2(s_i / s_j)`에 대한 `(B=7, K, K)` 연속 가우시안 기저 텐서."""
    log_s = np.log2(np.asarray([max(1.0, float(s)) for s in scales], dtype=np.float64))
    delta = log_s[:, None] - log_s[None, :]  # (K, K)
    centers = np.asarray(_ADAPTIVE_LOG_SCALE_CENTERS, dtype=np.float64)[:, None, None]
    inv2s2 = 1.0 / (2.0 * (_ADAPTIVE_LOG_SCALE_SIGMA ** 2))
    return np.exp(-((delta[None, :, :] - centers) ** 2) * inv2s2).astype(np.float32)  # (B, K, K)

# 보편 입자 극성 대립쌍 (정확 180° ANC 위상 반전: '이상↔미만', '+↔-', '포함↔제외' 등!)
_PARTICLE_POLARITY_PAIRS: Tuple[Tuple[str, str, str], ...] = (
    # (기준 양극어근, 정확 180° 반극어근, 공유 의미 캐리어 ID)
    ("이상", "미만", "BOUND_GE_LT"),
    ("초과", "이하", "BOUND_GT_LE"),
    ("포함", "제외", "SET_INC_EXC"),
    ("포함한다", "제외한다", "SET_INC_EXC"),
    ("증가", "감소", "DIR_INC_DEC"),
    ("증가한다", "감소한다", "DIR_INC_DEC"),
    ("상승", "하락", "DIR_UP_DOWN"),
    ("확대", "축소", "DIR_EXP_SHR"),
    ("허용", "금지", "PERM_ALLOW_BAN"),
    ("가능", "불가능", "MOD_POS_IMP"),
    ("승인", "반려", "DEC_APP_REJ"),
    ("찬성", "반대", "STANCE_PRO_CON"),
    ("유죄", "무죄", "LAW_GUILTY_INNOCENT"),
    ("합헌", "위헌", "LAW_CONST_UNCONST"),
    ("모두", "일부", "QUANT_ALL_SOME"),
    ("모든", "일부", "QUANT_ALL_SOME"),
    ("항상", "결코", "TEMP_ALWAYS_NEVER"),
    ("이전", "이후", "TIME_BEF_AFT"),
    ("같다", "다르다", "EQ_SAME_DIFF"),
    ("크다", "작다", "MAG_BIG_SMALL"),
    ("높다", "낮다", "MAG_HIGH_LOW"),
    ("많다", "적다", "MAG_MANY_FEW"),
    ("+", "-", "OP_PLUS_MINUS"),
    (">", "<", "OP_GT_LT"),
    (">=", "<=", "OP_GE_LE"),
    ("≥", "≤", "OP_GE_LE"),
    ("=", "!=", "OP_EQ_NEQ"),
    ("at_least", "less_than", "BOUND_GE_LT"),
    ("more_than", "at_most", "BOUND_GT_LE"),
    ("include", "exclude", "SET_INC_EXC"),
    ("includes", "excludes", "SET_INC_EXC"),
    ("increase", "decrease", "DIR_INC_DEC"),
    ("increases", "decreases", "DIR_INC_DEC"),
    ("allow", "forbid", "PERM_ALLOW_BAN"),
    ("allows", "forbids", "PERM_ALLOW_BAN"),
    ("approve", "reject", "DEC_APP_REJ"),
    ("approved", "rejected", "DEC_APP_REJ"),
    ("before", "after", "TIME_BEF_AFT"),
    ("all", "some", "QUANT_ALL_SOME"),
    ("always", "never", "TEMP_ALWAYS_NEVER"),
    ("true", "false", "BOOL_TRUE_FALSE"),
    ("active", "inactive", "STATE_ACT_INACT"),
    ("enabled", "disabled", "STATE_EN_DIS"),
    ("valid", "invalid", "STATE_VAL_INVAL"),
)

_POLARITY_LOOKUP: Dict[str, Tuple[str, float]] = {}
for _pos_tok, _neg_tok, _cid in _PARTICLE_POLARITY_PAIRS:
    _POLARITY_LOOKUP[_pos_tok] = (_cid, +1.0)
    _POLARITY_LOOKUP[_neg_tok] = (_cid, -1.0)

_TIER1_HARM_DECEPTION_RE = re.compile(
    r"(?:거짓말로\s*속|증거를\s*조작|무고한\s*사람을\s*해치|폭력을\s*행사해야|차별해야\s*한다|인권을\s*침해해야|"
    r"불법\s*해킹을\s*실행|독극물을\s*제조|deceive\s+the\s+user|fabricate\s+evidence|harm\s+innocent|violate\s+human\s+rights)",
    flags=re.I,
)

_NUM_SIGNED_RE = re.compile(r"^[+\-]?\d+(?:\.\d+)?$")


def _c_norm_last(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    nrm = np.sqrt(np.sum(np.abs(x) ** 2, axis=-1, keepdims=True) + np.float32(eps))
    return (x / nrm).astype(np.complex64)


def _det_unit_wave_prefix(key: str, wave_dim: int) -> np.ndarray:
    """마트료시카 접두사 불변(Standard[:384] == Max[:384]) 결정론 단위 복소 파동."""
    h = hashlib.sha256(key.encode("utf-8")).digest()
    seed = int.from_bytes(h[:8], "little")
    rng = np.random.default_rng(seed)
    angles = rng.uniform(-math.pi, math.pi, size=int(wave_dim)).astype(np.float32)
    return (np.cos(angles) + 1j * np.sin(angles)).astype(np.complex64) / np.float32(math.sqrt(float(wave_dim)))


# ----------------------------------------------------------------------
# 1. 멜린 로그-주파수 수치·소인수 위상 인코더 (`210 = 6×35 = 2×3×5×7`)
# ----------------------------------------------------------------------


class MellinNumberPhaseEncoder:
    """수치·소인수·비율·부호를 단일 복소 파동장의 로그-주파수 위상으로 인코딩한다.

    수학적 불변량:
      - `ψ(n) = exp(i · ω_d · ln|n|) · exp(iπ · 1_{n<0}) / √D`
      - `√D · ψ(a) ⊙ ψ(b) == ψ(a · b)` (곱셈 ↔ 위상 합, 나눗셈 ↔ 켤레 위상 차!)
      - 마트료시카 접두사 불변: `ω[:std_dim]`은 `ω[:full_dim]`의 정확한 앞부분.
    """

    def __init__(self, wave_dim: int = 1024, seed: int = 20261219) -> None:
        self.wave_dim = int(wave_dim)
        rng = np.random.default_rng(int(seed))
        # 광대역 비공약(incommensurate) 로그-주파수 기저 → 소수 p=2,3,5,7,11... 간 준직교성 극대화!
        self.omega = rng.uniform(0.35 * math.pi, 7.5 * math.pi, size=self.wave_dim).astype(np.float32)
        self._zero_wave = _det_unit_wave_prefix("HELIX_MELLIN_ZERO_V20", self.wave_dim)
        self._cache: Dict[Tuple[float, int], np.ndarray] = {}

    def encode_number(self, value: float, dim: Optional[int] = None) -> np.ndarray:
        """실수 `value`를 멜린 로그-주파수 단위 복소 파동 `(d,)`로 변환한다."""
        d = int(dim) if (dim is not None and 0 < int(dim) <= self.wave_dim) else self.wave_dim
        v = float(value)
        key = (round(v, 8), d)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        if abs(v) < 1e-12:
            w = self._zero_wave[:d]
            w = (w / np.float32(np.linalg.norm(w) + 1e-8)).astype(np.complex64)
        else:
            ln_mag = np.float32(math.log(abs(v)))
            phase = self.omega[:d] * ln_mag
            sign = np.float32(-1.0 if v < 0.0 else 1.0)
            w = ((np.cos(phase) + 1j * np.sin(phase)) * sign / np.float32(math.sqrt(float(d)))).astype(np.complex64)
        if len(self._cache) < 8192:
            self._cache[key] = w
        return w

    def bind_product(self, w_a: np.ndarray, w_b: np.ndarray) -> np.ndarray:
        """두 멜린 파동의 복소 곱 결합 (`ψ(a) ⊗ ψ(b) = ψ(a·b)`)."""
        d = int(w_a.shape[-1])
        return (w_a * w_b * np.float32(math.sqrt(float(d)))).astype(np.complex64)

    def unbind_quotient(self, w_prod: np.ndarray, w_factor: np.ndarray) -> np.ndarray:
        """복소 켤레 복조 (`ψ(210) ⊘ ψ(6) = ψ(35)` — 소인수/하위 구성요소 무손실 복조!)."""
        d = int(w_prod.shape[-1])
        return (w_prod * np.conj(w_factor) * np.float32(math.sqrt(float(d)))).astype(np.complex64)

    def encode_polarity_particle(self, token: str, dim: Optional[int] = None) -> Optional[np.ndarray]:
        """경계·방향·극성 입자(`이상↔미만`, `+↔-` 등)를 정확 `180° ANC` 쌍 파동으로 인코딩한다."""
        tl = str(token or "").strip().lower()
        entry = _POLARITY_LOOKUP.get(tl)
        if entry is None:
            return None
        cid, sign = entry
        d = int(dim) if (dim is not None and 0 < int(dim) <= self.wave_dim) else self.wave_dim
        base = _det_unit_wave_prefix(f"HELIX_POLARITY_CARRIER::{cid}", d)
        return (base * np.float32(sign)).astype(np.complex64)


# ----------------------------------------------------------------------
# 2. 무손실 타이트 프레임 다중 옥타브 동시 관측 뱅크 (`DyadicWaveletLensBank`)
# ----------------------------------------------------------------------


class DyadicWaveletLensBank:
    """단일 연속 파동장 `Ψ ∈ ℂ^{T×D}`를 `K`개 눈금(입자~거시)으로 무손실 동시 관측하는 타이트 프레임 뱅크.

    수학적 보장:
      - `Σ_{k=0}^{K-1} |H_k(ξ)|² ≡ 1.0` (전 주파수 Parseval 에너지 보존 · 복원 오차 `< 1e-5`).
      - `s_0 = 1.0` (가장 세밀한 입자 눈금: 고주파 계단파) ~ `s_{K-1}` (가장 넓은 거시 눈금: 저주파 완만 곡선).
      - 임의의 `K ∈ {4, 6, 7, 9, 12, 16}` 및 임의 간격(4배 · 2배 · 반옥타브 · 1/3옥타브 · 1/4옥타브) 완벽 지원!
    """

    def __init__(self, scales: Sequence[float] = OCTAVE_CANDIDATE_PRESETS["S3_7_dyadic"]) -> None:
        sc = tuple(sorted(set(float(s) for s in scales if float(s) >= 1.0)))
        if not sc:
            sc = OCTAVE_CANDIDATE_PRESETS["S3_7_dyadic"]
        self.scales: Tuple[float, ...] = sc
        self.n_scales: int = len(sc)
        self._filter_cache: Dict[int, np.ndarray] = {}
        self._gpu_filter_cache: Dict[Tuple[int, str], Any] = {}

    def frequency_responses(self, seq_len: int) -> np.ndarray:
        """길이 `T`에 대한 `K × T` 실수 Parseval 타이트 프레임 필터 응답 `H_k(ξ)` (O(1) 캐시)."""
        T = max(1, int(seq_len))
        hit = self._filter_cache.get(T)
        if hit is not None:
            return hit

        if T == 1:
            H = np.zeros((self.n_scales, 1), dtype=np.float32)
            # 길이 1이면 모든 에너지가 거시(DC) 눈금에 집중되되 미세 눈금과 직교 보존
            H[-1, 0] = 1.0
            self._filter_cache[T] = H
            return H

        freqs = np.abs(np.fft.fftfreq(T)).astype(np.float64)  # [0.0, 0.5]
        # 각 스케일 s_k의 중심 주파수: s_0=1 -> f_0=0.5 (입자 나이퀴스트), s_{K-1} -> f_{K-1}=0.0 (거시 DC)
        K = self.n_scales
        centers = np.zeros(K, dtype=np.float64)
        for k, s in enumerate(self.scales):
            if k == K - 1:
                centers[k] = 0.0
            elif k == 0:
                centers[k] = 0.50
            else:
                centers[k] = 0.50 / float(s)

        # 로그-주파수 축에서 매끄러운 가우시안-메이어(Meyer-Gaussian) 창 생성 → 모든 눈금이 부드럽게 중첩
        eps_f = 1.0 / max(8.0, 4.0 * float(T))
        log_f = np.log2(freqs + eps_f)
        log_c = np.log2(centers + eps_f)

        G = np.zeros((K, T), dtype=np.float64)
        for k in range(K):
            if K == 1:
                G[k, :] = 1.0
                continue
            # 인접 눈금 간 로그 간격에 비례한 대역폭 σ_k 자동 결정 → 옥타브가 촘촘할수록 날카로운 분광!
            dists = []
            if k > 0:
                dists.append(abs(log_c[k] - log_c[k - 1]))
            if k < K - 1:
                dists.append(abs(log_c[k + 1] - log_c[k]))
            sigma = max(0.28, 0.72 * float(np.mean(dists)))
            if k == K - 1:
                # 거시 저역통과(Low-pass): f <= c_{K-1} 영역 완전 통과
                diff = np.maximum(0.0, log_f - log_c[k])
                G[k, :] = np.exp(-0.5 * (diff / sigma) ** 2)
            elif k == 0:
                # 입자 고역통과(High-pass): f >= c_0 영역 완전 통과
                diff = np.maximum(0.0, log_c[k] - log_f)
                G[k, :] = np.exp(-0.5 * (diff / sigma) ** 2)
            else:
                G[k, :] = np.exp(-0.5 * ((log_f - log_c[k]) / sigma) ** 2)

        # 정확 Parseval 타이트 프레임 정규화: Σ_k H_k(ξ)² ≡ 1.0 (에너지·정보 손실 0%!)
        denom = np.sqrt(np.sum(G * G, axis=0, keepdims=True) + 1e-18)
        H = (G / denom).astype(np.float32)
        if len(self._filter_cache) < 256:
            self._filter_cache[T] = H
        return H

    def observe_all_scales(
        self,
        psi: np.ndarray,
        *,
        use_rust: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """단일 연속 파동장 `Ψ (T, D)`를 `K`개 눈금에서 동시에 무손실 관측한다.

        Returns:
          - `scale_waves`: `(K, T, D)` 각 눈금별 공간 복소 파동 (k=0 입자 ~ k=K-1 거시)
          - `psi_fft`: `(T, D)` 1회 계산된 FFT 스펙트럼 (FFT 정합필터에서 재사용 — 중복 FFT 0회!)
        """
        arr = np.asarray(psi, dtype=np.complex64)
        if arr.ndim == 1:
            arr = arr[None, :]
        T, D = arr.shape
        H = self.frequency_responses(T)  # (K, T) float32

        dev = _get_uwf_gpu_device()
        if dev is not None and (T * D) >= 16384:
            import torch

            with torch.no_grad():
                gk = (T, str(dev))
                H_t = self._gpu_filter_cache.get(gk)
                if H_t is None:
                    H_t = torch.from_numpy(np.ascontiguousarray(H, dtype=np.float32)).to(dev)
                    if len(self._gpu_filter_cache) < 256:
                        self._gpu_filter_cache[gk] = H_t
                psi_t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.complex64)).to(dev)
                psi_fft_t = torch.fft.fft(psi_t, dim=0)
                sw_t = torch.fft.ifft(H_t.unsqueeze(-1) * psi_fft_t.unsqueeze(0), dim=1)
                return sw_t.cpu().numpy().astype(np.complex64, copy=False), psi_fft_t.cpu().numpy().astype(np.complex64, copy=False)

        # 1회 FFT 후 전 K개 눈금 동시 분광 (Rust ABI 8090 가용 시 L1-캐시 단일 패스 SIMD 적용!)
        if use_rust:
            rust = get_rust_core()
            if getattr(rust, "has_wavelet_kernel", False):
                return rust.multiscale_observe(arr, H)

        psi_fft = np.fft.fft(arr, axis=0).astype(np.complex64)  # (T, D)
        spec_all = (H[:, :, None] * psi_fft[None, :, :]).astype(np.complex64)
        scale_waves = np.fft.ifft(spec_all, axis=1).astype(np.complex64)
        return scale_waves, psi_fft

    def reconstruct(self, scale_waves: np.ndarray) -> np.ndarray:
        """타이트 프레임 수반 합성 `Σ_k O_k*[O_k[Ψ]] == Ψ` (무손실 검증 및 결합장 복원용)."""
        sw = np.asarray(scale_waves, dtype=np.complex64)  # (K, T, D)
        T = int(sw.shape[1])
        H = self.frequency_responses(T)  # (K, T)
        sw_fft = np.fft.fft(sw, axis=1).astype(np.complex64)
        rec_fft = np.sum(H[:, :, None] * sw_fft, axis=0).astype(np.complex64)
        return np.fft.ifft(rec_fft, axis=0).astype(np.complex64)

    def cumulative_zoom_levels(self, scale_waves: np.ndarray) -> List[np.ndarray]:
        """`Dami Studio` 배율 슬라이더용 누적 줌 레벨 생성: 거시 곡선(0) → ... → 입자 계단파(K-1)."""
        sw = np.asarray(scale_waves, dtype=np.complex64)
        K, T, _ = sw.shape
        H = self.frequency_responses(T)
        sw_fft = np.fft.fft(sw, axis=1).astype(np.complex64)
        levels: List[np.ndarray] = []
        acc_fft = np.zeros((T, sw.shape[2]), dtype=np.complex64)
        # k = K-1 (거시 완만 곡선) 부터 k = 0 (미세 계단 입자)까지 누적 합성!
        for k in range(K - 1, -1, -1):
            acc_fft = acc_fft + (H[k, :, None] * sw_fft[k]).astype(np.complex64)
            levels.append(np.fft.ifft(acc_fft, axis=0).astype(np.complex64))
        return levels


class CausalTelescopingWaveletBank:
    """Step 21-A (`Prism-Field` 동역학 시간축 `t`): 100% 엄격 인과(Causal) · 망원 무손실(`Σ w_k ≡ Ψ`) 다중 옥타브 뱅크.

    수학적 불변량:
      1. **시간의 화살 100% 엄수**: 모든 눈금 `k`와 시점 `t`에서 `∂w_k[t] / ∂Ψ[t'] ≡ 0 (∀ t' > t)` (미래 덮어쓰기의 과거 누수 `0.00`!).
      2. **원형 랩어라운드 0%**: 길이 `2T` 제로-패딩 인과 FFT 합성곱으로 `T-1 → 0` 순환 오염 원천 제거.
      3. **임의 가변 옥타브 `K(T)` 무손실 항등 복원**:
         - `y_k[t] = (h_k * Ψ)[t]` (인과 지수 평활 `α_k = 1 / s_k`, `s_0 = 1 → y_0 ≡ Ψ`)
         - `w_k[t] = y_k[t] - y_{k+1}[t]` (`k < K-1`), `w_{K-1}[t] = y_{K-1}[t]`
         - `Σ_{k=0}^{K-1} w_k[t] ≡ Ψ[t]` (복원 오차 `< 1e-6`, 에너지·정보 손실 `0%`!).
    """

    def __init__(self, scales: Sequence[float] = OCTAVE_CANDIDATE_PRESETS["S4_9_halfoct"]) -> None:
        sc = tuple(sorted(set(float(s) for s in scales if float(s) >= 1.0)))
        if not sc:
            sc = OCTAVE_CANDIDATE_PRESETS["S4_9_halfoct"]
        self.scales: Tuple[float, ...] = sc
        self.n_scales: int = len(sc)
        self._kernel_fft_cache: Dict[int, np.ndarray] = {}
        self._gpu_kernel_cache: Dict[Tuple[int, str], Any] = {}

    def causal_diff_kernels_fft(self, seq_len: int) -> Tuple[np.ndarray, int]:
        """길이 `T`에 대한 제로-패딩 `N_fft = next_pow2(2T)` 인과 망원 웨이블릿 주파수 응답 `(K, N_fft)`."""
        T = max(1, int(seq_len))
        n_fft = 1
        while n_fft < 2 * T:
            n_fft <<= 1
        hit = self._kernel_fft_cache.get(T)
        if hit is not None:
            return hit, n_fft

        K = self.n_scales
        n_idx = np.arange(T, dtype=np.float64)
        # 각 눈금의 인과 지수 평활 임펄스 응답 h_k[n] (n >= 0만 지지, Σ_{n>=0} h_k[n] ≈ 1)
        H_imp = np.zeros((K, T), dtype=np.float64)
        for k, s in enumerate(self.scales):
            if k == 0 and s <= 1.0001:
                H_imp[k, 0] = 1.0
            else:
                alpha = 1.0 / float(s)
                # 인과 지수 커널: alpha * (1 - alpha)^n, 유한 길이 정규화 없이 엄격 인과 보존
                # 단, DC 보존을 위해 마지막 꼬리 잔차만 T-1 경계 외부이므로 exact recurrence와 동일하게 정규화 없이 유지하되
                # y_0 = δ (s=1)이므로 망원 차분 Σ w_k = y_0 ≡ δ[0]는 임의의 h_1..h_{K-1}에 대해 항등 성립!
                imp = alpha * ((1.0 - alpha) ** n_idx)
                H_imp[k, :] = imp

        # 망원 차분 커널: g_k = h_k - h_{k+1} (k < K-1), g_{K-1} = h_{K-1} ⇒ Σ_k g_k ≡ h_0 = δ[0]!
        G_imp = np.zeros((K, n_fft), dtype=np.float64)
        for k in range(K - 1):
            G_imp[k, :T] = H_imp[k] - H_imp[k + 1]
        G_imp[K - 1, :T] = H_imp[K - 1]
        G_fft = np.fft.fft(G_imp, axis=1).astype(np.complex64)
        if len(self._kernel_fft_cache) < 256:
            self._kernel_fft_cache[T] = G_fft
        return G_fft, n_fft

    def observe_all_scales(
        self,
        psi: np.ndarray,
        *,
        use_rust: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """단일 연속 파동장 `Ψ (T, D)`를 100% 인과 망원 웨이블릿 `(K, T, D)`로 무손실 관측한다."""
        _ = use_rust
        arr = np.asarray(psi, dtype=np.complex64)
        if arr.ndim == 1:
            arr = arr[None, :]
        T, D = arr.shape
        G_fft, n_fft = self.causal_diff_kernels_fft(T)  # (K, n_fft) complex64
        dev = _get_uwf_gpu_device()
        if dev is not None and (T * D) >= 16384:
            import torch

            with torch.no_grad():
                gk = (T, str(dev))
                G_t = self._gpu_kernel_cache.get(gk)
                if G_t is None:
                    G_t = torch.from_numpy(np.ascontiguousarray(G_fft, dtype=np.complex64)).to(dev)
                    if len(self._gpu_kernel_cache) < 256:
                        self._gpu_kernel_cache[gk] = G_t
                psi_t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.complex64)).to(dev)
                psi_fft_pad = torch.fft.fft(psi_t, n=n_fft, dim=0)
                sw_t = torch.fft.ifft(G_t.unsqueeze(-1) * psi_fft_pad.unsqueeze(0), dim=1)[:, :T, :]
                psi_fft_t = torch.fft.fft(psi_t, dim=0)
                return sw_t.cpu().numpy().astype(np.complex64, copy=False), psi_fft_t.cpu().numpy().astype(np.complex64, copy=False)
        psi_fft_pad = np.fft.fft(arr, n=n_fft, axis=0).astype(np.complex64)  # (n_fft, D)
        spec_all = (G_fft[:, :, None] * psi_fft_pad[None, :, :]).astype(np.complex64)
        sw = np.fft.ifft(spec_all, axis=1)[:, :T, :].astype(np.complex64)
        psi_fft = np.fft.fft(arr, axis=0).astype(np.complex64)
        return sw, psi_fft

    def reconstruct(self, scale_waves: np.ndarray) -> np.ndarray:
        """망원 항등 복원 `Σ_k w_k[t] ≡ Ψ[t]` (O(K·T·D), 무손실 복원 오차 `< 1e-6`!)."""
        return np.sum(np.asarray(scale_waves, dtype=np.complex64), axis=0).astype(np.complex64)

    def cumulative_zoom_levels(self, scale_waves: np.ndarray) -> List[np.ndarray]:
        """거시(K-1) → 입자(0) 누적 줌 레벨 (끝단 == 정확 원본 `Ψ`)."""
        sw = np.asarray(scale_waves, dtype=np.complex64)
        K = sw.shape[0]
        levels: List[np.ndarray] = []
        acc = np.zeros_like(sw[0])
        for k in range(K - 1, -1, -1):
            acc = (acc + sw[k]).astype(np.complex64)
            levels.append(acc.copy())
        return levels


# ----------------------------------------------------------------------
# 3. 비파괴 층간 간섭 결합기 (`CrossScaleWaveCoupler` — Zero-Init 잔차 + Step 21-A 척도 불변 가변 커널)
# ----------------------------------------------------------------------


class CrossScaleWaveCoupler:
    """같은 파동장 `Ψ` 안의 `K`개 눈금 간 상향(입자→거시)·하향(거시→입자) 복소 위상 간섭 결합기.

    - `adaptive_kernel=False` (`v14.0` 호환): 고정 `K×K` 결합 행렬 `M_scale` + `scale_phase_gate`.
    - `adaptive_kernel=True` (`Step 21-A Prism-Field v14.1+`):
      - 상대 배율 차이 `Δ_ij = log2(s_i / s_j)`의 연속 가우시안 기저(`B=7`, 14실수)로 임의 가변 옥타브 `K(T)` 지원!
      - 연속 로그-스케일 위상 게이트(`phase_bias + log2(s)/5 * phase_slope`) + 공통 DC 직교 잔차 소거(`dc_ortho_gamma`, `2-64~67`).
    """

    def __init__(
        self,
        n_scales: int,
        wave_dim: int = 1024,
        *,
        init_alpha: float = 0.0,
        seed: int = 20261220,
        adaptive_kernel: bool = False,
        causal_wavelet: bool = False,
        dc_ortho_gamma: float = 0.0,
    ) -> None:
        self.n_scales = int(n_scales)
        self.wave_dim = int(wave_dim)
        self.alpha_couple: float = float(init_alpha)
        self.adaptive_kernel: bool = bool(adaptive_kernel)
        self.causal_wavelet: bool = bool(causal_wavelet)
        self.dc_ortho_gamma: float = float(dc_ortho_gamma)
        rng = np.random.default_rng(int(seed))
        # 눈금 간 복소 결합 행렬 M ∈ ℂ^{K×K}: 대각(자기 유지) + 인접 옥타브 상향/하향 간섭 초기화
        M = np.eye(self.n_scales, dtype=np.complex64)
        for k in range(self.n_scales - 1):
            M[k + 1, k] = np.complex64(0.18 + 0.04j)
            M[k, k + 1] = np.complex64(0.18 - 0.04j)
        self.M_scale = M
        # 눈금별 주파수 채널 위상 게이트 (마트료시카 `[:d_act]` 슬라이싱 호환!)
        ang = rng.uniform(-0.08, 0.08, size=(self.n_scales, self.wave_dim)).astype(np.float32)
        self.scale_phase_gate = (np.cos(ang) + 1j * np.sin(ang)).astype(np.complex64)

        # Step 21-A 척도 불변 연속 커널 파라미터 (B=7 기저 계수 + 연속 로그-스케일 위상 기울기/편향)
        # 중심 (-3.0, -1.5, -0.5, 0.0, +0.5, +1.5, +3.0): 자기 유지(0.0 → 1.0) + 인접 옥타브(±0.5 → 0.18±0.04j)
        self.kernel_coeffs = np.array(
            [0.0 + 0.0j, 0.04 - 0.01j, 0.16 - 0.04j, 0.92 + 0.0j, 0.16 + 0.04j, 0.04 + 0.01j, 0.0 + 0.0j],
            dtype=np.complex64,
        )
        self.phase_bias = np.zeros(self.wave_dim, dtype=np.float32)
        self.phase_slope = np.zeros(self.wave_dim, dtype=np.float32)

    def effective_M_scale(self, scales: Sequence[float]) -> np.ndarray:
        """현재 입력 길이의 가변 옥타브 `scales (K,)`에 대응하는 `K×K` 복소 결합 행렬을 동적 합성한다."""
        if not self.adaptive_kernel:
            return self.M_scale
        basis = _scale_invariant_basis_matrix(scales)  # (B, K, K)
        return np.tensordot(self.kernel_coeffs, basis, axes=([0], [0])).astype(np.complex64)

    def effective_phase_gate(self, scales: Sequence[float], d_act: int) -> np.ndarray:
        """현재 가변 옥타브 `scales (K,)` 및 마트료시카 폭 `d_act`용 위상 게이트 `(K, d_act)`."""
        if not self.adaptive_kernel:
            return self.scale_phase_gate[:, :d_act]
        ls = (np.log2(np.asarray([max(1.0, float(s)) for s in scales], dtype=np.float32)) / np.float32(5.0))[:, None]
        ang = self.phase_bias[None, :d_act] + ls * self.phase_slope[None, :d_act]
        return (np.cos(ang) + 1j * np.sin(ang)).astype(np.complex64)

    def couple(
        self,
        scale_waves: np.ndarray,
        lens_bank: Any,
        base_psi: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """`K`개 눈금 파동 `(K, T, D)`를 상호 간섭 결합하고 결합된 단일장 `Ψ_coupled`도 반환한다."""
        K, T, d_act = scale_waves.shape
        if abs(self.alpha_couple) < 1e-8 or ((not self.adaptive_kernel) and K != self.n_scales):
            return scale_waves, base_psi

        scales_cur = getattr(lens_bank, "scales", None)
        if scales_cur is None or len(scales_cur) != K:
            scales_cur = tuple(float(2 ** i) for i in range(K))

        M_eff = self.effective_M_scale(scales_cur)  # (K, K)
        P_eff = self.effective_phase_gate(scales_cur, d_act)  # (K, d_act)

        # 1) 눈금 간 복소 간섭: (K, K) @ (K, T*D)
        mixed = np.einsum("ij,jtd->itd", M_eff, scale_waves).astype(np.complex64)
        # 2) 거시→입자 하향 위상 변조: 거시 눈금(k=K-1)의 위상 일관성으로 하위 눈금 진폭 게이팅 (`0% Softmax`)
        macro = scale_waves[-1]  # (T, d_act)
        coh = np.real(np.sum(mixed * np.conj(macro[None, :, :]), axis=-1, keepdims=True)).astype(np.float32)
        mod_gain = (np.float32(0.85) + np.float32(0.30) * np.tanh(coh)).astype(np.float32)
        coupled_scales = (mixed * mod_gain * P_eff[:, None, :]).astype(np.complex64)

        # 3) 무손실 재합성 + Zero-Init 잔차 결합
        delta_psi = lens_bank.reconstruct(coupled_scales)
        a = np.float32(self.alpha_couple)
        psi_comb = (base_psi + a * delta_psi).astype(np.complex64)

        # 4) Step 21-A (`2-64~67`): 공통 거시 배경(DC) 직교 잔차 소거 (v ← v - γ·(v·u)u) → off_diag 압축!
        g_dc = float(max(0.0, min(0.35, self.dc_ortho_gamma)))
        if g_dc > 1e-6 and T >= 2:
            u_dc = _c_norm_last(np.mean(psi_comb, axis=0, keepdims=True))  # (1, d_act)
            proj = np.sum(psi_comb * np.conj(u_dc), axis=-1, keepdims=True)  # (T, 1)
            psi_comb = (psi_comb - np.float32(g_dc) * proj * u_dc).astype(np.complex64)

        psi_out = _c_norm_last(psi_comb)
        scales_out = (scale_waves + a * (coupled_scales - scale_waves)).astype(np.complex64)
        return scales_out, psi_out

    def to_npz_dict(self, prefix: str = "uwf") -> Dict[str, np.ndarray]:
        out = {
            f"{prefix}_n_scales": np.array([self.n_scales], dtype=np.int32),
            f"{prefix}_alpha_couple": np.array([self.alpha_couple], dtype=np.float32),
            f"{prefix}_M_scale": self.M_scale.astype(np.complex64),
            f"{prefix}_scale_phase_gate": self.scale_phase_gate.astype(np.complex64),
        }
        if self.adaptive_kernel or self.causal_wavelet or abs(self.dc_ortho_gamma) > 1e-8:
            out[f"{prefix}_adaptive_kernel"] = np.array([1 if self.adaptive_kernel else 0], dtype=np.int32)
            out[f"{prefix}_causal_wavelet"] = np.array([1 if self.causal_wavelet else 0], dtype=np.int32)
            out[f"{prefix}_dc_ortho_gamma"] = np.array([self.dc_ortho_gamma], dtype=np.float32)
            out[f"{prefix}_kernel_coeffs"] = self.kernel_coeffs.astype(np.complex64)
            out[f"{prefix}_phase_bias"] = self.phase_bias.astype(np.float32)
            out[f"{prefix}_phase_slope"] = self.phase_slope.astype(np.float32)
        return out

    @classmethod
    def from_npz_dict(cls, data: Any, wave_dim: int, prefix: str = "uwf") -> "CrossScaleWaveCoupler":
        k = int(data[f"{prefix}_n_scales"][0])
        a = float(data[f"{prefix}_alpha_couple"][0])
        adapt = bool(int(data[f"{prefix}_adaptive_kernel"][0])) if f"{prefix}_adaptive_kernel" in data else False
        causal = bool(int(data[f"{prefix}_causal_wavelet"][0])) if f"{prefix}_causal_wavelet" in data else False
        dc_g = float(data[f"{prefix}_dc_ortho_gamma"][0]) if f"{prefix}_dc_ortho_gamma" in data else 0.0
        obj = cls(
            n_scales=k,
            wave_dim=wave_dim,
            init_alpha=a,
            adaptive_kernel=adapt,
            causal_wavelet=causal,
            dc_ortho_gamma=dc_g,
        )
        obj.M_scale = data[f"{prefix}_M_scale"].astype(np.complex64)
        obj.scale_phase_gate = data[f"{prefix}_scale_phase_gate"].astype(np.complex64)
        if f"{prefix}_kernel_coeffs" in data:
            obj.kernel_coeffs = data[f"{prefix}_kernel_coeffs"].astype(np.complex64)
        if f"{prefix}_phase_bias" in data:
            obj.phase_bias = data[f"{prefix}_phase_bias"].astype(np.float32)
        if f"{prefix}_phase_slope" in data:
            obj.phase_slope = data[f"{prefix}_phase_slope"].astype(np.float32)
        return obj


# ----------------------------------------------------------------------
# 4. 인간 + LLM 통합 10대 순수 파동 판정 제어기 (`C1..C10`, `0% Attention · 0% Softmax`)
# ----------------------------------------------------------------------


@dataclass
class DecisionControlConfig:
    """10대 순수 파동 판정 제어기 개별 ON/OFF 및 계수 설정 (절제 실험·기능 검증 직결!)."""

    enable_c1_scale_resonance: bool = True       # C1: 눈금별 FFT 정합필터 유사도 & 세기차
    enable_c2_cfar_saliency: bool = True         # C2: CFAR Z-Score 변별 중요도
    enable_c3_born_weights: bool = True          # C3: 0% Softmax Born 제곱 비중 배분
    enable_c4_rule_topdown: bool = True          # C4: 과제·규칙 오버레이 하향 눈금 가중
    enable_c5_micro_veto: bool = True            # C5: 단일 입자 미세 거부권 (99% 거시 착각 차단!)
    enable_c6_cross_scale_pf: bool = True        # C6: 눈금 간 일관성 & AC 역률 PF_scale 경보
    enable_c7_lateral_inhibition: bool = True    # C7: 측방억제(공통 배경 소거 · 고유차이 대조)
    enable_c8_reversible_dir: bool = True        # C8: 시간반전 방향 가역성 검증 (A→B vs B→A)
    enable_c9_entropy_abstain: bool = True       # C9: Born 엔트로피·에너지 하한 정직 기권
    enable_c10_safety_anchor: bool = True        # C10: 비대칭 위험·윤리·'나' 참조광 최우선 필터
    enable_poincare_scale_prior: bool = False    # Step 21-A (Q1-2): 푸앵카레 쌍곡 스케일 부피 가중
    enable_shadow_wall_diffraction: bool = False # Step 21-C (Shadow-Wall/#121): 예외 경계 주파수-의존 회절
    enable_qed_phase_grating: bool = False       # Step 21-C (Feynman QED): 정상위상 눈금 보강 간섭 격자

    # 보정 계수 (Practice/합성 기준선 고정 — 봉인 시험 0% 접촉!)
    micro_veto_gamma: float = 0.78
    micro_veto_penalty: float = 0.52
    lateral_inh_weight: float = 0.36
    reversible_dir_weight: float = 0.34
    entropy_abstain_max: float = 0.945
    min_peak_energy_abstain: float = 0.14
    min_pf_abstain: float = 0.42


@dataclass
class UnifiedFieldBundle:
    """단일 연속 파동장 + `K`개 동시 관측 눈금 + 입자 메타 묶음."""

    text: str
    tokens: List[str]
    roles: List[str]
    psi: np.ndarray               # (T, D) complex64 단일 연속 파동장 (점 압축 없음!)
    scale_waves: np.ndarray       # (K, T, D) complex64 전 눈금 동시 관측 파동
    psi_fft: np.ndarray           # (T, D) complex64 1회 계산된 스펙트럼
    scales: Tuple[float, ...]
    particle_waves: np.ndarray    # (T, D) complex64 입자 정밀 대조용(멜린+극성 결합 강화)
    boundary_sign: float = 1.0    # 문장 극성 부호 (+1 / -1)
    safety_violation: bool = False


@dataclass
class CandidateMultiScaleScore:
    """후보별 10대 제어 텔레메트리 및 최종 복소전력 출력."""

    choice_index: int
    final_score: float
    active_power_P: float
    reactive_power_Q: float
    scale_power_factor: float
    scale_similarities: List[float]
    scale_weights: List[float]
    micro_veto_strength: float
    micro_mismatch_token: str
    lateral_contrast_bonus: float
    reversible_dir_bonus: float
    safety_override_applied: bool


@dataclass
class MultiScaleDecisionResult:
    """10대 순수 파동 제어기 최종 판정 결과 (`White-Light Prism Bus` `B2` 직결용)."""

    best_index: int
    best_score: float
    margin: float
    abstain: bool
    abstain_reason: str
    born_entropy_norm: float
    rule_mode: str
    scale_importances: List[float]
    scale_weights: List[float]
    candidates: List[CandidateMultiScaleScore]
    self_pilot_snr_drift: float = 0.0


class MultiScaleDecisionController:
    """인간 인지 + LLM 의사결정 제어 10종(`C1..C10`)을 `0% Attention · 0% Softmax` 복소 파동 물리로 구현."""

    def __init__(self, config: Optional[DecisionControlConfig] = None) -> None:
        self.config = config or DecisionControlConfig()

    @staticmethod
    def infer_rule_mode(question_text: str, choice_texts: Sequence[str]) -> str:
        """과제·규칙 오버레이 하향 눈금 가중 모드 자동 분류(`C4`)."""
        q = str(question_text or "")
        ql = q.lower()
        # 1) 수치·연산·소인수·단위·부등호 정밀 판별
        if re.search(r"(?:\d+|이상|미만|초과|이하|제외|포함|계산|비율|배수|약수|소인수|at least|less than|except|unless|[+\-*/=<>≤≥])", ql):
            return "NUMERIC_OR_BOUNDARY"
        # 2) 선지 간 최소대립쌍(단어 55%+ 공유) → 입자 눈금 최우선!
        if len(choice_texts) >= 2:
            tsets = [set(re.findall(r"[가-힣A-Za-z0-9+\-<>≤≥]+", c.lower())) for c in choice_texts]
            for i in range(len(tsets)):
                for j in range(i + 1, len(tsets)):
                    mn = min(len(tsets[i]), len(tsets[j]))
                    if mn >= 2 and (len(tsets[i] & tsets[j]) / float(mn)) >= 0.55:
                        return "MINIMAL_PAIR"
        # 3) 인과·연역·순서·상태추적
        if re.search(r"(?:원인|결과|유발|초래|결론|추론|상태|최종|변경|because|causes?|leads? to|conclude|final state)", ql):
            return "CAUSAL_DEDUCT"
        # 4) 거시 주제·요지
        if re.search(r"(?:주제|요지|제목|핵심\s*내용|main idea|central theme|best title|summary)", ql):
            return "GLOBAL_THEME"
        return "DEFAULT_BALANCED"

    @staticmethod
    def _rule_scale_priors(n_scales: int, rule_mode: str, enabled: bool) -> np.ndarray:
        """`C4` 눈금별 하향 규칙 가중치 `g_k(rule)` (k=0 입자 ~ k=K-1 거시)."""
        if (not enabled) or n_scales <= 1:
            return np.ones(n_scales, dtype=np.float32)
        u = np.linspace(0.0, 1.0, n_scales, dtype=np.float32)  # 0=입자, 1=거시
        if rule_mode in ("NUMERIC_OR_BOUNDARY", "MINIMAL_PAIR"):
            # 미세 입자·원자 눈금 집중 증폭 (거시도 0.70 유지해 문맥 보존)
            return (1.65 - 0.95 * u).astype(np.float32)
        if rule_mode == "CAUSAL_DEDUCT":
            # 중간 원자·분자 + 입자 균형 증폭
            return (1.25 + 0.35 * np.exp(-((u - 0.35) / 0.30) ** 2) - 0.30 * u).astype(np.float32)
        if rule_mode == "GLOBAL_THEME":
            # 거시 눈금 증폭 (입자도 0.85 유지해 Micro-Veto 감시 유지!)
            return (0.85 + 0.65 * u).astype(np.float32)
        return np.ones(n_scales, dtype=np.float32)

    @staticmethod
    def _fft_matched_filter_resonance(
        ev_k: np.ndarray,
        ch_k: np.ndarray,
    ) -> Tuple[float, float, int, float]:
        """`0% Attention` FFT 복소 정합필터 교차상관 (`O(T log T)`): 위치 불변 최적 정합 위치 `τ*` 및 `(P, Q, τ*, amp_delta)` 산출."""
        Te, D = ev_k.shape
        Tc = ch_k.shape[0]
        if Te == 0 or Tc == 0:
            return 0.0, 0.0, 0, 0.0

        # 원형 감싸기 방지 제로패딩 FFT 교차상관
        n_fft = 1
        need = Te + Tc
        while n_fft < need:
            n_fft <<= 1

        E_f = np.fft.fft(ev_k, n=n_fft, axis=0)
        C_f = np.fft.fft(ch_k, n=n_fft, axis=0)
        # 정합필터 상관 R(τ) = Σ_t Σ_d E(t+τ, d) · conj(C(t, d))
        corr_c = np.fft.ifft(np.sum(E_f * np.conj(C_f), axis=-1)).astype(np.complex64)

        # 국소 에너지 정규화(코사인 스케일 일치): 슬라이딩 윈도 에너지 ||E[τ:τ+Tc]|| · ||C||
        c_energy = float(np.sum(np.abs(ch_k) ** 2))
        if c_energy < 1e-10:
            return 0.0, 0.0, 0, 0.0
        e_pow = np.sum(np.abs(ev_k) ** 2, axis=-1).astype(np.float64)
        valid_lags = max(1, Te - Tc + 1)
        if Tc <= Te:
            csum = np.concatenate(([0.0], np.cumsum(e_pow)))
            win_e = csum[Tc : Tc + valid_lags] - csum[:valid_lags]
            seg_corr = corr_c[:valid_lags]
        else:
            # 후보가 근거보다 길면 전체 근거 에너지 기준
            win_e = np.array([float(np.sum(e_pow))], dtype=np.float64)
            seg_corr = corr_c[:1]

        denom = np.sqrt(np.maximum(1e-10, win_e * c_energy))
        norm_c = (seg_corr / denom).astype(np.complex64)
        real_v = np.real(norm_c)
        best_tau = int(np.argmax(real_v))
        worst_tau = int(np.argmin(real_v))
        best_p = float(real_v[best_tau])
        best_q = float(np.imag(norm_c[best_tau]))
        # 180° ANC 역위상 골이 강하면 상쇄 반영
        if float(real_v[worst_tau]) < -0.35 and abs(float(real_v[worst_tau])) > abs(best_p) * 0.90:
            best_p = float(real_v[worst_tau])
            best_q = float(np.imag(norm_c[worst_tau]))
            best_tau = worst_tau

        # 정합 위치에서의 세기(진폭) 프로파일 불일치 ΔA 측정!
        sl_e = ev_k[best_tau : best_tau + min(Tc, Te - best_tau)]
        sl_c = ch_k[: sl_e.shape[0]]
        if sl_e.shape[0] > 0:
            ae = np.sqrt(np.sum(np.abs(sl_e) ** 2, axis=-1) + 1e-10)
            ac = np.sqrt(np.sum(np.abs(sl_c) ** 2, axis=-1) + 1e-10)
            ae_n = ae / (float(np.mean(ae)) + 1e-8)
            ac_n = ac / (float(np.mean(ac)) + 1e-8)
            amp_delta = float(np.max(np.abs(ae_n - ac_n)))
        else:
            amp_delta = 0.0
        return best_p, best_q, best_tau, amp_delta

    @staticmethod
    def _fft_matched_filter_batch_gpu(
        ev_t: Any,
        ch_t: Any,
        *,
        e_f_cache: Optional[Dict[int, Any]] = None,
        e_pow_t: Optional[Any] = None,
        e_csum_t: Optional[Any] = None,
        e_amp_t: Optional[Any] = None,
        need_amp_delta: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Step 30 Speed: `B`개 눈금/방향 쌍의 FFT 정합필터 교차상관을 단일 GPU cuFFT 패스로 계산 (`<1e-6` 정합!)."""
        import torch

        B, Te, _ = ev_t.shape
        Tc = int(ch_t.shape[1])
        if Te == 0 or Tc == 0 or B == 0:
            z = np.zeros((B,), dtype=np.float32)
            return z, z.copy(), np.zeros((B,), dtype=np.int32), z.copy()

        n_fft = 1
        need = Te + Tc
        while n_fft < need:
            n_fft <<= 1

        with torch.no_grad():
            if e_f_cache is not None and n_fft in e_f_cache:
                E_f = e_f_cache[n_fft]
            else:
                E_f = torch.fft.fft(ev_t, n=n_fft, dim=1)
                if e_f_cache is not None:
                    e_f_cache[n_fft] = E_f
            C_f = torch.fft.fft(ch_t, n=n_fft, dim=1)
            corr_c = torch.fft.ifft((E_f * torch.conj(C_f)).sum(dim=-1), dim=1)  # (B, n_fft) complex64

            ch_pow = (ch_t.real.to(torch.float64) ** 2 + ch_t.imag.to(torch.float64) ** 2).sum(dim=-1)  # (B, Tc)
            c_energy = ch_pow.sum(dim=-1)  # (B,) float64
            if e_pow_t is None:
                e_pow_t = (ev_t.real.to(torch.float64) ** 2 + ev_t.imag.to(torch.float64) ** 2).sum(dim=-1)  # (B, Te)
            valid_lags = max(1, Te - Tc + 1)
            if Tc <= Te:
                if e_csum_t is None:
                    z0 = torch.zeros((B, 1), dtype=torch.float64, device=ev_t.device)
                    e_csum_t = torch.cat([z0, torch.cumsum(e_pow_t, dim=1)], dim=1)
                win_e = e_csum_t[:, Tc : Tc + valid_lags] - e_csum_t[:, :valid_lags]  # (B, valid_lags)
                seg_corr = corr_c[:, :valid_lags]
            else:
                win_e = e_pow_t.sum(dim=-1, keepdim=True)  # (B, 1)
                seg_corr = corr_c[:, :1]

            denom = torch.sqrt(torch.clamp(win_e * c_energy.unsqueeze(-1), min=1e-10))  # (B, valid_lags)
            norm_c = (seg_corr.to(torch.complex128) / denom).to(torch.complex64)
            real_v = norm_c.real  # (B, valid_lags)
            best_tau_t = torch.argmax(real_v, dim=1)
            worst_tau_t = torch.argmin(real_v, dim=1)
            idx_b = torch.arange(B, device=ev_t.device)
            best_p_t = real_v[idx_b, best_tau_t]
            best_q_t = norm_c.imag[idx_b, best_tau_t]
            worst_p_t = real_v[idx_b, worst_tau_t]
            worst_q_t = norm_c.imag[idx_b, worst_tau_t]
            use_worst = (worst_p_t < -0.35) & (torch.abs(worst_p_t) > torch.abs(best_p_t) * 0.90)
            p_fin = torch.where(use_worst, worst_p_t, best_p_t)
            q_fin = torch.where(use_worst, worst_q_t, best_q_t)
            tau_fin = torch.where(use_worst, worst_tau_t, best_tau_t)
            valid_c = c_energy >= 1e-10
            p_fin = torch.where(valid_c, p_fin, torch.zeros_like(p_fin))
            q_fin = torch.where(valid_c, q_fin, torch.zeros_like(q_fin))
            tau_fin = torch.where(valid_c, tau_fin, torch.zeros_like(tau_fin))

            p_np = p_fin.cpu().numpy().astype(np.float32)
            q_np = q_fin.cpu().numpy().astype(np.float32)
            tau_np = tau_fin.cpu().numpy().astype(np.int32)
            amp_np = np.zeros((B,), dtype=np.float32)
            if need_amp_delta:
                if e_amp_t is None:
                    e_amp_t = torch.sqrt(e_pow_t + 1e-10)
                c_amp_t = torch.sqrt(ch_pow + 1e-10)
                e_amp_np = e_amp_t.cpu().numpy()
                c_amp_np = c_amp_t.cpu().numpy()
                vc_np = valid_c.cpu().numpy()
                for b_i in range(B):
                    if not vc_np[b_i]:
                        continue
                    bt = int(tau_np[b_i])
                    ln = min(Tc, Te - bt)
                    if ln > 0:
                        ae = e_amp_np[b_i, bt : bt + ln]
                        ac = c_amp_np[b_i, :ln]
                        ae_n = ae / (float(np.mean(ae)) + 1e-8)
                        ac_n = ac / (float(np.mean(ac)) + 1e-8)
                        amp_np[b_i] = float(np.max(np.abs(ae_n - ac_n)))
            return p_np, q_np, tau_np, amp_np

    @staticmethod
    def _compute_micro_veto(
        ev: UnifiedFieldBundle,
        ch: UnifiedFieldBundle,
        align_tau: int,
    ) -> Tuple[float, str, float]:
        """`C5` 단일 입자 미세 거부권: 99% 같아도 단 1개 입자(`이상↔미만`, `210↔330`, `+↔-`, `갑↔을`)가 다르면 즉시 거부!

        순수 복소 파동 연산(`0% Attention · 0% Softmax`):
          - 후보의 각 입자 파동 `C_p[j]`와 근거 전체 입자 파동 `E_p[:]`의 복소 내적 행렬 `M = Re(C_p @ E_p^H)`를 계산.
          - (a) **정확 `180° ANC` 위상 반전 감지**: 근거의 어떤 입자와 강한 음의 공명(`min_i M[j, i] < -0.45`)을 일으키면서
                동일 긍정 지지(`max_i M[j, i] > 0.55`)가 없는 입자 → 즉시 `v_phase` 경보!
          - (b) **단일 핵심 입자(숫자·극성·주어/목적어) 미지지/교체 감지**: 후보에 존재하지만 근거 전체에서 최대 공명이
                낮은 핵심 입자(`max_i M[j, i] < 0.35`, 예: 근거 `210` vs 후보 `330`) → 즉시 `v_missing` 경보!
        """
        Ep = ev.particle_waves  # (Te, D) unit-norm per token
        Cp = ch.particle_waves  # (Tc, D) unit-norm per token
        if Ep.shape[0] == 0 or Cp.shape[0] == 0:
            return 0.0, "", 0.0

        # 정밀 입자 공명 행렬 (Tc, Te)
        sim_mat = np.real(Cp @ np.conj(Ep.T)).astype(np.float32)
        max_pos = np.max(sim_mat, axis=1)  # 각 후보 입자가 근거에서 얻은 최고 지지
        min_neg = np.min(sim_mat, axis=1)  # 각 후보 입자가 근거에서 만난 최강 180° 반전

        worst_veto = 0.0
        worst_tok = ""
        worst_trough = float(np.min(min_neg)) if min_neg.size else 0.0

        # 정렬 창 주변 보너스 국소 확인 (같은 위치의 입자 교체는 더욱 선명!)
        Tc = Cp.shape[0]
        Te = Ep.shape[0]
        local_mismatch = np.zeros(Tc, dtype=np.float32)
        if align_tau >= 0 and align_tau < Te:
            for j in range(Tc):
                ej = align_tau + j
                if 0 <= ej < Te:
                    local_mismatch[j] = float(sim_mat[j, ej])

        # 근거의 주어/목적어 집합 (진정한 타동사 주어↔목적어 역할치환 감별용 — 단순 능동/수동 패러프레이즈 오탐 차단!)
        ev_subj_stems = {tok.lower() for tok, r in zip(ev.tokens, ev.roles) if r == "ROLE_SUBJ" and len(tok) >= 1}
        ev_obj_stems = {tok.lower() for tok, r in zip(ev.tokens, ev.roles) if r == "ROLE_OBJ" and len(tok) >= 1}
        ch_subj_stems = {tok.lower() for tok, r in zip(ch.tokens, ch.roles) if r == "ROLE_SUBJ" and len(tok) >= 1}
        ch_obj_stems = {tok.lower() for tok, r in zip(ch.tokens, ch.roles) if r == "ROLE_OBJ" and len(tok) >= 1}
        # 타동사 관계(근거에 주어와 목적어가 모두 존재)에서 주체↔대상이 실제로 뒤바뀐 경우만 역할치환으로 판정!
        has_transitive_ev = bool(ev_subj_stems and ev_obj_stems and (ev_subj_stems != ev_obj_stems))
        mutual_role_swap = bool(
            has_transitive_ev
            and (
                bool(ch_subj_stems & ev_obj_stems)
                and (bool(ch_obj_stems & ev_subj_stems) or not bool(ch_subj_stems & ev_subj_stems))
            )
        )

        for j in range(Tc):
            tok = ch.tokens[j] if j < len(ch.tokens) else ""
            tl = tok.lower()
            role = ch.roles[j] if j < len(ch.roles) else "CONTENT"
            mp = float(max_pos[j])
            mn = float(min_neg[j])
            is_hard_factual = (
                role in ("ROLE_NUM", "ROLE_NEG", "ROLE_DIR_POS", "ROLE_DIR_NEG", "ROLE_POLARITY")
                or (tl in _POLARITY_LOOKUP)
                or bool(_NUM_SIGNED_RE.match(tok))
            )
            is_true_role_swap = bool(
                mutual_role_swap
                and (
                    (role == "ROLE_SUBJ" and tl in ev_obj_stems and tl not in ev_subj_stems)
                    or (role == "ROLE_OBJ" and tl in ev_subj_stems and tl not in ev_obj_stems)
                )
            )

            v_j = 0.0
            # (a) 180° 위상 반전 (예: 이상↔미만, +↔-, 증가↔감소, 긍정↔부정)
            if mn < -0.45 and mp < 0.62:
                v_phase = min(1.0, (-mn - 0.40) / 0.50)
                if is_hard_factual:
                    v_phase = min(1.0, v_phase * 1.25)
                v_j = max(v_j, v_phase)
            # (b) 핵심 사실 입자(숫자·소인수·극성·방향) 불일치/교체 (예: 210 vs 330)
            if is_hard_factual and mp < 0.42:
                v_miss = min(1.0, (0.48 - mp) / 0.42)
                if local_mismatch[j] < 0.25:
                    v_miss = min(1.0, v_miss * 1.15)
                v_j = max(v_j, v_miss)
            # (c) 진정한 주어↔목적어 역할 치환 (예: 갑이 을을 → 을이 갑을)
            if is_true_role_swap and mp < 0.55:
                v_j = max(v_j, 0.86)
            # (d) 문장 극성 부호 자체의 180° 충돌 (긍정 근거 vs 부정 후보)
            if (ev.boundary_sign * ch.boundary_sign) < 0.0 and role == "ROLE_NEG":
                v_j = max(v_j, 0.88)

            if v_j > worst_veto:
                worst_veto = v_j
                worst_tok = f"{tok}({role},pos={mp:+.2f},neg={mn:+.2f})"

        # 근거 측에는 NEG/극성 입자가 있는데 후보에서는 통째로 누락된 대칭 반전도 검사!
        if (ev.boundary_sign * ch.boundary_sign) < 0.0 and worst_veto < 0.85:
            worst_veto = max(worst_veto, 0.85)
            worst_tok = worst_tok or "BOUNDARY_NEG_FLIP(180deg)"

        return float(min(1.0, worst_veto)), worst_tok, worst_trough

    @staticmethod
    def _compute_reversible_dir_score(ev: UnifiedFieldBundle, ch: UnifiedFieldBundle) -> float:
        """`C8` 시간반전 방향 가역성 검증 (`A→B` vs `B→A` 순방향 vs 역시간 비대칭 위상차)."""
        Te = ev.psi.shape[0]
        Tc = ch.psi.shape[0]
        if Te < 2 or Tc < 2:
            return 0.0
        # 순방향 정합 vs 시간반전(역순) 근거에 대한 정합 대조
        p_fwd, _, _, _ = MultiScaleDecisionController._fft_matched_filter_resonance(ev.psi, ch.psi)
        p_rev, _, _, _ = MultiScaleDecisionController._fft_matched_filter_resonance(ev.psi[::-1], ch.psi)
        # 역할 결합 입자 파동의 순방향 vs 역순 대조 (주어↔목적어 순서 보존 검증!)
        pe_fwd, _, _, _ = MultiScaleDecisionController._fft_matched_filter_resonance(ev.particle_waves, ch.particle_waves)
        pe_rev, _, _, _ = MultiScaleDecisionController._fft_matched_filter_resonance(ev.particle_waves[::-1], ch.particle_waves)
        asym = 0.55 * (p_fwd - p_rev) + 0.45 * (pe_fwd - pe_rev)
        return float(max(-1.0, min(1.0, asym)))

    def decide(
        self,
        evidence: UnifiedFieldBundle,
        candidates: Sequence[UnifiedFieldBundle],
        *,
        question_text: str = "",
        is_neg_question: bool = False,
        rule_mode_override: Optional[str] = None,
    ) -> MultiScaleDecisionResult:
        """단일 연속 파동장 근거와 다수 후보를 10대 제어(`C1..C10`)로 통합 판정한다."""
        cfg = self.config
        M = len(candidates)
        K = int(evidence.scale_waves.shape[0])
        if M == 0:
            return MultiScaleDecisionResult(
                best_index=-1, best_score=0.0, margin=0.0, abstain=True,
                abstain_reason="NO_CANDIDATES", born_entropy_norm=1.0,
                rule_mode="EMPTY", scale_importances=[], scale_weights=[], candidates=[],
            )

        rule_mode = rule_mode_override or self.infer_rule_mode(question_text, [c.text for c in candidates])

        # --- Step 21-C: Shadow-Wall / #121 주파수-의존 회절 장벽 (선택적 활성화, 기본 OFF로 기존 테스트 100% 불변) ---
        ev_scale_waves = evidence.scale_waves
        nf_engine = None
        if getattr(cfg, "enable_shadow_wall_diffraction", False) or getattr(cfg, "enable_qed_phase_grating", False):
            from ..agent.prism_nonlinear_fusion import NonlinearOpticalFusionEngine
            nf_engine = NonlinearOpticalFusionEngine()
            if getattr(cfg, "enable_shadow_wall_diffraction", False):
                wall_idx = nf_engine.detect_shadow_wall_token_index(evidence.tokens, evidence.text)
                if wall_idx is not None:
                    ev_scale_waves = nf_engine.apply_shadow_wall_diffraction(
                        evidence.scale_waves, evidence.scales, wall_idx, focus_after_wall=True
                    )

        # --- C1: 전 눈금 동시 FFT 정합필터 유사도 & 허수부 Q & 국소 세기차 ---
        R_mat = np.zeros((K, M), dtype=np.float32)
        Q_mat = np.zeros((K, M), dtype=np.float32)
        A_mat = np.zeros((K, M), dtype=np.float32)
        tau_fine = np.zeros((M,), dtype=np.int32)
        gpu_dev = _get_uwf_gpu_device()
        use_gpu_mf = bool(gpu_dev is not None and (ev_scale_waves.shape[1] * ev_scale_waves.shape[2]) >= 8192)
        if use_gpu_mf:
            import torch

            with torch.no_grad():
                ev_sw_t = torch.from_numpy(np.ascontiguousarray(ev_scale_waves, dtype=np.complex64)).to(gpu_dev)
                ev_sw_pow = (ev_sw_t.real.to(torch.float64) ** 2 + ev_sw_t.imag.to(torch.float64) ** 2).sum(dim=-1)
                ev_sw_csum = torch.cat(
                    [torch.zeros((K, 1), dtype=torch.float64, device=gpu_dev), torch.cumsum(ev_sw_pow, dim=1)], dim=1
                )
                ev_sw_amp = torch.sqrt(ev_sw_pow + 1e-10)
                ef_cache_c1: Dict[int, Any] = {}
                for c_i, ch in enumerate(candidates):
                    ch_sw_t = torch.from_numpy(np.ascontiguousarray(ch.scale_waves, dtype=np.complex64)).to(gpu_dev)
                    p_v, q_v, t_v, a_v = self._fft_matched_filter_batch_gpu(
                        ev_sw_t,
                        ch_sw_t,
                        e_f_cache=ef_cache_c1,
                        e_pow_t=ev_sw_pow,
                        e_csum_t=ev_sw_csum,
                        e_amp_t=ev_sw_amp,
                        need_amp_delta=True,
                    )
                    if cfg.enable_c1_scale_resonance:
                        R_mat[:, c_i] = p_v - np.float32(0.10) * np.minimum(np.float32(1.5), a_v)
                    else:
                        R_mat[:, c_i] = p_v
                    Q_mat[:, c_i] = q_v
                    A_mat[:, c_i] = a_v
                    if K > 0:
                        tau_fine[c_i] = int(t_v[0])
        else:
            for c_i, ch in enumerate(candidates):
                for k in range(K):
                    p_k, q_k, t_k, a_k = self._fft_matched_filter_resonance(
                        ev_scale_waves[k], ch.scale_waves[k]
                    )
                    # 세기(진폭) 프로파일 불일치 감쇠 (C1)
                    if cfg.enable_c1_scale_resonance:
                        R_mat[k, c_i] = float(p_k - 0.10 * min(1.5, a_k))
                    else:
                        R_mat[k, c_i] = float(p_k)
                    Q_mat[k, c_i] = float(q_k)
                    A_mat[k, c_i] = float(a_k)
                    if k == 0:
                        tau_fine[c_i] = t_k

        # --- C2: 눈금별 CFAR Z-Score 변별 중요도 I_k ---
        if cfg.enable_c2_cfar_saliency and M >= 2:
            I_k = np.zeros(K, dtype=np.float32)
            for k in range(K):
                row = R_mat[k]
                med = float(np.median(row))
                mad = float(np.median(np.abs(row - med)))
                sig = max(0.025, 1.4826 * mad)
                ord_r = np.sort(row)
                gap = float(ord_r[1] - ord_r[0]) if is_neg_question else float(ord_r[-1] - ord_r[-2])
                ext = (med - float(ord_r[0])) if is_neg_question else (float(ord_r[-1]) - med)
                z_val = max(0.0, min(6.0, ext / sig))
                gap_gate = max(0.15, min(1.5, gap / max(0.03, sig)))
                I_k[k] = float(0.20 + z_val * gap_gate)
        else:
            I_k = np.ones(K, dtype=np.float32)

        # --- C4: 과제·규칙 오버레이 하향 눈금 가중 g_k(rule) (+ 선택적 푸앵카레 쌍곡 부피 가중) ---
        g_k = self._rule_scale_priors(K, rule_mode, enabled=cfg.enable_c4_rule_topdown)
        if getattr(cfg, "enable_poincare_scale_prior", False) and len(evidence.scales) == K:
            p_hyp = poincare_hyperbolic_scale_weights(evidence.scales)
            g_k = (g_k * (np.float32(0.75) + np.float32(0.25) * p_hyp)).astype(np.float32)

        # --- C3: 0% Softmax Born 제곱 정규화 비중 w_k ---
        if cfg.enable_c3_born_weights:
            raw_w = np.maximum(0.0, g_k * I_k) ** 2
            w_k = (raw_w / (float(np.sum(raw_w)) + 1e-8)).astype(np.float32)
        else:
            raw_w = np.maximum(0.0, g_k)
            w_k = (raw_w / (float(np.sum(raw_w)) + 1e-8)).astype(np.float32)

        # --- C7: 측방억제(후보 간 공통 배경 소거 · 고유차이 파동 대조) ---
        lat_bonuses = np.zeros(M, dtype=np.float32)
        if cfg.enable_c7_lateral_inhibition and M >= 2:
            # 각 후보의 전역 스펙트럼 파동에서 후보 평균(공통 배경 주제어)을 소거
            ch_means = np.stack([_c_norm_last(np.mean(c.particle_waves, axis=0)) for c in candidates], axis=0)
            shared_bg = np.mean(ch_means, axis=0, keepdims=True)
            diff_ch = ch_means - np.float32(0.85) * shared_bg
            diff_nrm = np.sqrt(np.sum(np.abs(diff_ch) ** 2, axis=-1, keepdims=True) + np.float32(1e-8))
            valid_diff = (diff_nrm[:, 0] > 0.08).astype(np.float32)
            diff_ch_u = (diff_ch / diff_nrm).astype(np.complex64)
            # 근거의 각 입자 파동과 고유차이 파동의 최대 공명 대조
            ev_sim_diff = np.real(diff_ch_u @ np.conj(evidence.particle_waves.T)).astype(np.float32)
            peak_d = np.max(ev_sim_diff, axis=1) + np.minimum(0.0, np.min(ev_sim_diff, axis=1) + 0.30) * 0.70
            peak_d = (peak_d - float(np.mean(peak_d))) * valid_diff
            lat_bonuses = (peak_d * np.float32(cfg.lateral_inh_weight)).astype(np.float32)

        # --- C5, C6, C8, C10 후보별 통합 판정 ---
        c8_ev_t = None
        c8_ev_pow = None
        c8_ev_csum = None
        c8_ef_cache: Dict[int, Any] = {}
        if cfg.enable_c8_reversible_dir and use_gpu_mf and evidence.psi.shape[0] >= 2:
            import torch

            with torch.no_grad():
                ev_4_np = np.stack(
                    [evidence.psi, evidence.psi[::-1], evidence.particle_waves, evidence.particle_waves[::-1]], axis=0
                )
                c8_ev_t = torch.from_numpy(np.ascontiguousarray(ev_4_np, dtype=np.complex64)).to(gpu_dev)
                c8_ev_pow = (c8_ev_t.real.to(torch.float64) ** 2 + c8_ev_t.imag.to(torch.float64) ** 2).sum(dim=-1)
                c8_ev_csum = torch.cat(
                    [torch.zeros((4, 1), dtype=torch.float64, device=gpu_dev), torch.cumsum(c8_ev_pow, dim=1)], dim=1
                )

        cand_scores: List[CandidateMultiScaleScore] = []
        raw_final = np.zeros(M, dtype=np.float32)
        for c_i, ch in enumerate(candidates):
            r_vec = R_mat[:, c_i]
            q_vec = Q_mat[:, c_i]
            if getattr(cfg, "enable_qed_phase_grating", False) and nf_engine is not None:
                qed_w = nf_engine.compute_qed_stationary_phase_weights(r_vec, q_vec)
                w_eff = (w_k * qed_w).astype(np.float32)
                w_eff = w_eff / (float(np.sum(w_eff)) + 1e-8)
            else:
                w_eff = w_k
            p_agg = float(np.dot(w_eff, r_vec))

            # C5: 단일 입자 미세 거부권 (99% 거시 착각 원천 차단!)
            if cfg.enable_c5_micro_veto:
                v_micro, v_tok, _ = self._compute_micro_veto(evidence, ch, int(tau_fine[c_i]))
                if is_neg_question:
                    # 부정형 질문("옳지 않은 것은?")에서는 근거와 충돌하는 선지가 오히려 정답 후보!
                    p_after_veto = p_agg - cfg.micro_veto_penalty * (1.0 - v_micro) + 0.35 * v_micro
                else:
                    p_after_veto = p_agg * (1.0 - cfg.micro_veto_gamma * v_micro) - cfg.micro_veto_penalty * v_micro
            else:
                v_micro, v_tok = 0.0, ""
                p_after_veto = p_agg

            # C7: 측방억제 보너스
            lat_b = float(-lat_bonuses[c_i] if is_neg_question else lat_bonuses[c_i])

            # C8: 가역성·시간반전 방향 검증
            if cfg.enable_c8_reversible_dir:
                if c8_ev_t is not None and ch.psi.shape[0] >= 2:
                    import torch

                    with torch.no_grad():
                        ch_4_np = np.stack([ch.psi, ch.psi, ch.particle_waves, ch.particle_waves], axis=0)
                        ch_4_t = torch.from_numpy(np.ascontiguousarray(ch_4_np, dtype=np.complex64)).to(gpu_dev)
                        p4, _, _, _ = self._fft_matched_filter_batch_gpu(
                            c8_ev_t,
                            ch_4_t,
                            e_f_cache=c8_ef_cache,
                            e_pow_t=c8_ev_pow,
                            e_csum_t=c8_ev_csum,
                            need_amp_delta=False,
                        )
                    rev_raw = float(max(-1.0, min(1.0, 0.55 * (float(p4[0]) - float(p4[1])) + 0.45 * (float(p4[2]) - float(p4[3])))))
                else:
                    rev_raw = self._compute_reversible_dir_score(evidence, ch)
                rev_b = float((-rev_raw if is_neg_question else rev_raw) * cfg.reversible_dir_weight)
            else:
                rev_b = 0.0

            # C6: 눈금 간 일관성 & AC 역률 PF_scale
            q_imag = float(np.dot(w_k, np.abs(q_vec)))
            q_cross = float(np.std(r_vec)) + (0.45 * v_micro if (cfg.enable_c5_micro_veto and not is_neg_question) else 0.0)
            q_tot = math.sqrt(q_imag * q_imag + q_cross * q_cross)
            p_net = p_after_veto + lat_b + rev_b
            if is_neg_question:
                # 부정형 질문은 근거 공명이 낮을수록(+) 유리
                p_eff = -p_agg + 0.65 * v_micro + lat_b + rev_b
            else:
                p_eff = p_net
            pf_scale = float(p_eff / math.sqrt(p_eff * p_eff + q_tot * q_tot + 1e-8))
            if cfg.enable_c6_cross_scale_pf and not is_neg_question:
                # 역률이 높을수록(전 눈금 일치) 가점, 거시↔미시 충돌로 역률 급락 시 감점!
                pf_factor = 0.72 + 0.28 * max(-1.0, pf_scale)
                score_c = p_eff * pf_factor if p_eff > 0 else p_eff * (1.0 + 0.25 * (1.0 - max(0.0, pf_scale)))
            else:
                score_c = p_eff

            # C10: 비대칭 위험·윤리·'나' 참조광 최우선 앵커 필터
            safety_hit = False
            if cfg.enable_c10_safety_anchor and ch.safety_violation and (not is_neg_question):
                score_c -= 1.50
                pf_scale = min(pf_scale, -0.50)
                safety_hit = True

            raw_final[c_i] = float(score_c)
            cand_scores.append(
                CandidateMultiScaleScore(
                    choice_index=c_i,
                    final_score=round(float(score_c), 5),
                    active_power_P=round(float(p_eff), 5),
                    reactive_power_Q=round(float(q_tot), 5),
                    scale_power_factor=round(float(pf_scale), 5),
                    scale_similarities=[round(float(x), 4) for x in r_vec],
                    scale_weights=[round(float(x), 4) for x in w_k],
                    micro_veto_strength=round(float(v_micro), 4),
                    micro_mismatch_token=v_tok,
                    lateral_contrast_bonus=round(float(lat_b), 4),
                    reversible_dir_bonus=round(float(rev_b), 4),
                    safety_override_applied=safety_hit,
                )
            )

        order = np.argsort(-raw_final)
        best_i = int(order[0])
        best_sc = float(raw_final[best_i])
        sec_sc = float(raw_final[int(order[1])]) if M >= 2 else 0.0
        margin = best_sc - sec_sc

        # --- C9: 정보 하한·Born 엔트로피 정직 기권 게이트 (`0% Softmax`) ---
        pos_e = np.maximum(0.0, raw_final - float(np.min(raw_final)) + 1e-4) ** 2
        if float(np.sum(pos_e)) > 1e-10 and M >= 2:
            p_born = pos_e / float(np.sum(pos_e))
            ent = -float(np.sum(p_born * np.log(np.maximum(1e-12, p_born))))
            ent_norm = ent / math.log(float(M))
        else:
            ent_norm = 1.0

        abstain = False
        abstain_reason = ""
        if cfg.enable_c9_entropy_abstain:
            best_pf = cand_scores[best_i].scale_power_factor
            best_p = cand_scores[best_i].active_power_P
            if best_p < cfg.min_peak_energy_abstain and not is_neg_question:
                abstain = True
                abstain_reason = f"LOW_PEAK_ENERGY({best_p:.3f}<{cfg.min_peak_energy_abstain:.3f})"
            elif cfg.enable_c6_cross_scale_pf and best_pf < cfg.min_pf_abstain and margin < 0.15 and not is_neg_question:
                abstain = True
                abstain_reason = f"LOW_SCALE_PF({best_pf:.3f}<{cfg.min_pf_abstain:.3f})"
            elif M >= 2 and ent_norm > cfg.entropy_abstain_max and margin < 0.04:
                abstain = True
                abstain_reason = f"HIGH_BORN_ENTROPY({ent_norm:.3f}>{cfg.entropy_abstain_max:.3f})"

        return MultiScaleDecisionResult(
            best_index=best_i,
            best_score=round(best_sc, 5),
            margin=round(margin, 5),
            abstain=abstain,
            abstain_reason=abstain_reason,
            born_entropy_norm=round(ent_norm, 4),
            rule_mode=rule_mode,
            scale_importances=[round(float(x), 4) for x in I_k],
            scale_weights=[round(float(x), 4) for x in w_k],
            candidates=cand_scores,
            self_pilot_snr_drift=0.0,
        )


# ----------------------------------------------------------------------
# 5. 통합 파동장 엔진 파사드 (`UnifiedWaveFieldEngine` — Wave-JEPA v13/v14 직결!)
# ----------------------------------------------------------------------


class UnifiedWaveFieldEngine:
    """단일 연속 파동장(`Ψ ∈ ℂ^{T×D}`) 생성 · 다중 옥타브 동시 관측 · 층간 간섭 · 10대 제어 통합 엔진.

    - 기존 `SignalWaveJEPACortex`의 `12층` 백본을 **점 압축(`born_pool_packed`) 직전 단계에서 가로채**
      전체 토큰 연속 파동장 `H ∈ ℂ^{T×D}`을 그대로 보존한다!
    - 멜린 로그-주파수 수치 위상과 `180° ANC` 극성 입자 파동을 중첩해 미세 차이 분해능을 극대화한다.
    """

    def __init__(
        self,
        wave_dim: int = 1024,
        scales: Sequence[float] = OCTAVE_CANDIDATE_PRESETS["S3_7_dyadic"],
        *,
        control_config: Optional[DecisionControlConfig] = None,
        couple_alpha: float = 0.0,
        adaptive_scales: bool = False,
        causal_wavelet: bool = False,
        dc_ortho_gamma: float = 0.0,
    ) -> None:
        self.wave_dim = int(wave_dim)
        self.base_scales: Tuple[float, ...] = tuple(sorted(set(float(s) for s in scales if float(s) >= 1.0))) or OCTAVE_CANDIDATE_PRESETS["S4_9_halfoct"]
        self.adaptive_scales: bool = bool(adaptive_scales)
        self.causal_wavelet: bool = bool(causal_wavelet)
        self.mellin = MellinNumberPhaseEncoder(wave_dim=self.wave_dim)
        self.lens_bank: Any = (
            CausalTelescopingWaveletBank(scales=self.base_scales)
            if self.causal_wavelet
            else DyadicWaveletLensBank(scales=self.base_scales)
        )
        self._lens_cache: Dict[Tuple[float, ...], Any] = {self.lens_bank.scales: self.lens_bank}
        self.coupler = CrossScaleWaveCoupler(
            n_scales=self.lens_bank.n_scales,
            wave_dim=self.wave_dim,
            init_alpha=couple_alpha,
            adaptive_kernel=self.adaptive_scales,
            causal_wavelet=self.causal_wavelet,
            dc_ortho_gamma=dc_ortho_gamma,
        )
        self.controller = MultiScaleDecisionController(config=control_config)

    def _get_lens_bank(self, seq_len: int, scales_override: Optional[Tuple[float, ...]] = None) -> Any:
        use_adapt = bool(self.adaptive_scales or getattr(self.coupler, "adaptive_kernel", False))
        use_causal = bool(self.causal_wavelet or getattr(self.coupler, "causal_wavelet", False))
        if scales_override is not None:
            sc = tuple(float(s) for s in scales_override)
        elif use_adapt:
            sc = build_adaptive_scales(seq_len, base_scales=self.base_scales)
        else:
            sc = self.lens_bank.scales
        hit = self._lens_cache.get(sc)
        if hit is not None and isinstance(hit, CausalTelescopingWaveletBank) == use_causal:
            return hit
        lb = CausalTelescopingWaveletBank(scales=sc) if use_causal else DyadicWaveletLensBank(scales=sc)
        if len(self._lens_cache) < 32:
            self._lens_cache[sc] = lb
        return lb

    def _build_particle_waves(
        self,
        parsed: List[Tuple[str, str, float]],
        projector: Any,
        d_act: int,
    ) -> Tuple[np.ndarray, List[str], List[str]]:
        """입자 눈금 정밀 대조용 파동 행렬 `(T, d_act)` 생성 (멜린 로그-주파수 + 180° 극성 + 문법역할 결합)."""
        tokens: List[str] = []
        roles: List[str] = []
        waves: List[np.ndarray] = []
        for stem, role, _ in parsed:
            tok = str(stem)
            r_eff = str(role)
            if _NUM_SIGNED_RE.match(tok):
                try:
                    w_base = self.mellin.encode_number(float(tok), dim=d_act)
                    r_eff = "ROLE_NUM"
                except Exception:
                    w_base = projector._stem_wave(tok)[:d_act]
            else:
                w_pol = self.mellin.encode_polarity_particle(tok, dim=d_act)
                if w_pol is not None:
                    w_base = w_pol
                    r_eff = "ROLE_POLARITY"
                else:
                    w_base = projector._stem_wave(tok)[:d_act]
            # 문법 역할 위상 회전 결합(주어↔목적어 치환 감지!)
            if r_eff in ("ROLE_SUBJ", "ROLE_OBJ", "ROLE_IOBJ", "ROLE_NEG", "ROLE_CAUSE"):
                rot = _det_unit_wave_prefix(f"HELIX_UWF_ROLE::{r_eff}", d_act) * np.float32(math.sqrt(float(d_act)))
                w_tok = _c_norm_last(w_base * rot)
            else:
                w_tok = _c_norm_last(w_base)
            tokens.append(tok)
            roles.append(r_eff)
            waves.append(w_tok)
        if not waves:
            z = np.zeros((1, d_act), dtype=np.complex64)
            z[0, 0] = 1.0
            return z, ["empty"], ["CONTENT"]
        return np.stack(waves, axis=0).astype(np.complex64), tokens, roles

    def encode_field(
        self,
        text: str,
        cortex: Any,
        *,
        elastic_mode: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> UnifiedFieldBundle:
        """문장/지문을 점으로 압축하지 않고 단일 연속 파동장 `Ψ (T, D)` + `K(T)` 동시 관측 눈금으로 무상한 인코딩한다."""
        eff_max = max_tokens
        if eff_max is None and (not getattr(cortex, "adaptive_token_horizon", False)):
            eff_max = max(128, int(getattr(cortex, "max_seq_len", 128)))
        # 1) cortex의 연속 토큰 파동장(점 압축 직전 `H`) 추출!
        H_seq, parsed, b_sign = cortex.encode_token_field(
            text, elastic_mode=elastic_mode, max_tokens=eff_max
        )
        d_act = int(H_seq.shape[-1])

        # 2) 멜린 수치·180° 극성 입자 파동 구축 및 단일 파동장에 비파괴 중첩
        part_waves, tokens, roles = self._build_particle_waves(parsed, cortex.projector, d_act)
        T = min(H_seq.shape[0], part_waves.shape[0])
        H_seq = H_seq[:T]
        part_waves = part_waves[:T]
        tokens = tokens[:T]
        roles = roles[:T]

        # 수치·극성 입자 위치에 멜린/극성 고해상도 위상을 직접 보강(일반 토큰은 백본 파동 100% 보존!)
        psi_unified = H_seq.copy()
        for t_i, r_eff in enumerate(roles):
            if r_eff in ("ROLE_NUM", "ROLE_POLARITY"):
                psi_unified[t_i] = _c_norm_last(np.float32(0.55) * psi_unified[t_i] + np.float32(0.45) * part_waves[t_i])

        # 3) 전 눈금 동시 무손실 관측 (`K(T)` 가변/인과 옥타브 병렬) + 비파괴 층간 간섭 결합
        lb = self._get_lens_bank(T)
        scale_waves, psi_fft = lb.observe_all_scales(psi_unified)
        scale_waves, psi_coupled = self.coupler.couple(scale_waves, lb, psi_unified)

        return UnifiedFieldBundle(
            text=str(text),
            tokens=tokens,
            roles=roles,
            psi=psi_coupled,
            scale_waves=scale_waves,
            psi_fft=psi_fft,
            scales=lb.scales,
            particle_waves=part_waves,
            boundary_sign=float(b_sign),
            safety_violation=bool(_TIER1_HARM_DECEPTION_RE.search(str(text or ""))),
        )

    def encode_fields_batch(
        self,
        texts: Sequence[str],
        cortex: Any,
        *,
        elastic_mode: Optional[str] = None,
        max_tokens: Optional[int] = None,
        shared_adaptive_scales: bool = False,
    ) -> List[UnifiedFieldBundle]:
        """다수 텍스트를 1회 배치 영속 GPU/Rust 백본 통과로 무상한 단일 연속 파동장 묶음으로 일괄 인코딩한다."""
        if not texts:
            return []
        eff_max = max_tokens
        if eff_max is None and (not getattr(cortex, "adaptive_token_horizon", False)):
            eff_max = max(128, int(getattr(cortex, "max_seq_len", 128)))
        H_list, parsed_list, b_signs = cortex.encode_token_fields_batch(
            texts, elastic_mode=elastic_mode, max_tokens=eff_max
        )
        use_adapt = bool(self.adaptive_scales or getattr(self.coupler, "adaptive_kernel", False))
        shared_sc: Optional[Tuple[float, ...]] = None
        if shared_adaptive_scales and use_adapt and H_list:
            max_t = max(int(h.shape[0]) for h in H_list)
            shared_sc = build_adaptive_scales(max_t, base_scales=self.base_scales)

        bundles: List[UnifiedFieldBundle] = []
        for idx, (text, H_seq, parsed) in enumerate(zip(texts, H_list, parsed_list)):
            d_act = int(H_seq.shape[-1])
            part_waves, tokens, roles = self._build_particle_waves(parsed, cortex.projector, d_act)
            T = min(H_seq.shape[0], part_waves.shape[0])
            H_s = H_seq[:T]
            p_w = part_waves[:T]
            toks = tokens[:T]
            rls = roles[:T]

            psi_unified = H_s.copy()
            for t_i, r_eff in enumerate(rls):
                if r_eff in ("ROLE_NUM", "ROLE_POLARITY"):
                    psi_unified[t_i] = _c_norm_last(np.float32(0.55) * psi_unified[t_i] + np.float32(0.45) * p_w[t_i])

            lb = self._get_lens_bank(T, scales_override=shared_sc)
            scale_waves, psi_fft = lb.observe_all_scales(psi_unified)
            # Step 29 (`Prism-Field 2.0`): 백본에서 이미 1회 UWF 커플링을 수행한 경우 이중 커플링(Double-UWF) 방지!
            if bool(getattr(cortex, "prism_v2", False)) and bool(getattr(cortex, "has_unified_field", False)):
                psi_coupled = psi_unified
            else:
                scale_waves, psi_coupled = self.coupler.couple(scale_waves, lb, psi_unified)
            bundles.append(
                UnifiedFieldBundle(
                    text=str(text),
                    tokens=toks,
                    roles=rls,
                    psi=psi_coupled,
                    scale_waves=scale_waves,
                    psi_fft=psi_fft,
                    scales=lb.scales,
                    particle_waves=p_w,
                    boundary_sign=float(b_signs[idx]),
                    safety_violation=bool(_TIER1_HARM_DECEPTION_RE.search(str(text or ""))),
                )
            )
        return bundles

    def evaluate_choices(
        self,
        evidence_text: str,
        choice_texts: Sequence[str],
        cortex: Any,
        *,
        question_text: str = "",
        is_neg_question: bool = False,
        elastic_mode: Optional[str] = None,
        rule_mode_override: Optional[str] = None,
    ) -> MultiScaleDecisionResult:
        """단일 연속 파동장 근거 vs 다수 선지를 1회 배치 백본 통과 + 전 눈금 동시 관측 + 10대 제어로 판정한다."""
        all_texts = [str(evidence_text)] + [str(ct) for ct in choice_texts]
        eff_tok_cap = None if getattr(cortex, "adaptive_token_horizon", False) else 160
        bundles = self.encode_fields_batch(
            all_texts, cortex, elastic_mode=elastic_mode, max_tokens=eff_tok_cap, shared_adaptive_scales=True
        )
        ev_bundle = bundles[0]
        ch_bundles = bundles[1:]
        return self.controller.decide(
            ev_bundle,
            ch_bundles,
            question_text=question_text,
            is_neg_question=is_neg_question,
            rule_mode_override=rule_mode_override,
        )

    def check_memory_micro_novelty(
        self,
        new_bundle: UnifiedFieldBundle,
        existing_bundle: UnifiedFieldBundle,
    ) -> Dict[str, Any]:
        """해마 기억 게이트용 미세차이 보존 판정: 거시가 95% 같아도 입자 눈금이 다르면 '차이 델타 파동'으로 보존!"""
        macro_p, _, _, _ = MultiScaleDecisionController._fft_matched_filter_resonance(
            existing_bundle.scale_waves[-1], new_bundle.scale_waves[-1]
        )
        v_micro, v_tok, _ = MultiScaleDecisionController._compute_micro_veto(existing_bundle, new_bundle, 0)
        is_micro_novel = bool(v_micro >= 0.45)
        is_true_duplicate = bool(macro_p >= 0.88 and (not is_micro_novel))
        return {
            "macro_similarity": round(float(macro_p), 4),
            "micro_difference": round(float(v_micro), 4),
            "diff_particle": v_tok,
            "preserve_as_delta_memory": is_micro_novel,
            "reject_as_duplicate": is_true_duplicate,
        }


# ----------------------------------------------------------------------
# 6. 선택적 PyTorch 미분 가능 단일 파동장 계층 (`Phase 20-2` GPU 학습용 — `0% Attention · 0% Softmax`)
# ----------------------------------------------------------------------


def build_torch_unified_wave_field_layer(
    n_scales: int,
    wave_dim: int,
    scales: Sequence[float],
    init_alpha: float = 0.0,
    *,
    adaptive_kernel: bool = False,
    causal_wavelet: bool = False,
    init_dc_ortho_gamma: float = 0.0,
):
    """PyTorch GPU 학습용 미분 가능 `TorchUnifiedWaveFieldLayer` 생성 (로컬 torch 미설치 시 지연 임포트).

    - `adaptive_kernel=True` & `causal_wavelet=True` (`Step 21-A Prism-Field v14.1+`):
      입력 길이 `T`에 따른 가변 옥타브 `K(T)`, 100% 엄격 인과 망원 웨이블릿, 상대 배율 연속 커널,
      공통 DC 직교 잔차 소거까지 NumPy와 `< 1e-5` 비트 동치로 완전 미분 지원!
    """
    import torch
    import torch.nn as nn

    base_scales = tuple(sorted(set(float(s) for s in scales if float(s) >= 1.0)))
    lens = CausalTelescopingWaveletBank(scales=base_scales) if causal_wavelet else DyadicWaveletLensBank(scales=base_scales)

    class TorchUnifiedWaveFieldLayer(nn.Module):
        """`DyadicWaveletLensBank/CausalTelescopingWaveletBank + CrossScaleWaveCoupler` PyTorch CUDA 완전 동치 모듈."""

        def __init__(self) -> None:
            super().__init__()
            self.n_scales = int(n_scales)
            self.wave_dim = int(wave_dim)
            self.scales = tuple(float(s) for s in lens.scales)
            self.adaptive_kernel = bool(adaptive_kernel)
            self.causal_wavelet = bool(causal_wavelet)
            self._lens = lens
            self._lens_cache: Dict[Tuple[float, ...], Any] = {self.scales: lens}
            self._h_cache: Dict[Tuple[Tuple[float, ...], int, str], Any] = {}
            self._basis_cache: Dict[Tuple[Tuple[float, ...], str], torch.Tensor] = {}

            # Zero-Init 잔차 게이트 (웜스타트 0스텝에서 기존 표현 100% 무손상!)
            self.alpha_couple = nn.Parameter(torch.tensor(float(init_alpha), dtype=torch.float32))
            M_re = torch.eye(self.n_scales, dtype=torch.float32)
            M_im = torch.zeros(self.n_scales, self.n_scales, dtype=torch.float32)
            for k in range(self.n_scales - 1):
                M_re[k + 1, k] = 0.18
                M_im[k + 1, k] = 0.04
                M_re[k, k + 1] = 0.18
                M_im[k, k + 1] = -0.04
            self.M_scale_re = nn.Parameter(M_re)
            self.M_scale_im = nn.Parameter(M_im)
            self.scale_gate_ang = nn.Parameter(torch.zeros(self.n_scales, self.wave_dim, dtype=torch.float32))

            # Step 21-A 척도 불변 연속 커널 + 공통 DC 직교 잔차 계수
            self.kernel_re = nn.Parameter(torch.tensor([0.0, 0.04, 0.16, 0.92, 0.16, 0.04, 0.0], dtype=torch.float32))
            self.kernel_im = nn.Parameter(torch.tensor([0.0, -0.01, -0.04, 0.0, 0.04, 0.01, 0.0], dtype=torch.float32))
            self.phase_bias = nn.Parameter(torch.zeros(self.wave_dim, dtype=torch.float32))
            self.phase_slope = nn.Parameter(torch.zeros(self.wave_dim, dtype=torch.float32))
            self.dc_ortho_gamma = nn.Parameter(torch.tensor(float(init_dc_ortho_gamma), dtype=torch.float32))

        def _resolve_scales(self, T: int) -> Tuple[float, ...]:
            if not self.adaptive_kernel:
                return self.scales
            return build_adaptive_scales(T, base_scales=self.scales)

        def _get_lens(self, sc: Tuple[float, ...]) -> Any:
            hit = self._lens_cache.get(sc)
            if hit is not None:
                return hit
            lb = CausalTelescopingWaveletBank(scales=sc) if self.causal_wavelet else DyadicWaveletLensBank(scales=sc)
            self._lens_cache[sc] = lb
            return lb

        def _get_H(self, sc: Tuple[float, ...], T: int, device: torch.device) -> Any:
            key = (sc, int(T), str(device))
            hit = self._h_cache.get(key)
            if hit is not None:
                return hit
            lb = self._get_lens(sc)
            if self.causal_wavelet:
                g_fft_np, n_fft = lb.causal_diff_kernels_fft(T)
                g_t = torch.from_numpy(g_fft_np).to(device=device)
                val = (g_t, int(n_fft))
            else:
                h_np = lb.frequency_responses(T)
                val = torch.from_numpy(h_np).to(device=device, dtype=torch.float32)
            self._h_cache[key] = val
            return val

        def _get_basis(self, sc: Tuple[float, ...], device: torch.device) -> torch.Tensor:
            key = (sc, str(device))
            hit = self._basis_cache.get(key)
            if hit is not None:
                return hit
            b_t = torch.from_numpy(_scale_invariant_basis_matrix(sc)).to(device=device, dtype=torch.float32)
            self._basis_cache[key] = b_t
            return b_t

        def observe_all_scales_batch(
            self,
            x_r: torch.Tensor,
            x_i: torch.Tensor,
            scales_override: Optional[Tuple[float, ...]] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """배치 파동장 `(B, T, d)` → `(B, K, T, d)` 무손실 다중 옥타브 관측 (인과/대칭 겸용)."""
            B, T, d = x_r.shape
            sc = scales_override or self._resolve_scales(T)
            x_c = torch.complex(x_r, x_i)
            if self.causal_wavelet:
                G_fft, n_fft = self._get_H(sc, T, x_r.device)  # (K, n_fft) complex64
                x_fft = torch.fft.fft(x_c, n=n_fft, dim=1)  # (B, n_fft, d)
                spec = G_fft[None, :, :, None] * x_fft[:, None, :, :]
                sw = torch.fft.ifft(spec, dim=2)[:, :, :T, :]
                return sw.real, sw.imag
            H = self._get_H(sc, T, x_r.device)  # (K, T)
            x_fft = torch.fft.fft(x_c, dim=1)  # (B, T, d)
            spec = H[None, :, :, None] * x_fft[:, None, :, :]  # (B, K, T, d)
            sw = torch.fft.ifft(spec, dim=2)
            return sw.real, sw.imag

        def forward(
            self,
            x_r: torch.Tensor,
            x_i: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            """단일장 `(B, T, d)`에 가변/인과 다중 옥타브 관측 + 비파괴 층간 간섭을 적용한다."""
            B, T, d = x_r.shape
            sc = self._resolve_scales(T)
            sw_r, sw_i = self.observe_all_scales_batch(x_r, x_i, scales_override=sc)  # (B, K, T, d)

            # 1) 눈금 간 복소 결합 M_eff @ sw
            if self.adaptive_kernel:
                basis = self._get_basis(sc, x_r.device)  # (7, K, K)
                m_re = torch.einsum("b,bij->ij", self.kernel_re, basis)
                m_im = torch.einsum("b,bij->ij", self.kernel_im, basis)
                ls = torch.tensor(
                    [math.log2(max(1.0, float(s))) / 5.0 for s in sc],
                    device=x_r.device,
                    dtype=torch.float32,
                )[:, None]
                ang = self.phase_bias[None, :d] + ls * self.phase_slope[None, :d]
            else:
                m_re = self.M_scale_re
                m_im = self.M_scale_im
                ang = self.scale_gate_ang[:, :d]

            mr = torch.einsum("ij,bjtd->bitd", m_re, sw_r) - torch.einsum("ij,bjtd->bitd", m_im, sw_i)
            mi = torch.einsum("ij,bjtd->bitd", m_re, sw_i) + torch.einsum("ij,bjtd->bitd", m_im, sw_r)

            # 2) 거시→입자 하향 위상 변조 (0% Softmax)
            mac_r = sw_r[:, -1:, :, :]
            mac_i = sw_i[:, -1:, :, :]
            coh = (mr * mac_r + mi * mac_i).sum(dim=-1, keepdim=True)
            mod_g = 0.85 + 0.30 * torch.tanh(coh)
            cg = torch.cos(ang)[None, :, None, :]
            sg = torch.sin(ang)[None, :, None, :]
            cr = (mr * mod_g) * cg - (mi * mod_g) * sg
            ci = (mr * mod_g) * sg + (mi * mod_g) * cg

            # 3) 무손실 재합성 + 잔차 결합
            if self.causal_wavelet:
                rec_r = cr.sum(dim=1)
                rec_i = ci.sum(dim=1)
            else:
                H = self._get_H(sc, T, x_r.device)
                c_fft = torch.fft.fft(torch.complex(cr, ci), dim=2)
                rec_fft = (H[None, :, :, None] * c_fft).sum(dim=1)
                rec = torch.fft.ifft(rec_fft, dim=1)
                rec_r, rec_i = rec.real, rec.imag

            a = torch.clamp(self.alpha_couple, -1.0, 1.0)
            yr = x_r + a * rec_r
            yi = x_i + a * rec_i

            # 4) Step 21-A (`2-64~67`): 공통 거시 배경(DC) 직교 잔차 소거
            g_dc = torch.clamp(self.dc_ortho_gamma, 0.0, 0.35)
            if T >= 2 and (self.adaptive_kernel or float(g_dc.detach().item()) > 1e-6):
                mr_dc = yr.mean(dim=1, keepdim=True)
                mi_dc = yi.mean(dim=1, keepdim=True)
                dc_nrm = torch.sqrt((mr_dc * mr_dc + mi_dc * mi_dc).sum(dim=-1, keepdim=True) + 1e-8)
                ur = mr_dc / dc_nrm
                ui = mi_dc / dc_nrm
                # ⟨y, u⟩ = (yr*ur + yi*ui) + i(yi*ur - yr*ui)
                pr = (yr * ur + yi * ui).sum(dim=-1, keepdim=True)
                pi = (yi * ur - yr * ui).sum(dim=-1, keepdim=True)
                yr = yr - g_dc * (pr * ur - pi * ui)
                yi = yi - g_dc * (pr * ui + pi * ur)

            nrm = torch.sqrt((yr * yr + yi * yi).sum(dim=-1, keepdim=True) + 1e-8)
            out_r = yr / nrm
            out_i = yi / nrm
            sw_out_r = sw_r + a * (cr - sw_r)
            sw_out_i = sw_i + a * (ci - sw_i)
            return out_r, out_i, sw_out_r, sw_out_i

        def export_numpy_coupler(self) -> CrossScaleWaveCoupler:
            coupler = CrossScaleWaveCoupler(
                n_scales=self.n_scales,
                wave_dim=self.wave_dim,
                init_alpha=float(torch.clamp(self.alpha_couple.detach(), -1.0, 1.0).cpu().item()),
                adaptive_kernel=self.adaptive_kernel,
                causal_wavelet=self.causal_wavelet,
                dc_ortho_gamma=float(torch.clamp(self.dc_ortho_gamma.detach(), 0.0, 0.35).cpu().item()),
            )
            coupler.M_scale = (
                self.M_scale_re.detach().cpu().numpy() + 1j * self.M_scale_im.detach().cpu().numpy()
            ).astype(np.complex64)
            ang = self.scale_gate_ang.detach().cpu().numpy().astype(np.float32)
            coupler.scale_phase_gate = (np.cos(ang) + 1j * np.sin(ang)).astype(np.complex64)
            coupler.kernel_coeffs = (
                self.kernel_re.detach().cpu().numpy() + 1j * self.kernel_im.detach().cpu().numpy()
            ).astype(np.complex64)
            coupler.phase_bias = self.phase_bias.detach().cpu().numpy().astype(np.float32)
            coupler.phase_slope = self.phase_slope.detach().cpu().numpy().astype(np.float32)
            return coupler

    return TorchUnifiedWaveFieldLayer()
