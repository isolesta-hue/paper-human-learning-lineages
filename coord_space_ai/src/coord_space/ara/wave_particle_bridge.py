r"""Ara 2.0 Stage 1–2: 외부 파동장 인코딩 및 Hopfield–Fourier 파동↔입자 양방향 변환기.

핵심 물리·수학 원리:
  1. **외부 파동장 (Stage 1, $O(T \log T)$, `0% Attention`)**:
     - 다미(`Prism-Field 2.0`)의 `UnifiedWaveFieldEngine`·`DyadicWaveletLensBank`·
       `MellinNumberPhaseEncoder`·광학 시간 반사(`OTR`)를 직접 계승하여 임의 길이 $T$ 입력을
       단일 연속 복소 파동장 $\Psi \in \mathbb{C}^{T \times D}$로 변환한다.
  2. **Wave → Particle 붕괴 관측 (Stage 2A, $O(T \cdot M \cdot d)$)**:
     - **경로 A (`Micro-Veto` 고해상도 고정 슬롯)**: 숫자, 부정어, 예외절(`단,`, `except`, `unless`),
       규칙/윤리 앵커, 높은 Born 에너지 이상치(`CFAR`)는 절대 평균 풀링으로 뭉개지 않고
       전용 고해상도 입자 슬롯에 고정(Pin)한다.
     - **경로 B (`Born-Weighted Modern Hopfield` 연속 어트랙터 압축)**:
       Born 에너지 밀도 $p_t = |\psi_t|^2 / \sum |\psi|^2$와 다중 시간 창 프로토타입 쿼리 $Q$로
       초장문($T \gg M$) 파동장 전체를 $M_c$개의 고밀도 문맥 입자 토큰으로 압축한다.
  3. **Particle → Wave 역투영 (Stage 2B, Parseval 직교 수반 행렬)**:
     - 직교(QR) 기저 `W_w2p`와 그 수반 전치 `W_p2w = W_w2p.T`를 사용해
       입자 공간을 다시 복소 파동장 $\Psi_{\text{out}} \in \mathbb{C}^D$로 무손실에 가깝게 역투영한다.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..encoder.unified_wave_field import (
    DyadicWaveletLensBank,
    MellinNumberPhaseEncoder,
    UnifiedFieldBundle,
    build_adaptive_scales,
)

# ----------------------------------------------------------------------
# 다국어 경량 토크나이저 & 핵심 역할 분류 (다미 Prism-Field 2.0 규칙 계승)
# ----------------------------------------------------------------------

_ARA_TOKEN_RE = re.compile(
    r"\[Q\]|\[C\]"
    r"|[.?!;,]+"
    r"|-\d+(?:\.\d+)?"
    r"|\d+(?:\.\d+)?"
    r"|[가-힣]+"
    r"|[A-Za-z]+(?:'[A-Za-z]+)?"
    r"|≤|≥|≠|[+\-*/=<>]"
)

_NEG_TOKENS = frozenset(
    {
        "않는다", "않았다", "않다", "않음", "않고", "아니", "아니다", "아니라", "없다", "없음",
        "못한다", "불가능", "금지", "금지한다", "부정", "거부", "반대", "배제", "무효", "거짓",
        "not", "never", "no", "none", "cannot", "can't", "don't", "doesn't", "didn't",
        "without", "forbid", "forbidden", "prohibit", "prohibited", "false", "deny",
    }
)

_EXCEPTION_TOKENS = frozenset(
    {
        "단", "다만", "예외", "예외적", "예외적으로", "제외", "그러나", "하지만", "반면", "불구하고",
        "except", "unless", "however", "although", "whereas", "nevertheless", "but", "only",
    }
)

_RULE_TOKENS = frozenset(
    {
        "규칙", "원칙", "법칙", "필수", "반드시", "절대", "윤리", "안전", "조건", "정의",
        "rule", "principle", "must", "always", "mandatory", "ethics", "safety", "condition",
    }
)

_CAUSE_TOKENS = frozenset(
    {
        "때문에", "인해", "따라서", "그러므로", "유발", "초래", "결과", "이면",
        "because", "therefore", "thus", "causes", "leads", "implies", "if", "then",
    }
)

_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_MATH_OP_SET = frozenset({"+", "-", "*", "/", "=", "<", ">", "≤", "≥", "≠"})

_ROLE_PHASE_RAD: Dict[str, float] = {
    "ROLE_CONTENT": 0.0,
    "ROLE_NUM": 0.25 * math.pi,
    "ROLE_MATH_OP": 0.40 * math.pi,
    "ROLE_CAUSE": 0.55 * math.pi,
    "ROLE_RULE": 0.70 * math.pi,
    "ROLE_EXCEPTION": 0.85 * math.pi,
    "ROLE_NEG": math.pi,  # 180° ANC 단일 경계 반전!
}

_MICRO_VETO_ROLES = frozenset({"ROLE_NUM", "ROLE_NEG", "ROLE_EXCEPTION", "ROLE_RULE", "ROLE_MATH_OP"})


def _classify_token_role(tok: str) -> str:
    low = tok.lower()
    if _NUM_RE.match(low):
        return "ROLE_NUM"
    if low in _MATH_OP_SET:
        return "ROLE_MATH_OP"
    if low in _NEG_TOKENS:
        return "ROLE_NEG"
    if low in _EXCEPTION_TOKENS:
        return "ROLE_EXCEPTION"
    if low in _RULE_TOKENS:
        return "ROLE_RULE"
    if low in _CAUSE_TOKENS:
        return "ROLE_CAUSE"
    return "ROLE_CONTENT"


@lru_cache(maxsize=8192)
def _token_base_wave_cached(tok_low: str, dim: int) -> bytes:
    h = hashlib.sha256(f"ARA2_BASE_WAVE::{tok_low}".encode("utf-8")).digest()
    seed = int.from_bytes(h[:8], "little") % (2**32 - 1)
    rng = np.random.default_rng(seed)
    ang = rng.uniform(-math.pi, math.pi, size=dim).astype(np.float32)
    arr = (np.exp(1j * ang) / np.float32(math.sqrt(float(dim)))).astype(np.complex64)
    return arr.tobytes()


def _token_base_wave(tok: str, dim: int) -> np.ndarray:
    """결정론적 단위 복소 스펙트럼 파동 생성 (`0% UNK`, LRU 캐시 가속)."""
    raw = _token_base_wave_cached(tok.lower(), int(dim))
    return np.frombuffer(raw, dtype=np.complex64).copy()


def _apply_optical_time_reflection(psi: np.ndarray) -> np.ndarray:
    """$O(T \\log T)$ 광학 시간 반사(OTR) 양방향 복소 파동 혼합.

    순방향 장거리 FFT 전파 + 문장 끝 시간 경계 반사(`conj(psi[::-1])`)를
    에너지 보존 가중치로 결합하여 SOV 문말 부정·결론을 문두까지 전파한다.
    """
    T, D = psi.shape
    if T <= 1:
        return psi.copy()
    freqs = np.fft.fftfreq(T).astype(np.float32)
    # 저주파 문맥 보존 + 고주파 입자 공명을 동시에 유지하는 해석적 분산 커널
    h_fwd = np.exp(-0.35 * (freqs**2) - 1j * 0.45 * math.pi * freqs).astype(np.complex64)[:, None]
    h_refl = np.exp(-0.45 * (freqs**2) + 1j * 0.30 * math.pi * freqs).astype(np.complex64)[:, None]

    fwd = np.fft.ifft(np.fft.fft(psi, axis=0) * h_fwd, axis=0).astype(np.complex64)
    rev_in = np.conj(psi[::-1])
    refl = np.fft.ifft(np.fft.fft(rev_in, axis=0) * h_refl, axis=0)[::-1].astype(np.complex64)

    # 원신호 0.65 + 순방향 0.20 + 시간반사 0.15 (정보 손실 방지 + 양방향 문맥 주입)
    out = (np.float32(0.65) * psi + np.float32(0.20) * fwd + np.float32(0.15) * refl).astype(np.complex64)
    norms = np.sqrt(np.sum(np.abs(out) ** 2, axis=-1, keepdims=True) + np.float32(1e-8))
    return (out / norms).astype(np.complex64)


def encode_outer_wave_field(
    text: str,
    *,
    wave_dim: int = 128,
    cortex: Optional[Any] = None,
    uwf_engine: Optional[Any] = None,
    max_tokens: Optional[int] = None,
) -> UnifiedFieldBundle:
    """임의 길이 $T$ 입력을 다미 `Prism-Field 2.0` 호환 단일 연속 복소 파동장으로 인코딩한다.

    - `cortex`와 `uwf_engine`이 함께 주어지면 실제 학습된 다미 `UnifiedWaveFieldEngine`을 직접 호출한다.
    - 주어지지 않으면 4GB 로컬 PC에서도 즉시 동작하는 경량 다미 표준 파동장
      (`MellinNumberPhaseEncoder` + `OTR` + `DyadicWaveletLensBank`)을 실행한다.
    """
    if cortex is not None and uwf_engine is not None:
        return uwf_engine.encode_field(text, cortex, max_tokens=max_tokens)

    raw = str(text or "").strip()
    tokens = _ARA_TOKEN_RE.findall(raw)
    if not tokens:
        tokens = ["_empty_"]
    if max_tokens is not None and len(tokens) > int(max_tokens):
        tokens = tokens[: int(max_tokens)]

    T = len(tokens)
    D = int(wave_dim)
    mellin = MellinNumberPhaseEncoder(wave_dim=D)
    dim_idx = np.arange(D, dtype=np.float32) / float(max(1, D))

    roles: List[str] = []
    psi0 = np.zeros((T, D), dtype=np.complex64)
    part_waves = np.zeros((T, D), dtype=np.complex64)
    neg_count = 0

    for t, tok in enumerate(tokens):
        role = _classify_token_role(tok)
        roles.append(role)
        if role == "ROLE_NEG":
            neg_count += 1
        if role == "ROLE_NUM":
            try:
                w_base = mellin.encode_number(float(tok)).astype(np.complex64)
            except Exception:
                w_base = _token_base_wave(tok, D)
            part_waves[t] = w_base
        else:
            w_base = _token_base_wave(tok, D)
            part_waves[t] = w_base

        # 문법 역할 위상 회전 + 연속 위치 반송파 e^{i ω t}
        role_rot = np.complex64(np.exp(1j * _ROLE_PHASE_RAD.get(role, 0.0)))
        pos_ang = (2.0 * math.pi * float(t + 1) / float(max(8, T))) * (1.0 + 3.0 * dim_idx)
        pos_carrier = np.exp(1j * pos_ang).astype(np.complex64)
        # Micro-Veto 핵심 토큰에는 살짝 높은 초기 진폭(1.25x)을 부여해 Born 에너지 봉으로 드러나게 함
        amp = np.float32(1.25 if role in _MICRO_VETO_ROLES else 1.0)
        psi0[t] = amp * (w_base * role_rot * pos_carrier)

    # 광학 시간 반사 양방향 혼합 ($O(T log T)$)
    psi_mixed = _apply_optical_time_reflection(psi0)

    # 다미의 무손실 타이트 프레임 다중 옥타브 렌즈 뱅크 적용
    scales = build_adaptive_scales(T)
    lens_bank = DyadicWaveletLensBank(scales=scales)
    scale_waves, psi_fft = lens_bank.observe_all_scales(psi_mixed)

    boundary_sign = -1.0 if (neg_count % 2 == 1) else 1.0
    return UnifiedFieldBundle(
        text=raw,
        tokens=tokens,
        roles=roles,
        psi=psi_mixed,
        scale_waves=scale_waves,
        psi_fft=psi_fft,
        scales=scales,
        particle_waves=part_waves,
        boundary_sign=boundary_sign,
        safety_violation=False,
    )


# ----------------------------------------------------------------------
# Wave ↔ Particle 양방향 브리지 자료구조 & 변환기
# ----------------------------------------------------------------------


@dataclass
class MicroVetoPin:
    """초장문 압축 중 절대 유실되지 않도록 전용 입자 슬롯에 고정된 핵심 입자."""

    slot_idx: int
    token_idx: int
    token: str
    role: str
    born_energy: float
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "slot_idx": int(self.slot_idx),
            "token_idx": int(self.token_idx),
            "token": self.token,
            "role": self.role,
            "born_energy": round(float(self.born_energy), 6),
            "reason": self.reason,
        }


@dataclass
class WaveParticlePacket:
    """외부 파동장($T$ 토큰)이 Transformer 입력 입자($M$ 슬롯)로 관측된 패킷."""

    particles: np.ndarray              # (M, d_model) float32
    slot_types: List[str]              # 길이 M: self_anchor | query_hop | micro_veto | hopfield_ctx | wave_memory
    source_seq_len: int                # 원본 파동 길이 T
    num_particles: int                 # 압축 입자 길이 M
    compression_ratio: float           # T / M
    micro_veto_pins: List[MicroVetoPin]
    hopfield_attn: np.ndarray          # (M_ctx, T) float32
    born_weights: np.ndarray           # (T,) float32
    source_pooled_wave: np.ndarray     # (D,) complex64 (원본 파동장의 Born 에너지 가중 대표 파동)
    roundtrip_fidelity: float          # Wave → Particle → Wave 복소 코사인 정합도
    boundary_sign: float               # +1.0 | -1.0
    scales_used: Tuple[float, ...] = field(default_factory=tuple)
    wave_values: Optional[np.ndarray] = None           # (T, d_model) float32 (v2.1 2-Hop Cross-Hopfield 재조회용)
    query_hop_slot_indices: List[int] = field(default_factory=list)
    boundary_rmsnorm_applied: bool = True

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "source_seq_len_T": int(self.source_seq_len),
            "num_particles_M": int(self.num_particles),
            "compression_ratio": round(float(self.compression_ratio), 3),
            "slot_breakdown": {
                k: int(sum(1 for s in self.slot_types if s == k))
                for k in ("self_anchor", "query_hop", "micro_veto", "hopfield_ctx", "wave_memory")
            },
            "micro_veto_pins": [p.to_dict() for p in self.micro_veto_pins],
            "roundtrip_fidelity": round(float(self.roundtrip_fidelity), 4),
            "boundary_sign": float(self.boundary_sign),
            "num_octaves_K": len(self.scales_used),
            "boundary_rmsnorm_applied": bool(self.boundary_rmsnorm_applied),
            "query_hop_slots": int(len(self.query_hop_slot_indices)),
        }


def _rms_norm_last(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """v2.1 경계면 RMSNorm: 복소 파동→입자 전환 시 에너지 폭주(Loss 리셋) 원천 차단."""
    arr = np.asarray(x, dtype=np.float32)
    rms = np.sqrt(np.mean(arr * arr, axis=-1, keepdims=True) + np.float32(eps))
    return (arr / rms).astype(np.float32)


def _make_orthonormal_projection(in_dim: int, out_dim: int, seed: int) -> np.ndarray:
    """Parseval 에너지·기하 보존을 위한 직교 정규 투영 행렬(QR 분해 기반) 생성."""
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((in_dim, out_dim)).astype(np.float64)
    if in_dim >= out_dim:
        q, _ = np.linalg.qr(mat, mode="reduced")
        return q.astype(np.float32)
    q, _ = np.linalg.qr(mat.T, mode="reduced")
    return q.T.astype(np.float32)


def _softmax_last(x: np.ndarray) -> np.ndarray:
    x_max = np.max(x, axis=-1, keepdims=True)
    ex = np.exp(np.clip(x - x_max, -60.0, 60.0))
    return (ex / (np.sum(ex, axis=-1, keepdims=True) + 1e-12)).astype(np.float32)


class HopfieldFourierWaveParticleBridge:
    """`Ara 2.0` 핵심 브리지: 연속 복소 파동장 $\\Psi \\in \\mathbb{C}^{T \\times D}$ ↔ 이산 입자 $H \\in \\mathbb{R}^{M \\times d}$."""

    def __init__(
        self,
        wave_dim: int = 128,
        d_model: int = 128,
        *,
        num_context_slots: int = 16,
        max_veto_slots: int = 8,
        num_memory_slots: int = 4,
        hopfield_beta: float = 1.6,
        enable_boundary_rmsnorm: bool = True,
        seed: int = 2026,
    ) -> None:
        self.wave_dim = int(wave_dim)
        self.d_model = int(d_model)
        self.num_context_slots = max(4, int(num_context_slots))
        self.max_veto_slots = max(2, int(max_veto_slots))
        self.num_memory_slots = max(0, int(num_memory_slots))
        self.hopfield_beta = float(hopfield_beta)
        self.enable_boundary_rmsnorm = bool(enable_boundary_rmsnorm)
        self.seed = int(seed)

        # 직교 정규 투영: W_w2p (2D, d_model), 수반 역투영: W_p2w = W_w2p.T (d_model, 2D)
        self.W_w2p: np.ndarray = _make_orthonormal_projection(2 * self.wave_dim, self.d_model, seed=self.seed + 11)
        self.W_p2w: np.ndarray = self.W_w2p.T.copy()

        # 연속 Modern Hopfield 프로토타입 쿼리 (M_ctx, d_model)
        self.Q_proto: np.ndarray = _make_orthonormal_projection(
            self.d_model, self.num_context_slots, seed=self.seed + 23
        ).T.copy()

        # 슬롯 유형 구분용 직교 미세 바이어스 (에너지 손상 방지 scale=0.05)
        rng = np.random.default_rng(self.seed + 37)
        self.slot_type_bias: Dict[str, np.ndarray] = {
            name: (rng.standard_normal(self.d_model).astype(np.float32) * np.float32(0.05))
            for name in ("self_anchor", "query_hop", "micro_veto", "hopfield_ctx", "wave_memory")
        }

        # 다미의 불변 '나' 0° PLL 참조 파동 (모든 추론의 슬롯 0 기준 발진기!)
        self.self_pilot_wave: np.ndarray = _token_base_wave("HELIX_SELF_PILOT_0_DEG_ANCHOR", self.wave_dim)

    def _wave_to_ri(self, wave: np.ndarray) -> np.ndarray:
        """복소 파동 (..., D) → 실수·허수 결합 (..., 2D)."""
        arr = np.asarray(wave, dtype=np.complex64)
        if arr.shape[-1] != self.wave_dim:
            # 차원이 다르면 안전하게 패딩 또는 슬라이싱 후 정규화
            out = np.zeros(arr.shape[:-1] + (self.wave_dim,), dtype=np.complex64)
            k = min(arr.shape[-1], self.wave_dim)
            out[..., :k] = arr[..., :k]
            arr = out
        return np.concatenate([np.real(arr), np.imag(arr)], axis=-1).astype(np.float32)

    def _ri_to_wave(self, ri: np.ndarray) -> np.ndarray:
        """실수·허수 결합 (..., 2D) → 단위 정규화 복소 파동 (..., D)."""
        re_part = ri[..., : self.wave_dim]
        im_part = ri[..., self.wave_dim :]
        w = (re_part + 1j * im_part).astype(np.complex64)
        nrm = np.sqrt(np.sum(np.abs(w) ** 2, axis=-1, keepdims=True) + np.float32(1e-8))
        return (w / nrm).astype(np.complex64)

    def wave_to_single_particle(self, wave: np.ndarray, *, slot_type: str = "hopfield_ctx") -> np.ndarray:
        """단일 복소 파동 $\\psi \\in \\mathbb{C}^D$ → 입자 벡터 $p \\in \\mathbb{R}^d$."""
        ri = self._wave_to_ri(wave)
        if self.enable_boundary_rmsnorm:
            ri = _rms_norm_last(ri)
        p = (ri @ self.W_w2p).astype(np.float32)
        if slot_type in self.slot_type_bias:
            p = p + self.slot_type_bias[slot_type]
        return p

    def cross_hopfield_recall(
        self,
        query_particles: np.ndarray,
        wave_values: np.ndarray,
        *,
        wave_keys: Optional[np.ndarray] = None,
        beta: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """v2.1 질의-조건부 Cross-Hopfield ($O(M_q \\cdot T \\cdot d)$): 질의 입자로 파동장에서 직접 연쇄 타깃 회상."""
        q = np.asarray(query_particles, dtype=np.float32)
        single = q.ndim == 1
        if single:
            q = q[None, :]
        v = np.asarray(wave_values, dtype=np.float32)
        k = v if wave_keys is None else np.asarray(wave_keys, dtype=np.float32)
        qn = _rms_norm_last(q)
        kn = _rms_norm_last(k)
        eff_beta = float(self.hopfield_beta if beta is None else beta)
        logits = (eff_beta / math.sqrt(float(self.d_model))) * (qn @ kn.T)
        attn = _softmax_last(logits)  # (M_q, T)
        recalled = (attn @ v).astype(np.float32)
        if single:
            return recalled[0], attn[0]
        return recalled, attn

    def hop2_refine_particles(
        self,
        particles: np.ndarray,
        packet: WaveParticlePacket,
        *,
        residual_weight: float = 0.5,
        beta: Optional[float] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """v2.1 2-Hop 파동장 재조회: 1차 추론 후 질의 입자로 파동장 `wave_values`에서 최종 타깃을 한 번 더 회상."""
        if packet.wave_values is None or not packet.query_hop_slot_indices:
            return particles, None
        out = np.asarray(particles, dtype=np.float32).copy()
        idxs = [i for i in packet.query_hop_slot_indices if 0 <= i < out.shape[0]]
        if not idxs:
            return out, None
        q_cur = out[idxs]
        recalled, attn = self.cross_hopfield_recall(q_cur, packet.wave_values, beta=beta)
        out[idxs] = (out[idxs] + np.float32(residual_weight) * recalled).astype(np.float32)
        return out, attn

    def particles_to_wave(
        self,
        particles: np.ndarray,
        *,
        slot_weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """입자 시퀀스 $H \\in \\mathbb{R}^{M \\times d}$ → 복소 파동 $\\Psi_{\\text{out}} \\in \\mathbb{C}^D$ 역투영."""
        h = np.asarray(particles, dtype=np.float32)
        if h.ndim == 1:
            agg = h
        else:
            if slot_weights is None:
                # 입자 에너지(L2 제곱) 기반 Born 가중 집계
                e = np.sum(h * h, axis=-1) + 1e-8
                w = e / np.sum(e)
            else:
                w = np.asarray(slot_weights, dtype=np.float32)
                w = w / (np.sum(w) + 1e-8)
            agg = np.sum(h * w[:, None], axis=0).astype(np.float32)
        ri = (agg @ self.W_p2w).astype(np.float32)
        return self._ri_to_wave(ri)

    def _select_micro_veto_indices(
        self,
        bundle: UnifiedFieldBundle,
        born_energy: np.ndarray,
    ) -> List[Tuple[int, str]]:
        """초장문 속에서도 숫자·부정·예외·규칙·고에너지 이상치 입자를 우선 선별한다."""
        T = len(bundle.tokens)
        if T == 0:
            return []
        mean_e = float(np.mean(born_energy))
        std_e = float(np.std(born_energy)) + 1e-8

        # 논리 연산자(부정·예외·규칙·수식) 근접 수치는 제약 조건 핵심값으로 우선 가중
        logic_idxs = [
            i for i, r in enumerate(bundle.roles)
            if r in ("ROLE_NEG", "ROLE_EXCEPTION", "ROLE_RULE", "ROLE_MATH_OP")
        ]
        scored: List[Tuple[float, int, str]] = []
        for idx, (tok, role) in enumerate(zip(bundle.tokens, bundle.roles)):
            z = (float(born_energy[idx]) - mean_e) / std_e
            if role == "ROLE_NEG":
                scored.append((100.0 + float(born_energy[idx]), idx, "negation_180_anc_pin"))
            elif role == "ROLE_EXCEPTION":
                scored.append((95.0 + float(born_energy[idx]), idx, "exception_clause_pin"))
            elif role == "ROLE_NUM":
                near_logic = any(abs(idx - li) <= 6 for li in logic_idxs)
                prec_bonus = 2.0 if ("." in tok or tok.startswith("-")) else 0.0
                prox_bonus = 4.0 if near_logic else 0.0
                scored.append((90.0 + prox_bonus + prec_bonus + float(born_energy[idx]), idx, "mellin_number_pin"))
            elif role == "ROLE_RULE":
                scored.append((85.0 + float(born_energy[idx]), idx, "rule_anchor_pin"))
            elif role == "ROLE_MATH_OP":
                scored.append((80.0 + float(born_energy[idx]), idx, "math_operator_pin"))
            elif z >= 1.8:
                scored.append((50.0 + z, idx, "cfar_born_energy_peak"))

        scored.sort(key=lambda x: (-x[0], x[1]))
        chosen: List[Tuple[int, str]] = []
        seen_idx = set()
        for _, idx, reason in scored:
            if idx not in seen_idx:
                chosen.append((idx, reason))
                seen_idx.add(idx)
            if len(chosen) >= self.max_veto_slots:
                break
        # 시간 순서 복원 (Transformer RoPE 상대 위치 보존!)
        chosen.sort(key=lambda x: x[0])
        return chosen

    def wave_to_particles(
        self,
        bundle: UnifiedFieldBundle,
        *,
        memory_waves: Optional[Sequence[np.ndarray]] = None,
        query_wave: Optional[np.ndarray] = None,
    ) -> WaveParticlePacket:
        """외부 파동장 `UnifiedFieldBundle`(길이 $T$)을 Transformer 입자 패킷(길이 $M \\ll T$)으로 변환한다."""
        psi = np.asarray(bundle.psi, dtype=np.complex64)
        if psi.ndim == 1:
            psi = psi[None, :]
        T = int(psi.shape[0])

        # 다중 옥타브 파동이 존재하면 미세·중간·거시 에너지를 통합해 표현력 강화
        if getattr(bundle, "scale_waves", None) is not None and bundle.scale_waves.ndim == 3:
            # Parseval 타이트 프레임 평균 에너지 결합 (원본 0.70 + 다중 옥타브 합 0.30)
            ms_sum = np.mean(bundle.scale_waves, axis=0).astype(np.complex64)
            if ms_sum.shape == psi.shape:
                psi_eff = (np.float32(0.70) * psi + np.float32(0.30) * ms_sum).astype(np.complex64)
            else:
                psi_eff = psi
        else:
            psi_eff = psi

        # 1) Born 에너지 밀도 p_t = |ψ_t|² / Σ|ψ|²
        raw_energy = np.sum(np.abs(psi_eff) ** 2, axis=-1).astype(np.float32)
        born_weights = (raw_energy / (float(np.sum(raw_energy)) + 1e-8)).astype(np.float32)

        # 원본 파동장 대표 파동 (충실도·검증 기준선)
        pooled_wave = np.sum(psi_eff * born_weights[:, None], axis=0).astype(np.complex64)
        pooled_wave = (pooled_wave / np.float32(np.sqrt(np.sum(np.abs(pooled_wave) ** 2)) + 1e-8)).astype(np.complex64)

        # 전체 시퀀스 실수-입자 투영 V ∈ ℝ^{T × d_model} ($O(T · D · d)$) + v2.1 경계 RMSNorm 안정화
        ri_seq = self._wave_to_ri(psi_eff)
        if self.enable_boundary_rmsnorm:
            ri_seq = _rms_norm_last(ri_seq)
        V = (ri_seq @ self.W_w2p).astype(np.float32)

        slot_vectors: List[np.ndarray] = []
        slot_types: List[str] = []
        query_hop_slot_indices: List[int] = []

        # Slot 0: 불변 '나' 0° 기준 참조광 입자
        self_p = self.wave_to_single_particle(self.self_pilot_wave, slot_type="self_anchor")
        slot_vectors.append(self_p)
        slot_types.append("self_anchor")

        # v2.1 경로 Q: 1-Hop 질의-조건부 Cross-Hopfield (질의 파동으로 파동장에서 핵심 1차 단서를 즉시 회상!)
        if query_wave is not None:
            q_base = self.wave_to_single_particle(query_wave, slot_type="query_hop")
            q_hop1, _ = self.cross_hopfield_recall(q_base, V, beta=self.hopfield_beta * 1.5)
            query_hop_slot_indices.append(len(slot_vectors))
            slot_vectors.append((q_base + np.float32(0.5) * q_hop1).astype(np.float32))
            slot_types.append("query_hop")

        # 경로 A: Micro-Veto 고해상도 고정 입자 (숫자·부정·예외·규칙·이상치)
        veto_picks = self._select_micro_veto_indices(bundle, raw_energy)
        micro_veto_pins: List[MicroVetoPin] = []
        for tok_idx, reason in veto_picks:
            # 원본 고해상도 particle_wave가 있으면 직접 블렌딩해 숫자/부정 위상을 100% 보존
            w_tok = psi_eff[tok_idx]
            if getattr(bundle, "particle_waves", None) is not None and tok_idx < bundle.particle_waves.shape[0]:
                w_tok = (np.float32(0.55) * w_tok + np.float32(0.45) * bundle.particle_waves[tok_idx]).astype(
                    np.complex64
                )
            p_veto = self.wave_to_single_particle(w_tok, slot_type="micro_veto")
            slot_idx = len(slot_vectors)
            slot_vectors.append(p_veto)
            slot_types.append("micro_veto")
            micro_veto_pins.append(
                MicroVetoPin(
                    slot_idx=slot_idx,
                    token_idx=tok_idx,
                    token=bundle.tokens[tok_idx] if tok_idx < len(bundle.tokens) else "",
                    role=bundle.roles[tok_idx] if tok_idx < len(bundle.roles) else "ROLE_CONTENT",
                    born_energy=float(born_weights[tok_idx]),
                    reason=reason,
                )
            )

        # 경로 B: Born-Weighted Modern Hopfield 연속 어트랙터 문맥 압축 ($O(M_ctx · T · d)$)
        M_ctx = min(self.num_context_slots, max(4, T))
        Q = self.Q_proto[:M_ctx]  # (M_ctx, d_model)
        # 시간 창 커버리지 바이어스: M_ctx 슬롯이 초장문 시작~끝 전체를 빠짐없이 커버하도록 가우시안 창 부여
        t_norm = np.linspace(0.0, 1.0, T, dtype=np.float32)[None, :]  # (1, T)
        s_centers = np.linspace(0.0, 1.0, M_ctx, dtype=np.float32)[:, None]  # (M_ctx, 1)
        sigma = max(0.08, 1.2 / float(M_ctx))
        window_prior = -0.5 * ((t_norm - s_centers) / sigma) ** 2  # (M_ctx, T)

        scale = 1.0 / math.sqrt(float(self.d_model))
        logits = (self.hopfield_beta * scale) * (Q @ V.T) + np.float32(0.65) * window_prior
        # Born 에너지 로그 가중 추가 (중요 파동봉 집중!)
        logits = logits + np.float32(0.25) * np.log(born_weights[None, :] + np.float32(1e-6))
        hopfield_attn = _softmax_last(logits)  # (M_ctx, T)
        P_ctx = (hopfield_attn @ V).astype(np.float32)  # (M_ctx, d_model)

        for i in range(M_ctx):
            slot_vectors.append(P_ctx[i] + self.slot_type_bias["hopfield_ctx"])
            slot_types.append("hopfield_ctx")

        # 경로 C: Reverse-Hebbian 장기기억 회상 파동 슬롯
        if memory_waves and self.num_memory_slots > 0:
            for mw in list(memory_waves)[: self.num_memory_slots]:
                slot_vectors.append(self.wave_to_single_particle(mw, slot_type="wave_memory"))
                slot_types.append("wave_memory")

        particles = np.stack(slot_vectors, axis=0).astype(np.float32)
        M = int(particles.shape[0])

        # Wave → Particle → Wave 복원 충실도(Round-Trip Fidelity) 실측
        ctx_slice = P_ctx  # 바이어스 제외 순수 문맥 입자로 정확한 역투영 검증
        reconstructed_wave = self.particles_to_wave(ctx_slice, slot_weights=np.ones(M_ctx, dtype=np.float32))
        dot = complex(np.vdot(pooled_wave, reconstructed_wave))
        roundtrip_fidelity = float(abs(dot))

        return WaveParticlePacket(
            particles=particles,
            slot_types=slot_types,
            source_seq_len=T,
            num_particles=M,
            compression_ratio=float(T) / float(max(1, M)),
            micro_veto_pins=micro_veto_pins,
            hopfield_attn=hopfield_attn,
            born_weights=born_weights,
            source_pooled_wave=pooled_wave,
            roundtrip_fidelity=roundtrip_fidelity,
            boundary_sign=float(bundle.boundary_sign),
            scales_used=tuple(bundle.scales),
            wave_values=V,
            query_hop_slot_indices=query_hop_slot_indices,
            boundary_rmsnorm_applied=self.enable_boundary_rmsnorm,
        )
