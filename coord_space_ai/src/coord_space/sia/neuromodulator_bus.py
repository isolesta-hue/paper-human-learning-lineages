r"""Sia 2.0 무선 4대 화학물질 방송망 (`NeuromodulatorBus` — 바이오넷 & C. elegans 원리 계승).

유선 배선(멤리스터 지형)을 물리적으로 뜯어고치지 않고도,
칩 전체에 무선으로 방송되는 4대 신경조절물질(`DA · ACh · NE · 5-HT`) 농도만으로
개별 뉴런 소자의 논리 게이트 성격(`STRICT_AND` ↔ `FLEXIBLE_OR` ↔ `XOR_NOVELTY`)과
개미 신호의 탐색 반경, 그리고 사후 지형 침식(학습/수면 정리)을 실시간 전환한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict


def _clip(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, float(v))))


@dataclass
class NeuromodulatorState:
    """전역 무선 화학물질 농도 벡터."""

    dopamine: float = 0.0         # [-1.0, +1.0] 예측 오차/보상 → 지형 침식 방향·강도
    acetylcholine: float = 0.50   # [ 0.0,  1.0] 집중·정밀 검증 → STRICT_AND 게이트 강화
    norepinephrine: float = 0.25  # [ 0.0,  1.0] 놀람·탐색·창의 → FLEXIBLE_OR / XOR_NOVELTY 강화
    serotonin: float = 0.20       # [ 0.0,  1.0] 안정·수면 정리 → 지형 평탄화 & 잡음 증발

    def clamped(self) -> "NeuromodulatorState":
        return NeuromodulatorState(
            dopamine=_clip(self.dopamine, -1.0, 1.0),
            acetylcholine=_clip(self.acetylcholine, 0.0, 1.0),
            norepinephrine=_clip(self.norepinephrine, 0.0, 1.0),
            serotonin=_clip(self.serotonin, 0.0, 1.0),
        )

    def to_dict(self) -> Dict[str, float]:
        c = self.clamped()
        return {
            "dopamine": round(c.dopamine, 4),
            "acetylcholine": round(c.acetylcholine, 4),
            "norepinephrine": round(c.norepinephrine, 4),
            "serotonin": round(c.serotonin, 4),
        }


@dataclass(frozen=True)
class GateModeParameters:
    """현재 화학물질 농도에서 유도되는 가변 소자·보행자·지형 실시간 제어 파라미터."""

    dominant_mode: str            # STRICT_AND | FLEXIBLE_OR | XOR_NOVELTY | SLEEP_PRUNE | BALANCED
    threshold_bias: float         # 뉴런 발화 문턱 전역 이동량
    and_coincidence_gain: float   # 동시 다입력(>=2) 일치 요구 강도 (높을수록 AND 게이트화)
    and_single_penalty: float     # 단독 입력(==1) 억제량 (STRICT_AND 시 잡음 차단)
    xor_novelty_gain: float       # 비대칭/단독 경계 신호 가산 (높을수록 XOR/놀람 감지화)
    walker_explore_prob: float    # 개미 신호가 지형 주경로 밖 새 길을 탐색할 확률
    walker_terrain_beta: float    # 개미 신호가 멤리스터 지형 경사를 따르는 민감도
    terrain_decay_rate: float     # 수면/안정 시 약한 지형 흔적의 자연 평탄화율

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dominant_mode": self.dominant_mode,
            "threshold_bias": round(self.threshold_bias, 4),
            "and_coincidence_gain": round(self.and_coincidence_gain, 4),
            "and_single_penalty": round(self.and_single_penalty, 4),
            "xor_novelty_gain": round(self.xor_novelty_gain, 4),
            "walker_explore_prob": round(self.walker_explore_prob, 4),
            "walker_terrain_beta": round(self.walker_terrain_beta, 4),
            "terrain_decay_rate": round(self.terrain_decay_rate, 5),
        }


class NeuromodulatorBus:
    """무선 4대 화학물질 방송기 및 모드 프리셋 제어기."""

    def __init__(self, initial: NeuromodulatorState | None = None) -> None:
        self.state: NeuromodulatorState = (initial or NeuromodulatorState()).clamped()

    def set_preset(self, mode_name: str) -> NeuromodulatorState:
        """대표적인 생체 인지 모드로 무선 화학물질 농도를 일괄 전환한다."""
        key = str(mode_name or "balanced").strip().lower()
        if key in ("focus", "strict_and", "and", "precision"):
            self.state = NeuromodulatorState(dopamine=0.0, acetylcholine=0.92, norepinephrine=0.08, serotonin=0.25)
        elif key in ("explore", "novelty", "or", "xor", "creative"):
            self.state = NeuromodulatorState(dopamine=0.0, acetylcholine=0.12, norepinephrine=0.92, serotonin=0.10)
        elif key in ("sleep", "prune", "calm", "consolidate"):
            self.state = NeuromodulatorState(dopamine=0.0, acetylcholine=0.20, norepinephrine=0.05, serotonin=0.95)
        else:
            self.state = NeuromodulatorState(dopamine=0.0, acetylcholine=0.50, norepinephrine=0.25, serotonin=0.20)
        return self.state

    def broadcast_dopamine(self, reward_error: float) -> float:
        """예측 오차/보상 스칼라를 도파민 채널에 방송한다."""
        self.state = NeuromodulatorState(
            dopamine=_clip(reward_error, -1.0, 1.0),
            acetylcholine=self.state.acetylcholine,
            norepinephrine=self.state.norepinephrine,
            serotonin=self.state.serotonin,
        )
        return self.state.dopamine

    def broadcast_surprise(self, surprise_level: float) -> NeuromodulatorState:
        """모순·예측 실패 등 놀람 발생 시 노르에피네프린을 급상승시켜 탐색 모드로 전환한다."""
        s = _clip(surprise_level, 0.0, 1.0)
        self.state = NeuromodulatorState(
            dopamine=self.state.dopamine,
            acetylcholine=_clip(0.55 - 0.40 * s, 0.05, 0.95),
            norepinephrine=_clip(0.25 + 0.70 * s, 0.05, 0.98),
            serotonin=_clip(0.20 * (1.0 - 0.5 * s), 0.05, 0.95),
        )
        return self.state

    def compute_gate_params(self) -> GateModeParameters:
        """현재 화학물질 농도로부터 모든 교차점 소자에 적용할 실시간 게이트 파라미터를 계산한다."""
        st = self.state.clamped()
        ach = st.acetylcholine
        ne = st.norepinephrine
        sht = st.serotonin

        if sht >= 0.75:
            dom = "SLEEP_PRUNE"
        elif ach >= 0.72 and ne <= 0.35:
            dom = "STRICT_AND"
        elif ne >= 0.70 and ach <= 0.35:
            dom = "XOR_NOVELTY"
        elif ne >= 0.50 and ach < 0.50:
            dom = "FLEXIBLE_OR"
        else:
            dom = "BALANCED"

        # ACh가 높으면 문턱 상승 + 동시 다입력 요구(AND), NE가 높으면 문턱 하강 + 비대칭/탐색(OR/XOR)
        threshold_bias = 0.60 * (ach - 0.50) - 0.55 * (ne - 0.25) + 0.40 * (sht - 0.20)
        and_coincidence_gain = _clip(0.15 + 0.95 * ach - 0.35 * ne, 0.0, 1.3)
        and_single_penalty = _clip(0.85 * max(0.0, ach - 0.45) - 0.30 * ne, 0.0, 0.75)
        xor_novelty_gain = _clip(0.95 * max(0.0, ne - 0.30) - 0.40 * max(0.0, ach - 0.50), 0.0, 0.95)
        walker_explore_prob = _clip(0.06 + 0.58 * ne - 0.22 * ach, 0.02, 0.72)
        walker_terrain_beta = _clip(2.4 + 2.2 * ach - 1.6 * ne, 0.4, 5.0)
        terrain_decay_rate = _clip(0.0015 + 0.045 * max(0.0, sht - 0.25), 0.001, 0.05)

        return GateModeParameters(
            dominant_mode=dom,
            threshold_bias=threshold_bias,
            and_coincidence_gain=and_coincidence_gain,
            and_single_penalty=and_single_penalty,
            xor_novelty_gain=xor_novelty_gain,
            walker_explore_prob=walker_explore_prob,
            walker_terrain_beta=walker_terrain_beta,
            terrain_decay_rate=terrain_decay_rate,
        )
