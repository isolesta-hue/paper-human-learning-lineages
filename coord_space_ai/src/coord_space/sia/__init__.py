r"""Sia 2.0 (`Sia-Next`): 자가재구성 뉴로모픽 가변 반도체 두뇌 패키지.

핵심 불변식: `0% Attention · 0% Softmax · 0% Backprop`
  - 단일 공유 3D 입체 멤리스터 뉴런 격자 (`MemristorLattice`)
  - 3대 완전 분리 국소 규칙 (`Tri-Rule Dynamics`: 가변 논리 게이트 · 콘웨이 자발 항상성 CA · 랭턴 개미 보행)
  - 무선 4대 화학물질 방송망 (`NeuromodulatorBus`: DA · ACh · NE · 5-HT)
  - 실시간 무영향 2채널 장노출 필름 → 사후 도파민 흙바닥 지형 침식 (`SiaBrainEngine`)
  - 아라 2.0 파동장 몸통 핫스왑 합체 어댑터 (`SiaReasoningCoreAdapter`)
"""

from __future__ import annotations

from .memristor_lattice import LatticeConfig, MemristorLattice
from .neuromodulator_bus import GateModeParameters, NeuromodulatorBus, NeuromodulatorState
from .sia_brain_engine import SiaBrainEngine, SiaCycleReport, SiaReasoningCoreAdapter
from .tri_rule_dynamics import (
    WalkerPopulation,
    step_conway_homeostatic_ca,
    step_langton_signal_walkers,
    step_neuron_gates,
)

SIA_VERSION = "2.0.0-alpha"

__all__ = [
    "SIA_VERSION",
    "NeuromodulatorState",
    "GateModeParameters",
    "NeuromodulatorBus",
    "LatticeConfig",
    "MemristorLattice",
    "WalkerPopulation",
    "step_neuron_gates",
    "step_conway_homeostatic_ca",
    "step_langton_signal_walkers",
    "SiaCycleReport",
    "SiaBrainEngine",
    "SiaReasoningCoreAdapter",
]
