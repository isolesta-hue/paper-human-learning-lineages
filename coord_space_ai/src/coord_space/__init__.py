"""coord_space: 20x20x20 3D 좌표계 기반 입자·규칙 AI 연구 프로토타입."""

from .space import CoordinateSpace, Particle
from .rules import (
    BaseRule,
    ElectromagneticRule,
    GravityRule,
    HarmonicBondRule,
    RuleComposer,
)

__all__ = [
    "CoordinateSpace",
    "Particle",
    "BaseRule",
    "ElectromagneticRule",
    "GravityRule",
    "HarmonicBondRule",
    "RuleComposer",
]
