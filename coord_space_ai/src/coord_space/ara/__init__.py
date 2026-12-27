r"""Ara 2.0 (`Ara-Next`): 파동-입자 이중성 하이브리드 아키텍처 패키지.

다미(`Prism-Field 2.0`)의 $O(T \log T)$ 연속 복소 파동장·`B0` 보안 방화벽·`Reverse-Hebbian` 파동 기억·
`180° ANC` 모순 탐지·`0% eval()` 좌표 기하 검증을 몸통으로 계승하고,
`Hopfield–Fourier Wave-to-Particle Bridge`를 통해 압축된 $M$개 핵심 입자($M \ll T$) 위에서
현대적 Transformer (`RMSNorm · RoPE · GQA · SwiGLU`) 사고 코어를 실행하는 하이브리드 엔진이다.

또한 `ReasoningCoreProtocol` 및 `PluggableExternalCoreAdapter`를 통해
외부 오픈소스 SLM 또는 향후 시아(`Sia-Next`) 파생 코어를 동일한 파동장 몸통 위에
핫스왑 장착하여 멀티에이전트·군집 연구로 확장할 수 있다.
"""

from __future__ import annotations

from .wave_particle_bridge import (
    HopfieldFourierWaveParticleBridge,
    MicroVetoPin,
    WaveParticlePacket,
    encode_outer_wave_field,
)
from .transformer_reasoning_core import (
    AraTransformerConfig,
    AraTransformerCore,
    PluggableExternalCoreAdapter,
    ReasoningCoreOutput,
    ReasoningCoreProtocol,
)
from .ara_hybrid_engine import (
    AraHybridEngine,
    AraInferenceTrace,
    AraVerificationResult,
)

ARA_VERSION = "2.1.0-phase2-verified"

__all__ = [
    "ARA_VERSION",
    "MicroVetoPin",
    "WaveParticlePacket",
    "HopfieldFourierWaveParticleBridge",
    "encode_outer_wave_field",
    "ReasoningCoreProtocol",
    "ReasoningCoreOutput",
    "AraTransformerConfig",
    "AraTransformerCore",
    "PluggableExternalCoreAdapter",
    "AraVerificationResult",
    "AraInferenceTrace",
    "AraHybridEngine",
]
