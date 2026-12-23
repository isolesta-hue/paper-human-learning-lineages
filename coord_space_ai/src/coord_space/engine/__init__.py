"""PyTorch 기반 Helix v3.2 (Phase 3-B) 241k 정예 코어 · CT 3면도 · 시퀀스 규칙 · 이동·배치 통합 엔진."""

from .activation import MultiLevelFiring, compute_homeostasis_loss
from .asic_reader import ASICPatternReader, GlobalWorkspace
from .decomp_memory import DecompReassemblyOutput, TopDownDecompReassembly
from .fusion import MetaFusionRule
from .hippocampus import EpisodicSlot, HippocampalEpisodicMemory, HippocampalMemoryBank
from .laws import (
    ActiveDirectedSignalLaw,
    GlobalGravityFieldLaw,
    InteractionLaw,
    LawDelta,
    LocalEMBondLaw,
    RuleEngine,
    SelectiveChannelLaw,
    WaveFieldLaw,
)
from .wave_field import CompressedGaugeWaveField, WaveFieldOutput
from .model import CoordSpaceModel, HelixModel, Physics3DAdapter, TextTokenAdapter
from .pattern_integrator import CelestialMacroLayer, PatternMovementIntegrator, sinkhorn_log_matching
from .quarks import JamoQuarkComposer, JamoQuarkMemory
from .reference import DifferentialAttentionLayer, EmbeddingDiffSubstrate, EmbeddingSubstrateOutput
from .resolution import (
    CosineEMACodebookQuantizer,
    DNAVisionPatchAdapter,
    ParticleCodebookQuantizer,
    ParticleToTriPlaneDecoder,
)
from .state import ParticleState, check_axioms
from .triplane import SequenceRulePlugin, TriPlaneCTPlugin, TriPlaneOutput

__all__ = [
    "ParticleState",
    "check_axioms",
    "MultiLevelFiring",
    "compute_homeostasis_loss",
    "JamoQuarkMemory",
    "JamoQuarkComposer",
    "ASICPatternReader",
    "GlobalWorkspace",
    "DecompReassemblyOutput",
    "TopDownDecompReassembly",
    "TriPlaneOutput",
    "TriPlaneCTPlugin",
    "SequenceRulePlugin",
    "CelestialMacroLayer",
    "PatternMovementIntegrator",
    "sinkhorn_log_matching",
    "DifferentialAttentionLayer",
    "EmbeddingDiffSubstrate",
    "EmbeddingSubstrateOutput",
    "MetaFusionRule",
    "EpisodicSlot",
    "HippocampalMemoryBank",
    "HippocampalEpisodicMemory",
    "LawDelta",
    "InteractionLaw",
    "LocalEMBondLaw",
    "GlobalGravityFieldLaw",
    "ActiveDirectedSignalLaw",
    "SelectiveChannelLaw",
    "WaveFieldLaw",
    "CompressedGaugeWaveField",
    "WaveFieldOutput",
    "RuleEngine",
    "TextTokenAdapter",
    "Physics3DAdapter",
    "DNAVisionPatchAdapter",
    "ParticleCodebookQuantizer",
    "CosineEMACodebookQuantizer",
    "ParticleToTriPlaneDecoder",
    "CoordSpaceModel",
    "HelixModel",
]
