"""다미 4판(헬릭스) 잠든 DNA 보관소(Dormant DNA Vault) 패키지."""

from .registry import DEFAULT_REGISTRY_PATH, DNAVaultRegistry
from .schema import DNACard, DNASlot, DNAStatus, EvidenceRecord, ScaleTrigger, TransitionLog
from .seed_catalog import build_initial_seed_registry, ensure_seed_registry_file
from .slots import DNAPlugin, NoOpPlugin, ShadowSlotContext

__all__ = [
    "DEFAULT_REGISTRY_PATH",
    "DNACard",
    "DNAPlugin",
    "DNASlot",
    "DNAStatus",
    "DNAVaultRegistry",
    "EvidenceRecord",
    "NoOpPlugin",
    "ScaleTrigger",
    "ShadowSlotContext",
    "TransitionLog",
    "build_initial_seed_registry",
    "ensure_seed_registry_file",
]
