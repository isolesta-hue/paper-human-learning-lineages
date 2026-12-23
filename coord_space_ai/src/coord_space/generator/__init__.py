"""Helix Stage 2: `0% Attention` 자모 쿼크·파동 자유 문장 생성기 및 '말하기 전 다시 읽기' 자가 점검 패키지."""

from .quark_tokenizer import (
    BOS_QUARK_ID,
    CHO_VOCAB_SIZE,
    EOS_QUARK_ID,
    GEN_ID_TO_QUARK,
    GEN_NUM_QUARKS,
    GEN_QUARK_TO_ID,
    JONG_VOCAB_SIZE,
    JUNG_VOCAB_SIZE,
    SEP_QUARK_ID,
    SPACE_QUARK_ID,
    decode_char_triplet,
    decode_text_triplets,
    encode_char_triplet,
    encode_text_triplets,
    has_korean_batchim,
    text_to_padded_array,
)
from .self_monitor import MonitorCheckResult, MonitoredUtterance, SelfMonitoringRereadLoop
from .wave_decoder_0attn import (
    HAS_TORCH,
    INTENT_NAMES,
    INTENT_TO_ID,
    LANG_NAMES,
    LANG_TO_ID,
    NUM_ACTIONS,
    NUM_INTENTS,
    NUM_ROLES,
    ROLE_NAMES,
    STYLE_NAMES,
    STYLE_TO_ID,
    PhaseCursorWaveBuffer,
    align_target_with_role_cursors,
)

__all__ = [
    "BOS_QUARK_ID",
    "EOS_QUARK_ID",
    "SPACE_QUARK_ID",
    "SEP_QUARK_ID",
    "GEN_ID_TO_QUARK",
    "GEN_QUARK_TO_ID",
    "GEN_NUM_QUARKS",
    "CHO_VOCAB_SIZE",
    "JUNG_VOCAB_SIZE",
    "JONG_VOCAB_SIZE",
    "encode_char_triplet",
    "decode_char_triplet",
    "encode_text_triplets",
    "decode_text_triplets",
    "has_korean_batchim",
    "text_to_padded_array",
    "ROLE_NAMES",
    "NUM_ROLES",
    "NUM_ACTIONS",
    "INTENT_NAMES",
    "INTENT_TO_ID",
    "NUM_INTENTS",
    "LANG_NAMES",
    "LANG_TO_ID",
    "STYLE_NAMES",
    "STYLE_TO_ID",
    "PhaseCursorWaveBuffer",
    "align_target_with_role_cursors",
    "MonitorCheckResult",
    "MonitoredUtterance",
    "SelfMonitoringRereadLoop",
    "HAS_TORCH",
]

if HAS_TORCH:
    from .wave_decoder_0attn import CausalWaveStateLayer, HelixWaveDecoder0Attn

    __all__ += ["CausalWaveStateLayer", "HelixWaveDecoder0Attn"]
