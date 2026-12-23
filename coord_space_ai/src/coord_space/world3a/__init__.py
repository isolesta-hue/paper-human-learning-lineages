"""Helix Stage 3A: 동화 부트스트랩 · 다중 관계 · 다중 관점 카메라 · 24×24 좌표 시뮬레이션 · 외부 백과사전 · 참을성 제어."""

from .external_library import (
    ExternalReferenceBook,
    ExternalReferenceShelf,
    LibraryAwareHelixAgent,
    ReferencePage,
)
from .hf_fairy_loader import (
    extract_korean_story_facts,
    fetch_english_wikipedia_pages,
    fetch_hf_rows,
    fetch_korean_fairy_tales,
    fetch_korean_wikipedia_pages,
)
from .story_world_2d import (
    EMOTION_VALENCE,
    LANDMARK_COORDS_24,
    CharacterState2D,
    PatienceController,
    StoryWorld2D,
    nearest_landmark_24,
    project_grid_to_wave,
)

__all__ = [
    "fetch_hf_rows",
    "fetch_korean_fairy_tales",
    "fetch_korean_wikipedia_pages",
    "fetch_english_wikipedia_pages",
    "extract_korean_story_facts",
    "ReferencePage",
    "ExternalReferenceBook",
    "ExternalReferenceShelf",
    "LibraryAwareHelixAgent",
    "LANDMARK_COORDS_24",
    "EMOTION_VALENCE",
    "CharacterState2D",
    "StoryWorld2D",
    "PatienceController",
    "nearest_landmark_24",
    "project_grid_to_wave",
]
