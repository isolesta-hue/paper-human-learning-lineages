"""Step 3: `Dami Studio` 초경량 3-패널 챗봇 UI 패키지 (`0% Attention · 4GB RAM 최적화`)."""

from .ascii_avatar_converter import image_to_contour_ascii, render_coord_space_hires_ascii
from .wiki_tts_bridge import (
    ask_gemini_for_human_reference,
    fetch_wikipedia_summary_live,
    synthesize_speech_mp3_b64,
)

try:
    from .server import DamiStudioController, create_app
except ImportError:
    DamiStudioController = None  # type: ignore[assignment]
    create_app = None  # type: ignore[assignment]

__all__ = [
    "image_to_contour_ascii",
    "render_coord_space_hires_ascii",
    "fetch_wikipedia_summary_live",
    "ask_gemini_for_human_reference",
    "synthesize_speech_mp3_b64",
    "DamiStudioController",
    "create_app",
]
