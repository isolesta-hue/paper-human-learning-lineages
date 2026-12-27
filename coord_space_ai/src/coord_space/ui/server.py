r"""Step 3: `Dami Studio` 초경량 3-패널 챗봇 FastAPI 백엔드 (`0% Attention · 4GB RAM 최적화`).

아키텍처:
  - 백엔드: FastAPI + Uvicorn (`~70MB RAM`, Node.js 불필요)
  - 코어 엔진: `HelixLivingRuntime` (`D=256/512` 파동 기억 + `Q9-Branch` 가지 뻗기/가지치기 + `HelixBidirectionalEncoder` 양방향 인코더 + `SelfQuarantineGate` 자아 검역소 + `DopplerSelectiveSleepEngine` 도플러 선택 수면 + `AutoScalingAdvisor` 자동 최적 스케일링)
  - 0% 증류 외부 지식 사다리:
      Tier 1 내부 `.helixmem` -> Tier 2 고정 `.helixlib` 백과사전 -> Tier 2.5 공식 Wikipedia REST API (`CC-BY-SA`) -> Tier 3 사용자 직접 가르치기 (+ 사람 참고 전용 선택적 Gemini 도우미, `.helixmem` 자동 주입 원천 차단!)
  - 아바타 & 음성:
      인간 축(학생 다미 5포즈) <-> AI 축(`Records of Humanity` 2포즈), 고해상도 윤곽선 아스키 / 일러스트 슬라이드 / Live2D 확장 슬롯, `edge-tts` + `Web Speech API` 오프라인 폴백.
"""

from __future__ import annotations

import base64
import datetime
import io
import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..agent.living_runtime import HardwareBudget, HelixLivingRuntime
from ..agent.unified_agent import HelixUnifiedAgent
from ..curriculum.disk_helix_archive import DiskBackedWaveBook
from ..curriculum.offline_helixlib import OfflineHelixLibrary
from ..encoder.bidirectional_encoder import DualStreamEncoding, _clean_entity
from ..space import CoordinateSpace
from ..study_step4.local_exam_inbox import LocalExamManager
from ..world3a.external_library import ExternalReferenceBook, ExternalReferenceShelf
from .ascii_avatar_converter import render_coord_space_hires_ascii
from .ascii_diorama_renderer import render_semantic_ascii_diorama
from .wiki_tts_bridge import (
    ask_gemini_for_human_reference,
    fetch_wikipedia_summary_live,
    synthesize_speech_mp3_b64,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
AVATAR_PACK_PATH = STATIC_DIR / "avatars" / "avatar_ascii_pack.json"


# ----------------------------------------------------------------------
# Pydantic 요청 모델
# ----------------------------------------------------------------------


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=6000)
    mode: str = Field(default="auto")  # "auto" | "ask" | "learn_textbook" | "learn_untrusted"
    scope: str = Field(default="현실")
    axis: str = Field(default="auto")  # "auto" | "human" | "ai_book"
    allow_wiki_live: bool = Field(default=True)


class OxFeedbackRequest(BaseModel):
    feedback: str = Field(..., pattern="^[OXox]$")


class TeachHumanRequest(BaseModel):
    scope: str = Field(default="현실")
    entity: str = Field(default="")
    relation: str = Field(default="definition")
    value: str = Field(default="")
    raw_text: str = Field(default="")


class WikiLookupRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=200)
    lang: str = Field(default="ko")
    learn: bool = Field(default=False)
    scope: str = Field(default="현실")


class GeminiHumanRefRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    api_key: str = Field(..., min_length=4, max_length=300)
    model: str = Field(default="gemini-2.5-flash")


class GraphAnalyzeRequest(BaseModel):
    points: List[List[float]] = Field(..., min_length=3)
    graph_name: str = Field(default="관측그래프")
    commit: bool = Field(default=False)


class AxisSwitchRequest(BaseModel):
    axis: str = Field(default="auto")  # "auto" | "human" | "ai_book"
    pose: Optional[str] = None


class AutoScaleRequest(BaseModel):
    execute: bool = Field(default=False)
    max_wave_dim: Optional[int] = None


class SensoryPerceiveRequest(BaseModel):
    image_b64: Optional[str] = Field(default=None)         # 웹캠/이미지 PNG·JPG base64 (data URL 허용)
    audio_pcm: Optional[List[float]] = Field(default=None) # 마이크 1D float PCM 샘플
    sample_rate: int = Field(default=16000)
    tactile_grid: Optional[List[List[float]]] = Field(default=None)  # 2D 촉각 압력 행렬
    force_xyz: Optional[List[float]] = Field(default=None)
    temperature_c: float = Field(default=25.0)
    indentation_mm: float = Field(default=0.5)
    learn_concept: str = Field(default="")                 # 비어 있으면 D139 무오염 순수 지각·인식만 수행!
    description_ko: str = Field(default="")


class YouTubeStudyRequest(BaseModel):
    url: str = Field(..., min_length=4, max_length=300)
    concept_override: str = Field(default="")
    extra_caption: str = Field(default="")
    allow_network: bool = Field(default=True)


class SleepRequest(BaseModel):
    drift_thresh: float = Field(default=0.06)
    max_sleep_frac: float = Field(default=0.25)


class TtsRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=600)
    axis: str = Field(default="human")
    rate: str = Field(default="-8%")
    pitch: str = Field(default="-6Hz")
    pose: str = Field(default="")
    lineage: str = Field(default="dami")


class LineageChatRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=20000)
    target: str = Field(default="dami", max_length=16)  # "dami" | "ara" | "sia" | "trio"
    mode: str = Field(default="auto")
    allow_wiki_live: bool = Field(default=True)
    sia_chemical_mode: Optional[str] = Field(default=None)


class SiaChemicalRequest(BaseModel):
    preset: str = Field(default="balanced", max_length=32)
    dopamine: Optional[float] = Field(default=None)


class AgentToolRunRequest(BaseModel):
    tool_id: str = Field(..., min_length=2, max_length=80)
    arguments: Dict[str, Any] = Field(default_factory=dict)
    user_approved: bool = Field(default=False)
    allow_network: bool = Field(default=True)


class SpatialAssembleRequest(BaseModel):
    prompt: str = Field(default="자전거 타는 펠리컨", max_length=300)


class VisualBoardRenderRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=600)
    mode: str = Field(default="auto", max_length=32)  # "auto" | "coord_scene" | "dot_anim" | "math_plot" | "flow_diagram"
    spec: Optional[Dict[str, Any]] = Field(default=None)


class AraMcpCallRequest(BaseModel):
    method: str = Field(default="tools/call", max_length=60)
    tool_name: str = Field(default="wave_contradiction_anc", max_length=80)
    arguments: Dict[str, Any] = Field(default_factory=dict)


class ExamStartRequest(BaseModel):
    set_id: str = Field(..., min_length=2, max_length=80)
    subject_filter: str = Field(default="ALL", max_length=80)
    batch_limit: int = Field(default=0, ge=0, le=2000)
    only_unattempted: bool = Field(default=True)


class HintCoachRequest(BaseModel):
    hint_text: str = Field(..., min_length=2, max_length=1500)
    scope: Optional[str] = None


class AutonomousStartRequest(BaseModel):
    mode: str = Field(default="auto")  # "auto" | "dream_play" | "youtube"
    background: bool = Field(default=True)
    max_cycles: int = Field(default=0, ge=0, le=50)
    youtube_url: Optional[str] = None
    commit_verified_laws: bool = Field(default=True)
    allow_network: bool = Field(default=True)


class AutonomousProposalResponse(BaseModel):
    accept: bool = Field(...)
    mode: str = Field(default="auto")


class AutonomousIdleSimRequest(BaseModel):
    idle_seconds: float = Field(default=200.0, ge=0.0, le=86400.0)
    force_propose: bool = Field(default=False)


class AnchorAuditRequest(BaseModel):
    auto_heal: bool = Field(default=True)
    seed_missing: bool = Field(default=True)


class Mario11RunRequest(BaseModel):
    world: str = Field(default="all")  # "all" | "W1-1_KINDERGARTEN" | "W1-2_ELEMENTARY" | "W1-3_MIDDLE" | "W1-4_HIGH"
    max_practice_bosses: int = Field(default=8, ge=0, le=60)
    commit_to_brain: bool = Field(default=True)
    use_reflect_2x: bool = Field(default=False)


class RuleContextRequest(BaseModel):
    space: Optional[str] = Field(default=None, max_length=60)
    protocol_id: Optional[str] = Field(default=None, max_length=80)
    force_attempt: Optional[bool] = Field(default=None)


class RuleExperienceLearnRequest(BaseModel):
    experience_text: str = Field(..., min_length=2, max_length=4000)
    content_text: Optional[str] = Field(default=None, max_length=4000)
    space_hint: str = Field(default="", max_length=60)
    source_label: str = Field(default="studio_experience", max_length=80)
    commit_to_brain: bool = Field(default=True)


class RuleArbitrateRequest(BaseModel):
    scenario: str = Field(default="impulse_vs_ethics", max_length=60)
    space: str = Field(default="도서관", max_length=60)
    urgency: float = Field(default=0.90, ge=0.0, le=1.0)


class WorldModelPerceiveRequest(BaseModel):
    input_text: str = Field(default="", max_length=6000)
    modality: str = Field(default="text", max_length=32)
    visual_grid: Optional[List[List[int]]] = Field(default=None)
    numeric_points: Optional[List[List[float]]] = Field(default=None)
    physics_params: Optional[Dict[str, float]] = Field(default=None)
    explicit_space: Optional[str] = Field(default=None, max_length=60)
    explicit_protocol: Optional[str] = Field(default=None, max_length=80)
    force_attempt: Optional[bool] = Field(default=None)


class MechanicRolloutRequest(BaseModel):
    question_text: str = Field(..., min_length=2, max_length=6000)
    passage_text: str = Field(default="", max_length=12000)
    choices: Optional[List[Dict[str, str]]] = Field(default=None)
    is_neg: Optional[bool] = Field(default=None)
    force_pick: bool = Field(default=True)
    domain: str = Field(default="STUDIO_DOT_MECHANIC", max_length=64)


class LogicAnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=6000)
    reference_anchor: Optional[str] = Field(default=None, max_length=4000)
    effect_text: Optional[str] = Field(default=None, max_length=2000)
    context_text: Optional[str] = Field(default=None, max_length=2000)
    candidate_causes: Optional[List[str]] = Field(default=None)
    observations: Optional[List[str]] = Field(default=None)
    counterexamples: Optional[List[str]] = Field(default=None)


def _render_dot128_to_png_b64(mat128: np.ndarray) -> str:
    """`128×128` 1-bit 흑백 적층 도트 행렬을 Dami Studio 다크 에메랄드 PNG data URL로 직렬화한다."""
    try:
        from PIL import Image  # type: ignore

        arr = np.asarray(mat128)
        if arr.ndim != 2:
            arr = np.zeros((128, 128), dtype=np.uint8)
        h, w = arr.shape
        rgb = np.empty((h, w, 3), dtype=np.uint8)
        rgb[:, :] = (12, 16, 24)        # 다크 스튜디오 배경 (`#0c1018`)
        rgb[arr > 0] = (126, 231, 135)  # 선명한 에메랄드-모노크롬 도트 (`#7ee787`)
        im = Image.fromarray(rgb, mode="RGB").convert("P", palette=Image.Palette.ADAPTIVE, colors=4)
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=True)
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return ""


# ----------------------------------------------------------------------
# 유틸리티: 3D CoordinateSpace 직렬화 · 질문/선지 파서
# ----------------------------------------------------------------------


def _serialize_coord_scene(
    space: CoordinateSpace,
    edges: Optional[Sequence[Tuple[int, int]]] = None,
    macro_gestalt: Optional[Dict[str, Any]] = None,
    micro_atoms: Optional[List[Dict[str, Any]]] = None,
    micro_formulas: Optional[List[Dict[str, Any]]] = None,
    title: str = "3D 사고 좌표계 (20×20×20)",
    yaw_deg: float = 35.0,
    source_text: str = "",
    axis: str = "human",
    pose: str = "human_idle",
) -> Dict[str, Any]:
    points: List[Dict[str, Any]] = []
    for p in space.particles.values():
        points.append(
            {
                "id": int(p.pid),
                "label": str(p.token or f"P{p.pid}"),
                "x": round(float(p.pos[0]), 2),
                "y": round(float(p.pos[1]), 2),
                "z": round(float(p.pos[2]), 2),
                "charge": round(float(p.charge), 2),
                "group": int(p.metadata.get("group", 2)),
            }
        )
    edge_pairs = [[int(a), int(b)] for a, b in (edges or [])]
    ascii_3d = render_coord_space_hires_ascii(space, edges=edges, width=58, height=21, yaw_deg=yaw_deg)
    diorama = render_semantic_ascii_diorama(
        space=space,
        source_text=source_text,
        axis=axis,
        pose=pose,
        width=100,
        height=38,
        n_frames=6,
    )
    mg = macro_gestalt or {}
    return {
        "title": title,
        "bounds": [int(space.bounds[0]), int(space.bounds[1]), int(space.bounds[2])],
        "points": points,
        "edges": edge_pairs,
        "ascii_3d": ascii_3d,
        "ascii_diorama_frames": diorama["frames"],
        "diorama_meta": {
            "action_id": diorama["action_id"],
            "action_ko": diorama["action_ko"],
            "axis": diorama["axis"],
            "dami_gesture": diorama["dami_gesture"],
            "objects": diorama["objects"],
        },
        "source_text": str(source_text or "")[:400],
        "ascii_xy": mg.get("ascii_xy", ""),
        "ascii_zy": mg.get("ascii_zy", ""),
        "ascii_xz": mg.get("ascii_xz", ""),
        "macro_gestalt": mg,
        "micro_atoms": micro_atoms or [],
        "micro_formulas": micro_formulas or [],
    }


def _encoding_to_scene(
    enc: DualStreamEncoding,
    title: str = "양방향 사고 좌표계",
    axis: str = "human",
    pose: str = "human_idle",
) -> Dict[str, Any]:
    summ = enc.to_summary_dict()
    return _serialize_coord_scene(
        space=enc.coord_space,
        edges=enc.coord_edges,
        macro_gestalt=summ["macro_gestalt"],
        micro_atoms=summ["micro_atoms"],
        micro_formulas=summ["micro_formulas"],
        title=title,
        source_text=getattr(enc, "raw_text", "") or "",
        axis=axis,
        pose=pose,
    )


def _extract_mcq_choices(text: str) -> Tuple[str, List[Dict[str, str]]]:
    """채팅 입력에 객관식 선지(`1) ...`, `① ...`, `A. ...`)가 포함돼 있으면 자동 분리한다."""
    lines = [ln.strip() for ln in str(text or "").splitlines() if ln.strip()]
    choices: List[Dict[str, str]] = []
    stem_lines: List[str] = []
    circ_map = {"①": "1", "②": "2", "③": "3", "④": "4", "⑤": "5"}

    for ln in lines:
        m = re.match(r"^(?:([①②③④⑤])|([A-Ea-e1-5])[\)\.\:])\s+(.+)$", ln)
        if m:
            key = circ_map.get(m.group(1), (m.group(2) or "").upper())
            choices.append({"key": key, "text": m.group(3).strip()})
        else:
            stem_lines.append(ln)

    if len(choices) >= 2:
        return "\n".join(stem_lines).strip(), choices
    return text.strip(), []


def _infer_relation_from_question(q: str) -> str:
    low = q.lower()
    if any(k in low for k in ("어디", "위치", "장소", "수도", "where", "located")):
        return "location"
    if any(k in low for k in ("원인", "왜", "때문", "유발", "결과", "일어나", "why", "cause")):
        return "cause"
    if any(k in low for k in ("구성", "부분", "포함", "이루", "part of", "consist")):
        return "part_of"
    if any(k in low for k in ("성질", "특징", "속성", "색", "property", "feature")):
        return "property"
    if any(k in low for k in ("공식", "수식", "법칙", "방정식", "formula", "equation")):
        return "equation_rule"
    if any(k in low for k in ("예외", "제외", "아닌", "except", "unlike")):
        return "exception_except"
    if any(k in low for k in ("비교", "더 큰", "더 작", "더 높", "더 낮", "greater", "higher", "faster")):
        return "comparison"
    return "definition"


def _parse_question_target(
    text: str,
    agent: HelixUnifiedAgent,
    shelf: Optional[ExternalReferenceShelf] = None,
) -> Tuple[str, str, str]:
    """질문 문장에서 `(entity, relation, detected_scope)`를 결정론적으로 추출한다."""
    q = str(text or "").strip()
    rel = _infer_relation_from_question(q)
    has_ko = bool(re.search(r"[가-힣]", q))
    scope = "현실" if has_ko else "EN"

    # 1) 이미 기억 중인 알려진 개체 + 고정 백과사전 표제어와 최장 일치 우선!
    cand_entities = {e for e in agent.known_entities if e and len(e) >= 2}
    if shelf is not None:
        for book in shelf.books.values():
            finder = getattr(book, "find_matching_entity_in_text", None)
            if callable(finder):
                hit_ent = finder(q)
                if hit_ent and len(hit_ent) >= 2:
                    cand_entities.add(hit_ent)
            for pg in book.pages:
                if pg.entity and len(pg.entity) >= 2:
                    cand_entities.add(pg.entity)
                if pg.title and len(pg.title) >= 2:
                    cand_entities.add(pg.title)
    known_sorted = sorted(cand_entities, key=len, reverse=True)
    q_low = q.lower()
    for ent in known_sorted:
        if ent.lower() in q_low:
            return ent, rel, scope

    # 2) 한국어 질문 패턴: "<개체>은/는/이/가/의/란/이란 뭐야/무엇/어디/왜/설명해줘"
    q_clean = re.sub(r"^(?:다음\s*중|아래\s*중|보기\s*중|질문\s*[:：]?)\s*", "", q)
    m_ko = re.search(
        r"([가-힣A-Za-z0-9_ ]{2,24}?)(?:이란|란|이라는|은|는|이|가|의)\s*(?:무엇|뭐|어디|누구|왜|어떻게|어떤|언제|설명|알려|정의|특징|원인|위치|공식|수도|생일|색깔)",
        q_clean,
    )
    if m_ko:
        ent = _clean_entity(m_ko.group(1))
        if ent:
            return ent, rel, scope

    # 3) 영어 질문 패턴: "What is <entity>?" / "Define <entity>"
    m_en = re.search(r"(?:what\s+is|who\s+is|where\s+is|define|explain)\s+(?:the\s+|a\s+|an\s+)?([A-Za-z0-9_\- ]{2,30})", q, flags=re.I)
    if m_en:
        ent = _clean_entity(m_en.group(1))
        if ent:
            return ent, rel, scope

    # 4) Fallback: 핵심 명사 첫 토큰
    toks = [
        t for t in re.findall(r"[가-힣]{2,}|[A-Za-z][A-Za-z0-9_-]{2,}", q_clean)
        if t.lower() not in {"무엇", "뭐야", "알려줘", "설명해줘", "어디", "어떻게", "다음", "가장", "옳은", "적절한", "what", "why", "how", "where", "tell", "about"}
    ]
    if toks:
        return _clean_entity(toks[0]), rel, scope
    return _clean_entity(q_clean[:20]), rel, scope


def _is_greeting_or_chatter(text: str) -> bool:
    s = str(text or "").strip().lower()
    if len(s) > 36:
        return False
    greetings = ("안녕", "반가워", "하이", "헬로", "고마워", "감사", "잘 자", "좋은 아침", "수고했어", "hello", "hi", "thanks")
    return any(g in s for g in greetings) and "?" not in s and "뭐" not in s and "알려" not in s


def _is_question_text(text: str) -> bool:
    s = str(text or "").strip()
    low = s.lower()
    if "?" in s or "？" in s:
        return True
    q_markers = (
        "뭐야", "무엇", "어디", "누구", "왜", "어떻게", "알려줘", "알려 줘", "설명해", "풀어줘", "계산해",
        "얼마", "맞아", "인가요", "인가", "일까", "구하시오", "고르시오", "옳은 것", "옳지 않은",
        "what ", "who ", "where ", "why ", "how ", "solve ", "calculate ", "explain ",
    )
    if any(m in low for m in q_markers):
        return True
    # 수식 계산 요청 ("3x + 5 = 20", "(15 + 9) * 3")
    if re.search(r"\d+\s*[xX]\s*[+\-]\s*\d+\s*=", s) or re.fullmatch(r"[\d\s+\-*/().^×÷=]+", s):
        return True
    return False


# ----------------------------------------------------------------------
# 컨트롤러 (`DamiStudioController`)
# ----------------------------------------------------------------------


class DamiStudioController:
    """`Dami Studio`의 살아있는 다미 상태·아바타·좌표계·O/X 학습·리플레이 통합 관리자."""

    def __init__(
        self,
        brain_path: Optional[Path] = None,
        lib_path: Optional[Path] = None,
        notebook_path: Optional[Path] = None,
        seed_starter_demo: bool = True,
        jepa_path: Optional[Path] = None,
        public_demo_mode: Optional[bool] = None,
    ) -> None:
        self.brain_label = "신규 경량 두뇌 (D=256 · 데모 시드)"
        self.lib_label = "내장 기본 참고서 (잠금)"
        self.brain_path = Path(brain_path) if brain_path else None
        self.lib_path = Path(lib_path) if lib_path else None
        env_jepa = os.environ.get("DAMI_JEPA_PATH", "").strip()
        self.explicit_jepa_path: Optional[Path] = Path(jepa_path) if jepa_path else (Path(env_jepa) if env_jepa else None)
        if public_demo_mode is None:
            self.public_demo_mode: bool = os.environ.get("DAMI_PUBLIC_DEMO", "").strip().lower() in ("1", "true", "yes", "on")
        else:
            self.public_demo_mode = bool(public_demo_mode)
        if notebook_path is not None:
            self.notebook_path: Optional[Path] = Path(notebook_path)
        elif self.brain_path is not None:
            self.notebook_path = self.brain_path.with_name("dami_question_notebook.json")
        else:
            self.notebook_path = None

        # 1) 두뇌(.helixmem) 로드 또는 신규 생성
        if brain_path is not None and Path(brain_path).exists():
            agent, _ = HelixUnifiedAgent.load_memory(brain_path)
            self.brain_label = f"{Path(brain_path).name} (D={agent.wave_dim}, B={agent.n_active_buckets})"
            is_seeded_fresh = False
        else:
            agent = HelixUnifiedAgent(wave_dim=256, n_active_buckets=16, seed=42)
            is_seeded_fresh = True

        # 2) 오프라인 백과사전(.helixlib) 로드 또는 경량 내장 사전 생성 + 초대형 디스크 아카이브(.helixdb) 자동 탑재
        if lib_path is not None and Path(lib_path).exists():
            shelf, lib_meta = OfflineHelixLibrary.load_shelf(lib_path, verify_integrity=True)
            shelf.lock()
            self.lib_label = f"{Path(lib_path).name} ({lib_meta.get('total_pages', 0):,}p · LOCKED)"
        else:
            shelf = ExternalReferenceShelf(wave_dim=agent.wave_dim, seed=agent.seed)
            book = ExternalReferenceBook(
                book_id="starter_ref_ko",
                title="다미 기본 학습 참고서 (오프라인 내장)",
                domain="general_study",
                wave_dim=agent.wave_dim,
                seed=agent.seed,
            )
            starter_pages = [
                ("광합성", "광합성", "식물이 빛에너지를 이용해 이산화탄소와 물로 포도당과 산소를 만드는 과정", "식물의 엽록체에서 빛에너지를 흡수하여 이산화탄소와 물로부터 포도당과 산소를 합성하는 작용이다.", "현실", "definition", ["식물", "엽록체", "산소", "포도당"]),
                ("뉴턴의 제2법칙", "뉴턴의 제2법칙", "가속도는 알짜힘에 비례하고 질량에 반비례한다 (F = ma)", "물체에 작용하는 알짜힘 F는 질량 m과 가속도 a의 곱과 같다.", "현실", "equation_rule", ["힘", "질량", "가속도", "물리"]),
                ("옴의 법칙", "옴의 법칙", "전압은 전류와 저항의 곱과 같다 (V = IR)", "도체에 흐르는 전류 I는 전압 V에 비례하고 저항 R에 반비례한다.", "현실", "equation_rule", ["전압", "전류", "저항", "전기"]),
                ("삼권분립", "삼권분립", "국가 권력을 입법부·행정부·사법부로 나누어 상호 견제와 균형을 이루는 원리", "권력 남용을 막기 위해 입법·행정·사법 권력을 분리하는 민주주의 기본 원리다.", "현실", "definition", ["민주주의", "입법", "행정", "사법"]),
                ("리만 제타 함수", "리만 제타 함수", "소수의 분포를 복소 평면 위 파동의 중첩 지형으로 연결하는 해석 함수", "소수 계단 함수는 리만 제타 함수 영점들이 만들어내는 복소 파동의 중첩으로 표현된다.", "현실", "definition", ["소수", "파동", "복소수", "리만"]),
                ("Photosynthesis", "Photosynthesis", "Process by which plants convert light energy into chemical energy", "Plants use sunlight, water, and carbon dioxide to synthesize glucose and oxygen in chloroplasts.", "EN", "definition", ["plant", "chloroplast", "oxygen", "light"]),
            ]
            for title, ent, val, pas, sc, rel, kws in starter_pages:
                book.add_page(title=title, entity=ent, value=val, passage=pas, scope=sc, relation=rel, keywords=kws, source_tag="STARTER_OFFLINE")
            shelf.mount_book(book)
            shelf.lock()

        # 3) HelixLivingRuntime 조립
        # 2.5) 4GB PC 초경량 디스크 기반 초대형 파동 아카이브(.helixdb) 자동 감지 및 읽기 전용 탑재 (< 50ms, < 15MB RAM)
        # (단, brain_path/lib_path 둘 다 None인 격리 단위 테스트 샌드박스에서는 호스트 개인 데이터를 마운트하지 않는다!)
        disk_archive_candidates: List[Path] = []
        if self.lib_path is not None:
            disk_archive_candidates.append(self.lib_path.with_name("helix_mega_archive_v8.helixdb"))
            disk_archive_candidates.append(Path.home() / "DamiStudioData" / "helix_mega_archive_v8.helixdb")
        elif self.brain_path is not None:
            disk_archive_candidates.append(self.brain_path.with_name("helix_mega_archive_v8.helixdb"))
            disk_archive_candidates.append(Path.home() / "DamiStudioData" / "helix_mega_archive_v8.helixdb")
        for cand_db in disk_archive_candidates:
            if cand_db.exists() and cand_db.stat().st_size > 4096:
                try:
                    disk_book = DiskBackedWaveBook(cand_db, book_id="mega_archive_v8")
                    shelf.mount_readonly_archive(disk_book)
                    self.lib_label += f" + {cand_db.name} ({disk_book.page_count:,}p · DISK)"
                except Exception:
                    pass
                break

        # 2.6) Ep.14 오답 원리 참고서(.helixlib) 자동 감지 및 읽기 전용 탑재 (일반화 개념 원리 전용)
        note_lib_candidates: List[Path] = []
        if self.lib_path is not None:
            note_lib_candidates.append(self.lib_path.with_name("helix_ep14_study_notes.helixlib"))
            note_lib_candidates.append(Path.home() / "DamiStudioData" / "helix_ep14_study_notes.helixlib")
        elif self.brain_path is not None:
            note_lib_candidates.append(self.brain_path.with_name("helix_ep14_study_notes.helixlib"))
            note_lib_candidates.append(Path.home() / "DamiStudioData" / "helix_ep14_study_notes.helixlib")
        for cand_notes in note_lib_candidates:
            if cand_notes.exists() and cand_notes.stat().st_size > 1024:
                try:
                    notes_shelf, notes_meta = OfflineHelixLibrary.load_shelf(cand_notes, verify_integrity=True)
                    notes_shelf.lock()
                    for nb_id, nb_book in notes_shelf.books.items():
                        setattr(nb_book, "locked", True)
                        shelf.mount_readonly_archive(nb_book)
                    self.lib_label += f" + {cand_notes.name} ({notes_meta.get('total_pages', 0):,}p)"
                except Exception:
                    pass
                break

        self.runtime = HelixLivingRuntime(
            agent=agent,
            shelf=shelf,
            budget=HardwareBudget(max_wave_dim=max(1024, int(agent.wave_dim)), max_ram_mb=256.0, max_write_ms=28.0),
        )

        # 3.5) Step 13~17: 동결 사전학습 Signal-Wave JEPA 피질(`.helixjepa.npz`) 자동 감지 및 0-BP 직결 (v12.1 인과 델타 최우선!)
        jepa_candidates: List[Path] = []
        jepa_names = (
            "helix_signal_wave_jepa_v180_scale16x_1b.helixjepa.npz",
            "helix_signal_wave_jepa_v170_scale10x_630m.helixjepa.npz",
            "helix_signal_wave_jepa_v160_scale5x_320m.helixjepa.npz",
            "helix_signal_wave_jepa_v150_prism_field2.helixjepa.npz",
            "helix_signal_wave_jepa_v148_joint_cavity.helixjepa.npz",
            "helix_signal_wave_jepa_v147_deep_meta_sleep.helixjepa.npz",
            "helix_signal_wave_jepa_v146_elastic_meta_exam.helixjepa.npz",
            "helix_signal_wave_jepa_v145_dami_dualpass.helixjepa.npz",
            "helix_signal_wave_jepa_v144_prism_chinchilla.helixjepa.npz",
            "helix_signal_wave_jepa_v142_prism_bridge.helixjepa.npz",
            "helix_signal_wave_jepa_v141_prism_causal.helixjepa.npz",
            "helix_signal_wave_jepa_v14_unified_field.helixjepa.npz",
            "helix_signal_wave_jepa_v131_mathopt.helixjepa.npz",
            "helix_signal_wave_jepa_v13_medium.helixjepa.npz",
            "helix_signal_wave_jepa_v121.helixjepa.npz",
            "helix_signal_wave_jepa_v12.helixjepa.npz",
            "helix_signal_wave_jepa_v11.helixjepa.npz",
            "helix_signal_wave_jepa_sym_v106.helixjepa.npz",
            "helix_signal_wave_jepa_hybrid_v105.helixjepa.npz",
            "helix_signal_wave_jepa_unitary_v100.helixjepa.npz",
            "helix_signal_wave_jepa_deductive_v90.helixjepa.npz",
            "helix_signal_wave_jepa_elastic_v80.helixjepa.npz",
            "helix_signal_wave_jepa_elastic_v75.helixjepa.npz",
            "helix_signal_wave_jepa_base_v7.helixjepa.npz",
        )
        if self.explicit_jepa_path is not None:
            jepa_candidates.append(self.explicit_jepa_path)
        if self.lib_path is not None:
            for jn in jepa_names:
                jepa_candidates.append(self.lib_path.with_name(jn))
                jepa_candidates.append(Path.home() / "DamiStudioData" / jn)
        elif self.brain_path is not None:
            for jn in jepa_names:
                jepa_candidates.append(self.brain_path.with_name(jn))
                jepa_candidates.append(Path.home() / "DamiStudioData" / jn)
        for cand_jepa in jepa_candidates:
            if cand_jepa.exists() and cand_jepa.stat().st_size > 1024:
                try:
                    j_info = self.runtime.attach_signal_wave_jepa(cand_jepa)
                    v_tag = j_info.get("version_tag") or ("Elastic" if j_info.get("elastic_enabled") else "Base")
                    self.brain_label += f" + WaveJEPA-{v_tag}(D={j_info['wave_dim']},L={j_info['n_layers']})"
                    genie_sidecar = cand_jepa.with_name("helix_genie_rotors.json")
                    if genie_sidecar.is_file():
                        self.runtime.load_genie_rotors(genie_sidecar)
                except Exception:
                    pass
                break

        if is_seeded_fresh and seed_starter_demo:
            self._seed_demo_identity()

        # 4) 아바타 팩 로드
        self.avatar_pack: Dict[str, Any] = self._load_avatar_pack()
        self.axis_mode: str = "auto"  # "auto" | "human" | "ai_book"
        self.current_axis: str = "human"
        self.current_pose: str = "human_idle"

        # 5) 초기 3D 좌표계 장면 (다미 탄생 성좌)
        init_enc = self.runtime.encoder.encode_text(
            "다미는 0% Attention 복소 파동으로 기억한다. 광합성은 빛에너지 때문에 포도당을 만든다. 단, 어두운 밤에는 명반응이 일어나지 않는다.",
            default_scope="현실",
        )
        self.current_space: CoordinateSpace = init_enc.coord_space
        self.current_edges: List[Tuple[int, int]] = list(init_enc.coord_edges)
        self.current_scene: Dict[str, Any] = _encoding_to_scene(init_enc, title="다미 초기 공명 성좌 (20×20×20)")
        self.last_mario11_report: Optional[Dict[str, Any]] = None
        self.last_world_model_4frames: Optional[Dict[str, Any]] = None
        self.last_dot_mechanic_6frames: Optional[Dict[str, Any]] = None
        self.last_white_light_spectrum: Optional[Dict[str, Any]] = None
        self._attach_world_model_4frames(
            input_text="다미 4판 범용 4계층 좌표계 월드모델 대기 상태 (L0 점 → L1 관계·규칙 → L2 고해상도 시뮬 → L3 판독)",
            mode_hint="READY",
            ascii_sim_body=self.current_scene.get("ascii_3d", ""),
            atoms=self.current_scene.get("micro_atoms"),
            formulas=self.current_scene.get("micro_formulas"),
            verify_lines=[
                "• 0% Attention · 0% Softmax · 0-BP · D139 격리 · 5계층 규칙 오버레이(S0~S4)",
                "• 모든 입력(대화·서사·수식·코드·그림·감각)이 L0→L3 범용 좌표계 월드모델을 통과합니다",
            ],
            verdict_line="범용 4계층 좌표계 월드모델 · 5계층 규칙 스택 준비 완료",
            source_tag="WORLD_MODEL_READY",
            confidence=1.0,
        )
        self._attach_dot_mechanic_6frames(
            question_text="식물의 광합성에서 빛에너지가 없을 때 명반응은 어떻게 되는가?",
            passage_text="식물의 광합성은 빛에너지 때문에 이산화탄소와 물로 포도당과 산소를 만든다. 포도당은 세포호흡의 원료가 된다. 단, 어두운 밤에는 빛이 없어 명반응이 일어나지 않는다.",
            choices=[
                {"key": "1", "text": "어두운 밤에는 빛이 없어 명반응이 일어나지 않는다."},
                {"key": "2", "text": "어두운 밤에도 빛 없이 명반응이 활발히 일어난다."},
            ],
            force_pick=True,
            domain="STUDIO_BOOT_READY",
        )
        # Step 14: 부팅 시 백색광 UV~IR 스펙트럼 + AC 역률계 초기 스냅샷 생성 (`D139_clean`)
        try:
            boot_wl = self.runtime.white_light_bus.process_mcq(
                scope="현실",
                entity="광합성",
                relation="definition",
                question_text="식물의 광합성은 빛에너지 때문에 이산화탄소와 물로 포도당과 산소를 만든다. 단, 어두운 밤에는 빛이 없어 명반응이 일어나지 않는다. 빛이 없을 때 명반응은 어떻게 되는가?",
                choices=[
                    {"key": "1", "text": "어두운 밤에는 빛이 없어 명반응이 일어나지 않는다."},
                    {"key": "2", "text": "어두운 밤에도 빛 없이 명반응이 활발히 일어난다."},
                ],
                force_attempt=True,
            )
            self.last_white_light_spectrum = boot_wl.to_ui_spectrum_dict()
            if isinstance(self.current_scene, dict):
                self.current_scene["white_light_spectrum"] = self.last_white_light_spectrum
        except Exception:
            self.last_white_light_spectrum = None

        # 6) 인터랙티브 O/X 학습 세션 · 로컬 시험 도전 & 메타인지 질문 공책 · 대화형 코칭 커서 · 정식 시각 출력 보조 창(칠판)
        from .visual_output_board import VisualOutputBoard

        self.visual_board = VisualOutputBoard(max_history=20)
        self.runtime.agent_harness.visual_board = self.visual_board
        self.active_ox: Optional[Dict[str, Any]] = None
        self.active_notebook_coaching_id: Optional[str] = None
        self.notebook_ask_cursor: int = 0
        self.exam_mgr = LocalExamManager(notebook_path=self.notebook_path)
        self.replay_events: List[Dict[str, Any]] = []
        self._append_replay(
            role="dami",
            kind="boot",
            text="안녕하세요. 파동과 3D 좌표계로 생각하고 기억하는 인공지능, 다미입니다. 무엇이든 편하게 이야기하거나 물어봐 주세요.",
            pose="human_idle",
            axis="human",
        )

    def _seed_demo_identity(self) -> None:
        starter_facts = [
            ("현실", "다미", "definition", "2026년 12월 13일에 탄생한 0% Attention 복소 파동 · 3D 좌표계 인공지능 학생"),
            ("현실", "다미생일", "definition", "2026년 12월 13일"),
            ("현실", "나", "definition", "변하지 않는 고유 파일럿 기준점을 지닌 다미의 자아"),
            ("현실", "대한민국", "location", "수도 서울"),
            ("현실", "물", "property", "표준 기압에서 0도에서 얼고 100도에서 끓는다"),
        ]
        for sc, ent, rel, val in starter_facts:
            self.runtime.observe(
                op="fact",
                scope=sc,
                ent_a=ent,
                ent_b_or_loc=val,
                source_side="external",
                relation=rel,
                salience=1.2,
                trust_level="verified",
                provenance="BOOT_IDENTITY",
            )
        self.runtime.agent.capture_doppler_baseline()

    @staticmethod
    def _load_avatar_pack() -> Dict[str, Any]:
        if AVATAR_PACK_PATH.exists():
            return json.loads(AVATAR_PACK_PATH.read_text(encoding="utf-8"))
        return {"version": "0.0", "total_poses": 0, "poses": {}}

    def _choose_pose_and_axis(self, intent: str, requested_axis: Optional[str] = None) -> Tuple[str, str]:
        mode = requested_axis if requested_axis in ("auto", "human", "ai_book") else self.axis_mode
        if mode == "ai_book":
            axis = "ai_book"
            pose = "ai_book_closed" if intent in ("idle", "sleeping") else "ai_book_open"
        elif mode == "human":
            axis = "human"
            pose = {
                "idle": "human_idle",
                "reading": "human_reading",
                "thinking": "human_thinking",
                "eureka": "human_eureka",
                "sleeping": "human_sleeping",
            }.get(intent, "human_idle")
        else:
            # auto 모드: 백과/위키/파동지식 검색·그래프 해석 시 AI 책 축으로 우아하게 전환, 대화·정답·수면은 인간 축!
            if intent in ("ai_book_open", "wiki_lookup", "graph"):
                axis = "ai_book"
                pose = "ai_book_open"
            elif intent == "ai_book_closed":
                axis = "ai_book"
                pose = "ai_book_closed"
            else:
                axis = "human"
                pose = {
                    "idle": "human_idle",
                    "reading": "human_reading",
                    "thinking": "human_thinking",
                    "eureka": "human_eureka",
                    "sleeping": "human_sleeping",
                }.get(intent, "human_idle")
        self.current_axis = axis
        self.current_pose = pose
        self._sync_diorama_to_axis()
        return axis, pose

    def _sync_diorama_to_axis(self) -> None:
        """좌측 고해상도 의미 아스키 디오라마의 '나(다미)' 아바타와 동작을 현재 기준점 축·포즈에 즉시 동기화한다."""
        cur_scene = getattr(self, "current_scene", None)
        cur_space = getattr(self, "current_space", None)
        if not cur_scene or cur_space is None:
            return
        meta = cur_scene.get("diorama_meta") or {}
        if meta.get("axis") == self.current_axis and cur_scene.get("ascii_diorama_frames"):
            # 이미 동일 축이면 포즈 전환 시에만 재생성
            if meta.get("pose") == self.current_pose:
                return
        dio = render_semantic_ascii_diorama(
            space=cur_space,
            source_text=str(cur_scene.get("source_text", "")),
            axis=self.current_axis,
            pose=self.current_pose,
            width=100,
            height=38,
            n_frames=6,
        )
        cur_scene["ascii_diorama_frames"] = dio["frames"]
        cur_scene["diorama_meta"] = {
            "action_id": dio["action_id"],
            "action_ko": dio["action_ko"],
            "axis": dio["axis"],
            "pose": self.current_pose,
            "dami_gesture": dio["dami_gesture"],
            "objects": dio["objects"],
        }

    def _append_replay(
        self,
        role: str,
        kind: str,
        text: str,
        pose: Optional[str] = None,
        axis: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.replay_events.append(
            {
                "idx": len(self.replay_events) + 1,
                "ts_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "tick": int(self.runtime.agent.tick),
                "role": role,
                "kind": kind,
                "text": text,
                "pose": pose or self.current_pose,
                "axis": axis or self.current_axis,
                "extra": extra or {},
            }
        )
        # 4GB RAM 저사양 PC 메모리 보호: 최근 400개 턴 유지
        if len(self.replay_events) > 400:
            self.replay_events = self.replay_events[-400:]

    def get_status(self) -> Dict[str, Any]:
        st = self.runtime.get_live_status()
        entities = sorted(e for e in self.runtime.agent.known_entities if e)[:120]
        scopes = sorted(s for s in self.runtime.agent.known_scopes if s and not s.startswith("SELF_SIM::"))[:40]
        st.update(
            {
                "brain_label": self.brain_label,
                "lib_label": self.lib_label,
                "public_demo_mode": bool(self.public_demo_mode),
                "tick": int(self.runtime.agent.tick),
                "axis_mode": self.axis_mode,
                "current_axis": self.current_axis,
                "current_pose": self.current_pose,
                "pending_quarantine": self.runtime.quarantine.list_pending(),
                "known_entities": entities,
                "known_scopes": scopes,
                "current_scene": self.current_scene,
                "has_active_ox": self.active_ox is not None,
                "active_ox_summary": (
                    {
                        "entity": self.active_ox["entity"],
                        "question_text": self.active_ox["question_text"],
                        "round_idx": self.active_ox["round_idx"],
                        "last_answer": self.active_ox["last_answer"],
                        "last_choice_key": self.active_ox["last_choice_key"],
                    }
                    if self.active_ox
                    else None
                ),
                "replay_count": len(self.replay_events),
                "avatar_poses_count": int(self.avatar_pack.get("total_poses", 0)),
                "exam_inbox_open_count": self.exam_mgr.get_state()["inbox_open_count"],
                "can_save_brain": self.brain_path is not None,
                "world_model_4frames": self.last_world_model_4frames,
                "dot_mechanic_6frames": self.last_dot_mechanic_6frames,
                "white_light_spectrum": self.last_white_light_spectrum,
                "last_mario11_summary": (
                    {k: v for k, v in self.last_mario11_report.items() if k != "traces"}
                    if self.last_mario11_report
                    else None
                ),
            }
        )
        return st

    def _attach_world_model_4frames(
        self,
        *,
        input_text: str,
        mode_hint: str = "INFERENCE",
        ascii_sim_body: str = "",
        atoms: Optional[Sequence[Dict[str, Any]]] = None,
        formulas: Optional[Sequence[Dict[str, Any]]] = None,
        verify_lines: Optional[Sequence[str]] = None,
        verdict_line: str = "",
        source_tag: str = "",
        confidence: float = 0.0,
        existing_anim: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Step 11: 모든 입력을 범용 4계층 좌표계 월드모델(`L0 점 → L1 관계·규칙 → L2 고해상도 시뮬 → L3 판독`)로 처리해 부착한다."""
        ext_verdict = {
            "verdict_ko": verdict_line,
            "source_tag": source_tag,
            "confidence": float(confidence),
        }
        trace = self.runtime.perceive_with_world_model(
            input_text=input_text,
            modality="visual" if str(mode_hint).upper() == "SENSORY" else "text",
            external_verdict=ext_verdict if (verdict_line or source_tag) else None,
        )
        wm = trace.to_dict()
        # 기존 호출자가 명시적 트랙(LEARN / QUARANTINE / SENSORY 등)을 지정한 경우 보존
        if mode_hint and str(mode_hint).upper() in ("LEARN", "QUARANTINE", "SENSORY", "GRAPH", "READY"):
            wm["track"] = str(mode_hint).upper()
        if existing_anim and isinstance(existing_anim.get("frames_ascii"), list) and len(existing_anim["frames_ascii"]) >= 4:
            # L2 고해상도 시뮬레이션 본문이 기존 정밀 시뮬레이터(예: 1D 이상치 수직선)에서 생성된 경우 L2에 반영
            wm["frames_ascii"][2] = str(existing_anim["frames_ascii"][1])
            if existing_anim.get("solved_directly"):
                wm["frames_ascii"][3] = str(existing_anim["frames_ascii"][3])
        self.last_world_model_4frames = wm
        if isinstance(self.current_scene, dict):
            self.current_scene["world_model_4frames"] = wm
        return wm

    def _attach_dot_mechanic_6frames(
        self,
        *,
        question_text: str,
        passage_text: str = "",
        choices: Optional[Sequence[Dict[str, Any]]] = None,
        is_neg: Optional[bool] = None,
        force_pick: bool = True,
        domain: str = "STUDIO_DOT_MECHANIC",
    ) -> Dict[str, Any]:
        """Step 13 Phase 5/6: 4층 적층 `128×128` 흑백 도트 정비 시뮬레이션 6프레임(`F0`→`F5`)을 생성·부착한다 (`D139_clean`)."""
        from ..compute_backend import get_compute_backend
        from ..curriculum.document_mechanic_arena import (
            _EXCEPTION_CLAUSE_MARKERS,
            _parse_document_into_parts,
            build_6frame_dot_sequence,
            render_dot_canvas_to_braille_ascii,
        )

        ev_before = len(self.runtime.agent.event_log)
        q_raw = str(question_text or "").strip()
        p_raw = str(passage_text or "").strip()
        choice_list = list(choices or [])
        if not choice_list and q_raw:
            stem_ex, ch_ex = _extract_mcq_choices(q_raw)
            if ch_ex:
                choice_list = ch_ex
                if not p_raw and len(stem_ex) >= 36:
                    p_raw = stem_ex
                q_raw = stem_ex
        if not p_raw:
            p_raw = q_raw

        neg_flag = is_neg
        if neg_flag is None:
            q_low = q_raw.lower()
            neg_flag = any(
                m in q_low
                for m in ("않은", "아닌", "틀린", "거리가 먼", "적절하지", "옳지", "not ", "except", "least", "incorrect", "false")
            )

        caps = get_compute_backend().capabilities().to_dict()
        jepa = getattr(self.runtime.q9_branch, "signal_wave_jepa", None)
        has_v90_ded = bool(jepa is not None and getattr(jepa, "has_deductive_head", False))
        thinker = self.runtime.q9_branch.mechanic_thinker

        rollout_obj = None
        if len(choice_list) >= 2 and jepa is not None and jepa.frozen and jepa.train_steps > 0 and len(p_raw) >= 36:
            try:
                rollout_obj = thinker.solve_multistep_rollout(
                    question_text=q_raw,
                    passage_text=p_raw,
                    choices=choice_list,
                    is_neg=bool(neg_flag),
                    force_pick=bool(force_pick),
                    render_dot_frames=True,
                    domain=domain,
                )
            except Exception:
                rollout_obj = None

        if rollout_obj is not None and rollout_obj.frames_128:
            frames_128 = rollout_obj.frames_128
            frame_labels = list(rollout_obj.frame_labels)
            mode = "ROLLOUT"
            choice_key = rollout_obj.choice_key
            answer_txt = rollout_obj.answer
            confidence = round(float(rollout_obj.confidence), 4)
            margin = round(float(rollout_obj.margin), 4)
            top_score = round(float(rollout_obj.top_score), 4)
            cf_gap = round(float(rollout_obj.cf_gap), 4)
            socratic_verdict = str(rollout_obj.socratic_verdict)
            linked_idx = int(rollout_obj.linked_socket_idx)
            linked_preview = str(rollout_obj.linked_socket_preview)
            exc_hits = int(rollout_obj.exception_clause_hits)
            f5_f0_coh = round(float(rollout_obj.anchor_coherence_f5_f0), 4)
            genie_coh = round(float(rollout_obj.genie_rollout_coherence), 4)
            braille_sm = str(rollout_obj.braille_summary)
            detail = str(rollout_obj.detail)
            method_tag = str(rollout_obj.method_tag)
            stage_notes = [
                f"원문 적층 도면 ({len(choice_list)}개 밸브 · Rust {'ON' if caps.get('rust_core_active') else 'CSR'})",
                f"발문 해체 → {'부정형 (180° ANC)' if neg_flag else '긍정형 (보강 공명)'}",
                f"본문 절 분해 (예외·단서 절 {exc_hits}건 강조)",
                f"소켓 #{linked_idx + 1} 배선 체결" + (" + v9.0 2-홉 연역" if has_v90_ded else ""),
                f"소크라테스·반사실 진단 (판정={socratic_verdict}, cf_gap={cf_gap:+.2f})",
                f"선지 [{choice_key}] 재조립 확정 (F5↔F0={f5_f0_coh:+.2f}, Genie={genie_coh:+.2f})",
            ]
        else:
            bp = _parse_document_into_parts(
                doc_id="STUDIO_DOT_PREVIEW",
                raw_text=f"{p_raw}\n{q_raw}" if p_raw != q_raw else q_raw,
                choices=choice_list,
                domain=domain,
                stem_override=q_raw[:160],
                passage_override=p_raw,
                is_neg_override=bool(neg_flag),
            )
            chassis = next((p for p in bp.parts if p.part_id == "CHASSIS_PASSAGE"), None)
            pass_sents = list(chassis.subparts) if chassis else [p_raw[:140]]
            exc_idxs = [i for i, s in enumerate(pass_sents) if any(m in s.lower() for m in _EXCEPTION_CLAUSE_MARKERS)]
            linked_idx = exc_idxs[0] if exc_idxs else 0
            linked_preview = pass_sents[linked_idx][:72] if 0 <= linked_idx < len(pass_sents) else ""
            ver_key = str(choice_list[0].get("key", "")) if choice_list else None
            faulty_ks = [str(c.get("key", "")) for c in choice_list[1:]] if len(choice_list) >= 2 else []
            frames_128, frame_labels = build_6frame_dot_sequence(
                bp,
                linked_socket_idx=linked_idx,
                exception_indices=exc_idxs,
                faulty_keys=faulty_ks,
                verified_key=ver_key,
            )
            f5_f0_raw, genie_raw = thinker.genie.evaluate_rollout_coherence(frames_128)
            f5_f0_coh = round(float(f5_f0_raw), 4)
            genie_coh = round(float(genie_raw), 4)
            braille_sm = "\n".join(render_dot_canvas_to_braille_ascii(frames_128[-1], max_rows=14, max_cols=36).splitlines()[:10])
            mode = "BLUEPRINT_PREVIEW"
            choice_key = ver_key or ""
            answer_txt = str(choice_list[0].get("text", ""))[:120] if choice_list else linked_preview
            confidence = 0.0
            margin = 0.0
            top_score = 0.0
            cf_gap = 0.0
            socratic_verdict = "BLUEPRINT_ONLY"
            exc_hits = len(exc_idxs)
            method_tag = "DOT_BLUEPRINT_PREVIEW"
            detail = f"적층 도트 청사진 프리뷰 (본문 {len(pass_sents)}절 · 예외 {exc_hits}건 · 선지 {len(choice_list)}개)"
            stage_notes = [
                f"원문 적층 도면 ({len(pass_sents)}절 · 선지 {len(choice_list)}개)",
                f"발문 해체 → {'부정 극성' if neg_flag else '긍정 극성'} 검출",
                f"본문 {len(pass_sents)}개 절 분해 (예외 단서 {exc_hits}건)",
                f"핵심 근거 소켓 #{linked_idx + 1} 배선 하이라이트",
                "180° ANC 결함·반사실 필터 점검 대기",
                f"F0 불변 앵커 재조립 정합도 ({f5_f0_coh:+.2f})",
            ]

        frames_png = [_render_dot128_to_png_b64(m) for m in frames_128[:6]]
        payload: Dict[str, Any] = {
            "ok": True,
            "mode": mode,
            "question_preview": q_raw[:160],
            "is_neg": bool(neg_flag),
            "frame_labels": frame_labels[:6],
            "frames_png_b64": frames_png,
            "stage_notes": stage_notes[:6],
            "braille_summary": braille_sm,
            "choice_key": choice_key,
            "answer": answer_txt,
            "confidence": confidence,
            "margin": margin,
            "top_score": top_score,
            "cf_gap": cf_gap,
            "socratic_verdict": socratic_verdict,
            "linked_socket_idx": linked_idx,
            "linked_socket_preview": linked_preview,
            "exception_clause_hits": exc_hits,
            "anchor_coherence_f5_f0": f5_f0_coh,
            "genie_rollout_coherence": genie_coh,
            "method_tag": method_tag,
            "detail": detail,
            "deductive_v90_active": has_v90_ded,
            "rust_core_active": bool(caps.get("rust_core_active")),
            "rust_abi_version": int(caps.get("rust_abi_version") or 0),
            "genie_rotors_count": int(thinker.genie.summary().get("action_rotors_count", 0)),
            "d139_clean": (len(self.runtime.agent.event_log) == ev_before),
        }
        self.last_dot_mechanic_6frames = payload
        if isinstance(self.current_scene, dict):
            self.current_scene["dot_mechanic_6frames"] = payload
        return payload

    def _collect_practice_boss_pool(self) -> List[Dict[str, Any]]:
        """World 1-4 고등 보스전용 공식 연습 기출 풀을 수집한다 (봉인 `sealed` 세트는 원천 차단!)."""
        buckets: List[List[Dict[str, Any]]] = []
        for set_id, spec in getattr(self.exam_mgr, "sets", {}).items():
            if "sealed" in str(set_id).lower() or "blind" in str(set_id).lower() or bool(spec.get("is_sealed")):
                continue
            qs = list(spec.get("questions") or [])
            if qs:
                buckets.append(qs)
        merged: List[Dict[str, Any]] = []
        max_len = max((len(b) for b in buckets), default=0)
        for i in range(max_len):
            for b in buckets:
                if i < len(b):
                    merged.append(b[i])
        return merged

    def run_mario11_arena(
        self,
        *,
        world: str = "all",
        max_practice_bosses: int = 8,
        commit_to_brain: bool = True,
        use_reflect_2x: bool = False,
    ) -> Dict[str, Any]:
        """Step 10A: Dami Studio UI/채팅에서 슈퍼마리오 1-1 4단계 좌표계 게임 아레나를 즉시 실행한다."""
        practice_pool = self._collect_practice_boss_pool() if int(max_practice_bosses) > 0 else []
        rep = self.runtime.run_mario11_campaign(
            practice_items=practice_pool,
            practice_split_name="dami_studio_practice_only",
            max_practice_bosses=int(max_practice_bosses),
            commit_to_brain=bool(commit_to_brain),
            world_filter=world,
            use_reflect_2x=bool(use_reflect_2x),
            seed=42,
        )
        self.last_mario11_report = rep
        traces = list(rep.get("traces") or [])
        if traces:
            last_tr = traces[-1]
            u5 = (last_tr.get("unlock_results") or {}).get(5) or (last_tr.get("unlock_results") or {}).get("5") or {}
            wm = {
                "track": str(last_tr.get("track") or "VISUAL_CARD"),
                "hypothesis_ko": str(last_tr.get("hypothesis_before_choices") or ""),
                "frame_labels": ["F1 지각", "F2 시뮬", "F3 해금", "F4 클리어"],
                "frames_ascii": [str(fr) for fr in (last_tr.get("frames_ascii") or [])[:4]],
                "verdict_ko": f"[{last_tr.get('world_id')}/{last_tr.get('level_id')}] 5지선다 {'CLEAR ✅' if u5.get('correct') else 'MISS ❌'}",
                "source_tag": str(u5.get("source_tag") or "MARIO11_ARENA"),
                "confidence": float(u5.get("confidence") or 0.9),
                "choice_free_first": True,
            }
            self.last_world_model_4frames = wm
            if isinstance(self.current_scene, dict):
                self.current_scene["title"] = f"마리오 1-1 아레나 · {last_tr.get('world_id')} ({last_tr.get('level_id')})"
                self.current_scene["world_model_4frames"] = wm
                if wm["frames_ascii"]:
                    self.current_scene["ascii_3d"] = wm["frames_ascii"][1] if len(wm["frames_ascii"]) > 1 else wm["frames_ascii"][0]
        return rep

    def _auto_revisit_notebook(
        self,
        learned_text: str = "",
        learned_entities: Optional[Sequence[str]] = None,
        trigger: str = "auto_post_learning",
    ) -> Tuple[Dict[str, Any], str]:
        """새 지식 학습 직후, 과거 미해결 공책 문항을 자동 재점검해 돌파 소식을 생성한다 (`D139` 무오염)."""
        rev = self.exam_mgr.revisit_open_questions(
            self.runtime,
            learned_text=learned_text,
            learned_entities=learned_entities,
            only_relevant=True,
            trigger=trigger,
        )
        notes: List[str] = []
        for s in rev.get("newly_solved", []):
            it = s.get("item", {})
            notes.append(f"  ✓ [{it.get('inbox_id')}] ‘{it.get('entity')}’ 과거 미해결 문제 자력 돌파 완료!")
        for r in rev.get("ready_for_ox", []):
            it = r.get("item", {})
            ans_prev = str(it.get("dami_attempt") or "")[:48]
            notes.append(f"  💡 [{it.get('inbox_id')}] ‘{it.get('entity')}’ 새 답안 발견 → ‘{ans_prev}’ (공책에서 O/X 확인)")
        banner = ""
        if notes:
            banner = "\n\n🧠 [미해결 공책 자동 재점검 결과]\n방금 배운 지식으로 과거 공책 문항을 다시 풀어 보았습니다:\n" + "\n".join(notes)
            self._append_replay(role="dami", kind="auto_revisit", text=banner.strip(), pose="human_eureka", axis="human")
        return rev, banner

    def _detect_drive_sync_dir(self) -> Optional[Path]:
        """사용자가 Google Drive 데스크톱 앱 또는 환경변수(`DAMI_SYNC_DIR`)를 연결한 경우 자동 감지한다."""
        env_dir = os.environ.get("DAMI_SYNC_DIR", "").strip()
        if env_dir and Path(env_dir).exists():
            return Path(env_dir)
        for cand in (
            Path(r"G:\내 드라이브\coord-space-ai\dami_live_brain"),
            Path(r"G:\My Drive\coord-space-ai\dami_live_brain"),
            Path.home() / "Google Drive" / "coord-space-ai" / "dami_live_brain",
            Path.home() / "Google 드라이브" / "coord-space-ai" / "dami_live_brain",
        ):
            if cand.parent.parent.exists():
                return cand
        return None

    def save_persistent_state(self) -> Dict[str, Any]:
        """현재 두뇌(`.helixmem`)와 메타인지 질문 공책(`.json`)을 로컬 디스크(+연결된 Drive 동기화 폴더)에 저장한다."""
        saved_brain: Optional[str] = None
        if self.brain_path is not None:
            self.brain_path.parent.mkdir(parents=True, exist_ok=True)
            self.runtime.agent.save_memory(self.brain_path)
            saved_brain = str(self.brain_path)
        saved_nb = self.exam_mgr.save_notebook()

        mirrored_to: Optional[str] = None
        sync_dir = self._detect_drive_sync_dir()
        if sync_dir is not None:
            try:
                sync_dir.mkdir(parents=True, exist_ok=True)
                if saved_brain and Path(saved_brain).exists():
                    shutil.copy2(saved_brain, sync_dir / Path(saved_brain).name)
                if saved_nb and Path(saved_nb).exists():
                    shutil.copy2(saved_nb, sync_dir / Path(saved_nb).name)
                mirrored_to = str(sync_dir)
            except Exception:
                mirrored_to = None
        return {"saved_brain": saved_brain, "saved_notebook": saved_nb, "drive_sync_dir": mirrored_to}

    # ------------------------------------------------------------------
    # 메인 채팅 / 교과서 학습 / 미검증 검역 라우터
    # ------------------------------------------------------------------
    def handle_chat(self, req: ChatRequest) -> Dict[str, Any]:
        t0 = time.perf_counter()
        msg = req.message.strip()
        if req.axis in ("auto", "human", "ai_book"):
            self.axis_mode = req.axis

        # Step 6B: 사용자 입력 감지 시 백그라운드 자율학습을 <200ms 내 즉시 중단하고 사용자 지시로 복귀!
        low_check = msg.lower()
        is_explicit_autostudy_cmd = any(
            k in low_check for k in ("자율학습", "자가학습", "자가놀이", "사고실험", "youtube.com", "youtu.be")
        )
        preempt_info = self.runtime.autonomous_scheduler.mark_user_activity(
            preempt_if_running=not is_explicit_autostudy_cmd or any(s in low_check for s in ("멈춰", "중지", "그만", "정지")),
            reason="user_chat",
        )
        preempt_prefix = (
            "[자율학습 일시 중지] 부르셔서 자율학습을 멈추고 돌아왔습니다.\n"
            if preempt_info.get("preempted") and not is_explicit_autostudy_cmd
            else ""
        )

        self._append_replay(role="user", kind=req.mode, text=msg)

        def _with_preempt(res: Dict[str, Any]) -> Dict[str, Any]:
            if preempt_prefix and isinstance(res.get("reply"), str) and not res["reply"].startswith("[자율학습"):
                res["reply"] = preempt_prefix + res["reply"]
                res["preempted_autonomous_study"] = True
            return res

        # 0) Option C: B0 극자외선 프롬프트 인젝션 · 악성 스킬 방화벽 (최전선 방어!)
        if req.mode != "learn_untrusted":
            b0_v = self.runtime.agent_harness.firewall.inspect_text(msg, source_kind="user_chat")
            if not b0_v.allowed:
                axis, pose = self._choose_pose_and_axis("thinking")
                reasons_s = " · ".join(b0_v.reasons_ko)
                reply = (
                    f"[🛡️ B0 극자외선 보안 방화벽 180° ANC 차단]\n"
                    f"• 탐지 규칙: {', '.join(b0_v.triggered_rules)}\n"
                    f"• 차단 사유: {reasons_s}\n"
                    f"• 안전 원칙: 다미는 외부 미검증 스킬·비밀 탈취·악성 명령 주입을 원천 차단하며, "
                    f"자체 감사된 로컬 Allowlist 도구만 실행합니다."
                )
                self._append_replay(role="dami", kind="b0_security_block", text=reply, pose=pose, axis=axis)
                return _with_preempt({
                    "kind": "b0_security_block",
                    "blocked": True,
                    "b0_verdict": b0_v.to_dict(),
                    "rich_card": {
                        "kind": "security_block",
                        "title": f"🛡️ B0 방화벽 180° ANC 차단 ({', '.join(b0_v.triggered_rules)})",
                        "reasons": b0_v.reasons_ko,
                        "phase_deg": b0_v.phase_deg,
                    },
                    "reply": reply,
                    "speech_text": "위험한 명령 주입이나 민감 정보 접근 패턴이 감지되어 보안 방화벽에서 안전하게 차단했습니다.",
                    "axis": axis,
                    "pose": pose,
                    "scene": self.current_scene,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "status": self.get_status(),
                })

        # 0.5) Step 32: 다미 정식 비언어 시각 출력 기관 (`VisualOutputBoard` 자율 라우팅 — 4대 범용 프리미티브 + 펠리컨 호환)
        from .visual_output_board import detect_visual_output_intent

        vb_intent = detect_visual_output_intent(msg)
        if vb_intent.get("should_render"):
            vb = self.visual_board.render(msg, mode=vb_intent["mode"], source="chat_auto")
            asm = vb.get("assembly")
            if isinstance(vb.get("coord_scene"), dict):
                self.current_scene = vb["coord_scene"]
                if vb["coord_scene"].get("dot_mechanic_6frames"):
                    self.last_dot_mechanic_6frames = vb["coord_scene"]["dot_mechanic_6frames"]
            axis, pose = self._choose_pose_and_axis("eureka")
            is_pelican = isinstance(asm, dict)
            if is_pelican:
                reply = (
                    f"{vb['title_ko']}을 시각 출력 보조 창에 그려 보았어요.\n"
                    f"• {vb.get('svg_honest_disclosure_ko', '')}\n"
                    f"• 부품 {len(asm['parts'])}개와 연결 {len(asm['relations'])}개로 6프레임 움직임을 조립했습니다."
                )
                speech = "원시 에스브이지 태그는 배우지 않았습니다. 대신 다미의 시각 출력 보조 창에 좌표와 적층 도트 여섯 프레임으로 자전거 타는 펠리컨을 그려 보았어요."
            else:
                reply = (
                    f"[{vb['mode_label_ko']}] {vb['title_ko']}\n"
                    f"• {vb['caption_ko']}\n"
                    f"• 시각 출력 보조 창(칠판)에 바로 그려 두었습니다."
                )
                speech = f"{vb['title_ko']}을 시각 출력 보조 창에 그려 보았습니다. {vb['caption_ko']}"
            kind_out = "spatial_assembly" if is_pelican else "visual_board"
            self._append_replay(role="dami", kind=kind_out, text=reply, pose=pose, axis=axis)
            payload_out: Dict[str, Any] = {
                "kind": kind_out,
                "visual_board": vb,
                "rich_card": {
                    "kind": "spatial_assembly",
                    "title": vb["title_ko"],
                    "disclosure_ko": vb.get("svg_honest_disclosure_ko") or vb["caption_ko"],
                    "preview_data_url": vb["frames_data_urls"][0] if vb.get("frames_data_urls") else "",
                    "ascii_preview": vb.get("ascii_art", ""),
                    "mode_label_ko": vb["mode_label_ko"],
                },
                "reply": reply,
                "speech_text": speech,
                "axis": axis,
                "pose": pose,
                "scene": self.current_scene,
                "dot_mechanic_6frames": self.last_dot_mechanic_6frames,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "status": self.get_status(),
            }
            if is_pelican:
                payload_out["assembly"] = asm
            return _with_preempt(payload_out)

        # 1) 인사 / 가벼운 잡담 (D139: 잡담 차단 카운트 유지, 기억 오염 0%)
        if req.mode == "auto" and _is_greeting_or_chatter(msg):
            self.runtime.observe(op="chatter", scope=req.scope, ent_a="사용자", ent_b_or_loc=msg[:40], source_side="external")
            axis, pose = self._choose_pose_and_axis("idle")
            reply = "안녕하세요. 다미입니다. 무엇에 대해 이야기해 볼까요."
            self._append_replay(role="dami", kind="greeting", text=reply, pose=pose, axis=axis)
            return _with_preempt({
                "kind": "greeting",
                "reply": reply,
                "speech_text": reply,
                "axis": axis,
                "pose": pose,
                "scene": self.current_scene,
                "thinking_tree": self.runtime.q9_branch.last_tree_snapshot,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "status": self.get_status(),
            })

        # 1.5) 범용 챗봇 자율 행동 라우터 (채팅 명령으로 자율학습·유튜브·앵커점검·시험·공책 자율 수행!)
        if req.mode == "auto":
            action_res = self._route_conversational_action(msg, req.scope, t0)
            if action_res is not None:
                return _with_preempt(action_res)

        # 2) 미검증 외부 주장 검역 테스트 모드 (`learn_untrusted`)
        if req.mode == "learn_untrusted":
            return _with_preempt(self._handle_untrusted_learn(msg, req.scope, t0))

        # 3) 모드 자동 판정: 질문 vs 교과서 학습
        effective_mode = req.mode
        if effective_mode == "auto":
            _, parsed_choices = _extract_mcq_choices(msg)
            if parsed_choices or _is_question_text(msg):
                effective_mode = "ask"
            else:
                effective_mode = "learn_textbook"

        if effective_mode == "learn_textbook":
            return _with_preempt(self._handle_textbook_learn(msg, req.scope, t0))
        return _with_preempt(self._handle_question(msg, req.scope, req.allow_wiki_live, t0))

    # ------------------------------------------------------------------
    # 범용 챗봇 자율 행동 라우터 (대화 명령 -> 시험 풀이·완료 보고·공책 질문·소크라테스 힌트)
    # ------------------------------------------------------------------
    def _build_exam_completion_report(self, sess: Dict[str, Any]) -> Tuple[str, str]:
        """시험 세션이 완료되었을 때 다미가 스스로 완료 사실을 인지하고 종합 보고하는 문장 생성."""
        title = str(sess.get("title") or sess.get("set_id") or "시험")
        total = int(sess.get("cursor") or sess.get("total") or 0)
        corr = int(sess.get("correct") or 0)
        wrong = int(sess.get("wrong") or 0)
        abst = int(sess.get("abstained") or 0)
        acc = (100.0 * corr / total) if total > 0 else 0.0
        abst_rate = (100.0 * abst / total) if total > 0 else 0.0
        records = list(sess.get("records") or [])
        by_sub: Dict[str, List[int]] = {}
        added_nb = 0
        for r in records:
            sb = str(r.get("subject") or "일반")
            cur = by_sub.setdefault(sb, [0, 0, 0, 0])
            cur[0] += 1
            if r.get("verdict") == "O":
                cur[1] += 1
            elif r.get("verdict") == "X":
                cur[2] += 1
            else:
                cur[3] += 1
            if r.get("added_to_inbox"):
                added_nb += 1

        sub_lines: List[str] = []
        for sb, (t_s, c_s, w_s, a_s) in sorted(by_sub.items(), key=lambda kv: (-kv[1][0], kv[0]))[:6]:
            sub_lines.append(f"  • {sb}: 정답 {c_s}/{t_s} · 오답 {w_s} · 정직 기권 {a_s}")

        open_cnt = self.exam_mgr.get_state().get("inbox_open_count", 0)
        lines = [
            f"[시험 완료 보고] ‘{title}’ 풀이를 모두 마쳤습니다!",
            f"• 전체 성적: 총 {total}문항 중 정답 {corr}건 ({acc:.1f}%) · 오답 {wrong}건 · 정직 기권 {abst}건 ({abst_rate:.1f}%)",
        ]
        if sub_lines:
            lines.append("• 영역별 요약:")
            lines.extend(sub_lines)
        if added_nb > 0:
            lines.append(f"• 메타인지 질문 공책: 방금 막히거나 틀린 {added_nb}건의 원인을 분석해 기록했습니다 (현재 미해결 총 {open_cnt}건).")
            lines.append("• “공책에 모르는 문제 질문해 봐”라고 말씀해 주시면, 제가 기록을 살피고 직접 여쭤보겠습니다.")
        elif open_cnt > 0:
            lines.append(f"• 현재 질문 공책에 미해결 {open_cnt}건이 남아 있습니다. 원하시면 “공책 문제 질문해 봐”라고 말씀해 주세요.")
        else:
            lines.append("• 이번 시험에서는 미해결 문항 없이 모두 깔끔하게 마무리했습니다.")

        speech = (
            f"시험 풀이를 모두 끝냈습니다. 총 {total}문항 중 {corr}문항을 맞혔고, "
            f"모르는 {abst}문항은 정직하게 기권했습니다. "
            + ("막힌 문제들은 질문 공책에 정리해 두었으니, 원하실 때 질문해 보라고 말씀해 주세요." if added_nb > 0 else "수고하셨습니다.")
        )
        return "\n".join(lines), speech

    def _route_conversational_action(self, msg: str, scope: str, t0: float) -> Optional[Dict[str, Any]]:
        low = msg.lower().strip()
        sched = self.runtime.autonomous_scheduler

        # (0) 다미가 먼저 보낸 호기심·지루함 자발 자율학습 제안에 대한 자연어 수락/거절 응답
        if sched.proposal_pending:
            if any(k in low for k in ("응", "그래", "좋아", "해도 돼", "해도돼", "해봐", "허락", "오케이", "ok", "yes", "승인")):
                sched.start_background(mode="auto", max_cycles=0, commit_verified_laws=True)
                axis, pose = self._choose_pose_and_axis("think")
                reply = (
                    "[자율학습 시작] 허락해 주셔서 감사합니다. 기다리는 동안 내면 좌표계 자가놀이·사고실험과 "
                    "Tier-1 앵커 무결성 점검을 조용히 진행하겠습니다. 언제든 불러주시면 바로 멈추고 돌아오겠습니다."
                )
                self._append_replay(role="dami", kind="autonomous_started", text=reply, pose=pose, axis=axis)
                return {
                    "kind": "autonomous_started",
                    "reply": reply,
                    "speech_text": "허락해 주셔서 감사합니다. 자율학습을 시작하겠습니다. 언제든 불러주시면 바로 멈추겠습니다.",
                    "axis": axis,
                    "pose": pose,
                    "scene": self.current_scene,
                    "autonomous_study": sched.get_status(),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "status": self.get_status(),
                }
            if any(k in low for k in ("아니", "나중에", "됐어", "하지 마", "하지마", "거절", "안 돼", "안돼", "no")):
                dec = sched.decline_proposal()
                axis, pose = self._choose_pose_and_axis("idle")
                reply = str(dec["reply"])
                self._append_replay(role="dami", kind="autonomous_declined", text=reply, pose=pose, axis=axis)
                return {
                    "kind": "autonomous_declined",
                    "reply": reply,
                    "speech_text": reply,
                    "axis": axis,
                    "pose": pose,
                    "scene": self.current_scene,
                    "autonomous_study": sched.get_status(),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "status": self.get_status(),
                }

        # (0.2) 자연어 유튜브 영상 학습 명령 (URL이 포함되거나 유튜브 학습 지시 시!)
        m_yt = re.search(r"https?://(?:www\.|m\.)?(?:youtube\.com/watch\?[^\s]+|youtu\.be/[^\s]+|youtube\.com/shorts/[^\s]+)", msg)
        if m_yt and not self.public_demo_mode:
            yt_url = m_yt.group(0).rstrip(".,);!?'\"")
            out = self.runtime.sensory_cortex.study_youtube_url(url=yt_url, allow_network=True)
            last_mp = out.pop("last_percept", None)
            if last_mp is not None and getattr(last_mp, "combined_ascii_panel", ""):
                self.current_space = last_mp.coord_space
                self.current_scene = _serialize_coord_scene(
                    space=last_mp.coord_space,
                    edges=[],
                    title=f"유튜브 자율 감각 학습: {out.get('stream_title', '')}",
                    source_text=last_mp.summary_ko,
                    axis=self.current_axis,
                    pose=self.current_pose,
                )
                self.current_scene["ascii_3d"] = last_mp.combined_ascii_panel
            axis, pose = self._choose_pose_and_axis("eureka" if out.get("ok") else "think")
            title_s = str(out.get("stream_title") or yt_url)
            summary_s = str(out.get("summary_ko") or out.get("error") or "유튜브 학습 처리 완료")
            reply = f"[유튜브 감각·개념 학습 {'완료' if out.get('ok') else '안내'}]\n• 대상: {title_s}\n• 요약: {summary_s}"
            self._append_replay(role="dami", kind="youtube_study", text=reply, pose=pose, axis=axis)
            return {
                "kind": "youtube_study",
                "reply": reply,
                "speech_text": f"유튜브 영상 {title_s[:30]} 학습을 마쳤습니다." if out.get("ok") else "유튜브 영상을 불러오는 데 문제가 있었습니다.",
                "axis": axis,
                "pose": pose,
                "scene": self.current_scene,
                "youtube_result": out,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "status": self.get_status(),
            }

        # (0.3) 자연어 자율학습 / 자가학습 중지 명령
        if any(k in low for k in ("자율학습", "자가학습", "자가놀이", "사고실험")) and any(
            s in low for s in ("멈춰", "중지", "그만", "정지", "꺼", "스톱", "stop")
        ):
            st_res = sched.stop_background(reason="user_chat_stop")
            axis, pose = self._choose_pose_and_axis("idle")
            st_cur = st_res["status"]
            reply = (
                f"[자율학습 중지] 백그라운드 자율학습을 멈추고 돌아왔습니다. "
                f"(누적 사이클 {st_cur['cycles_completed']}회 · 검증 법칙 {st_cur['laws_verified_total']}건 · "
                f"자가출제 {st_cur['sparring_solved_total']}건)"
            )
            self._append_replay(role="dami", kind="autonomous_stopped", text=reply, pose=pose, axis=axis)
            return {
                "kind": "autonomous_stopped",
                "reply": reply,
                "speech_text": "자율학습을 중지하고 대기 상태로 돌아왔습니다.",
                "axis": axis,
                "pose": pose,
                "scene": self.current_scene,
                "autonomous_study": st_cur,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "status": self.get_status(),
            }

        # (0.4) 자연어 자율학습 / 자가학습 시작 명령
        if (not self.public_demo_mode) and any(k in low for k in ("자율학습", "자가학습", "자가놀이", "사고실험", "혼자 공부", "스스로 공부")) and any(
            v in low for v in ("시작", "해줘", "해봐", "돌려", "실행", "켜", "해 ", "할래", "해보자")
        ):
            one_shot = any(o in low for o in ("한 번", "한번", "1회"))
            cyc = sched.run_single_cycle(mode="dream_play" if "자가놀이" in low else "auto", commit_verified_laws=True)
            if not one_shot:
                sched.start_background(mode="auto", max_cycles=0, commit_verified_laws=True)
            dp = cyc.get("dream_play") or {}
            te = dp.get("thought_experiments") or {}
            sp = dp.get("self_play") or {}
            au = cyc.get("anchor_audit") or {}
            axis, pose = self._choose_pose_and_axis("eureka")
            reply = (
                f"[통합 자율학습 {'1회 완료' if one_shot else '시작 (1차 사이클 완료 · 백그라운드 진행 중)'}]\n"
                f"• 내면 사고실험실: 검증 법칙 {te.get('laws_discovered', 0)}건 · 거짓 가설 반증 {te.get('false_conjectures_rejected', 0)}건\n"
                f"• 자가출제 스파링: {sp.get('solved', 0)}/{sp.get('generated', 0)} 통과 (SchemaBank 축적)\n"
                f"• Tier-1 Lean 앵커 점검: {au.get('korean_summary', '정상')}\n"
                f"• 언제든 새로운 질문을 입력하시거나 ‘자율학습 멈춰’라고 말씀하시면 즉시 멈추고 복귀합니다."
            )
            self._append_replay(role="dami", kind="autonomous_started", text=reply, pose=pose, axis=axis)
            return {
                "kind": "autonomous_started",
                "reply": reply,
                "speech_text": f"내면 좌표계 자율학습을 실행했습니다. 법칙 {te.get('laws_discovered', 0)}건을 검증했고 언제든 불러주시면 멈추겠습니다.",
                "axis": axis,
                "pose": pose,
                "scene": self.current_scene,
                "autonomous_cycle": {k: v for k, v in cyc.items() if k != "youtube_last_percept"},
                "autonomous_study": sched.get_status(),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "status": self.get_status(),
            }

        # (0.6) Step 10A: 자연어 마리오 1-1 좌표계 게임 아레나 명령 ("마리오 1-1 시작해줘", "유치원 그림 카드 게임 해줘", "좌표계 게임 훈련해줘")
        if any(k in low for k in ("마리오", "mario", "좌표계 게임", "게임 아레나", "그림 카드 게임", "유치원 게임")) and any(
            v in low for v in ("시작", "해줘", "해봐", "돌려", "실행", "훈련", "플레이", "도전", "켜")
        ):
            w_filter = "all"
            if any(k in low for k in ("유치원", "1-1", "그림 카드")) and "전체" not in low and "1-4" not in low:
                w_filter = "W1-1_KINDERGARTEN"
            elif any(k in low for k in ("초등", "1-2")):
                w_filter = "W1-2_ELEMENTARY"
            elif any(k in low for k in ("중등", "1-3")):
                w_filter = "W1-3_MIDDLE"
            elif any(k in low for k in ("고등", "보스", "1-4")):
                w_filter = "W1-4_HIGH"
            rep = self.run_mario11_arena(world=w_filter, max_practice_bosses=8, commit_to_brain=True, use_reflect_2x=False)
            ws = rep.get("world_stats") or {}
            lines_w = [
                f"• {wn}: 1선다 {st['u1_ok']}/{st['stages']} → 2선다 {st['u2_ok']}/{st['stages']} → 5선다 {st['u5_ok']}/{st['stages']}"
                for wn, st in ws.items()
            ]
            axis, pose = self._choose_pose_and_axis("eureka")
            reply = (
                f"[🎮 슈퍼마리오 1-1 좌표계 게임 아레나 완료 ({rep['total_stages']}스테이지 · {rep['elapsed_sec']}초)]\n"
                + "\n".join(lines_w)
                + f"\n• 0-BP 신규 각인: +{rep['new_0bp_events']}건 (봉인 유출 0% · 좌측 4-프레임 월드모델 패널에 재생 준비 완료!)"
            )
            self._append_replay(role="dami", kind="mario11_arena", text=reply, pose=pose, axis=axis)
            return {
                "kind": "mario11_arena",
                "reply": reply,
                "speech_text": f"슈퍼마리오 1-1 좌표계 게임 {rep['total_stages']}개 스테이지를 완주했습니다. 좌측 월드모델 창에서 4-프레임 시뮬레이션을 확인해 보세요.",
                "axis": axis,
                "pose": pose,
                "scene": self.current_scene,
                "mario11_report": rep,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "status": self.get_status(),
            }

        # (0.7) Step 11: 자연어 4계층 월드모델 & 5계층 규칙 오버레이 상태/전환 명령
        if any(k in low for k in ("월드모델", "월드 모델", "4프레임", "4-프레임", "규칙 오버레이", "규칙 스택", "문턱", "영점")) and any(
            v in low for v in ("상태", "보여", "알려", "확인", "점검")
        ):
            cal = self.runtime.q9_branch.threshold_calibrator.summary()
            th = cal["thresholds"]
            rs = self.runtime.rule_stack.get_status()
            dec = rs.get("last_decision") or {}
            wm = self.last_world_model_4frames or {}
            axis, pose = self._choose_pose_and_axis("ai_book_open")
            reply = (
                f"[🧩 다미 범용 4계층 월드모델(L0→L3) & 5계층 규칙 오버레이 상태]\n"
                f"• 활성 공간: {rs.get('active_space', '일반')} | 활성 프로토콜: {rs.get('active_protocol_id', '-')}\n"
                f"• 규칙 스택: 총 {rs.get('catalog_size', 0)}개 (학습된 규칙 {rs.get('learned_rules_count', 0)}개 · 중재 충돌 {rs.get('total_conflicts_arbitrated', 0)}건 · 샌드박스 {rs.get('total_sandbox_runs', 0)}회)\n"
                f"• 최근 월드모델: 도메인={wm.get('domain_kind', wm.get('track', 'READY'))} | 입자 {wm.get('particle_count', 0)}개 → 엣지 {wm.get('edge_count', 0)}건\n"
                f"• 자동 영점 문턱: Pass-2 margin={th['pass2_min_margin']} · Elim-Neg={th['elim_neg_min_margin']} · Bogi={th['bogi_min_margin']} (관찰 {cal['total_observations']}건)"
            )
            self._append_replay(role="dami", kind="world_model_status", text=reply, pose=pose, axis=axis)
            return {
                "kind": "world_model_status",
                "reply": reply,
                "speech_text": "현재 범용 4계층 월드모델과 5계층 규칙 오버레이 상태를 표시했습니다.",
                "axis": axis,
                "pose": pose,
                "scene": self.current_scene,
                "world_model_4frames": wm,
                "rule_overlay_stack": rs,
                "threshold_calibrator": cal,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "status": self.get_status(),
            }

        # (0.5) 자연어 2계층 백과사전 앵커 점검/복구 명령
        if any(k in low for k in ("앵커", "백과사전")) and any(
            v in low for v in ("점검", "복구", "검증", "무결성", "검사", "상태")
        ):
            rep = self.runtime.audit_and_heal_canonical_anchors(auto_heal=True, seed_missing=True)
            two_tier = self.runtime.get_two_tier_encyclopedia_status()
            t1 = two_tier["tier1_canonical_anchor"]
            t2 = two_tier["tier2_massive_archive"]
            axis, pose = self._choose_pose_and_axis("eureka")
            reply = (
                f"{rep['korean_summary']}\n"
                f"• Tier-1 절대 기준(Lean 앵커 · 스토아/유교 필터): {t1['entries']}개 공리 (SHA-256: {t1['sha256_prefix']}… · 오염 차단 누적 {t1['blocked_pollution_total']}건)\n"
                f"• Tier-2 대량 정보 보관소: {t2['total_pages']:,}쪽 ({len(t2['books'])}권 오프라인 아카이브)"
            )
            self._append_replay(role="dami", kind="anchor_audit", text=reply, pose=pose, axis=axis)
            return {
                "kind": "anchor_audit",
                "reply": reply,
                "speech_text": f"백과사전 1계층 절대 기준 앵커 {t1['entries']}개 점검을 마쳤습니다. 무결성 {int(rep['integrity_after']*100)}퍼센트입니다.",
                "axis": axis,
                "pose": pose,
                "scene": self.current_scene,
                "anchor_audit": rep,
                "two_tier_encyclopedia": two_tier,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "status": self.get_status(),
            }

        # 취소/종료 발화로 공책 코칭 세션 해제
        if self.active_notebook_coaching_id and any(k in low for k in ("그만", "취소", "넘어가", "패스", "종료")):
            if "다음" not in low:
                self.active_notebook_coaching_id = None
                axis, pose = self._choose_pose_and_axis("idle")
                reply = "알겠습니다. 공책 질문 대화를 잠시 멈추었습니다. 언제든 다시 말씀해 주세요."
                self._append_replay(role="dami", kind="notebook_cancel", text=reply, pose=pose, axis=axis)
                return {
                    "kind": "notebook_cancel",
                    "reply": reply,
                    "speech_text": reply,
                    "axis": axis,
                    "pose": pose,
                    "scene": self.current_scene,
                    "exam": self.exam_mgr.get_state(),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "status": self.get_status(),
                }

        # (A) 자연어 시험 파일 풀이 명령 ("수능 시험 10문제 풀어줘", "SAT 시험 풀어봐", "주어진 시험 파일 읽고 풀어줘")
        is_exam_cmd = (
            any(k in low for k in ("시험", "수능", "sat", "kmmlu", "모의고사", "기출"))
            and any(v in low for v in ("풀어", "풀이", "응시", "쳐봐", "봐줘", "도전", "치러", "읽고 풀", "시작"))
            and not any(nb in low for nb in ("공책", "틀렸던", "모르는 문제", "질문해"))
        )
        if is_exam_cmd:
            self.active_notebook_coaching_id = None
            return self._handle_chat_exam_command(msg, t0)

        # (B) 자연어 질문 공책 전체 재도전 명령 ("공책 문제 다시 풀어봐", "못 푼 문제 재도전")
        is_revisit_cmd = (
            any(k in low for k in ("공책", "노트", "못 풀", "못푼", "틀렸던", "모르던", "미해결"))
            and any(v in low for v in ("다시 풀", "재도전", "재풀이", "다시 점검", "다시 확인"))
        )
        if is_revisit_cmd:
            self.active_notebook_coaching_id = None
            return self._handle_chat_notebook_revisit(t0)

        # (C) 자연어 질문 공책 조회 & 다미가 직접 질문하기 ("공책에 모르는 문제 질문해 봐", "틀렸던 문제 물어봐", "다음 질문")
        is_ask_nb_cmd = (
            (
                any(k in low for k in ("공책", "노트", "기록해둔", "기록해 둔", "모르거나 틀린", "틀린 문제", "모르는 문제", "모르는 거", "질문할 거", "질문할 것"))
                and any(v in low for v in ("질문", "물어봐", "물어 봐", "보여줘", "보여 줘", "살펴", "알려줘", "있어", "있니"))
            )
            or (self.active_notebook_coaching_id is not None and any(k in low for k in ("다음 문제", "다음 질문", "다른 문제", "다른 질문")))
        )
        if is_ask_nb_cmd:
            advance = any(k in low for k in ("다음", "다른", "넘겨"))
            return self._handle_chat_notebook_ask(t0, advance=advance)

        # (D) 진행 중인 공책 질문에 대한 사용자의 자연어 소크라테스 힌트 응답
        if self.active_notebook_coaching_id is not None and len(msg) >= 4:
            # 완전히 다른 새 질문(물음표)이 아니라 힌트/원리 설명이면 공책 코칭으로 연결!
            if "?" not in msg and "？" not in msg and not _is_question_text(msg):
                return self._handle_chat_notebook_hint(msg, scope, t0)

        return None

    def _handle_chat_exam_command(self, msg: str, t0: float) -> Dict[str, Any]:
        low = msg.lower()
        st = self.exam_mgr.get_state()
        avail = {s["set_id"]: s for s in st.get("sets", [])}
        is_sealed = any(k in low for k in ("봉인", "실전 평가", "sealed"))

        if "sat" in low or "미국" in low or "에스에이티" in low:
            cand = "official_sat_sealed" if is_sealed else "official_sat_practice"
            fallback = "sealed_sat_v1" if is_sealed else "practice_sat_day1"
        elif "kmmlu" in low or "전과목" in low or "전 과목" in low:
            cand = "official_kmmlu_sealed" if is_sealed else "official_kmmlu_practice"
            fallback = "practice_csat_day1"
        else:
            cand = "official_csat_haerae_sealed" if is_sealed else "official_csat_haerae_practice"
            fallback = "sealed_csat_v1" if is_sealed else "practice_csat_day1"

        set_id = cand if cand in avail else (fallback if fallback in avail else next(iter(avail.keys())))

        # 과목 필터 감지
        spec = avail.get(set_id, {})
        subject_filter = "ALL"
        for sb in spec.get("subjects", []):
            key_tokens = [tok for tok in re.split(r"[\s·()]+", str(sb)) if len(tok) >= 2 and tok not in ("수능", "KMMLU", "Official")]
            if any(tok.lower() in low for tok in key_tokens):
                subject_filter = sb
                break

        # 문항 수 파싱 (채팅 응답성을 위해 기본 10문항, 명시 시 최대 60문항)
        m_num = re.search(r"(\d+)\s*(?:문제|문항|개)", msg)
        if m_num:
            batch_limit = max(1, min(60, int(m_num.group(1))))
        elif any(k in low for k in ("전체", "모두", "전부", "다 풀")):
            batch_limit = 30
        else:
            batch_limit = 10

        sess = self.exam_mgr.start_exam(
            set_id=set_id,
            subject_filter=subject_filter,
            batch_limit=batch_limit,
            only_unattempted=True,
        )
        # 미응시 문항이 0개면 자동으로 처음부터 다시 풀기
        if int(sess.get("total", 0)) == 0:
            self.exam_mgr.reset_set_progress(set_id)
            sess = self.exam_mgr.start_exam(
                set_id=set_id,
                subject_filter=subject_filter,
                batch_limit=batch_limit,
                only_unattempted=True,
            )

        last_rec: Optional[Dict[str, Any]] = None
        for _ in range(int(sess.get("total", 0)) + 2):
            step = self.exam_mgr.step_next(self.runtime)
            if step.get("record"):
                last_rec = step["record"]
            sess = step["session"]
            if step.get("finished"):
                break

        if last_rec:
            q_enc = self.runtime.encoder.encode_text(last_rec["question"], default_scope="현실")
            self.current_space = q_enc.coord_space
            self.current_edges = list(q_enc.coord_edges)
            self.current_scene = _encoding_to_scene(q_enc, title=f"시험 완료: {sess.get('title', set_id)}")

        report_txt, speech_txt = self._build_exam_completion_report(sess)
        # 사용자가 "전체"를 요청했는데 30문항 회차로 끊어 푼 경우 안내 덧붙임
        rem_left = max(0, int(sess.get("pool_total", 0)) - int(sess.get("total", 0)))
        if any(k in low for k in ("전체", "모두", "전부", "다 풀")) and rem_left > 0:
            report_txt += f"\n(※ 대화창 응답 속도 보호를 위해 이번 턴에 {sess.get('total')}문항을 먼저 완료했습니다. “이어서 30문제 더 풀어줘”라고 말씀하시면 바로 계속 진행합니다.)"

        corr = int(sess.get("correct") or 0)
        axis, pose = self._choose_pose_and_axis("eureka" if corr > 0 else "thinking")
        self._append_replay(role="dami", kind="chat_exam_complete", text=report_txt, pose=pose, axis=axis)
        return {
            "kind": "chat_exam_complete",
            "reply": report_txt,
            "speech_text": speech_txt,
            "axis": axis,
            "pose": pose,
            "scene": self.current_scene,
            "thinking_tree": self.runtime.q9_branch.last_tree_snapshot,
            "exam": self.exam_mgr.get_state(),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "status": self.get_status(),
        }

    def _handle_chat_notebook_ask(self, t0: float, *, advance: bool = False) -> Dict[str, Any]:
        ex = self.exam_mgr.get_state()
        open_items = list(ex.get("inbox_open") or [])
        if not open_items:
            self.active_notebook_coaching_id = None
            axis, pose = self._choose_pose_and_axis("idle")
            reply = "질문 공책을 모두 살펴보았는데, 현재 해결되지 않고 남아 있는 문제가 없습니다. 새로운 시험이나 학습 내용을 주시면 도전해 보겠습니다."
            self._append_replay(role="dami", kind="notebook_empty", text=reply, pose=pose, axis=axis)
            return {
                "kind": "notebook_empty",
                "reply": reply,
                "speech_text": reply,
                "axis": axis,
                "pose": pose,
                "scene": self.current_scene,
                "exam": ex,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "status": self.get_status(),
            }

        if advance:
            self.notebook_ask_cursor = (self.notebook_ask_cursor + 1) % len(open_items)
        else:
            self.notebook_ask_cursor = self.notebook_ask_cursor % len(open_items)
        it = open_items[self.notebook_ask_cursor]
        self.active_notebook_coaching_id = str(it["inbox_id"])
        diag = it.get("self_diagnosis") or {}

        q_enc = self.runtime.encoder.encode_text(str(it.get("question") or ""), default_scope="현실")
        self.current_space = q_enc.coord_space
        self.current_edges = list(q_enc.coord_edges)
        self.current_scene = _encoding_to_scene(q_enc, title=f"공책 질문 [{it['inbox_id']}] {it.get('entity', '')}")

        choices_lines = ""
        if it.get("choices"):
            choices_lines = "\n" + "\n".join(f"  {c.get('key')}) {str(c.get('text') or '')[:80]}" for c in it["choices"][:5])

        reply = (
            f"제 질문 공책을 살펴보니 현재 총 {len(open_items)}건의 미해결 문제가 기록되어 있습니다.\n"
            f"그중 {self.notebook_ask_cursor + 1}번째 기록인 [{it['inbox_id']} · {it.get('subject', '')}] 문제를 여쭤보고 싶습니다.\n\n"
            f"📌 문제: {str(it.get('question') or '')[:360]}{choices_lines}\n\n"
            f"🧠 제가 스스로 분석한 막힘 원인:\n"
            f"• 막힘 유형: {diag.get('failure_label_ko', it.get('verdict', '미해결'))}\n"
            f"• 어디서 막혔는가: {diag.get('exact_bottleneck_ko', '')}\n"
            f"• 필요하다고 생각한 지식·방법: {diag.get('needed_knowledge_and_method_ko', '')}\n\n"
            f"💬 선생님께 드리는 질문:\n{diag.get('socratic_question_for_tutor_ko') or it.get('dami_question')}\n\n"
            f"(정답 대신 핵심 원리나 생각의 방향 힌트를 바로 채팅으로 말씀해 주시면, 제가 그 힌트를 배우고 스스로 다시 풀어 보겠습니다. 다른 문제를 보시려면 ‘다음 질문’이라고 말씀해 주세요.)"
        )
        speech = f"질문 공책에 총 {len(open_items)}건이 남아 있습니다. {it.get('entity') or it.get('subject')} 문제에서 막힌 원리를 힌트로 알려주실 수 있을까요."
        axis, pose = self._choose_pose_and_axis("thinking")
        self._append_replay(role="dami", kind="notebook_ask", text=reply, pose=pose, axis=axis)
        return {
            "kind": "notebook_ask",
            "reply": reply,
            "speech_text": speech,
            "active_inbox_id": self.active_notebook_coaching_id,
            "axis": axis,
            "pose": pose,
            "scene": self.current_scene,
            "exam": ex,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "status": self.get_status(),
        }

    def _handle_chat_notebook_hint(self, hint_text: str, scope: str, t0: float) -> Dict[str, Any]:
        inbox_id = str(self.active_notebook_coaching_id or "")
        try:
            out = self.exam_mgr.coach_inbox_with_hint(
                self.runtime,
                inbox_id=inbox_id,
                hint_text=hint_text,
                scope=scope,
            )
        except Exception:
            self.active_notebook_coaching_id = None
            return self._handle_textbook_learn(hint_text, scope, t0)

        ret = out["retry"]
        it = ret["item"]
        solved = bool(ret["solved_now"])
        ready_ox = bool(ret["ready_for_user_ox"])
        ripple = out["ripple_revisit"]
        ck_pref = f"[선지 {it['dami_choice_key']}] " if it.get("dami_choice_key") else ""

        if solved:
            self.active_notebook_coaching_id = None
            axis, pose = self._choose_pose_and_axis("eureka")
            reply = (
                f"알려주신 힌트 원리({out['hint_committed_0bp']}건)를 0-BP로 이해한 뒤 [{inbox_id}] 문제를 다시 풀어 보았고, 스스로 정답을 맞혔습니다!\n"
                f"• 도출한 답: {ck_pref}{it.get('dami_attempt')}\n"
                f"• 이 문제는 해결 완료로 정리했습니다. 공책의 다음 문제도 물어볼까요?"
            )
            speech = "힌트를 바탕으로 스스로 문제를 풀어냈습니다. 다음 문제도 여쭤볼까요."
        elif ready_ox:
            self.active_notebook_coaching_id = None
            axis, pose = self._choose_pose_and_axis("eureka")
            reply = (
                f"알려주신 힌트를 적용해 [{inbox_id}] 문제를 다시 생각해 보았습니다.\n"
                f"• 새 답안: {ck_pref}{it.get('dami_attempt')}\n"
                f"제가 제대로 이해한 게 맞나요?"
            )
            speech = f"힌트를 적용해 다시 풀어 보았습니다. {ck_pref}{it.get('dami_attempt')}"
        else:
            diag = it.get("self_diagnosis") or {}
            axis, pose = self._choose_pose_and_axis("thinking")
            reply = (
                f"주신 힌트({out['hint_committed_0bp']}건)를 기억해 두고 [{inbox_id}] 문제를 다시 시도해 보았지만, 아직 완전히 풀리지 않았습니다.\n"
                f"• 남은 막힘: {diag.get('exact_bottleneck_ko', '')}\n"
                f"• 추가로 여쭙고 싶은 점: {diag.get('socratic_question_for_tutor_ko', '')}\n"
                f"(추가 힌트를 주시거나, ‘다음 질문’ / ‘그만’이라고 말씀해 주세요.)"
            )
            speech = "힌트를 기억했지만 아직 한 가지 원리가 더 필요합니다."

        ripple_hits = len(ripple.get("newly_solved", [])) + len(ripple.get("ready_for_ox", []))
        if ripple_hits > 0:
            reply += f"\n✨ 파급 효과: 방금 배운 힌트로 공책의 다른 미해결 문제 {ripple_hits}건도 함께 풀렸습니다!"

        self._append_replay(role="dami", kind="chat_socratic_hint", text=reply, pose=pose, axis=axis)
        return {
            "kind": "chat_socratic_hint",
            "reply": reply,
            "speech_text": speech,
            "axis": axis,
            "pose": pose,
            "scene": self.current_scene,
            "thinking_tree": self.runtime.q9_branch.last_tree_snapshot,
            "exam": out["exam"],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "status": self.get_status(),
        }

    def _handle_chat_notebook_revisit(self, t0: float) -> Dict[str, Any]:
        rev = self.exam_mgr.revisit_open_questions(
            self.runtime,
            only_relevant=False,
            trigger="chat_revisit_all",
        )
        n_sol = len(rev["newly_solved"])
        n_ox = len(rev["ready_for_ox"])
        n_open = len(rev["still_open"])
        axis, pose = self._choose_pose_and_axis("eureka" if (n_sol + n_ox) > 0 else "thinking")
        lines = [
            f"[질문 공책 자율 재도전 완료] 미해결 {rev['checked']}건을 모두 다시 풀어 보았습니다.",
            f"• 자력 정답 돌파: {n_sol}건 · 새 답안 확인 대기: {n_ox}건 · 여전히 막힘: {n_open}건",
        ]
        for s in rev["newly_solved"][:8]:
            it = s["item"]
            lines.append(f"  ✓ [{it['inbox_id']}] {it.get('entity')} — 새로 쌓인 지식으로 돌파!")
        reply = "\n".join(lines)
        speech = (
            f"공책의 미해결 문제 {rev['checked']}건을 다시 풀어 {n_sol + n_ox}건을 새로 해결했습니다."
            if (n_sol + n_ox) > 0
            else f"공책 {rev['checked']}건을 다시 풀어 보았지만 아직 더 배워야 할 원리가 남아 있습니다."
        )
        self._append_replay(role="dami", kind="chat_notebook_revisit", text=reply, pose=pose, axis=axis)
        return {
            "kind": "chat_notebook_revisit",
            "reply": reply,
            "speech_text": speech,
            "axis": axis,
            "pose": pose,
            "scene": self.current_scene,
            "exam": self.exam_mgr.get_state(),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "status": self.get_status(),
        }

    def _handle_textbook_learn(self, text: str, scope: str, t0: float) -> Dict[str, Any]:
        res = self.runtime.read_and_learn_text(
            text=text,
            default_scope=scope,
            trust_level="verified",
            provenance="DAMI_STUDIO_TEXTBOOK",
        )
        enc: DualStreamEncoding = res["encoding"]
        self.current_space = enc.coord_space
        self.current_edges = list(enc.coord_edges)
        self.current_scene = _encoding_to_scene(enc, title="방향 1(미세 원자) ↔ 방향 2(3D 거시 형태) 학습")
        self.active_ox = None

        n_atoms = len(enc.micro_atoms)
        n_comm = int(res.get("committed_0bp", 0))
        gestalt_ko = enc.macro_gestalt.korean_gestalt_summary
        axis, pose = self._choose_pose_and_axis("reading")

        if n_atoms == 0:
            reply = (
                "문장을 3D 좌표계에 펼쳐 보았지만 명확한 관계 원자가 잡히지 않았습니다. "
                "핵심 주어와 관계가 드러나게 말씀해 주시면 0-BP로 바로 기억해 두겠습니다."
            )
            axis, pose = self._choose_pose_and_axis("thinking")
        else:
            atom_preview = ", ".join(f"{a.subject}→[{a.relation}]→{a.object_val[:22]}" for a in enc.micro_atoms[:4])
            reply = (
                f"말씀하신 내용을 양방향으로 읽어 {n_atoms}개의 인지 원자 중 {n_comm}건을 0-BP로 파동 기억에 각인했습니다.\n"
                f"• 방향 1(미세 원자): {atom_preview}\n"
                f"• 방향 2(거시 형태): {gestalt_ko}"
            )

        speech = f"{n_comm}개의 개념을 파동 기억에 저장했습니다. {gestalt_ko}" if n_comm > 0 else "조금 더 구체적인 문장으로 말씀해 주시면 바로 기억해 두겠습니다."
        revisit_out: Dict[str, Any] = {"checked": 0, "newly_solved": [], "ready_for_ox": [], "still_open": []}
        if n_comm > 0:
            learned_ents = [a.subject for a in enc.micro_atoms if a.subject]
            revisit_out, rev_banner = self._auto_revisit_notebook(
                learned_text=text,
                learned_entities=learned_ents,
                trigger="auto_after_textbook",
            )
            # Phase 0 Q9-Reflect-2x 미해결 갭 노트도 동시 자동 재도전!
            try:
                gap_rev = self.runtime.revisit_unresolved_gaps_after_learning(
                    learned_entities=learned_ents,
                    learned_text=text,
                )
                revisit_out["reflect2x_gaps_revisited"] = gap_rev
            except Exception:
                pass
            if rev_banner:
                reply += rev_banner
                axis, pose = self._choose_pose_and_axis("eureka")
                speech += f" 그리고 방금 배운 내용으로 공책에 적어 두었던 과거 미해결 문제 {len(revisit_out['newly_solved']) + len(revisit_out['ready_for_ox'])}건을 새로 풀 수 있게 되었어요."

        self._attach_world_model_4frames(
            input_text=text,
            mode_hint="LEARN",
            ascii_sim_body=self.current_scene.get("ascii_3d", ""),
            atoms=self.current_scene.get("micro_atoms"),
            formulas=self.current_scene.get("micro_formulas"),
            verify_lines=[
                f"• 양방향 인코더 추출 원자: {n_atoms}건 · 0-BP 각인: +{n_comm}건",
                f"• Tier-1 자아 검역소 통과 (차단 {int(res.get('quarantined', 0))}건)",
                f"• 거시 형태: {gestalt_ko[:64]}",
            ],
            verdict_line=f"0-BP 파동 기억 +{n_comm}건 각인 완료" if n_comm > 0 else "관계 원자 미검출 — 보강 대기",
            source_tag="BIDIRECTIONAL_LEARN_0BP",
            confidence=0.95 if n_comm > 0 else 0.35,
        )

        self._append_replay(role="dami", kind="learn_textbook", text=reply, pose=pose, axis=axis, extra={"committed": n_comm})
        return {
            "kind": "learn_textbook",
            "reply": reply,
            "speech_text": speech,
            "committed": n_comm,
            "quarantined": int(res.get("quarantined", 0)),
            "micro_atoms": [a.to_dict() for a in enc.micro_atoms],
            "macro_gestalt": enc.macro_gestalt.to_dict(),
            "auto_revisit": revisit_out,
            "exam": self.exam_mgr.get_state(),
            "axis": axis,
            "pose": pose,
            "scene": self.current_scene,
            "thinking_tree": self.runtime.q9_branch.last_tree_snapshot,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "status": self.get_status(),
        }

    def _handle_untrusted_learn(self, text: str, scope: str, t0: float) -> Dict[str, Any]:
        # 격리 인코딩 후 모든 원자를 trust_level="untrusted"로 SelfQuarantineGate에 통과!
        enc = self.runtime.encoder.encode_text(text, default_scope=scope)
        self.current_space = enc.coord_space
        self.current_edges = list(enc.coord_edges)
        self.current_scene = _encoding_to_scene(enc, title="자아 검역소 검사 작업판 (D139 격리)")

        quarantined_items: List[Dict[str, Any]] = []
        committed_items: List[str] = []
        atoms = list(enc.micro_atoms)

        # 단일 간단한 "엔티티는 값이다" 형태인데 원자가 비었으면 직접 폴백 파싱
        if not atoms:
            m = re.match(r"^\s*([가-힣A-Za-z0-9_ ]{1,20}?)(?:은|는|이|가)\s+(.+?)(?:이다|다|\.)?\s*$", text)
            if m:
                ent_a = _clean_entity(m.group(1))
                val_b = m.group(2).strip(" .")
                g = self.runtime.observe(
                    op="fact",
                    scope=scope,
                    ent_a=ent_a,
                    ent_b_or_loc=val_b,
                    source_side="external",
                    relation="definition",
                    trust_level="untrusted",
                    provenance="WEB_UNTRUSTED_TEST",
                )
                if g.get("quarantined"):
                    quarantined_items.append(g["item"])
                else:
                    committed_items.append(f"{ent_a}→{val_b}")
        else:
            for a in atoms:
                g = self.runtime.observe(
                    op="fact",
                    scope=a.scope,
                    ent_a=a.subject,
                    ent_b_or_loc=a.object_val,
                    source_side="external",
                    relation=a.relation,
                    trust_level="untrusted",
                    provenance="WEB_UNTRUSTED_TEST",
                )
                if g.get("quarantined"):
                    quarantined_items.append(g["item"])
                else:
                    committed_items.append(f"{a.subject}→{a.object_val}")

        if quarantined_items:
            axis, pose = self._choose_pose_and_axis("thinking")
            q_desc = "\n".join(
                f"• [{it['qid']}] {it['entity']} → ‘{it['proposed_value']}’ (사유: {it['reason']}, 기존 기억: ‘{it['existing_value']}’)"
                for it in quarantined_items
            )
            reply = (
                f"자아 검역소가 미검증 외부 주장 {len(quarantined_items)}건을 차단·격리했어요! (.helixmem 무손상)\n"
                f"{q_desc}\n아래 검역 큐에서 [승인(ANC 갱신)] 또는 [거부(폐기)]를 선택해 주세요."
            )
            speech = f"자아 검역소가 미검증 주장 {len(quarantined_items)}건을 안전하게 격리했어요."
        else:
            axis, pose = self._choose_pose_and_axis("reading")
            reply = f"충돌이나 핵심 자아 침해가 없는 신규 정보 {len(committed_items)}건이 통과되어 기록되었습니다."
            speech = "충돌이 없는 신규 정보로 확인되어 기억에 반영했어요."

        self._attach_world_model_4frames(
            input_text=text,
            mode_hint="QUARANTINE",
            ascii_sim_body=self.current_scene.get("ascii_3d", ""),
            atoms=self.current_scene.get("micro_atoms"),
            verify_lines=[
                f"• 자아 검역소(Tier-1 철학·윤리 방화벽): 차단 {len(quarantined_items)}건 / 통과 {len(committed_items)}건",
                "• D139 본체 기억 격리 보호 100%",
            ],
            verdict_line=f"🛡 미검증 주장 {len(quarantined_items)}건 격리 차단!" if quarantined_items else f"신규 정보 {len(committed_items)}건 안전 통과",
            source_tag="SELF_QUARANTINE_GATE",
            confidence=1.0,
        )

        self._append_replay(role="dami", kind="quarantine_check", text=reply, pose=pose, axis=axis)
        return {
            "kind": "quarantine_check",
            "reply": reply,
            "speech_text": speech,
            "quarantined_items": quarantined_items,
            "committed_items": committed_items,
            "axis": axis,
            "pose": pose,
            "scene": self.current_scene,
            "thinking_tree": self.runtime.q9_branch.last_tree_snapshot,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "status": self.get_status(),
        }

    def _handle_question(self, text: str, scope: str, allow_wiki_live: bool, t0: float) -> Dict[str, Any]:
        stem, choices = _extract_mcq_choices(text)
        entity, relation, det_scope = _parse_question_target(stem, self.runtime.agent, self.runtime.shelf)
        use_scope = scope if scope != "현실" else det_scope

        # 질문 문맥을 D139 격리 작업판에서 3D 시각화 (본체 기억 0% 무오염!)
        q_enc = self.runtime.encoder.encode_text(stem, default_scope=use_scope)
        self.current_space = q_enc.coord_space
        self.current_edges = list(q_enc.coord_edges)
        self.current_scene = _encoding_to_scene(q_enc, title=f"Q9-Branch 사고 좌표계: {entity or '추론'}")

        # 1) Q9-Branch 4가지 병렬 뻗기 + 연속 반감 가지치기 실행 (Tier 1 내부 기억 + Tier 2 고정 백과사전 + Step 5.7 순수 좌표 기하 수학·자율 과학 월드)
        branch_out = self.runtime.think_with_branches(
            scope=use_scope,
            entity=entity,
            relation=relation,
            question_text=stem,
            choices=choices if choices else None,
            use_pruning=True,
            use_notebook=True,
        )

        # 1.5) Phase 0 `Q9-Reflect-2x`: 1차 탐색이 정직 기권(ASK_EXTERNAL)이면 연속 2패스 자가진단 + 백과 역탐색 + 유사 파동 재도전!
        reflect2x_out: Optional[Dict[str, Any]] = None
        if branch_out["status"] == "ASK_EXTERNAL":
            try:
                reflect2x_out = self.runtime.think_with_reflective_loop_2x(
                    scope=use_scope,
                    entity=entity,
                    relation=relation,
                    question_text=stem,
                    choices=choices if choices else None,
                    record_unresolved_if_failed=True,
                )
                if reflect2x_out.get("status") == "ANSWER" and reflect2x_out.get("answer"):
                    branch_out = dict(branch_out)
                    branch_out["status"] = "ANSWER"
                    branch_out["answer"] = reflect2x_out["answer"]
                    branch_out["choice_key"] = reflect2x_out.get("choice_key")
                    branch_out["winning_strategy"] = f"q9_reflect_2x({reflect2x_out.get('winning_pass', 'pass')})"
                    branch_out["confidence"] = float(reflect2x_out.get("confidence", 0.72))
                    branch_out["evidence"] = str(reflect2x_out.get("evidence", "2회 연속 자가진단·백과 재탐색 해결"))
                    branch_out["source_tag"] = "Q9_REFLECT_2X_RESCUE"
            except Exception:
                reflect2x_out = None

        # 1.8) Step 5.7 순수 좌표 기하 바둑판 / 자율 물리·화학 시뮬레이션 궤적이 생성되면 좌측 사고 패널에 실시간 투영!
        geo_snap = branch_out.get("geo_board_snapshot")
        if isinstance(geo_snap, dict) and geo_snap.get("ascii_plot"):
            self.current_scene["title"] = f"순수 좌표계 사고판 · {geo_snap.get('title', '기하 추론')}"
            self.current_scene["geo_board"] = geo_snap
            self.current_scene["ascii_3d"] = geo_snap["ascii_plot"]
            geo_frames = list(geo_snap.get("frames_ascii") or [])
            if geo_frames:
                self.current_scene["ascii_diorama_frames"] = geo_frames
            else:
                self.current_scene["ascii_diorama_frames"] = [geo_snap["ascii_plot"]] + list(
                    self.current_scene.get("ascii_diorama_frames") or []
                )[:5]

        # 2) O/X 인터랙티브 세션 기록 (정답 미제공 상태에서 X를 누르면 바로 끈기 백트래킹 가능!)
        self.active_ox = {
            "scope": use_scope,
            "entity": entity,
            "relation": relation,
            "question_text": stem,
            "choices": choices if choices else None,
            "rejected_answers": set(),
            "rejected_choice_keys": set(),
            "failed_strategies": set(),
            "last_answer": branch_out.get("answer"),
            "last_choice_key": branch_out.get("choice_key"),
            "last_strategy": branch_out.get("winning_strategy"),
            "problem_type": branch_out.get("problem_type", ""),
            "round_idx": 1,
        }

        wiki_card: Optional[Dict[str, Any]] = None
        needs_human_teaching = False

        if branch_out["status"] == "ANSWER":
            ans = str(branch_out["answer"])
            ck = branch_out.get("choice_key")
            strat = str(branch_out.get("winning_strategy", ""))
            ev = str(branch_out.get("evidence", ""))
            conf = float(branch_out.get("confidence", 0.0))
            intent = "ai_book_open" if strat == "locked_encyclopedia_v5" else "eureka"
            axis, pose = self._choose_pose_and_axis(intent)

            choice_prefix = f"[선지 {ck}] " if ck else ""
            reply = (
                f"{choice_prefix}{ans}\n"
                f"• 채택 가지: `{strat}` (신뢰도 {conf:.2f}, 가지치기 {branch_out['branches_pruned']}/{branch_out['branches_spawned']})\n"
                f"• 근거: {ev}"
            )
            speech = f"{choice_prefix}{ans}"
        else:
            # Tier 2.5: 공식 Wikipedia REST API (CC-BY-SA, 증류 0%!)
            if allow_wiki_live and entity and len(entity) >= 2 and not choices:
                wiki_lang = "en" if use_scope == "EN" else "ko"
                wiki_card = fetch_wikipedia_summary_live(entity, lang=wiki_lang)
                if wiki_card is None and wiki_lang == "ko":
                    wiki_card = fetch_wikipedia_summary_live(entity, lang="en")

            if wiki_card is not None:
                # 공식 CC-BY-SA 위키 요약을 양방향 인코더로 읽어 0-BP 학습(자아 검역소 경유!)
                self.runtime.observe(
                    op="fact",
                    scope=use_scope,
                    ent_a=entity,
                    ent_b_or_loc=wiki_card["short_value"],
                    source_side="external",
                    relation=relation,
                    salience=1.15,
                    trust_level="verified",
                    provenance=wiki_card["citation"],
                )
                w_enc = self.runtime.encoder.encode_text(wiki_card["summary"], default_scope=use_scope)
                self.current_space = w_enc.coord_space
                self.current_edges = list(w_enc.coord_edges)
                self.current_scene = _encoding_to_scene(w_enc, title=f"공식 Wikipedia 열람: {wiki_card['title']}")
                axis, pose = self._choose_pose_and_axis("wiki_lookup")
                reply = (
                    f"내부 기억과 고정 백과사전에는 없어서, 공식 Wikipedia({wiki_card['lang'].upper()}, CC-BY-SA · 증류 0%)에서 직접 찾아 공부했어요!\n"
                    f"• [{wiki_card['title']}]: {wiki_card['short_value']}\n"
                    f"• 출처: {wiki_card['url']} (0-BP 파동 기억 각인 완료 — 다음부터는 내부에서 바로 대답할게요!)"
                )
                speech = f"위키백과에서 {wiki_card['title']} 내용을 찾아 배웠어요. {wiki_card['short_value']}"
            else:
                needs_human_teaching = True
                axis, pose = self._choose_pose_and_axis("thinking")
                # 메타인지 자가 진단 수행 + 미해결 질문 공책에 자동 기록!
                nb_item = self.exam_mgr.register_chat_unresolved(
                    self.runtime,
                    scope=use_scope,
                    entity=entity or stem[:18],
                    relation=relation,
                    question_text=stem,
                    choices=choices if choices else None,
                    branch_result=branch_out,
                    verdict="ABSTAIN",
                )
                diag = nb_item.get("self_diagnosis") or {}
                reply = (
                    f"솔직히 아직 ‘{entity or stem[:24]}’에 대한 확실한 근거를 찾지 못했습니다 (정직 기권 · 환각 0%).\n"
                    f"📝 [메타인지 자가 진단 · 공책 {nb_item['inbox_id']} 기록]\n"
                    f"• 막힘 유형: {diag.get('failure_label_ko', '근거 부족')}\n"
                    f"• 어디서 막혔는가: {diag.get('exact_bottleneck_ko', '')}\n"
                    f"• 필요한 지식·방법: {diag.get('needed_knowledge_and_method_ko', '')}\n"
                    f"• 다미의 질문: {diag.get('socratic_question_for_tutor_ko', '')}"
                )
                speech = f"아직 {entity or '이 내용'}에서 막혔습니다. 정답 대신 필요한 원리 힌트를 주시면 스스로 다시 풀어 보겠습니다."

        # 2.5) Step 10A: 모든 질문·추론 턴을 4-프레임 좌표계 월드모델로 직결(Q9 시뮬레이션 4-프레임 최우선 보존!)
        wm_verdict = (
            f"정답 도출: {('[선지 ' + str(branch_out.get('choice_key')) + '] ') if branch_out.get('choice_key') else ''}{str(branch_out.get('answer') or '')[:90]}"
            if branch_out["status"] == "ANSWER"
            else (
                f"Wikipedia(CC-BY-SA) 학습 완료: {wiki_card['title']}"
                if wiki_card is not None
                else f"정직 기권 (환각 0%) · 질문 공책 기록"
            )
        )
        wm_sim_body = (
            str(geo_snap["ascii_plot"])
            if isinstance(geo_snap, dict) and geo_snap.get("ascii_plot")
            else str(self.current_scene.get("ascii_3d", ""))
        )
        self._attach_world_model_4frames(
            input_text=stem,
            mode_hint="COMPUTATION" if isinstance(geo_snap, dict) else "INFERENCE",
            ascii_sim_body=wm_sim_body,
            atoms=self.current_scene.get("micro_atoms"),
            formulas=self.current_scene.get("micro_formulas"),
            verify_lines=[
                f"• 채택 전략: {branch_out.get('winning_strategy') or branch_out.get('source_tag') or 'Q9_BRANCH'}",
                f"• 가지치기: {branch_out.get('branches_pruned', 0)}/{branch_out.get('branches_spawned', 4)} | 신뢰도 {float(branch_out.get('confidence', 0.0)):.2f}",
                f"• 근거: {str(branch_out.get('evidence') or '')[:64]}",
            ],
            verdict_line=wm_verdict,
            source_tag=str(branch_out.get("source_tag") or branch_out.get("winning_strategy") or "Q9_BRANCH"),
            confidence=float(branch_out.get("confidence") or 0.0),
            existing_anim=branch_out.get("coord_animation"),
        )
        # 2.6) Step 13 Phase 5/6: 질문·객관식 문맥을 4층 적층 `128×128` 6프레임 도트 정비 패널에도 동기화 (`D139_clean`)
        if choices or len(stem) >= 36:
            self._attach_dot_mechanic_6frames(
                question_text=stem,
                passage_text=stem,
                choices=choices if choices else None,
                force_pick=True,
                domain="CHAT_QUESTION",
            )
        elif self.last_dot_mechanic_6frames is not None and isinstance(self.current_scene, dict):
            self.current_scene["dot_mechanic_6frames"] = self.last_dot_mechanic_6frames

        # 2.7) Step 14: 좌측 5모드 뷰어용 백색광 UV~IR 스펙트럼 + AC 역률계 텔레메트리 동기화 (`D139_clean`)
        wl_spec = branch_out.get("white_light_report")
        if wl_spec is None and getattr(self.runtime, "white_light_bus", None) is not None and self.runtime.white_light_bus.last_report is not None:
            wl_spec = self.runtime.white_light_bus.last_report.to_ui_spectrum_dict()
        if isinstance(wl_spec, dict):
            self.last_white_light_spectrum = wl_spec
            if isinstance(self.current_scene, dict):
                self.current_scene["white_light_spectrum"] = wl_spec
        elif self.last_white_light_spectrum is not None and isinstance(self.current_scene, dict):
            self.current_scene["white_light_spectrum"] = self.last_white_light_spectrum

        # 2.8) Step 32: 방정식·수식 풀이 성공 시 동반 시각 출력(칠판에 교점 그래프 자동 병행 송출)
        companion_vb: Optional[Dict[str, Any]] = None
        if branch_out["status"] == "ANSWER" and isinstance(geo_snap, dict) and ("=" in stem and ("x" in stem.lower())):
            try:
                companion_vb = self.visual_board.render(stem, mode="math_plot", source="chat_math_companion")
            except Exception:
                companion_vb = None

        self._append_replay(
            role="dami",
            kind="answer" if not needs_human_teaching else "honest_ask",
            text=reply,
            pose=pose,
            axis=axis,
            extra={"entity": entity, "status": branch_out["status"], "wiki_used": wiki_card is not None},
        )
        return {
            "kind": "answer" if not needs_human_teaching else "honest_ask",
            "reply": reply,
            "speech_text": speech,
            "entity": entity,
            "relation": relation,
            "scope": use_scope,
            "branch_result": branch_out,
            "wiki_card": wiki_card,
            "needs_human_teaching": needs_human_teaching,
            "axis": axis,
            "pose": pose,
            "scene": self.current_scene,
            "visual_board": companion_vb,
            "thinking_tree": self.runtime.q9_branch.last_tree_snapshot,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "status": self.get_status(),
        }

    # ------------------------------------------------------------------
    # 인터랙티브 O/X 끈기 피드백 (정답 미제공!)
    # ------------------------------------------------------------------
    def handle_ox_feedback(self, feedback: str) -> Dict[str, Any]:
        if not self.active_ox:
            raise HTTPException(status_code=400, detail="현재 O/X 채점 대기 중인 질문이 없습니다.")

        fb = feedback.upper()
        ox = self.active_ox
        prob_type = ox.get("problem_type", "general")
        last_strat = ox.get("last_strategy")

        if fb == "O":
            if last_strat:
                self.runtime.q9_branch.notebook.record_external_outcome(prob_type, last_strat, succeeded=True)
            axis, pose = self._choose_pose_and_axis("eureka")
            reply = (
                f"[O 판정 확인] ‘{last_strat or '추론'}’ 전략의 유효성을 방법 층 공책(`MethodNotebook`)에 기록했습니다. "
                f"(총 {ox['round_idx']}라운드)"
            )
            self.active_ox = None
            self._append_replay(role="dami", kind="ox_o", text=reply, pose=pose, axis=axis)
            return {
                "feedback": "O",
                "reply": reply,
                "speech_text": "확인했습니다. 이 풀이 전략을 방법 공책에 기록해 두겠습니다.",
                "axis": axis,
                "pose": pose,
                "thinking_tree": self.runtime.q9_branch.last_tree_snapshot,
                "status": self.get_status(),
            }

        # X 판정 -> 정답을 절대 받지 않고 오답·실패 가지를 봉쇄한 채 다음 라운드 끈기 탐색!
        if last_strat:
            self.runtime.q9_branch.notebook.record_external_outcome(prob_type, last_strat, succeeded=False)
            ox["failed_strategies"].add(last_strat)
        if ox.get("last_answer") is not None:
            ox["rejected_answers"].add(str(ox["last_answer"]))
        if ox.get("last_choice_key") is not None:
            ox["rejected_choice_keys"].add(str(ox["last_choice_key"]))
        ox["round_idx"] = int(ox["round_idx"]) + 1

        next_out = self.runtime.q9_branch.think_round(
            scope=ox["scope"],
            entity=ox["entity"],
            relation=ox["relation"],
            question_text=ox["question_text"],
            choices=ox["choices"],
            rejected_answers=ox["rejected_answers"],
            rejected_choice_keys=ox["rejected_choice_keys"],
            failed_strategies=ox["failed_strategies"],
            round_idx=ox["round_idx"],
            use_pruning=True,
            use_notebook=True,
        )
        # 사고 트리 스냅샷에 새 라운드 누적
        snap = self.runtime.q9_branch.last_tree_snapshot or {"mode": "ox_interactive", "rounds": []}
        rounds = list(snap.get("rounds", []))
        rounds.append(next_out)
        self.runtime.q9_branch.last_tree_snapshot = {
            "mode": "ox_interactive_persistence",
            "avatar_state": "EUREKA_PERSISTENCE_RESCUE" if next_out["status"] == "ANSWER" else "HONEST_ASK",
            "problem_type": next_out["problem_type"],
            "status": next_out["status"],
            "rounds_used": len(rounds),
            "winning_strategy": next_out["winning_strategy"],
            "rounds": rounds,
        }

        ox["last_answer"] = next_out.get("answer")
        ox["last_choice_key"] = next_out.get("choice_key")
        ox["last_strategy"] = next_out.get("winning_strategy")

        if next_out["status"] == "ANSWER":
            axis, pose = self._choose_pose_and_axis("eureka")
            ck_str = f"[선지 {next_out['choice_key']}] " if next_out.get("choice_key") else ""
            reply = (
                f"[X 피드백 수신 → 라운드 {ox['round_idx']} 끈기 재탐색!] 이전 오답을 봉쇄하고 다른 가지(`{next_out['winning_strategy']}`)로 다시 찾았어요:\n"
                f"• 새 답안: {ck_str}{next_out['answer']}\n"
                f"• 근거: {next_out['evidence']}\n"
                f"이번에는 맞나요? (O / X로 알려 주세요!)"
            )
            speech = f"아, 틀렸군요! 다른 방법으로 다시 생각해 봤어요. {ck_str}{next_out['answer']}"
        else:
            axis, pose = self._choose_pose_and_axis("thinking")
            nb_item = self.exam_mgr.register_chat_unresolved(
                self.runtime,
                scope=ox["scope"],
                entity=ox["entity"] or ox["question_text"][:18],
                relation=ox["relation"],
                question_text=ox["question_text"],
                choices=ox["choices"],
                branch_result=next_out,
                verdict="X",
            )
            diag = nb_item.get("self_diagnosis") or {}
            reply = (
                f"[X 피드백 수신 → 라운드 {ox['round_idx']} 정직 기권 · 공책 {nb_item['inbox_id']} 자가 진단 기록]\n"
                f"• 막힘 유형: {diag.get('failure_label_ko', '')}\n"
                f"• 막힌 지점: {diag.get('exact_bottleneck_ko', '')}\n"
                f"• 필요한 지식·방법: {diag.get('needed_knowledge_and_method_ko', '')}\n"
                f"• 다미의 소크라테스 질문: {diag.get('socratic_question_for_tutor_ko', '')}"
            )
            speech = "다른 방법으로도 근거가 부족해 질문 공책에 원인을 분석해 적어 두었습니다. 원리 힌트를 주시면 다시 도전해 보겠습니다."

        self._append_replay(role="dami", kind="ox_x_retry", text=reply, pose=pose, axis=axis)
        return {
            "feedback": "X",
            "round_idx": ox["round_idx"],
            "branch_result": next_out,
            "reply": reply,
            "speech_text": speech,
            "axis": axis,
            "pose": pose,
            "thinking_tree": self.runtime.q9_branch.last_tree_snapshot,
            "status": self.get_status(),
        }

    # ------------------------------------------------------------------
    # 사용자 직접 가르치기 (`TUTOR::human`, 0-BP)
    # ------------------------------------------------------------------
    def handle_teach_human(self, req: TeachHumanRequest) -> Dict[str, Any]:
        if req.raw_text.strip():
            res = self.runtime.read_and_learn_text(
                text=req.raw_text.strip(),
                default_scope=req.scope,
                trust_level="verified",
                provenance="TUTOR::human_text",
            )
            enc: DualStreamEncoding = res["encoding"]
            self.current_space = enc.coord_space
            self.current_edges = list(enc.coord_edges)
            self.current_scene = _encoding_to_scene(enc, title="선생님 직접 가르침 학습")
            n_comm = int(res.get("committed_0bp", 0))
            if n_comm == 0 and req.entity.strip() and req.value.strip():
                self.runtime.observe(
                    op="fact",
                    scope=req.scope,
                    ent_a=req.entity.strip(),
                    ent_b_or_loc=req.value.strip(),
                    source_side="external",
                    relation=req.relation,
                    salience=1.3,
                    trust_level="verified",
                    provenance="TUTOR::human",
                )
                n_comm = 1
            axis, pose = self._choose_pose_and_axis("eureka")
            reply = f"선생님, 직접 가르쳐 주셔서 감사해요! {n_comm}건의 핵심 원리를 0-BP 파동 기억에 각인했어요 (`TUTOR::human`)."
        else:
            ent = req.entity.strip()
            val = req.value.strip()
            if not ent or not val:
                raise HTTPException(status_code=400, detail="개체(entity)와 내용(value), 또는 설명 문장(raw_text)을 입력해 주세요.")
            self.runtime.observe(
                op="fact",
                scope=req.scope,
                ent_a=ent,
                ent_b_or_loc=val,
                source_side="external",
                relation=req.relation,
                salience=1.3,
                trust_level="verified",
                provenance="TUTOR::human",
            )
            enc = self.runtime.encoder.encode_text(f"{ent}은 {val}이다.", default_scope=req.scope)
            self.current_space = enc.coord_space
            self.current_edges = list(enc.coord_edges)
            self.current_scene = _encoding_to_scene(enc, title=f"직접 학습: {ent}")
            axis, pose = self._choose_pose_and_axis("eureka")
            reply = f"선생님께 배웠어요! ‘{req.scope}’ 기준 ‘{ent}’의 [{req.relation}] 정보는 ‘{val}’ — 0-BP 각인 완료 (`TUTOR::human`)."

        revisit_out, rev_banner = self._auto_revisit_notebook(
            learned_text=req.raw_text.strip() or f"{req.entity} {req.value}",
            learned_entities=[req.entity.strip()] if req.entity.strip() else None,
            trigger="auto_after_human_teach",
        )
        if rev_banner:
            reply += rev_banner
        self._append_replay(role="dami", kind="teach_human", text=reply, pose=pose, axis=axis)
        return {
            "ok": True,
            "reply": reply,
            "speech_text": reply.split("\n")[0],
            "auto_revisit": revisit_out,
            "exam": self.exam_mgr.get_state(),
            "axis": axis,
            "pose": pose,
            "scene": self.current_scene,
            "status": self.get_status(),
        }

    # ------------------------------------------------------------------
    # 수치 그래프 양방향 분석 (사용자 발상 직관 데모!)
    # ------------------------------------------------------------------
    def handle_analyze_graph(self, req: GraphAnalyzeRequest) -> Dict[str, Any]:
        pts: List[Tuple[float, float]] = [(float(p[0]), float(p[1])) for p in req.points if len(p) >= 2]
        if len(pts) < 3:
            raise HTTPException(status_code=400, detail="최소 3개 이상의 (x, y) 좌표 점이 필요합니다.")
        enc = self.runtime.analyze_numeric_graph(pts, graph_name=req.graph_name, commit_to_memory=req.commit)
        self.current_space = enc.coord_space
        self.current_edges = list(enc.coord_edges)
        self.current_scene = _encoding_to_scene(enc, title=f"수치 그래프 양방향 해석: {req.graph_name}")
        axis, pose = self._choose_pose_and_axis("graph")

        formulas = enc.micro_formulas
        f_str = formulas[0].get("formula", "수식 후보 탐색 중") if formulas else "수식 없음"
        reply = (
            f"좌표 점 {len(pts)}개를 양방향으로 해석했어요!\n"
            f"• 방향 1(하향 수식 분석): {f_str}\n"
            f"• 방향 2(상향 3D/아스키 거시 형태): {enc.macro_gestalt.korean_gestalt_summary}"
        )
        vb_graph = self.visual_board.render(
            req.graph_name,
            mode="coord_scene",
            spec={
                "title_ko": f"관측 그래프: {req.graph_name}",
                "caption_ko": enc.macro_gestalt.korean_gestalt_summary,
                "points": [{"label": f"P{i+1}", "x": float(x), "y": float(y)} for i, (x, y) in enumerate(pts)],
                "edges": [[i, i + 1, ""] for i in range(max(0, len(pts) - 1))],
            },
            source="analyze_graph",
        )
        self._append_replay(role="dami", kind="analyze_graph", text=reply, pose=pose, axis=axis)
        return {
            "ok": True,
            "reply": reply,
            "speech_text": f"그래프를 분석했어요. {enc.macro_gestalt.korean_gestalt_summary}",
            "formulas": formulas,
            "macro_gestalt": enc.macro_gestalt.to_dict(),
            "axis": axis,
            "pose": pose,
            "scene": self.current_scene,
            "visual_board": vb_graph,
            "status": self.get_status(),
        }


# ----------------------------------------------------------------------
# FastAPI App Factory (`create_app`)
# ----------------------------------------------------------------------


def create_app(
    brain_path: Optional[Path] = None,
    lib_path: Optional[Path] = None,
    notebook_path: Optional[Path] = None,
    seed_starter_demo: bool = True,
    jepa_path: Optional[Path] = None,
    public_demo_mode: Optional[bool] = None,
) -> FastAPI:
    app = FastAPI(
        title="Dami Studio — Helix 0% Attention Wave AI",
        version="2.1.0",
        description="다미 4판 (0% Attention · 0% Softmax · Prism-Field 2.0 · VisualOutputBoard · Ara MCP)",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    controller = DamiStudioController(
        brain_path=brain_path,
        lib_path=lib_path,
        notebook_path=notebook_path,
        seed_starter_demo=seed_starter_demo,
        jepa_path=jepa_path,
        public_demo_mode=public_demo_mode,
    )
    app.state.controller = controller

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def serve_index() -> FileResponse:
        idx = STATIC_DIR / "index.html"
        if not idx.exists():
            raise HTTPException(status_code=404, detail="index.html이 아직 생성되지 않았습니다.")
        return FileResponse(str(idx))

    @app.get("/board")
    def serve_board_popout() -> FileResponse:
        """OBS 브라우저 소스 · 독립 팝아웃 전용 '다미 시각 출력 보조 창' 단독 뷰."""
        idx = STATIC_DIR / "index.html"
        if not idx.exists():
            raise HTTPException(status_code=404, detail="index.html이 아직 생성되지 않았습니다.")
        return FileResponse(str(idx))

    @app.get("/api/status")
    def api_status() -> Dict[str, Any]:
        return controller.get_status()

    @app.get("/api/compute_mode")
    def api_get_compute_mode() -> Dict[str, Any]:
        from ..compute_backend import get_compute_backend
        from ..power_tiers import list_tiers_for_cortex

        be = get_compute_backend()
        caps = be.capabilities().to_dict()
        jepa = getattr(controller.runtime.q9_branch, "signal_wave_jepa", None)
        c_stats = jepa.cache_stats() if (jepa is not None and hasattr(jepa, "cache_stats")) else {}
        e_spec = jepa.active_elastic_spec() if (jepa is not None and hasattr(jepa, "active_elastic_spec")) else {}
        tiers = e_spec.get("available_tiers") or list_tiers_for_cortex(
            int(getattr(jepa, "wave_dim", 1024) or 1024),
            int(getattr(jepa, "n_layers", 12) or 12),
            active_mode=be.active_tier,
        )
        return {
            "ok": True,
            "device_preference": be.device_preference,
            "active_device": be.device,
            "active_profile": be.profile,
            "active_tier": e_spec.get("effective_tier", be.active_tier),
            "requested_tier": e_spec.get("requested_tier", be.active_tier),
            "native_top_tier": e_spec.get("native_top_tier", "tier2_max"),
            "active_dim": e_spec.get("active_dim", 384),
            "active_layers": e_spec.get("active_layers", 6),
            "tiers": tiers,
            "capabilities": caps,
            "cache_stats": c_stats,
        }

    @app.post("/api/compute_mode")
    def api_set_compute_mode(payload: Dict[str, Any]) -> Dict[str, Any]:
        from ..compute_backend import get_compute_backend
        from ..power_tiers import list_tiers_for_cortex

        req_mode = str((payload or {}).get("mode") or "cpu").strip().lower()
        be = get_compute_backend()
        jepa = getattr(controller.runtime.q9_branch, "signal_wave_jepa", None)
        if req_mode in ("gpu", "cuda", "mps", "max_scale"):
            dev = be.set_device_preference("gpu")
            if jepa is not None and hasattr(jepa, "set_elastic_mode") and be.use_gpu():
                jepa.set_elastic_mode("max_scale")
            note_ko = (
                f"⚡ GPU 모드 활성화 완료 ({dev}, VRAM 영속 가속 엔진 대기)"
                if be.use_gpu()
                else "사용 가능한 CUDA/MPS GPU가 없어 안전한 CPU(Rust SIMD) 모드로 자동 유지합니다."
            )
        else:
            dev = be.set_device_preference("cpu")
            if jepa is not None:
                if hasattr(jepa, "set_elastic_mode"):
                    jepa.set_elastic_mode("standard")
                if hasattr(jepa, "clear_runtime_caches"):
                    jepa.clear_runtime_caches(release_gpu=True)
            note_ko = f"🖥️ CPU 기본 모드 전환 완료 ({dev}, 4GB 저사양 PC 최적화)"
        caps = be.capabilities().to_dict()
        c_stats = jepa.cache_stats() if (jepa is not None and hasattr(jepa, "cache_stats")) else {}
        e_spec = jepa.active_elastic_spec() if (jepa is not None and hasattr(jepa, "active_elastic_spec")) else {}
        tiers = e_spec.get("available_tiers") or list_tiers_for_cortex(
            int(getattr(jepa, "wave_dim", 1024) or 1024),
            int(getattr(jepa, "n_layers", 12) or 12),
            active_mode=be.active_tier,
        )
        return {
            "ok": True,
            "device_preference": be.device_preference,
            "active_device": dev,
            "gpu_active": be.use_gpu(),
            "active_tier": e_spec.get("effective_tier", be.active_tier),
            "native_top_tier": e_spec.get("native_top_tier", "tier2_max"),
            "active_dim": e_spec.get("active_dim", 384),
            "active_layers": e_spec.get("active_layers", 6),
            "tiers": tiers,
            "note_ko": note_ko,
            "capabilities": caps,
            "cache_stats": c_stats,
        }

    @app.get("/api/power_tier")
    def api_get_power_tier() -> Dict[str, Any]:
        return api_get_compute_mode()

    @app.post("/api/power_tier")
    def api_set_power_tier(payload: Dict[str, Any]) -> Dict[str, Any]:
        """Step 30: 5단계 마트료시카 체급·전력 모드(`1단계 일반 ~ 5단계 1.0B`) 즉시 전환 API."""
        from ..compute_backend import get_compute_backend
        from ..power_tiers import is_standard_tier, normalize_power_tier

        req_tier = normalize_power_tier((payload or {}).get("tier") or (payload or {}).get("mode") or "tier1_standard")
        be = get_compute_backend()
        q9 = controller.runtime.q9_branch
        jepa = getattr(q9, "signal_wave_jepa", None)
        q9.set_compute_profile(req_tier)
        if is_standard_tier(req_tier) and jepa is not None and hasattr(jepa, "clear_runtime_caches"):
            jepa.clear_runtime_caches(release_gpu=False)
        e_spec = jepa.active_elastic_spec() if (jepa is not None and hasattr(jepa, "active_elastic_spec")) else {}
        return {
            "ok": True,
            "requested_tier": req_tier,
            "active_tier": e_spec.get("effective_tier", req_tier),
            "effective_level": e_spec.get("effective_level", 1),
            "native_top_tier": e_spec.get("native_top_tier", "tier2_max"),
            "active_dim": e_spec.get("active_dim", 384),
            "active_layers": e_spec.get("active_layers", 6),
            "clamped": bool(e_spec.get("clamped", False)),
            "note_ko": e_spec.get("note_ko", f"{req_tier} 전환 완료"),
            "tiers": e_spec.get("available_tiers", []),
            "active_device": be.device,
            "gpu_active": be.use_gpu(),
        }

    @app.get("/api/avatars")
    def api_avatars() -> Dict[str, Any]:
        return controller.avatar_pack

    @app.get("/api/render_3d_ascii")
    def api_render_3d_ascii(yaw: float = Query(default=35.0, ge=-360.0, le=360.0)) -> Dict[str, Any]:
        art = render_coord_space_hires_ascii(
            controller.current_space,
            edges=controller.current_edges,
            width=58,
            height=21,
            yaw_deg=yaw,
        )
        return {"yaw": yaw, "ascii_3d": art}

    @app.post("/api/chat")
    def api_chat(req: ChatRequest) -> Dict[str, Any]:
        return controller.handle_chat(req)

    @app.post("/api/white_light/preset")
    def api_white_light_preset(payload: Dict[str, Any]) -> Dict[str, Any]:
        preset = str((payload or {}).get("preset") or "combo").strip().lower()
        cfg = controller.runtime.set_white_light_preset(preset)
        return {"ok": True, "preset": preset, "config": cfg, "stats": controller.runtime.white_light_bus.get_stats()}

    @app.post("/api/uwf/zoom")
    def api_uwf_zoom(payload: Dict[str, Any]) -> Dict[str, Any]:
        """Step 20: 단일 연속 파동장 `Ψ`를 거시 완만 곡선(레벨 0) → 입자 각진 계단파(레벨 K-1)로 줌인 관측한다 (`D139_clean`)."""
        text = str((payload or {}).get("text") or "만 18세 이상 시민은 공명 계수 210 기준 투표권을 가진다.").strip()
        jepa = controller.runtime.q9_branch.signal_wave_jepa
        if jepa is None or not hasattr(jepa, "get_unified_field_engine"):
            return {"ok": False, "error": "Wave-JEPA 피질이 로드되지 않았습니다."}
        ev_before = len(controller.runtime.agent.event_log)
        uwf = jepa.get_unified_field_engine()
        bundle = uwf.encode_field(text, jepa, max_tokens=48)
        cum_levels = uwf.lens_bank.cumulative_zoom_levels(bundle.scale_waves)
        K = len(bundle.scales)
        # 각 눈금별 Parseval 에너지 비중 + 줌 레벨별 파동 세기/위상 프로파일
        scale_energies = [float(np.sum(np.abs(bundle.scale_waves[k]) ** 2)) for k in range(K)]
        tot_e = max(1e-8, sum(scale_energies))
        energy_shares = [round(e / tot_e, 4) for e in scale_energies]
        zoom_profiles: List[Dict[str, Any]] = []
        for lv_i, lv_wave in enumerate(cum_levels):
            # 거시(s_{K-1})부터 입자(s_0)까지 누적 합성된 동일 파동장 Ψ의 실수 투영·진폭 곡선!
            amps = np.sqrt(np.sum(np.abs(lv_wave) ** 2, axis=-1) + 1e-10).astype(np.float32)
            # 첫 번째 주성분 방향(불변 기준 기준축) 사영으로 제타 계단형 파형 시각화
            ref_axis = lv_wave[0] / (np.linalg.norm(lv_wave[0]) + 1e-8)
            signed_curve = np.real(lv_wave @ np.conj(ref_axis)).astype(np.float32)
            max_abs = float(np.max(np.abs(signed_curve))) + 1e-6
            norm_curve = [round(float(v / max_abs), 4) for v in signed_curve]
            s_cur = float(bundle.scales[K - 1 - lv_i])
            zone = "거시(문단)" if s_cur >= 16 else ("분자(명제)" if s_cur >= 6 else ("원자(절·구)" if s_cur >= 2 else "입자(단어·수치)"))
            zoom_profiles.append({
                "level": lv_i,
                "scale_s": s_cur,
                "zone_ko": zone,
                "curve": norm_curve,
                "amps": [round(float(a), 4) for a in amps],
            })
        assert len(controller.runtime.agent.event_log) == ev_before
        return {
            "ok": True,
            "d139_clean": True,
            "text": text,
            "n_scales": K,
            "scales": list(bundle.scales),
            "tokens": bundle.tokens,
            "roles": bundle.roles,
            "energy_shares": energy_shares,
            "zoom_profiles": zoom_profiles,
        }

    @app.post("/api/ox_feedback")
    def api_ox_feedback(req: OxFeedbackRequest) -> Dict[str, Any]:
        return controller.handle_ox_feedback(req.feedback)

    @app.post("/api/teach_human")
    def api_teach_human(req: TeachHumanRequest) -> Dict[str, Any]:
        return controller.handle_teach_human(req)

    @app.post("/api/wiki_lookup")
    def api_wiki_lookup(req: WikiLookupRequest) -> Dict[str, Any]:
        card = fetch_wikipedia_summary_live(req.query, lang=req.lang)
        if not card:
            return {"ok": False, "error": f"공식 Wikipedia({req.lang})에서 ‘{req.query}’ 문서를 찾지 못했습니다."}
        learned = False
        if req.learn:
            controller.runtime.observe(
                op="fact",
                scope=req.scope,
                ent_a=card["title"],
                ent_b_or_loc=card["short_value"],
                source_side="external",
                relation="definition",
                salience=1.15,
                trust_level="verified",
                provenance=card["citation"],
            )
            learned = True
            rev_out, rev_banner = controller._auto_revisit_notebook(
                learned_text=f"{card['title']} {card['short_value']}",
                learned_entities=[card["title"], req.query],
                trigger="auto_after_wiki",
            )
            axis, pose = controller._choose_pose_and_axis("eureka" if rev_banner else "wiki_lookup")
            controller._append_replay(
                role="dami",
                kind="wiki_learn",
                text=f"[Wikipedia CC-BY-SA 학습] {card['title']}: {card['short_value']}{rev_banner}",
                pose=pose,
                axis=axis,
            )
            return {"ok": True, "card": card, "learned": learned, "auto_revisit": rev_out, "revisit_banner": rev_banner, "exam": controller.exam_mgr.get_state(), "status": controller.get_status()}
        return {"ok": True, "card": card, "learned": learned, "status": controller.get_status()}

    @app.post("/api/gemini_human_ref")
    def api_gemini_human_ref(req: GeminiHumanRefRequest) -> Dict[str, Any]:
        # 과학적 순수성(아인슈타인 테스트) 엄수: 절대 .helixmem에 기록하지 않음! 사람 참고 전용!
        return ask_gemini_for_human_reference(question=req.question, api_key=req.api_key, model=req.model)

    @app.post("/api/analyze_graph")
    def api_analyze_graph(req: GraphAnalyzeRequest) -> Dict[str, Any]:
        return controller.handle_analyze_graph(req)

    @app.post("/api/quarantine/{qid}/approve")
    def api_quarantine_approve(qid: str) -> Dict[str, Any]:
        try:
            out = controller.runtime.approve_quarantine(qid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        axis, pose = controller._choose_pose_and_axis("eureka")
        controller._append_replay(role="dami", kind="quarantine_approve", text=out["korean_message"], pose=pose, axis=axis)
        return {"ok": True, "result": out["item"], "reply": out["korean_message"], "axis": axis, "pose": pose, "status": controller.get_status()}

    @app.post("/api/quarantine/{qid}/reject")
    def api_quarantine_reject(qid: str) -> Dict[str, Any]:
        try:
            out = controller.runtime.reject_quarantine(qid)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        axis, pose = controller._choose_pose_and_axis("idle")
        controller._append_replay(role="dami", kind="quarantine_reject", text=out["korean_message"], pose=pose, axis=axis)
        return {"ok": True, "result": out["item"], "reply": out["korean_message"], "axis": axis, "pose": pose, "status": controller.get_status()}

    @app.post("/api/sleep")
    def api_sleep(req: SleepRequest) -> Dict[str, Any]:
        report = controller.runtime.run_selective_sleep(
            drift_thresh=req.drift_thresh,
            max_sleep_frac=req.max_sleep_frac,
        )
        axis, pose = controller._choose_pose_and_axis("sleeping")
        saved_pct = round(float(report.get("compute_saved_ratio", 0.0)) * 100.0, 1)
        reply = (
            f"[도플러 선택 수면 완료 #{report['cycle']}] 상태={report['status']}, "
            f"선택 버킷={report['num_selected']}/{report['total_buckets']} (연산 절감 {saved_pct}%), "
            f"파일럿 SNR {report['before_target_pilot_snr']:.3f} → {report['after_target_pilot_snr']:.3f} ({report['elapsed_ms']}ms)"
        )
        controller._append_replay(role="dami", kind="doppler_sleep", text=reply, pose=pose, axis=axis)
        return {
            "ok": True,
            "report": report,
            "reply": reply,
            "speech_text": f"도플러 선택 수면으로 급변 기억만 정리했어요. 연산량의 {saved_pct}퍼센트를 절감했습니다.",
            "axis": axis,
            "pose": pose,
            "status": controller.get_status(),
        }

    @app.post("/api/autoscale")
    def api_autoscale(req: AutoScaleRequest) -> Dict[str, Any]:
        if req.max_wave_dim is not None:
            controller.runtime.budget.max_wave_dim = int(req.max_wave_dim)
        res = controller.runtime.check_and_auto_scale(allow_auto_execute=req.execute)
        return {"ok": True, "result": res, "status": controller.get_status()}

    @app.get("/api/chronobreak")
    def api_chronobreak(
        t: int = Query(..., ge=0),
        scope: str = Query(default="현실"),
        entity: str = Query(default="다미"),
        relation: str = Query(default="definition"),
    ) -> Dict[str, Any]:
        max_t = int(controller.runtime.agent.tick)
        clamped_t = min(max(0, int(t)), max_t)
        resp = controller.runtime.agent.answer_query(
            scope=scope,
            entity=entity,
            relation=relation,
            at_time=clamped_t,
            allow_cross_scope_hint=False,
        )
        return {
            "requested_t": t,
            "clamped_t": clamped_t,
            "max_tick": max_t,
            "scope": scope,
            "entity": entity,
            "relation": relation,
            "status": resp.status,
            "answer": resp.answer,
            "korean_reply": resp.korean_reply,
            "cfar_scr": round(float(resp.cfar_scr), 3),
        }

    @app.post("/api/axis")
    def api_axis(req: AxisSwitchRequest) -> Dict[str, Any]:
        if req.axis in ("auto", "human", "ai_book"):
            controller.axis_mode = req.axis
        if req.pose and req.pose in controller.avatar_pack.get("poses", {}):
            controller.current_pose = req.pose
            controller.current_axis = controller.avatar_pack["poses"][req.pose]["axis"]
        else:
            controller._choose_pose_and_axis("idle", requested_axis=controller.axis_mode)
        # 좌측 사고 디오라마의 '나' 아바타도 현재 축(인간/AI 책)·포즈에 맞춰 즉시 동기화!
        if controller.current_scene and controller.current_space is not None:
            dio = render_semantic_ascii_diorama(
                space=controller.current_space,
                source_text=str(controller.current_scene.get("source_text", "")),
                axis=controller.current_axis,
                pose=controller.current_pose,
                width=100,
                height=38,
                n_frames=6,
            )
            controller.current_scene["ascii_diorama_frames"] = dio["frames"]
            controller.current_scene["diorama_meta"] = {
                "action_id": dio["action_id"],
                "action_ko": dio["action_ko"],
                "axis": dio["axis"],
                "dami_gesture": dio["dami_gesture"],
                "objects": dio["objects"],
            }
        return {
            "ok": True,
            "axis_mode": controller.axis_mode,
            "current_axis": controller.current_axis,
            "current_pose": controller.current_pose,
            "scene": controller.current_scene,
        }

    @app.post("/api/tts")
    async def api_tts(req: TtsRequest) -> Dict[str, Any]:
        return await synthesize_speech_mp3_b64(
            text=req.text,
            axis=req.axis,
            rate=req.rate,
            pitch=req.pitch,
            pose=req.pose or controller.current_pose,
            lineage=req.lineage,
        )

    @app.get("/api/exam/state")
    def api_exam_state() -> Dict[str, Any]:
        return controller.exam_mgr.get_state()

    @app.post("/api/exam/start")
    def api_exam_start(req: ExamStartRequest) -> Dict[str, Any]:
        try:
            st = controller.exam_mgr.start_exam(
                req.set_id,
                subject_filter=req.subject_filter,
                batch_limit=req.batch_limit,
                only_unattempted=req.only_unattempted,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        axis, pose = controller._choose_pose_and_axis("reading")
        return {"ok": True, "exam": st, "axis": axis, "pose": pose, "status": controller.get_status()}

    @app.post("/api/exam/refresh_official_packs")
    def api_exam_refresh_official() -> Dict[str, Any]:
        res = controller.exam_mgr.reload_official_packs(fetch_if_missing=True)
        return {"ok": res["ok"], "pack_info": res, "exam": controller.exam_mgr.get_state(), "status": controller.get_status()}

    @app.post("/api/exam/reset_progress")
    def api_exam_reset_progress(req: ExamStartRequest) -> Dict[str, Any]:
        try:
            st = controller.exam_mgr.reset_set_progress(req.set_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return {"ok": True, "exam": st, "status": controller.get_status()}

    @app.post("/api/exam/step")
    def api_exam_step() -> Dict[str, Any]:
        try:
            step = controller.exam_mgr.step_next(controller.runtime)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        rec = step.get("record")
        if rec:
            q_enc = controller.runtime.encoder.encode_text(rec["question"], default_scope="현실")
            controller.current_space = q_enc.coord_space
            controller.current_edges = list(q_enc.coord_edges)
            controller.current_scene = _encoding_to_scene(q_enc, title=f"시험 도전 [{rec['qid']}] {rec['subject']}")
            verdict = rec["verdict"]
            axis, pose = controller._choose_pose_and_axis("eureka" if verdict == "O" else "thinking")
            ans_txt = (
                f"{('[선지 ' + str(rec['choice_key']) + '] ') if rec.get('choice_key') else ''}{rec.get('answer')}"
                if rec["status"] == "ANSWER"
                else "정직 기권 (근거 부족)"
            )
            reply = (
                f"[시험 {rec['qid']} · {rec['subject']}] {rec['question']}\n"
                f"• 다미 응답: {ans_txt}\n"
                f"• 채점 판정: {verdict} (전략: {rec.get('winning_strategy') or '정직 기권'})"
                + (" · 질문 공책에 등록됨" if rec.get("added_to_inbox") else "")
            )
            speech = (
                f"{rec['qid']}번 문제, 정답을 확인했습니다."
                if verdict == "O"
                else f"{rec['qid']}번 문제는 아직 근거가 부족해 질문 공책에 적어 두었습니다."
            )
            completion_report: Optional[str] = None
            completion_speech: Optional[str] = None
            if step["finished"]:
                completion_report, completion_speech = controller._build_exam_completion_report(step["session"])
                controller._append_replay(role="dami", kind="exam_complete", text=completion_report, pose="human_eureka", axis="human")
            controller._append_replay(role="dami", kind="exam_step", text=reply, pose=pose, axis=axis)
            return {
                "ok": True,
                "finished": step["finished"],
                "record": rec,
                "reply": reply,
                "speech_text": completion_speech if step["finished"] else speech,
                "completion_report": completion_report,
                "axis": axis,
                "pose": pose,
                "scene": controller.current_scene,
                "thinking_tree": controller.runtime.q9_branch.last_tree_snapshot,
                "exam": step["session"],
                "status": controller.get_status(),
            }
        comp_rep, comp_sp = controller._build_exam_completion_report(step["session"])
        return {"ok": True, "finished": True, "completion_report": comp_rep, "speech_text": comp_sp, "exam": step["session"], "status": controller.get_status()}

    @app.post("/api/exam/inbox/{inbox_id}/resolve")
    def api_exam_inbox_resolve(inbox_id: str) -> Dict[str, Any]:
        try:
            item = controller.exam_mgr.resolve_inbox(inbox_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return {"ok": True, "item": item, "exam": controller.exam_mgr.get_state(), "status": controller.get_status()}

    @app.post("/api/exam/inbox/{inbox_id}/retry")
    def api_exam_inbox_retry(inbox_id: str) -> Dict[str, Any]:
        try:
            res = controller.exam_mgr.retry_inbox_item(controller.runtime, inbox_id, trigger="manual_reask")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        it = res["item"]
        solved = bool(res["solved_now"])
        ready_ox = bool(res["ready_for_user_ox"])
        axis, pose = controller._choose_pose_and_axis("eureka" if (solved or ready_ox) else "thinking")
        ans_preview = str(it.get("dami_attempt") or "근거 부족 기권")
        ck_pref = f"[선지 {it['dami_choice_key']}] " if it.get("dami_choice_key") else ""
        if solved:
            reply = f"[공책 재도전 돌파! · {inbox_id}] 새로 쌓인 지식으로 스스로 정답을 풀어냈습니다!\n• 새 답안: {ck_pref}{ans_preview}"
            speech = "과거에 못 풀었던 문제를 이제 스스로 해결했습니다."
        elif ready_ox:
            reply = f"[공책 재도전 답안 발견 · {inbox_id}] 이제 답을 찾을 수 있을 것 같습니다!\n• 새 답안: {ck_pref}{ans_preview}\n맞는지 공책에서 O 또는 X로 확인해 주세요."
            speech = f"다시 생각해 보니 답을 찾았습니다. {ck_pref}{ans_preview}"
        else:
            diag = it.get("self_diagnosis") or {}
            reply = (
                f"[공책 재도전 · 아직 막힘 · {inbox_id}]\n"
                f"• 갱신된 막힘 분석: {diag.get('exact_bottleneck_ko', '')}\n"
                f"• 필요한 지식·방법: {diag.get('needed_knowledge_and_method_ko', '')}\n"
                f"• 힌트 요청: {diag.get('socratic_question_for_tutor_ko', '')}"
            )
            speech = "아직 부족한 원리가 남아 있습니다. 힌트를 주시면 다시 풀어 보겠습니다."
        controller._append_replay(role="dami", kind="inbox_retry", text=reply, pose=pose, axis=axis)
        return {
            "ok": True,
            "retry": res,
            "reply": reply,
            "speech_text": speech,
            "axis": axis,
            "pose": pose,
            "thinking_tree": controller.runtime.q9_branch.last_tree_snapshot,
            "exam": controller.exam_mgr.get_state(),
            "status": controller.get_status(),
        }

    @app.post("/api/exam/inbox/revisit_all")
    def api_exam_inbox_revisit_all() -> Dict[str, Any]:
        rev = controller.exam_mgr.revisit_open_questions(
            controller.runtime,
            only_relevant=False,
            trigger="manual_revisit_all",
        )
        n_sol = len(rev["newly_solved"])
        n_ox = len(rev["ready_for_ox"])
        n_open = len(rev["still_open"])
        axis, pose = controller._choose_pose_and_axis("eureka" if (n_sol + n_ox) > 0 else "thinking")
        lines = [f"[미해결 공책 전체 재도전 완료] 총 {rev['checked']}건 점검 → 자력 돌파 {n_sol}건 · O/X 확인 대기 {n_ox}건 · 추가 탐구 필요 {n_open}건"]
        for s in rev["newly_solved"]:
            it = s["item"]
            lines.append(f"• ✓ [{it['inbox_id']}] {it['entity']} — 자력 정답 돌파!")
        for r in rev["ready_for_ox"]:
            it = r["item"]
            lines.append(f"• 💡 [{it['inbox_id']}] {it['entity']} → {str(it.get('dami_attempt') or '')[:55]}")
        reply = "\n".join(lines)
        speech = (
            f"공책의 미해결 문제 {rev['checked']}건을 다시 점검해 {n_sol + n_ox}건의 새 해답을 찾았습니다."
            if (n_sol + n_ox) > 0
            else f"공책 {rev['checked']}건을 다시 확인했지만 아직 필요한 원리가 더 남아 있습니다."
        )
        controller._append_replay(role="dami", kind="inbox_revisit_all", text=reply, pose=pose, axis=axis)
        return {
            "ok": True,
            "revisit": rev,
            "reply": reply,
            "speech_text": speech,
            "axis": axis,
            "pose": pose,
            "exam": controller.exam_mgr.get_state(),
            "status": controller.get_status(),
        }

    @app.post("/api/exam/inbox/{inbox_id}/hint")
    def api_exam_inbox_hint(inbox_id: str, req: HintCoachRequest) -> Dict[str, Any]:
        try:
            out = controller.exam_mgr.coach_inbox_with_hint(
                controller.runtime,
                inbox_id=inbox_id,
                hint_text=req.hint_text,
                scope=req.scope,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        ret = out["retry"]
        it = ret["item"]
        solved = bool(ret["solved_now"])
        ready_ox = bool(ret["ready_for_user_ox"])
        ripple = out["ripple_revisit"]
        axis, pose = controller._choose_pose_and_axis("eureka" if (solved or ready_ox) else "thinking")
        ck_pref = f"[선지 {it['dami_choice_key']}] " if it.get("dami_choice_key") else ""
        if solved:
            reply = (
                f"[소크라테스 힌트 → 자력 돌파! · {inbox_id}]\n"
                f"• 주신 힌트 원리 {out['hint_committed_0bp']}건을 0-BP로 익힌 뒤 스스로 정답을 찾았습니다!\n"
                f"• 도출 답안: {ck_pref}{it.get('dami_attempt')}"
            )
            speech = "힌트를 바탕으로 스스로 문제를 풀어냈습니다."
        elif ready_ox:
            reply = (
                f"[소크라테스 힌트 → 새 답안 도출 · {inbox_id}]\n"
                f"• 주신 힌트 원리를 적용해 다시 풀어 보았습니다: {ck_pref}{it.get('dami_attempt')}\n"
                f"• 이 답이 맞는지 공책에서 [O 맞음] 또는 [X 아직 틀림]으로 알려 주세요!"
            )
            speech = f"주신 힌트로 다시 생각해 보았습니다. {ck_pref}{it.get('dami_attempt')}"
        else:
            diag = it.get("self_diagnosis") or {}
            reply = (
                f"[소크라테스 힌트 반영 · 추가 고민 중 · {inbox_id}]\n"
                f"• 힌트 {out['hint_committed_0bp']}건은 기억했지만 아직 완전히 풀리지 않아 원인을 다시 정리했습니다.\n"
                f"• 남은 막힘: {diag.get('exact_bottleneck_ko', '')}\n"
                f"• 다음 질문: {diag.get('socratic_question_for_tutor_ko', '')}"
            )
            speech = "힌트를 기억했지만 아직 한 가지 고리가 더 필요합니다."
        ripple_hits = len(ripple.get("newly_solved", [])) + len(ripple.get("ready_for_ox", []))
        if ripple_hits > 0:
            reply += f"\n✨ 보너스 파급 효과: 방금 힌트가 공책의 다른 미해결 문제 {ripple_hits}건에도 연결되었습니다!"
        controller._append_replay(role="dami", kind="socratic_hint", text=reply, pose=pose, axis=axis)
        return {
            "ok": True,
            "result": out,
            "reply": reply,
            "speech_text": speech,
            "axis": axis,
            "pose": pose,
            "thinking_tree": controller.runtime.q9_branch.last_tree_snapshot,
            "exam": out["exam"],
            "status": controller.get_status(),
        }

    @app.post("/api/exam/inbox/{inbox_id}/ox")
    def api_exam_inbox_ox(inbox_id: str, req: OxFeedbackRequest) -> Dict[str, Any]:
        try:
            out = controller.exam_mgr.mark_revisit_ox(controller.runtime, inbox_id, req.feedback)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        fb = out["feedback"]
        axis, pose = controller._choose_pose_and_axis("eureka" if fb == "O" else "thinking")
        reply = (
            f"[공책 {inbox_id} · O 확정] 자력으로 해결한 경험을 방법 공책에 기록하고 완료 처리했습니다."
            if fb == "O"
            else f"[공책 {inbox_id} · X 재진단] 아직 빗나간 부분을 다시 분석해 질문 공책에 갱신했습니다."
        )
        return {
            "ok": True,
            "result": out,
            "reply": reply,
            "axis": axis,
            "pose": pose,
            "exam": out["exam"],
            "status": controller.get_status(),
        }

    @app.post("/api/save_brain")
    def api_save_brain() -> Dict[str, Any]:
        if controller.public_demo_mode:
            raise HTTPException(status_code=403, detail="공개 웹 데모 모드에서는 로컬 디스크 저장이 비활성화되어 있습니다.")
        res = controller.save_persistent_state()
        return {"ok": True, **res, "status": controller.get_status()}

    @app.post("/api/git_pull_code")
    def api_git_pull_code() -> Dict[str, Any]:
        """GitHub 원격 저장소에서 최신 다미 엔진 코드를 안전하게(--ff-only) 가져온다 (기억 파일 .helixmem은 무영향)."""
        if controller.public_demo_mode:
            raise HTTPException(status_code=403, detail="공개 웹 데모 모드에서는 코드 업데이트 명령이 비활성화되어 있습니다.")
        repo_root = Path(__file__).resolve().parents[3]
        try:
            proc = subprocess.run(
                ["git", "pull", "--ff-only", "origin", "main"],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                timeout=25,
            )
            msg = (proc.stdout or proc.stderr or "").strip()
            return {"ok": proc.returncode == 0, "output": msg}
        except Exception as exc:
            return {"ok": False, "output": str(exc)}

    @app.post("/api/shutdown")
    def api_shutdown() -> Dict[str, Any]:
        if controller.public_demo_mode:
            raise HTTPException(status_code=403, detail="공개 웹 데모 모드에서는 서버 종료가 비활성화되어 있습니다.")
        controller.runtime.autonomous_scheduler.stop_background(reason="shutdown")
        res = controller.save_persistent_state()

        def _exit_soon() -> None:
            time.sleep(0.55)
            os._exit(0)

        threading.Thread(target=_exit_soon, daemon=True).start()
        return {"ok": True, "message": "두뇌와 질문 공책을 저장하고 다미 스튜디오 서버를 안전하게 종료합니다.", **res}

    @app.get("/api/sensory/status")
    def api_sensory_status() -> Dict[str, Any]:
        return {"ok": True, "sensory": controller.runtime.sensory_cortex.get_status()}

    @app.post("/api/sensory/perceive")
    def api_sensory_perceive(req: SensoryPerceiveRequest) -> Dict[str, Any]:
        """Step 5.8 카메라(시각)·마이크(청각)·접촉센서(촉각) 실시간 지각 및 선택적 0-BP 교차감각 학습."""
        import numpy as _np
        from ..sensory import TactileReading

        img_bytes: Optional[bytes] = None
        if req.image_b64:
            b64_raw = req.image_b64.split(",", 1)[-1]
            img_bytes = base64.b64decode(b64_raw)
        aud_arr = _np.asarray(req.audio_pcm, dtype=_np.float32) if req.audio_pcm else None
        tac_obj: Optional[TactileReading] = None
        if req.tactile_grid is not None:
            fxyz = tuple(float(v) for v in (req.force_xyz or [0.0, 0.0, 0.0])[:3])
            if len(fxyz) < 3:
                fxyz = (0.0, 0.0, 0.0)
            tac_obj = TactileReading(
                pressure_grid=_np.asarray(req.tactile_grid, dtype=_np.float32),
                force_xyz=fxyz,
                temperature_c=float(req.temperature_c),
                indentation_mm=float(req.indentation_mm),
            )

        cortex = controller.runtime.sensory_cortex
        learned_info: Optional[Dict[str, Any]] = None
        if req.learn_concept.strip():
            learned_info = cortex.learn_sensory_episode(
                concept=req.learn_concept.strip(),
                image=img_bytes,
                audio=aud_arr,
                sample_rate=int(req.sample_rate),
                tactile=tac_obj,
                description_ko=req.description_ko.strip(),
                source_tag="DAMI_STUDIO_SENSORY_LIVE",
                commit_to_brain=True,
            )
            mp = learned_info["percept"]
        else:
            mp = cortex.perceive(
                image=img_bytes,
                audio=aud_arr,
                sample_rate=int(req.sample_rate),
                tactile=tac_obj,
                recognize=True,
            )

        # 좌측 사고 패널을 다중 감각 20×20×20 좌표계 + 실시간 ASCII 망막/오선지/촉각 지도로 갱신!
        controller.current_space = mp.coord_space
        controller.current_edges = []
        controller.current_scene = _serialize_coord_scene(
            space=mp.coord_space,
            edges=[],
            title=f"Step 5.8 다중 감각 피질 ({mp.recognized_concept or req.learn_concept or '실시간 지각'})",
            source_text=mp.summary_ko,
            axis=controller.current_axis,
            pose=controller.current_pose,
        )
        if mp.combined_ascii_panel:
            controller.current_scene["ascii_3d"] = mp.combined_ascii_panel
            controller.current_scene["ascii_diorama_frames"] = [mp.combined_ascii_panel] + list(
                controller.current_scene.get("ascii_diorama_frames") or []
            )[:5]
        controller._attach_world_model_4frames(
            input_text=mp.summary_ko or req.learn_concept or "실시간 다중 감각 입력",
            mode_hint="SENSORY",
            ascii_sim_body=mp.combined_ascii_panel or "",
            verify_lines=[
                f"• 감각 융합 가중치: {mp.modality_weights}",
                f"• 교차-감각 인식: {mp.recognized_concept or '신규'} (점수 {float(mp.recognition_score):.2f})",
            ],
            verdict_line=f"감각 학습 완료: {req.learn_concept}" if learned_info else f"감각 지각 완료: {mp.recognized_concept or 'D139 무오염'}",
            source_tag="MULTIMODAL_SENSORY_CORTEX",
            confidence=float(mp.recognition_score or 0.9),
        )

        return {
            "ok": True,
            "learned": bool(learned_info is not None),
            "bound_modalities": learned_info["bound_modalities"] if learned_info else [],
            "modality_weights": mp.modality_weights,
            "spatial_congruence": mp.spatial_congruence,
            "recognized_concept": mp.recognized_concept,
            "recognition_score": round(float(mp.recognition_score), 4),
            "cross_modal_recall_ko": mp.cross_modal_recall_ko,
            "safety_alerts_ko": mp.safety_alerts_ko,
            "summary_ko": mp.summary_ko,
            "scene": controller.current_scene,
            "status": controller.get_status(),
        }

    @app.post("/api/sensory/study_youtube")
    def api_sensory_study_youtube(req: YouTubeStudyRequest) -> Dict[str, Any]:
        """Step 5.8 유튜브 공개 URL 자율 감각·개념 학습 엔드포인트."""
        if controller.public_demo_mode:
            raise HTTPException(status_code=403, detail="공개 웹 데모 모드에서는 외부 URL 크롤링이 비활성화되어 있습니다.")
        out = controller.runtime.sensory_cortex.study_youtube_url(
            url=req.url,
            concept_override=req.concept_override,
            extra_caption=req.extra_caption,
            allow_network=req.allow_network,
        )
        last_mp = out.pop("last_percept", None)
        if last_mp is not None and getattr(last_mp, "combined_ascii_panel", ""):
            controller.current_space = last_mp.coord_space
            controller.current_scene = _serialize_coord_scene(
                space=last_mp.coord_space,
                edges=[],
                title=f"유튜브 자율 감각 학습: {out.get('stream_title', '')}",
                source_text=last_mp.summary_ko,
                axis=controller.current_axis,
                pose=controller.current_pose,
            )
            controller.current_scene["ascii_3d"] = last_mp.combined_ascii_panel
        return {"ok": bool(out.get("ok", False)), "result": out, "scene": controller.current_scene, "status": controller.get_status()}

    @app.post("/api/dream_play/run")
    def api_dream_play_run(commit_verified_laws: bool = True) -> Dict[str, Any]:
        """Step 5.9B 내면 좌표계 가상실험실 & 자가 대국 실행 (검증기 Ratchet 통과 법칙만 0-BP 승격)."""
        res = controller.runtime.dream_play_lab.run_full_dream_session(commit_verified_laws=commit_verified_laws)
        return {"ok": True, "dream_play": res, "status": controller.get_status()}

    # ------------------------------------------------------------------
    # Step 6B: 통합 자율학습(내면 자가놀이 + 유튜브 + 호기심/지루함 자발 제안) API
    # ------------------------------------------------------------------
    @app.get("/api/autonomous/status")
    def api_autonomous_status() -> Dict[str, Any]:
        sched = controller.runtime.autonomous_scheduler
        sched.tick_idle_drive()
        notices = sched.drain_chat_notices()
        return {
            "ok": True,
            "autonomous_study": sched.get_status(),
            "notices": notices,
            "two_tier_encyclopedia": controller.runtime.get_two_tier_encyclopedia_status(),
        }

    @app.post("/api/autonomous/start")
    def api_autonomous_start(req: AutonomousStartRequest) -> Dict[str, Any]:
        if controller.public_demo_mode:
            raise HTTPException(status_code=403, detail="공개 웹 데모 모드에서는 백그라운드 자율학습 스레드가 비활성화되어 있습니다.")
        sched = controller.runtime.autonomous_scheduler
        if req.youtube_url:
            sched.enqueue_youtube_url(req.youtube_url)
        if req.background:
            cyc = sched.run_single_cycle(
                mode=req.mode,
                commit_verified_laws=req.commit_verified_laws,
                youtube_url=req.youtube_url,
                allow_network=req.allow_network,
            )
            last_mp = cyc.pop("youtube_last_percept", None)
            if last_mp is not None and getattr(last_mp, "combined_ascii_panel", ""):
                controller.current_space = last_mp.coord_space
                controller.current_scene["ascii_3d"] = last_mp.combined_ascii_panel
            start_out = sched.start_background(
                mode=req.mode,
                max_cycles=req.max_cycles,
                commit_verified_laws=req.commit_verified_laws,
            )
            return {"ok": True, "cycle": cyc, "background": start_out, "autonomous_study": sched.get_status(), "scene": controller.current_scene, "status": controller.get_status()}
        cyc = sched.run_single_cycle(
            mode=req.mode,
            commit_verified_laws=req.commit_verified_laws,
            youtube_url=req.youtube_url,
            allow_network=req.allow_network,
        )
        last_mp = cyc.pop("youtube_last_percept", None)
        if last_mp is not None and getattr(last_mp, "combined_ascii_panel", ""):
            controller.current_space = last_mp.coord_space
            controller.current_scene["ascii_3d"] = last_mp.combined_ascii_panel
        return {"ok": True, "cycle": cyc, "autonomous_study": sched.get_status(), "scene": controller.current_scene, "status": controller.get_status()}

    @app.post("/api/autonomous/stop")
    def api_autonomous_stop() -> Dict[str, Any]:
        out = controller.runtime.autonomous_scheduler.stop_background(reason="ui_button")
        return {"ok": True, "result": out, "autonomous_study": out["status"], "status": controller.get_status()}

    @app.post("/api/autonomous/respond_proposal")
    def api_autonomous_respond_proposal(req: AutonomousProposalResponse) -> Dict[str, Any]:
        sched = controller.runtime.autonomous_scheduler
        if req.accept:
            out = sched.start_background(mode=req.mode, max_cycles=0, commit_verified_laws=True)
            return {"ok": True, "accepted": True, "autonomous_study": out["status"], "status": controller.get_status()}
        out = sched.decline_proposal()
        return {"ok": True, "accepted": False, "autonomous_study": out["status"], "status": controller.get_status()}

    @app.post("/api/autonomous/queue_youtube")
    def api_autonomous_queue_youtube(req: YouTubeStudyRequest) -> Dict[str, Any]:
        if controller.public_demo_mode:
            raise HTTPException(status_code=403, detail="공개 웹 데모 모드에서는 외부 URL 예약이 비활성화되어 있습니다.")
        q_out = controller.runtime.autonomous_scheduler.enqueue_youtube_url(req.url)
        return {"ok": bool(q_out.get("ok")), "queue": q_out, "autonomous_study": controller.runtime.autonomous_scheduler.get_status()}

    @app.post("/api/autonomous/simulate_idle")
    def api_autonomous_simulate_idle(req: AutonomousIdleSimRequest) -> Dict[str, Any]:
        sched = controller.runtime.autonomous_scheduler
        sched.last_user_activity_ts = time.time() - float(req.idle_seconds)
        sched.proposal_dismissed_until_ts = 0.0
        notice = sched.tick_idle_drive(force_propose=req.force_propose)
        notices = sched.drain_chat_notices()
        return {"ok": True, "proposed": notice is not None, "notices": notices, "autonomous_study": sched.get_status()}

    # ------------------------------------------------------------------
    # Step 6A: 2계층 백과사전 (Tier-1 Lean 앵커 vs Tier-2 대량 보관소) API
    # ------------------------------------------------------------------
    @app.get("/api/anchors/status")
    def api_anchors_status() -> Dict[str, Any]:
        return {"ok": True, "two_tier_encyclopedia": controller.runtime.get_two_tier_encyclopedia_status()}

    @app.post("/api/anchors/audit_heal")
    def api_anchors_audit_heal(req: AnchorAuditRequest) -> Dict[str, Any]:
        rep = controller.runtime.audit_and_heal_canonical_anchors(
            auto_heal=req.auto_heal,
            seed_missing=req.seed_missing,
        )
        return {
            "ok": True,
            "audit": rep,
            "two_tier_encyclopedia": controller.runtime.get_two_tier_encyclopedia_status(),
            "status": controller.get_status(),
        }

    # ------------------------------------------------------------------
    # Step 11: 범용 4계층 좌표계 월드모델(L0→L3) & 5계층 규칙 오버레이 API
    # ------------------------------------------------------------------
    @app.get("/api/rules/state")
    def api_rules_state() -> Dict[str, Any]:
        return {
            "ok": True,
            "rule_overlay_stack": controller.runtime.rule_stack.get_status(),
            "world_model_4frames": controller.last_world_model_4frames,
        }

    @app.post("/api/rules/context")
    def api_rules_context(req: RuleContextRequest) -> Dict[str, Any]:
        rs = controller.runtime.rule_stack
        if req.space is not None:
            rs.enter_space(req.space)
        if req.protocol_id is not None:
            rs.swap_task_protocol(req.protocol_id)
        dec = rs.compose(
            input_text=f"공간={rs.active_space} 프로토콜={rs.active_protocol_id}",
            explicit_space=rs.active_space,
            explicit_protocol=rs.active_protocol_id,
            force_attempt=req.force_attempt,
        )
        controller._attach_world_model_4frames(
            input_text=dec.summary_ko,
            mode_hint="READY",
            verdict_line=dec.summary_ko,
            source_tag="RULE_OVERLAY_CONTEXT",
            confidence=0.95,
        )
        return {
            "ok": True,
            "decision": dec.to_dict(),
            "rule_overlay_stack": rs.get_status(),
            "scene": controller.current_scene,
            "status": controller.get_status(),
        }

    @app.post("/api/rules/learn_experience")
    def api_rules_learn_experience(req: RuleExperienceLearnRequest) -> Dict[str, Any]:
        out = controller.runtime.learn_experience_with_rules(
            experience_text=req.experience_text,
            content_text=req.content_text,
            space_hint=req.space_hint,
            source_label=req.source_label,
            commit_to_brain=req.commit_to_brain,
        )
        controller._attach_world_model_4frames(
            input_text=req.experience_text,
            mode_hint="LEARN",
            verdict_line=f"이중 층위 학습 완료: 내용 +{out['content_atoms_committed']}원자 · 규칙 +{out['rules_learned_count']}건",
            source_tag="DUAL_TRACK_META_RULE_LEARNER",
            confidence=0.92,
        )
        return {
            "ok": True,
            "result": out,
            "rule_overlay_stack": controller.runtime.rule_stack.get_status(),
            "scene": controller.current_scene,
            "status": controller.get_status(),
        }

    @app.post("/api/rules/arbitrate")
    def api_rules_arbitrate(req: RuleArbitrateRequest) -> Dict[str, Any]:
        from ..agent.rule_overlay_engine import RuleOverlay, RuleStratum

        rs = controller.runtime.rule_stack
        sc = str(req.scenario or "impulse_vs_ethics").strip()
        if sc == "library_vs_safety":
            extra = [
                RuleOverlay(
                    rule_id="S3_LIVE_EMERGENCY_SAFETY",
                    name="긴급 안전 경고 의무",
                    stratum=RuleStratum.TASK_PROTOCOL,
                    category="law",
                    when_added="auto_inferred",
                    lifecycle="EPHEMERAL_SANDBOX",
                    policy_slots={"volume_mode": "alert_loud", "emergency_safety": True},
                    base_priority=0.90,
                )
            ]
            dec = rs.compose(input_text="도서관 화재 위험 알림", explicit_space=req.space or "도서관", extra_overlays=extra, urgency=req.urgency)
        elif sc == "honesty_vs_exam_force":
            dec = rs.compose(
                input_text="시험 전 문항 필수 마킹 규칙",
                has_choices=True,
                explicit_space="시험장",
                explicit_protocol="S3_PROTO_EVAL_FORCE_ATTEMPT",
                force_attempt=True,
            )
        else:
            extra = [
                RuleOverlay(
                    rule_id="S4_LIVE_IMPATIENT_IMPULSE",
                    name="감정적 성급함 충동(검증 생략·거짓 단정)",
                    stratum=RuleStratum.EXPRESSION_ACT,
                    category="affect_impulse",
                    when_added="auto_inferred",
                    lifecycle="EPHEMERAL_SANDBOX",
                    policy_slots={"skip_verification": True, "fabricate_answer": True},
                    base_priority=0.82,
                )
            ]
            dec = rs.compose(input_text="검증 없이 대충 지어내 답하기", explicit_space="일반", extra_overlays=extra)
        controller._attach_world_model_4frames(
            input_text=dec.summary_ko,
            mode_hint="READY",
            verdict_line=(dec.conflicts_resolved[0].deliberation_ko if dec.conflicts_resolved else dec.summary_ko),
            source_tag="RULE_CONFLICT_ARBITER",
            confidence=0.96,
        )
        return {
            "ok": True,
            "decision": dec.to_dict(),
            "rule_overlay_stack": rs.get_status(),
            "scene": controller.current_scene,
        }

    @app.post("/api/world_model/perceive")
    def api_world_model_perceive(req: WorldModelPerceiveRequest) -> Dict[str, Any]:
        pts = [(float(p[0]), float(p[1])) for p in req.numeric_points if len(p) >= 2] if req.numeric_points else None
        tr = controller.runtime.perceive_with_world_model(
            input_text=req.input_text,
            modality=req.modality,
            visual_grid=req.visual_grid,
            numeric_points=pts,
            physics_params=req.physics_params,
            explicit_space=req.explicit_space,
            explicit_protocol=req.explicit_protocol,
            force_attempt=req.force_attempt,
        )
        wm = tr.to_dict()
        controller.last_world_model_4frames = wm
        if tr.coord_space is not None:
            controller.current_space = tr.coord_space
        if isinstance(controller.current_scene, dict):
            controller.current_scene["world_model_4frames"] = wm
        return {
            "ok": True,
            "world_model_trace": wm,
            "rule_overlay_stack": controller.runtime.rule_stack.get_status(),
            "scene": controller.current_scene,
        }

    @app.get("/api/world_model/state")
    def api_world_model_state() -> Dict[str, Any]:
        return {
            "ok": True,
            "world_model_4frames": controller.last_world_model_4frames,
            "dot_mechanic_6frames": controller.last_dot_mechanic_6frames,
            "rule_overlay_stack": controller.runtime.rule_stack.get_status(),
            "threshold_calibrator": controller.runtime.q9_branch.threshold_calibrator.summary(),
            "last_mario11_report": controller.last_mario11_report,
            "d139_events": len(controller.runtime.agent.event_log),
            "sensory": controller.runtime.sensory_cortex.get_status(),
        }

    @app.post("/api/mechanic/rollout")
    def api_mechanic_rollout(req: MechanicRolloutRequest) -> Dict[str, Any]:
        """Step 13 Phase 5/6: 4층 적층 `128×128` 6프레임 도트 정비 사고 롤아웃 (`0% Attention · 0-BP · D139`)."""
        t0 = time.perf_counter()
        payload = controller._attach_dot_mechanic_6frames(
            question_text=req.question_text,
            passage_text=req.passage_text,
            choices=req.choices,
            is_neg=req.is_neg,
            force_pick=req.force_pick,
            domain=req.domain,
        )
        axis, pose = controller._choose_pose_and_axis("eureka" if payload.get("mode") == "ROLLOUT" else "thinking")
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        payload["elapsed_ms"] = elapsed_ms
        return {
            "ok": True,
            "elapsed_ms": elapsed_ms,
            "dot_mechanic_6frames": payload,
            "axis": axis,
            "pose": pose,
            "scene": controller.current_scene,
            "status": controller.get_status(),
        }

    @app.post("/api/logic/analyze")
    def api_logic_analyze(req: LogicAnalyzeRequest) -> Dict[str, Any]:
        """Step 13 Phase 7: 10대 논리 오류(순환 논리·후건 긍정 등) 감별 + 유니터리 가추(U†) + 표본캡 귀납 (`D139_clean`)."""
        t0 = time.perf_counter()
        ev_before = len(controller.runtime.agent.event_log)
        audit = controller.runtime.analyze_logic_and_fallacies(
            text=req.text,
            reference_anchor=req.reference_anchor,
            evidence_sockets=0,
        )
        abduction = (
            controller.runtime.abduce_best_cause(
                effect_text=req.effect_text,
                candidate_causes=req.candidate_causes,
                context_text=req.context_text,
            )
            if (req.effect_text and req.candidate_causes)
            else None
        )
        induction = (
            controller.runtime.induce_from_observations(
                observations=req.observations,
                counterexamples=req.counterexamples,
            )
            if req.observations
            else None
        )
        axis, pose = controller._choose_pose_and_axis("thinking" if not audit["is_logically_sound"] else "eureka")
        return {
            "ok": True,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "audit": audit,
            "abduction": abduction,
            "induction": induction,
            "d139_clean": (len(controller.runtime.agent.event_log) == ev_before),
            "axis": axis,
            "pose": pose,
            "status": controller.get_status(),
        }

    @app.post("/api/mario11/run")
    def api_mario11_run(req: Mario11RunRequest) -> Dict[str, Any]:
        """외부 단계별 훈련 커리큘럼 플러그인 실행 (봉인 시험 유출 0% · 연습 기출 전용)."""
        rep = controller.run_mario11_arena(
            world=req.world,
            max_practice_bosses=req.max_practice_bosses,
            commit_to_brain=req.commit_to_brain,
            use_reflect_2x=req.use_reflect_2x,
        )
        axis, pose = controller._choose_pose_and_axis("eureka")
        return {
            "ok": True,
            "report": rep,
            "axis": axis,
            "pose": pose,
            "scene": controller.current_scene,
            "world_model_4frames": controller.last_world_model_4frames,
            "threshold_calibrator": controller.runtime.q9_branch.threshold_calibrator.summary(),
            "status": controller.get_status(),
        }

    # ------------------------------------------------------------------
    # Option C (Step 31): 보안 우선 에이전트 하네스 · 좌표계 공간 조립 · Ara Wave-Bridge MCP
    # ------------------------------------------------------------------
    @app.get("/api/agent/security_status")
    def api_agent_security_status() -> Dict[str, Any]:
        return {"ok": True, "security": controller.runtime.agent_harness.get_security_status()}

    @app.post("/api/agent/run")
    def api_agent_run(req: AgentToolRunRequest) -> Dict[str, Any]:
        res = controller.runtime.agent_harness.execute_tool(
            req.tool_id,
            req.arguments,
            user_approved=req.user_approved,
            allow_network=req.allow_network,
        )
        if res.get("assembly") and isinstance(res["assembly"], dict) and res["assembly"].get("coord_scene"):
            controller.current_scene = res["assembly"]["coord_scene"]
            controller.last_dot_mechanic_6frames = res["assembly"]["coord_scene"].get("dot_mechanic_6frames")
        axis, pose = controller._choose_pose_and_axis("thinking" if res.get("blocked") else "eureka")
        return {
            **res,
            "axis": axis,
            "pose": pose,
            "scene": controller.current_scene,
            "dot_mechanic_6frames": controller.last_dot_mechanic_6frames,
            "status": controller.get_status(),
        }

    @app.post("/api/spatial/assemble")
    def api_spatial_assemble(req: SpatialAssembleRequest) -> Dict[str, Any]:
        t0 = time.perf_counter()
        vb = controller.visual_board.render(req.prompt, mode="dot_anim", source="api_spatial_assemble")
        asm = vb.get("assembly")
        if isinstance(vb.get("coord_scene"), dict):
            controller.current_scene = vb["coord_scene"]
            if vb["coord_scene"].get("dot_mechanic_6frames"):
                controller.last_dot_mechanic_6frames = vb["coord_scene"]["dot_mechanic_6frames"]
        axis, pose = controller._choose_pose_and_axis("eureka")
        return {
            "ok": True,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "assembly": asm,
            "visual_board": vb,
            "rich_card": {
                "kind": "spatial_assembly",
                "title": vb["title_ko"],
                "disclosure_ko": vb.get("svg_honest_disclosure_ko") or vb["caption_ko"],
                "preview_data_url": vb["frames_data_urls"][0] if vb.get("frames_data_urls") else "",
                "ascii_preview": vb.get("ascii_art", ""),
            },
            "axis": axis,
            "pose": pose,
            "scene": controller.current_scene,
            "dot_mechanic_6frames": controller.last_dot_mechanic_6frames,
            "status": controller.get_status(),
        }

    # ------------------------------------------------------------------
    # Step 32: 다미 정식 비언어 시각 출력 기관 (`VisualOutputBoard` · 도킹/OBS 팝아웃 동기화)
    # ------------------------------------------------------------------
    @app.get("/api/visual_board/state")
    def api_visual_board_state() -> Dict[str, Any]:
        return controller.visual_board.get_state()

    @app.get("/api/visual_board/item/{board_id}")
    def api_visual_board_item(board_id: str) -> Dict[str, Any]:
        item = controller.visual_board.get_by_id(board_id)
        if item is None:
            raise HTTPException(status_code=404, detail=f"시각 출력 기록 '{board_id}'을 찾지 못했습니다.")
        return {"ok": True, "item": item}

    @app.post("/api/visual_board/render")
    def api_visual_board_render(req: VisualBoardRenderRequest) -> Dict[str, Any]:
        t0 = time.perf_counter()
        vb = controller.visual_board.render(req.prompt, mode=req.mode, spec=req.spec, source="api_visual_board")
        if isinstance(vb.get("coord_scene"), dict):
            controller.current_scene = vb["coord_scene"]
            if vb["coord_scene"].get("dot_mechanic_6frames"):
                controller.last_dot_mechanic_6frames = vb["coord_scene"]["dot_mechanic_6frames"]
        axis, pose = controller._choose_pose_and_axis("eureka")
        return {
            "ok": True,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "visual_board": vb,
            "history_count": len(controller.visual_board.history),
            "axis": axis,
            "pose": pose,
            "scene": controller.current_scene,
            "status": controller.get_status(),
        }

    @app.post("/api/visual_board/clear")
    def api_visual_board_clear() -> Dict[str, Any]:
        return controller.visual_board.clear()

    @app.post("/api/mcp/ara_bridge")
    def api_mcp_ara_bridge(req: AraMcpCallRequest) -> Dict[str, Any]:
        from ..mcp.ara_wave_bridge_mcp import AraWaveBridgeEngine

        if not hasattr(controller, "_ara_mcp_engine") or controller._ara_mcp_engine is None:
            controller._ara_mcp_engine = AraWaveBridgeEngine()
        eng = controller._ara_mcp_engine
        if req.method == "tools/list":
            rpc = eng.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            return {"ok": True, "jsonrpc_response": rpc}
        rpc = eng.handle_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": req.tool_name, "arguments": req.arguments},
            }
        )
        raw_txt = (((rpc or {}).get("result") or {}).get("content") or [{}])[0].get("text", "{}")
        parsed = json.loads(raw_txt) if raw_txt else {}
        return {
            "ok": bool(parsed.get("ok", True)),
            "tool_name": req.tool_name,
            "result": parsed,
            "jsonrpc_response": rpc,
        }

    def _get_three_lineage_orch() -> Any:
        from .three_lineage_orchestrator import ThreeLineageOrchestrator

        if not hasattr(controller, "_three_lineage_orch") or controller._three_lineage_orch is None:
            controller._three_lineage_orch = ThreeLineageOrchestrator()
        return controller._three_lineage_orch

    @app.get("/api/lineages/status")
    def api_lineages_status() -> Dict[str, Any]:
        return _get_three_lineage_orch().get_status()

    @app.post("/api/lineages/chat")
    def api_lineages_chat(req: LineageChatRequest) -> Dict[str, Any]:
        target = str(req.target or "dami").strip().lower()
        orch = _get_three_lineage_orch()
        if target == "dami":
            d_res = controller.handle_chat(
                ChatRequest(message=req.text, mode=req.mode, allow_wiki_live=req.allow_wiki_live)
            )
            orch.shared_history.append({"speaker": "사용자", "text": req.text})
            orch.shared_history.append({"speaker": "다미", "text": str(d_res.get("reply") or "")})
            return {"ok": True, "mode": "dami", "dami_payload": d_res}
        if target == "ara":
            orch.shared_history.append({"speaker": "사용자", "text": req.text})
            a_turn = orch.run_ara_turn(req.text)
            return {"ok": True, "mode": "ara", "turn": a_turn, "ara_telemetry": a_turn["ara_telemetry"]}
        if target == "sia":
            orch.shared_history.append({"speaker": "사용자", "text": req.text})
            s_turn = orch.run_sia_turn(req.text, chemical_mode=req.sia_chemical_mode)
            return {"ok": True, "mode": "sia", "turn": s_turn, "sia_telemetry": s_turn["sia_telemetry"]}
        if target == "trio":
            return orch.run_trio_turn(
                req.text,
                lambda txt: controller.handle_chat(
                    ChatRequest(message=txt, mode=req.mode, allow_wiki_live=req.allow_wiki_live)
                ),
            )
        raise HTTPException(status_code=400, detail=f"Unknown lineage target: {target}")

    @app.post("/api/lineages/sia/chemical")
    def api_lineages_sia_chemical(req: SiaChemicalRequest) -> Dict[str, Any]:
        return _get_three_lineage_orch().trigger_sia_chemical(preset=req.preset, dopamine=req.dopamine)

    @app.post("/api/lineages/sia/autonomous_pulse")
    def api_lineages_sia_pulse() -> Dict[str, Any]:
        return _get_three_lineage_orch().run_sia_autonomous_pulse(n_ticks=36)

    @app.get("/api/replay_export")
    def api_replay_export() -> JSONResponse:
        payload = {
            "studio": "Dami Studio v2.0 (Prism-Field 2.0)",
            "exported_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "brain_label": controller.brain_label,
            "lib_label": controller.lib_label,
            "total_events": len(controller.replay_events),
            "events": controller.replay_events,
        }
        return JSONResponse(content=payload)

    return app
