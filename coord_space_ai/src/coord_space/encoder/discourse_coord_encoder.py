r"""Step 6C-1: 범용 자연어-좌표계 담화·역정의·2-홉 브리지 인코더 (`HelixDiscourseCoordEncoder`, `0% Attention · 0% Softmax · 0-BP`).

기존 인코더의 4대 구조적 병목을 근본 해결한다 (`D139` 읽기 전용 무오염 · 미공개 봉인 유출 `0%`):
  1. **전 형식 지문·질문·밑줄 태그 파서**:
     - `### 지문:` (수능 국어독해 117문항!), `### 참고:`, `Q:` (SAT Reading), `<word>(ㄱ)...<word/>` 및
       `<word start>(ㄱ)...<word end>` 인라인 밑줄 앵커 바인딩, LaTeX 표/마크업 잡음 제거.
  2. **초점 근거 창(Focused Evidence Window) & 명제 극성·양화사 좌표 정렬**:
     - 4,000자 이상 장문 SAT/수능 독해 지문도 버리지 않고 질문의 핵심 개체·인용어·행 번호·`Passage 1/2` 초점 문장
       및 내장 LaTeX 표를 추출해 선지별 변별 IDF + 유의어 파동 v2 + 극성/양화사(`모두/항상/만` vs `일부`) 정렬을 수행한다.
  3. **독립 선지 역정의 공명 (Reverse-Definition Wave Resonance)**:
     - 모든 선지의 백과사전 문서를 하나의 가방에 쏟아부어 동점 기권(`MCQ_MARGIN_TIE`)을 유발하던 기존 결함을 해결하고,
       각 선지 `C_k`의 Tier-1 절대 앵커 및 Tier-2 `411,620`쪽 백과 페이지를 **독립적으로 질문 단서와 공명 대조**한다.
     - 동음이의어·연예/미디어 잡음(`(음악 그룹)`, `(드라마)` 등)을 자동 감쇠한다.
  4. **2-홉 숨은 개체 다리 추론 (2-Hop Entity-Bridge Wave Resonance)**:
     - *"밑줄 친 '왕'(초계문신제 · 규장각 검서관) → 숨은 개체 `E* = 정조` → 선지 `신해통공`"*처럼
       질문 단서가 가리키는 숨은 중심 개체 `E*`를 오프라인 아카이브에서 특정한 뒤, `Page(E*) ↔ C_k` 및 `Page(C_k) ↔ E*`의
       양방향 파동 연결 강도로 객관식 정답을 판별한다.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from ..agent.canonical_anchor_kernel import CanonicalAnchorKernel
    from ..agent.synonym_wave_lexicon import HelixSynonymWaveLexicon
    from ..world3a.external_library import ExternalReferenceShelf, ReferencePage

# ----------------------------------------------------------------------
# 정규화 · LaTeX 잡음 정리 · 동음이의어 필터
# ----------------------------------------------------------------------

_LATEX_NOISE_RE = re.compile(
    r"\\(?:usepackage(?:\[[^\]]*\])?\{[^}]*\}|documentclass(?:\[[^\]]*\])?\{[^}]*\}|"
    r"multicolumn\{\d+\}\{[^}]*\}\{|multirow\{\d+\}\{[^}]*\}\{|"
    r"begin\{(?:center|table|tabular|array|aligned|itemize|enumerate)\}(?:\[[^\]]*\])?(?:\{[^}]*\})?|"
    r"end\{(?:center|table|tabular|array|aligned|itemize|enumerate)\}|"
    r"hline|cline\{[^}]*\}|quad|qquad|textbf\{|textit\{|mathrm\{|text\{|left|right)"
)

_MEDIA_NOISE_TITLE_RE = re.compile(
    r"\((?:음악\s*그룹|밴드|가수|드라마|영화|노래|음반|앨범|싱글|소설|만화|애니메이션|웹툰|게임|예능|방송|텔레비전|동음이의|대한민국의\s*영화|미국의\s*영화)\)"
)
_MEDIA_QUESTION_CUE_RE = re.compile(r"(영화|드라마|소설|문학|시집|노래|음악|가수|음반|감독|작가|만화|애니|게임)")

_KO_STOP_TOKENS: Set[str] = {
    "다음", "질문", "읽고", "정답", "가장", "알맞은", "적절한", "옳은", "옳지", "않은", "틀린", "것은", "것을",
    "고르시요", "고르시오", "고른", "무엇", "어느", "대한", "관한", "설명", "보기", "모두", "있는", "대로",
    "이야기", "입니까", "입니다", "있다", "한다", "된다", "이다", "것이다", "경우", "때문", "통해", "위해",
    "에서", "으로", "으로서", "에게", "보다", "까지", "부터", "그리고", "하지만", "그러나", "따라서", "또한",
    "밑줄", "자료", "지문", "참고", "선택지", "사람", "내용", "관련", "해당", "가장", "가운데", "중에서",
    "the", "and", "that", "this", "with", "from", "into", "when", "where", "which", "what", "who",
    "whose", "whom", "have", "has", "had", "been", "were", "was", "are", "for", "not", "but", "can",
    "could", "would", "should", "most", "best", "according", "passage", "author", "choice", "based",
    "indicates", "suggests", "primarily", "describes", "following", "statement", "true", "false",
    "about", "their", "there", "these", "those", "than", "then", "also", "more", "some", "such",
}

_UNIVERSAL_QUANT_RE = re.compile(
    r"(?<![A-Za-z])(?:all|only|always|never|every|solely|exclusively|completely|entirely)(?![A-Za-z])|"
    r"(?:항상|반드시|모두|오직|전혀|절대|유일하|뿐이다|만\s+가능)"
)
_EXISTENTIAL_QUANT_RE = re.compile(
    r"(?<![A-Za-z])(?:some|may|might|often|partially|sometimes|can|likely|suggest)(?![A-Za-z])|"
    r"(?:일부|경우가|수\s*있다|수도\s*있다|가능성|경향|대체로)"
)
_NEG_CLAUSE_RE = re.compile(
    r"(?<![A-Za-z])(?:not|never|no|none|neither|nor|without|cannot|can't|doesn't|don't|didn't|isn't|aren't|unlikely|less|fail|reject|deny|oppose|prevent|lack)(?![A-Za-z])|"
    r"(?:않는다|않았다|않고|않은|않으며|아니다|아니라|없다|없으며|없는|못한다|불가능|부정|반대|거부|금지|제외|감소)"
)
_ANTONYM_BASE_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("증가", "감소"), ("상승", "하락"), ("확대", "축소"), ("강화", "약화"), ("찬성", "반대"),
    ("긍정", "부정"), ("유리", "불리"), ("높", "낮"), ("크", "작"), ("많", "적"),
    ("직접", "간접"), ("공식적", "비공식적"), ("1차적", "2차적"), ("내집단", "외집단"),
    ("increase", "decrease"), ("rise", "fall"), ("higher", "lower"), ("more", "less"),
    ("support", "oppose"), ("accept", "reject"), ("allow", "prevent"), ("positive", "negative"),
    ("include", "exclude"), ("expand", "shrink"), ("stronger", "weaker"), ("always", "never"),
)

_THESIS_CONNECTIVE_RE = re.compile(
    r"(?:따라서|그러므로|결국|요컨대|핵심은|중요한\s*것은|즉,|다시\s*말해|결론적으로|"
    r"\btherefore\b|\bconsequently\b|\bultimately\b|\bhowever\b|\bin\s+conclusion\b|"
    r"\bfound\s+that\b|\bsuggests?\s+that\b|\bdemonstrat\w*\s+that\b|\bmain\s+reason\b)",
    flags=re.I,
)
_MAIN_IDEA_STEM_RE = re.compile(
    r"(?:주제|중심\s*생각|핵심|결론|요지|필자의\s*주장|목적|의도|"
    r"\bmain\s+(?:idea|purpose|point)\b|\bprimary\s+purpose\b|\bcentral\s+(?:claim|idea)\b|"
    r"\bconclude\b|\bsummariz\w*\b|\bmost\s+strongly\s+supports?\b)",
    flags=re.I,
)
_VOCAB_IN_CONTEXT_RE = re.compile(
    r"(?:as\s+used\s+in\s+lines?\s*(\d+)(?:\s*[-–]\s*\d+)?\s*,?\s*[\"'‘“]([A-Za-z\-]{2,24})[\"'’”]\s+most\s+nearly\s+means|"
    r"[\"'‘“]([A-Za-z\-]{2,24})[\"'’”]\s*\(line\s*(\d+)\)\s+most\s+nearly\s+means)",
    flags=re.I,
)


def _norm_key(s: str) -> str:
    return re.sub(r"[\s·ㆍ\-_,.;:!?()\[\]{}'\"‘’“”]+", "", str(s or "").strip().lower())


def clean_exam_latex(text: str) -> str:
    """시험 문항·지문 속 LaTeX 표/레이아웃 마크업 노이즈를 말끔히 제거한다."""
    s = str(text or "")
    s = _LATEX_NOISE_RE.sub(" ", s)
    s = re.sub(r"<word(?:\s+start|\s+end)?\s*/?>|<word/>|</word>", " ", s)
    s = s.replace("{", " ").replace("}", " ").replace("&", " ").replace(r"\\", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def light_stem_en(tok: str) -> str:
    t = tok.lower()
    if len(t) <= 4 or not t.isascii():
        return t
    for suf in ("ations", "ation", "ments", "ment", "ities", "ness", "ingly", "edly", "ing", "ied", "ies", "ed", "es", "ly", "er", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            if suf in ("ied", "ies"):
                return t[: -len(suf)] + "y"
            return t[: -len(suf)]
    return t


def tokenize_discourse(text: str) -> List[str]:
    """한국어 조사 제거 + 영어 어근 포함 고순도 의미 토큰 추출."""
    cleaned = clean_exam_latex(text)
    raw = re.findall(r"[가-힣]{2,}|[A-Za-z][A-Za-z0-9_'\-]{2,}|\d+(?:\.\d+)?%?", cleaned)
    out: List[str] = []
    for tok in raw:
        t = tok
        if re.fullmatch(r"[가-힣]+", t) and len(t) >= 3:
            for suf in (
                "에서는", "으로는", "에게는", "이라는", "라는", "이란", "에서", "으로", "에게",
                "보다", "까지", "부터", "처럼", "만큼", "은", "는", "이", "가", "을", "를", "의", "에", "로", "와", "과", "도",
            ):
                if t.endswith(suf) and len(t) - len(suf) >= 2:
                    t = t[: -len(suf)]
                    break
        tl = t.lower()
        if tl in _KO_STOP_TOKENS or len(tl) < 2:
            continue
        out.append(tl)
    return out


def split_sentences(text: str) -> List[str]:
    s = clean_exam_latex(text)
    if not s:
        return []
    parts = re.split(r"(?<=[.!?다요])\s+|\n+", s)
    return [p.strip() for p in parts if len(p.strip()) >= 8]


@dataclass
class StructuredExamParse:
    passage: str
    stem: str
    inline_anchors: Dict[str, str] = field(default_factory=dict)
    table_rows: List[List[str]] = field(default_factory=list)
    passage_sections: Dict[str, str] = field(default_factory=dict)  # e.g., {"Passage 1": ..., "Passage 2": ...}
    quoted_terms: List[str] = field(default_factory=list)


def parse_embedded_latex_tables(raw_text: str) -> List[List[str]]:
    """지문 내 LaTeX `\\begin{tabular}...\\end{tabular}` 표를 중첩 array/multirow/multicolumn 포함해 정확히 행/열로 파싱한다."""
    rows: List[List[str]] = []
    for m in re.finditer(r"\\begin\{tabular\}.*?\\end\{tabular\}", str(raw_text or ""), flags=re.S):
        blk = m.group(0)
        blk = re.sub(r"\\begin\{tabular\}\{[^}]*\}", "", blk)
        blk = blk.replace(r"\end{tabular}", "").replace(r"\hline", "")
        blk = re.sub(r"\\cline\s*\{[^}]*\}", "", blk)
        # 중첩 `\begin{array}{...} ... \\ ... \end{array}` 내부의 `\\`·개행을 공백으로 먼저 병합!
        blk = re.sub(
            r"\\begin\{array\}\{[^}]*\}(.*?)\\end\{array\}",
            lambda ma: " " + re.sub(r"\\\\|\n", " ", ma.group(1)).strip() + " ",
            blk,
            flags=re.S,
        )
        # `\multirow{n}{*}{내용}`, `\multicolumn{n}{align}{내용}` 껍데기 제거
        blk = re.sub(r"\\multirow\s*\{[^}]*\}\s*\{[^}]*\}\s*\{([^{}]*)\}", r"\1", blk)
        blk = re.sub(r"\\multicolumn\s*\{[^}]*\}\s*\{[^}]*\}\s*\{([^{}]*)\}", r"\1", blk)
        # `\\` 기준으로 행 분리 (단, `\\`가 없는 단일행 표는 `\n` 폴백)
        line_chunks = re.split(r"\\\\", blk) if r"\\" in blk else blk.splitlines()
        for line in line_chunks:
            if "&" not in line:
                continue
            cells = [re.sub(r"[\$\\]|quad|mathrm|text|textbf|textit", "", c).strip(" {}") for c in line.split("&")]
            cells = [re.sub(r"\s+", " ", c).strip() for c in cells]
            if any(cells):
                rows.append(cells)
    return rows


def parse_structured_exam_text(question_text: str) -> StructuredExamParse:
    """수능(`### 지문:`, `### 참고:`, `<word>(ㄱ)...<word/>`) · KMMLU · SAT(`Q:`, `Passage 1/2`) 전 형식을 구조화한다."""
    raw = str(question_text or "").strip()
    # 선택지 블록 제거
    raw = re.split(r"###\s*선택지\s*[:：]?", raw, maxsplit=1)[0].strip()

    # 1) 인라인 밑줄 앵커 추출: `<word>(ㄱ) ○○ 환경 운동 단체<word/>`, `<word start>(ㄱ)산줄기<word end>`
    inline_anchors: Dict[str, str] = {}
    for m in re.finditer(r"<word(?:\s+start)?>\s*([\(\[]?[ㄱ-ㅎ가-하A-Za-z][\)\]]?)\s*([^<]{1,60})<word(?:\s+end|/)\s*>", raw):
        lbl = m.group(1).strip()
        val = re.sub(r"\s+", " ", m.group(2)).strip(" .,;:")
        if val:
            inline_anchors[lbl] = val
            # `(ㄱ)` <-> `ㄱ` 둘 다 접근 가능하게 저장
            bare = lbl.strip("()[]")
            inline_anchors.setdefault(f"({bare})", val)
            inline_anchors.setdefault(bare, val)

    # LaTeX 표 구조 보존 추출
    table_rows = parse_embedded_latex_tables(raw)

    # `<보기>` 이전 영역 분리
    q_no_bogi = re.split(
        r"<\s*보\s*기\s*>(?!\s*(?:에서|의|에|를|와|과|중))|(?:^|[\n\s.\-－—:：,)\]])[\(\[]?ㄱ[\)\]]?\s*[\.\:\)\-]",
        raw,
        maxsplit=1,
    )[0].strip()

    passage = ""
    stem = q_no_bogi

    # 2a) `### 지문:` ... `### 질문:` (수능 국어독해 117문항!)
    m_jimun = re.search(r"###\s*지문\s*[:：]?\s*(.+)", q_no_bogi, flags=re.S)
    if m_jimun:
        after = m_jimun.group(1)
        m_q = re.search(r"###\s*질문\s*[:：]?\s*(.+)", after, flags=re.S)
        if m_q:
            passage = after[: m_q.start()].strip()
            stem = m_q.group(1).strip()
        else:
            passage = after.strip()
            stem = q_no_bogi[: m_jimun.start()].strip() or q_no_bogi
    else:
        # 2b) `### 참고:` (수능 사회·법·지리·상식·역사 — `<보기>` 뒤에 `### 참고:`가 오는 HAE-RAE 형식 포함 전체 `raw`에서 추출!)
        m_ref = re.search(r"###\s*참고\s*[:：]?\s*(.+)", raw, flags=re.S)
        if m_ref:
            body = re.split(
                r"###\s*(?:질문|보기|정답|선택지)|<\s*보\s*기\s*>(?!\s*(?:에서|의|에|를|와|과|중))",
                m_ref.group(1),
                maxsplit=1,
            )[0].strip()
            stem_before = q_no_bogi[: m_ref.start()].strip() if m_ref.start() < len(q_no_bogi) else q_no_bogi
            m_q_before = re.search(r"###\s*질문\s*[:：]?\s*(.+)", stem_before, flags=re.S)
            stem = m_q_before.group(1).strip() if m_q_before else (stem_before or q_no_bogi)
            passage = body
        else:
            # 2c) `### 질문:` 단문형 (수능 한국사·어문규범)
            m_qonly = re.search(r"###\s*질문\s*[:：]?\s*(.+)", q_no_bogi, flags=re.S)
            if m_qonly:
                stem = m_qonly.group(1).strip()
            else:
                # 2d) AGIEval SAT Reading: `<장문 지문> Q: <질문>`
                q_matches = list(re.finditer(r"(?:^|[\n\s.\"'\]\}])Q\s*:\s*", q_no_bogi))
                if q_matches:
                    last_q = q_matches[-1]
                    p_part = q_no_bogi[: last_q.start()].strip()
                    s_part = q_no_bogi[last_q.end() :].strip()
                    if len(p_part) >= 120:
                        passage = p_part
                        stem = s_part
                elif len(q_no_bogi) >= 150:
                    sents = split_sentences(q_no_bogi)
                    if len(sents) >= 3:
                        # 첫 문장이 질문이면 나머지가 지문, 마지막 문장이 질문이면 앞부분이 지문
                        if "?" in sents[0] or "옳은 것은" in sents[0] or "알맞은 것은" in sents[0]:
                            stem = sents[0]
                            passage = " ".join(sents[1:])
                        else:
                            passage = " ".join(sents[:-1])
                            stem = sents[-1]

    # Passage 1 / Passage 2 섹션 분리 (SAT 이중 지문)
    sections: Dict[str, str] = {}
    if passage:
        m_p2 = re.search(r"\bPassage\s*2\b", passage)
        if m_p2:
            sections["passage_1"] = passage[: m_p2.start()].strip()
            sections["passage_2"] = passage[m_p2.start() :].strip()

    # 질문 속 인용어 추출 (`‘왕’`, `"form"`, `'...'`)
    quoted = [
        q.strip()
        for q in re.findall(r"[‘'\"“]([^‘’'\"”]{1,35})[’'\"”]", stem)
        if len(q.strip()) >= 1
    ]

    return StructuredExamParse(
        passage=clean_exam_latex(passage),
        stem=clean_exam_latex(stem),
        inline_anchors=inline_anchors,
        table_rows=table_rows,
        passage_sections=sections,
        quoted_terms=quoted,
    )


class HelixDiscourseCoordEncoder:
    """Step 6C-1: 초점 근거 창 독해 + 독립 선지 역정의 공명 + 2-홉 숨은 개체 브리지 추론기 (`D139` 무오염)."""

    def __init__(
        self,
        shelf: Optional["ExternalReferenceShelf"] = None,
        synonym_lexicon: Optional["HelixSynonymWaveLexicon"] = None,
        anchor_kernel: Optional["CanonicalAnchorKernel"] = None,
        max_scale: bool = False,
    ) -> None:
        self.shelf = shelf
        self.synonym_lexicon = synonym_lexicon
        self.anchor_kernel = anchor_kernel
        self.max_scale: bool = bool(max_scale)
        self._causal_graph: Any = None

    def _get_causal_graph(self) -> Any:
        if self._causal_graph is None:
            from .discourse_causal_graph import DiscourseCausalGraphReasoner

            self._causal_graph = DiscourseCausalGraphReasoner(synonym_lexicon=self.synonym_lexicon)
        else:
            self._causal_graph.sync(synonym_lexicon=self.synonym_lexicon)
        return self._causal_graph

    def set_compute_profile(self, profile: str = "standard") -> None:
        self.max_scale = str(profile or "").strip().lower() in ("max_scale", "max", "cloud")

    def sync(
        self,
        shelf: Optional["ExternalReferenceShelf"] = None,
        synonym_lexicon: Optional["HelixSynonymWaveLexicon"] = None,
        anchor_kernel: Optional["CanonicalAnchorKernel"] = None,
    ) -> None:
        if shelf is not None:
            self.shelf = shelf
        if synonym_lexicon is not None:
            self.synonym_lexicon = synonym_lexicon
        if anchor_kernel is not None:
            self.anchor_kernel = anchor_kernel
        if self._causal_graph is not None and synonym_lexicon is not None:
            self._causal_graph.sync(synonym_lexicon=synonym_lexicon)

    # ------------------------------------------------------------------
    # 내부 도우미: 초점 문장 창 추출 + 명제 극성·양화사 일치 점수
    # ------------------------------------------------------------------
    def _expand_inline_anchors(self, text: str, anchors: Dict[str, str]) -> str:
        if not anchors:
            return text
        out = str(text or "")
        for lbl, val in anchors.items():
            if len(lbl) >= 2 and lbl in out:
                out = out.replace(lbl, f"{lbl} {val}")
        return out

    def _select_focused_window(
        self,
        parsed: StructuredExamParse,
        max_sents: int = 18,
    ) -> Tuple[List[str], Set[str]]:
        """장문 지문에서 질문 초점(고유명사·인용어·Passage 1/2·행 번호)에 가장 강하게 결속된 근거 창을 추출한다."""
        active_passage = parsed.passage
        stem_low = parsed.stem.lower()
        if parsed.passage_sections:
            has_p1 = "passage 1" in stem_low
            has_p2 = "passage 2" in stem_low
            if has_p1 and not has_p2:
                active_passage = parsed.passage_sections["passage_1"]
            elif has_p2 and not has_p1:
                active_passage = parsed.passage_sections["passage_2"]

        sents = split_sentences(active_passage)
        if not sents:
            return [], set()

        focus_toks = set(tokenize_discourse(parsed.stem))
        for qt in parsed.quoted_terms:
            focus_toks.update(tokenize_discourse(qt))
            if len(qt) >= 2:
                focus_toks.add(qt.lower())
        # 질문 속 영어 고유명사(대문자 시작)에 추가 가중
        proper_nouns = {
            w.lower()
            for w in re.findall(r"\b[A-Z][a-zA-Z]{2,}\b", parsed.stem)
            if w.lower() not in _KO_STOP_TOKENS
        }
        focus_toks.update(proper_nouns)

        if len(sents) <= max_sents:
            return sents, focus_toks

        # 행 번호 힌트(`line 45` / `lines 12-18`)가 있으면 지문 전체 대비 비율 위치 문장들을 자동 포함!
        line_hint_indices: Set[int] = set()
        m_line = re.search(r"\blines?\s*(\d+)(?:\s*[-–]\s*(\d+))?", stem_low)
        if m_line:
            l1 = int(m_line.group(1))
            l2 = int(m_line.group(2)) if m_line.group(2) else l1
            # SAT 지문은 보통 75~95행 기준 -> 상대 위치로 ±3문장 창 확보
            est_total_lines = max(75.0, len(active_passage) / 52.0)
            i1 = max(0, int((l1 / est_total_lines) * len(sents)) - 2)
            i2 = min(len(sents) - 1, int((l2 / est_total_lines) * len(sents)) + 3)
            for idx in range(i1, i2 + 1):
                line_hint_indices.add(idx)

        # Step 8.4: 4-노드 인과 담화 그래프(`[CLAIM · EVIDENCE · COUNTER · CONCLUSION]`) 역할 가중!
        cg = self._get_causal_graph()
        sent_roles = cg.classify_sentence_roles(sents)
        wants_claim_concl = bool(_MAIN_IDEA_STEM_RE.search(parsed.stem))
        wants_evidence = bool(re.search(r"(?:실험|근거|결과|증거|자료|통계|\bevidence\b|\bstudy\b|\bexperiment\b|\bdata\b|\bfinding)", parsed.stem, flags=re.I))
        wants_counter = bool(re.search(r"(?:반론|비판|한계|반대|대조|\bcritic|\bcounter|\bobjection|\blimitation|\bchallenge|\boppose)", parsed.stem, flags=re.I))

        scored_idx: List[Tuple[float, int]] = []
        for idx, st in enumerate(sents):
            st_toks = set(tokenize_discourse(st))
            st_stems = {light_stem_en(t) for t in st_toks if t.isascii()}
            st_low = st.lower()
            sc = 0.0
            for ft in focus_toks:
                if ft in st_toks or (len(ft) >= 3 and ft in st_low):
                    sc += 2.2 if ft in proper_nouns else 1.2
                elif ft.isascii() and light_stem_en(ft) in st_stems:
                    sc += 0.9
            for qt in parsed.quoted_terms:
                if len(qt) >= 2 and qt.lower() in st_low:
                    sc += 3.0
            if idx in line_hint_indices:
                sc += 2.5
            # 도입/결론 문장은 주제·전개 문제에서 중요 + 논지·결론 접속어 가중(Step 7.4 축 C) + 4-노드 인과 역할 가중(Step 8.4)
            if idx == 0 or idx == len(sents) - 1:
                sc += 0.35
            if _THESIS_CONNECTIVE_RE.search(st):
                sc += 1.35 if wants_claim_concl else 0.45
            roles_i = sent_roles[idx] if idx < len(sent_roles) else set()
            if wants_claim_concl and ("CLAIM" in roles_i or "CONCLUSION" in roles_i):
                sc += 0.90
            if wants_evidence and "EVIDENCE" in roles_i:
                sc += 0.95
            if wants_counter and "COUNTER" in roles_i:
                sc += 0.95
            scored_idx.append((sc, idx))

        scored_idx.sort(key=lambda x: x[0], reverse=True)
        chosen: Set[int] = set()
        for sc, idx in scored_idx:
            if len(chosen) >= max_sents:
                break
            if sc <= 0.0 and len(chosen) >= 6:
                break
            chosen.add(idx)
            if sc >= 2.0:
                if idx - 1 >= 0 and len(chosen) < max_sents:
                    chosen.add(idx - 1)
                if idx + 1 < len(sents) and len(chosen) < max_sents:
                    chosen.add(idx + 1)

        window = [sents[i] for i in sorted(chosen)]
        return window, focus_toks

    def _score_clause_resonance(
        self,
        prop_text: str,
        window_sents: Sequence[str],
        win_tok_sets: Sequence[Set[str]],
        win_stem_sets: Sequence[Set[str]],
        win_lows: Sequence[str],
        token_weights: Dict[str, float],
        focus_toks: Set[str],
    ) -> Tuple[float, int]:
        """단일 선지/명제와 초점 근거 창 문장들 간의 변별 어근 + 유의어 파동 + 극성·양화사 좌표 정렬 점수를 계산한다."""
        p_toks = tokenize_discourse(prop_text)
        if not p_toks or not window_sents:
            return 0.0, 0
        p_set = set(p_toks)
        p_low = prop_text.lower()
        p_neg = bool(_NEG_CLAUSE_RE.search(p_low))
        p_univ = bool(_UNIVERSAL_QUANT_RE.search(p_low))
        p_stems = {t: light_stem_en(t) for t in p_set if t.isascii() and len(t) >= 5}

        def _w(tok: str) -> float:
            base = 1.35 if len(tok) >= 4 else 1.0
            return base * float(token_weights.get(tok, 1.0))

        denom = max(1.0, sum(_w(t) for t in p_set))
        best_abs = 0.0
        best_signed = 0.0
        best_hits = 0

        for s_txt, s_set, s_stems, s_low in zip(window_sents, win_tok_sets, win_stem_sets, win_lows):
            if not s_set:
                continue
            inter = p_set & s_set
            stem_w = 0.0
            sub_w = 0.0
            syn_w = 0.0
            syn_cnt = 0
            for pt in p_set:
                if pt in inter:
                    continue
                ps = p_stems.get(pt)
                if ps and ps != pt and ps in s_stems:
                    stem_w += 0.90 * _w(pt)
                elif len(pt) >= 3 and pt in s_low:
                    sub_w += 0.72 * _w(pt)
                elif self.synonym_lexicon is not None and (
                    self.synonym_lexicon.matches_synonym_in_set(pt, s_set, s_stems)
                    or (ps and ps != pt and self.synonym_lexicon.matches_synonym_in_set(ps, s_set, s_stems))
                ):
                    syn_w += 0.76 * _w(pt)
                    syn_cnt += 1

            raw_hits = len(inter) + (1.0 if stem_w >= 0.8 else 0.0) + (1.0 if sub_w >= 0.7 else 0.0) + syn_cnt * 0.85
            if raw_hits < 1.0:
                continue
            w_hit = sum(_w(t) for t in inter) + stem_w + sub_w + syn_w
            ov = min(1.0, w_hit / denom)
            if ov < 0.20:
                continue

            # 연속 구절(bigram) 가산
            bigram = 0.0
            matched_seq = [t for t in p_toks if (t in inter or (len(t) >= 3 and t in s_low))]
            for a_t, b_t in zip(matched_seq, matched_seq[1:]):
                if f"{a_t} {b_t}" in s_low or f"{a_t}{b_t}" in s_low:
                    bigram = 0.12
                    break

            # 초점 개체 공출현 가중 (질문이 묻는 대상이 실제 등장한 문장 우대!)
            f_hit = len(focus_toks & s_set)
            f_mult = 1.0 + min(0.32, 0.14 * f_hit)

            # 극성 · 반의어 · 양화사 점검: 문장 내 대조절(`~없으며 ~해야`, `~아니라 ~이다`, `not A, but B`)로 인한 극성 오염 방지!
            clauses = [
                cl.strip()
                for cl in re.split(r"(?:으며|지만|아니라|그러나|하지만|반면|반면에|whereas|while|\bbut\b|\brather\b|[,;])", s_low)
                if len(cl.strip()) >= 5
            ]
            # 선지 어근과 가장 많이 겹치는 하위 절에서 극성을 판정!
            active_clause = s_low
            if len(clauses) >= 2:
                best_cl = max(
                    clauses,
                    key=lambda cl: sum(1 for pt in p_set if (pt in cl or (len(pt) >= 3 and pt[:3] in cl))),
                )
                if sum(1 for pt in p_set if (pt in best_cl or (len(pt) >= 3 and pt[:3] in best_cl))) >= 1:
                    active_clause = best_cl
            s_neg = bool(_NEG_CLAUSE_RE.search(active_clause))
            s_exist = bool(_EXISTENTIAL_QUANT_RE.search(active_clause))
            antonym_clash = False
            for a, b in _ANTONYM_BASE_PAIRS:
                if (a in p_low and b in active_clause and a not in active_clause) or (b in p_low and a in active_clause and b not in active_clause):
                    antonym_clash = True
                    break
            if not antonym_clash and self.synonym_lexicon is not None:
                antonym_clash = self.synonym_lexicon.has_antonym_clash(p_set, set(tokenize_discourse(active_clause)))

            quant_penalty = 0.72 if (p_univ and s_exist and not bool(_UNIVERSAL_QUANT_RE.search(active_clause))) else 1.0
            eff = min(1.0, (ov + bigram) * f_mult * quant_penalty)
            flipped = (p_neg != s_neg) ^ antonym_clash
            signed = -eff * 0.90 if (flipped and raw_hits >= 1.75) else (eff * (1.0 if not flipped else 0.35))
            if abs(signed) > best_abs:
                best_abs = abs(signed)
                best_signed = signed
                best_hits = int(round(max(len(inter), raw_hits)))

        return best_signed, best_hits

    # ------------------------------------------------------------------
    # 경로 1: 내장 표 + 초점 근거 창 장문 독해 (수능 국어독해 + SAT Reading)
    # ------------------------------------------------------------------
    def _try_vocab_in_context_mcq(
        self,
        parsed: StructuredExamParse,
        choices: Sequence[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Step 7.4 (축 C): SAT Reading 문맥 어휘 치환(`As used in line X, 'word' most nearly means...`) 전용 국소 창 + 유의어 파동 검증기."""
        m = _VOCAB_IN_CONTEXT_RE.search(parsed.stem)
        if not m or not choices:
            return None
        line_s = m.group(1) or m.group(4) or ""
        target_w = (m.group(2) or m.group(3) or "").strip().lower()
        if len(target_w) < 2:
            return None
        target_stem = light_stem_en(target_w)

        # 지문에서 대상 어휘가 출현하는 문장(행 번호 비율 근접 우선) 추출
        sents = split_sentences(parsed.passage)
        occ_indices = [i for i, st in enumerate(sents) if re.search(rf"\b{re.escape(target_w)}\b", st, flags=re.I)]
        local_ctx = ""
        if occ_indices:
            if line_s.isdigit() and len(sents) > 1:
                est_total_lines = max(75.0, len(parsed.passage) / 52.0)
                est_idx = (int(line_s) / est_total_lines) * len(sents)
                best_i = min(occ_indices, key=lambda idx: abs(idx - est_idx))
            else:
                best_i = occ_indices[0]
            lo = max(0, best_i - 1)
            hi = min(len(sents), best_i + 2)
            local_ctx = " ".join(sents[lo:hi]).lower()
        local_toks = set(tokenize_discourse(local_ctx))
        local_stems = {light_stem_en(t) for t in local_toks if t.isascii() and len(t) >= 5}

        # 대상 어휘 백과/사전 페이지 1회 사전 조회 (411k 오프라인 사전 + 원전 정의 교차 공명!)
        t_pages = (
            self._lookup_choice_pages_independent(target_w, local_ctx)
            if (self.shelf is not None and self.shelf.has_external_books())
            else []
        )
        t_def_blobs = [body.lower() for _, body, _ in t_pages[:3]]
        t_def_toks: Set[str] = set()
        for bl in t_def_blobs:
            t_def_toks.update(tokenize_discourse(bl))

        scored: List[Tuple[float, str, str]] = []
        for ch in choices:
            ck = str(ch.get("key", ""))
            ct = str(ch.get("text", "")).strip()
            c_toks = [t for t in tokenize_discourse(ct) if t.isascii()]
            if not c_toks:
                scored.append((0.0, ck, ct))
                continue
            cw = c_toks[0].lower()
            cw_stem = light_stem_en(cw)
            sc = 0.0
            # 1) 유의어 파동 사전(`HelixSynonymWaveLexicon`) 직접 유의어·반의어 공명
            if self.synonym_lexicon is not None:
                if self.synonym_lexicon.matches_synonym_in_set(target_w, set(c_toks), {cw_stem}) or (
                    target_stem != target_w and self.synonym_lexicon.matches_synonym_in_set(target_stem, set(c_toks), {cw_stem})
                ):
                    sc += 0.68
                if self.synonym_lexicon.has_antonym_clash({target_w}, set(c_toks)):
                    sc -= 0.65
            # 2) 오프라인 사전/백과 양방향 정의 공명 (`Page(target) ↔ cw` & `Page(cw) ↔ target` & 정의 토큰 교집합)
            if t_pages:
                for (_, body, auth_w), bl in zip(t_pages[:3], t_def_blobs):
                    if re.search(rf"\b{re.escape(cw)}\b", bl):
                        sc += 0.52 * min(1.15, auth_w)
                        break
                    if cw_stem != cw and re.search(rf"\b{re.escape(cw_stem)}[a-z]{{0,4}}\b", bl):
                        sc += 0.42 * min(1.15, auth_w)
                        break
            if self.shelf is not None and self.shelf.has_external_books():
                c_pages = self._lookup_choice_pages_independent(cw, local_ctx)
                for _, c_body, c_aw in c_pages[:2]:
                    c_low = c_body.lower()
                    if re.search(rf"\b{re.escape(target_w)}\b", c_low):
                        sc += 0.42 * min(1.15, c_aw)
                        break
                    if t_def_toks:
                        c_def_toks = set(tokenize_discourse(c_low)) - {cw, target_w}
                        shared = len(t_def_toks & c_def_toks)
                        if shared >= 2:
                            sc += min(0.32, 0.10 * shared)
                            break
            # 3) 국소 문맥(±1문장) 동반 어휘 유의어 친화도
            if local_toks and self.synonym_lexicon is not None:
                if self.synonym_lexicon.matches_synonym_in_set(cw, local_toks, local_stems):
                    sc += 0.18
            scored.append((sc, ck, ct))

        scored.sort(key=lambda x: x[0], reverse=True)
        if len(scored) >= 2 and scored[0][0] >= 0.50 and (scored[0][0] - scored[1][0]) >= 0.24:
            conf = min(0.92, 0.68 + min(0.22, (scored[0][0] - scored[1][0]) * 0.55))
            return {
                "choice_key": scored[0][1],
                "answer": scored[0][2],
                "confidence": conf,
                "method_tag": "DISCOURSE_VOCAB_IN_CONTEXT",
                "detail": f"문맥 어휘 국소 창 치환('{target_w}' → '{scored[0][2]}', score={scored[0][0]:.2f} vs {scored[1][0]:.2f})",
            }
        return None

    def score_focused_passage_reading_mcq(
        self,
        question_text: str,
        choices: Sequence[Dict[str, Any]],
        is_neg: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """장문 지문(`### 지문:`, `### 참고:`, `Q:`) + 내장 표 + 문맥 어휘를 초점 근거 창으로 정렬해 객관식 정답을 추론한다."""
        parsed = parse_structured_exam_text(question_text)
        if len(parsed.passage) < 90 or len(choices) < 2:
            return None

        # 0) 문맥 어휘 치환형(`As used in line X, 'word' most nearly means`)은 일반 장문 매칭 대신 전용 치환기로 처리!
        if _VOCAB_IN_CONTEXT_RE.search(parsed.stem):
            return self._try_vocab_in_context_mcq(parsed, choices)

        # 1) 지문 내 LaTeX 표 직접 수치 대조 (예: SAT Reading DNA purines table — `31.3\%` 백슬래시 포함!)
        if parsed.table_rows and any(re.search(r"\d+(?:\.\d+)?\s*\\?%", str(c.get("text", ""))) for c in choices):
            tab_hit = self._try_passage_table_lookup(parsed, choices)
            if tab_hit is not None:
                return tab_hit

        # 1.5) Step 8.4: SAT Evidence-Pair (`lines X-Y ("quote")`) & 쌍지문 (`Passage 1` vs `Passage 2`) 인과 담화 그래프 추론!
        cg_hit = self._get_causal_graph().solve(question_text, choices, is_neg=is_neg)
        if cg_hit is not None:
            return cg_hit

        max_win_sents = 32 if self.max_scale else 20
        window_sents, focus_toks = self._select_focused_window(parsed, max_sents=max_win_sents)
        if not window_sents:
            return None

        win_tok_sets = [set(tokenize_discourse(s)) for s in window_sents]
        win_stem_sets = [{light_stem_en(t) for t in ts if t.isascii() and len(t) >= 5} for ts in win_tok_sets]
        win_lows = [s.lower() for s in window_sents]

        # 선지 간 변별 IDF 가중치 (모든 선지에 공통인 단어 감쇠, 선지 고유 변별 어근 증폭!)
        ch_expanded: List[str] = [self._expand_inline_anchors(str(ch.get("text", "")), parsed.inline_anchors) for ch in choices]
        ch_tok_lists: List[List[str]] = [tokenize_discourse(t) for t in ch_expanded]
        df: Dict[str, int] = {}
        for tl in ch_tok_lists:
            for tok in set(tl):
                df[tok] = df.get(tok, 0) + 1
        n_c = len(choices)
        tw: Dict[str, float] = {}
        for tok, cnt in df.items():
            if n_c >= 3 and cnt / n_c >= 0.60:
                tw[tok] = 0.25
            elif cnt == 1:
                tw[tok] = 1.45
            else:
                tw[tok] = 0.90

        # Step 10B: 장문 지문(>= 12문장)에서는 질문의 희소 앵커 어근(지문 문장의 25% 이하에만 등장)이 포함된 문장에 집중 부스트!
        rare_focus: Set[str] = set()
        if len(window_sents) >= 8 and focus_toks:
            for ft in focus_toks:
                if len(ft) >= 3:
                    df_ft = sum(1 for ts in win_tok_sets if ft in ts)
                    if 1 <= df_ft <= max(2, int(len(window_sents) * 0.30)):
                        rare_focus.add(ft)
        boosted_focus = focus_toks | rare_focus

        scored: List[Tuple[float, str, str, int]] = []
        for ch, exp_txt in zip(choices, ch_expanded):
            ck = str(ch.get("key", ""))
            ct = str(ch.get("text", ""))
            sc, hits = self._score_clause_resonance(
                exp_txt, window_sents, win_tok_sets, win_stem_sets, win_lows, tw, boosted_focus
            )
            scored.append((sc, ck, ct, hits))

        if is_neg:
            scored.sort(key=lambda x: (x[0], x[3]))
            best_sc, best_k, best_t, best_h = scored[0]
            sec_sc = scored[1][0]
            margin = sec_sc - best_sc
            if max(s[0] for s in scored) >= 0.34 and margin >= 0.16:
                conf = min(0.92, 0.64 + min(0.26, margin * 0.65))
                return {
                    "choice_key": best_k,
                    "answer": best_t,
                    "confidence": conf,
                    "method_tag": "DISCOURSE_WINDOW_NEG",
                    "detail": f"초점 지문 창 부정형 반례 정렬(선지 {best_k}, {best_sc:.2f} vs {sec_sc:.2f}, 창 {len(window_sents)}문장)",
                }
            return None

        scored.sort(key=lambda x: (x[0], x[3]), reverse=True)
        best_sc, best_k, best_t, best_h = scored[0]
        sec_sc = scored[1][0]
        margin = best_sc - sec_sc
        # Step 7.4 (축 C) 정밀도 보정 게이트: 문학 대화 지문(인용부호 과다 & 행번호/인용어 단서 없음)의 표면 어휘 함정 억제!
        is_dialogue_lit = (
            parsed.passage.count('"') >= 12
            and not parsed.quoted_terms
            and not re.search(r"\blines?\s*\d+", parsed.stem, flags=re.I)
        )
        min_pos_sc = 0.56 if is_dialogue_lit else 0.48
        min_pos_margin = 0.22 if is_dialogue_lit else 0.17
        if best_h >= 2 and best_sc >= min_pos_sc and margin >= min_pos_margin:
            conf = min(0.93, 0.65 + min(0.16, best_sc * 0.22) + min(0.14, margin * 0.42))
            return {
                "choice_key": best_k,
                "answer": best_t,
                "confidence": conf,
                "method_tag": "DISCOURSE_WINDOW_POS",
                "detail": f"초점 지문 창 명제·극성 정렬(선지 {best_k}, score={best_sc:.2f}, margin={margin:.2f}, hits={best_h}, 창 {len(window_sents)}문장)",
            }
        return None

    def _try_passage_table_lookup(
        self,
        parsed: StructuredExamParse,
        choices: Sequence[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """지문 내 LaTeX 표의 행(개체) × 열(속성) 교차 값을 질문 및 지문 정의와 대조해 정확 매칭한다."""
        rows = parsed.table_rows
        if len(rows) < 2:
            return None
        # 다중 헤더 행 지원: 숫자가 없는 상단 헤더 행들을 열 단위로 병합하고 첫 수치 데이터 행부터 본문으로 사용!
        data_start = 1
        while data_start < len(rows) - 1 and not any(re.search(r"\d+(?:\.\d+)?", c) for c in rows[data_start]):
            data_start += 1
        max_cols = max(len(r) for r in rows)
        header: List[str] = []
        for ci in range(max_cols):
            parts_h = [rows[ri][ci].lower() for ri in range(data_start) if ci < len(rows[ri]) and rows[ri][ci].strip()]
            header.append(" ".join(parts_h))
        data_rows = rows[data_start:]
        stem_toks = set(tokenize_discourse(parsed.stem))
        # 지문에서 개념 묶음 정의 추출 (예: "the purines, adenine and guanine" 또는 "adenine and guanine are purines" — 문장 전체 + 단/복수 어간 매칭!)
        group_members: Set[str] = set()
        p_sents = split_sentences(parsed.passage)
        stem_stems = {tok[:-1] if (tok.isascii() and tok.endswith("s") and len(tok) >= 5) else tok for tok in stem_toks}
        for tok in (stem_toks | stem_stems):
            if len(tok) < 4:
                continue
            pat_t = re.compile(rf"\b{re.escape(tok)}s?\b", flags=re.I) if tok.isascii() else re.compile(re.escape(tok))
            for st in p_sents:
                if not pat_t.search(st):
                    continue
                # 대조 접속어·반대 열거 기준으로 해당 개념이 포함된 절만 분리!
                sub_clauses = re.split(
                    r"\b(?:while|whereas|unlike|except|but|however)\b|,\s*and\s+(?:the\s+other|conversely|in\s+contrast|by\s+contrast)",
                    st,
                    flags=re.I,
                )
                for sub in sub_clauses:
                    if pat_t.search(sub):
                        group_members.update(tokenize_discourse(sub))

        # 대상 행 선택 (질문 고유 어근이 가장 많이 겹치는 행)
        best_row: Optional[List[str]] = None
        best_r_hit = 0
        for row in data_rows:
            r_toks = set(tokenize_discourse(" ".join(row)))
            h = len(r_toks & stem_toks)
            if h > best_r_hit:
                best_r_hit = h
                best_row = row
        if best_row is None or best_r_hit == 0:
            return None

        # 대상 열 값 추출 (질문 또는 지문 정의에서 언급된 열 이름)
        target_nums: List[str] = []
        col_query = stem_toks | group_members
        for col_idx, h_name in enumerate(header):
            if col_idx >= len(best_row):
                continue
            h_toks = set(tokenize_discourse(h_name))
            if h_toks & col_query:
                nums = re.findall(r"\d+(?:\.\d+)?", best_row[col_idx])
                target_nums.extend(nums)

        if not target_nums:
            return None
        target_set = set(target_nums)
        hits: List[Tuple[str, str]] = []
        for ch in choices:
            ct = str(ch.get("text", ""))
            c_nums = set(re.findall(r"\d+(?:\.\d+)?", ct))
            if c_nums and c_nums == target_set:
                hits.append((str(ch.get("key", "")), ct))
        if len(hits) == 1:
            return {
                "choice_key": hits[0][0],
                "answer": hits[0][1],
                "confidence": 0.94,
                "method_tag": "DISCOURSE_TABLE_PROJECTION",
                "detail": f"지문 내장 표 행×열 좌표 대조 일치({', '.join(sorted(target_set))})",
            }
        return None

    # ------------------------------------------------------------------
    # 경로 2: 독립 선지 역정의 공명 + 2-홉 숨은 개체 브리지 (수능 한국사·상식·어문·KMMLU)
    # ------------------------------------------------------------------
    def _is_noisy_media_page(self, page: "ReferencePage", question_text: str) -> bool:
        if _MEDIA_QUESTION_CUE_RE.search(question_text):
            return False
        return bool(_MEDIA_NOISE_TITLE_RE.search(str(getattr(page, "title", "") or "")))

    def _lookup_choice_pages_independent(
        self,
        choice_text: str,
        question_text: str,
    ) -> List[Tuple[str, str, float]]:
        """단일 선지 `C_k`에 대해서만 독립적으로 Tier-1 앵커 + Tier-2 411k 백과사전 문서를 조회한다 (타 선지와 혼합 금지!)."""
        docs: List[Tuple[str, str, float]] = []  # (title, body_text, authority_weight)
        c_clean = re.sub(r"^\([A-E1-5]\)\s*|^[\d①-⑤]\s*[.)]?\s*", "", str(choice_text or "")).strip()
        if len(c_clean) < 2:
            return docs

        # 1) Tier-1 Lean 절대 기준 앵커 우선 확인
        if self.anchor_kernel is not None:
            anc = self.anchor_kernel.lookup_canonical(query_text=c_clean, entity=c_clean)
            if anc is not None:
                docs.append((anc.entity, f"{anc.entity} {anc.canonical_value} {anc.explanation_ko}", 1.25))

        if self.shelf is None or not self.shelf.has_external_books():
            return docs

        # 2) 선지가 짧은 개체명이면 원문 + 조사 제거된 핵심 명사(`c_toks`) 최우선 조회!
        _ko_verb_end = re.compile(r"(?:하였다|하였고|하였|되었다|되었|있었던|있었|했다|했고|한다|된다|이다|였다|하는|되는|했던)$")
        c_toks = [t for t in tokenize_discourse(c_clean) if not _ko_verb_end.search(t)]
        cand_keys: List[str] = []
        if len(c_clean) <= 18 and " " not in c_clean:
            cand_keys.append(c_clean)
        for t in c_toks[:4]:
            if t not in cand_keys:
                cand_keys.append(t)
        # 괄호 안 약어/원어 (`비피(BPMC)` -> `비피`, `BPMC`)
        for sub in re.findall(r"[가-힣A-Za-z0-9]{2,}", c_clean):
            if sub not in cand_keys and sub.lower() not in _KO_STOP_TOKENS and not _ko_verb_end.search(sub):
                cand_keys.append(sub)

        seen_pk: Set[Tuple[str, int]] = set()
        max_keys = 6 if self.max_scale else 4
        max_docs = 6 if self.max_scale else 4
        lim_per_book = 3 if self.max_scale else 2
        for key_str in cand_keys[:max_keys]:
            nk = _norm_key(key_str)
            if len(nk) < 2:
                continue
            for book in self.shelf.books.values():
                if hasattr(book, "lookup_exact_norm"):
                    for pg in book.lookup_exact_norm(nk, limit=lim_per_book):
                        pk = (pg.book_id, pg.page_no)
                        if pk in seen_pk or self._is_noisy_media_page(pg, question_text):
                            continue
                        seen_pk.add(pk)
                        # 정확 표제어 일치 여부에 따른 가중치
                        exact_boost = 1.15 if _norm_key(pg.title) == _norm_key(c_clean) else 0.92
                        docs.append((pg.title, f"{pg.title}. {pg.value}. {pg.passage}", exact_boost))
                if len(docs) >= max_docs:
                    break
            if len(docs) >= max_docs:
                break
        return docs

    def score_reverse_definition_and_2hop_mcq(
        self,
        question_text: str,
        choices: Sequence[Dict[str, Any]],
        is_neg: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """독립 선지 역정의 공명(`Clues ↔ Page(C_k)`) 및 2-홉 숨은 개체 브리지(`Clues → E* ↔ C_k`)로 정답을 추론한다."""
        if self.shelf is None or not self.shelf.has_external_books() or len(choices) < 2:
            return None

        parsed = parse_structured_exam_text(question_text)
        q_full = f"{parsed.stem} {parsed.passage}".strip()
        q_toks = tokenize_discourse(q_full)
        if len(q_toks) < 2:
            return None

        # 질문 단서 토큰 가중치 (긴 고유 어근·역사/과학 용어에 높은 가중치)
        q_set = set(q_toks)
        q_stems = {light_stem_en(t) for t in q_set if t.isascii() and len(t) >= 5}
        q_bigrams = {f"{a} {b}" for a, b in zip(q_toks, q_toks[1:])}
        q_glued_bigrams = {f"{a}{b}" for a, b in zip(q_toks, q_toks[1:]) if len(a) >= 2 and len(b) >= 2}
        q_denom = max(2.0, sum(1.4 if len(t) >= 3 else 1.0 for t in q_set))

        # --- Track A: 독립 선지 역정의 공명 (짧은 개념형 선지 우선) ---
        avg_choice_len = sum(len(str(c.get("text", ""))) for c in choices) / len(choices)
        if avg_choice_len <= 42 and not is_neg:
            rev_scores: List[Tuple[float, str, str, int, str]] = []
            for ch in choices:
                ck = str(ch.get("key", ""))
                ct = str(ch.get("text", ""))
                pages = self._lookup_choice_pages_independent(ct, q_full)
                best_sc = 0.0
                best_hits = 0
                best_title = ""
                for title, body, auth_w in pages:
                    b_toks = set(tokenize_discourse(body))
                    b_stems = {light_stem_en(t) for t in b_toks if t.isascii() and len(t) >= 5}
                    b_low = clean_exam_latex(body).lower()
                    inter = q_set & b_toks
                    w_sum = sum(1.4 if len(t) >= 3 else 1.0 for t in inter)
                    hits = len(inter)
                    for qt in q_set:
                        if qt in inter:
                            continue
                        if len(qt) >= 3 and qt in b_low:
                            w_sum += 0.95
                            hits += 1
                        elif qt.isascii() and light_stem_en(qt) in b_stems:
                            w_sum += 0.95
                            hits += 1
                        elif self.synonym_lexicon is not None and self.synonym_lexicon.matches_synonym_in_set(qt, b_toks, b_stems):
                            w_sum += 0.80
                            hits += 1
                    bg_hit = sum(1 for bg in q_bigrams if bg in b_low) + sum(1 for bg in q_glued_bigrams if bg in b_low)
                    sc = min(1.0, (w_sum / q_denom + 0.14 * min(3, bg_hit)) * auth_w)
                    if sc > best_sc:
                        best_sc = sc
                        best_hits = hits
                        best_title = title
                rev_scores.append((best_sc, ck, ct, best_hits, best_title))

            rev_scores.sort(key=lambda x: (x[0], x[3]), reverse=True)
            top_sc, top_k, top_t, top_h, top_title = rev_scores[0]
            sec_sc = rev_scores[1][0]
            margin = top_sc - sec_sc
            # 역정의 정밀 게이트: 최소 2개 이상 질문 단서가 독립 페이지에 적중 + 뚜렷한 선지 간 마진!
            if top_h >= 2 and top_sc >= 0.36 and margin >= 0.15:
                conf = min(0.95, 0.66 + min(0.18, top_sc * 0.25) + min(0.14, margin * 0.45))
                return {
                    "choice_key": top_k,
                    "answer": top_t,
                    "confidence": conf,
                    "method_tag": "REVERSE_DEF_WAVE_RESONANCE",
                    "detail": f"독립 선지 역정의 공명({top_title}: hits={top_h}, score={top_sc:.2f}, margin={margin:.2f})",
                }

        # --- Track B: 2-홉 숨은 개체 브리지 (`Clues → E* ↔ Choice C_k`) ---
        # 장문 독해 지문(standard >=500자, max_scale >=1200자)은 자족적 지문 문항이므로 외부 2-홉 위키 탐색 생략!
        max_b_len = 1200 if self.max_scale else 500
        if len(parsed.passage) >= max_b_len:
            return None
        _ko_verb_end = re.compile(r"(?:하였다|하였고|하였|되었다|되었|있었던|있었|했다|했고|한다|된다|이다|였다|였다가|하는|되는|했던)$")
        noun_clues = [t for t in q_set if not _ko_verb_end.search(t) and len(t) >= 2]
        n_seeds = 6 if self.max_scale else 4
        clue_seeds = sorted(noun_clues or list(q_set), key=lambda t: (len(t) >= 3, len(t)), reverse=True)[:n_seeds]
        noun_clue_set = set(noun_clues or q_set)
        bridge_cands: Dict[str, Tuple[float, str, int]] = {}  # title -> (score, body, clue_hits)

        def _consider_bridge_page(pg: "ReferencePage", wsc: float) -> None:
            if self._is_noisy_media_page(pg, q_full):
                return
            t_norm = _norm_key(pg.title)
            if len(t_norm) < 2:
                return
            blob = f"{pg.title}. {pg.value}. {pg.passage}"
            b_low = blob.lower()
            b_toks = set(tokenize_discourse(blob))
            chits = sum(1 for qt in noun_clue_set if (qt in b_toks or (len(qt) >= 3 and qt in b_low)))
            if chits < 2:
                return
            bsc = max(0.0, float(wsc)) * 0.28 + min(1.0, chits / 3.0) * 0.72
            prev = bridge_cands.get(pg.title)
            if prev is None or bsc > prev[0]:
                bridge_cands[pg.title] = (bsc, blob, chits)

        # 1) 초고속 O(1) 정확 표제어 인덱스 탐색
        o1_lim = 3 if self.max_scale else 2
        for seed in clue_seeds:
            nk_s = _norm_key(seed)
            if len(nk_s) < 2:
                continue
            for book in self.shelf.books.values():
                if hasattr(book, "lookup_exact_norm"):
                    for pg in book.lookup_exact_norm(nk_s, limit=o1_lim):
                        _consider_bridge_page(pg, 0.75)

        # 2) FTS5/BVH 파동 공명 보강 (`max_scale`에서는 상위 3개 단서 × top_k=4 풀파워 탐색!)
        best_o1 = max((v[0] for v in bridge_cands.values()), default=0.0)
        if self.max_scale or best_o1 < 0.75:
            wave_seeds = clue_seeds[:3] if self.max_scale else clue_seeds[:2]
            wave_k = 4 if self.max_scale else 2
            for seed in wave_seeds:
                for book in self.shelf.books.values():
                    for pg, wsc in book.wave_search(seed, relation="definition", scope="현실", extra_terms=clue_seeds[:4], top_k=wave_k):
                        _consider_bridge_page(pg, float(wsc))

        if not bridge_cands:
            return None

        top_bridges = sorted(bridge_cands.items(), key=lambda kv: (kv[1][0], kv[1][2]), reverse=True)[:2]
        # 상위 브리지 개체 `E*`가 충분한 단서 일치(>=2어근, score>=0.48)를 확보한 경우에만 2-홉 수행!
        if top_bridges[0][1][0] < 0.48:
            return None

        bridge_names = [tb[0] for tb in top_bridges]
        bridge_blobs = [clean_exam_latex(tb[1][1]).lower() for tb in top_bridges]
        bridge_tok_sets = [set(tokenize_discourse(tb[1][1])) for tb in top_bridges]

        hop_scores: List[Tuple[float, str, str, int]] = []
        for ch in choices:
            ck = str(ch.get("key", ""))
            ct = str(ch.get("text", ""))
            c_toks = [t for t in tokenize_discourse(ct) if len(t) >= 2 and not _ko_verb_end.search(t)]
            if not c_toks:
                hop_scores.append((0.0, ck, ct, 0))
                continue
            # Forward hop: Page(E*)가 선지 `C_k`의 핵심 개념을 직접 언급하는가?
            fwd_hits = 0
            fwd_w = 0.0
            for b_low, b_set in zip(bridge_blobs, bridge_tok_sets):
                for tok in c_toks:
                    if tok in b_set or (len(tok) >= 3 and tok in b_low):
                        fwd_hits += 1
                        fwd_w += 1.4 if len(tok) >= 3 else 1.0
            fwd_sc = min(1.0, fwd_w / max(1.5, sum(1.4 if len(t) >= 3 else 1.0 for t in c_toks)))

            # Backward hop: Page(C_k)가 숨은 개체 `E*` 이름을 직접 언급하는가?
            bwd_sc = 0.0
            c_pages = self._lookup_choice_pages_independent(ct, q_full)
            for _, p_body, auth_w in c_pages:
                p_low = clean_exam_latex(p_body).lower()
                for b_name in bridge_names:
                    bn_clean = re.sub(r"\s*\([^)]*\)", "", b_name).strip().lower()
                    if len(bn_clean) >= 2 and bn_clean in p_low:
                        bwd_sc = max(bwd_sc, 0.72 * auth_w)
                        fwd_hits += 1

            total_hop = 0.55 * fwd_sc + 0.45 * bwd_sc
            hop_scores.append((total_hop, ck, ct, fwd_hits))

        if is_neg:
            hop_scores.sort(key=lambda x: (x[0], x[3]))
            best_sc, best_k, best_t, _ = hop_scores[0]
            sec_sc = hop_scores[1][0]
            if max(x[0] for x in hop_scores) >= 0.45 and (sec_sc - best_sc) >= 0.22:
                return {
                    "choice_key": best_k,
                    "answer": best_t,
                    "confidence": min(0.90, 0.65 + (sec_sc - best_sc) * 0.5),
                    "method_tag": "TWO_HOP_BRIDGE_NEG",
                    "detail": f"2-홉 숨은 개체({', '.join(bridge_names)}) 반례 소거(선지 {best_k})",
                }
            return None

        hop_scores.sort(key=lambda x: (x[0], x[3]), reverse=True)
        top_sc, top_k, top_t, top_h = hop_scores[0]
        sec_sc = hop_scores[1][0]
        margin = top_sc - sec_sc
        if top_h >= 1 and top_sc >= 0.42 and margin >= 0.20:
            conf = min(0.94, 0.66 + min(0.16, top_sc * 0.22) + min(0.14, margin * 0.40))
            return {
                "choice_key": top_k,
                "answer": top_t,
                "confidence": conf,
                "method_tag": "TWO_HOP_ENTITY_BRIDGE",
                "detail": f"2-홉 숨은 개체 브리지({', '.join(bridge_names)} → {top_t[:25]}, score={top_sc:.2f}, margin={margin:.2f})",
            }
        return None
