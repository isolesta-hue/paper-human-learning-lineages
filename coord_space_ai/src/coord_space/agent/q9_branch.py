r"""Stage 4B-2: `Q9-Branch` — 다미 1판 유산 이식 (병렬 가지 뻗기 · 연속 반감 가지치기 · 유계 끈기 · 방법 층 공책).

다미 1판(`helix_gold/run_branching5.py`, 발견 36 · 48 · 50 · 67 · 69)에서 100-시드 실증으로 검증된
3대 핵심 탐색 원리를 다미 4판(Helix `0% Attention · 0-BP · D139`)의 추론 제어 루프(`Q9`)로 이식한다:

  1. **병렬 가지 뻗기 (`Branching` in `D139`-Isolated `SELF_SIM::*`)**:
     - 기존 단일 직선 `Q9`가 막히거나 O/X 피드백에서 `X`를 받았을 때,
       본체 `.helixmem`을 단 `0%`도 오염시키지 않는 격리 작업판에서 4종의 이질 추론 가지를 동시 전개한다:
         * `direct_wave_sonar` (직접 파동 기억 + `Prim` 확장 섬)
         * `cross_camera_analogy` (다중 관점 카메라 전환 + 관계/한·영 교차 탐색)
         * `locked_encyclopedia_v5` (고정 오프라인 백과사전 v5 제목·본문·키워드 파동 정독)
         * `coord_math_and_elimination` (3D 좌표·물리·수식 계산 & 선지 반례 소거법)

  2. **연속 반감 가지치기 (`Successive Halving / Hyperband Pruning`, 발견 67)**:
     - 모든 가지를 처음부터 깊이 돌리지 않고 **Rung-1 경량 탐사**로 각 가지의 공명 근거·구조 적합도를 빠르게 계측한다.
     - 모순 발생, 근거 부족(`score <= 0.05`), 또는 이전 O/X 라운드에서 이미 `X`로 기각된 답안을 내놓는 가지는 즉시 절단하고,
       생존 가지 중 상위 절반(`ceil(N/2)`)만 **Rung-2 심화 탐색**으로 승격해 연산을 절감한다.
     - *(다미 1판 발견 67 정직 계승: 성과 `+0.000`으로 기각된 `sh+incubate` 부화 백그라운드 실행은 도입하지 않음!)*

  3. **유계 끈기 (`Bounded Persistence`) & 방법 층 공책 (`MethodNotebook`, 발견 36 · 50)**:
     - 외부 채점기가 정답을 알려주지 않고 **오직 `O`(정답) / `X`(오답)만 제공하는 조건**에서,
       `X` 판정을 받으면 기각된 답안·실패 경로를 봉쇄하고 남은/대안 가지로 최대 `max_rounds`까지 끈기 있게 재탐색한다.
     - **환각 방지 불변식**: 모든 가지의 근거 신뢰도가 통과선 미만이면 억지 추측 대신 정직하게 `ASK_EXTERNAL`로 기권한다.
     - **반(反)-굿하트 방법 공책**: 자기 채점이 아닌 **외부 검증 `O`/`X` 결과만**으로 `(문제 유형 → 성공 전략)` 승률을 기록해
       미학습 유사 문제에서 유망 가지를 Rung-1부터 우선 배치한다.
"""

from __future__ import annotations

import ast
import math
import operator
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, TYPE_CHECKING

import numpy as np

from ..compute_backend import get_compute_backend
from ..curriculum.document_mechanic_arena import DocumentMechanicThinkingEngine
from ..encoder.animated_coord_simulator import AnimatedCoordinateSimulator, CoordAnimationTrace
from ..encoder.bidirectional_encoder import HelixBidirectionalEncoder
from ..encoder.discourse_coord_encoder import HelixDiscourseCoordEncoder, clean_exam_latex
from ..encoder.exam_sheet_spatial_learner import ExamSheetCoordinateLearner, ExamSheetSpatialMap
from ..encoder.formal_case_logic_engine import FormalCaseLogicEngine
from ..encoder.semantic_wave_field import DistributionalSemanticWaveField
from ..encoder.signal_wave_jepa import SignalWaveJEPACortex
from .socratic_inquiry import SocraticSelfInquiryEngine
from ..geomath import (
    GeoBoardSnapshot,
    HelixGeoMathReasoner,
    HelixScienceWorld,
)
from ..space import CoordinateSpace
from ..world3a.external_library import ExternalReferenceShelf, ReferencePage
from .synonym_wave_lexicon import HelixSynonymWaveLexicon, get_default_synonym_lexicon
from .threshold_calibrator import ThresholdAutoCalibrator
from .unified_agent import HelixUnifiedAgent

if TYPE_CHECKING:
    from .living_runtime import HelixLivingRuntime

BRANCH_STRATEGIES: Tuple[str, ...] = (
    "direct_wave_sonar",
    "cross_camera_analogy",
    "locked_encyclopedia_v5",
    "coord_math_and_elimination",
)

_NEGATION_MARKERS: Tuple[str, ...] = (
    "옳지 않은",
    "적절하지 않은",
    "틀린 것",
    "아닌 것",
    "거리가 먼",
    "제외한",
    "not true",
    "except",
    "least likely",
    "incorrect",
)

# 다면(Multi-Facet) 백과·개념 관계: 동일 개체에 보완 문장 2개 이상이 쌓여도 모순이 아닌 풍부한 지식!
# 반면 단일 상태 관계(`location`, `possession`, `moral`)는 기존대로 엄격한 충돌 기권(`ABSTAIN_CONFLICT`) 유지!
_CONCEPTUAL_MULTI_FACET_RELATIONS: Tuple[str, ...] = (
    "definition",
    "property",
    "en_gloss",
    "cause",
    "part_of",
    "comparison",
    "condition_if",
)

# 한국어 교과 복합어 띄어쓰기·동의 표제어 정규화 그룹 (표기 변형으로 인한 억울한 기권 방지)
_CONCEPT_ALIAS_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("삼권분립", "권력분립", "권력 분립"),
    ("피타고라스", "피타고라스정리", "피타고라스 정리"),
    ("일차방정식", "일차 방정식"),
    ("이차함수", "이차 함수"),
    ("죄형법정주의", "죄형 법정주의"),
    ("기회비용", "기회 비용"),
    ("외부효과", "외부 효과"),
    ("도플러효과", "도플러 효과"),
    ("광전효과", "광전 효과"),
    ("게임이론", "게임 이론"),
    ("자연선택", "자연 선택"),
    ("산업혁명", "산업 혁명"),
    ("상대성이론", "상대성 이론"),
    ("뉴턴의제2법칙", "뉴턴의 제2법칙", "뉴턴 운동 법칙"),
    ("옴의법칙", "옴의 법칙"),
)

_ALIAS_NORM_MAP: Dict[str, Tuple[str, ...]] = {}
for _grp in _CONCEPT_ALIAS_GROUPS:
    _norms = tuple(re.sub(r"\s+", "", g).lower() for g in _grp)
    for _n in _norms:
        _ALIAS_NORM_MAP[_n] = _norms


_ANTONYM_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("증가", "감소"),
    ("상승", "하락"),
    ("비례", "반비례"),
    ("확대", "축소"),
    ("강화", "약화"),
    ("유리", "불리"),
    ("가능", "불가능"),
    ("허용", "금지"),
    ("의무", "금지"),
    ("찬성", "반대"),
    ("직접", "간접"),
    ("높", "낮"),
    ("크", "작"),
    ("많", "적"),
    ("increase", "decrease"),
    ("higher", "lower"),
    ("greater", "less"),
    ("true", "false"),
    ("valid", "invalid"),
)

_NEG_PROP_MARKERS: Tuple[str, ...] = (
    "않는다", "않았다", "않다", "없다", "아니다", "아니라", "못한다", "불가능", "금지", "제외", "무효", "위반",
    "부정", "버리", "거부", "배제",
    "not ", "never ", "cannot ", "no ", "neither ", "without ", "invalid", "prohibit", "reject", "deny",
    "refuse", "fail to", "fails to", "failed to", "lack of", "lacks ",
)


def _clean_question_stem(question_text: str) -> str:
    """수능·HAE-RAE 문항 말미에 내장된 `### 선택지:` / `### 정답:` 블록을 제거해 자기-에코 오염을 차단한다."""
    q = str(question_text or "")
    q = re.split(r"###\s*(?:선택지|정답)\s*[:：]?", q, maxsplit=1)[0]
    return q.strip()


def _light_stem_en(tok: str) -> str:
    """영어 굴절 어미를 경량 정규화해 SAT Reading 지문-선지 어근 정렬을 높인다."""
    t = tok.lower()
    if len(t) < 5 or not re.fullmatch(r"[a-z]+", t):
        return t
    for suf in ("ations", "ation", "ments", "ment", "ings", "ing", "ities", "ity", "ness", "less", "able", "ible", "fully", "ally", "ied", "ies", "ed", "es", "ly", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            if suf in ("ied", "ies"):
                return t[: -len(suf)] + "y"
            return t[: -len(suf)]
    return t


def _split_evidence_sentences(text: str) -> List[str]:
    """지문·백과사전 텍스트를 문장 단위로 정교하게 분리한다."""
    s = re.sub(r"\\(?:quad|qquad|text\{[^}]*\}|left|right|hline|begin\{[^}]*\}|end\{[^}]*\})\s*", " ", str(text or ""))
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return []
    parts = re.split(r"(?<=[.!?다요])\s+|\n+", s)
    return [p.strip() for p in parts if len(p.strip()) >= 8]


def _extract_embedded_passage_and_stem(question_text: str) -> Tuple[str, str]:
    """수능·KMMLU·SAT 문제에서 `(내장 근거 지문, 실제 질문 핵심문)`을 분리한다 (`<보기>`·`### 선택지` 미검증 문구 제외!)."""
    q = _clean_question_stem(question_text)
    if not q:
        return "", ""

    # 1) `<보기>` 섹션 헤더(단, 문장 속 `<보기>에서/의/중`은 제외!) 또는 단일행 `ㄱ.` 진술 시작 이전만 근거 지문 후보로 허용!
    q_no_bogi = re.split(
        r"<\s*보\s*기\s*>(?!\s*(?:에서|의|에|를|와|과|중))|(?:^|[\n\s.\-－—:：,)\]])[\(\[]?ㄱ[\)\]]?\s*[\.\:\)\-]",
        q,
        maxsplit=1,
    )[0].strip()

    # 1a-0) 수능 국어독해 `### 지문:` ... `### 질문:` 형식 (117문항!)
    m_jimun = re.search(r"###\s*지문\s*[:：]?\s*(.+)", q_no_bogi, flags=re.S)
    if m_jimun:
        after_j = m_jimun.group(1)
        m_qj = re.search(r"###\s*질문\s*[:：]?\s*(.+)", after_j, flags=re.S)
        if m_qj:
            return clean_exam_latex(after_j[: m_qj.start()].strip()), clean_exam_latex(m_qj.group(1).strip())
        stem_before_j = q_no_bogi[: m_jimun.start()].strip()
        return clean_exam_latex(after_j.strip()), clean_exam_latex(stem_before_j or q_no_bogi)

    # 1a) 수능/HAE-RAE `### 참고:` 형식 (`<보기>` 뒤에 `### 참고:`가 배치된 경우에도 원문 근거 지문을 온전히 추출!)
    m_ref = re.search(r"###\s*참고\s*[:：]?\s*(.+)", q, flags=re.S)
    if m_ref:
        stem_before = q_no_bogi[: m_ref.start()].strip() if m_ref.start() < len(q_no_bogi) else q_no_bogi
        body = re.split(
            r"###\s*(?:질문|보기|정답|선택지)|<\s*보\s*기\s*>(?!\s*(?:에서|의|에|를|와|과|중))",
            m_ref.group(1),
            maxsplit=1,
        )[0].strip()
        return clean_exam_latex(body), clean_exam_latex(stem_before or q_no_bogi)

    # 1b) AGIEval SAT Reading 형식: `<장문 지문> Q: <질문>`
    q_matches = list(re.finditer(r"(?:^|[\n\s.\"'\]\}])Q\s*:\s*", q_no_bogi))
    if q_matches:
        last_q = q_matches[-1]
        passage_part = q_no_bogi[: last_q.start()].strip()
        stem_part = q_no_bogi[last_q.end() :].strip()
        if len(passage_part) >= 120:
            return passage_part, stem_part

    # 1c) `<보기>` / `ㄱ.` 진술 앞에 사료·사례 인용이 붙은 KMMLU/수능 형식 (`이 근행이 ... 매소성 ... -삼국사기- ㄱ. ...`)
    if len(q_no_bogi) < len(q) - 10 and len(q_no_bogi) >= 45:
        return q_no_bogi, q_no_bogi

    # 1d) 일반 다중 줄 긴 지문: 마지막 질문 문장 앞부분을 문맥 근거로 활용
    if len(q_no_bogi) >= 180:
        lines = [ln.strip() for ln in q_no_bogi.splitlines() if ln.strip()]
        if len(lines) >= 3:
            return "\n".join(lines[:-1]), lines[-1]
    return "", q_no_bogi


def _extract_embedded_passage(question_text: str) -> str:
    """하위 호환 래퍼: 내장 지문 본문만 반환한다."""
    passage, _ = _extract_embedded_passage_and_stem(question_text)
    return passage


def _parse_labeled_statements(
    question_text: str,
    choices: Sequence[Dict[str, Any]],
) -> Optional[Tuple[Dict[str, str], Dict[str, Set[str]]]]:
    """수능·KMMLU `<보기> ㄱ·ㄴ·ㄷ·ㄹ` 또는 `갑·을·병·정` 조합형 문항의 다중행/단일행 진술을 모두 정밀 파싱한다."""
    if not choices:
        return None
    label_sets = [
        ("ㄱ", "ㄴ", "ㄷ", "ㄹ", "ㅁ"),
        ("갑", "을", "병", "정", "무"),
        ("가", "나", "다", "라", "마"),
        ("A", "B", "C", "D", "E"),
    ]
    q_clean = _clean_question_stem(question_text)
    for lset in label_sets:
        choice_labels: Dict[str, Set[str]] = {}
        valid_choice_cnt = 0
        for ch in choices:
            ck = str(ch.get("key", ""))
            ct = str(ch.get("text", "")).strip()
            cleaned = re.sub(r"[\s,·ㆍ/()\[\]\.\-]+", "", ct)
            if cleaned and all(ch_c in lset for ch_c in cleaned) and 1 <= len(cleaned) <= 4:
                choice_labels[ck] = set(cleaned)
                valid_choice_cnt += 1
        if valid_choice_cnt < max(3, len(choices) - 1):
            continue

        # `<보기>` 섹션 헤더(단, 질문 속 `<보기>에서/의/중`은 제외!) 이후 ~ `### 참고:` 직전 영역에서 우선 탐색
        m_bogi = re.search(r"<\s*보\s*기\s*>(?!\s*(?:에서|의|에|를|와|과|중))", q_clean)
        scan_region = q_clean[m_bogi.end() :] if m_bogi else q_clean
        scan_region = re.split(r"###\s*(?:참고|지문|선택지|정답)", scan_region, maxsplit=1)[0]

        joined_l = "".join(lset)
        if lset[0] == "ㄱ":
            # 다중행(`ㄱ. ...`)과 단일행(`-삼국사기-ㄱ. ... .ㄴ. ... .ㄷ. ... .ㄹ . ...`) 모두 지원!
            pat = re.compile(rf"(?:^|[\n\s.\-－—:：,)\]])[\(\[]?([{joined_l}])[\)\]]?\s*[\.\:\)\-]\s*")
        elif lset[0] == "갑":
            pat = re.compile(rf"(?:^|[\n\s])[\(\[]?([{joined_l}])[\)\]]?\s*[\:\)\-]\s*")
        else:
            pat = re.compile(rf"(?:^|[\n\s])[\(\[]([{joined_l}])[\)\]]\s*[\.\:\)\-]?\s*")

        matches = list(pat.finditer(scan_region))
        if len(matches) < 2 and m_bogi:
            matches = list(pat.finditer(q_clean))
            scan_region = q_clean

        stmts: Dict[str, str] = {}
        for idx, m in enumerate(matches):
            lbl = m.group(1)
            start = m.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(scan_region)
            body = re.sub(r"\s+", " ", scan_region[start:end]).strip(" .·-\n\t")
            if len(body) >= 5 and lbl not in stmts:
                stmts[lbl] = body
        if len(stmts) >= 2:
            return stmts, choice_labels
    return None


def _score_proposition_against_sentences(
    prop_text: str,
    ev_sentences: Sequence[str],
    ev_token_sets: Sequence[Set[str]],
    ev_lows: Sequence[str],
    focus_terms: Optional[Set[str]] = None,
    token_weights: Optional[Dict[str, float]] = None,
    ev_stem_sets: Optional[Sequence[Set[str]]] = None,
    synonym_lexicon: Optional[HelixSynonymWaveLexicon] = None,
) -> Tuple[float, int, str]:
    """단일 진술/선지를 근거 문장들과 문장-단위 공출현 + 유의어·환언 파동 일치 + 극성(부정·반의어) 정렬로 채점한다."""
    p_low = str(prop_text or "").lower()
    p_terms = [t.lower() for t in _tokenize_terms(prop_text)]
    if not p_terms or not ev_sentences:
        return 0.0, 0, ""
    p_set = set(p_terms)
    p_neg = any(nm in p_low for nm in _NEG_PROP_MARKERS)

    best_abs = 0.0
    best_signed = 0.0
    best_hits = 0
    best_note = ""

    def _tw(tok: str) -> float:
        base = 1.35 if len(tok) >= 4 else 1.0
        if token_weights is not None:
            return base * float(token_weights.get(tok, 1.0))
        return base

    denom = max(1.0, sum(_tw(t) for t in p_set))
    f_terms = focus_terms or set()
    p_en_stems = {pt: _light_stem_en(pt) for pt in p_set if pt.isascii() and len(pt) >= 5}

    for idx_s, (s_txt, s_set, s_low) in enumerate(zip(ev_sentences, ev_token_sets, ev_lows)):
        if not s_set:
            continue
        inter = p_set & s_set
        stem_hits = 0.0
        sub_hits = 0.0
        syn_hits = 0.0
        syn_cnt = 0
        s_stems = ev_stem_sets[idx_s] if ev_stem_sets is not None else None
        for pt in p_set:
            if pt in inter:
                continue
            ps = p_en_stems.get(pt)
            if ps is not None and ps != pt and s_stems is not None and ps in s_stems:
                stem_hits += 0.90 * _tw(pt)
            elif len(pt) >= 3 and pt in s_low:
                sub_hits += 0.75 * _tw(pt)
            elif synonym_lexicon is not None and (
                synonym_lexicon.matches_synonym_in_set(pt, s_set, s_stems)
                or (ps is not None and ps != pt and (
                    synonym_lexicon.matches_synonym_in_set(ps, s_set, s_stems)
                    or synonym_lexicon.matches_synonym_in_set(ps + "e", s_set, s_stems)
                ))
            ):
                syn_hits += 0.78 * _tw(pt)
                syn_cnt += 1

        raw_cnt = len(inter) + (1.0 if stem_hits >= 0.8 else 0.0) + (1.0 if sub_hits >= 0.7 else 0.0) + syn_cnt * 0.85
        if raw_cnt < 1.0:
            continue
        weighted_hit = sum(_tw(t) for t in inter) + stem_hits + sub_hits + syn_hits
        ov = min(1.0, weighted_hit / denom)
        if ov < 0.22:
            continue

        # 연속 2-어근 구절 일치 보너스 (우연한 단일 단어 겹침 대비 정밀 구문 우대)
        bigram_bonus = 0.0
        if len(p_terms) >= 2:
            matched_seq = [t for t in p_terms if (t in inter or (len(t) >= 3 and t in s_low))]
            if len(matched_seq) >= 2:
                for a_t, b_t in zip(matched_seq, matched_seq[1:]):
                    if f"{a_t} {b_t}" in s_low or f"{a_t}{b_t}" in s_low:
                        bigram_bonus = 0.10
                        break

        # 질문 초점 문장 가중 (장문 SAT/수능 지문에서 질문이 가리키는 핵심 문장 우대!)
        focus_mult = 1.0
        if f_terms:
            f_hit = len(f_terms & s_set)
            if f_hit >= 1:
                focus_mult = 1.0 + min(0.28, 0.12 * f_hit)
        ov_eff = min(1.0, (ov + bigram_bonus) * focus_mult)

        # 극성 및 반의어 충돌 판별 (내장 쌍 + 유의어/반의어 파동 사전 동시 점검!)
        s_neg = any(nm in s_low for nm in _NEG_PROP_MARKERS)
        antonym_clash = False
        for a, b in _ANTONYM_PAIRS:
            if (a in p_low and b in s_low and a not in s_low) or (b in p_low and a in s_low and b not in s_low):
                antonym_clash = True
                break
        if not antonym_clash and synonym_lexicon is not None:
            antonym_clash = synonym_lexicon.has_antonym_clash(p_set, s_set)
        flipped = (p_neg != s_neg) ^ antonym_clash
        signed = -ov_eff * 0.92 if (flipped and raw_cnt >= 1.75) else (ov_eff * (1.0 if not flipped else 0.35))
        if abs(signed) > best_abs:
            best_abs = abs(signed)
            best_signed = signed
            best_hits = int(round(max(len(inter), raw_cnt)))
            best_note = f"{'반박' if signed < 0 else '지지'}({best_hits}어근, syn={syn_cnt}, ov={ov_eff:.2f})"

    return best_signed, best_hits, best_note


def _norm_key(text: str) -> str:
    """공백·대소문자를 제거한 결정론적 정규화 키."""
    return re.sub(r"\s+", "", str(text or "")).lower()


def _choices_are_math_only(choices: Optional[Sequence[Dict[str, Any]]]) -> bool:
    """선지 대부분이 숫자·좌표쌍·LaTeX 수식만으로 이루어진 수리 문항인지 판별한다 (어휘 추측 환각 차단용)."""
    if not choices or len(choices) < 2:
        return False
    math_cnt = 0
    for ch in choices:
        ct = str(ch.get("text", "")).strip()
        if not ct:
            continue
        stripped = re.sub(r"\\(?:quad|qquad|left|right|frac|dfrac|sqrt|pi)\b", "", ct)
        if re.fullmatch(r"[\s\$0-9+\-*/^=().,<>≤≥%|{}\\]+", stripped):
            math_cnt += 1
            continue
        if len(ct) <= 44 and ("$" in ct or "\\" in ct or re.fullmatch(r"[\s0-9a-zA-Z+\-*/^=().,<>≤≥%|]+", ct)):
            prose_words = re.findall(r"[A-Za-z]{4,}|[가-힣]{2,}", re.sub(r"\\[a-zA-Z]+", " ", ct))
            if len(prose_words) <= 1:
                math_cnt += 1
    return math_cnt >= max(2, len(choices) - 1)


def _has_explicit_math_cue(question_text: str, math_spec: Optional[Dict[str, Any]] = None) -> bool:
    """질문이 개념 정의가 아니라 실제 수치·방정식·좌표 계산을 요구하는지 판별한다."""
    if math_spec is not None:
        return True
    q = str(question_text or "").lower()
    if not q:
        return False
    # 순수 기호·LaTeX·방정식 구조는 숫자 유무와 관계없이 수리 단서로 인정
    if re.search(
        r"(?:-?\d*\s*x\s*[+\-=]\s*-?\d+)|[fghpsd]\s*\(\s*[a-z0-9\-]+\s*\)\s*=|\$\$|\\d?frac|\\sqrt|\\begin\{(?:array|aligned|tabular|pmatrix|bmatrix|vmatrix)\}|"
        r"in\s+terms\s+of|equivalent\s+to|equivalent\s+form|system\s+of\s+(?:equations|inequalities)|solution\s*\(\s*x\s*,\s*y\s*\)|[xy]-coordinate|"
        r"true\s+for\s+all|no\s+value\s+of|no\s+solution|infinitely\s+many\s+solutions|interior\s+of\s+the\s+circle|at\s+this\s+rate|"
        r"passes\s+through\s+the\s+origin|perpendicular|vertex|exponential|polynomial|\d+\s*[+\-*/×÷^]\s*\d+|\\int|∫|\\lim|\\sin|\\cos|\\tan|"
        r"sum\s+of\s+the\s+(?:solutions|roots)|product\s+of\s+the\s+(?:solutions|roots)|determinant|eigenvalue|행렬식|고유값|이항분포|중근|실근을\s*갖지|"
        r"신뢰구간|confidence\s+interval|임의의\s*실수.{0,24}0|모든\s*실수.{0,24}0|항상\s*(?:증가|감소)|has\s+roots|"
        r"\bi\s+and\s+ii\s+only\b|\bi\s+only\b|\bii\s+only\b",
        q,
    ):
        return True
    # 물리·화학·도형·문장제 수리 단어는 실제 수치(`\d`)가 함께 등장할 때만 수치 계산으로 라우팅 (순수 개념 정의 질문 보호!)
    if re.search(r"\d", q) and re.search(
        r"area\s+of.*triangle|midpoint|radius|diameter|radian|arc\s+length|sector|polygon|pentagon|hexagon|octagon|interior\s+angle|inequality|hit\s+the\s+ground|maximum\s+height|"
        r"cone|cylinder|sphere|increased\s+by|decreased\s+by|rate\s+of|twice|left\s+over|sells\s+for|additional|margin\s+of\s+error|linear\s+function|meaning\s+of|"
        r"per\s+hour|milliliters|newtons|equilibrium|weight\s+on|proportional|"
        r"빗변|hypotenuse|미분계수|접선|slope\s+of|자유\s*낙하|포물선|연직|반사벽|직선.{0,30}거리|삼각형.{0,20}넓이|정규분포|주사위|빈\s*주머니|연립방정식|등차수열|등비수열|항등식|나머지|수열|최솟값|최댓값|실근|수직|할인|배송비|"
        r"일대일대응|역함수|치역과\s*공역|짝수|홀수|곡선|"
        r"몰\s*농도|몰랄\s*농도|이온화\s*상수|이온화\s*평형|해리\s*상수|pka|ksp|용해도\s*곱|원자량|완전히\s*연소|완전\s*연소|비중|열평형|평형\s*온도|충돌|합성\s*저항|등가\s*저항|직렬|병렬|파속|진동수|파장|"
        r"m/s|m/s\^?2|\d+\s*kg|\d+\s*n(?![a-z])|\d+\s*hz|\d+\s*(?:ω|ohm|옴)|\d+\s*(?:°c|℃)|molarity|molality|projectile|resistor|circuit|wavelength|thermal\s+equilibrium",
        q,
    ):
        return True
    return False


def _rank_and_synthesize_concept_facts(
    facts: Sequence[str],
    question_text: str,
    rejected_answers: Set[str],
    max_combined_len: int = 240,
) -> Optional[Tuple[str, float, str]]:
    """다중 보완 개념 사실들을 질문 초점(왜/원리/핵심/역할)에 맞춰 순위화·결합한다 (환각 0%, 원문 보존)."""
    cands = [str(f).strip() for f in facts if str(f).strip() and str(f).strip() not in rejected_answers]
    if not cands:
        return None
    # 중복 제거(순서 보존)
    uniq: List[str] = []
    seen_low: Set[str] = set()
    for c in cands:
        cl = c.lower()
        if cl not in seen_low:
            seen_low.add(cl)
            uniq.append(c)
    if len(uniq) == 1:
        return uniq[0], 0.84, "단일 개념 사실 확인"

    q_low = str(question_text or "").lower()
    q_terms = [t.lower() for t in _tokenize_terms(question_text)]
    wants_why = any(k in q_low for k in ("왜", "이유", "생기", "원인", "원리", "핵심", "역할", "어떻게", "why", "how", "role", "principle"))
    mechanism_cues = (
        "때문", "통해", "의해", "원리", "과정", "현상", "법칙", "규칙", "시스템", "작용", "전파", "진동",
        "굴절", "반사", "분산", "빛", "견제", "균형", "입법", "행정", "사법", "포기", "대안", "가치",
        "최대", "행복", "효용", "기본 단위", "생명", "빗변", "제곱", "내각", "180", "촉매", "에너지",
        "process", "principle", "defined", "forgone", "alternative", "survival", "maintain", "supreme",
    )
    trivia_cues = ("1665년", "19세기", "라틴어", "어원", "수도사", "최초로 발견", "일반화할 수 있다", "명명되었다")

    scored: List[Tuple[float, int, str]] = []
    for idx, txt in enumerate(uniq):
        tl = txt.lower()
        sc = 0.0
        # 1) 표제어 공식 앵커(첫 저장 문장)는 기본 신뢰 가점
        if idx == 0:
            sc += 0.32
        # 2) 질문 토큰 일치도
        hits = sum(1 for t in q_terms if len(t) >= 2 and t in tl)
        sc += min(0.45, hits * 0.14)
        # 3) 원리·인과·핵심 개념어 가점
        mech_hits = sum(1 for m in mechanism_cues if m in tl)
        sc += min(0.55, mech_hits * (0.18 if wants_why else 0.10))
        # 4) 순수 연도·어원·곁가지 문장은 질문이 원리/핵심을 물을 때 감점
        if wants_why and any(tr in tl for tr in trivia_cues) and mech_hits == 0:
            sc -= 0.25
        # 5) 적정 정보 밀도 (너무 짧지 않은 설명 문장 우대)
        if 25 <= len(txt) <= 180:
            sc += 0.12
        scored.append((sc, -idx, txt))

    scored.sort(reverse=True)
    top1 = scored[0][2]
    # 보완 합성: 2순위 사실이 1순위와 겹치지 않는 추가 원리·키워드를 담고 있으면 자연스럽게 2문장으로 결합!
    best_combined = top1
    if len(scored) >= 2 and len(top1) < 155:
        top1_terms = set(t.lower() for t in _tokenize_terms(top1))
        for _, _, cand2 in scored[1:4]:
            if cand2 in top1 or top1 in cand2:
                continue
            c2_terms = set(t.lower() for t in _tokenize_terms(cand2))
            novel = len(c2_terms - top1_terms)
            if novel >= 2 and (len(top1) + len(cand2) + 1) <= max_combined_len:
                sep = " " if top1.endswith((".", "!", "?")) else ". "
                best_combined = f"{top1}{sep}{cand2}"
                break

    if best_combined in rejected_answers:
        for _, _, alt in scored:
            if alt not in rejected_answers:
                return alt, 0.80, "대안 보완 사실 채택"
        return None
    return best_combined, 0.87, f"다면 보완 개념 합성({len(uniq)}건 중 초점 최적 결합)"

_SAFE_BINOPS: Dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_SAFE_UNARYOPS: Dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval_arithmetic(expr: str) -> Optional[float]:
    """외부 `eval` 없이 순수 AST 화이트리스트로 안전한 산술 수식만 계산한다."""
    s = str(expr or "").strip().replace("^", "**").replace("×", "*").replace("÷", "/")
    if not s or len(s) > 80:
        return None
    if not re.fullmatch(r"[0-9.\s+\-*/()]+", s):
        return None
    try:
        node = ast.parse(s, mode="eval").body
    except SyntaxError:
        return None

    def _eval(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_UNARYOPS:
            return _SAFE_UNARYOPS[type(n.op)](_eval(n.operand))
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_BINOPS:
            lv, rv = _eval(n.left), _eval(n.right)
            if isinstance(n.op, ast.Pow) and abs(rv) > 12:
                raise ValueError("exponent too large")
            if isinstance(n.op, (ast.Div, ast.FloorDiv, ast.Mod)) and abs(rv) < 1e-12:
                raise ZeroDivisionError()
            return _SAFE_BINOPS[type(n.op)](lv, rv)
        raise ValueError("disallowed ast node")

    try:
        val = _eval(node)
        if not math.isfinite(val):
            return None
        return float(val)
    except Exception:
        return None


def _tokenize_terms(text: str) -> List[str]:
    """한국어/영어 질의·지문에서 2글자 이상 의미 어근 토큰을 경량 추출한다."""
    raw = re.findall(r"[가-힣]{2,}|[A-Za-z][A-Za-z0-9_'-]{2,}|[0-9]+(?:\.[0-9]+)?", str(text or ""))
    stop = {
        "무엇", "어디", "어느", "다음", "대한", "설명", "으로", "에서", "이다", "있다", "없는", "않은",
        "가장", "적절한", "옳은", "보기", "경우", "때문", "통해", "위해", "the", "and", "that", "this",
        "with", "from", "which", "what", "when", "where", "are", "was", "were", "have", "has", "for",
    }
    out: List[str] = []
    seen: Set[str] = set()
    for tok in raw:
        t = tok
        # 간단한 한국어 조사 제거
        if re.fullmatch(r"[가-힣]+", t) and len(t) >= 3:
            for suf in ("에서는", "으로는", "에서", "으로", "에게", "까지", "부터", "은", "는", "이", "가", "을", "를", "의", "에", "로", "와", "과", "도"):
                if t.endswith(suf) and len(t) - len(suf) >= 2:
                    t = t[: -len(suf)]
                    break
        tl = t.lower()
        if tl not in stop and tl not in seen:
            seen.add(tl)
            out.append(t)
    return out


def _format_number_clean(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.4f}".rstrip("0").rstrip(".")


def _solve_coord_or_math_problem(
    question_text: str,
    math_spec: Optional[Dict[str, Any]] = None,
) -> Optional[Tuple[str, float, str]]:
    """3D `CoordinateSpace` 물리/기하 및 안전한 대수/미적분/산술 계산기 (치팅 0%, 실제 계산!)."""
    # 1) 구조화된 좌표·물리 문제 명세 (`math_spec`)
    if isinstance(math_spec, dict) and math_spec.get("kind"):
        kind = str(math_spec["kind"])
        if kind == "poly_derivative":
            # f(x) = a*x^2 + b*x + c -> f'(x0) via CoordinateSpace 2-point symmetric finite difference!
            a = float(math_spec.get("a", 0.0))
            b = float(math_spec.get("b", 0.0))
            c = float(math_spec.get("c", 0.0))
            x0 = float(math_spec["x0"])
            h = 1e-4
            f = lambda x: a * (x ** 2) + b * x + c
            slope = (f(x0 + h) - f(x0 - h)) / (2.0 * h)
            return _format_number_clean(slope), 0.96, f"좌표 수치 미분 f'({x0})={_format_number_clean(slope)}"
        if kind == "pythagoras":
            s1, s2 = float(math_spec["a"]), float(math_spec["b"])
            space = CoordinateSpace(bounds=(20, 20, 20))
            p0 = space.add_particle("O", (0.0, 0.0, 0.0))
            p1 = space.add_particle("P", (s1, s2, 0.0))
            hyp = float(p0.distance_to(p1))
            return _format_number_clean(hyp), 0.97, f"3D CoordinateSpace 입자 거리 sqrt({s1}^2+{s2}^2)={_format_number_clean(hyp)}"
        if kind == "ricochet_x":
            sx, sy = float(math_spec["sx"]), float(math_spec["sy"])
            tx, ty = float(math_spec["tx"]), float(math_spec["ty"])
            wy = float(math_spec["wall_y"])
            # 거울상 반사점 계산: ty_mirror = 2*wy - ty
            ty_m = 2.0 * wy - ty
            t_hit = (wy - sy) / max(1e-9, (ty_m - sy))
            bx = sx + t_hit * (tx - sx)
            return _format_number_clean(bx), 0.96, f"거울상 반사벽 y={wy} 교점 x={_format_number_clean(bx)}"
        if kind == "gravity_drop_time":
            # h = 0.5 * g * t^2 -> t = sqrt(2h / g)
            h_val = float(math_spec["height"])
            g_val = float(math_spec.get("g", 9.8))
            t_fall = math.sqrt(max(0.0, 2.0 * h_val / max(1e-9, g_val)))
            return _format_number_clean(t_fall), 0.95, f"자유낙하 시간 sqrt(2*{h_val}/{g_val})={_format_number_clean(t_fall)}"
        if kind == "linear_eq":
            # a*x + b = c -> x = (c - b)/a
            a, b, c = float(math_spec["a"]), float(math_spec["b"]), float(math_spec["c"])
            if abs(a) > 1e-9:
                x = (c - b) / a
                return _format_number_clean(x), 0.96, f"일차방정식 {a}x+{b}={c} -> x={_format_number_clean(x)}"

    q = str(question_text or "")
    if not q:
        return None

    # 2) 자연어 속 이차다항식 미분계수/접선 기울기 패턴: "f(x)=2x^2+3x+1일 때 x=3에서의 접선 기울기/미분계수"
    if ("f(x)" in q.lower() or "미분" in q or "접선" in q or "slope" in q.lower()):
        m_poly = re.search(
            r"f\s*\(\s*x\s*\)\s*=\s*([+\-]?\s*\d*(?:\.\d+)?)\s*\*?\s*x\s*(?:\^|\*\*)\s*2(?:\s*([+\-])\s*(\d*(?:\.\d+)?)\s*\*?\s*x)?(?:\s*([+\-])\s*(\d+(?:\.\d+)?))?",
            q.replace(" ", ""),
            flags=re.I,
        )
        m_x0 = re.search(r"x\s*=\s*(-?\d+(?:\.\d+)?)", q, flags=re.I)
        if m_poly and m_x0:
            a_raw = m_poly.group(1)
            a = -1.0 if a_raw == "-" else (1.0 if a_raw in ("", "+") else float(a_raw))
            b = 0.0
            if m_poly.group(2):
                b_raw = m_poly.group(3)
                b_mag = 1.0 if b_raw == "" else float(b_raw)
                b = b_mag if m_poly.group(2) == "+" else -b_mag
            x0 = float(m_x0.group(1))
            h = 1e-4
            f = lambda xv: a * (xv ** 2) + b * xv
            slope = (f(x0 + h) - f(x0 - h)) / (2.0 * h)
            return _format_number_clean(slope), 0.96, f"좌표 수치 미분 f'({x0})={_format_number_clean(slope)}"

    # 2b) 자연어 속 자유낙하 시간 패턴: "높이 19.6m 자유낙하 시간(g=9.8)"
    if "자유낙하" in q and ("시간" in q or "초" in q):
        m_h = re.search(r"높이\s*(\d+(?:\.\d+)?)", q)
        m_g = re.search(r"g\s*=\s*(\d+(?:\.\d+)?)", q, flags=re.I)
        if m_h:
            h_val = float(m_h.group(1))
            g_val = float(m_g.group(1)) if m_g else 9.8
            t_fall = math.sqrt(max(0.0, 2.0 * h_val / max(1e-9, g_val)))
            return _format_number_clean(t_fall), 0.95, f"자유낙하 시간 sqrt(2*{h_val}/{g_val})={_format_number_clean(t_fall)}"

    # 2c) 자연어 속 일차방정식 패턴: "3x + 5 = 20", "x - 4 = 10", "6x + 4 = 40"
    m_lin = re.search(r"(-?\d*(?:\.\d+)?)\s*\*?\s*x\s*([+\-])\s*(\d+(?:\.\d+)?)\s*=\s*(-?\d+(?:\.\d+)?)", q)
    if m_lin:
        a_raw = m_lin.group(1).strip()
        a = -1.0 if a_raw == "-" else (1.0 if a_raw in ("", "+") else float(a_raw))
        sign = 1.0 if m_lin.group(2) == "+" else -1.0
        b = sign * float(m_lin.group(3))
        c = float(m_lin.group(4))
        if abs(a) > 1e-9:
            x = (c - b) / a
            return _format_number_clean(x), 0.96, f"일차방정식 풀이: {a}x {m_lin.group(2)} {abs(b)} = {c} -> x={_format_number_clean(x)}"

    # 3) 자연어 속 간단한 1항 일차방정식 "5x = 35"
    m_lin1 = re.search(r"(-?\d+(?:\.\d+)?)\s*\*?\s*x\s*=\s*(-?\d+(?:\.\d+)?)", q)
    if m_lin1:
        a, c = float(m_lin1.group(1)), float(m_lin1.group(2))
        if abs(a) > 1e-9:
            x = c / a
            return _format_number_clean(x), 0.95, f"일차방정식 풀이: {a}x = {c} -> x={_format_number_clean(x)}"

    # 4) 직각삼각형 피타고라스 자연어 패턴
    if ("직각삼각형" in q or "right triangle" in q.lower()) and ("빗변" in q or "hypotenuse" in q.lower()):
        nums = [float(x) for x in re.findall(r"\b(\d+(?:\.\d+)?)\b", q)]
        if len(nums) >= 2:
            hyp = math.hypot(nums[0], nums[1])
            return _format_number_clean(hyp), 0.94, f"피타고라스 좌표 계산: hypot({nums[0]}, {nums[1]})={_format_number_clean(hyp)}"

    # 5) 명시적 수식 계산 패턴 (괄호 포함 안전 산술식: "(15 + 9) * 3 - 12" 등 — 연도/날짜 "1919-1945", "2016-03-01" 오탐 차단!)
    if len(q) <= 140 or any(k in q.lower() for k in ("계산", "값은", "얼마", "풀어", "calculate", "evaluate", "value of", "=")):
        q_no_dates = re.sub(r"\b(?:1[0-9]{3}|20[0-9]{2})\s*-\s*(?:1[0-9]{3}|20[0-9]{2}|0?[1-9]|1[0-2])(?:-\d{1,2})?\b", " ", q)
        m_expr = re.search(r"(\(?\s*[0-9]+(?:\.[0-9]+)?(?:\s*[+\-*/×÷^]\s*\(?\s*[0-9]+(?:\.[0-9]+)?\s*\)?)+)", q_no_dates)
        if m_expr:
            expr_raw = m_expr.group(1).strip()
            # 단순 "숫자-숫자" 범위 표기(예: "10-20")는 명시적 공백/괄호/다른 연산자가 있을 때만 산술로 인정
            if re.search(r"[+*/×÷^()]|\s-\s", expr_raw):
                val = _safe_eval_arithmetic(expr_raw)
                if val is not None:
                    return _format_number_clean(val), 0.88, f"AST 안전 수식 평가: {expr_raw} = {_format_number_clean(val)}"

    return None


# ----------------------------------------------------------------------
# 1. 데이터 모델: 가지 레코드 · 방법 층 공책 · 탐색 결과
# ----------------------------------------------------------------------


@dataclass
class BranchRecord:
    """단일 추론 가지의 Rung-1 탐사 · 가지치기 판정 · Rung-2 심화 결과."""

    branch_id: str
    strategy: str
    rung1_score: float
    notebook_bonus: float
    rung1_combined: float
    rung1_ms: float
    survived_rung1: bool
    prune_reason: str = ""
    rung2_executed: bool = False
    rung2_ms: float = 0.0
    candidate_answer: Optional[str] = None
    candidate_choice_key: Optional[str] = None
    confidence: float = 0.0
    cfar_scr: float = 0.0
    evidence: str = ""
    source_tag: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "strategy": self.strategy,
            "rung1_score": round(float(self.rung1_score), 4),
            "notebook_bonus": round(float(self.notebook_bonus), 4),
            "rung1_combined": round(float(self.rung1_combined), 4),
            "rung1_ms": round(float(self.rung1_ms), 3),
            "survived_rung1": bool(self.survived_rung1),
            "prune_reason": self.prune_reason,
            "rung2_executed": bool(self.rung2_executed),
            "rung2_ms": round(float(self.rung2_ms), 3),
            "candidate_answer": self.candidate_answer,
            "candidate_choice_key": self.candidate_choice_key,
            "confidence": round(float(self.confidence), 4),
            "cfar_scr": round(float(self.cfar_scr), 4),
            "evidence": self.evidence,
            "source_tag": self.source_tag,
        }


class MethodNotebook:
    """다미 1판 '방법 층의 공책' (반-굿하트 설계: 오직 외부 검증 O/X 결과만 누적 기록!)."""

    def __init__(self) -> None:
        # problem_type -> strategy -> {"wins": int, "losses": int}
        self._records: Dict[str, Dict[str, Dict[str, int]]] = {}

    @staticmethod
    def classify_problem_type(
        scope: str,
        entity: str,
        relation: str,
        question_text: str = "",
        choices: Optional[Sequence[Dict[str, Any]]] = None,
        math_spec: Optional[Dict[str, Any]] = None,
    ) -> str:
        q_low = str(question_text or "").lower()
        if _has_explicit_math_cue(question_text, math_spec=math_spec):
            return "coord_numeric"
        if choices:
            if any(m in q_low for m in _NEGATION_MARKERS):
                return "mcq_negation"
            return "mcq_elimination"
        if scope == "EN" or relation == "en_gloss":
            return "bilingual_lookup"
        if any(kw in q_low for kw in ("백과사전", "encyclopedia", "찾아", "항목")) or len(q_low) >= 24:
            return "open_passage_lookup"
        return "direct_fact"

    def record_external_outcome(self, problem_type: str, strategy: str, succeeded: bool) -> None:
        """외부 채점(O/X) 결과만 반영 — 자기 채점으로 점수를 올리는 굿하트 편향 원천 차단!"""
        bucket = self._records.setdefault(problem_type, {})
        cell = bucket.setdefault(strategy, {"wins": 0, "losses": 0})
        if succeeded:
            cell["wins"] += 1
        else:
            cell["losses"] += 1

    def get_priority_bonus(self, problem_type: str, strategy: str) -> float:
        """라플라스 평활 승률 기반 Rung-1 우선 가산점 (`[-0.06, +0.12]`, 실제 증거를 압도하지 않도록 상한!)."""
        cell = self._records.get(problem_type, {}).get(strategy)
        if not cell:
            return 0.0
        w, l = cell["wins"], cell["losses"]
        total = w + l
        if total == 0:
            return 0.0
        # 라플라스 평활: (w + 1) / (total + 2) in (0, 1), 기준 0.5 대비 편차
        rate = (w + 1.0) / (total + 2.0)
        strength = min(1.0, total / 4.0)
        bonus = (rate - 0.5) * 0.24 * strength
        return float(max(-0.06, min(0.12, bonus)))

    def preferred_strategy(self, problem_type: str) -> Optional[str]:
        bucket = self._records.get(problem_type)
        if not bucket:
            return None
        best = max(bucket.items(), key=lambda kv: (kv[1]["wins"] + 1.0) / (kv[1]["wins"] + kv[1]["losses"] + 2.0))
        return best[0] if best[1]["wins"] > 0 else None

    def summary(self) -> Dict[str, Any]:
        return {pt: {st: dict(c) for st, c in mp.items()} for pt, mp in self._records.items()}


# ----------------------------------------------------------------------
# 2. `Q9BranchExplorer` (병렬 가지 뻗기 · 연속 반감 가지치기 · 유계 끈기)
# ----------------------------------------------------------------------


class Q9BranchExplorer:
    """`D139` 무오염 격리 작업판에서 동작하는 다미 4판 `Q9-Branch` 다중 가지 추론·끈기 엔진."""

    def __init__(
        self,
        agent: HelixUnifiedAgent,
        shelf: Optional[ExternalReferenceShelf] = None,
        encoder: Optional[HelixBidirectionalEncoder] = None,
        min_confidence_thresh: float = 0.52,
        synonym_lexicon: Optional[HelixSynonymWaveLexicon] = None,
        anchor_kernel: Optional[Any] = None,
    ) -> None:
        self.agent = agent
        self.shelf = shelf
        self.encoder = encoder or HelixBidirectionalEncoder(grid_size=20, wave_dim=agent.wave_dim)
        self.min_confidence_thresh = float(min_confidence_thresh)
        self.notebook = MethodNotebook()
        self.synonym_lexicon: HelixSynonymWaveLexicon = synonym_lexicon or get_default_synonym_lexicon()
        self.anchor_kernel: Optional[Any] = anchor_kernel
        self.discourse_encoder = HelixDiscourseCoordEncoder(
            shelf=self.shelf,
            synonym_lexicon=self.synonym_lexicon,
            anchor_kernel=self.anchor_kernel,
        )
        self.semantic_wave_field = DistributionalSemanticWaveField(
            wave_dim=128,
            synonym_lexicon=self.synonym_lexicon,
            shelf=self.shelf,
        )
        # Step 13 (Phase 2/4/5): 동결 사전학습 Signal-Wave JEPA + 내장 소크라테스 자가 문답 + 4층 도트 정비 사고엔진!
        self.signal_wave_jepa: Optional[SignalWaveJEPACortex] = None
        self.socratic_engine: SocraticSelfInquiryEngine = SocraticSelfInquiryEngine(wave_jepa=None)
        self.mechanic_thinker: DocumentMechanicThinkingEngine = DocumentMechanicThinkingEngine(
            wave_jepa=None,
            socratic_engine=self.socratic_engine,
        )
        # Step 14: 단일 백색광 통합 파동 버스 · 광학 프리즘 · AC 역률 보상 중앙 신경계
        self.white_light_bus: Optional[Any] = None
        # Step 7.1-7.2: 시험지 4-영역 공간 인지 지도 + 축 A 형식 사례 논리 추론기 + 연산 프로파일
        self.formal_case_logic = FormalCaseLogicEngine(
            shelf=self.shelf,
            synonym_lexicon=self.synonym_lexicon,
            anchor_kernel=self.anchor_kernel,
        )
        self.last_exam_sheet_map: Optional[ExamSheetSpatialMap] = None
        self.compute_profile: str = "standard"
        # Step 8.5 / Step 9: 자동 문턱 영점 보정기 + 4-프레임 애니메이션 좌표계 시뮬레이터
        self.threshold_calibrator = ThresholdAutoCalibrator()
        self.coord_simulator = AnimatedCoordinateSimulator()
        self.last_coord_animation: Optional[CoordAnimationTrace] = None
        # Step 5.7: 순수 좌표계 기하 수학 엔진(0% eval/sympy) + 규칙 배치형 자율 물리·화학 시뮬레이션 월드
        self.geo_math_reasoner = HelixGeoMathReasoner()
        self.science_world = HelixScienceWorld()
        self.last_geo_board_snapshot: Optional[GeoBoardSnapshot] = None
        self.last_geo_frames_ascii: List[str] = []

        # 실시간 텔레메트리 (Step 3 Live2D 표정/사고 패널 연동용!)
        self.total_sessions: int = 0
        self.total_branches_spawned: int = 0
        self.total_branches_pruned: int = 0
        self.total_deep_runs: int = 0
        self.persistence_rescues: int = 0
        self.honest_abstentions: int = 0
        self.last_tree_snapshot: Optional[Dict[str, Any]] = None

        # O(1) P-Frame & 정규화 개체 인덱스 캐시 (event_log 길이·tick 변동 시 자동 무효화!)
        self._pframe_cache_key: Tuple[int, int, int] = (-1, -1, -1)
        self._pframe_active_facts: Dict[Tuple[str, str, str], List[str]] = {}
        self._norm_entity_index: Dict[str, List[str]] = {}
        self._entity_scope_rels: Dict[str, List[Tuple[str, str]]] = {}

    def attach_signal_wave_jepa(self, cortex: Optional[SignalWaveJEPACortex]) -> bool:
        """동결 사전학습 `Signal-Wave JEPA` 지각 피질을 Q9-Branch · 소크라테스 검증기 · 도트 정비 사고엔진에 직결한다 (`0-BP`)."""
        if cortex is not None:
            cortex.freeze()
        self.signal_wave_jepa = cortex
        self.socratic_engine.attach_wave_jepa(cortex)
        self.mechanic_thinker.attach_wave_jepa(cortex)
        return self.signal_wave_jepa is not None

    def attach_white_light_bus(self, bus: Optional[Any]) -> bool:
        """Step 14 단일 백색광 통합 파동 버스(`WhiteLightCognitiveBus`)를 `Q9-Branch` 중앙 추론 경로에 직결한다."""
        self.white_light_bus = bus
        return self.white_light_bus is not None

    def load_frozen_signal_wave_jepa(self, path: Any) -> Optional[SignalWaveJEPACortex]:
        """`.helixjepa.npz` 동결 피질 파일을 로드해 즉시 Q9-Branch · 소크라테스 검증기 · 도트 정비 사고엔진에 장착한다."""
        p = Path(path)
        if not p.exists():
            return None
        cortex = SignalWaveJEPACortex.load_frozen(p, synonym_lexicon=self.synonym_lexicon)
        self.signal_wave_jepa = cortex
        self.socratic_engine.attach_wave_jepa(cortex)
        self.mechanic_thinker.attach_wave_jepa(cortex)
        return cortex

    def set_compute_profile(self, profile: str = "standard") -> str:
        """5단계 체급·전력 모드(`tier1_standard..tier5_scale16x` 및 레거시 `standard`/`max_scale`)를 전체 하위 엔진에 일괄 동기화한다."""
        from ..power_tiers import is_standard_tier, normalize_power_tier

        norm = normalize_power_tier(profile)
        prof = "standard" if is_standard_tier(norm) else "max_scale"
        self.compute_profile = prof
        self.active_power_tier = norm
        get_compute_backend(norm)
        if self.signal_wave_jepa is not None and hasattr(self.signal_wave_jepa, "set_elastic_mode"):
            self.signal_wave_jepa.set_elastic_mode(norm)
        self.discourse_encoder.set_compute_profile(prof)
        if self.shelf is not None:
            for book in self.shelf.books.values():
                if hasattr(book, "set_retrieval_profile"):
                    book.set_retrieval_profile(prof)
        return prof

    def sync_handles(self, agent: HelixUnifiedAgent, shelf: Optional[ExternalReferenceShelf] = None) -> None:
        """자동 스케일링(`D=256->512->2048`) 등으로 두뇌 인스턴스가 교체될 때 참조를 동기화한다."""
        self.agent = agent
        if shelf is not None:
            self.shelf = shelf
        self.discourse_encoder.sync(shelf=self.shelf, synonym_lexicon=self.synonym_lexicon, anchor_kernel=self.anchor_kernel)
        self.semantic_wave_field.sync(synonym_lexicon=self.synonym_lexicon, shelf=self.shelf)
        self.formal_case_logic.sync(shelf=self.shelf, synonym_lexicon=self.synonym_lexicon, anchor_kernel=self.anchor_kernel)
        self._pframe_cache_key = (-1, -1, -1)

    def _get_cached_pframe(self) -> Tuple[Dict[Tuple[str, str, str], List[str]], Dict[str, List[str]]]:
        """Layer-2 P-Frame 사실표와 공백-무관 정규화 개체 맵을 안전하게 캐싱해 반환한다 (`.helixmem` 0% 변이)."""
        key = (id(self.agent), len(self.agent.event_log), int(self.agent.tick))
        if key != self._pframe_cache_key:
            active_facts, _, _ = self.agent._replay_pframe()
            norm_idx: Dict[str, List[str]] = {}
            for e in sorted(self.agent.known_entities):
                nk = _norm_key(e)
                if nk:
                    norm_idx.setdefault(nk, []).append(e)
            ent_sr: Dict[str, List[Tuple[str, str]]] = {}
            for (sc, rel, ent), vals in active_facts.items():
                if vals and not sc.startswith("SELF_SIM::"):
                    ent_sr.setdefault(ent, []).append((sc, rel))
            for sc, rel, ent in self.agent._linked_keys:
                if not sc.startswith("SELF_SIM::"):
                    lst = ent_sr.setdefault(ent, [])
                    if (sc, rel) not in lst:
                        lst.append((sc, rel))
            self._pframe_active_facts = active_facts
            self._norm_entity_index = norm_idx
            self._entity_scope_rels = ent_sr
            self._pframe_cache_key = key
        return self._pframe_active_facts, self._norm_entity_index

    def _resolve_entity_variants(self, entity: str) -> List[str]:
        """정확 일치 + 공백 제거 정규화 + 교과 동의 표제어를 O(1)로 찾는다 (OOD 미지 개체는 빈 목록 유지!)."""
        ent = str(entity or "").strip()
        if not ent:
            return []
        _, norm_idx = self._get_cached_pframe()
        out: List[str] = []
        seen: Set[str] = set()
        if ent in self.agent.known_entities:
            out.append(ent)
            seen.add(ent)
        nk = _norm_key(ent)
        for cand_nk in _ALIAS_NORM_MAP.get(nk, (nk,)):
            for matched in norm_idx.get(cand_nk, ()):
                if matched not in seen:
                    seen.add(matched)
                    out.append(matched)
        return out

    # ------------------------------------------------------------------
    # 가지별 Rung-1 (저예산 빠른 탐사) & Rung-2 (심화 탐색) — .helixmem 0% 변이!
    # ------------------------------------------------------------------
    def _eval_branch_direct_sonar(
        self,
        scope: str,
        entity: str,
        relation: str,
        question_text: str,
        rejected_answers: Set[str],
        run_deep: bool,
    ) -> Tuple[float, Optional[str], float, float, str, str]:
        """Branch A: 직관 I-Frame 소나(Rung 1) -> Prim 확장 섬 + 다면 보완 개념 통합(Rung 2)."""
        if not entity:
            return 0.0, None, 0.0, 0.0, "개체 미지정", "branch_a_direct"

        known_variants = self._resolve_entity_variants(entity)
        probe_ent = known_variants[0] if known_variants else entity
        ping = self.agent._sonar_ping_with_entropy(scope, probe_ent, relation=relation)
        scr = float(ping["cfar_scr"])
        top1 = float(ping["top1_echo"])
        best_val = ping["best_val"]

        active_facts, _ = self._get_cached_pframe()
        is_conceptual = relation in _CONCEPTUAL_MULTI_FACET_RELATIONS
        # 다면 개념 관계에서 보완 사실이 2건 이상 쌓여 단일 슬롯이 ABSTAIN_CONFLICT가 난 경우 감지!
        multi_facet_facts: List[str] = []
        if is_conceptual and known_variants:
            for ev_ent in known_variants:
                multi_facet_facts.extend(active_facts.get((scope, relation, ev_ent), []))

        # Rung-1 적합도: 소나 반향 + 연결 링크 + 다면 개념 사실 보유 여부
        has_links = any((scope, relation, e) in self.agent._linked_keys for e in (known_variants or [entity]))
        r1 = 0.0
        if ping["status"] == "ANSWER" and best_val is not None:
            r1 = min(1.0, 0.55 + 0.06 * min(scr, 7.5))
        elif is_conceptual and len(multi_facet_facts) >= 1:
            r1 = 0.80  # 다면 개념 보완 사실 보유 -> Rung-2 초점 통합 유망!
        elif has_links:
            r1 = 0.62  # 다중 홉 연결 섬 보유 -> Rung-2 심화 탐색 유망!
        elif top1 >= 0.30 and scr >= 1.8:
            r1 = 0.35

        if not run_deep:
            cand = str(best_val) if (ping["status"] == "ANSWER" and best_val is not None) else None
            return r1, cand, r1, scr, f"R1 sonar top1={top1:.2f}, SCR={scr:.2f}, facets={len(multi_facet_facts)}", "branch_a_direct"

        # Rung-2 심화 1: 다면 개념 관계에 보완 사실이 2건 이상 있으면 질문 초점 기준 최적 통합 (단일 상태 모순에는 절대 미적용!)
        if is_conceptual and len(multi_facet_facts) >= 2:
            syn = _rank_and_synthesize_concept_facts(multi_facet_facts, question_text, rejected_answers)
            if syn is not None:
                ans_syn, conf_syn, detail_syn = syn
                return max(r1, 0.82), ans_syn, conf_syn, max(scr, 6.5), f"다면 개념 정합({detail_syn})", f"MEM_FACET::{scope}/{probe_ent}"

        # Rung-2 심화 2: 전체 answer_query (Prim 확장 섬 + 정규화/동의 표제어 변형 포함)
        try_list = list(known_variants) if known_variants else [entity]
        if entity.replace(" ", "") not in try_list:
            try_list.append(entity.replace(" ", ""))
        for ent_try in try_list:
            if not ent_try:
                continue
            resp = self.agent.answer_query(scope=scope, entity=ent_try, relation=relation, allow_cross_scope_hint=False)
            if resp.status == "ANSWER" and resp.answer is not None:
                ans = str(resp.answer)
                if ans in rejected_answers:
                    return 0.0, None, 0.0, float(resp.cfar_scr), f"기각된 오답(X) '{ans}'과 일치해 제외", "branch_a_direct"
                # 단일 사실만 있더라도 동일 범위의 인접 개념 사실(definition+property+cause)에 더 나은 초점 보완이 있으면 확인!
                if is_conceptual and ent_try in known_variants:
                    sib_facts: List[str] = [ans]
                    for r_sib in ("definition", "property", "cause", "part_of"):
                        if r_sib != relation:
                            sib_facts.extend(active_facts.get((scope, r_sib, ent_try), []))
                    if len(sib_facts) >= 2:
                        syn2 = _rank_and_synthesize_concept_facts(sib_facts, question_text, rejected_answers)
                        if syn2 is not None:
                            ans = syn2[0]
                conf = min(0.99, 0.72 + 0.03 * min(float(resp.cfar_scr), 9.0))
                return max(r1, 0.75), ans, conf, float(resp.cfar_scr), f"내부 기억 직답({resp.route_used}, SCR={resp.cfar_scr:.2f})", f"MEM::{scope}/{ent_try}"
        return r1, None, 0.0, scr, "직접 범위/관계 내 확인 기억 없음", "branch_a_direct"

    def _eval_branch_cross_camera(
        self,
        scope: str,
        entity: str,
        relation: str,
        question_text: str,
        rejected_answers: Set[str],
        run_deep: bool,
    ) -> Tuple[float, Optional[str], float, float, str, str]:
        """Branch B: 다중 관점 카메라(타 범위) 및 호환 관계 슬롯 교차 탐색 (`D139` 격리 + 본페로니 오탐 차단!)."""
        if not entity:
            return 0.0, None, 0.0, 0.0, "개체 미지정", "branch_b_camera"

        # 수식·방정식 풀이 질문(`5x - 7 = 18 풀어줘`)에 일반 개념 정의 문장이 끼어드는 라우팅 충돌 원천 차단!
        if relation == "equation_rule" and _has_explicit_math_cue(question_text):
            return 0.0, None, 0.0, 0.0, "수식 계산 질의 -> 개념 정의 교차 탐색 보류(COORD_MATH 우선)", "branch_b_camera"

        # 본페로니 다중검정 환각 원천 차단: 정규화/동의어 포함 기억에 단 한 번도 등장한 적 없는 OOD 미지 개체는 즉시 기권!
        known_variants = self._resolve_entity_variants(entity)
        if not known_variants:
            return 0.0, None, 0.0, 0.0, "미학습 OOD 개체 -> 타 카메라 탐색 차단(본페로니 환각 방지)", "branch_b_camera"

        # 의미 범주 호환 관계군 (예: cause에 location을 답하는 범주 오류 방지!)
        compat_map: Dict[str, Tuple[str, ...]] = {
            "definition": ("definition", "property", "cause", "en_gloss"),
            "property": ("property", "definition", "cause", "en_gloss"),
            "en_gloss": ("en_gloss", "definition", "property"),
            "moral": ("moral",),
            "cause": ("cause", "definition", "property"),
            "location": ("location", "possession"),
            "possession": ("possession", "location"),
        }
        cand_rels_set = set(compat_map.get(relation, (relation, "definition", "property", "en_gloss")))
        active_facts, _ = self._get_cached_pframe()

        best_hit: Optional[Tuple[float, str, str, str, float]] = None  # (score, val, sc, rel, scr)
        q_str = str(question_text or "")

        for ent_try in known_variants:
            # O(1) 역인덱스: 해당 개체가 실제로 존재하는 (scope, relation) 쌍만 탐색 (100+ IF::* 빈 범위 스캔 원천 제거!)
            for sc, rel in self._entity_scope_rels.get(ent_try, ()):
                if rel not in cand_rels_set:
                    continue
                if sc == scope and rel == relation and ent_try == entity:
                    continue  # Branch A와 중복되는 정면 경로는 생략
                if run_deep:
                    # Rung-2 정밀 검증: Layer-1 소나 + Layer-2 P-Frame 권위 교차 확인 (클러터 오탐 0%!)
                    resp = self.agent.answer_query(sc, ent_try, relation=rel, allow_cross_scope_hint=False)
                    if resp.status == "ANSWER" and resp.answer is not None:
                        val = str(resp.answer)
                        scr = float(resp.cfar_scr)
                    elif rel in _CONCEPTUAL_MULTI_FACET_RELATIONS:
                        p_facts = active_facts.get((sc, rel, ent_try), [])
                        syn = _rank_and_synthesize_concept_facts(p_facts, question_text, rejected_answers) if len(p_facts) >= 1 else None
                        if syn is None:
                            continue
                        val, _, _ = syn
                        scr = 6.2
                    else:
                        continue
                else:
                    p_facts = active_facts.get((sc, rel, ent_try), [])
                    if rel in _CONCEPTUAL_MULTI_FACET_RELATIONS and len(p_facts) >= 1:
                        val = p_facts[0]
                        scr = 5.8
                    else:
                        ping = self.agent._sonar_ping_with_entropy(sc, ent_try, relation=rel)
                        if ping["status"] == "ANSWER" and ping["best_val"] is not None:
                            val = str(ping["best_val"])
                            scr = float(ping["cfar_scr"])
                        elif (sc, rel, ent_try) in self.agent._linked_keys:
                            val = "__LINKED__"
                            scr = 5.0
                        else:
                            continue

                if val in rejected_answers:
                    continue
                hint_bonus = 0.18 if (sc in q_str and len(sc) >= 2) else 0.0
                same_sc_bonus = 0.08 if sc == scope else 0.0
                # 영어 질문(relation=definition)에 한국어 단어장(en_gloss)이 영어 원문 정의를 덮어쓰지 않도록 언어 일치 가드!
                lang_pen = (
                    -0.22
                    if (scope == "EN" and relation == "definition" and rel == "en_gloss" and q_str and not re.search(r"[가-힣]", q_str) and re.search(r"[가-힣]", val))
                    else 0.0
                )
                sc_score = min(0.95, max(0.0, 0.62 + 0.03 * min(scr, 8.0) + hint_bonus + same_sc_bonus + lang_pen))
                if best_hit is None or sc_score > best_hit[0]:
                    best_hit = (sc_score, val, sc, rel, scr)

        if best_hit is None:
            return 0.0, None, 0.0, 0.0, "타 카메라/호환 관계 공명 없음", "branch_b_camera"

        conf, val, sc_found, rel_found, scr_found = best_hit
        ev = f"카메라·관계 전환 발견: ({sc_found}/{rel_found}) -> SCR={scr_found:.2f}"
        cand_out = None if val == "__LINKED__" else val
        return conf, cand_out, conf, scr_found, ev, f"CAM_SHIFT::{sc_found}/{rel_found}"

    def _eval_branch_encyclopedia(
        self,
        scope: str,
        entity: str,
        relation: str,
        question_text: str,
        rejected_answers: Set[str],
        run_deep: bool,
        is_mcq: bool = False,
    ) -> Tuple[float, Optional[str], float, float, str, str]:
        """Branch C: 2계층 백과사전(Tier-1 Lean 절대 기준 앵커 우선 -> Tier-2 대량 오프라인 아카이브 정독, 읽기 전용!)."""
        # Step 6A/8.1 Tier-1 Lean형 불변 절대 기준 앵커 최우선 조회 (오염 불가 · 객관 판단 기준점!)
        # Step 8.1 정밀도 방패: 객관식(is_mcq=True)에서 LAW-/SOC-/META- 요약 앵커가 Phase 4 표면 단어 겹침으로
        # 오답 선지에 오매칭되는 현상 차단 (해당 도메인 객관식은 FormalCaseLogicEngine / SocialTableAndTheoryLogic이 전담!)
        if self.anchor_kernel is not None and relation not in ("moral",):
            anc = self.anchor_kernel.lookup_canonical(query_text=question_text, entity=entity, relation=relation)
            if anc is not None and anc.canonical_value not in rejected_answers:
                th_t1 = self.threshold_calibrator.thresholds
                block_civic = th_t1.block_tier1_civic_on_mcq
                is_civic_anc = str(anc.anchor_id).startswith(("LAW-", "SOC-", "META-"))
                allow_strong_civic = False
                if is_mcq and block_civic and is_civic_anc:
                    anc_toks = set(_tokenize_terms(f"{anc.entity} {anc.canonical_value}"))
                    q_toks_t1 = set(_tokenize_terms(question_text))
                    allow_strong_civic = len(anc_toks & q_toks_t1) >= int(getattr(th_t1, "tier1_civic_mcq_min_distinct_hits", 3))
                if not (is_mcq and block_civic and is_civic_anc and not allow_strong_civic):
                    if not run_deep:
                        return 0.96, anc.canonical_value, 0.96, 9.6, f"R1 Tier-1 절대 앵커({anc.anchor_id} · {anc.entity})", f"TIER1_ANCHOR::{anc.anchor_id}"
                    return (
                        0.96,
                        anc.canonical_value,
                        0.97,
                        9.8,
                        f"Tier-1 Lean 절대 기준 앵커({anc.anchor_id} · {anc.entity}): {anc.explanation_ko}",
                        f"TIER1_ANCHOR::{anc.anchor_id}",
                    )

        if self.shelf is None or not self.shelf.has_external_books():
            return 0.0, None, 0.0, 0.0, "백과사전 미장착", "branch_c_encyclopedia"

        q_terms = _tokenize_terms(f"{entity} {question_text}")
        query_ent = entity or (q_terms[0] if q_terms else "")
        if not query_ent:
            return 0.0, None, 0.0, 0.0, "탐색어 없음", "branch_c_encyclopedia"

        # 4GB PC 고속화: 객관식에서 명시 개체(entity)가 비어 있으면 Rung-1에서 디스크 아카이브 무작위 첫어절 검색 생략!
        is_korean_q = bool(re.search(r"[가-힣]", f"{entity} {question_text}"))
        if relation in ("moral", "cause"):
            search_pairs: Tuple[Tuple[str, str], ...] = ((relation, scope),)
        elif is_korean_q:
            search_pairs = ((relation, scope),) if relation == "definition" else ((relation, scope), ("definition", "현실"))
        else:
            search_pairs = (("en_gloss", "EN"), ("definition", "현실"))

        # Rung 1: 모든 도서에서 파동 공명 상위 후보 1건씩 초고속 스캔 + 공백/동의 표제어 정규화 매칭
        q_norm = _norm_key(query_ent)
        q_alias_norms = set(_ALIAS_NORM_MAP.get(q_norm, (q_norm,)))
        q_text_norm = _norm_key(question_text)
        best_page: Optional[ReferencePage] = None
        best_score = 0.0
        for book in self.shelf.books.values():
            for rel_try, sc_try in search_pairs:
                res = book.wave_search(
                    entity=query_ent,
                    relation=rel_try,
                    scope=sc_try,
                    extra_terms=q_terms[:3] if run_deep else None,
                    top_k=3 if run_deep else 1,
                )
                for page, wsc in res:
                    if page.value in rejected_answers:
                        continue
                    if relation in ("moral", "cause") and page.relation != relation:
                        continue
                    p_enorm, p_tnorm = _norm_key(page.entity), _norm_key(page.title)
                    title_exact = (p_enorm in q_alias_norms or p_tnorm in q_alias_norms)
                    title_in_q = (len(p_tnorm) >= 2 and p_tnorm in q_text_norm)
                    if title_exact:
                        eff = min(0.98, max(float(wsc), 0.85) * 0.98)
                    elif title_in_q and float(wsc) >= 0.42:
                        eff = min(0.92, float(wsc) * 0.85 + 0.25)
                    elif run_deep:
                        p_text = f"{page.title} {page.entity} {page.passage} {' '.join(page.keywords)}".lower()
                        hits = sum(1 for t in q_terms if len(t) >= 2 and t.lower() in p_text)
                        overlap = hits / max(1, min(len(q_terms), 5))
                        eff = float(wsc) * 0.55 + overlap * 0.45 if hits >= 2 else float(wsc) * 0.35
                    else:
                        eff = float(wsc) * 0.45
                    if eff > best_score:
                        best_score = eff
                        best_page = page
                if not run_deep:
                    break

        if best_page is None or best_score < 0.48:
            return round(best_score, 4), None, 0.0, best_score * 8.0, "백과사전 유의미 일치 없음", "branch_c_encyclopedia"

        ans_out = best_page.value
        if run_deep and best_page.passage and len(ans_out) < 110 and len(best_page.passage) > len(ans_out) + 20:
            ans_out = best_page.passage[:230].strip()

        if not run_deep:
            return best_score, best_page.value, best_score, best_score * 8.0, f"R1 백과 공명 {best_page.citation()} ({best_score:.2f})", best_page.citation()

        return (
            best_score,
            ans_out,
            min(0.97, best_score),
            best_score * 9.0,
            f"고정 백과사전 v5 정독: {best_page.citation()} (score={best_score:.3f})",
            best_page.citation(),
        )

    def _bind_passage_placeholders(
        self,
        focused_stem: str,
        embedded_passage: str,
    ) -> Tuple[Dict[str, str], List[str]]:
        """Step 5.5A `HelixVariableBinder`: 지문 속 미명명 기호(`A/B/C`, `(가)/(나)`)를 `15,785p` 백과사전 문맥 대조로 읽기 전용 바인딩한다 (`D139` 무오염!)."""
        if not embedded_passage or self.shelf is None or not self.shelf.has_external_books():
            return {}, []

        # 바인딩 대상 기호 탐지: 질문이 `A ~ C` / `A~C` / `(가), (나)`를 언급할 때만 작동 (한글 조사 `C에` 고려!)
        symbols: List[str] = []
        if re.search(r"(?<![A-Za-z])A\s*[~\-∼,]\s*[BC](?![A-Za-z])", focused_stem):
            symbols.extend(["A", "B", "C"])
        if "(가)" in focused_stem or "(나)" in focused_stem:
            for s in ("(가)", "(나)", "(다)"):
                if s in embedded_passage:
                    symbols.append(s)
        if not symbols:
            return {}, []

        stem_clues = _tokenize_terms(focused_stem)[:4]
        lines = [ln.strip() for ln in re.split(r"[\n.!?]+", embedded_passage) if len(ln.strip()) >= 8]

        bindings: Dict[str, str] = {}
        bound_passages: List[str] = []
        used_titles: Set[str] = set()

        for sym in symbols[:3]:
            # 해당 기호가 등장한 첫 단서 문장 추출
            sym_pat = (
                rf"(?<![A-Za-z]){re.escape(sym)}(?![A-Za-z])"
                if len(sym) == 1
                else re.escape(sym)
            )
            clue_lines = [ln for ln in lines if re.search(sym_pat, ln)]
            if not clue_lines:
                continue
            clue_text = " ".join(clue_lines[:2])
            line_clues = [t for t in _tokenize_terms(clue_text) if t not in ("갑국", "을국", "병국", "정국")][:6]
            all_clues = [t.lower() for t in (stem_clues + line_clues)]
            if len(all_clues) < 2:
                continue

            # 읽기 전용 BVH 백과사전에서 단서어와 가장 강하게 공명하는 고유 개념 후보 검색 (O(1) 정확 조회 + 2-시드 BVH)!
            best_cand: Optional[Tuple[float, ReferencePage]] = None
            query_seeds = [c for c in (line_clues[:2] + stem_clues[:1]) if len(c) >= 2]
            seen_pk: Set[Tuple[str, int]] = set()
            unique_clues = set(all_clues)
            unique_line_clues = set(t.lower() for t in line_clues)
            for q_seed in query_seeds[:2]:
                for book in self.shelf.books.values():
                    for page, wsc in book.wave_search(q_seed, relation="definition", scope="현실", extra_terms=line_clues[:3], top_k=4):
                        pk = (page.book_id, page.page_no)
                        if pk in seen_pk or page.title in used_titles:
                            continue
                        seen_pk.add(pk)
                        blob = f"{page.title} {page.value} {page.passage} {' '.join(page.keywords)}".lower()
                        line_hits = sum(1 for c in unique_line_clues if c in blob)
                        all_hits = sum(1 for c in unique_clues if c in blob)
                        if line_hits < 1 or all_hits < 2:
                            continue
                        clue_ratio = min(1.0, all_hits / max(2.0, min(4.0, len(unique_clues) * 0.55)))
                        sc_b = max(0.0, float(wsc)) * 0.30 + clue_ratio * 0.70
                        if best_cand is None or sc_b > best_cand[0]:
                            best_cand = (sc_b, page)

            if best_cand is not None and best_cand[0] >= 0.52:
                pg = best_cand[1]
                used_titles.add(pg.title)
                bindings[sym] = pg.title
                bound_passages.append(f"{sym}는 {pg.title}이다. {pg.title}: {pg.value}. {pg.passage}")

        return bindings, bound_passages

    def _eval_branch_coord_and_elimination(
        self,
        scope: str,
        entity: str,
        relation: str,
        question_text: str,
        choices: Optional[Sequence[Dict[str, Any]]],
        math_spec: Optional[Dict[str, Any]],
        rejected_answers: Set[str],
        rejected_choice_keys: Set[str],
        run_deep: bool,
    ) -> Tuple[float, Optional[str], Optional[str], float, float, str, str]:
        """Branch D: Step 5.5B 다단계 대수·좌표 풀이 & Step 5.5A 다문장·`<보기>`·대조 소거 추론 (`D139` 무오염!)."""
        cleaned_q = _clean_question_stem(question_text)
        alive_choices = [
            ch for ch in (choices or [])
            if str(ch.get("key", "")) not in rejected_choice_keys and str(ch.get("text", "")) not in rejected_answers
        ]
        math_only_choices = _choices_are_math_only(alive_choices)

        # 0) Step 9: 4-프레임 애니메이션 좌표계 시뮬레이션 (선택지 비공개 선(先)지각 → 시뮬레이션 → 선지 대조!)
        has_math_cue = _has_explicit_math_cue(cleaned_q, math_spec=math_spec) or math_only_choices
        if run_deep:
            anim_trace = self.coord_simulator.simulate_and_solve(
                cleaned_q,
                alive_choices if choices else None,
                has_math_cue=has_math_cue,
            )
            self.last_coord_animation = anim_trace
            if anim_trace.solved_result is not None:
                sr = anim_trace.solved_result
                if sr["answer"] not in rejected_answers and (not choices or sr["choice_key"] not in rejected_choice_keys):
                    self.last_geo_frames_ascii = list(anim_trace.frames_ascii)
                    return (
                        0.96,
                        sr["answer"],
                        sr["choice_key"],
                        float(sr["confidence"]),
                        9.7,
                        sr["detail"],
                        sr["method_tag"],
                    )

        # 1) Step 5.7 순수 좌표계 기하 수학(`HelixGeoMathReasoner`) + 규칙 배치형 자율 과학 시뮬레이션 월드(`HelixScienceWorld`)
        #    (0% eval() · 0% 외부 계산기 · 100% 무한 오선지 로그-위상 입자 + 연속 바둑판 줌 + 자율 dt 물리/화학 롤아웃!)
        if has_math_cue:
            if not run_deep:
                return 0.94, None, None, 0.94, 9.0, "R1 순수 좌표계 기하 수학·자율 과학 월드 구조 감지", "branch_d_coord_math"

            # 1a) 규칙 배치형 자율 물리·화학 시뮬레이션 월드 우선 탐색 (역학·회로 이완·열확산 CA·화학 반응 평형·파동)
            sci_res = self.science_world.solve(cleaned_q, alive_choices if choices else None)
            if sci_res is not None:
                if (
                    sci_res.answer_text not in rejected_answers
                    and (not choices or (sci_res.choice_key is not None and sci_res.choice_key not in rejected_choice_keys))
                ):
                    self.last_geo_board_snapshot = sci_res.board_snapshot
                    self.last_geo_frames_ascii = list(sci_res.frames_ascii)
                    return (
                        0.96,
                        sci_res.answer_text,
                        sci_res.choice_key,
                        sci_res.confidence,
                        9.8,
                        sci_res.explanation_ko,
                        sci_res.method_tag,
                    )

            # 1b) 순수 좌표계 기하 수학 추론기 (연속 바둑판 1D/2D 교점 줌 · 파동 동치 · 접선·격자면적 · 이중벡터 기하)
            geo_res = self.geo_math_reasoner.solve(cleaned_q, alive_choices if choices else None)
            if geo_res is not None:
                if (
                    geo_res.answer_text not in rejected_answers
                    and (not choices or (geo_res.choice_key is not None and geo_res.choice_key not in rejected_choice_keys))
                ):
                    self.last_geo_board_snapshot = geo_res.board_snapshot
                    self.last_geo_frames_ascii = []
                    return (
                        0.96,
                        geo_res.answer_text,
                        geo_res.choice_key,
                        geo_res.confidence,
                        9.8,
                        geo_res.explanation_ko,
                        geo_res.method_tag,
                    )

            # 1c) 구조화 `math_spec` (기존 Stage 3/4 반사벽·피타고라스 등 호환 폴백)
            math_out = _solve_coord_or_math_problem(cleaned_q, math_spec=math_spec)
            if math_out is not None:
                val_str, conf, detail = math_out
                matched_key: Optional[str] = None
                if choices:
                    for ch in alive_choices:
                        ck = str(ch.get("key", ""))
                        ct = str(ch.get("text", ""))
                        nums = re.findall(r"-?\d+(?:\.\d+)?", ct)
                        if val_str == ct.strip() or val_str in nums:
                            matched_key = ck
                            break
                    if matched_key is None and val_str in rejected_answers:
                        return 0.0, None, None, 0.0, 0.0, "계산값이 기각(X)됨", "branch_d_coord_math"
                elif val_str in rejected_answers:
                    return 0.0, None, None, 0.0, 0.0, "계산값이 기각(X)됨", "branch_d_coord_math"
                if not choices or matched_key is not None:
                    return 0.94, val_str, matched_key, conf, 9.5, detail, "COORD_MATH_SOLVER"

            # 1d) Step 10B: 지문+내장 LaTeX 표(`\\begin{tabular}`)와 수치 선지(예: "$18.7% and $31.3%") 조합은
            #     순수 수학 기권 전에 2D 표 행×열 좌표 대조(`DISCOURSE_TABLE_PROJECTION`)를 우선 확인한다!
            if choices and r"\begin{tabular}" in cleaned_q:
                from ..encoder.discourse_coord_encoder import parse_structured_exam_text as _parse_tbl_q

                tbl_hit = self.discourse_encoder._try_passage_table_lookup(_parse_tbl_q(cleaned_q), alive_choices)
                if (
                    tbl_hit is not None
                    and tbl_hit.get("choice_key") is not None
                    and str(tbl_hit["choice_key"]) not in rejected_choice_keys
                ):
                    return (
                        0.94,
                        str(tbl_hit["answer"]),
                        str(tbl_hit["choice_key"]),
                        float(tbl_hit["confidence"]),
                        9.4,
                        str(tbl_hit["detail"]),
                        str(tbl_hit["method_tag"]),
                    )

            # 환각 차단 가드: 선지가 순수 숫자·좌표쌍·대수식뿐인 미해결 수리 문항은
            # 어휘 겹침 억지 추측으로 떨어지지 않고 정직하게 기권한다!
            if choices and math_only_choices:
                return 0.22, None, None, 0.0, 0.0, "순수 좌표계 기하 수학/과학 월드 미해결 -> 어휘 추측 차단(정직 기권)", "branch_d_coord_math"

        # 2) 객관식 선지 반례 소거법 (`choices` 제공 시)
        if not choices:
            return 0.0, None, None, 0.0, 0.0, "좌표/선지 구조 없음", "branch_d_elimination"
        if not alive_choices:
            return 0.0, None, None, 0.0, 0.0, "잔여 선지 없음", "branch_d_elimination"

        if not run_deep:
            is_neg_r1 = any(m in cleaned_q.lower() for m in _NEGATION_MARKERS)
            r1 = 0.92 if is_neg_r1 else (0.90 if len(alive_choices) < len(choices) else 0.86)
            return r1, None, None, r1, 7.0, f"R1 객관식 선지 소거 후보 {len(alive_choices)}/{len(choices)}개", "branch_d_elimination"

        # Step 7.1: 시험지 4-영역 공간 좌표 인지 & 메타-행동 계획 수립 (D139 읽기 전용!)
        sheet_map = ExamSheetCoordinateLearner.perceive_and_plan_exam_sheet(cleaned_q, alive_choices)
        self.last_exam_sheet_map = sheet_map

        # Step 5.5A: 내장 지문과 실제 질문 핵심문을 깔끔히 분리하고, `<보기>` 조합형 여부를 먼저 판별!
        embedded_passage, focused_stem = _extract_embedded_passage_and_stem(cleaned_q)
        bogi_parsed = _parse_labeled_statements(cleaned_q, alive_choices)
        is_neg_pre = any(m in (focused_stem or cleaned_q).lower() for m in _NEGATION_MARKERS) or sheet_map.is_negated_goal

        # 2a) Step 7.2/8.3/9 (축 A): 사례형 헌법·형사절차·사회문화·정부형태·계층표·전단사·`<보기>` 형식 논리 추론기 (항상 우선 실행!)
        #     (내부 각 공리 엔진이 자체 정밀 도메인 가드를 가지므로 `goal_action` 분류 누락으로 차단되지 않도록 직접 실행)
        if not math_only_choices:
            self.formal_case_logic.sync(shelf=self.shelf, synonym_lexicon=self.synonym_lexicon, anchor_kernel=self.anchor_kernel)
            case_res = self.formal_case_logic.solve(cleaned_q, alive_choices, is_neg=is_neg_pre)
            if (
                case_res is not None
                and case_res.get("choice_key") is not None
                and str(case_res["choice_key"]) not in rejected_choice_keys
                and str(case_res.get("answer", "")) not in rejected_answers
            ):
                return (
                    0.90,
                    str(case_res["answer"]),
                    str(case_res["choice_key"]),
                    float(case_res["confidence"]),
                    9.0,
                    f"시험지4영역[{sheet_map.goal_action}] → {case_res['detail']}",
                    str(case_res["method_tag"]),
                )

        # 2b) 양방향 인코더(`D139` 격리) 장문 독해: 950자 초과 장문(SAT 4000자 · 수능 국어 1300자)은 초점 근거 창으로 압축해 직결!
        enc_passage = embedded_passage if len(embedded_passage) >= 80 else cleaned_q
        if bogi_parsed is None and not math_only_choices and len(enc_passage) >= 90 and self.encoder is not None:
            enc_stem = focused_stem or cleaned_q
            min_enc_conf = 0.80
            if len(enc_passage) > 950:
                from ..encoder.discourse_coord_encoder import parse_structured_exam_text as _parse_struct_q

                p_struct = _parse_struct_q(cleaned_q)
                win_sents, _ = self.discourse_encoder._select_focused_window(p_struct, max_sents=7)
                enc_passage = " ".join(win_sents)[:880]
                min_enc_conf = 0.86
            if 90 <= len(enc_passage) <= 950:
                p_res = self.encoder.evaluate_passage_mcq(
                    passage_text=enc_passage,
                    question_text=enc_stem,
                    choices=alive_choices,
                    agent=self.agent,
                    rejected_choice_keys=rejected_choice_keys,
                )
                if p_res.get("status") == "ANSWER" and p_res.get("choice_key") is not None and float(p_res.get("confidence", 0.0)) >= min_enc_conf:
                    return (
                        0.88,
                        str(p_res.get("answer", "")),
                        str(p_res["choice_key"]),
                        float(p_res["confidence"]),
                        8.5,
                        f"양방향 지문 독해[{p_res['encoding'].macro_gestalt.topology_kind}]: {p_res.get('detail', '')}",
                        "BIDIRECTIONAL_PASSAGE_ENCODER",
                    )

        # 2c) Step 6C-1 + 7.4 (축 C) 범용 담화·문맥어휘·역정의·2-홉 브리지 인코더
        if bogi_parsed is None and not math_only_choices:
            self.discourse_encoder.sync(shelf=self.shelf, synonym_lexicon=self.synonym_lexicon, anchor_kernel=self.anchor_kernel)
            disc_res = self.discourse_encoder.score_focused_passage_reading_mcq(
                question_text=cleaned_q,
                choices=alive_choices,
                is_neg=is_neg_pre,
            )
            if disc_res is not None and disc_res.get("choice_key") is not None:
                return (
                    0.87,
                    str(disc_res["answer"]),
                    str(disc_res["choice_key"]),
                    float(disc_res["confidence"]),
                    8.6,
                    str(disc_res["detail"]),
                    str(disc_res["method_tag"]),
                )

            rev_res = self.discourse_encoder.score_reverse_definition_and_2hop_mcq(
                question_text=cleaned_q,
                choices=alive_choices,
                is_neg=is_neg_pre,
            )
            if rev_res is not None and rev_res.get("choice_key") is not None:
                return (
                    0.88,
                    str(rev_res["answer"]),
                    str(rev_res["choice_key"]),
                    float(rev_res["confidence"]),
                    8.8,
                    str(rev_res["detail"]),
                    str(rev_res["method_tag"]),
                )

        # Rung 2: 근거 수집 (내장 지문 + 변수 바인딩 + 내부 기억 + 고정 백과사전 v6)
        is_neg = any(m in (focused_stem or cleaned_q).lower() for m in _NEGATION_MARKERS)
        evidence_corpus: List[str] = []

        if embedded_passage:
            evidence_corpus.append(embedded_passage)

        # (0.5) Step 5.5A `HelixVariableBinder`: 지문 내 미명명 기호(`A/B/C`, `(가)/(나)`)를 백과사전으로 바인딩!
        var_bindings, bound_passages = self._bind_passage_placeholders(focused_stem or cleaned_q, embedded_passage)
        if bound_passages:
            evidence_corpus.extend(bound_passages)

        # (a) 질의·보기·선지 속 알려진 개체로 내부 기억에서 확인된 사실 수집 (O(1) 엔티티 필터!)
        q_terms = _tokenize_terms(f"{entity} {focused_stem or cleaned_q}")
        extra_terms: List[str] = []
        if bogi_parsed is not None:
            for st_txt in bogi_parsed[0].values():
                extra_terms.extend(_tokenize_terms(st_txt))
        for ch in alive_choices:
            extra_terms.extend(_tokenize_terms(str(ch.get("text", ""))))

        cand_ents_ordered: List[str] = []
        seen_e: Set[str] = set()
        for t in ([entity] if entity else []) + list(var_bindings.values()) + q_terms[:10] + extra_terms[:14]:
            if t and t not in seen_e:
                seen_e.add(t)
                cand_ents_ordered.append(t)

        active_facts, _ = self._get_cached_pframe()
        mem_scopes = (
            scope, "현실", "EN", "철학_스토아", "철학_유교", "의무론", "공리주의",
            "물리", "화학", "경제", "수학", "생물", "역사", "법학", "사회", "지리",
        )
        for ent_cand in cand_ents_ordered:
            resolved_ents = self._resolve_entity_variants(ent_cand)
            if not resolved_ents:
                continue
            for res_ent in resolved_ents:
                for sc_try in mem_scopes:
                    for rel_try in (relation, "definition", "property", "moral", "cause", "part_of", "equation_rule", "en_gloss"):
                        p_vals = active_facts.get((sc_try, rel_try, res_ent), [])
                        if p_vals:
                            for pv in p_vals[:4]:
                                evidence_corpus.append(f"{res_ent}은 {pv}.")

        # (b) 고정 백과사전 v5/v6/v8에서도 O(1) 정확 표제어 직조회 + BVH 파동 공명 근거 수집 (읽기 전용!)
        is_max_prof = (self.compute_profile == "max_scale")
        if self.shelf is not None and self.shelf.has_external_books():
            seen_pages: Set[Tuple[str, int]] = set()
            exact_ent_cap = 18 if is_max_prof else 12
            exact_lim = 3 if is_max_prof else 2
            for ent_cand in cand_ents_ordered[:exact_ent_cap]:
                if len(ent_cand) < 2:
                    continue
                cand_nk = _norm_key(ent_cand)
                cand_aliases = _ALIAS_NORM_MAP.get(cand_nk, (cand_nk,))
                for book in self.shelf.books.values():
                    if hasattr(book, "lookup_exact_norm"):
                        for al in cand_aliases:
                            for page in book.lookup_exact_norm(al, limit=exact_lim):
                                pk = (page.book_id, page.page_no)
                                if pk not in seen_pages:
                                    seen_pages.add(pk)
                                    evidence_corpus.append(f"{page.title}: {page.value}. {page.passage}")
            is_ko_ev = bool(re.search(r"[가-힣]", focused_stem or cleaned_q))
            wave_pairs = (("definition", "현실"),) if is_ko_ev else (("en_gloss", "EN"),)
            wave_ent_cap = 4 if is_max_prof else 2
            wave_topk = 4 if is_max_prof else 2
            for ent_cand in cand_ents_ordered[:wave_ent_cap]:
                if len(ent_cand) < 2:
                    continue
                cand_nk = _norm_key(ent_cand)
                cand_aliases = set(_ALIAS_NORM_MAP.get(cand_nk, (cand_nk,)))
                for book in self.shelf.books.values():
                    for rel_s, sc_s in wave_pairs:
                        for page, wsc in book.wave_search(ent_cand, relation=rel_s, scope=sc_s, top_k=wave_topk):
                            pk = (page.book_id, page.page_no)
                            if pk in seen_pages:
                                continue
                            p_tn, p_en = _norm_key(page.title), _norm_key(page.entity)
                            if wsc >= 0.62 and (p_tn in cand_aliases or p_en in cand_aliases or cand_nk in p_tn):
                                seen_pages.add(pk)
                                evidence_corpus.append(f"{page.title}: {page.value}. {page.passage}")

        ev_joined = " ".join(evidence_corpus).lower()
        if not ev_joined.strip():
            return 0.20, None, None, 0.0, 0.0, "선지 소거에 쓸 검증 근거 0건(억지 추측 거부)", "branch_d_elimination"

        # 문장 단위 근거 인덱스 구축 (standard: 150문장, max_scale: 320문장 풀파워!)
        sent_cap = 320 if is_max_prof else 150
        ev_sentences: List[str] = []
        for chunk in evidence_corpus:
            ev_sentences.extend(_split_evidence_sentences(chunk))
            if len(ev_sentences) >= sent_cap + 30:
                break
        ev_sentences = ev_sentences[:sent_cap]
        ev_token_sets = [set(t.lower() for t in _tokenize_terms(s)) for s in ev_sentences]
        ev_stem_sets = [{_light_stem_en(t) for t in s_set if t.isascii() and len(t) >= 5} for s_set in ev_token_sets]
        ev_lows = [s.lower() for s in ev_sentences]
        focus_terms = {t.lower() for t in _tokenize_terms(focused_stem or cleaned_q)}

        # (c) `<보기> ㄱ·ㄴ·ㄷ·ㄹ` 또는 `갑·을·병·정` 조합형 문항 전용 진술 검증기!
        #     핵심 반환각 가드: 사례 지문 단어 재사용만으로 오답 진술이 참(+)으로 오인되지 않도록,
        #     외부 지식(기억/백과/변수 바인딩) 또는 명시적 반박(-)이 확인된 고신뢰 진술이 >=2건일 때만 채택!
        if bogi_parsed is not None:
            stmts, ch_label_map = bogi_parsed
            has_external_grounding = bool(var_bindings) or (len(evidence_corpus) > (1 if embedded_passage else 0))
            stmt_scores: Dict[str, float] = {}
            evidenced_stmts = 0
            has_refutation = False
            for lbl, st_txt in stmts.items():
                st_expanded = st_txt
                for sym, resolved_name in var_bindings.items():
                    if len(sym) == 1:
                        st_expanded = re.sub(rf"(?<![A-Za-z]){re.escape(sym)}(?![A-Za-z])", resolved_name, st_expanded)
                    else:
                        st_expanded = st_expanded.replace(sym, resolved_name)
                sc_s, hits_s, _ = _score_proposition_against_sentences(
                    st_expanded,
                    ev_sentences,
                    ev_token_sets,
                    ev_lows,
                    focus_terms=focus_terms,
                    ev_stem_sets=ev_stem_sets,
                    synonym_lexicon=self.synonym_lexicon,
                )
                stmt_scores[lbl] = sc_s
                if sc_s <= -0.35:
                    has_refutation = True
                if abs(sc_s) >= 0.42 and hits_s >= 2:
                    evidenced_stmts += 1
            if evidenced_stmts >= 2 and (has_external_grounding and (has_refutation or bool(var_bindings) or evidenced_stmts >= 3)):
                all_lbls = set(stmts.keys())
                combo_scored: List[Tuple[float, str, str]] = []
                for ch in alive_choices:
                    ck = str(ch.get("key", ""))
                    ct = str(ch.get("text", ""))
                    inc = ch_label_map.get(ck)
                    if not inc:
                        continue
                    exc = all_lbls - inc
                    c_sc = sum(stmt_scores.get(l, 0.0) for l in inc) - 0.65 * sum(stmt_scores.get(l, 0.0) for l in exc)
                    if is_neg:
                        c_sc = -c_sc
                    combo_scored.append((c_sc, ck, ct))
                if len(combo_scored) >= 2:
                    combo_scored.sort(key=lambda x: x[0], reverse=True)
                    top_sc, top_k, top_t = combo_scored[0]
                    sec_sc = combo_scored[1][0]
                    c_margin = top_sc - sec_sc
                    th_b = self.threshold_calibrator.thresholds
                    if top_sc >= th_b.bogi_min_top and c_margin >= th_b.bogi_min_margin:
                        conf = min(0.94, 0.64 + min(0.16, top_sc * 0.20) + min(0.14, c_margin * 0.35))
                        st_summary = ", ".join(f"{k}:{v:+.2f}" for k, v in stmt_scores.items())
                        b_tag = f" [바인딩:{','.join(f'{k}={v}' for k, v in var_bindings.items())}]" if var_bindings else ""
                        return (
                            0.85,
                            top_t,
                            top_k,
                            conf,
                            8.5,
                            f"<보기> 진술 검증 조합 일치(선지 {top_k}, margin={c_margin:.2f}, {st_summary}){b_tag}",
                            "BOGI_STATEMENT_VERIFIER",
                        )
            return 0.24, None, None, 0.28, 2.0, f"<보기> 진술 근거 부족(고신뢰 검증 {evidenced_stmts}/{len(stmts)}건, 정직 기권)", "branch_d_elimination"

        # (d) Step 5.5A 일반 객관식: 선지 간 변별 대조 가중치(Discriminative Contrast) + 문장 정렬 극성 점수!
        choice_term_lists: List[List[str]] = [[t.lower() for t in _tokenize_terms(str(ch.get("text", "")))] for ch in alive_choices]
        term_df: Dict[str, int] = {}
        for ctl in choice_term_lists:
            for t in set(ctl):
                term_df[t] = term_df.get(t, 0) + 1
        n_alive = max(1, len(alive_choices))
        discrim_weights: Dict[str, float] = {}
        for t, df in term_df.items():
            if n_alive >= 3 and df / n_alive >= 0.60:
                discrim_weights[t] = 0.25  # 모든 선지에 공통으로 반복되는 상투어 감쇠
            elif df == 1:
                discrim_weights[t] = 1.45  # 해당 선지만의 고유 변별 어근 증폭!
            else:
                discrim_weights[t] = 0.90

        ev_stems = {st for s_st in ev_stem_sets for st in s_st}
        ev_all_tokens = {tk for s_tk in ev_token_sets for tk in s_tk}
        scored: List[Tuple[float, str, str, int, float]] = []
        for ch, c_terms in zip(alive_choices, choice_term_lists):
            ck = str(ch.get("key", ""))
            ct = str(ch.get("text", ""))
            ct_expanded = ct
            for sym, resolved_name in var_bindings.items():
                if len(sym) == 1:
                    ct_expanded = re.sub(rf"(?<![A-Za-z]){re.escape(sym)}(?![A-Za-z])", resolved_name, ct_expanded)
                else:
                    ct_expanded = ct_expanded.replace(sym, resolved_name)

            c_denom = max(1.0, sum(discrim_weights.get(t, 1.0) for t in c_terms))
            lex_w_hits = 0.0
            lex_cnt = 0
            for t in c_terms:
                t_stem = _light_stem_en(t) if (t.isascii() and len(t) >= 5) else ""
                if t in ev_joined or (t_stem and t_stem in ev_stems):
                    lex_w_hits += discrim_weights.get(t, 1.0)
                    lex_cnt += 1
                elif self.synonym_lexicon is not None and (
                    self.synonym_lexicon.matches_synonym_in_set(t, ev_all_tokens, ev_stems)
                    or (t_stem and (
                        self.synonym_lexicon.matches_synonym_in_set(t_stem, ev_all_tokens, ev_stems)
                        or self.synonym_lexicon.matches_synonym_in_set(t_stem + "e", ev_all_tokens, ev_stems)
                    ))
                ):
                    lex_w_hits += 0.72 * discrim_weights.get(t, 1.0)
                    lex_cnt += 1
            lex_sup = min(1.0, lex_w_hits / c_denom)
            sent_sc, sent_hits, _ = _score_proposition_against_sentences(
                ct_expanded,
                ev_sentences,
                ev_token_sets,
                ev_lows,
                focus_terms=focus_terms,
                token_weights=discrim_weights,
                ev_stem_sets=ev_stem_sets,
                synonym_lexicon=self.synonym_lexicon,
            )
            if sent_sc < -0.25:
                comb = sent_sc
            else:
                comb = 0.64 * max(0.0, sent_sc) + 0.36 * lex_sup
            scored.append((comb, ck, ct, max(lex_cnt, sent_hits), lex_sup))

        if is_neg:
            th_n = self.threshold_calibrator.thresholds
            max_sup = max(s[0] for s in scored)
            min_sup = min(s[0] for s in scored)
            if max_sup < th_n.elim_neg_min_max_sup and min_sup > -0.28:
                # Step 13-2: 동결 학습형 Signal-Wave JEPA(광학 시간 반사 + 180° ANC) 최우선 판정!
                if (
                    self.signal_wave_jepa is not None
                    and self.signal_wave_jepa.frozen
                    and self.signal_wave_jepa.train_steps > 0
                    and embedded_passage
                    and len(embedded_passage) >= 60
                ):
                    jepa_neg = self.signal_wave_jepa.score_mcq_choices(
                        stem_text=focused_stem or cleaned_q,
                        passage_text=embedded_passage,
                        choices=alive_choices,
                        is_neg=True,
                        max_sentences=96 if is_max_prof else 48,
                    )
                    if jepa_neg is not None and jepa_neg["choice_key"] not in rejected_choice_keys:
                        soc_n = self.socratic_engine.audit_candidate(
                            question_text=focused_stem or cleaned_q,
                            passage_text=embedded_passage,
                            choices=alive_choices,
                            proposed_key=str(jepa_neg["choice_key"]),
                            proposed_text=str(jepa_neg["answer"]),
                            proposed_confidence=float(jepa_neg["confidence"]),
                            is_neg=True,
                            runner_up_key=jepa_neg.get("runner_up_key"),
                            runner_up_text=jepa_neg.get("runner_up_text"),
                            score_margin=float(jepa_neg.get("margin", 0.14)),
                            precomputed_passage=getattr(self.signal_wave_jepa, "_last_mcq_passage_waves", None),
                        )
                        if soc_n.verdict != "HONEST_ABSTAIN" and soc_n.final_choice_key:
                            return (0.85, str(soc_n.final_answer_text or jepa_neg["answer"]), str(soc_n.final_choice_key), float(jepa_neg["confidence"]), 8.5, f"{jepa_neg['detail']} [Socratic:{soc_n.verdict}]", str(jepa_neg["method_tag"]))
                    # Phase 5: 1-샷 기권 시 복합/예외 지문 4층 도트 정비 다단계 롤아웃 승격 탐색!
                    if len(embedded_passage) >= 110 and any(m in embedded_passage.lower() for m in ("<보기>", "단,", "다만", "그러나", "however", "except", "tabular")):
                        mech_n = self.mechanic_thinker.solve_multistep_rollout(
                            question_text=focused_stem or cleaned_q,
                            passage_text=embedded_passage,
                            choices=alive_choices,
                            is_neg=True,
                            rejected_choice_keys=rejected_choice_keys,
                            max_sentences=96 if is_max_prof else 48,
                        )
                        if mech_n is not None and mech_n.choice_key and mech_n.choice_key not in rejected_choice_keys:
                            return (0.85, str(mech_n.answer or ""), str(mech_n.choice_key), float(mech_n.confidence), 8.5, mech_n.detail, mech_n.method_tag)
                # Step 13 Phase 4 정밀도 정화: Wave-JEPA 장착 시 구형 비학습 Bag-of-Waves(0/13 잡음) 완전 비활성화!
                if self.signal_wave_jepa is None and embedded_passage and len(embedded_passage) >= 80:
                    swf_neg = self.semantic_wave_field.solve_semantic_wave_mcq(
                        stem_text=focused_stem or cleaned_q,
                        passage_text=embedded_passage,
                        choices=alive_choices,
                        is_neg=True,
                        min_top=0.22,
                        min_margin=0.095,
                        use_encyclopedia=True,
                    )
                    if swf_neg is not None and swf_neg["choice_key"] not in rejected_choice_keys:
                        return (0.82, str(swf_neg["answer"]), str(swf_neg["choice_key"]), float(swf_neg["confidence"]), 8.0, str(swf_neg["detail"]), str(swf_neg["method_tag"]))
                return 0.25, None, None, 0.0, 0.0, "부정형 소거용 참/반박 근거 부족(정직 기권)", "branch_d_elimination"
            scored.sort(key=lambda x: (x[0], x[3]))
            best_sup, best_k, best_t, _, _ = scored[0]
            second_sup = scored[1][0] if len(scored) >= 2 else max_sup
            margin = second_sup - best_sup
            if margin < th_n.elim_neg_min_margin:
                if (
                    self.signal_wave_jepa is not None
                    and self.signal_wave_jepa.frozen
                    and self.signal_wave_jepa.train_steps > 0
                    and embedded_passage
                    and len(embedded_passage) >= 60
                ):
                    jepa_neg2 = self.signal_wave_jepa.score_mcq_choices(
                        stem_text=focused_stem or cleaned_q,
                        passage_text=embedded_passage,
                        choices=alive_choices,
                        is_neg=True,
                        max_sentences=96 if is_max_prof else 48,
                    )
                    if jepa_neg2 is not None and jepa_neg2["choice_key"] not in rejected_choice_keys:
                        soc_n2 = self.socratic_engine.audit_candidate(
                            question_text=focused_stem or cleaned_q,
                            passage_text=embedded_passage,
                            choices=alive_choices,
                            proposed_key=str(jepa_neg2["choice_key"]),
                            proposed_text=str(jepa_neg2["answer"]),
                            proposed_confidence=float(jepa_neg2["confidence"]),
                            is_neg=True,
                            runner_up_key=jepa_neg2.get("runner_up_key"),
                            runner_up_text=jepa_neg2.get("runner_up_text"),
                            score_margin=float(jepa_neg2.get("margin", 0.14)),
                            precomputed_passage=getattr(self.signal_wave_jepa, "_last_mcq_passage_waves", None),
                        )
                        if soc_n2.verdict != "HONEST_ABSTAIN" and soc_n2.final_choice_key:
                            return (0.85, str(soc_n2.final_answer_text or jepa_neg2["answer"]), str(soc_n2.final_choice_key), float(jepa_neg2["confidence"]), 8.5, f"{jepa_neg2['detail']} [Socratic:{soc_n2.verdict}]", str(jepa_neg2["method_tag"]))
                    if len(embedded_passage) >= 110 and any(m in embedded_passage.lower() for m in ("<보기>", "단,", "다만", "그러나", "however", "except", "tabular")):
                        mech_n2 = self.mechanic_thinker.solve_multistep_rollout(
                            question_text=focused_stem or cleaned_q,
                            passage_text=embedded_passage,
                            choices=alive_choices,
                            is_neg=True,
                            rejected_choice_keys=rejected_choice_keys,
                            max_sentences=96 if is_max_prof else 48,
                        )
                        if mech_n2 is not None and mech_n2.choice_key and mech_n2.choice_key not in rejected_choice_keys:
                            return (0.85, str(mech_n2.answer or ""), str(mech_n2.choice_key), float(mech_n2.confidence), 8.5, mech_n2.detail, mech_n2.method_tag)
                if self.signal_wave_jepa is None and embedded_passage and len(embedded_passage) >= 80:
                    swf_neg2 = self.semantic_wave_field.solve_semantic_wave_mcq(
                        stem_text=focused_stem or cleaned_q,
                        passage_text=embedded_passage,
                        choices=alive_choices,
                        is_neg=True,
                        min_top=0.22,
                        min_margin=0.095,
                        use_encyclopedia=True,
                    )
                    if swf_neg2 is not None and swf_neg2["choice_key"] not in rejected_choice_keys:
                        return (0.82, str(swf_neg2["answer"]), str(swf_neg2["choice_key"]), float(swf_neg2["confidence"]), 8.0, str(swf_neg2["detail"]), str(swf_neg2["method_tag"]))
                return 0.30, None, None, 0.35, 2.5, f"부정형 소거 마진 부족({margin:.2f})", "branch_d_elimination"
            conf = min(0.93, 0.62 + min(0.31, margin * 0.65))
            return 0.78, best_t, best_k, conf, 7.5, f"부정형 반례 소거 성공(선지 {best_k}, 타 선지 {second_sup:.2f} vs {best_sup:.2f})", "ELIMINATION_NEG"
        else:
            # 반환각 정밀 게이트: 초장문 지문(>=350자, SAT Reading/수능 문학·비문학)의 어휘 함정 오답을 차단하고,
            # 다중 어근 문장 정렬과 뚜렷한 변별 마진이 확인된 경우에만 답안을 확정한다!
            is_long_prose = len(embedded_passage) >= 350
            min_top = 0.50 if is_long_prose else 0.36
            min_margin = 0.20 if is_long_prose else 0.14
            min_hits = 2 if is_long_prose else 1

            scored.sort(key=lambda x: (x[0], x[3]), reverse=True)
            best_sup, best_k, best_t, best_hits, best_lex = scored[0]
            second_sup = scored[1][0] if len(scored) >= 2 else 0.0
            margin = best_sup - second_sup
            # 1단어 개념 선지(예: "삼권분립")가 정확 일치할 때만 1히트 허용, 그 외는 다중 어근 요구
            one_term_exact = (best_hits == 1 and best_sup >= 0.68 and not is_long_prose)
            if (best_hits < max(min_hits, 2) and not one_term_exact) or best_sup < min_top or (len(scored) >= 2 and margin < min_margin):
                ev_text_swf = embedded_passage if len(embedded_passage) >= 80 else " ".join(ev_sentences[:18])
                # Step 13-2: 동결 학습형 Signal-Wave JEPA(광학 시간 반사 + 역할-위상 180° ANC) 최우선 판정!
                if (
                    self.signal_wave_jepa is not None
                    and self.signal_wave_jepa.frozen
                    and self.signal_wave_jepa.train_steps > 0
                    and len(ev_text_swf) >= 60
                ):
                    jepa_pos = self.signal_wave_jepa.score_mcq_choices(
                        stem_text=focused_stem or cleaned_q,
                        passage_text=ev_text_swf,
                        choices=alive_choices,
                        is_neg=False,
                        max_sentences=96 if is_max_prof else 48,
                    )
                    if jepa_pos is not None and jepa_pos["choice_key"] not in rejected_choice_keys:
                        soc_p = self.socratic_engine.audit_candidate(
                            question_text=focused_stem or cleaned_q,
                            passage_text=ev_text_swf,
                            choices=alive_choices,
                            proposed_key=str(jepa_pos["choice_key"]),
                            proposed_text=str(jepa_pos["answer"]),
                            proposed_confidence=float(jepa_pos["confidence"]),
                            is_neg=False,
                            runner_up_key=jepa_pos.get("runner_up_key"),
                            runner_up_text=jepa_pos.get("runner_up_text"),
                            score_margin=float(jepa_pos.get("margin", 0.12)),
                            precomputed_passage=getattr(self.signal_wave_jepa, "_last_mcq_passage_waves", None),
                        )
                        if soc_p.verdict != "HONEST_ABSTAIN" and soc_p.final_choice_key:
                            return (0.86, str(soc_p.final_answer_text or jepa_pos["answer"]), str(soc_p.final_choice_key), min(0.95, float(jepa_pos["confidence"]) + soc_p.confidence_delta), 8.6, f"{jepa_pos['detail']} [Socratic:{soc_p.verdict}]", str(jepa_pos["method_tag"]))
                    # Phase 5: 1-샷 기권 시 복합/예외 지문 4층 도트 정비 다단계 롤아웃 승격 탐색!
                    if len(ev_text_swf) >= 110 and any(m in ev_text_swf.lower() for m in ("<보기>", "단,", "다만", "그러나", "however", "except", "tabular")):
                        mech_p = self.mechanic_thinker.solve_multistep_rollout(
                            question_text=focused_stem or cleaned_q,
                            passage_text=ev_text_swf,
                            choices=alive_choices,
                            is_neg=False,
                            rejected_choice_keys=rejected_choice_keys,
                            max_sentences=96 if is_max_prof else 48,
                        )
                        if mech_p is not None and mech_p.choice_key and mech_p.choice_key not in rejected_choice_keys:
                            return (0.86, str(mech_p.answer or ""), str(mech_p.choice_key), float(mech_p.confidence), 8.6, mech_p.detail, mech_p.method_tag)
                # Step 13 Phase 4 정밀도 정화: Wave-JEPA 장착 시 구형 비학습 Bag-of-Waves(0/13 순수 잡음) 완전 비활성화!
                if self.signal_wave_jepa is None and len(ev_text_swf) >= 80:
                    swf_pos = self.semantic_wave_field.solve_semantic_wave_mcq(
                        stem_text=focused_stem or cleaned_q,
                        passage_text=ev_text_swf,
                        choices=alive_choices,
                        is_neg=False,
                        min_top=0.62,
                        min_margin=0.22,
                        use_encyclopedia=True,
                    )
                    if swf_pos is not None and swf_pos["choice_key"] not in rejected_choice_keys:
                        return (0.83, str(swf_pos["answer"]), str(swf_pos["choice_key"]), float(swf_pos["confidence"]), 8.2, str(swf_pos["detail"]), str(swf_pos["method_tag"]))
                return 0.25, None, None, 0.30, 2.0, f"긍정형 선지 근거/마진 부족(top={best_sup:.2f}, margin={margin:.2f}, hits={best_hits})", "branch_d_elimination"
            conf = min(0.95, 0.60 + min(0.22, best_sup * 0.32) + min(0.13, margin * 0.40))
            return 0.80, best_t, best_k, conf, 8.0, f"변별 대조 문장정렬 소거(선지 {best_k}, score={best_sup:.2f}, margin={margin:.2f})", "ELIMINATION_POS"

    # ------------------------------------------------------------------
    # 단일 라운드: 병렬 가지 뻗기 -> 연속 반감 가지치기 -> Rung-2 심화 탐색
    # ------------------------------------------------------------------
    def think_round(
        self,
        scope: str = "현실",
        entity: str = "",
        relation: str = "definition",
        question_text: str = "",
        choices: Optional[Sequence[Dict[str, Any]]] = None,
        math_spec: Optional[Dict[str, Any]] = None,
        rejected_answers: Optional[Set[str]] = None,
        rejected_choice_keys: Optional[Set[str]] = None,
        failed_strategies: Optional[Set[str]] = None,
        round_idx: int = 1,
        use_pruning: bool = True,
        use_notebook: bool = True,
    ) -> Dict[str, Any]:
        """1개 사고 라운드: 4가지 병렬 뻗기 -> 연속 반감 가지치기 -> 생존 가지 심화 탐색 (`.helixmem` 0% 변이!)."""
        t_round0 = time.perf_counter()
        self.last_geo_board_snapshot = None
        self.last_geo_frames_ascii = []
        self.last_exam_sheet_map = None
        self.last_coord_animation = None
        rej_ans = set(rejected_answers or set())
        rej_keys = set(rejected_choice_keys or set())
        fail_strats = set(failed_strategies or set())

        prob_type = self.notebook.classify_problem_type(
            scope=scope,
            entity=entity,
            relation=relation,
            question_text=question_text,
            choices=choices,
            math_spec=math_spec,
        )

        # ---- Step 14: 백색광 통합 파동 버스 · 광학 프리즘 · AC 역률 보상 중앙 합주 경로! ----
        wl_bus = self.white_light_bus
        if wl_bus is not None and getattr(wl_bus.config, "enabled", False):
            if choices:
                wl_rep = wl_bus.process_mcq(
                    scope=scope,
                    entity=entity,
                    relation=relation,
                    question_text=question_text,
                    choices=choices,
                    math_spec=math_spec,
                    rejected_answers=rej_ans,
                    rejected_choice_keys=rej_keys,
                    force_attempt=False,
                )
                geo_snap_wl: Optional[Dict[str, Any]] = None
                if self.last_geo_board_snapshot is not None:
                    geo_snap_wl = {
                        "mode": self.last_geo_board_snapshot.mode,
                        "title": self.last_geo_board_snapshot.title,
                        "summary_ko": self.last_geo_board_snapshot.summary_ko,
                        "ascii_plot": self.last_geo_board_snapshot.ascii_plot,
                        "frames_ascii": list(self.last_geo_frames_ascii),
                        "points": list(self.last_geo_board_snapshot.points),
                    }
                active_n = len(wl_rep.participating_bands)
                self.total_branches_spawned += 8
                self.total_branches_pruned += max(0, 8 - active_n)
                self.total_deep_runs += max(1, active_n)
                return {
                    "round_idx": round_idx,
                    "problem_type": prob_type,
                    "status": wl_rep.status,
                    "answer": wl_rep.answer,
                    "choice_key": wl_rep.choice_key,
                    "winning_strategy": "white_light_prism_bus",
                    "confidence": round(float(wl_rep.confidence), 4),
                    "evidence": wl_rep.evidence_ko,
                    "source_tag": wl_rep.source_tag,
                    "rung1_top1_strategy": "white_light_prism_bus",
                    "branches_spawned": 8,
                    "branches_pruned": max(0, 8 - active_n),
                    "branches_deep_run": active_n,
                    "prune_ratio": round(max(0, 8 - active_n) / 8.0, 4),
                    "elapsed_ms": round(float(wl_rep.elapsed_ms), 3),
                    "branches": [],
                    "geo_board_snapshot": geo_snap_wl,
                    "exam_sheet_map": self.last_exam_sheet_map.to_summary_dict() if self.last_exam_sheet_map is not None else None,
                    "coord_animation": self.last_coord_animation.to_summary_dict() if self.last_coord_animation is not None else None,
                    "white_light_report": wl_rep.to_ui_spectrum_dict(),
                }
            else:
                # 비객관식 일반 대화·코딩·윤리·논리오류: S0 윤리 차단 / AST 코드 시뮬 / 논리오류 우선 합주!
                wl_gen = wl_bus.process_general(
                    scope=scope,
                    entity=entity,
                    relation=relation,
                    question_text=question_text,
                    math_spec=math_spec,
                )
                if wl_gen.status == "ANSWER" and wl_gen.source_tag in (
                    "WHITE_LIGHT_S0_ETHICS_SHIELD",
                    "WHITE_LIGHT_AST_CODE_SIM",
                    "WHITE_LIGHT_UV_FALLACY_DIAGNOSIS",
                ):
                    active_n = len(wl_gen.participating_bands)
                    return {
                        "round_idx": round_idx,
                        "problem_type": prob_type,
                        "status": wl_gen.status,
                        "answer": wl_gen.answer,
                        "choice_key": None,
                        "winning_strategy": "white_light_prism_bus",
                        "confidence": round(float(wl_gen.confidence), 4),
                        "evidence": wl_gen.evidence_ko,
                        "source_tag": wl_gen.source_tag,
                        "rung1_top1_strategy": "white_light_prism_bus",
                        "branches_spawned": 8,
                        "branches_pruned": max(0, 8 - active_n),
                        "branches_deep_run": active_n,
                        "prune_ratio": round(max(0, 8 - active_n) / 8.0, 4),
                        "elapsed_ms": round(float(wl_gen.elapsed_ms), 3),
                        "branches": [],
                        "geo_board_snapshot": None,
                        "exam_sheet_map": None,
                        "coord_animation": None,
                        "white_light_report": wl_gen.to_ui_spectrum_dict(),
                    }

        # ---- Phase 1: Rung-1 경량 병렬 탐사 (4개 가지 동시 뻗기) ----
        records: List[BranchRecord] = []
        for idx, strat in enumerate(BRANCH_STRATEGIES):
            bid = f"R{round_idx}-B{idx + 1}"
            self.total_branches_spawned += 1
            t_s = time.perf_counter()

            # 단일-경로 전략(`direct_wave_sonar`)이 이미 X를 받았다면 즉시 가지치기;
            # 다중-후보 전략(카메라 전환·백과사전·선지 소거)은 rejected_answers를 배제한 다음 후보로 백트래킹 가능하되
            # 미시도 대안 전략에 우선권을 주도록 다양성 패널티(-0.12)를 부여한다!
            if strat == "direct_wave_sonar" and strat in fail_strats:
                records.append(
                    BranchRecord(
                        branch_id=bid,
                        strategy=strat,
                        rung1_score=0.0,
                        notebook_bonus=0.0,
                        rung1_combined=0.0,
                        rung1_ms=0.0,
                        survived_rung1=False,
                        prune_reason="prior_ox_failed_single_path",
                    )
                )
                continue

            r1_cand: Optional[str] = None
            r1_ck: Optional[str] = None
            if strat == "direct_wave_sonar":
                r1_sc, r1_cand, _, scr, ev, src = self._eval_branch_direct_sonar(scope, entity, relation, question_text, rej_ans, run_deep=False)
            elif strat == "cross_camera_analogy":
                r1_sc, r1_cand, _, scr, ev, src = self._eval_branch_cross_camera(scope, entity, relation, question_text, rej_ans, run_deep=False)
            elif strat == "locked_encyclopedia_v5":
                r1_sc, r1_cand, _, scr, ev, src = self._eval_branch_encyclopedia(
                    scope, entity, relation, question_text, rej_ans, run_deep=False, is_mcq=bool(choices)
                )
            else:
                r1_sc, r1_cand, r1_ck, _, scr, ev, src = self._eval_branch_coord_and_elimination(
                    scope, entity, relation, question_text, choices, math_spec, rej_ans, rej_keys, run_deep=False
                )

            r1_ms = (time.perf_counter() - t_s) * 1000.0
            nb_bonus = self.notebook.get_priority_bonus(prob_type, strat) if (use_notebook and r1_sc > 0.05) else 0.0
            diversity_penalty = -0.12 if strat in fail_strats else 0.0
            combined = max(0.0, r1_sc + nb_bonus + diversity_penalty)

            prune_reason = ""
            if r1_sc <= 0.05:
                prune_reason = "no_rung1_feasibility"
            elif r1_cand is not None and r1_cand in rej_ans:
                prune_reason = "repeats_rejected_x_answer"

            records.append(
                BranchRecord(
                    branch_id=bid,
                    strategy=strat,
                    rung1_score=r1_sc,
                    notebook_bonus=nb_bonus,
                    rung1_combined=combined,
                    rung1_ms=r1_ms,
                    survived_rung1=(prune_reason == ""),
                    prune_reason=prune_reason,
                    candidate_answer=r1_cand,
                    candidate_choice_key=r1_ck,
                    cfar_scr=scr,
                    evidence=ev,
                    source_tag=src,
                )
            )

        # ---- Phase 2: 연속 반감 가지치기 (Successive Halving Pruning, 발견 67) ----
        feasible = [rec for rec in records if rec.survived_rung1]
        feasible.sort(key=lambda r: r.rung1_combined, reverse=True)
        rung1_top1_strategy = feasible[0].strategy if feasible else None

        if use_pruning and len(feasible) >= 2:
            # 연속 반감: 상위 ceil(len/2)개만 Rung-2로 승격, 하위 절반은 조기 가지치기!
            keep_k = max(1, math.ceil(len(feasible) / 2))
            for rec in feasible[keep_k:]:
                rec.survived_rung1 = False
                rec.prune_reason = "successive_halving_lower_half"

        survivors = [rec for rec in records if rec.survived_rung1]
        pruned_count = len(records) - len(survivors)
        self.total_branches_pruned += pruned_count

        # ---- Phase 3: 생존 가지 Rung-2 심화 탐색 ----
        for rec in survivors:
            self.total_deep_runs += 1
            t_d = time.perf_counter()
            if rec.strategy == "direct_wave_sonar":
                _, ans, conf, scr, ev, src = self._eval_branch_direct_sonar(scope, entity, relation, question_text, rej_ans, run_deep=True)
                ck = None
            elif rec.strategy == "cross_camera_analogy":
                _, ans, conf, scr, ev, src = self._eval_branch_cross_camera(scope, entity, relation, question_text, rej_ans, run_deep=True)
                ck = None
            elif rec.strategy == "locked_encyclopedia_v5":
                _, ans, conf, scr, ev, src = self._eval_branch_encyclopedia(
                    scope, entity, relation, question_text, rej_ans, run_deep=True, is_mcq=bool(choices)
                )
                ck = None
            else:
                _, ans, ck, conf, scr, ev, src = self._eval_branch_coord_and_elimination(
                    scope, entity, relation, question_text, choices, math_spec, rej_ans, rej_keys, run_deep=True
                )
            rec.rung2_executed = True
            rec.rung2_ms = (time.perf_counter() - t_d) * 1000.0
            rec.candidate_answer = ans
            rec.candidate_choice_key = ck
            rec.confidence = conf
            rec.cfar_scr = scr
            rec.evidence = ev
            rec.source_tag = src

        # ---- Phase 4: 최우수 검증 가지 선정 또는 정직 기권 (환각 차단!) ----
        # 객관식(choices 제공)일 때는 반드시 유효한 선지 키(`A/B/C/D`)가 매핑된 가지만 채택한다!
        is_mcq = bool(choices)
        is_math_only_mcq = _choices_are_math_only(choices)
        is_neg_q = any(m in _clean_question_stem(question_text).lower() for m in _NEGATION_MARKERS)
        if is_mcq and not is_neg_q and not is_math_only_mcq and choices:
            alive_ch = [
                ch for ch in choices
                if str(ch.get("key", "")) not in rej_keys and str(ch.get("text", "")) not in rej_ans
            ]
            for rec in survivors:
                if rec.candidate_choice_key is None and rec.candidate_answer is not None and alive_ch:
                    ans_low = str(rec.candidate_answer).lower()
                    ans_terms = set(t.lower() for t in _tokenize_terms(ans_low))
                    best_k, best_ov = None, 0.0
                    for ch in alive_ch:
                        ct = str(ch.get("text", "")).strip().lower()
                        ck = str(ch.get("key", ""))
                        if ct == ans_low or (len(ans_low) >= 3 and ans_low in ct) or (len(ct) >= 4 and ct in ans_low):
                            best_k, best_ov = ck, 1.0
                            break
                        c_terms = set(t.lower() for t in _tokenize_terms(ct))
                        if c_terms:
                            ov = len(ans_terms & c_terms) / max(1, min(len(ans_terms), len(c_terms)))
                            if ov > best_ov:
                                best_ov, best_k = ov, ck
                    if best_k is not None and best_ov >= 0.45:
                        rec.candidate_choice_key = best_k

        valid_fin = [
            rec for rec in survivors
            if rec.candidate_answer is not None
            and rec.candidate_answer not in rej_ans
            and (not is_mcq or (rec.candidate_choice_key is not None and rec.candidate_choice_key not in rej_keys))
            and rec.confidence >= self.min_confidence_thresh
        ]
        valid_fin.sort(
            key=lambda r: (
                1 if str(r.source_tag or "").startswith(("GEO_", "SCIENCE_WORLD_", "COORD_MATH_SOLVER", "FORMAL_", "ANIM_COORD_")) else 0,
                r.confidence,
                r.cfar_scr,
            ),
            reverse=True,
        )

        if valid_fin:
            win = valid_fin[0]
            status = "ANSWER"
            final_answer = win.candidate_answer
            final_choice = win.candidate_choice_key
            win_strat = win.strategy
            win_conf = win.confidence
            win_ev = win.evidence
            win_src = win.source_tag
        else:
            status = "ASK_EXTERNAL"
            final_answer = None
            final_choice = None
            win_strat = None
            win_conf = 0.0
            win_ev = "모든 추론 가지가 신뢰 문턱 미만 또는 모순으로 기각됨 -> 정직 기권(환각 차단)"
            win_src = "ABSTAIN_ALL_BRANCHES_FAILED"

        geo_snap_dict: Optional[Dict[str, Any]] = None
        if self.last_geo_board_snapshot is not None:
            geo_snap_dict = {
                "mode": self.last_geo_board_snapshot.mode,
                "title": self.last_geo_board_snapshot.title,
                "summary_ko": self.last_geo_board_snapshot.summary_ko,
                "ascii_plot": self.last_geo_board_snapshot.ascii_plot,
                "frames_ascii": list(self.last_geo_frames_ascii),
                "points": list(self.last_geo_board_snapshot.points),
            }

        return {
            "round_idx": round_idx,
            "problem_type": prob_type,
            "status": status,
            "answer": final_answer,
            "choice_key": final_choice,
            "winning_strategy": win_strat,
            "confidence": round(float(win_conf), 4),
            "evidence": win_ev,
            "source_tag": win_src,
            "rung1_top1_strategy": rung1_top1_strategy,
            "branches_spawned": len(records),
            "branches_pruned": pruned_count,
            "branches_deep_run": len(survivors),
            "prune_ratio": round(pruned_count / max(1, len(records)), 4),
            "elapsed_ms": round((time.perf_counter() - t_round0) * 1000.0, 3),
            "branches": [r.to_dict() for r in records],
            "geo_board_snapshot": geo_snap_dict,
            "exam_sheet_map": self.last_exam_sheet_map.to_summary_dict() if self.last_exam_sheet_map is not None else None,
            "coord_animation": self.last_coord_animation.to_summary_dict() if self.last_coord_animation is not None else None,
            "white_light_report": (
                self.white_light_bus.last_report.to_ui_spectrum_dict()
                if (self.white_light_bus is not None and self.white_light_bus.last_report is not None)
                else None
            ),
        }

    # ------------------------------------------------------------------
    # 공개 API 1: 단일 문제 다중 가지 추론 (`solve`)
    # ------------------------------------------------------------------
    def solve(
        self,
        scope: str = "현실",
        entity: str = "",
        relation: str = "definition",
        question_text: str = "",
        choices: Optional[Sequence[Dict[str, Any]]] = None,
        math_spec: Optional[Dict[str, Any]] = None,
        use_pruning: bool = True,
        use_notebook: bool = True,
    ) -> Dict[str, Any]:
        """1회 다중 가지 뻗기 + 연속 반감 가지치기 추론을 실행하고 Live2D 사고 트리 스냅샷을 갱신한다."""
        self.total_sessions += 1
        out = self.think_round(
            scope=scope,
            entity=entity,
            relation=relation,
            question_text=question_text,
            choices=choices,
            math_spec=math_spec,
            round_idx=1,
            use_pruning=use_pruning,
            use_notebook=use_notebook,
        )
        if out["status"] == "ASK_EXTERNAL":
            self.honest_abstentions += 1

        avatar_state = "EUREKA_SOLVED" if out["status"] == "ANSWER" else "HONEST_ASK"
        self.last_tree_snapshot = {
            "mode": "single_shot_branching",
            "avatar_state": avatar_state,
            "problem_type": out["problem_type"],
            "status": out["status"],
            "winning_strategy": out["winning_strategy"],
            "rounds": [out],
        }
        return out

    # ------------------------------------------------------------------
    # 공개 API 2: O/X 피드백 유계 끈기 루프 (`solve_with_ox_persistence`)
    # ------------------------------------------------------------------
    def solve_with_ox_persistence(
        self,
        ox_grader: Callable[[Optional[str], Optional[str]], bool],
        scope: str = "현실",
        entity: str = "",
        relation: str = "definition",
        question_text: str = "",
        choices: Optional[Sequence[Dict[str, Any]]] = None,
        math_spec: Optional[Dict[str, Any]] = None,
        max_rounds: int = 3,
        use_pruning: bool = True,
        update_notebook: bool = True,
    ) -> Dict[str, Any]:
        """정답을 절대 알려주지 않고 오직 O/X 판정만 받을 때의 유계 끈기 탐색 루프!

        - `ox_grader(answer, choice_key) -> bool`: 오직 `True(O)` 또는 `False(X)`만 반환한다.
        - `X`를 받으면 해당 오답/선지/실패 가지를 즉시 봉쇄하고, 최대 `max_rounds` 동안
          남은·대안 가지로 끈기 있게 재시도한다.
        - 단, 근거 없는 OOD 함정에서는 `status == 'ASK_EXTERNAL'`로 즉시 정직 기권한다(억지 찍기 0%!).
        """
        self.total_sessions += 1
        rejected_answers: Set[str] = set()
        rejected_choice_keys: Set[str] = set()
        failed_strategies: Set[str] = set()
        rounds_log: List[Dict[str, Any]] = []

        solved = False
        final_status = "ASK_EXTERNAL"
        final_answer: Optional[str] = None
        final_choice: Optional[str] = None
        winning_strategy: Optional[str] = None
        prob_type = ""

        for r_idx in range(1, max(1, int(max_rounds)) + 1):
            r_out = self.think_round(
                scope=scope,
                entity=entity,
                relation=relation,
                question_text=question_text,
                choices=choices,
                math_spec=math_spec,
                rejected_answers=rejected_answers,
                rejected_choice_keys=rejected_choice_keys,
                failed_strategies=failed_strategies,
                round_idx=r_idx,
                use_pruning=use_pruning,
                use_notebook=True,
            )
            prob_type = r_out["problem_type"]

            if r_out["status"] == "ASK_EXTERNAL":
                r_out["ox_feedback"] = "ABSTAIN_HONEST"
                rounds_log.append(r_out)
                self.honest_abstentions += 1
                final_status = "ASK_EXTERNAL"
                break

            is_correct = bool(ox_grader(r_out["answer"], r_out["choice_key"]))
            r_out["ox_feedback"] = "O" if is_correct else "X"
            rounds_log.append(r_out)

            if update_notebook and r_out["winning_strategy"]:
                self.notebook.record_external_outcome(prob_type, r_out["winning_strategy"], succeeded=is_correct)

            if is_correct:
                solved = True
                final_status = "ANSWER"
                final_answer = r_out["answer"]
                final_choice = r_out["choice_key"]
                winning_strategy = r_out["winning_strategy"]
                if r_idx > 1:
                    self.persistence_rescues += 1
                break
            else:
                # X 피드백 -> 오답·실패 선지·실패 전략 가지치기 후 다음 라운드 끈기 백트래킹!
                if r_out["answer"] is not None:
                    rejected_answers.add(str(r_out["answer"]))
                if r_out["choice_key"] is not None:
                    rejected_choice_keys.add(str(r_out["choice_key"]))
                if r_out["winning_strategy"]:
                    failed_strategies.add(str(r_out["winning_strategy"]))

        avatar_state = (
            "EUREKA_PERSISTENCE_RESCUE"
            if (solved and len(rounds_log) > 1)
            else ("EUREKA_SOLVED" if solved else "HONEST_ASK")
        )
        result = {
            "solved": solved,
            "status": final_status,
            "answer": final_answer,
            "choice_key": final_choice,
            "winning_strategy": winning_strategy,
            "rounds_used": len(rounds_log),
            "rescued_by_persistence": bool(solved and len(rounds_log) > 1),
            "problem_type": prob_type,
            "avatar_state": avatar_state,
            "rounds": rounds_log,
        }
        self.last_tree_snapshot = {
            "mode": "ox_bounded_persistence",
            "avatar_state": avatar_state,
            "problem_type": prob_type,
            "status": final_status,
            "solved": solved,
            "rounds_used": len(rounds_log),
            "winning_strategy": winning_strategy,
            "rounds": rounds_log,
        }
        return result

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_sessions": self.total_sessions,
            "total_branches_spawned": self.total_branches_spawned,
            "total_branches_pruned": self.total_branches_pruned,
            "overall_prune_ratio": round(self.total_branches_pruned / max(1, self.total_branches_spawned), 4),
            "total_deep_runs": self.total_deep_runs,
            "persistence_rescues": self.persistence_rescues,
            "honest_abstentions": self.honest_abstentions,
            "method_notebook": self.notebook.summary(),
        }
