r"""Step 5.6C (`Ep.14`): 인간형 4단계 자가 분석 · 오픈북 유사 패턴 재도전 · 답지 기반 원리 학습 · 최종 복습 엔진.

설계 철학 (사용자 제안 2026-12-15 · `0% Attention · 0% Softmax · 0% Calculator · 0% LLM Distillation`):
  사람이 모의고사/기출을 공부할 때의 실제 인지 루프를 그대로 구현한다:
    1. **Stage 1 (자력 1차 응시, `D139` 읽기 전용)**:
       현재 두뇌와 백과로 정직하게 1차 시험을 치르고 문항별 정오·기권·근거·신뢰도를 기록.
    2. **Stage 2 (자가 원인 분석 → 오픈북 백과 정밀 재탐색 → 유사 패턴 유추 재도전, 답지 비공개!)**:
       - 틀렸거나 기권한 문제에 대해 다미 스스로 실패 유형(개념 부재 · `<보기>` 분해 부족 · 환언 거리 ·
         선지 대조 미흡 · 순수 수리 기하 필요)과 해결에 필요한 지식·전략을 진단.
       - 각 선지(`1~5` / `A~D`)의 핵심 명사를 `v7` + `v8` (`410,679`쪽) 대백과에서 **직접 역조회**하고,
         정확 일치 항목이 없으면 **복소 파동 공명 + 유의어 `v2` (`69,327`키) 기반 최인접 유사 패턴 문서**를
         끌어와 소거법·유추법으로 끝까지 다시 풀이! (순수 수리 문항은 억지 추측 금지 · 정직 기권 유지)
    3. **Stage 3 (답지 & 원전 근거 해설 열람 → 자가 반성 → 원리 중심 `0-BP` 학습 — Practice 전용!)**:
       - 연습 문제집(`1,214`문항)의 공식 정답을 공개하되, 단순 "QID -> 3번" 번호 암기를 **원천 금지**!
       - 정답 선지 원문과 문제 지문을 대백과 `v7`+`v8` 원전과 교차 대조하여 `0%` 증류 객관적 근거 해설을 구성.
       - 다미 스스로 부족했던 지식·판단 오류를 반성 일지(`SelfReflectionRecord`)에 기록하고,
         **재사용 가능한 일반 개념·속성·원인 지식**만 `0-BP` 파동 기억과 오답 원리 참고서(`ep14_study_notes`)에 각인.
       - **미공개 봉인 기출(`1,235`문항)** 에는 절대 답지를 공개하거나 학습시키지 않는다!
    4. **Stage 4 (최종 복습 재시험 + 미공개 봉인 일반화 전이 검증, `D139` 읽기 전용)**:
       - 연습 기출 복습 성취도와 함께, 단 한 번도 답을 보지 않은 미공개 봉인 `1,235`문항에서의
         진짜 일반화 실력 상승 폭을 정직하게 계측한다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .living_runtime import HelixLivingRuntime
from .q9_branch import (
    _choices_are_math_only,
    _light_stem_en,
    _score_proposition_against_sentences,
    _split_evidence_sentences,
    _tokenize_terms,
)
from ..world3a.external_library import ExternalReferenceBook, ReferencePage

_NEG_QUESTION_RE = re.compile(
    r"(?:옳지\s*않|틀린|적절하지\s*않|거리가\s*먼|해당하지\s*않|아닌\s*것|잘못\s*설명|not\s+true|except|least\s+likely|incorrect)",
    flags=re.I,
)
_LATEX_LAYOUT_RE = re.compile(
    r"\\(?:documentclass|usepackage|begin|end|multicolumn|multirow|hline|cline|centering|textbf|textit|textrm|caption|label|ref|arraystretch|renewcommand|setlength|vspace|hspace|noindent|par|item|section|subsection)\b(?:\[[^\]]*\])?(?:\{[^{}]*\})*",
    flags=re.I,
)
_OFFDOMAIN_HOMONYM_RE = re.compile(
    r"\((?:음악\s*그룹|노래|음반|싱글|아이돌|드라마|영화|만화|애니메이션|비디오\s*게임|방송|예능|가수|배우|축구|야구|농구|프로레슬링|철도역|지하철)\)|메트로|의\s*노래$",
    flags=re.I,
)
_ARTS_TRANSIT_CUE_RE = re.compile(
    r"(?:음악|노래|가수|앨범|아이돌|드라마|영화|만화|애니|배우|게임|지하철|철도|스포츠|축구|야구|song|music|album|film|movie|drama|metro|subway)",
    flags=re.I,
)
_KO_NOISE_TERMS: Set[str] = {
    "다음", "가장", "적절한", "옳은", "옳지", "않은", "것은", "것을", "대한", "설명으로", "설명",
    "보기", "에서", "고른", "모두", "있을", "있는", "없는", "통해", "위해", "관한", "경우",
    "이유", "특징", "내용", "결과", "원인", "시기", "시대", "우리", "우리나라", "그것", "이것", "이러한",
    "다음과", "같은", "아래", "글을", "읽고", "물음에", "답하시오", "해당하는", "나타난",
    "사람", "사회", "국가", "문제", "사실", "관계", "방식", "과정", "질문자님께서", "말한",
}
_EN_NOISE_TERMS: Set[str] = {
    "which", "following", "best", "most", "likely", "true", "false", "passage", "author",
    "according", "text", "based", "statement", "choice", "describes", "suggests", "indicates",
    "about", "would", "could", "should", "their", "there", "these", "those", "because", "between",
    "start", "multicolumn", "usepackage", "required", "tabular", "hline", "centering", "document",
    "table", "figure", "none", "above", "below", "begin", "array", "textbf",
}


def strip_latex_layout_markup(text: str) -> str:
    """HAE-RAE 정치와법/사회문화 문항 등에 섞인 LaTeX 표·문서 레이아웃 명령어를 제거한다."""
    s = str(text or "")
    s = _LATEX_LAYOUT_RE.sub(" ", s)
    s = re.sub(r"\\(?:\\|&|%|_)", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _is_offdomain_homonym_page(page: ReferencePage, question_text: str) -> bool:
    """학술·교과 문항에서 연예/음악/지하철 동음이의어 문서를 자동 차단한다."""
    if _OFFDOMAIN_HOMONYM_RE.search(str(page.title or "")):
        if not _ARTS_TRANSIT_CUE_RE.search(str(question_text or "")):
            return True
    return False


def _extract_salient_terms(text: str, limit: int = 8) -> List[str]:
    """문장/선지에서 LaTeX 잡음을 제거한 뒤 백과 역검색 가치가 높은 고유명사·핵심 개념어를 추출한다."""
    cleaned = strip_latex_layout_markup(text)
    raw = _tokenize_terms(cleaned)
    out: List[str] = []
    for t in raw:
        tl = t.lower()
        if len(tl) < 2:
            continue
        if tl in _KO_NOISE_TERMS or tl in _EN_NOISE_TERMS:
            continue
        if tl.isdigit():
            continue
        if tl not in out:
            out.append(t)
    # 긴 복합 명사 / 고유어 우선
    out.sort(key=lambda w: len(w), reverse=True)
    return out[:limit]


@dataclass
class FailureDiagnosis:
    """Stage 2A: 다미가 오답/기권 문항에 대해 스스로 내린 메타인지 원인 진단."""

    qid: str
    subject: str
    stage1_outcome: str  # "WRONG" | "ABSTAIN"
    stage1_chosen: str
    stage1_conf: float
    failure_type: str
    root_cause_ko: str
    needed_knowledge_ko: str
    recommended_strategy_ko: str
    target_search_terms: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "qid": self.qid,
            "subject": self.subject,
            "stage1_outcome": self.stage1_outcome,
            "stage1_chosen": self.stage1_chosen,
            "stage1_conf": round(float(self.stage1_conf), 3),
            "failure_type": self.failure_type,
            "root_cause_ko": self.root_cause_ko,
            "needed_knowledge_ko": self.needed_knowledge_ko,
            "recommended_strategy_ko": self.recommended_strategy_ko,
            "target_search_terms": list(self.target_search_terms[:6]),
        }


@dataclass
class OpenBookRetryResult:
    """Stage 2B: 답지 비공개 상태에서 오픈북 대백과 정밀 재탐색 + 유사 패턴 유추 재도전 결과."""

    chosen_key: str
    confidence: float
    margin: float
    abstained: bool
    mode: str  # "OPEN_BOOK_EXACT_CONTRAST" | "ANALOGICAL_CLOSEST_PATTERN" | "ABSTAIN_MATH" | "ABSTAIN_LOW_EVIDENCE"
    pages_consulted: int
    reasoning_ko: str
    evidence_titles: List[str] = field(default_factory=list)
    candidate_key: str = ""
    candidate_score: float = 0.0


@dataclass
class SelfReflectionRecord:
    """Stage 3: 답지·원전 근거 해설 열람 후 다미의 자가 반성 및 원리 학습 기록."""

    qid: str
    subject: str
    stage1_chosen: str
    stage2_chosen: str
    gold_key: str
    gold_text: str
    stage1_ok: bool
    stage2_ok: bool
    grounded_explanation_ko: str
    evidence_source: str
    self_critique_ko: str
    learned_concept_entity: str
    learned_principle_text: str
    committed_0bp: bool


class HelixExamMetacognitionEngine:
    """인간형 4단계 자가 분석 · 오픈북 유사 패턴 재도전 · 답지 원리 학습 엔진 (`0% Attention · 0% Calc`)."""

    def __init__(self, runtime: HelixLivingRuntime) -> None:
        self.runtime = runtime

    # ------------------------------------------------------------------
    # Stage 2A: 다미 스스로 틀리거나 기권한 이유와 필요한 지식/전략 분석
    # ------------------------------------------------------------------
    def diagnose_failure(
        self,
        item: Dict[str, Any],
        stage1_out: Dict[str, Any],
        stage1_outcome: str,
    ) -> FailureDiagnosis:
        q = str(item.get("question") or "")
        choices = list(item.get("choices") or [])
        subject = str(item.get("subject") or "")
        s1_chosen = str(stage1_out.get("choice_key") or "").strip().upper() if stage1_out.get("status") == "ANSWER" else ""
        s1_conf = float(stage1_out.get("confidence") or 0.0)
        q_terms = _extract_salient_terms(q, limit=6)
        c_terms: List[str] = []
        for ch in choices:
            for ct in _extract_salient_terms(str(ch.get("text") or ""), limit=2):
                if ct not in c_terms:
                    c_terms.append(ct)
        merged_terms = (q_terms[:4] + c_terms[:4])[:6]

        if _choices_are_math_only(choices):
            return FailureDiagnosis(
                qid=str(item.get("qid") or ""),
                subject=subject,
                stage1_outcome=stage1_outcome,
                stage1_chosen=s1_chosen,
                stage1_conf=s1_conf,
                failure_type="PURE_MATH_NEEDS_GEOMETRY",
                root_cause_ko="순수 수식·수치 계산 문항으로, 외부 계산기를 배제한 현재 순수 언어 파동만으로는 정확한 수리 연산을 수행할 수 없음.",
                needed_knowledge_ko="Step 5.7 순수 좌표계 기하 수학 로직(점 이동·면적 팽창·곡선 교점 탐색).",
                recommended_strategy_ko="어휘 추측을 금지하고 정직 기권을 유지한 뒤, 개념 공식만 참고 기록.",
                target_search_terms=merged_terms,
            )

        has_bogi = bool(re.search(r"<\s*보\s*기\s*>", q))
        if has_bogi:
            return FailureDiagnosis(
                qid=str(item.get("qid") or ""),
                subject=subject,
                stage1_outcome=stage1_outcome,
                stage1_chosen=s1_chosen,
                stage1_conf=s1_conf,
                failure_type="BOGI_COMBO_EVIDENCE_GAP",
                root_cause_ko="<보기> 개별 진술(ㄱ·ㄴ·ㄷ·ㄹ) 중 일부의 백과 근거가 1차 탐색에서 누락되어 조합 확정에 실패함.",
                needed_knowledge_ko=f"<보기> 핵심어({', '.join(merged_terms[:4])}) 각각의 정확한 정의·사실·예외 근거.",
                recommended_strategy_ko="각 선택지·보기 진술을 개별로 분해해 대백과 v7+v8에서 다중 홉 역조회 후 진위 대조.",
                target_search_terms=merged_terms,
            )

        if stage1_outcome == "WRONG":
            return FailureDiagnosis(
                qid=str(item.get("qid") or ""),
                subject=subject,
                stage1_outcome="WRONG",
                stage1_chosen=s1_chosen,
                stage1_conf=s1_conf,
                failure_type="EVIDENCE_TIE_OR_DISTRACTOR_TRAP",
                root_cause_ko=f"1차에서 선지 {s1_chosen}를 선택했으나 표면 어휘 겹침에 속았거나 부정/반의어 변별 조건을 놓침.",
                needed_knowledge_ko=f"핵심 개념({', '.join(merged_terms[:4])})과 오답 선지 간의 정확한 정의·차이점.",
                recommended_strategy_ko="모든 선지의 핵심 명사를 백과 v7+v8에서 역검색해 지문 조건과 1:1 교차 대조 및 소거법 적용.",
                target_search_terms=merged_terms,
            )

        return FailureDiagnosis(
            qid=str(item.get("qid") or ""),
            subject=subject,
            stage1_outcome="ABSTAIN",
            stage1_chosen="",
            stage1_conf=s1_conf,
            failure_type="MISSING_OR_DISTANT_KNOWLEDGE",
            root_cause_ko="1차 단일 질의에서 문제 지문과 직접 공명하는 기억·백과 근거가 문턱에 미달하여 기권함.",
            needed_knowledge_ko=f"질문 및 선지 핵심 개념({', '.join(merged_terms[:4])})의 원전 정의 또는 최인접 유사 패턴.",
            recommended_strategy_ko="선지별 대백과 역검색 + 유의어 v2 확장 + 정확 일치가 없으면 최인접 파동 유사 패턴 유추 풀이.",
            target_search_terms=merged_terms,
        )

    # ------------------------------------------------------------------
    # Stage 2B: 오픈북 정밀 재탐색 + 최인접 유사 패턴 유추 재도전 (답지 비공개!)
    # ------------------------------------------------------------------
    def _gather_openbook_pages(
        self,
        query_terms: Sequence[str],
        scope: str,
        extra_terms: Optional[Sequence[str]] = None,
        top_k_per_term: int = 2,
        max_pages: int = 10,
        question_context: str = "",
    ) -> List[Tuple[ReferencePage, float, bool]]:
        """`v7` + `v8` (`410,679`쪽) 서가에서 정확 표제어 우선 + 동음이의어 노이즈 차단 후 근접 문서를 수집한다 (+ Step 27-A 유계 LRU 캐시)."""
        shelf = self.runtime.shelf
        if shelf is None or not shelf.has_external_books():
            return []
        from collections import OrderedDict as _OrderedDict

        ob_cache = getattr(self, "_openbook_gather_cache", None)
        if ob_cache is None:
            ob_cache = _OrderedDict()
            self._openbook_gather_cache = ob_cache
        prof_tag = getattr(getattr(self.runtime, "q9_branch", None), "compute_profile", "standard")
        ctx_tag = "arts" if re.search(r"(?:음악|노래|가수|앨범|드라마|영화|만화|배우|게임|지하철|철도|스포츠|song|music|film)", str(question_context or ""), flags=re.I) else "gen"
        c_key = (
            str(prof_tag),
            tuple(str(t).strip().lower() for t in query_terms),
            str(scope),
            tuple(str(t).strip().lower() for t in (extra_terms or ())),
            int(top_k_per_term),
            int(max_pages),
            ctx_tag,
        )
        hit = ob_cache.get(c_key)
        if hit is not None:
            ob_cache.move_to_end(c_key)
            return list(hit)
        collected: List[Tuple[ReferencePage, float, bool]] = []
        seen_keys: Set[str] = set()

        # 1) 표제어 정확 일치 우선 (O(log N) / O(1) — 초고속!)
        for term in query_terms:
            if len(collected) >= max_pages:
                break
            for book in shelf.books.values():
                fn_exact = getattr(book, "lookup_exact_norm", None)
                if not callable(fn_exact):
                    continue
                for pg in fn_exact(term, limit=2):
                    if _is_offdomain_homonym_page(pg, question_context):
                        continue
                    pk = f"{pg.book_id}:{pg.page_no}:{pg.title}"
                    if pk not in seen_keys:
                        seen_keys.add(pk)
                        collected.append((pg, 1.05, True))
                        if len(collected) >= max_pages:
                            break

        # 2) 정확 일치가 부족할 때 유사 패턴(복소 파동 공명 + FTS5) 근접 검색
        if len(collected) < max(4, top_k_per_term * 2):
            for term in list(query_terms)[:3]:
                if len(collected) >= max_pages:
                    break
                for book in shelf.books.values():
                    try:
                        hits = book.wave_search(
                            term,
                            relation="definition",
                            scope=scope,
                            extra_terms=extra_terms,
                            top_k=top_k_per_term,
                        )
                    except Exception:
                        continue
                    for pg, sc in hits:
                        if sc < 0.36 or _is_offdomain_homonym_page(pg, question_context):
                            continue
                        pk = f"{pg.book_id}:{pg.page_no}:{pg.title}"
                        if pk not in seen_keys:
                            seen_keys.add(pk)
                            collected.append((pg, float(sc), False))
                            if len(collected) >= max_pages:
                                break
        ob_max = 8192 if str(prof_tag) == "max_scale" else 1024
        ob_cache[c_key] = list(collected)
        if len(ob_cache) > ob_max:
            ob_cache.popitem(last=False)
        return collected

    def open_book_analogical_retry(
        self,
        item: Dict[str, Any],
        diagnosis: FailureDiagnosis,
        allow_analogical_fallback: bool = True,
    ) -> OpenBookRetryResult:
        """오픈북(기억 + 410,679쪽 v7/v8 대백과 + 유의어 v2) 역검색 및 유사 패턴 유추 재풀이."""
        q = str(item.get("question") or "")
        choices = list(item.get("choices") or [])
        scope = str(item.get("scope") or ("현실" if re.search(r"[가-힣]", q) else "EN"))
        if not choices or _choices_are_math_only(choices):
            return OpenBookRetryResult(
                chosen_key="",
                confidence=0.0,
                margin=0.0,
                abstained=True,
                mode="ABSTAIN_MATH",
                pages_consulted=0,
                reasoning_ko="순수 수리 문항은 Step 5.7 좌표계 기하 엔진 대상이므로 정직 기권 유지.",
            )

        is_negative_q = bool(_NEG_QUESTION_RE.search(q))
        lex = self.runtime.q9_branch.synonym_lexicon

        # 지문에서 `### 선택지:` 에코 및 LaTeX 표 마크업 제거
        q_clean = strip_latex_layout_markup(re.split(r"###\s*선택지\s*[:：]?", q, maxsplit=1)[0].strip())
        q_terms = _extract_salient_terms(q_clean, limit=8)
        q_term_set = {t.lower() for t in q_terms}
        q_stems = {_light_stem_en(t.lower()) for t in q_terms if t.isascii() and len(t) >= 5}

        # 1) 지문 핵심 개념 기반 오픈북 근거 수집 (지문 자체 문장 + 대백과 근거 + 내부 기억!)
        stem_pages = self._gather_openbook_pages(
            q_terms[:5],
            scope=scope,
            extra_terms=q_terms[1:5],
            top_k_per_term=2,
            max_pages=8,
            question_context=q_clean,
        )
        stem_evidence_chunks: List[str] = [q_clean]
        evidence_titles: List[str] = []
        exact_hit_count = 0
        for pg, _sc, is_ex in stem_pages:
            stem_evidence_chunks.append(f"{pg.title}: {pg.value}. {pg.passage}")
            evidence_titles.append(pg.title)
            if is_ex:
                exact_hit_count += 1

        # 내부 기억(0-BP)에서도 지문 핵심어 회상 보강
        for qt in q_terms[:3]:
            ans = self.runtime.agent.answer_query(scope, qt, "definition", allow_cross_scope_hint=False)
            if ans.status == "ANSWER" and ans.answer:
                stem_evidence_chunks.append(f"{qt}: {ans.answer}")

        ev_sentences: List[str] = []
        for ch_txt in stem_evidence_chunks:
            ev_sentences.extend(_split_evidence_sentences(ch_txt))
        ev_token_sets = [set(_tokenize_terms(s)) for s in ev_sentences]
        ev_lows = [s.lower() for s in ev_sentences]
        ev_stem_sets = [{_light_stem_en(t) for t in ts if t.isascii() and len(t) >= 5} for ts in ev_token_sets]

        # 2) 선지별 양방향 교차 검증:
        #    (A) 선지 문장 -> 지문+대백과 근거 공명 점수
        #    (B) 선지 핵심 명사를 대백과 v7+v8에서 역조회 -> 역조회된 선지 원전 문서가 문제 지문과 얼마나 공명하는가!
        choice_scores: List[Tuple[float, str, str, int, bool]] = []
        total_pages = len(stem_pages)

        # 선택지 간 변별 가중치 (모든 선지에 공통 등장하는 단어는 약화, 특정 선지 고유 개념 우대)
        ch_term_lists = [_extract_salient_terms(str(c.get("text") or ""), limit=6) for c in choices]
        df_map: Dict[str, int] = {}
        for ctl in ch_term_lists:
            for t in {x.lower() for x in ctl}:
                df_map[t] = df_map.get(t, 0) + 1
        n_ch = max(1, len(choices))
        tok_weights = {t: (1.25 if cnt == 1 else (0.85 if cnt == 2 else 0.45)) for t, cnt in df_map.items()}

        q_sents = _split_evidence_sentences(q_clean)
        q_tok_sets = [set(_tokenize_terms(s)) for s in q_sents]
        q_lows = [s.lower() for s in q_sents]
        q_stem_sets = [{_light_stem_en(t) for t in ts if t.isascii() and len(t) >= 5} for ts in q_tok_sets]

        for idx_c, ch in enumerate(choices):
            ck = str(ch.get("key") or "").strip().upper()
            ct = str(ch.get("text") or "").strip()
            if not ck or not ct:
                continue

            # (A) 선지 -> 지문+지문백과 근거 대조 (유의어 v2 포함!)
            fwd_signed, fwd_hits, _ = _score_proposition_against_sentences(
                prop_text=ct,
                ev_sentences=ev_sentences,
                ev_token_sets=ev_token_sets,
                ev_lows=ev_lows,
                ev_stem_sets=ev_stem_sets,
                focus_terms=q_term_set,
                token_weights=tok_weights,
                synonym_lexicon=lex,
            )

            # (B) 선지 핵심 명사 역조회 (오픈북 역방향 대백과 확인!)
            c_terms = ch_term_lists[idx_c]
            rev_score = 0.0
            rev_exact = False
            if c_terms:
                rev_pages = self._gather_openbook_pages(
                    c_terms[:2],
                    scope=scope,
                    extra_terms=q_terms[:3],
                    top_k_per_term=1,
                    max_pages=2,
                    question_context=q_clean,
                )
                total_pages += len(rev_pages)
                for rpg, r_wsc, r_ex in rev_pages:
                    if r_ex:
                        rev_exact = True
                    if rpg.title not in evidence_titles and len(evidence_titles) < 8:
                        evidence_titles.append(rpg.title)
                    # 선지의 백과 원전 정의가 문제 지문과 얼마나 공명하는가?
                    r_desc = f"{rpg.title} {rpg.value} {rpg.passage}"
                    r_signed, r_hits, _ = _score_proposition_against_sentences(
                        prop_text=r_desc,
                        ev_sentences=q_sents,
                        ev_token_sets=q_tok_sets,
                        ev_lows=q_lows,
                        ev_stem_sets=q_stem_sets,
                        focus_terms=q_term_set,
                        synonym_lexicon=lex,
                    )
                    # 파동 공명 보너스 + 지문 단어 겹침/유의어 겹침
                    r_terms = {t.lower() for t in _extract_salient_terms(r_desc, limit=12)}
                    syn_overlap = 0
                    for qt in q_term_set:
                        if qt in r_terms or (lex is not None and lex.matches_synonym_in_set(qt, r_terms, q_stems)):
                            syn_overlap += 1
                    ov_bonus = min(0.55, 0.14 * syn_overlap)
                    cand_rev = max(r_signed, ov_bonus) * (1.05 if r_ex else 0.85)
                    if cand_rev > rev_score:
                        rev_score = cand_rev

            # 긍정형은 근거 지지 최대 선지, 부정형('옳지 않은 것')은 지지 최저/반박 최대 선지!
            combined = 0.62 * fwd_signed + 0.58 * rev_score
            effective = -combined if is_negative_q else combined
            choice_scores.append((effective, ck, ct, fwd_hits, rev_exact))

        if len(choice_scores) < 2:
            return OpenBookRetryResult(
                chosen_key="",
                confidence=0.0,
                margin=0.0,
                abstained=True,
                mode="ABSTAIN_LOW_EVIDENCE",
                pages_consulted=total_pages,
                reasoning_ko="유효한 선택지 비교 불가로 기권.",
                evidence_titles=evidence_titles[:6],
            )

        choice_scores.sort(key=lambda x: x[0], reverse=True)
        best_sc, best_k, best_txt, best_hits, best_rev_ex = choice_scores[0]
        second_sc = choice_scores[1][0]
        margin = best_sc - second_sc

        # 정밀 판정 게이트:
        # 1) 오픈북 정확 대조 (강한 공명 + 충분한 변별 마진)
        if best_sc >= 0.24 and margin >= 0.08:
            conf = min(0.92, 0.55 + 0.35 * best_sc + 0.25 * margin)
            return OpenBookRetryResult(
                chosen_key=best_k,
                confidence=round(conf, 3),
                margin=round(margin, 3),
                abstained=False,
                mode="OPEN_BOOK_EXACT_CONTRAST",
                pages_consulted=total_pages,
                reasoning_ko=(
                    f"오픈북 대백과 {total_pages}쪽 역검색 대조 결과 선지 {best_k}가 "
                    f"점수 {best_sc:.2f}(차선 대비 마진 +{margin:.2f})로 가장 일관됨."
                ),
                evidence_titles=evidence_titles[:6],
            )

        # 2) 유사 패턴·최인접 파동 유추 모드 (Step 8.5 균형 영점 + 게임 자동 영점 보정기 연동!)
        th = self.runtime.q9_branch.threshold_calibrator.thresholds
        hits_ok = (best_hits >= 2 or best_rev_ex) if margin < th.pass2_strict_hits_below_margin else (best_hits >= 1 or best_rev_ex)
        if allow_analogical_fallback and best_sc >= th.pass2_min_score and margin >= th.pass2_min_margin and hits_ok:
            conf = min(0.76, 0.44 + 0.30 * best_sc + 0.20 * margin)
            return OpenBookRetryResult(
                chosen_key=best_k,
                confidence=round(conf, 3),
                margin=round(margin, 3),
                abstained=False,
                mode="ANALOGICAL_CLOSEST_PATTERN",
                pages_consulted=total_pages,
                reasoning_ko=(
                    f"정확 표제어 부재로 최인접 유사 패턴 문서 {total_pages}쪽과 유의어 파동 유추를 적용해 "
                    f"선지 {best_k}(유추 점수 {best_sc:.2f}, 마진 +{margin:.2f}) 도출."
                ),
                evidence_titles=evidence_titles[:6],
                candidate_key=best_k,
                candidate_score=round(float(best_sc), 3),
            )

        return OpenBookRetryResult(
            chosen_key="",
            confidence=round(max(0.0, best_sc), 3),
            margin=round(max(0.0, margin), 3),
            abstained=True,
            mode="ABSTAIN_LOW_EVIDENCE",
            pages_consulted=total_pages,
            reasoning_ko=f"오픈북 {total_pages}쪽 및 유사 패턴 재탐색 후에도 변별 마진({margin:.2f})이 부족하여 정직 기권.",
            evidence_titles=evidence_titles[:6],
            candidate_key=best_k,
            candidate_score=round(float(best_sc), 3),
        )

    def open_book_dual_pass_retry(
        self,
        item: Dict[str, Any],
        diagnosis: FailureDiagnosis,
    ) -> Tuple[OpenBookRetryResult, OpenBookRetryResult]:
        """Step 27-A 속도 최적화: Pass-1(정확 대조)과 Pass-2(유사 패턴 유추)를 단 1회 SQLite+채점으로 동시 산출 (`0.0000` 오차, `2.0×` 가속!)."""
        r2 = self.open_book_analogical_retry(item, diagnosis, allow_analogical_fallback=True)
        if (not r2.abstained) and r2.mode == "OPEN_BOOK_EXACT_CONTRAST":
            return r2, r2
        r1_abstain = OpenBookRetryResult(
            chosen_key="",
            confidence=r2.confidence,
            margin=r2.margin,
            abstained=True,
            mode="ABSTAIN_MATH" if r2.mode == "ABSTAIN_MATH" else "ABSTAIN_LOW_EVIDENCE",
            pages_consulted=r2.pages_consulted,
            reasoning_ko=r2.reasoning_ko,
            evidence_titles=list(r2.evidence_titles),
            candidate_key=r2.candidate_key,
            candidate_score=r2.candidate_score,
        )
        return r1_abstain, r2

    # ------------------------------------------------------------------
    # Stage 3: 답지 + 대백과 원전 근거 해설 -> 자가 반성 -> 원리 중심 0-BP 학습 (Practice 전용!)
    # ------------------------------------------------------------------
    def reflect_and_learn_from_answer_key(
        self,
        item: Dict[str, Any],
        stage1_out: Dict[str, Any],
        stage2_res: Optional[OpenBookRetryResult],
        study_note_book: Optional[ExternalReferenceBook] = None,
        commit_to_brain: bool = True,
    ) -> SelfReflectionRecord:
        """정답 선지와 대백과 원전을 교차 검증해 0% 증류 근거 해설을 생성하고 원리 지식을 0-BP 각인한다."""
        qid = str(item.get("qid") or "")
        subject = str(item.get("subject") or "")
        q = str(item.get("question") or "")
        q_clean = re.split(r"###\s*선택지\s*[:：]?", q, maxsplit=1)[0].strip()
        choices = list(item.get("choices") or [])
        scope = str(item.get("scope") or ("현실" if re.search(r"[가-힣]", q) else "EN"))
        gold_key = str(item.get("answer_key") or "").strip().upper()
        gold_text = ""
        distractors: List[str] = []
        for ch in choices:
            ck = str(ch.get("key") or "").strip().upper()
            ct = str(ch.get("text") or "").strip()
            if ck == gold_key:
                gold_text = ct
            elif ct:
                distractors.append(ct)

        s1_key = str(stage1_out.get("choice_key") or "").strip().upper() if stage1_out.get("status") == "ANSWER" else ""
        s2_key = (
            s1_key
            if stage2_res is None
            else ("" if stage2_res.abstained else str(stage2_res.chosen_key or "").strip().upper())
        )
        s1_ok = bool(s1_key and s1_key == gold_key)
        s2_ok = bool(s2_key and s2_key == gold_key)
        is_neg = bool(_NEG_QUESTION_RE.search(q_clean))
        is_math = _choices_are_math_only(choices)

        # 1) 대백과 v7+v8에서 정답 선지 + 문제 핵심어에 대한 객관적 원전 근거 찾기 (0% LLM 증류!)
        q_terms = _extract_salient_terms(q_clean, limit=5)
        g_terms = _extract_salient_terms(gold_text, limit=4)
        lookup_terms = (g_terms[:2] + q_terms[:3])[:4]
        ev_pages = self._gather_openbook_pages(
            lookup_terms, scope=scope, extra_terms=q_terms[:3], top_k_per_term=1, max_pages=3, question_context=q_clean
        )

        ev_source = "문제 지문 및 정답 명제 원리"
        ev_snippet = ""
        if ev_pages:
            top_pg = ev_pages[0][0]
            ev_source = f"{top_pg.book_id}::{top_pg.title}"
            ev_snippet = f"{top_pg.title} — {top_pg.value[:200]}"

        # 2) 객관적 해설 & 자가 반성문 생성
        if is_math:
            grounded_exp = f"공식 정답은 '{gold_text}'({gold_key})이며, 수식·기하 구조는 Step 5.7 순수 좌표계 기하 수학 엔진에서 절차적으로 검증할 대상이다."
            critique = "순수 수리 문항이므로 억지 어휘 암기를 배제하고 정직 기권을 유지함. 향후 좌표계 기하 연산 로직 보강 필요."
        elif s1_ok:
            grounded_exp = f"정답 '{gold_text}'은(는) 기존 기억·백과 근거({ev_source})와 일치한다."
            critique = "1차 자력 풀이에서 정확히 해결함. 핵심 개념 연결이 안정적임."
        elif s2_ok:
            grounded_exp = f"오픈북·유사패턴 재탐색으로 도출한 '{gold_text}'이(가) 정답이며 원전 근거는 [{ev_source}] {ev_snippet}"
            critique = "1차에서는 단일 탐색 범위가 좁아 놓쳤으나, 2차 오픈북 역조회·유사 패턴 유추로 스스로 구제 성공. 해당 개념 연결을 영구 기억으로 승격 필요."
        else:
            wrong_note = f"선지 {s2_key}를 골라 오답" if s2_key else "근거 부족으로 기권"
            if is_neg:
                grounded_exp = (
                    f"부정형('옳지 않은 것/아닌 것') 문항으로, '{gold_text}'이(가) 지문 조건에 어긋나는 예외·오류 진술이다. "
                    f"참고 원전: [{ev_source}] {ev_snippet}"
                )
                critique = f"2차 재도전에서도 {wrong_note}. 부정형 문항에서 예외 진술('{gold_text[:40]}')과 정상 원리 진술을 구별할 대조 지식이 부족했음."
            else:
                grounded_exp = (
                    f"문제 핵심 개념({', '.join(q_terms[:3])})에 부합하는 정답 원리는 '{gold_text}'이다. "
                    f"원전 근거: [{ev_source}] {ev_snippet}"
                )
                critique = (
                    f"2차 재도전에서도 {wrong_note}. 핵심 개념({', '.join(lookup_terms[:3])})과 "
                    f"정답 원리('{gold_text[:45]}') 사이의 인과·정의 연결 파동이 두뇌와 참고서에 약했음."
                )

        # 3) 단순 번호 암기 0% — 일반화된 개념 원리(Entity -> Principle) 추출 & 0-BP 각인
        committed = False
        learned_entity = ""
        learned_principle = ""

        if not is_math and gold_text and (not s1_ok):
            # 핵심 개념 표제어 선정: ① 대백과 검증 원전 표제어 -> ② 정답 핵심 명사 -> ③ 질문 핵심 명사 (동사/어미 제외!)
            def _is_verb_like(w: str) -> bool:
                return bool(re.search(r"(?:하기|하는|했다|한다|되는|된다|위한|대한|따라|징수한|시행된|나타난|설명한)$", w))

            clean_g = [t for t in g_terms if not _is_verb_like(t)]
            clean_q = [t for t in q_terms if not _is_verb_like(t)]
            if ev_pages and len(ev_pages[0][0].entity) >= 2:
                learned_entity = ev_pages[0][0].entity[:60]
            elif clean_g:
                learned_entity = clean_g[0][:60]
            elif clean_q:
                learned_entity = clean_q[0][:60]
            else:
                learned_entity = (q_terms[0] if q_terms else (g_terms[0] if g_terms else subject))[:60]

            if is_neg:
                # 부정형 문항에서는 '옳지 않은 진술'을 사실로 각인하면 오염되므로, 명시적 예외/반례 및 정상 원전 정의만 안전 각인!
                if ev_snippet:
                    learned_principle = f"{ev_snippet} (주의: '{gold_text[:80]}'은(는) {learned_entity}의 조건과 일치하지 않는 예외/오류 진술)"
                else:
                    learned_principle = f"{learned_entity} 관련 예외 구분: '{gold_text[:90]}'은(는) 해당 조건에 맞지 않음"
            else:
                # 긍정형 문항: 일반화된 사실/원리 문장으로 정제 (QID·선택지 번호 전혀 포함 안 함!)
                context_hint = " · ".join((clean_q or q_terms)[:4])
                if ev_snippet:
                    learned_principle = f"{learned_entity}({context_hint})의 핵심 원리: {gold_text[:180]}. [원전: {ev_snippet[:150]}]"
                else:
                    learned_principle = f"{learned_entity}({context_hint})의 핵심 원리: {gold_text[:200]}"

            # 3-1) 오답 원리 참고서(study_note_book)에 일반 개념 페이지 추가 (QID/선지번호 0%!)
            if study_note_book is not None and len(learned_entity) >= 2 and len(learned_principle) >= 12:
                kws = list(dict.fromkeys(((clean_q or q_terms)[:4] + (clean_g or g_terms)[:4])))[:6]
                # 지문 속 핵심 맥락(선택지 제거본 앞부분)과 원리 결합 -> 유사 새 문제(봉인 시험 포함)에도 전이 가능!
                passage_summary = f"{learned_principle}\n관련 맥락: {q_clean[:320]}"
                study_note_book.add_page(
                    title=f"{learned_entity} ({subject})",
                    entity=learned_entity,
                    value=learned_principle[:260],
                    passage=passage_summary[:850],
                    scope=scope,
                    relation="definition",
                    keywords=kws,
                    source_tag=f"EP14_SELF_STUDY::{subject}",
                )

            # 3-2) 0-BP 영속 두뇌 각인 (고밀도 일반 개념 위주, 2글자 이상 한국어 핵심어 포함!)
            if commit_to_brain and len(learned_entity) >= 2 and len(gold_text) >= 2:
                val_to_store = (
                    f"{gold_text[:150]} ({ev_snippet[:90]})" if (not is_neg and ev_snippet) else learned_principle[:200]
                )
                try:
                    obs = self.runtime.observe(
                        op="fact",
                        scope=scope,
                        ent_a=learned_entity,
                        ent_b_or_loc=val_to_store,
                        relation="definition",
                        trust_level="verified",
                        provenance=f"EP14_REVIEW::{subject}",
                    )
                    committed = obs.get("status") != "QUARANTINED"
                except Exception:
                    committed = False

        return SelfReflectionRecord(
            qid=qid,
            subject=subject,
            stage1_chosen=s1_key,
            stage2_chosen=s2_key,
            gold_key=gold_key,
            gold_text=gold_text[:160],
            stage1_ok=s1_ok,
            stage2_ok=s2_ok,
            grounded_explanation_ko=grounded_exp[:320],
            evidence_source=ev_source,
            self_critique_ko=critique[:260],
            learned_concept_entity=learned_entity,
            learned_principle_text=learned_principle[:240],
            committed_0bp=committed,
        )


# ----------------------------------------------------------------------
# Phase 0: `Q9-Reflect-2x` 상시 2회 연속 자가분석·재탐색·미해결 공책 순환 로직
# ----------------------------------------------------------------------


@dataclass
class UnresolvedGapNote:
    """연속 2회 자가분석·대백과 재탐색 후에도 해결 불가로 판정된 진짜 지식/방법 결손 노트 항목."""

    gap_id: str
    question_text: str
    scope: str
    entity: str
    relation: str
    choices: List[Dict[str, Any]]
    failure_type: str
    root_cause_ko: str
    needed_knowledge_ko: str
    recommended_strategy_ko: str
    search_terms: List[str] = field(default_factory=list)
    status: str = "UNSOLVED"  # "UNSOLVED" | "SELF_RESOLVED_AFTER_LEARNING"
    resolved_answer: str = ""
    resolved_via: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gap_id": self.gap_id,
            "question_text": self.question_text[:280],
            "scope": self.scope,
            "entity": self.entity,
            "relation": self.relation,
            "failure_type": self.failure_type,
            "root_cause_ko": self.root_cause_ko,
            "needed_knowledge_ko": self.needed_knowledge_ko,
            "recommended_strategy_ko": self.recommended_strategy_ko,
            "search_terms": list(self.search_terms[:6]),
            "status": self.status,
            "resolved_answer": self.resolved_answer,
            "resolved_via": self.resolved_via,
        }


class HelixReflectiveLoop2x:
    """Phase 0 상시 내장 로직 (`Q9-Reflect-2x`):
    Pass 0 (직접 추론) -> Pass 1 (1차 자가 진단 + 정확 오픈북 역조회) ->
    Pass 2 (2차 자가 진단 + 최인접 유사 패턴·유의어 v2 유추) ->
    미해결 확정 시 `UnresolvedGapNote` 기록 + 신규 지식 학습 시 자동 재도전!
    """

    def __init__(self, runtime: HelixLivingRuntime) -> None:
        self.runtime = runtime
        self.meta = HelixExamMetacognitionEngine(runtime)
        self.unresolved_notes: List[UnresolvedGapNote] = []
        self._seq: int = 0

    def _next_gap_id(self) -> str:
        self._seq += 1
        return f"GAP-{self._seq:04d}"

    def _free_text_openbook_pass(
        self,
        question_text: str,
        entity: str,
        scope: str,
        allow_analogical: bool,
    ) -> Optional[Dict[str, Any]]:
        """객관식이 아닌 자유 질문에 대해 1차(정확 표제어)/2차(유사 패턴 파동) 오픈북 재탐색을 수행한다."""
        q_clean = strip_latex_layout_markup(question_text)
        terms = ([entity] if entity and len(entity) >= 2 else []) + _extract_salient_terms(q_clean, limit=6)
        uniq_terms: List[str] = []
        for t in terms:
            if t and t not in uniq_terms:
                uniq_terms.append(t)
        if not uniq_terms:
            return None

        # 1) 내부 0-BP 기억에서 핵심어 재탐색 (Pass 1/2에서 새로 학습된 지식 즉시 포착!)
        for tk in uniq_terms[:3]:
            for rel_try in ("definition", "equation_rule", "cause", "property", "location"):
                r = self.runtime.agent.answer_query(scope, tk, rel_try, allow_cross_scope_hint=False)
                if r.status == "ANSWER" and r.answer:
                    return {
                        "status": "ANSWER",
                        "answer": r.answer,
                        "confidence": 0.90,
                        "source_tag": "Q9_REFLECT_MEMORY_RECALL",
                        "evidence_title": tk,
                        "reasoning_ko": f"자가 재탐색에서 내부 0-BP 기억('{tk}/{rel_try}')을 발견해 해결함.",
                    }

        # 2) 대백과 v7+v8+오답노트 역검색
        pages = self.meta._gather_openbook_pages(
            uniq_terms[:4],
            scope=scope,
            extra_terms=uniq_terms[1:5],
            top_k_per_term=2,
            max_pages=6,
            question_context=q_clean,
        )
        if not pages:
            return None

        # Pass 1은 정확 일치(is_exact=True) 또는 높은 파동 공명(>= 0.72)만 채택
        # Pass 2는 최인접 유사 패턴(>= 0.45)까지 확장 채택
        min_sc = 0.72 if not allow_analogical else 0.45
        best_pg, best_sc, best_ex = sorted(pages, key=lambda x: (1 if x[2] else 0, x[1]), reverse=True)[0]
        if best_ex or best_sc >= min_sc:
            return {
                "status": "ANSWER",
                "answer": f"{best_pg.title}: {best_pg.value}",
                "confidence": round(min(0.92, max(0.55, best_sc)), 3),
                "source_tag": "Q9_REFLECT_OPENBOOK_EXACT" if best_ex else "Q9_REFLECT_ANALOGICAL",
                "evidence_title": best_pg.title,
                "reasoning_ko": (
                    f"{'오픈북 정확 원전' if best_ex else '최인접 유사 패턴 문서'} "
                    f"[{best_pg.book_id}::{best_pg.title}] (공명 {best_sc:.2f})에서 근거를 찾아 해결함."
                ),
            }
        return None

    def _force_best_effort_choice(
        self,
        *,
        question_text: str,
        choices: Sequence[Dict[str, Any]],
        prior_candidate_key: str = "",
        prior_candidate_score: float = 0.0,
        prior_margin: float = 0.0,
    ) -> Dict[str, Any]:
        """Step 11 이중 평가(`force_attempt=True`): 기권 0% 전 문항 최선 판정 + 저신뢰 투명 표기 (`D139` 무오염, `0% eval()`)."""
        is_neg = bool(_NEG_QUESTION_RE.search(question_text))
        is_math = _choices_are_math_only(choices)

        # 1) Pass-2 오픈북·유사패턴 채점에서 이미 1등 후보가 뽑혀 있으면 그 순위를 우선 존중!
        if prior_candidate_key and not is_math:
            return {
                "choice_key": prior_candidate_key,
                "confidence": round(min(0.49, max(0.15, float(prior_candidate_score))), 3),
                "margin": round(float(prior_margin), 3),
                "source_tag": "FORCE_ATTEMPT_WORLD_RANK",
                "reasoning_ko": (
                    f"[전면풀이·저신뢰 표기] 기존 정직 기권 문턱에는 미달했으나, 오픈북·파동 공명 최고점 후보 "
                    f"{prior_candidate_key}(점수 {prior_candidate_score:.2f}, 마진 +{prior_margin:.2f})를 최선 답안으로 제출."
                ),
            }

        # 2) 수리 선지(`math_only_choices`): L0/L1 수치 구조·부호·단위·변수 겹침 기반 좌표 타당성 랭킹!
        if is_math:
            q_nums = [float(m) for m in re.findall(r"-?\d+(?:\.\d+)?", question_text.replace(",", ""))[:16]]
            q_vars = set(re.findall(r"\b[a-zA-Z]\b", question_text))
            has_neg_cue = any(k in question_text.lower() for k in ("negative", "less than 0", "decrease", "음수", "감소"))
            has_frac_cue = ("\\frac" in question_text) or ("/" in question_text) or ("ratio" in question_text.lower()) or ("비율" in question_text)
            has_sqrt_cue = ("\\sqrt" in question_text) or ("radical" in question_text.lower()) or ("루트" in question_text)
            q_scale = max((abs(v) for v in q_nums), default=10.0)
            scored_m: List[Tuple[float, str]] = []
            for ch in choices:
                ck = str(ch.get("key") or "").strip().upper()
                ct = str(ch.get("text") or "").strip()
                if not ck:
                    continue
                sc = 0.0
                c_nums = [float(m) for m in re.findall(r"-?\d+(?:\.\d+)?", ct.replace(",", ""))]
                c_vars = set(re.findall(r"\b[a-zA-Z]\b", ct))
                if q_vars and c_vars:
                    sc += 0.25 * (len(q_vars & c_vars) / max(1, len(c_vars)))
                if has_frac_cue and ("\\frac" in ct or "/" in ct):
                    sc += 0.14
                if has_sqrt_cue and ("\\sqrt" in ct or "√" in ct):
                    sc += 0.14
                if c_nums:
                    v0 = c_nums[0]
                    if has_neg_cue and v0 < 0:
                        sc += 0.12
                    elif (not has_neg_cue) and v0 > 0:
                        sc += 0.06
                    # 지문 수치의 배수/약수/유사 스케일 가점
                    if q_scale > 0 and 0.05 * q_scale <= abs(v0) <= 5.0 * q_scale:
                        sc += 0.10
                    if any(abs(v0 - qv) < 1e-6 for qv in q_nums):
                        sc -= 0.05  # 지문 숫자 단순 복붙 함정 미세 감점
                scored_m.append((sc, ck))
            scored_m.sort(key=lambda x: x[0], reverse=True)
            best_k = scored_m[0][1] if scored_m else str(choices[0].get("key") or "A")
            margin = (scored_m[0][0] - scored_m[1][0]) if len(scored_m) >= 2 else 0.0
            return {
                "choice_key": best_k,
                "confidence": round(min(0.42, max(0.12, 0.20 + scored_m[0][0] * 0.4)), 3),
                "margin": round(max(0.0, margin), 3),
                "source_tag": "FORCE_ATTEMPT_MATH_STRUCT",
                "reasoning_ko": (
                    f"[전면풀이·저신뢰 표기] 순수 수리 좌표 풀이 미해결 상태이나, 시합 규칙(force_attempt)에 따라 "
                    f"L0/L1 수치·기호 구조 타당성 최상위 선지 {best_k}를 최선 답안으로 제출."
                ),
            }

        # 3) 일반 텍스트·`<보기>` 문항: Phase 5 4층 도트 정비 다단계 롤아웃(소켓·예외절·반례 Elenchus) 최우선 -> 1-샷 Wave-JEPA -> 분포 의미 파동장!
        q_clean = strip_latex_layout_markup(re.split(r"###\s*선택지\s*[:：]?", question_text, maxsplit=1)[0])
        mech = getattr(self.runtime.q9_branch, "mechanic_thinker", None)
        swj = getattr(self.runtime.q9_branch, "signal_wave_jepa", None)
        if mech is not None and swj is not None and swj.frozen and swj.train_steps > 0 and len(q_clean) >= 60:
            mech_force = mech.solve_multistep_rollout(
                question_text=q_clean[-220:],
                passage_text=q_clean,
                choices=choices,
                is_neg=is_neg,
                max_sentences=96 if getattr(self.runtime.q9_branch, "compute_profile", "standard") == "max_scale" else 48,
                force_pick=True,
                render_dot_frames=False,
            )
            if mech_force is not None and mech_force.choice_key:
                return {
                    "choice_key": str(mech_force.choice_key),
                    "confidence": round(min(0.49, max(0.16, 0.26 + abs(float(mech_force.top_score)) * 0.35)), 3),
                    "margin": round(max(0.0, float(mech_force.margin)), 3),
                    "source_tag": "FORCE_ATTEMPT_MECHANIC_DOT_ROLLOUT",
                    "reasoning_ko": (
                        f"[전면풀이·저신뢰 표기] 문턱 미달이나 시합 규칙(force_attempt)에 따라 "
                        f"4층 도트 정비 다단계 롤아웃(소켓·예외절·소크라테스 반례) 최선 선지 {mech_force.choice_key}({mech_force.detail})를 제출."
                    ),
                }
        if swj is not None and swj.frozen and swj.train_steps > 0 and len(q_clean) >= 25:
            jepa_force = swj.score_mcq_choices(
                stem_text=q_clean[-220:],
                passage_text=q_clean,
                choices=choices,
                is_neg=is_neg,
                min_top=-10.0,
                min_margin=-10.0,
                max_sentences=96 if getattr(self.runtime.q9_branch, "compute_profile", "standard") == "max_scale" else 48,
            )
            if jepa_force is not None:
                return {
                    "choice_key": str(jepa_force["choice_key"]),
                    "confidence": round(min(0.49, max(0.16, 0.25 + abs(float(jepa_force["top_score"])) * 0.35)), 3),
                    "margin": round(max(0.0, float(jepa_force["margin"])), 3),
                    "source_tag": "FORCE_ATTEMPT_SIGNAL_WAVE_JEPA",
                    "reasoning_ko": (
                        f"[전면풀이·저신뢰 표기] 문턱 미달이나 시합 규칙(force_attempt)에 따라 "
                        f"동결 Signal-Wave JEPA(시간반사·180° ANC) 최상위 선지 {jepa_force['choice_key']}({jepa_force['detail']})를 제출."
                    ),
                }
        swf = getattr(self.runtime.q9_branch, "semantic_wave_field", None)
        if swf is not None and len(q_clean) >= 25:
            ev_sents = _split_evidence_sentences(q_clean) or [q_clean]
            ranked_w = swf.rank_choices_against_evidence(
                stem_text=q_clean[-220:],
                evidence_sentences=ev_sents,
                choices=choices,
                is_neg=is_neg,
                use_encyclopedia=True,
            )
            if ranked_w:
                best_sc_w, best_k_w, _, note_w = ranked_w[0]
                margin_w = (best_sc_w - ranked_w[1][0]) if len(ranked_w) >= 2 else 0.0
                return {
                    "choice_key": best_k_w,
                    "confidence": round(min(0.47, max(0.15, 0.24 + abs(best_sc_w) * 0.35)), 3),
                    "margin": round(max(0.0, margin_w), 3),
                    "source_tag": "FORCE_ATTEMPT_SEMANTIC_WAVE",
                    "reasoning_ko": (
                        f"[전면풀이·저신뢰 표기] 문턱 미달이나 시합 규칙(force_attempt)에 따라 "
                        f"분포 의미 복소 파동 공명 최상위 선지 {best_k_w}({note_w})를 저신뢰 최선 답안으로 제출."
                    ),
                }
        q_terms = {t.lower() for t in _extract_salient_terms(q_clean, limit=24)}
        lex = self.runtime.q9_branch.synonym_lexicon
        scored_t: List[Tuple[float, str]] = []
        for ch in choices:
            ck = str(ch.get("key") or "").strip().upper()
            ct = str(ch.get("text") or "").strip()
            if not ck:
                continue
            c_terms = [t.lower() for t in _extract_salient_terms(ct, limit=12)]
            hits = 0.0
            for t in c_terms:
                if t in q_terms:
                    hits += 1.0
                elif lex is not None and lex.matches_synonym_in_set(t, q_terms, None):
                    hits += 0.7
            raw = hits / max(1.0, float(len(c_terms)))
            eff = -raw if is_neg else raw
            scored_t.append((eff, ck))
        scored_t.sort(key=lambda x: x[0], reverse=True)
        best_k = scored_t[0][1] if scored_t else str(choices[0].get("key") or "1")
        margin = (scored_t[0][0] - scored_t[1][0]) if len(scored_t) >= 2 else 0.0
        return {
            "choice_key": best_k,
            "confidence": round(min(0.45, max(0.15, 0.22 + abs(scored_t[0][0]) * 0.3)), 3),
            "margin": round(max(0.0, margin), 3),
            "source_tag": "FORCE_ATTEMPT_WORLD_RANK",
            "reasoning_ko": (
                f"[전면풀이·저신뢰 표기] 문턱 미달이나 시합 규칙(force_attempt)에 따라 "
                f"L0 어근·극성 변별 최상위 선지 {best_k}를 저신뢰 최선 답안으로 제출."
            ),
        }

    def solve_with_2pass_reflection(
        self,
        *,
        scope: str = "현실",
        entity: str = "",
        relation: str = "definition",
        question_text: str = "",
        choices: Optional[Sequence[Dict[str, Any]]] = None,
        math_spec: Optional[Dict[str, Any]] = None,
        use_pruning: bool = True,
        record_gap_on_fail: bool = True,
        force_attempt: bool = False,
        max_reflect_passes: int = 2,
    ) -> Dict[str, Any]:
        """`Q9-Reflect`: Pass 0 -> Pass 1(정확 오픈북) -> [max_reflect_passes>=2: Pass 2 유추] -> [선택: Force] (`D139` 무오염!)."""
        rule_dec = None
        if hasattr(self.runtime, "rule_stack") and self.runtime.rule_stack is not None:
            rule_dec = self.runtime.rule_stack.compose(
                input_text=question_text,
                has_choices=bool(choices),
                explicit_protocol="S3_PROTO_EVAL_FORCE_ATTEMPT" if force_attempt else "S3_PROTO_EVAL_HONEST",
                force_attempt=bool(force_attempt),
            )

        item = {
            "qid": f"LIVE-{self._seq + 1}",
            "subject": scope,
            "scope": scope,
            "entity": entity,
            "relation": relation,
            "question": question_text,
            "choices": list(choices or []),
            "math_spec": math_spec,
        }
        trace: List[Dict[str, Any]] = []

        # Pass 0: 기본 Q9-Branch 직답 추론
        out0 = self.runtime.think_with_branches(
            scope=scope,
            entity=entity,
            relation=relation,
            question_text=question_text,
            choices=choices,
            math_spec=math_spec,
            use_pruning=use_pruning,
            use_notebook=False,
        )
        conf0 = float(out0.get("confidence") or 0.0)
        trace.append({"pass": 0, "status": out0.get("status"), "conf": round(conf0, 3), "source": out0.get("source_tag", "")})
        if out0.get("status") == "ANSWER" and conf0 >= 0.50:
            out0 = dict(out0)
            out0["resolution_stage"] = "PASS_0_DIRECT"
            out0["decision_certainty"] = "HIGH_CONFIDENCE"
            out0["abstention_would_have_occurred"] = False
            out0["reflective_passes"] = trace
            out0["unsolvable_gap_recorded"] = None
            if rule_dec is not None:
                out0["rule_decision_summary"] = rule_dec.summary_ko
            return out0

        # Pass 1: 1차 자가 원인 분석 + 고정밀 오픈북 역검색 (유사 추측 아직 OFF!)
        wl0 = out0.get("white_light_report") if isinstance(out0, dict) else None
        uv_vetoed_keys: Set[str] = set()
        if isinstance(wl0, dict):
            for tc in wl0.get("top_candidates") or []:
                if tc.get("ultrametric_violations"):
                    uv_vetoed_keys.add(str(tc.get("choice_key") or "").strip().upper())

        diag1 = self.meta.diagnose_failure(item, out0, "ABSTAIN")
        trace.append({"pass": 1, "action": "SELF_DIAGNOSE_OPENBOOK_EXACT", "failure_type": diag1.failure_type})

        if choices:
            if int(max_reflect_passes) >= 2:
                # Step 27-A: Pass-1과 Pass-2를 단 1회 오픈북 조회+채점으로 융합 (비트 동일, 2.0× 가속!)
                r1, r2 = self.meta.open_book_dual_pass_retry(item, diag1)
            else:
                # Option C (Turn 298 실증 반영): Pass-1 고정밀 오픈북 대조만 수행 (Pass-2 억지 유추 생략 -> 정밀도↑·속도↑!)
                r1 = self.meta.open_book_analogical_retry(item, diag1, allow_analogical_fallback=False)
                r2 = r1
            if (not r1.abstained) and r1.chosen_key and (str(r1.chosen_key).strip().upper() not in uv_vetoed_keys):
                res = dict(out0)
                res.update(
                    {
                        "status": "ANSWER",
                        "choice_key": r1.chosen_key,
                        "answer": r1.chosen_key,
                        "confidence": r1.confidence,
                        "decision_certainty": "HIGH_CONFIDENCE",
                        "abstention_would_have_occurred": False,
                        "source_tag": "Q9_REFLECT_PASS1_OPENBOOK",
                        "resolution_stage": "PASS_1_OPENBOOK_EXACT",
                        "reasoning_ko": r1.reasoning_ko,
                        "evidence_titles": r1.evidence_titles,
                        "reflective_passes": trace,
                        "unsolvable_gap_recorded": None,
                    }
                )
                return res
        else:
            ft1 = self._free_text_openbook_pass(question_text or entity, entity, scope, allow_analogical=False)
            if ft1 is not None:
                res = dict(out0)
                res.update(ft1)
                res["resolution_stage"] = "PASS_1_OPENBOOK_EXACT"
                res["decision_certainty"] = "HIGH_CONFIDENCE"
                res["abstention_would_have_occurred"] = False
                res["reflective_passes"] = trace
                res["unsolvable_gap_recorded"] = None
                return res

        # Pass 2: 2차 연속 재탐색 — Option C(max_reflect_passes=1)에서는 오답률 증가·시간 낭비 방지를 위해 생략!
        near_miss_cand: Optional[Dict[str, Any]] = None
        r2_last: Optional[OpenBookRetryResult] = r2 if choices else None
        if int(max_reflect_passes) >= 2:
            trace.append({"pass": 2, "action": "ANALOGICAL_CLOSEST_PATTERN_RETRY", "needed": diag1.needed_knowledge_ko})
            if choices:
                th2 = self.runtime.q9_branch.threshold_calibrator.thresholds
                r2_last = r2
                if (not r2.abstained) and r2.chosen_key and r2.margin >= th2.pass2_min_margin and (str(r2.chosen_key).strip().upper() not in uv_vetoed_keys):
                    res = dict(out0)
                    res.update(
                        {
                            "status": "ANSWER",
                            "choice_key": r2.chosen_key,
                            "answer": r2.chosen_key,
                            "confidence": r2.confidence,
                            "decision_margin": r2.margin,
                            "decision_score": r2.candidate_score or r2.confidence,
                            "decision_certainty": "MODERATE_CONFIDENCE",
                            "abstention_would_have_occurred": False,
                            "source_tag": "Q9_REFLECT_PASS2_ANALOGICAL",
                            "resolution_stage": "PASS_2_ANALOGICAL",
                            "reasoning_ko": r2.reasoning_ko,
                            "evidence_titles": r2.evidence_titles,
                            "reflective_passes": trace,
                            "unsolvable_gap_recorded": None,
                        }
                    )
                    return res
                if r2.candidate_key and r2.margin >= 0.030 and r2.candidate_score >= 0.075:
                    near_miss_cand = {
                        "strategy": "Q9_REFLECT_PASS2_ANALOGICAL",
                        "choice_key": r2.candidate_key,
                        "score": float(r2.candidate_score),
                        "margin": float(r2.margin),
                    }
            else:
                ft2 = self._free_text_openbook_pass(question_text or entity, entity, scope, allow_analogical=True)
                if ft2 is not None:
                    res = dict(out0)
                    res.update(ft2)
                    res["resolution_stage"] = "PASS_2_ANALOGICAL"
                    res["decision_certainty"] = "MODERATE_CONFIDENCE"
                    res["abstention_would_have_occurred"] = False
                    res["reflective_passes"] = trace
                    res["unsolvable_gap_recorded"] = None
                    return res

        # Pass 3 (선택): 시합 규칙(`S3_PROTO_EVAL_FORCE_ATTEMPT`) 활성 시 기권 없이 최선 답안 제출 + 저신뢰 정직 표기!
        if force_attempt and choices:
            wl_top_cands = (wl0.get("top_candidates") or []) if isinstance(wl0, dict) else []
            if wl_top_cands and (not _choices_are_math_only(choices)):
                # Stage 3 Combo 융합: Pass-0 백색광 8대역 합주 점수 + Pass-2 오픈북 역조회 1위 가산(UV 위반 제외!)
                r2_ck = str(r2_last.candidate_key or "").strip().upper() if r2_last is not None else ""
                r2_sc = float(r2_last.candidate_score or 0.0) if r2_last is not None else 0.0
                fused_cands: List[Tuple[float, Dict[str, Any]]] = []
                for cand in wl_top_cands:
                    ck_c = str(cand.get("choice_key") or "").strip().upper()
                    base_s = float(cand.get("effective_score", 0.0))
                    # Pass-2 410k 오픈북 역조회 근거가 UV 위반 없는 후보와 일치하면 보강 간섭 가산!
                    if r2_ck and ck_c == r2_ck and (ck_c not in uv_vetoed_keys):
                        base_s += 0.32 * max(0.15, min(1.0, r2_sc + 0.25))
                    fused_cands.append((base_s, cand))
                fused_cands.sort(key=lambda x: x[0], reverse=True)
                best_f_sc, best_wl = fused_cands[0]
                sec_f_sc = fused_cands[1][0] if len(fused_cands) >= 2 else 0.0
                wl_margin = float(best_f_sc - sec_f_sc)
                forced = {
                    "choice_key": str(best_wl.get("choice_key") or ""),
                    "confidence": round(min(0.49, max(0.15, 0.25 + max(0.0, best_f_sc) * 0.35)), 3),
                    "margin": round(max(0.0, wl_margin), 3),
                    "source_tag": "FORCE_WHITE_LIGHT_PRISM",
                    "reasoning_ko": (
                        f"[전면풀이·백색광+오픈북 합주 1위] 정직 이중 자 문턱 미달이나 8대역 백색광-프리즘·UV 감점·역률 보정 + Pass-2 오픈북 융합 1위 선지 "
                        f"{best_wl.get('choice_key')} (P={best_wl.get('active_power_P', 0):+.2f}, PF={best_wl.get('power_factor_cos', 0):.2f}) 제출."
                    ),
                }
            else:
                forced = self._force_best_effort_choice(
                    question_text=question_text,
                    choices=choices,
                    prior_candidate_key=(r2_last.candidate_key if r2_last is not None else ""),
                    prior_candidate_score=(r2_last.candidate_score if r2_last is not None else 0.0),
                    prior_margin=(r2_last.margin if r2_last is not None else 0.0),
                )
            trace.append({"pass": 3, "action": "FORCE_ATTEMPT_BEST_EFFORT", "chosen": forced["choice_key"], "source": forced["source_tag"]})
            res_f = dict(out0)
            res_f.update(
                {
                    "status": "ANSWER",
                    "choice_key": forced["choice_key"],
                    "answer": forced["choice_key"],
                    "confidence": forced["confidence"],
                    "decision_margin": forced["margin"],
                    "decision_certainty": "LOW_CONFIDENCE_BEST_EFFORT",
                    "abstention_would_have_occurred": True,
                    "source_tag": forced["source_tag"],
                    "resolution_stage": "PASS_3_FORCE_ATTEMPT_LOW_CONF",
                    "reasoning_ko": forced["reasoning_ko"],
                    "reflective_passes": trace,
                    "unsolvable_gap_recorded": None,
                }
            )
            if rule_dec is not None:
                res_f["rule_decision_summary"] = rule_dec.summary_ko
            return res_f

        # 연속 2회 반복 후에도 미해결 -> 진짜 해결 불가 결손(TRUE_UNSOLVABLE_GAP)으로 확정 & 노트 기록!
        gap_dict: Optional[Dict[str, Any]] = None
        if record_gap_on_fail:
            # 동일 질문 중복 등록 방지
            q_norm = strip_latex_layout_markup(question_text or entity).lower()
            existing = next(
                (n for n in self.unresolved_notes if strip_latex_layout_markup(n.question_text).lower() == q_norm and n.status == "UNSOLVED"),
                None,
            )
            if existing is None:
                note = UnresolvedGapNote(
                    gap_id=self._next_gap_id(),
                    question_text=question_text or entity,
                    scope=scope,
                    entity=entity,
                    relation=relation,
                    choices=list(choices or []),
                    failure_type=diag1.failure_type,
                    root_cause_ko=diag1.root_cause_ko,
                    needed_knowledge_ko=diag1.needed_knowledge_ko,
                    recommended_strategy_ko=diag1.recommended_strategy_ko,
                    search_terms=list(diag1.target_search_terms),
                )
                self.unresolved_notes.append(note)
                gap_dict = note.to_dict()
            else:
                gap_dict = existing.to_dict()

        out_fail = dict(out0)
        out_fail["status"] = "ASK_EXTERNAL"
        out_fail["resolution_stage"] = "TRUE_UNSOLVABLE_GAP"
        out_fail["decision_certainty"] = "ABSTAINED_HONEST"
        out_fail["abstention_would_have_occurred"] = True
        out_fail["reflective_passes"] = trace
        out_fail["near_miss_candidate"] = near_miss_cand
        out_fail["unsolvable_gap_recorded"] = gap_dict
        out_fail["request_for_user_ko"] = (
            f"2회 연속 자가 분석·대백과 재탐색 후에도 해결할 수 없어 미해결 노트에 기록했습니다. "
            f"[원인: {diag1.root_cause_ko}] [필요 지식/방법: {diag1.needed_knowledge_ko}]"
        )
        return out_fail

    def revisit_unresolved_after_learning(self, max_checks: int = 25) -> Dict[str, Any]:
        """새로운 정보를 학습한 뒤 미해결 노트의 항목들을 자동 재시도하여 자력 해결 여부를 확인한다."""
        checked = 0
        resolved: List[Dict[str, Any]] = []
        for note in self.unresolved_notes:
            if note.status != "UNSOLVED":
                continue
            if checked >= max_checks:
                break
            checked += 1
            res = self.solve_with_2pass_reflection(
                scope=note.scope,
                entity=note.entity,
                relation=note.relation,
                question_text=note.question_text,
                choices=note.choices if note.choices else None,
                record_gap_on_fail=False,
            )
            if res.get("status") == "ANSWER":
                note.status = "SELF_RESOLVED_AFTER_LEARNING"
                note.resolved_answer = str(res.get("choice_key") or res.get("answer") or "")[:200]
                note.resolved_via = str(res.get("resolution_stage") or "")
                resolved.append(note.to_dict())
        still_open = sum(1 for n in self.unresolved_notes if n.status == "UNSOLVED")
        return {
            "checked": checked,
            "newly_resolved": len(resolved),
            "still_unsolved": still_open,
            "resolved_items": resolved,
        }
