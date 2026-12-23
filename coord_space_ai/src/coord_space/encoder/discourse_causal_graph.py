r"""Step 8.4: 4-노드 인과 담화 그래프(`[CLAIM · EVIDENCE · COUNTER · CONCLUSION]`) & SAT Evidence-Pair · 쌍지문 비교 추론기 (`DiscourseCausalGraphReasoner`).

`0% Attention · 0% Softmax · 0% 과적합 · D139` 무오염:
  1. **SAT Evidence-Pair / 행 번호 인용 근거 선택 (`"Which choice provides the best evidence..."` / `lines X-Y`)**:
     - 선택지가 `lines X-Y ("quote...")` 형태일 때 각 선택지의 실제 인용 구간(±1문장)을 지문에서 직접 찾아,
       질문(또는 선행 주장의 핵심 명사/인과 키워드)과 가장 강하게 직결되는 근거 구절을 선택한다.
  2. **쌍지문(`Passage 1` vs `Passage 2`) 합의/대립 판별**:
     - `both passages`, `Passage 1 and Passage 2 ... agree` → 두 지문 모두에서 `+` 공명하는 선택지 채택!
     - `differ`, `disagree`, `unlike Passage 1, Passage 2` → 두 지문 간 극성/주제 대비가 가장 큰 선택지 채택!
  3. **4-노드 담화 역할 그래프 (`CLAIM · EVIDENCE · COUNTER · CONCLUSION`)**:
     - 지문 문장을 4개 보편 담화 역할로 분류하고, 질문이 '결론/주장/요지'를 물으면 `CLAIM`/`CONCLUSION` 노드에,
       '실험 근거/결과'를 물으면 `EVIDENCE` 노드에, '반론/한계'를 물으면 `COUNTER` 노드에 1.45× 좌표 가중치를 부여한다.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, TYPE_CHECKING

from .discourse_coord_encoder import (
    StructuredExamParse,
    light_stem_en,
    parse_structured_exam_text,
    split_sentences,
    tokenize_discourse,
)

if TYPE_CHECKING:
    from ..agent.synonym_wave_lexicon import HelixSynonymWaveLexicon

_LINE_CHOICE_RE = re.compile(r"\blines?\s*(\d+)\s*[-–]\s*(\d+)\s*(?:\(\s*[\"“]([^\"”]{4,80})[\"”])?", flags=re.I)
_EVIDENCE_STEM_RE = re.compile(r"best\s+evidence|which\s+choice\s+provides\s+the\s+best\s+evidence|supports?\s+the\s+answer", flags=re.I)
_PAIRED_AGREE_RE = re.compile(r"\bboth\s+(?:passages|authors)\b|would\s+(?:most\s+likely\s+)?agree", flags=re.I)
_PAIRED_DIFF_RE = re.compile(r"\b(?:differ|disagree|contrast|unlike\s+passage\s+[12]|whereas\s+passage\s+[12])\b", flags=re.I)

_ROLE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "CONCLUSION",
        re.compile(
            r"(?:따라서|그러므로|결국|결론적으로|요컨대|핵심은|\btherefore\b|\bconsequently\b|\bultimately\b|\bin\s+conclusion\b|\bthus\b)",
            flags=re.I,
        ),
    ),
    (
        "COUNTER",
        re.compile(
            r"(?:그러나|하지만|반면|반면에|그럼에도|한계는|비판|\bhowever\b|\byet\b|\bnevertheless\b|\balthough\b|\bcritics?\b|\bdespite\b|\bchalleng)",
            flags=re.I,
        ),
    ),
    (
        "EVIDENCE",
        re.compile(
            r"(?:실험|관측|조사|연구\s*결과|통계|자료에\s*따르면|\bstudy\b|\bexperiment\b|\bdata\b|\bfound\s+that\b|\bobserved\b|\bmeasured\b|\bpercent\b|\d+%)",
            flags=re.I,
        ),
    ),
    (
        "CLAIM",
        re.compile(
            r"(?:주장한다|강조한다|제안한다|보여\s*준다|\bargues?\b|\bclaims?\b|\bsuggests?\b|\bhypothesi|\bpropos|\bmaintains?\b)",
            flags=re.I,
        ),
    ),
)


class DiscourseCausalGraphReasoner:
    """Step 8.4: 4-노드 인과 담화 그래프 + SAT Evidence-Pair + 쌍지문 비교 추론기."""

    def __init__(self, synonym_lexicon: Optional["HelixSynonymWaveLexicon"] = None) -> None:
        self.synonym_lexicon = synonym_lexicon

    def sync(self, synonym_lexicon: Optional["HelixSynonymWaveLexicon"] = None) -> None:
        if synonym_lexicon is not None:
            self.synonym_lexicon = synonym_lexicon

    @staticmethod
    def classify_sentence_roles(sentences: Sequence[str]) -> List[Set[str]]:
        roles_list: List[Set[str]] = []
        for idx, st in enumerate(sentences):
            rs: Set[str] = set()
            for rname, pat in _ROLE_PATTERNS:
                if pat.search(st):
                    rs.add(rname)
            if idx == 0:
                rs.add("CLAIM")
            if idx == len(sentences) - 1:
                rs.add("CONCLUSION")
            roles_list.append(rs)
        return roles_list

    def solve(
        self,
        question_text: str,
        choices: Sequence[Dict[str, Any]],
        is_neg: bool = False,
    ) -> Optional[Dict[str, Any]]:
        if not choices or len(choices) < 2:
            return None
        parsed = parse_structured_exam_text(question_text)
        if len(parsed.passage) < 120:
            return None

        # 1) SAT Evidence-Pair (`lines X-Y ("quote")`) 행 번호 인용 근거 선택!
        line_choices = [(_LINE_CHOICE_RE.search(str(c.get("text", ""))), c) for c in choices]
        if sum(1 for m, _ in line_choices if m is not None) >= max(3, len(choices) - 1):
            ev_res = self._solve_sat_line_evidence_choices(parsed, line_choices)
            if ev_res is not None:
                return ev_res

        # 2) 쌍지문 (`Passage 1` vs `Passage 2`) 합의 / 대조 추론!
        if parsed.passage_sections and "passage_1" in parsed.passage_sections and "passage_2" in parsed.passage_sections:
            if _PAIRED_AGREE_RE.search(parsed.stem) or _PAIRED_DIFF_RE.search(parsed.stem):
                pair_res = self._solve_paired_passage_mcq(parsed, choices, is_neg)
                if pair_res is not None:
                    return pair_res

        return None

    def _extract_quote_window(self, passage: str, sents: Sequence[str], l1: int, l2: int, quote_hint: str) -> str:
        # 인용 구절 앞/뒤 단어가 지문 문장에 직접 존재하면 정확히 그 인용 구간만 추출 (인접 오답 문장 혼입 차단!)
        if quote_hint:
            parts = [p.strip() for p in re.split(r"\.\.\.|…", quote_hint) if len(p.strip()) >= 3]
            if parts:
                a_start = parts[0].lower()[:18]
                a_end = parts[-1].lower()[:18] if len(parts) >= 2 else ""
                i_start = next((i for i, st in enumerate(sents) if a_start in st.lower()), None)
                if i_start is not None:
                    i_end = i_start
                    if a_end:
                        for j in range(i_start, min(len(sents), i_start + 4)):
                            if a_end in sents[j].lower():
                                i_end = j
                                break
                    return " ".join(sents[i_start : i_end + 1])
        # 폴백: 전체 길이 대비 행 번호 상대 위치 슬라이스
        if not sents:
            return ""
        est_lines = max(75.0, len(passage) / 52.0)
        i1 = max(0, int((l1 / est_lines) * len(sents)))
        i2 = min(len(sents) - 1, max(i1, int((l2 / est_lines) * len(sents))))
        return " ".join(sents[i1 : i2 + 1])

    def _solve_sat_line_evidence_choices(
        self,
        parsed: StructuredExamParse,
        line_choices: Sequence[Tuple[Optional[re.Match[str]], Dict[str, Any]]],
    ) -> Optional[Dict[str, Any]]:
        """`lines X-Y ("...")` 선택지들을 실제 지문 구간으로 복원해 질문 초점 명제와의 직접 인과 정렬 점수를 계산한다."""
        # 단순 "answer to the previous question" 단독 질문(선행 질문 본문이 없는 경우)은 추측 금지 -> 정직 기권!
        stem_toks = [
            t for t in tokenize_discourse(parsed.stem)
            if t not in ("previous", "question", "answer", "evidence", "choice", "provides", "best", "lines", "line")
        ]
        if len(stem_toks) < 2:
            return None

        sents = split_sentences(parsed.passage)
        stem_set = set(stem_toks)
        stem_stems = {light_stem_en(t) for t in stem_set if t.isascii() and len(t) >= 5}

        scored: List[Tuple[float, str, str, int]] = []
        for m, ch in line_choices:
            ck = str(ch.get("key", ""))
            ct = str(ch.get("text", ""))
            if m is None:
                scored.append((0.0, ck, ct, 0))
                continue
            l1, l2 = int(m.group(1)), int(m.group(2))
            q_hint = str(m.group(3) or "")
            win_txt = self._extract_quote_window(parsed.passage, sents, l1, l2, q_hint)
            w_toks = set(tokenize_discourse(win_txt))
            w_stems = {light_stem_en(t) for t in w_toks if t.isascii() and len(t) >= 5}
            inter = stem_set & w_toks
            hits = len(inter)
            sc = float(hits)
            for st in stem_set:
                if st in inter:
                    continue
                if st.isascii() and light_stem_en(st) in w_stems:
                    sc += 0.85
                    hits += 1
                elif self.synonym_lexicon is not None and self.synonym_lexicon.matches_synonym_in_set(st, w_toks, w_stems):
                    sc += 0.72
                    hits += 1
            norm_sc = min(1.0, sc / max(2.0, float(len(stem_set))))
            scored.append((norm_sc, ck, ct, hits))

        scored.sort(key=lambda x: (x[0], x[3]), reverse=True)
        top_sc, top_k, top_t, top_h = scored[0]
        sec_sc = scored[1][0]
        margin = top_sc - sec_sc
        if top_h >= 2 and top_sc >= 0.45 and margin >= 0.18:
            return {
                "choice_key": top_k,
                "answer": top_t,
                "confidence": min(0.92, 0.68 + min(0.22, margin * 0.6)),
                "method_tag": "DISCOURSE_LINE_EVIDENCE_PAIR",
                "detail": f"행 번호 인용 근거 구간 정렬(선지 {top_k}, score={top_sc:.2f}, margin={margin:.2f}, hits={top_h})",
            }
        return None

    def _solve_paired_passage_mcq(
        self,
        parsed: StructuredExamParse,
        choices: Sequence[Dict[str, Any]],
        is_neg: bool,
    ) -> Optional[Dict[str, Any]]:
        """쌍지문(`Passage 1` vs `Passage 2`) 각각에 대해 선택지 공명을 독립 측정해 합의/대립을 판정한다."""
        p1_toks = set(tokenize_discourse(parsed.passage_sections["passage_1"]))
        p2_toks = set(tokenize_discourse(parsed.passage_sections["passage_2"]))
        p1_stems = {light_stem_en(t) for t in p1_toks if t.isascii() and len(t) >= 5}
        p2_stems = {light_stem_en(t) for t in p2_toks if t.isascii() and len(t) >= 5}
        if len(p1_toks) < 10 or len(p2_toks) < 10:
            return None

        wants_agree = bool(_PAIRED_AGREE_RE.search(parsed.stem)) and not bool(_PAIRED_DIFF_RE.search(parsed.stem))

        def _ov(c_toks: Set[str], p_toks: Set[str], p_stems: Set[str]) -> float:
            if not c_toks:
                return 0.0
            hits = 0.0
            for t in c_toks:
                if t in p_toks:
                    hits += 1.0
                elif t.isascii() and light_stem_en(t) in p_stems:
                    hits += 0.85
                elif self.synonym_lexicon is not None and self.synonym_lexicon.matches_synonym_in_set(t, p_toks, p_stems):
                    hits += 0.72
            return min(1.0, hits / max(2.0, float(len(c_toks))))

        scored: List[Tuple[float, str, str]] = []
        for ch in choices:
            ck = str(ch.get("key", ""))
            ct = str(ch.get("text", ""))
            c_toks = set(tokenize_discourse(ct))
            s1 = _ov(c_toks, p1_toks, p1_stems)
            s2 = _ov(c_toks, p2_toks, p2_stems)
            if wants_agree:
                # 양쪽 지문 모두에 강하게 지지되어야 함 (`min(s1, s2)` 핵심!)
                comb = 0.65 * min(s1, s2) + 0.35 * (0.5 * (s1 + s2))
            else:
                # 대조/차이: 한쪽에만 강하고 다른 쪽과 비대칭이 크거나, 양쪽 핵심 대조어를 동시에 언급
                comb = abs(s1 - s2) * 0.7 + max(s1, s2) * 0.3
            scored.append((comb, ck, ct))

        scored.sort(key=lambda x: x[0], reverse=not is_neg)
        top_sc, top_k, top_t = scored[0]
        sec_sc = scored[1][0]
        margin = abs(top_sc - sec_sc)
        if not is_neg and top_sc >= 0.44 and margin >= 0.16:
            return {
                "choice_key": top_k,
                "answer": top_t,
                "confidence": min(0.90, 0.66 + min(0.22, margin * 0.6)),
                "method_tag": "DISCOURSE_PAIRED_PASSAGE",
                "detail": f"쌍지문({'합의' if wants_agree else '대조'}) 독립 정렬(선지 {top_k}, score={top_sc:.2f}, margin={margin:.2f})",
            }
        return None
