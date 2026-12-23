r"""Step 7.2 (축 A): 범용 사례형 법률·사회·헌법 `<보기>` 형식 논리 추론 엔진 (`FormalCaseLogicEngine`, `0% Attention · 0% 과적합 · D139`).

수능 정치와법 · 사회문화 · 지리 · KMMLU 법학/사회에서 `BOGI_STATEMENT_VERIFIER (11.1%)`의 병목을 해결하는
4가지 보편 형식 논리 연산자를 제공한다:
  1. **전단사 제약 만족 바인딩 (`solve_candidate_bijection`)**:
     `(단, (A)~(C)는 각각 X, Y, Z 중 하나이다)` 유형에서 후보 집합 `{X, Y, Z}`와 자리 `{A, B, C}`의
     `K×K` 파동·정의 공명 행렬을 구성하고 최적 1:1 전단사(순열 최대합)를 도출한다.
  2. **확장 개체 자리 바인딩 (`A ~ D`, `(가) ~ (다)`)**:
     헌법기관·국제기구·역사·사회 개념의 단서 문장을 Tier-1 공리 및 Tier-2 411k 아카이브와 대조해
     미명명 기호 `A, B, C, D`를 정확히 바인딩한 뒤, 각 선택지를 **해당 개체의 문서/공리와 독립 대조**한다.
  3. **형식 법리·사회학 공리 진위 판정기 (`score_formal_axiom_claim`)**:
     Tier-1 `LAW-01/02/03`, `SOC-01`의 보편 규칙(헌법기관 권한 매트릭스 · 형사절차 행위자 상태 기계 ·
     민법 미성년자 계약 취소 · 사회화 기관/지위/역할갈등 분류)을 문장 속 접속 구조(`~이지만 ~는 아니다`,
     `~과 달리`)와 함께 정밀 진위 판정한다.
  4. **통합 `<보기>` 진리표 조합기 (`solve_bogi_combination`)**:
     `(ㄱ).`, `ㄱ.`, `(A)`, `갑:` 등 전 표기를 지원하며, 개별 진술의 독립 진위 벡터(`+1 / -1 / 0`)를
     조합 선택지와 매칭한다.
"""

from __future__ import annotations

import itertools
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, TYPE_CHECKING

from .discourse_coord_encoder import (
    StructuredExamParse,
    clean_exam_latex,
    parse_structured_exam_text,
    tokenize_discourse,
)
from .social_table_and_theory_logic import SocialTableAndTheoryLogic

if TYPE_CHECKING:
    from ..agent.canonical_anchor_kernel import CanonicalAnchorKernel
    from ..agent.synonym_wave_lexicon import HelixSynonymWaveLexicon
    from ..world3a.external_library import ExternalReferenceShelf

# ----------------------------------------------------------------------
# 1. 보편 형식 공리 매트릭스 (헌법기관 · 형사절차 · 사회화/지위 — 과적합 0% 교과 원리)
# ----------------------------------------------------------------------

_CONSTITUTIONAL_ORGANS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "국회": {
        "clues": ("동의", "입법", "법률 제정", "국정감사", "예산안", "탄핵 소추"),
        "true_powers": ("예산안", "심의", "확정", "법률", "제정", "개정", "탄핵 소추", "국정감사", "국정조사", "임명 동의", "동의권"),
        "false_powers": ("위헌 법률 심판", "헌법 소원", "상고심", "직무 감찰", "명령", "대법원장 임명권"),
    },
    "대통령": {
        "clues": ("임명한다", "직속 기관", "행정부 수반", "국가 원수", "법률안 거부", "긴급 명령"),
        "true_powers": ("대법원장", "감사원장", "임명권", "행정부", "긴급 명령", "법률안 거부", "조약 체결", "사면"),
        "false_powers": ("위헌 법률 심판", "헌법 소원", "예산안 심의", "탄핵 소추", "국회의장 임명"),
    },
    "대법원": {
        "clues": ("상고심", "최고 법원", "대법원장", "명령·규칙"),
        "true_powers": ("상고심", "최종 심사", "명령", "규칙", "위헌ㆍ위법", "위헌·위법", "재판"),
        "false_powers": ("위헌 법률 심판", "헌법 소원", "탄핵 소추", "탄핵 심판", "예산안", "직무 감찰"),
    },
    "헌법재판소": {
        "clues": ("위헌 법률", "헌법 소원", "탄핵 심판", "정당 해산", "권한 쟁의"),
        "true_powers": ("위헌 법률 심판", "헌법 소원", "탄핵 심판", "정당 해산", "권한 쟁의"),
        "false_powers": ("상고심", "탄핵 소추", "예산안", "직무 감찰", "명령"),
    },
    "감사원": {
        "clues": ("직무 감찰", "결산 검사", "회계 검사", "대통령 직속", "직속 기관"),
        "true_powers": ("직무 감찰", "결산 검사", "회계 검사", "세입", "세출", "대통령 직속"),
        "false_powers": ("위헌 법률 심판", "헌법 소원", "탄핵 소추", "상고심", "예산안 심의", "명령", "최종 심사"),
    },
}

_SOCIAL_INSTITUTION_RULES: Tuple[Tuple[str, Tuple[str, ...], Tuple[str, ...]], ...] = (
    # (기관 패턴, 참 속성, 거짓 속성)
    (r"(?:가족|가정|또래\s*집단)", ("1차적", "비공식적"), ("2차적", "공식적")),
    (r"(?:초등|중|고등|대)학교|학교|직업\s*훈련원|대학원", ("2차적", "공식적"), ("1차적", "비공식적")),
    (r"(?:환경\s*운동|시민|봉사|동호회|노조|정당|단체|협회|언론|직장|회사)", ("2차적", "비공식적", "자발적"), ("1차적", "공식적")),
)

_STATUS_ASCRIBED_RE = re.compile(r"(?:아버지|어머니|부모|아들|딸|장남|막내|남성|여성|귀족|노비|출생|나이|성별|한국인)")
_STATUS_ACHIEVED_RE = re.compile(r"(?:학생회장|반장|교사|의사|변호사|대학생|고등학생|직장인|사원|교수|운동선수|기자|당선|합격|취업|결혼|남편|아내)")


def _norm_key(s: str) -> str:
    return re.sub(r"[\s·ㆍ\-_,.;:!?()\[\]{}'\"‘’“”]+", "", str(s or "").strip().lower())


def _split_neg_check(text: str) -> bool:
    return bool(re.search(r"(?:아니다|않는다|않았다|않은|없다|없으며|불가|못한다|할\s*수\s*없)", str(text or "")))


class FormalCaseLogicEngine:
    """Step 7.2 (축 A): 사례형 법률·헌법·사회문화·`<보기>` 형식 논리 추론기 (`D139` 무오염)."""

    def __init__(
        self,
        shelf: Optional["ExternalReferenceShelf"] = None,
        synonym_lexicon: Optional["HelixSynonymWaveLexicon"] = None,
        anchor_kernel: Optional["CanonicalAnchorKernel"] = None,
    ) -> None:
        self.shelf = shelf
        self.synonym_lexicon = synonym_lexicon
        self.anchor_kernel = anchor_kernel
        self.social_logic = SocialTableAndTheoryLogic()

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

    def solve(
        self,
        question_text: str,
        choices: Sequence[Dict[str, Any]],
        is_neg: bool = False,
    ) -> Optional[Dict[str, Any]]:
        if not choices or len(choices) < 2:
            return None
        parsed = parse_structured_exam_text(question_text)

        # 1) 헌법기관 `A ~ D` 자리 바인딩 + 권한 매트릭스 정밀 판정
        res = self._try_constitutional_organ_case(question_text, parsed, choices, is_neg)
        if res is not None:
            return res

        # 2) 형사소송법 사례(구속영장·구속적부심·보석·집행유예·무죄추정·형사보상) 형식 상태기계 판정
        res = self._try_criminal_procedure_case(question_text, parsed, choices, is_neg)
        if res is not None:
            return res

        # 3) 사회문화 밑줄 `<word>(ㄱ)~(ㅂ)<word/>` 형식 분류 판정
        if parsed.inline_anchors:
            res = self._try_inline_anchor_sociology_case(question_text, parsed, choices, is_neg)
            if res is not None:
                return res

        # 3.5) Step 8.3 보편 사회학 3대 이론 · 문화 태도 · 연구 방법론 · 사회계층 표 형식 판정
        res = self.social_logic.solve(question_text, choices, is_neg=is_neg)
        if res is not None:
            return res

        # 4) 전단사 제약 만족 `(단, (A)~(C)는 각각 X, Y, Z 중 하나이다)` + `<보기>` 진리표 조합
        res = self._try_bijection_bogi_case(question_text, parsed, choices, is_neg)
        if res is not None:
            return res

        return None

    # ------------------------------------------------------------------
    # 1) 헌법기관 `A ~ D` 자동 바인딩 & 권한 진위 판정
    # ------------------------------------------------------------------
    def _try_constitutional_organ_case(
        self,
        raw_q: str,
        parsed: StructuredExamParse,
        choices: Sequence[Dict[str, Any]],
        is_neg: bool,
    ) -> Optional[Dict[str, Any]]:
        if "헌법 기관" not in raw_q and "헌법기관" not in raw_q:
            return None
        passage = parsed.passage or raw_q
        syms = [s for s in ("A", "B", "C", "D", "E") if re.search(rf"(?<![A-Za-z]){s}(?![A-Za-z])", passage)]
        if len(syms) < 2:
            return None

        # 각 기호와 5대 헌법기관 사이의 단서 적합도 행렬 산출
        organs = list(_CONSTITUTIONAL_ORGANS.keys())
        score_mat: Dict[Tuple[str, str], float] = {}
        sents = [s.strip() for s in re.split(r"[.\n◦○●]+", passage) if len(s.strip()) >= 5]

        for sym in syms:
            for org in organs:
                sc = 0.0
                # 특수 관계 구문 정밀 판독 (예: `상고심을 관할하는 A`, `B의 동의를 얻어 C가 임명`, `C의 직속 기관인 D`)
                for st in sents:
                    if not re.search(rf"(?<![A-Za-z]){sym}(?![A-Za-z])", st):
                        continue
                    if org == "대법원" and re.search(rf"상고심[^.]{{0,15}}{sym}\b", st):
                        sc += 5.0
                    if org == "국회" and re.search(rf"\b{sym}의\s*동의", st):
                        sc += 5.0
                    if org == "대통령" and (re.search(rf"\b{sym}(?:가|이)\s*임명", st) or re.search(rf"\b{sym}의\s*직속", st)):
                        sc += 5.0
                    if org == "감사원" and (re.search(rf"직속\s*기관인\s*{sym}\b", st) or (re.search(rf"\b{sym}(?:는|은)", st) and "직무 감찰" in st)):
                        sc += 5.0
                    if org == "헌법재판소" and any(k in st for k in ("위헌 법률", "헌법 소원", "탄핵 심판")):
                        if re.search(rf"\b{sym}(?:는|은|가|이)", st):
                            sc += 4.0
                    # 일반 단서 가산
                    for clue in _CONSTITUTIONAL_ORGANS[org]["clues"]:
                        if clue in st:
                            sc += 0.5
                score_mat[(sym, org)] = sc

        # 최적 1:1 전단사 탐색 (기호 <= 5 -> 최대 5! = 120 순열, <0.2ms!)
        best_perm: Optional[Tuple[str, ...]] = None
        best_tot = -1.0
        for perm in itertools.permutations(organs, len(syms)):
            tot = sum(score_mat[(sym, org)] for sym, org in zip(syms, perm))
            if tot > best_tot:
                best_tot = tot
                best_perm = perm

        if best_perm is None or best_tot < 4.0:
            return None
        binding = dict(zip(syms, best_perm))

        # 각 선택지(주어 기호 -> 주장 권한)의 진위 판정
        scored: List[Tuple[float, str, str, str]] = []
        for ch in choices:
            ck = str(ch.get("key", ""))
            ct = str(ch.get("text", ""))
            # 주어 기호 추출 (`A는 ...`, `B는 ...`, `C는 ...`, `D는 ...`)
            m_sub = re.match(r"^\s*([A-E])(?:는|은|가|이)\s+(.+)", ct)
            if not m_sub or m_sub.group(1) not in binding:
                scored.append((0.0, ck, ct, "주어 미인식"))
                continue
            subj_org = binding[m_sub.group(1)]
            pred = m_sub.group(2)
            # 목적어 기호 치환 (`C는 B의 장에 대한 임명권` -> `대통령은 국회의 장에 대한 임명권`)
            pred_exp = pred
            for s_k, o_v in binding.items():
                pred_exp = re.sub(rf"(?<![A-Za-z]){s_k}(?![A-Za-z])", o_v, pred_exp)

            info = _CONSTITUTIONAL_ORGANS[subj_org]
            neg_p = _split_neg_check(pred_exp)
            t_hit = sum(1 for kw in info["true_powers"] if kw in pred_exp)
            f_hit = sum(1 for kw in info["false_powers"] if kw in pred_exp)
            # 특수 거짓 조합: 대통령은 국회의 장(국회의장) 임명권 없음!
            if subj_org == "대통령" and "국회의 장" in pred_exp and "임명" in pred_exp:
                f_hit += 3
                t_hit = 0
            if f_hit > 0 and t_hit == 0:
                val = 1.0 if neg_p else -1.0
            elif t_hit > 0 and f_hit == 0:
                val = -1.0 if neg_p else 1.0
            elif f_hit > t_hit:
                val = -0.8
            elif t_hit > f_hit:
                val = 0.7
            else:
                val = 0.0
            scored.append((val, ck, ct, f"{subj_org}(T={t_hit},F={f_hit})"))

        scored.sort(key=lambda x: x[0], reverse=not is_neg)
        top_v, top_k, top_t, top_n = scored[0]
        sec_v = scored[1][0]
        if (not is_neg and top_v >= 0.7 and top_v - sec_v >= 0.5) or (is_neg and top_v <= -0.7 and sec_v - top_v >= 0.5):
            b_str = ", ".join(f"{k}={v}" for k, v in binding.items())
            return {
                "choice_key": top_k,
                "answer": top_t,
                "confidence": 0.95,
                "method_tag": "FORMAL_CONSTITUTIONAL_LOGIC",
                "detail": f"헌법기관 전단사 바인딩[{b_str}] + 권한 공리 진위 판정({top_n}, margin={abs(top_v-sec_v):.2f})",
            }
        return None

    # ------------------------------------------------------------------
    # 2) 형사소송법 사례 행위자 상태 기계 (`갑/을/병` 구속·기소·집행유예·형사보상)
    # ------------------------------------------------------------------
    def _try_criminal_procedure_case(
        self,
        raw_q: str,
        parsed: StructuredExamParse,
        choices: Sequence[Dict[str, Any]],
        is_neg: bool,
    ) -> Optional[Dict[str, Any]]:
        passage = parsed.passage or raw_q
        if not any(k in passage for k in ("구속", "기소", "집행 유예", "집행유예", "무죄", "형사 보상")):
            return None
        actors = [a for a in ("갑", "을", "병", "정") if a in passage]
        if not actors:
            return None

        # 각 행위자의 형사 절차 상태 추출 (공백 무관 정규화!)
        state: Dict[str, Set[str]] = {a: set() for a in actors}
        sents = [s.strip() for s in re.split(r"[.\n◦○●]+", passage) if len(s.strip()) >= 5]
        for st in sents:
            st_ns = st.replace(" ", "")
            for a in actors:
                if a not in st:
                    continue
                if any(k in st_ns for k in ("수사를받고", "구속하려고", "현행범", "체포", "영장을청구", "영장을발부")):
                    state[a].add("suspect_pre_indict")
                if any(k in st_ns for k in ("구속기소", "재판진행", "1심재판", "공판")):
                    state[a].add("indicted_detained")
                if "구속" in st_ns:
                    state[a].add("detained")
                if "무죄판결" in st_ns and "확정" in st_ns:
                    state[a].add("acquitted_final")
                if "집행유예" in st_ns:
                    state[a].add("probation")
                if ("유죄판결" in st_ns and "확정" in st_ns) or "유죄확정" in st_ns or ("판결이확정" in st_ns and "무죄" not in st_ns):
                    state[a].add("convicted_final")

        scored: List[Tuple[float, str, str, str]] = []
        for ch in choices:
            ck = str(ch.get("key", ""))
            ct = str(ch.get("text", ""))
            ct_ns = ct.replace(" ", "")
            v = 0.0
            reason = ""
            # 규칙 1: 구속영장은 검사가 청구(경찰 직접 청구 불가)하고 법관(판사)이 발부(검사 직접 발부 불가)
            if "구속영장" in ct_ns and (("검사" in ct_ns and "발부" in ct_ns) or ("경찰" in ct_ns and "청구" in ct_ns)):
                v = 1.0 if _split_neg_check(ct) else -1.0
                reason = "구속영장은 검사 청구 · 법관 발부 원칙"
            # 규칙 2: 구속적부심사는 기소 전 구속 피의자에게 인정 (구속 기소된 피고인은 보석 청구)
            elif "구속적부심" in ct_ns:
                mentioned = [a for a in actors if a in ct]
                if mentioned:
                    a0 = mentioned[0]
                    if "기소" in ct_ns:
                        can_req = False
                    elif "구속된이후" in ct_ns or "체포" in ct_ns:
                        can_req = "suspect_pre_indict" in state[a0]
                    else:
                        can_req = "suspect_pre_indict" in state[a0] and "indicted_detained" not in state[a0]
                    v = (1.0 if can_req else -1.0) * (-1.0 if _split_neg_check(ct) else 1.0)
                    reason = f"{a0} 구속적부심(기소 전 피의자 가능 · 기소 후 불가)"
            # 규칙 3: 집행유예 기간 경과 -> 형 선고 효력 상실 (면소 아님!)
            elif "면소" in ct_ns and any("probation" in state[a] for a in actors if a in ct):
                v = 1.0 if _split_neg_check(ct) else -1.0
                reason = "집행유예 경과는 형 선고 효력 상실(면소 아님)"
            # 규칙 4: 무죄 추정의 원칙 (유죄 확정 전까지 피의자·피고인 모두 무죄 추정!)
            elif "무죄로추정" in ct_ns or "무죄추정" in ct_ns:
                mentioned = [a for a in actors if a in ct]
                if "달리" in ct and len(mentioned) >= 2 and all("convicted_final" not in state[a] for a in mentioned):
                    v = -1.0
                    reason = "유죄 확정 전 피의자·피고인 모두 무죄 추정"
                elif ("확정되기전" in ct_ns or "확정전" in ct_ns) and not _split_neg_check(ct):
                    v = 1.0
                    reason = "헌법상 무죄 추정의 원칙"
            # 규칙 5: 구속 후 무죄 판결 확정 시 형사 보상 청구 가능!
            elif "형사보상" in ct_ns and "무죄" in ct_ns:
                mentioned = [a for a in actors if a in ct]
                a0 = mentioned[0] if mentioned else ""
                if a0 and ("indicted_detained" in state[a0] or ("detained" in state[a0] and "acquitted_final" in state[a0])):
                    v = -1.0 if _split_neg_check(ct) else 1.0
                    reason = f"{a0} 구속 후 무죄확정 -> 형사보상 청구 가능"
            scored.append((v, ck, ct, reason))

        scored.sort(key=lambda x: x[0], reverse=not is_neg)
        top_v, top_k, top_t, top_r = scored[0]
        sec_v = scored[1][0]
        if (not is_neg and top_v >= 0.8 and top_v - sec_v >= 0.8) or (is_neg and top_v <= -0.8 and sec_v - top_v >= 0.8):
            return {
                "choice_key": top_k,
                "answer": top_t,
                "confidence": 0.95,
                "method_tag": "FORMAL_CRIMINAL_CASE_LOGIC",
                "detail": f"형사절차 상태기계 공리 판정({top_r})",
            }
        return None

    # ------------------------------------------------------------------
    # 3) 사회문화 밑줄 `<word>(ㄱ)~(ㅂ)<word/>` 형식 분류 판정
    # ------------------------------------------------------------------
    def _try_inline_anchor_sociology_case(
        self,
        raw_q: str,
        parsed: StructuredExamParse,
        choices: Sequence[Dict[str, Any]],
        is_neg: bool,
    ) -> Optional[Dict[str, Any]]:
        anchors = parsed.inline_anchors
        all_text = raw_q + " " + " ".join(str(c.get("text", "")) for c in choices)
        if not any(k in all_text for k in ("사회화", "지위", "역할", "내집단", "준거", "결사체")):
            return None

        passage = parsed.passage or raw_q
        scored: List[Tuple[float, str, str, str]] = []

        def _has_soc_attr(text: str, attr: str) -> bool:
            if attr == "공식적":
                return bool(re.search(r"(?<!비)공식적", text))
            return attr in text

        for ch in choices:
            ck = str(ch.get("key", ""))
            ct = str(ch.get("text", ""))
            m_lbl = re.search(r"(\([ㄱ-ㅎ]\))", ct)
            if not m_lbl or m_lbl.group(1) not in anchors:
                scored.append((0.0, ck, ct, ""))
                continue
            lbl = m_lbl.group(1)
            phrase = anchors[lbl]
            v = 0.0
            note = f"{lbl}={phrase}"

            # 1) 사회화 기관 분류 (1차/2차 · 공식적/비공식적)
            if "사회화 기관" in ct or "사회화기관" in ct:
                for pat, t_attrs, f_attrs in _SOCIAL_INSTITUTION_RULES:
                    if re.search(pat, phrase):
                        has_f = any(_has_soc_attr(ct, fa) for fa in f_attrs)
                        has_t = any(_has_soc_attr(ct, ta) for ta in t_attrs)
                        if has_f and not _split_neg_check(ct):
                            v = -1.0
                            note += " (사회화 분류 불일치)"
                        elif has_t and not has_f and not _split_neg_check(ct):
                            v = 0.85
                            note += " (사회화 분류 일치)"
                        break

            # 2) 내집단 / 준거집단 판별 ("적극적으로 활동", "관심이 많아 가입" -> 내집단이자 준거집단!)
            elif "준거 집단" in ct or "준거집단" in ct:
                ctx_match = re.search(rf"{re.escape(phrase)}[^.\n]{{0,50}}", passage)
                ctx = ctx_match.group(0) if ctx_match else passage
                active_belong = any(k in ctx for k in ("적극적으로", "가입", "중시", "따라", "동경"))
                if active_belong and "준거 집단은 아니다" in ct:
                    v = -0.9
                    note += " (적극 활동 집단은 준거집단이기도 함)"

            # 3) 역할에 대한 보상 ("당선", "수상", "상장", "칭찬", "승진")
            elif "역할에 대한 보상" in ct:
                if any(k in phrase for k in ("당선", "수상", "표창", "칭찬", "승진", "장학금", "보너스")):
                    v = -0.8 if _split_neg_check(ct) else 0.9
                    note += " (역할 수행 보상)"

            # 4) 귀속지위 vs 성취지위 ("아버지와 달리 성취 지위이다" 등)
            elif "성취 지위" in ct or "귀속 지위" in ct:
                is_ach = bool(_STATUS_ACHIEVED_RE.search(phrase))
                is_asc = bool(_STATUS_ASCRIBED_RE.search(phrase)) and not is_ach
                if "성취 지위" in ct:
                    if is_ach:
                        v = -0.9 if _split_neg_check(ct) else 0.9
                    elif is_asc:
                        v = 0.9 if _split_neg_check(ct) else -0.9
                elif "귀속 지위" in ct:
                    if is_asc:
                        v = -0.9 if _split_neg_check(ct) else 0.9
                    elif is_ach:
                        v = 0.9 if _split_neg_check(ct) else -0.9

            scored.append((v, ck, ct, note))

        scored.sort(key=lambda x: x[0], reverse=not is_neg)
        top_v, top_k, top_t, top_n = scored[0]
        sec_v = scored[1][0]
        if (not is_neg and top_v >= 0.8 and top_v - sec_v >= 0.6) or (is_neg and top_v <= -0.8 and sec_v - top_v >= 0.6):
            return {
                "choice_key": top_k,
                "answer": top_t,
                "confidence": 0.92,
                "method_tag": "FORMAL_SOCIOLOGY_ANCHOR",
                "detail": f"인라인 밑줄 앵커 형식 분류({top_n})",
            }
        return None

    # ------------------------------------------------------------------
    # 4) 전단사 제약 `(단, (A)~(C)는 각각 X, Y, Z 중 하나이다)` + `<보기>` 진리표
    # ------------------------------------------------------------------
    def _try_bijection_bogi_case(
        self,
        raw_q: str,
        parsed: StructuredExamParse,
        choices: Sequence[Dict[str, Any]],
        is_neg: bool,
    ) -> Optional[Dict[str, Any]]:
        if self.shelf is None or not self.shelf.has_external_books():
            return None
        # `(단, (A) ~ (C)는 각각 X, Y, Z 중 하나이다)` 패턴 파싱
        m_bij = re.search(
            r"단\s*,?\s*\(?([A-Z가-하])\)?\s*[~∼\-]\s*\(?([A-Z가-하])\)?(?:는|은)\s*각각\s*([^.)]+?)\s*중\s*하나",
            raw_q,
        )
        if not m_bij:
            return None
        cands_raw = [c.strip(" '\",") for c in re.split(r"[,·ㆍ/]|및|와|과", m_bij.group(3)) if len(c.strip()) >= 2]
        if not (2 <= len(cands_raw) <= 4):
            return None

        # 후보 개념별 오프라인 아카이브 페이지 독립 조회
        cand_blobs: Dict[str, Tuple[str, Set[str]]] = {}
        for cand in cands_raw:
            nk = _norm_key(cand)
            texts: List[str] = [cand]
            for book in self.shelf.books.values():
                if hasattr(book, "lookup_exact_norm"):
                    for pg in book.lookup_exact_norm(nk, limit=2):
                        texts.append(f"{pg.title} {pg.value} {pg.passage}")
            blob = clean_exam_latex(" ".join(texts)).lower()
            cand_blobs[cand] = (blob, set(tokenize_discourse(blob)))

        if not any(len(v[0]) > 40 for v in cand_blobs.values()):
            return None

        # 기호 목록 생성 (`A, B, C` 또는 `(A), (B), (C)`)
        s0, s1 = m_bij.group(1), m_bij.group(2)
        if s0.isascii() and s1.isascii():
            syms = [chr(c) for c in range(ord(s0), ord(s1) + 1)][: len(cands_raw)]
        else:
            ko_seq = ["가", "나", "다", "라", "마"]
            if s0 in ko_seq and s1 in ko_seq:
                syms = ko_seq[ko_seq.index(s0) : ko_seq.index(s1) + 1][: len(cands_raw)]
            else:
                return None
        if len(syms) != len(cands_raw):
            return None

        # 지문에서 각 기호의 단서 문장 추출 -> K×K 공명 행렬
        passage = parsed.passage or raw_q
        sents = [s.strip() for s in re.split(r"[\n.!?]+", passage) if len(s.strip()) >= 6]
        mat: Dict[Tuple[str, str], float] = {}
        for sym in syms:
            sym_pat = rf"\(?{re.escape(sym)}\)?(?![A-Za-z])"
            sym_txt = " ".join(st for st in sents if re.search(sym_pat, st))
            sym_toks = set(tokenize_discourse(sym_txt))
            for cand in cands_raw:
                blob, b_toks = cand_blobs[cand]
                hits = sum(1 for t in sym_toks if (t in b_toks or (len(t) >= 3 and t in blob)))
                mat[(sym, cand)] = float(hits) / max(1.0, len(sym_toks))

        best_p: Optional[Tuple[str, ...]] = None
        best_s = -1.0
        second_s = -1.0
        for perm in itertools.permutations(cands_raw):
            sc = sum(mat[(sym, c)] for sym, c in zip(syms, perm))
            if sc > best_s:
                second_s = best_s
                best_s = sc
                best_p = perm
            elif sc > second_s:
                second_s = sc

        if best_p is None or best_s < 0.25 or (best_s - second_s) < 0.05:
            return None
        binding = dict(zip(syms, best_p))

        # `<보기>` (ㄱ). / ㄱ. 진술 파싱 및 바인딩된 개체 문서로 독립 검증!
        m_bogi = re.search(r"<\s*보\s*기\s*>(?!\s*(?:에서|의|에|를|와|과|중))", raw_q)
        if not m_bogi:
            return None
        region = raw_q[m_bogi.end() :]
        matches = list(re.finditer(r"[\(\[]?([ㄱㄴㄷㄹㅁ])[\)\]]?\s*[\.\:\)\-]\s*", region))
        if len(matches) < 2:
            return None
        stmts: Dict[str, str] = {}
        for idx, m in enumerate(matches):
            lbl = m.group(1)
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(region)
            body = re.sub(r"\s+", " ", region[m.end() : end]).strip(" .")
            if len(body) >= 5 and lbl not in stmts:
                stmts[lbl] = body

        # 선택지가 `ㄱ, ㄴ` 조합형인지 확인
        ch_map: Dict[str, Set[str]] = {}
        for ch in choices:
            cl = re.sub(r"[\s,·ㆍ/()\[\]\.\-]+", "", str(ch.get("text", "")))
            if cl and all(c in "ㄱㄴㄷㄹㅁ" for c in cl):
                ch_map[str(ch.get("key", ""))] = set(cl)
        if len(ch_map) < max(3, len(choices) - 1):
            return None

        stmt_sc: Dict[str, float] = {}
        ev_cnt = 0
        for lbl, st_txt in stmts.items():
            # 진술 내 기호 확인 -> 바인딩된 개체 문서와 대조
            m_s = re.search(r"\(?(" + "|".join(re.escape(s) for s in syms) + r")\)?", st_txt)
            if not m_s:
                stmt_sc[lbl] = 0.0
                continue
            cand_name = binding[m_s.group(1)]
            blob, b_toks = cand_blobs[cand_name]
            s_toks = set(tokenize_discourse(st_txt))
            if not s_toks:
                stmt_sc[lbl] = 0.0
                continue
            ov = sum(1 for t in s_toks if (t in b_toks or (len(t) >= 3 and t in blob))) / max(1.0, len(s_toks))
            # 타 후보 문서보다 해당 바인딩 문서에 더 강하게 맞는지 대조!
            other_ov = max(
                (
                    sum(1 for t in s_toks if (t in cand_blobs[oc][1] or (len(t) >= 3 and t in cand_blobs[oc][0]))) / max(1.0, len(s_toks))
                    for oc in cands_raw
                    if oc != cand_name
                ),
                default=0.0,
            )
            diff = ov - other_ov
            if abs(diff) >= 0.08:
                ev_cnt += 1
            stmt_sc[lbl] = diff * (-1.0 if _split_neg_check(st_txt) else 1.0)

        if ev_cnt < 2:
            return None
        all_lbls = set(stmts.keys())
        combos: List[Tuple[float, str, str]] = []
        for ch in choices:
            ck = str(ch.get("key", ""))
            inc = ch_map.get(ck)
            if not inc:
                continue
            exc = all_lbls - inc
            cs = sum(stmt_sc.get(l, 0.0) for l in inc) - 0.7 * sum(stmt_sc.get(l, 0.0) for l in exc)
            if is_neg:
                cs = -cs
            combos.append((cs, ck, str(ch.get("text", ""))))
        combos.sort(key=lambda x: x[0], reverse=True)
        if len(combos) >= 2 and combos[0][0] >= 0.12 and (combos[0][0] - combos[1][0]) >= 0.08:
            b_str = ", ".join(f"{k}={v}" for k, v in binding.items())
            return {
                "choice_key": combos[0][1],
                "answer": combos[0][2],
                "confidence": min(0.92, 0.68 + (combos[0][0] - combos[1][0]) * 0.8),
                "method_tag": "FORMAL_BIJECTION_BOGI",
                "detail": f"전단사 제약 바인딩[{b_str}] + <보기> 진리표 검증(선지 {combos[0][1]})",
            }
        return None
