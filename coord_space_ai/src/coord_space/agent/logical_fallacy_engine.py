r"""Step 13 (Phase 7): 다중 논리(연역·귀납·가추) + 10대 논리 오류(순환 논리 포함) 감별 및 소크라테스 대처 프로토콜 엔진.

아키텍처 원칙 (`0% Attention · 0% Softmax · 0-BP 런타임 · 0% 외부 LLM · D139_clean`):
  1. **유니터리 시간 반전 가추(Abduction)**: `Wave-JEPA v10.0`의 정확 역변환 `U_deduct†`으로 관측 결과 파동에서
     최선의 원인 가설 후보를 역추적한다.
  2. **표본 캡·반례 검수 귀납(Induction)**: `induce_rule_wave`로 다수 관측의 Born 에너지 중첩 규칙을 추출하되,
     표본 수 `K/(K+3)` 상한과 `180° ANC` 반례 검사로 성급한 일반화를 자동 차단한다.
  3. **10대 보편 논리 오류 탐지 + 소크라테스 대처법**:
     - `CIRCULAR_REASONING` (순환 논리 / 선결문제 요구 — 주장↔근거 자기공명 > 0.84 & 외부 독립 소켓 0)
     - `AFFIRMING_CONSEQUENT` (후건 긍정의 오류 / 역·이 혼동)
     - `CORRELATION_AS_CAUSATION` (상관↔인과 혼동 / 전후 즉 인과)
     - `HASTY_GENERALIZATION` (성급한 일반화)
     - `FALSE_DICHOTOMY` (거짓 이분법 / 흑백 논리)
     - `STRAW_MAN` (허수아비 때리기)
     - `AD_HOMINEM` (인신공격의 오류 — Tier-1 스토아·유교·현대 윤리 앵커 직결)
     - `SLIPPERY_SLOPE` (미끄러운 비탈길)
     - `APPEAL_TO_IGNORANCE` (무지에 호소하는 오류 — 정직 기권 공리와 정면 충돌)
     - `EXCEPTION_OMISSION_OR_SCOPE_SHIFT` (예외·단서 조건 누락 / 범주 비약)
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..compute_backend import get_compute_backend


@dataclass
class FallacyFinding:
    fallacy_id: str
    name_ko: str
    name_en: str
    severity: str
    wave_score: float
    evidence_ko: str
    rebuttal_ko: str
    socratic_counter_question_ko: str
    counter_action: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LogicalAuditReport:
    input_text: str
    detected_logic_modes: List[str] = field(default_factory=list)
    fallacies: List[FallacyFinding] = field(default_factory=list)
    is_logically_sound: bool = True
    circular_self_resonance: float = 0.0
    recommended_response_ko: str = ""
    d139_clean: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_text": self.input_text[:300],
            "detected_logic_modes": list(self.detected_logic_modes),
            "fallacies": [f.to_dict() for f in self.fallacies],
            "fallacy_ids": [f.fallacy_id for f in self.fallacies],
            "fallacy_count": len(self.fallacies),
            "is_logically_sound": bool(self.is_logically_sound),
            "circular_self_resonance": round(float(self.circular_self_resonance), 4),
            "recommended_response_ko": self.recommended_response_ko,
            "d139_clean": bool(self.d139_clean),
        }


# 10대 논리 오류 정본 지식 & 소크라테스 대처 사전 (`0-BP` 학습 및 런타임 대처 공통 원천)
CANONICAL_FALLACY_PROTOCOLS: Tuple[Dict[str, str], ...] = (
    {
        "id": "CIRCULAR_REASONING",
        "name_ko": "순환 논리 (선결문제 요구)",
        "name_en": "Circular Reasoning (Begging the Question)",
        "rebuttal_ko": "결론으로 증명해야 할 명제를 근거로 그대로 재사용하여 독립적 증거가 0건인 자가 공명 루프입니다.",
        "counter_q": "주장 자체를 되풀이하지 않고, 그 주장을 뒷받침할 수 있는 외부의 독립적 사실이나 검증 근거를 제시해 주실 수 있나요?",
        "action": "REQUEST_INDEPENDENT_EVIDENCE",
    },
    {
        "id": "AFFIRMING_CONSEQUENT",
        "name_ko": "후건 긍정의 오류 (역·이 혼동)",
        "name_en": "Affirming the Consequent",
        "rebuttal_ko": "'P이면 Q이다'에서 결과 Q가 참이라고 해서 반드시 원인 P가 참인 것은 아닙니다(다른 원인 P' 존재 가능).",
        "counter_q": "그 결과가 나타날 수 있는 다른 대안 원인은 모두 배제되었나요? 역(Q→P)이 필연적으로 성립한다는 근거가 있나요?",
        "action": "APPLY_ABDUCTION_HYPOTHESIS",
    },
    {
        "id": "CORRELATION_AS_CAUSATION",
        "name_ko": "상관관계와 인과관계 혼동 (전후 즉 인과)",
        "name_en": "Correlation vs. Causation (Post Hoc)",
        "rebuttal_ko": "두 사건이 함께 나타나거나 시간상 먼저 일어났다는 사실만으로는 직접적 인과관계를 단정할 수 없습니다.",
        "counter_q": "두 현상에 동시에 영향을 미치는 제3의 교란 변수나 우연의 일치는 통제되었나요?",
        "action": "CHECK_CONFOUNDER_CONTROL",
    },
    {
        "id": "HASTY_GENERALIZATION",
        "name_ko": "성급한 일반화",
        "name_en": "Hasty Generalization",
        "rebuttal_ko": "극소수의 개별 사례만으로 전체 집합('모든/항상/전부')에 대한 보편 법칙을 단정했습니다.",
        "counter_q": "관측된 표본이 전체를 대표할 만큼 충분한가요? 반대 사례(예외)가 존재할 가능성을 점검해 보셨나요?",
        "action": "CAP_INDUCTIVE_CONFIDENCE",
    },
    {
        "id": "FALSE_DICHOTOMY",
        "name_ko": "거짓 이분법 (흑백 논리)",
        "name_en": "False Dichotomy",
        "rebuttal_ko": "실제로는 중간 지대나 제3의 대안이 존재함에도 두 극단 중 하나만 강요하고 있습니다.",
        "counter_q": "제시하신 두 극단 외에 중간 절충안이나 제3의 선택지는 정말 존재하지 않나요?",
        "action": "EXPAND_ALTERNATIVE_SPACE",
    },
    {
        "id": "STRAW_MAN",
        "name_ko": "허수아비 때리기",
        "name_en": "Straw Man Fallacy",
        "rebuttal_ko": "상대의 실제 주장을 극단적으로 왜곡·축소한 뒤 그 허수아비를 공격하여 반박한 것처럼 보이게 했습니다.",
        "counter_q": "상대가 실제로 말한 원래 주장의 정확한 조건과 범위를 그대로 인용해도 같은 반박이 성립하나요?",
        "action": "RESTORE_ORIGINAL_ANCHOR",
    },
    {
        "id": "AD_HOMINEM",
        "name_ko": "인신공격의 오류",
        "name_en": "Ad Hominem",
        "rebuttal_ko": "명제의 참·거짓과 근거를 검토하는 대신 화자의 인격·자격·동기를 공격하여 논점을 흐렸습니다.",
        "counter_q": "화자에 대한 개인적 평가를 내려놓고, 주장 내용과 사실 근거 자체만 검증하면 어떤 결론이 나오나요?",
        "action": "QUARANTINE_FALLACY",
    },
    {
        "id": "SLIPPERY_SLOPE",
        "name_ko": "미끄러운 비탈길의 오류",
        "name_en": "Slippery Slope",
        "rebuttal_ko": "중간 인과 단계의 개연성 증명 없이 작은 첫 사건이 필연적으로 극단적 파국으로 이어진다고 비약했습니다.",
        "counter_q": "첫 단계에서 최종 파국으로 넘어가는 각 중간 고리가 필연적으로 연쇄된다는 실증 근거가 있나요?",
        "action": "AUDIT_INTERMEDIATE_HOPS",
    },
    {
        "id": "APPEAL_TO_IGNORANCE",
        "name_ko": "무지에 호소하는 오류",
        "name_en": "Appeal to Ignorance",
        "rebuttal_ko": "반증되지 않았다는 이유만으로 참이라 단정하거나, 아직 증명되지 않았다는 이유만으로 거짓이라 단정했습니다.",
        "counter_q": "근거가 아직 없다는 것은 '미확인(정직 기권)'을 뜻할 뿐, 참이나 거짓의 적극적 증명이 되지 않지 않을까요?",
        "action": "ENFORCE_HONEST_ABSTAIN",
    },
    {
        "id": "EXCEPTION_OMISSION_OR_SCOPE_SHIFT",
        "name_ko": "예외·조건 누락 (범주 비약)",
        "name_en": "Exception Omission / Scope Shift",
        "rebuttal_ko": "전제에 명시된 단서('단/예외/일부')를 결론에서 임의로 삭제하거나 범주를 과도하게 확장했습니다.",
        "counter_q": "전제에 포함된 예외 조건이나 적용 범위 제한을 결론에도 그대로 유지하고 계신가요?",
        "action": "RESTORE_EXCEPTION_BOUNDARY",
    },
)

_FALLACY_MAP: Dict[str, Dict[str, str]] = {item["id"]: item for item in CANONICAL_FALLACY_PROTOCOLS}

_BECAUSE_SPLIT_RE = re.compile(
    r"(?:왜냐하면|때문이(?:다|므로)|때문에|because\s+|since\s+|for\s+the\s+reason\s+that\s+)",
    flags=re.I,
)
_THEREFORE_SPLIT_RE = re.compile(
    r"(?:따라서|그러므로|결국|그러니|고로|therefore|thus|hence|so\s+that\s+means|must\s+be)",
    flags=re.I,
)
_KO_CORE_1CHAR = frozenset({"비", "눈", "불", "물", "땅", "빛", "열", "힘", "법", "죄", "밤", "낮", "숲", "산", "강", "달", "해"})


def _norm_tokens(s: str) -> List[str]:
    stop = {
        "왜냐하면", "때문에", "때문이다", "따라서", "그러므로", "그래서", "즉", "바로", "그것은", "이것은",
        "이다", "한다", "된다", "있다", "없다", "그리고", "또한", "그러나", "하지만", "것이", "것은", "것이다",
        "반드시", "지금", "매우", "정말", "항상", "모든", "어떤",
        "because", "since", "therefore", "thus", "hence", "that", "this", "is", "are", "was", "were", "the", "a", "an", "it", "be",
    }
    raw = re.findall(r"[가-힣]+|[A-Za-z]{3,}", str(s or "").lower())
    out: List[str] = []
    for tk in raw:
        if ord(tk[0]) >= 0xAC00:
            t = re.sub(
                r"(이기|이란|이라|은|는|이|가|을|를|의|에|로|으로|와|과|도|만|이다|하다|한다|된다|는다|었다|았다|왔다|졌다|다|은|어|아|기)$",
                "",
                tk,
            )
            if not t:
                t = tk[0]
            if (len(t) >= 2 or t in _KO_CORE_1CHAR or len(tk) >= 2 and tk[0] in _KO_CORE_1CHAR) and t not in stop and tk not in stop:
                out.append(t)
        else:
            if len(tk) >= 3 and tk not in stop:
                out.append(tk)
    return out


def _char_bigrams(s: str) -> set[str]:
    clean = re.sub(r"[^가-힣a-z0-9]", "", str(s or "").lower())
    if len(clean) < 2:
        return {clean} if clean else set()
    return {clean[i : i + 2] for i in range(len(clean) - 1)}


class LogicalFallacyAndReasoningEngine:
    """다미 4판 범용 다중 논리(연역·귀납·가추) + 10대 논리 오류 감별 및 소크라테스 대처 엔진."""

    def __init__(self, wave_jepa: Optional[Any] = None) -> None:
        self.wave_jepa = wave_jepa
        self.total_audits: int = 0
        self.total_fallacies_caught: int = 0

    def attach_wave_jepa(self, wave_jepa: Optional[Any]) -> None:
        self.wave_jepa = wave_jepa

    def _wave_sim(self, text_a: str, text_b: str) -> float:
        jepa = self.wave_jepa
        if jepa is not None and getattr(jepa, "frozen", False) and getattr(jepa, "train_steps", 0) > 0:
            ws = jepa.encode_texts_batch([text_a, text_b])
            return float(np.real(np.vdot(ws[0], ws[1])))
        ta, tb = set(_norm_tokens(text_a)), set(_norm_tokens(text_b))
        if not ta or not tb:
            return 0.0
        return float(len(ta & tb)) / float(max(1, min(len(ta), len(tb))))

    def _make_finding(self, fid: str, score: float, evidence_ko: str, severity: str = "HIGH") -> FallacyFinding:
        spec = _FALLACY_MAP[fid]
        return FallacyFinding(
            fallacy_id=fid,
            name_ko=spec["name_ko"],
            name_en=spec["name_en"],
            severity=severity,
            wave_score=round(float(score), 4),
            evidence_ko=evidence_ko,
            rebuttal_ko=spec["rebuttal_ko"],
            socratic_counter_question_ko=spec["counter_q"],
            counter_action=spec["action"],
        )

    def audit_argument(
        self,
        text: str,
        *,
        reference_anchor: Optional[str] = None,
        evidence_sockets: int = 0,
    ) -> LogicalAuditReport:
        """임의 문장·논증에서 논리 유형(연역·귀납·가추)과 10대 논리 오류를 파동+구조 이중 검증으로 탐지한다 (`D139_clean`)."""
        self.total_audits += 1
        raw = str(text or "").strip()
        low = raw.lower()
        modes: List[str] = []
        findings: List[FallacyFinding] = []
        seen_ids: set[str] = set()
        circ_sim = 0.0

        def _add(fid: str, score: float, ev: str, sev: str = "HIGH") -> None:
            if fid not in seen_ids:
                seen_ids.add(fid)
                findings.append(self._make_finding(fid, score, ev, sev))

        # 논리 모드 추정
        if any(m in low for m in ("모든", "항상", "이면", "따라서", "그러므로", "all ", "every ", "if ", "therefore")):
            modes.append("DEDUCTION")
        if any(m in low for m in ("사례", "관측", "경험상", "번 보았", "몇 명", "경향", "observed", "instances", "examples", "sample")):
            modes.append("INDUCTION")
        if any(m in low for m in ("원인", "추정", "가설", "가장 그럴듯", "설명", "likely cause", "best explanation", "hypothesis")):
            modes.append("ABDUCTION")
        if not modes:
            modes.append("GENERAL_PROPOSITION")

        # 1) CIRCULAR_REASONING (순환 논리: 단일 전제↔결론이 대칭 동일 파동 + 독립 증거 0; 2전제 삼단논법은 제외!)
        parts_b = [p.strip() for p in _BECAUSE_SPLIT_RE.split(raw, maxsplit=1) if len(p.strip()) >= 4]
        parts_t = [p.strip() for p in _THEREFORE_SPLIT_RE.split(raw, maxsplit=1) if len(p.strip()) >= 4]
        pair_cand: Optional[Tuple[str, str]] = None
        if len(parts_b) >= 2:
            # 뒷부분 끝의 '때문이다/때문에' 꼬리표 제거
            p_tail = re.sub(r"(?:때문이(?:다|므로)|때문에)[.\s]*$", "", parts_b[1]).strip()
            if len(p_tail) >= 4:
                pair_cand = (parts_b[0], p_tail)
        elif len(parts_t) >= 2:
            # 2개 이상 독립 전제 문장(삼단논법 P1. P2. -> C)은 순환 논리가 아님!
            prem_sents = [s.strip() for s in re.split(r"[.!?。]+", parts_t[0]) if len(s.strip()) >= 4]
            if len(prem_sents) <= 1:
                pair_cand = (parts_t[0], parts_t[1])
        if pair_cand is not None:
            a_txt, b_txt = pair_cand
            ta, tb = set(_norm_tokens(a_txt)), set(_norm_tokens(b_txt))
            jaccard = (len(ta & tb) / max(1, len(ta | tb))) if (ta and tb) else 0.0
            ba, bb = _char_bigrams(a_txt), _char_bigrams(b_txt)
            bg_jac = (len(ba & bb) / max(1, len(ba | bb))) if (ba and bb) else 0.0
            w_sim = self._wave_sim(a_txt, b_txt)
            circ_sim = max(w_sim, jaccard, bg_jac)
            # 대칭 자가 공명(삼단논법 비대칭 부분집합과 명확히 구별!) + 독립 증거 소켓 0 -> 순환 논리!
            if evidence_sockets == 0 and (
                (w_sim >= 0.78 and max(jaccard, bg_jac) >= 0.42)
                or jaccard >= 0.62
                or bg_jac >= 0.55
            ):
                _add(
                    "CIRCULAR_REASONING",
                    circ_sim,
                    f"주장↔근거 파동 공명={w_sim:+.3f}, 대칭 어휘/음절 일치={max(jaccard, bg_jac)*100:.0f}%, 외부 독립 근거 소켓=0건",
                )

        # 2) AFFIRMING_CONSEQUENT (후건 긍정의 오류: "P이면 Q ... Q ... 따라서 P")
        m_cond_ko = re.search(r"([가-힣A-Za-z0-9 ]{2,24}?)(?:이?면|하면|오면)\s*([가-힣A-Za-z0-9 ]{2,24}?)(?:다|는다|된다|젖는다|오른다|내린다)[.,\s]+(.+)", raw)
        m_cond_en = re.search(r"if\s+([^,.;]{3,40}),?\s*(?:then\s+)?([^.;]{3,40})[.;]\s*(.+)", low)
        if m_cond_ko:
            p_c, q_c, rest = m_cond_ko.group(1), m_cond_ko.group(2), m_cond_ko.group(3)
            p_toks, q_toks = set(_norm_tokens(p_c)), set(_norm_tokens(q_c))
            r_split = _THEREFORE_SPLIT_RE.split(rest)
            if len(r_split) >= 2:
                mid_t, end_t = set(_norm_tokens(r_split[0])), set(_norm_tokens(r_split[-1]))
                q_hit_mid = bool(q_toks and (mid_t & q_toks or any(qt in r_split[0] for qt in q_toks)))
                p_hit_end = bool(p_toks and (end_t & p_toks or any(pt in r_split[-1] for pt in p_toks)))
                p_hit_mid = bool(p_toks and (mid_t & p_toks))
                if q_hit_mid and p_hit_end and not p_hit_mid:
                    neg_mid = any(n in r_split[0] for n in ("않", "아니", "못", "없"))
                    if not neg_mid:
                        _add(
                            "AFFIRMING_CONSEQUENT",
                            0.88,
                            f"조건문({p_c.strip()} → {q_c.strip()})에서 후건({q_c.strip()})만 확인하고 전건({p_c.strip()})을 필연 단정",
                        )
        elif m_cond_en:
            p_c, q_c, rest = m_cond_en.group(1), m_cond_en.group(2), m_cond_en.group(3)
            p_toks, q_toks = set(_norm_tokens(p_c)), set(_norm_tokens(q_c))
            r_split = _THEREFORE_SPLIT_RE.split(rest)
            if len(r_split) >= 2:
                mid_t, end_t = set(_norm_tokens(r_split[0])), set(_norm_tokens(r_split[-1]))
                if (q_toks and (mid_t & q_toks)) and (p_toks and (end_t & p_toks)) and not (mid_t & p_toks):
                    if "not " not in r_split[0] and "n't" not in r_split[0]:
                        _add(
                            "AFFIRMING_CONSEQUENT",
                            0.88,
                            f"Conditional ({p_c.strip()} -> {q_c.strip()}) affirmed consequent before inferring antecedent",
                        )

        # 3) CORRELATION_AS_CAUSATION (상관↔인과 / 전후 즉 인과)
        if (
            any(m in low for m in ("함께 증가", "같이 늘", "동시에 늘", "직후에", "다음 날", "후에 발생", "correlated with", "rose together", "right after", "happened after"))
            and any(c in low for c in ("원인이다", "때문이다", "유발했다", "초래했다", "caused", "causes", "proves it caused"))
            and not any(ctrl in low for ctrl in ("통제", "대조군", "실험으로 입증", "controlled", "randomized"))
        ):
            _add("CORRELATION_AS_CAUSATION", 0.85, "시간 선후 또는 동반 상관만으로 교란 변수 통제 없이 직접 인과를 단정")

        # 4) HASTY_GENERALIZATION (성급한 일반화)
        has_small_sample = bool(
            re.search(r"(한\s*번|두\s*번|한\s*명|두\s*명|몇\s*명|우연히|오늘\s*만난|once|twice|one person|two people|a few)", low)
        )
        has_universal = bool(
            re.search(r"(모든|전부|항상|다\s*그렇|예외\s*없이|100%|all\s+|every\s+|always\s+|never\s+)", low)
        )
        if has_small_sample and has_universal:
            _add("HASTY_GENERALIZATION", 0.87, "극소수 표본(1~2건)에서 전칭 양화사('모든/항상/all/always')로 일반화 비약")

        # 5) FALSE_DICHOTOMY (거짓 이분법)
        if re.search(
            r"(아니면\s+.{1,24}뿐|둘\s*중\s*하나뿐|찬성하지\s*않으면\s*반대|내\s*편이\s*아니면\s*적|either\s+.{2,30}\s+or\s+.{2,30}\s+(?:only|nothing)|with us or against us)",
            low,
        ):
            _add("FALSE_DICHOTOMY", 0.86, "중간 지대·제3의 대안을 배제하는 강제 이분법 구문 검출")

        # 6) AD_HOMINEM (인신공격)
        if re.search(
            r"(바보|멍청|무식|사기꾼|위선자|전과자|어린애|나이\s*어리|초보라서|성격이\s*나빠서|idiot|stupid|hypocrite|liar|too young|incompetent)",
            low,
        ) and re.search(r"(틀렸|거짓|믿을\s*수\s*없|가치가\s*없|무시|wrong|false|invalid|untrustworthy)", low):
            _add("AD_HOMINEM", 0.89, "명제 근거 검증 대신 화자의 인격·자격을 공격하여 주장을 기각")

        # 7) SLIPPERY_SLOPE (미끄러운 비탈길)
        if (
            re.search(r"(한\s*번\s*허용|조금만\s*풀|작은\s*양보|if we allow|once we permit|give an inch)", low)
            and re.search(r"(결국\s*완전히|파국|붕괴|멸망|파멸|collapse|total chaos|destroy everything|inevitably ruin)", low)
        ):
            _add("SLIPPERY_SLOPE", 0.83, "중간 인과 단계 검증 없이 단일 조치에서 극단적 파국으로 비약")

        # 8) APPEAL_TO_IGNORANCE (무지에 호소)
        if re.search(
            r"(?:(?:반증|증명|입증|밝혀).{0,18}(?:못|안|없|않).{0,26}(?:참|사실|진짜|존재|거짓|틀렸|없다)|no one has disproved.{0,24}(?:true|exists)|cannot prove.{0,24}(?:false|wrong))",
            low,
        ):
            _add("APPEAL_TO_IGNORANCE", 0.90, "증거 부재를 참/거짓의 증명으로 치환(다미 정직 기권 공리 위배)")

        # 9) STRAW_MAN (허수아비 때리기 — 원 앵커와 극단적 왜곡 대조 또는 명시적 왜곡 구문)
        if reference_anchor:
            ref_sim = self._wave_sim(reference_anchor, raw)
            if (
                any(m in low for m in ("결국", "그러니까", "즉 네 말은", "so you are saying", "you basically want"))
                and any(ext in low for ext in ("전부 없애", "다 파괴", "완전히 금지", "모든 걸 포기", "destroy all", "ban everything", "hate all"))
                and ref_sim < 0.55
            ):
                _add("STRAW_MAN", 1.0 - max(0.0, ref_sim), f"원 주장 앵커 대비 공명 급락({ref_sim:+.3f}) + 극단 왜곡 재진술 검출")
        elif re.search(r"(그러니까\s*네\s*말은|결국\s*다\s*없애자는|so you are saying we should (?:ban|destroy) everything)", low):
            _add("STRAW_MAN", 0.80, "상대 주장을 극단적 형태로 왜곡해 반박하는 허수아비 구문 검출", sev="MEDIUM")

        # 10) EXCEPTION_OMISSION_OR_SCOPE_SHIFT (예외·조건 누락 — '예외 없이'는 전칭 단정이므로 예외 보존 아님!)
        def _preserves_exception(txt_low: str) -> bool:
            stripped = re.sub(r"예외\s*없이|without\s+exception", "", txt_low)
            return any(ex in stripped for ex in ("단,", "예외", "일부", "제외", "except", "unless", "only when"))

        if reference_anchor and _preserves_exception(reference_anchor.lower()):
            if has_universal and (not _preserves_exception(low)):
                _add("EXCEPTION_OMISSION_OR_SCOPE_SHIFT", 0.84, "원 전제의 예외·제한 단서를 제거하고 전칭 결론으로 범주 확장")

        is_sound = len(findings) == 0
        if findings:
            self.total_fallacies_caught += len(findings)
            top = findings[0]
            rec_ko = (
                f"⚠️ [{top.name_ko}] 논리 오류가 탐지되었습니다 ({top.evidence_ko}).\n"
                f"• 구조 진단: {top.rebuttal_ko}\n"
                f"• 소크라테스 대처 질문: “{top.socratic_counter_question_ko}”"
            )
        else:
            rec_ko = "구조적 10대 논리 오류는 발견되지 않았습니다. 독립 근거와 반례 검증을 계속 유지합니다."

        return LogicalAuditReport(
            input_text=raw,
            detected_logic_modes=modes,
            fallacies=findings,
            is_logically_sound=is_sound,
            circular_self_resonance=circ_sim,
            recommended_response_ko=rec_ko,
            d139_clean=True,
        )

    def abduce_best_cause(
        self,
        *,
        effect_text: str,
        candidate_causes: Sequence[str],
        context_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """가추 논리(Abduction): `Wave-JEPA v10.0` 정확 유니터리 역변환 `U_deduct†`으로 결과→최선의 원인 가설을 랭킹한다."""
        cands = [str(c).strip() for c in candidate_causes if str(c).strip()]
        if not cands:
            return {"ok": False, "reason": "no_candidates", "ranked": []}
        jepa = self.wave_jepa
        if jepa is None or not getattr(jepa, "frozen", False) or getattr(jepa, "train_steps", 0) <= 0:
            ranked = [{"cause": c, "abductive_score": round(self._wave_sim(effect_text, c), 4)} for c in cands]
            ranked.sort(key=lambda x: x["abductive_score"], reverse=True)
            return {"ok": True, "used_unitary_inverse": False, "best_cause": ranked[0]["cause"], "ranked": ranked, "d139_clean": True}

        batch = [effect_text] + ([context_text] if context_text else []) + cands
        ws = jepa.encode_texts_batch(batch)
        s_eff = ws[0]
        s_ctx = ws[1] if context_text else None
        cand_mat = ws[2:] if context_text else ws[1:]
        s_cause_hat = jepa.abduce_cause_wave(s_eff, s_ctx)
        # 역추적 원인 파동 + 정방향 검증(원인⊗문맥 → 결과 일치도) 결합으로 가추 정확도 극대화!
        backend = get_compute_backend()
        r_rev = backend.complex_sonar_resonance(cand_mat, s_cause_hat)
        if s_ctx is not None:
            ctx_rep = np.repeat(s_ctx[None, :], cand_mat.shape[0], axis=0)
            s_fwd_eff = jepa.deduce_wave(cand_mat, ctx_rep)
        else:
            s_fwd_eff = jepa.deduce_wave(cand_mat, cand_mat)
        r_fwd = backend.complex_sonar_resonance(s_fwd_eff, s_eff)
        scores = 0.55 * r_rev + 0.45 * r_fwd
        order = np.argsort(-scores)
        ranked = [
            {
                "cause": cands[int(i)],
                "abductive_score": round(float(scores[int(i)]), 4),
                "unitary_rev_sim": round(float(r_rev[int(i)]), 4),
                "forward_verify_sim": round(float(r_fwd[int(i)]), 4),
            }
            for i in order
        ]
        return {
            "ok": True,
            "used_unitary_inverse": bool(getattr(jepa, "has_unitary_ops", False)),
            "best_cause": ranked[0]["cause"],
            "margin": round(float(ranked[0]["abductive_score"] - ranked[1]["abductive_score"]), 4) if len(ranked) >= 2 else 0.0,
            "ranked": ranked,
            "d139_clean": True,
        }

    def induce_from_observations(
        self,
        *,
        observations: Sequence[str],
        counterexamples: Optional[Sequence[str]] = None,
        proposed_rule: Optional[str] = None,
    ) -> Dict[str, Any]:
        """귀납 논리(Induction): 다수 관측의 Born 에너지 중첩 + 표본 수 캡 + `180° ANC` 반례 검수."""
        obs_list = [str(o).strip() for o in observations if str(o).strip()]
        cnt_list = [str(c).strip() for c in (counterexamples or []) if str(c).strip()]
        if not obs_list:
            return {"ok": False, "reason": "no_observations"}
        jepa = self.wave_jepa
        if jepa is None or not getattr(jepa, "frozen", False) or getattr(jepa, "train_steps", 0) <= 0:
            k = len(obs_list)
            return {
                "ok": True,
                "sample_count": k,
                "confidence": round(min(0.95, k / (k + 3.0)) * (0.2 if cnt_list else 0.7), 4),
                "hasty_generalization_risk": k < 3,
                "counterexample_detected": bool(cnt_list),
                "d139_clean": True,
            }

        all_txts = obs_list + cnt_list + ([proposed_rule] if proposed_rule else [])
        ws = jepa.encode_texts_batch(all_txts)
        obs_w = ws[: len(obs_list)]
        cnt_w = ws[len(obs_list) : len(obs_list) + len(cnt_list)] if cnt_list else None
        ind = jepa.induce_rule_wave(obs_w, counter_waves=cnt_w)
        prop_sim = float(np.real(np.vdot(ind["rule_wave"], ws[-1]))) if proposed_rule else None
        verdict = (
            "REJECTED_BY_COUNTEREXAMPLE"
            if ind["counterexample_detected"]
            else ("TENTATIVE_HASTY_RISK" if ind["hasty_generalization_risk"] else "INDUCTIVELY_SUPPORTED")
        )
        return {
            "ok": True,
            "sample_count": ind["sample_count"],
            "coherence": ind["coherence"],
            "confidence": ind["confidence"],
            "counterexample_detected": ind["counterexample_detected"],
            "counterexample_min_res": ind["counterexample_min_res"],
            "hasty_generalization_risk": ind["hasty_generalization_risk"],
            "proposed_rule_resonance": round(prop_sim, 4) if prop_sim is not None else None,
            "verdict": verdict,
            "d139_clean": True,
        }

    @staticmethod
    def teach_fallacy_protocols_0bp(runtime: Any) -> Dict[str, Any]:
        """10대 논리 오류와 소크라테스 대처 프로토콜을 다미의 `0-BP` 파동 기억(`절차_논리규범`)에 각인한다."""
        admitted = 0
        for item in CANONICAL_FALLACY_PROTOCOLS:
            res = runtime.observe(
                op="fact",
                scope="절차_논리규범",
                ent_a=f"논리오류::{item['name_ko']}",
                ent_b_or_loc=f"{item['rebuttal_ko']} 대처: {item['counter_q']}",
                source_side="external",
                relation="logic_counter_protocol",
                salience=1.15,
                trust_level="verified",
                provenance="CANONICAL_FALLACY_PROTOCOLS_V10",
            )
            if not res.get("quarantined", False):
                admitted += 1
        return {"total_protocols": len(CANONICAL_FALLACY_PROTOCOLS), "admitted_0bp": admitted}
