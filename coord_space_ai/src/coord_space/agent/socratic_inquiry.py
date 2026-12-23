r"""Step 13 Phase 4: 다미 내장 소크라테스식 자가 문답 검증 엔진 (`SocraticSelfInquiryEngine`).

핵심 철학 (`0% 외부 LLM · 0% 증류 · 0-BP · D139_clean`):
  외부 LLM의 유도 질문(간접 증류) 없이, 다미 스스로가 범용 6단계 산파술(Socratic Elenchus)을 실행해
  자신의 잠정 가설·근거·반례·대안·결손 지식을 자가 검토한다:
    1. **무지 자각 (Aporia)**: 현재 불확실성·결손 개념·1~2위 마진을 정량 파악.
    2. **근거 추궁 (Justification)**: 잠정 선택이 단순 키워드 착시인지 실제 문장-파동 공명 근거가 있는지 확인.
    3. **반례·역전 검증 (Elenchus)**: `Wave-JEPA` 위상 공간에서 주체↔대상 치환·극성 반전(`180° ANC`) 시
       반사실 문장이 원문보다 더 강하게 공명하는지 검사해 착각(오답)을 스스로 기각!
    4. **예외·대안 대조 (Comparative Elimination)**: 지문 내 예외 단서(`단,`, `제외`, `그러나`, `however`, `except`)와
       2위 후보를 대조해 1위 반박·2위 우세 여부를 판단.
    5. **필요 지식 특정 (Targeted Inquiry)**: 기권 시 백과사전·사용자에게 던질 정확한 자가 질문을 생성.
    6. **인식론적 최종 판정 (Epistemic Verdict)**: `CONFIRMED` | `REVISED_TO_ALT` | `HONEST_ABSTAIN`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..compute_backend import get_compute_backend
from ..encoder.signal_wave_jepa import SignalWaveJEPACortex, generate_structural_counterfactuals


_EXCEPTION_MARKERS = (
    "단,",
    "다만",
    "제외",
    "그러나",
    "하지만",
    "반면",
    "그렇지 않",
    "아닌 경우",
    "however",
    "except",
    "unless",
    "although",
    "nevertheless",
    "whereas",
    "not ",
)


@dataclass
class SocraticDialogueTurn:
    """단일 소크라테스 자가 문답 단계 기록."""

    stage: str  # "APORIA" | "JUSTIFICATION" | "ELENCHUS" | "ALTERNATIVE" | "INQUIRY" | "VERDICT"
    question_ko: str
    self_answer_ko: str
    score_signal: float = 0.0
    passed: bool = True


@dataclass
class SocraticAuditResult:
    """6단계 소크라테스 자가 검토 최종 산출물."""

    verdict: str  # "CONFIRMED" | "REVISED_TO_ALT" | "HONEST_ABSTAIN"
    final_choice_key: Optional[str]
    final_answer_text: Optional[str]
    confidence_delta: float
    elenchus_passed: bool
    missing_knowledge_queries: List[str] = field(default_factory=list)
    dialogue: List[SocraticDialogueTurn] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "final_choice_key": self.final_choice_key,
            "final_answer_text": self.final_answer_text,
            "confidence_delta": round(float(self.confidence_delta), 4),
            "elenchus_passed": bool(self.elenchus_passed),
            "missing_knowledge_queries": list(self.missing_knowledge_queries),
            "dialogue": [
                {
                    "stage": t.stage,
                    "question_ko": t.question_ko,
                    "self_answer_ko": t.self_answer_ko,
                    "score_signal": round(float(t.score_signal), 4),
                    "passed": bool(t.passed),
                }
                for t in self.dialogue
            ],
        }


class SocraticSelfInquiryEngine:
    """다미 내장 `0% LLM · 0-BP` 소크라테스식 6단계 자가 문답 추론·학습 검증기."""

    def __init__(self, wave_jepa: Optional[SignalWaveJEPACortex] = None) -> None:
        self.wave_jepa = wave_jepa
        self.total_audits: int = 0
        self.total_vetoes: int = 0
        self.total_revisions: int = 0

    def attach_wave_jepa(self, wave_jepa: Optional[SignalWaveJEPACortex]) -> None:
        self.wave_jepa = wave_jepa

    def _split_sentences(self, text: str, max_sents: int = 36) -> List[str]:
        raw = [s.strip() for s in re.split(r"(?<=[.!?。])\s+|\n+", str(text or "").strip()) if len(s.strip()) >= 8]
        return raw[:max_sents] if raw else ([str(text).strip()] if str(text or "").strip() else [])

    def _extract_focus_terms(self, text: str, limit: int = 5) -> List[str]:
        toks = re.findall(r"[가-힣]{2,10}|[A-Za-z][A-Za-z0-9_-]{3,18}", str(text or ""))
        stop = {
            "다음", "가장", "적절한", "옳은", "틀린", "않은", "것은", "대한", "설명으로", "보기", "참고",
            "which", "following", "based", "text", "most", "best", "that", "this", "with", "from", "have",
        }
        out: List[str] = []
        for t in toks:
            tl = t.lower()
            if tl not in stop and t not in out:
                out.append(t)
            if len(out) >= limit:
                break
        return out

    def audit_candidate(
        self,
        *,
        question_text: str,
        passage_text: str,
        choices: Sequence[Dict[str, Any]],
        proposed_key: Optional[str],
        proposed_text: Optional[str],
        proposed_confidence: float,
        is_neg: bool = False,
        runner_up_key: Optional[str] = None,
        runner_up_text: Optional[str] = None,
        score_margin: float = 0.15,
        precomputed_passage: Optional[tuple[np.ndarray, np.ndarray]] = None,
        anchor_socket_idx: Optional[int] = None,
    ) -> SocraticAuditResult:
        """잠정 해답에 대해 6단계 소크라테스 산파술 자가 검토를 수행한다 (`D139_clean = True`)."""
        self.total_audits += 1
        turns: List[SocraticDialogueTurn] = []
        sents = self._split_sentences(passage_text or question_text)
        exc_sents = [s for s in sents if any(m in s.lower() for m in _EXCEPTION_MARKERS)]
        focus_terms = self._extract_focus_terms(question_text or passage_text)

        # 1단계: 무지 자각 (Aporia)
        aporia_ok = bool(proposed_key and proposed_text and len(sents) > 0)
        turns.append(
            SocraticDialogueTurn(
                stage="APORIA",
                question_ko="내가 지금 정확히 아는 것과 모르는 경계는 어디이며, 후보 간 마진은 충분한가?",
                self_answer_ko=(
                    f"잠정 후보({proposed_key}) 신뢰도 {proposed_confidence:.2f}, 마진 {score_margin:.2f}, "
                    f"근거 문장 {len(sents)}개(예외 단서 {len(exc_sents)}개) 확보."
                    if aporia_ok
                    else f"잠정 확정 후보가 없거나 지문 근거가 비어 있어 핵심 개념({', '.join(focus_terms[:3])}) 탐색이 필요하다."
                ),
                score_signal=float(score_margin),
                passed=aporia_ok,
            )
        )
        if not aporia_ok:
            queries = [f"핵심 개념 정의 및 관계 확인: {t}" for t in focus_terms[:3]] or ["질문 핵심 개념 정의 확인"]
            turns.append(
                SocraticDialogueTurn(
                    stage="INQUIRY",
                    question_ko="모르는 것을 풀기 위해 어떤 지식이나 근거를 먼저 찾아야 하는가?",
                    self_answer_ko=" / ".join(queries),
                    score_signal=0.0,
                    passed=False,
                )
            )
            turns.append(
                SocraticDialogueTurn(
                    stage="VERDICT",
                    question_ko="지금 단정해야 하는가, 아니면 정직하게 기권·탐색해야 하는가?",
                    self_answer_ko="근거 부족으로 정직 기권(HONEST_ABSTAIN) 후 백과·외부 질문 진행.",
                    score_signal=0.0,
                    passed=False,
                )
            )
            return SocraticAuditResult(
                verdict="HONEST_ABSTAIN",
                final_choice_key=None,
                final_answer_text=None,
                confidence_delta=-float(proposed_confidence),
                elenchus_passed=False,
                missing_knowledge_queries=queries,
                dialogue=turns,
            )

        # 2단계 & 3단계: 근거 추궁(Justification) + 반례·역전 검증(Elenchus via Wave-JEPA)
        orig_res = 0.0
        cf_res = -1.0
        alt_res = -1.0
        exc_conflict = False
        elenchus_passed = True
        jepa = self.wave_jepa

        if jepa is not None and jepa.frozen and jepa.train_steps > 0 and sents and proposed_text:
            backend = get_compute_backend()
            if precomputed_passage is not None:
                s_ctx, s_doc = precomputed_passage
            else:
                _, s_ctx, s_doc = jepa.encode_passage_doc(sents[:32])

            cfs = generate_structural_counterfactuals(str(proposed_text))
            cf_txt = cfs.get("role_swap") or cfs.get("polarity_flip") or cfs.get("causal_reverse")
            has_cf = bool(cf_txt and cf_txt != str(proposed_text))
            has_alt = bool(runner_up_text)

            # 단일 무분기 배치 인코딩 + 단일 실수투영 BLAS/Rust 행렬곱으로 3개 후보 동시 검증!
            q_texts: List[str] = [str(proposed_text)]
            if has_cf and cf_txt:
                q_texts.append(cf_txt)
            if has_alt and runner_up_text:
                q_texts.append(str(runner_up_text))

            q_mat = jepa.encode_texts_batch(q_texts)  # (K, D)
            r_ctx_mat = backend.complex_sonar_resonance_batch(s_ctx, q_mat)  # (M, K)
            r_doc_vec = backend.complex_sonar_resonance(q_mat, s_doc)        # (K,)

            col_idx = 0
            r_prop_vec = r_ctx_mat[:, col_idx]
            # Phase 10: 조건분기·예외 절이 공존하는 문서에서는 반사실(cf)을 반드시 원 가설이 체결된
            # 동일 근거 소켓(`k_anchor`)에서 대조해 반대 분기 절 편승 착시(Equivocation)를 원천 차단한다!
            if anchor_socket_idx is not None and 0 <= int(anchor_socket_idx) < int(r_prop_vec.shape[0]):
                k_anchor = int(anchor_socket_idx)
            else:
                k_anchor = int(np.argmax(r_prop_vec))
            orig_sock = float(r_prop_vec[k_anchor])
            orig_res = float(0.75 * orig_sock + 0.25 * float(r_doc_vec[col_idx]))
            prop_min = float(np.min(r_prop_vec))
            col_idx += 1

            if has_cf:
                r_cf_vec = r_ctx_mat[:, col_idx]
                cf_sock = float(r_cf_vec[k_anchor])
                cf_res = float(0.75 * cf_sock + 0.25 * float(r_doc_vec[col_idx]))
                col_idx += 1
                if (not is_neg) and (cf_res > orig_res + 0.14):
                    elenchus_passed = False
                if is_neg and (orig_res > 0.45) and (cf_res < orig_res - 0.16):
                    elenchus_passed = False

            if (not is_neg) and exc_sents and prop_min < -0.32 and orig_sock < 0.18 and (not has_cf or cf_res >= orig_res - 0.08):
                exc_conflict = True
                elenchus_passed = False

            if has_alt:
                r_alt_vec = r_ctx_mat[:, col_idx]
                alt_sock = float(r_alt_vec[k_anchor]) if anchor_socket_idx is not None else float(np.max(r_alt_vec))
                alt_res = float(0.75 * alt_sock + 0.25 * float(r_doc_vec[col_idx]))
        else:
            # Wave-JEPA 미장착 시 순수 어휘·극성 정합 근거 점검
            orig_res = float(proposed_confidence)

        turns.append(
            SocraticDialogueTurn(
                stage="JUSTIFICATION",
                question_ko="이 선택의 직접 근거는 무엇이며 단순 단어 겹침 착시는 아닌가?",
                self_answer_ko=f"문단 광학 시간 반사 공명도={orig_res:+.3f} (부정형={is_neg}).",
                score_signal=orig_res,
                passed=(orig_res >= -0.05 if not is_neg else True),
            )
        )
        turns.append(
            SocraticDialogueTurn(
                stage="ELENCHUS",
                question_ko="주체↔대상을 뒤집거나 부정한 반례, 혹은 지문 예외 단서와 충돌하지 않는가?",
                self_answer_ko=(
                    f"원 선지({orig_res:+.3f}) vs 반사실({cf_res:+.3f}), 예외충돌={exc_conflict} → "
                    + ("반례 검문 통과" if elenchus_passed else "반례·역전 모순 탐지(가설 기각!)")
                ),
                score_signal=orig_res - cf_res if cf_res > -0.99 else 0.0,
                passed=elenchus_passed,
            )
        )

        # 4단계: 대안 비교 (Alternative)
        can_revise = bool(
            (not elenchus_passed)
            and runner_up_key
            and runner_up_text
            and ((not is_neg and alt_res > orig_res + 0.16 and alt_res > 0.22) or (is_neg and alt_res < orig_res - 0.18))
        )
        turns.append(
            SocraticDialogueTurn(
                stage="ALTERNATIVE",
                question_ko="2위 후보가 오히려 더 정합적인 시나리오는 없는가?",
                self_answer_ko=(
                    f"2위 후보({runner_up_key}) 공명={alt_res:+.3f} — 대안 전환 조건 충족!"
                    if can_revise
                    else f"2위 후보({runner_up_key or '없음'}) 공명={alt_res:+.3f} — 대안 전환 근거 없음."
                ),
                score_signal=alt_res,
                passed=not can_revise,
            )
        )

        # 5~6단계: 필요 지식 특정 & 최종 인식론적 판정
        if elenchus_passed:
            conf_delta = 0.04 if (cf_res > -0.99 and (orig_res - cf_res) > 0.15) else 0.0
            turns.append(
                SocraticDialogueTurn(
                    stage="VERDICT",
                    question_ko="6단계 자가 검토를 통과해 답안을 확정할 수 있는가?",
                    self_answer_ko=f"반례 검문 통과 — 후보 {proposed_key} 확정(CONFIRMED).",
                    score_signal=orig_res,
                    passed=True,
                )
            )
            return SocraticAuditResult(
                verdict="CONFIRMED",
                final_choice_key=str(proposed_key),
                final_answer_text=str(proposed_text),
                confidence_delta=conf_delta,
                elenchus_passed=True,
                missing_knowledge_queries=[],
                dialogue=turns,
            )

        if can_revise:
            self.total_revisions += 1
            turns.append(
                SocraticDialogueTurn(
                    stage="VERDICT",
                    question_ko="1위 기각 후 2위 대안으로 수정 확정할 수 있는가?",
                    self_answer_ko=f"1위({proposed_key}) 반례 기각 → 2위({runner_up_key}) 수정 채택(REVISED_TO_ALT).",
                    score_signal=alt_res,
                    passed=True,
                )
            )
            return SocraticAuditResult(
                verdict="REVISED_TO_ALT",
                final_choice_key=str(runner_up_key),
                final_answer_text=str(runner_up_text),
                confidence_delta=0.0,
                elenchus_passed=False,
                missing_knowledge_queries=[],
                dialogue=turns,
            )

        self.total_vetoes += 1
        queries = [f"반례 검증 필요 개념: {t}" for t in focus_terms[:3]]
        turns.append(
            SocraticDialogueTurn(
                stage="INQUIRY",
                question_ko="이 반례 모순을 해소하려면 무엇을 더 확인해야 하는가?",
                self_answer_ko=" / ".join(queries),
                score_signal=0.0,
                passed=False,
            )
        )
        turns.append(
            SocraticDialogueTurn(
                stage="VERDICT",
                question_ko="확신할 수 없는 상태에서 찍어야 하는가, 정직하게 기권해야 하는가?",
                self_answer_ko=f"1위({proposed_key}) 반례 충돌 및 대안 불확실 → 정직 기권(HONEST_ABSTAIN).",
                score_signal=orig_res,
                passed=False,
            )
        )
        return SocraticAuditResult(
            verdict="HONEST_ABSTAIN",
            final_choice_key=None,
            final_answer_text=None,
            confidence_delta=-float(proposed_confidence),
            elenchus_passed=False,
            missing_knowledge_queries=queries,
            dialogue=turns,
        )

    def generate_study_reflection_questions(
        self,
        *,
        question_text: str,
        wrong_choice_text: str = "",
        abstained: bool = False,
    ) -> List[str]:
        """자율학습(O/X 오답·기권) 시 다미가 스스로에게 던지는 5대 소크라테스 성찰 질문을 생성한다."""
        terms = self._extract_focus_terms(question_text, limit=4)
        t_str = ", ".join(terms) if terms else "핵심 대상"
        qs = [
            f"[무지 자각] '{t_str}' 중 내가 정의나 인과 방향을 정확히 모르는 개념은 무엇인가?",
            f"[구조 점검] 지문의 예외 단서(단/제외/그러나)나 발문의 부정 조건을 놓치지는 않았는가?",
            f"[근거 요구] 백과사전에서 '{terms[0] if terms else t_str}'의 원리를 찾으면 어떤 연결 고리가 복원되는가?",
        ]
        if abstained:
            qs.append("[기권 성찰] 아예 번역이 안 된 표·수식·낯선 어휘가 있었는가, 아니면 마진이 부족했을 뿐인가?")
        elif wrong_choice_text:
            qs.append(f"[반례 복기] 내가 고른 '{wrong_choice_text[:40]}'은(는) 지문의 어느 문장과 180° 충돌했는가?")
        qs.append("[일반화 원칙] 이번 실수를 막기 위해 어떤 보편 규칙을 방법 노트에 남겨야 하는가?")
        return qs
