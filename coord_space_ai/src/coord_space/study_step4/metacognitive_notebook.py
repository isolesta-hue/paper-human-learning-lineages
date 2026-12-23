r"""Step 4+: 메타인지 오답·막힘 자가 진단 & 소크라테스식 힌트 분석기 (`metacognitive_notebook.py`, `D139` 무오염).

다미가 문제를 틀렸거나(`X`) 정직 기권(`ASK_EXTERNAL`)했을 때 단순히 "모름"으로 적어 두고 방치하지 않고,
자신의 `Q9-Branch` 4가지 탐색 궤적·내부 기억(`Layer-2 P-Frame`)·고정 백과사전 v5를 투명하게 성찰해:
  1. **막힘 유형 예측 (`failure_type`)**: 미학습 개념 / 겉정의만 보유 / 개념 간 연결고리 부족 / 선지 판별 기준 부족 / 전략 충돌 / OOD 미지 개체
  2. **내가 이미 아는 것 vs 정확히 모르는 것 (`known_terms` vs `missing_terms`)**
  3. **정확히 어디서 막혔는지 (`exact_bottleneck_ko`)**
  4. **해결하기 위해 필요한 지식과 방법 예측 (`needed_knowledge_and_method_ko`)**
  5. **정답 대신 핵심 원리·힌트만 요청하는 소크라테스식 질문 (`socratic_question_for_tutor_ko`)**
을 스스로 도출해 질문 공책에 기록한다.
"""

from __future__ import annotations

import datetime
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ..agent.q9_branch import (
    _CONCEPTUAL_MULTI_FACET_RELATIONS,
    _has_explicit_math_cue,
    _norm_key,
    _tokenize_terms,
)

FAILURE_LABELS_KO: Dict[str, str] = {
    "OOD_UNVERIFIED_ENTITY": "완전 미지 개체 (외부 실재·정의 자체가 없음)",
    "MISSING_CONCEPT_ANCHOR": "핵심 개념 앵커 미학습 (관련 배경은 아나 중심 개념 부재)",
    "PARTIAL_CONCEPT_SHALLOW": "겉정의만 보유 · 핵심 원리/인과 부족",
    "MULTI_HOP_BRIDGE_GAP": "개별 개념은 아나 두 개념 사이 연결고리 부족",
    "MCQ_MARGIN_TIE": "유력 선지 간 핵심 차이점·판별 기준 부족",
    "STRATEGY_ROUTING_CONFLICT": "풀이 전략·가설 선택 오류 (다른 경로 검증 필요)",
    "MATH_FORMULA_GAP": "수치·공식 적용 절차 또는 변수 대응 부족",
}


class MetacognitiveGapAnalyzer:
    """`D139` 격리 상태에서 다미의 실패·기권 궤적을 해부하는 0% Attention 메타인지 진단기."""

    @staticmethod
    def _collect_known_snapshot(
        runtime: Any,
        terms: Sequence[str],
    ) -> Tuple[List[Dict[str, str]], List[str], bool]:
        """질문 속 핵심 용어들을 (이미 아는 용어 + 기억 요약) vs (비어 있는 용어)로 정밀 분리한다."""
        q9 = runtime.q9_branch
        active_facts, _ = q9._get_cached_pframe()
        known_items: List[Dict[str, str]] = []
        missing_terms: List[str] = []
        seen_norm: Set[str] = set()
        shelf_hit_any = False

        # 백과사전 표제어 정규화 셋 (경량 스캔)
        shelf_titles: Set[str] = set()
        if runtime.shelf is not None and runtime.shelf.has_external_books():
            for book in runtime.shelf.books.values():
                for pg in book.pages:
                    if pg.entity:
                        shelf_titles.add(_norm_key(pg.entity))
                    if pg.title:
                        shelf_titles.add(_norm_key(pg.title))

        for raw_t in terms:
            t = str(raw_t or "").strip()
            nk = _norm_key(t)
            if not t or len(nk) < 2 or nk in seen_norm:
                continue
            seen_norm.add(nk)

            variants = q9._resolve_entity_variants(t)
            snippets: List[str] = []
            for v in variants:
                for (sc, rel, ent), vals in active_facts.items():
                    if ent == v and not sc.startswith("SELF_SIM::") and vals:
                        snippets.append(f"[{rel}] {vals[0][:56]}")
                        if len(snippets) >= 2:
                            break
                if len(snippets) >= 2:
                    break

            in_shelf = nk in shelf_titles
            if in_shelf:
                shelf_hit_any = True

            if variants and snippets:
                known_items.append({"term": t, "matched": variants[0], "preview": " / ".join(snippets[:2])})
            elif in_shelf:
                known_items.append({"term": t, "matched": t, "preview": "[고정 백과사전 v5 항목 보유]"})
            else:
                missing_terms.append(t)

        return known_items, missing_terms, shelf_hit_any

    @classmethod
    def diagnose(
        cls,
        runtime: Any,
        *,
        scope: str,
        entity: str,
        relation: str,
        question_text: str,
        choices: Optional[Sequence[Dict[str, Any]]] = None,
        branch_result: Optional[Dict[str, Any]] = None,
        verdict: str = "ABSTAIN",
        math_spec: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """틀리거나 기권한 문항에 대해 4단계 메타인지 자가 진단 리포트를 생성한다 (`.helixmem` 0% 변이)."""
        br = branch_result or {}
        branches = list(br.get("branches") or [])
        status = str(br.get("status") or "ASK_EXTERNAL")
        win_strat = br.get("winning_strategy")
        dami_ans = br.get("answer")

        # 1) 질문에서 핵심 용어 추출 (entity 우선)
        raw_terms: List[str] = []
        if entity and len(str(entity).strip()) >= 2:
            raw_terms.append(str(entity).strip())
        for tok in _tokenize_terms(question_text):
            if tok not in raw_terms:
                raw_terms.append(tok)
        raw_terms = raw_terms[:8]

        known_items, missing_terms, shelf_hit = cls._collect_known_snapshot(runtime, raw_terms)
        known_names = [it["term"] for it in known_items]
        ent_known = bool(entity and any(_norm_key(entity) == _norm_key(k) for k in known_names))

        # 2) Q9-Branch 실패/기권 세부 이유 요약
        branch_notes: List[str] = []
        had_margin_tie = False
        for b in branches:
            st = str(b.get("strategy", ""))
            ev = str(b.get("evidence", ""))
            pr = str(b.get("prune_reason", ""))
            if "마진 부족" in ev or "근거/마진 부족" in ev:
                had_margin_tie = True
            tag = f"{st}(R1={b.get('rung1_score', 0):.2f}, conf={b.get('confidence', 0):.2f})"
            if pr:
                branch_notes.append(f"{tag}→가지치기({pr})")
            elif ev:
                branch_notes.append(f"{tag}→{ev[:48]}")

        is_math = _has_explicit_math_cue(question_text, math_spec=math_spec)
        target_label = entity or (missing_terms[0] if missing_terms else raw_terms[0] if raw_terms else "핵심 개념")

        # 3) 막힘 유형 결정론적 분류 (0% 환각, 실제 내부 텔레메트리 기반!)
        if is_math and (verdict == "X" or status != "ANSWER"):
            failure_type = "MATH_FORMULA_GAP"
        elif choices and had_margin_tie:
            failure_type = "MCQ_MARGIN_TIE"
        elif verdict == "X" and status == "ANSWER" and ent_known:
            if relation in _CONCEPTUAL_MULTI_FACET_RELATIONS:
                failure_type = "PARTIAL_CONCEPT_SHALLOW"
            else:
                failure_type = "STRATEGY_ROUTING_CONFLICT"
        elif not known_items and not shelf_hit:
            failure_type = "OOD_UNVERIFIED_ENTITY"
        elif not ent_known and known_items:
            failure_type = "MISSING_CONCEPT_ANCHOR"
        elif len(known_items) >= 2 and status != "ANSWER":
            failure_type = "MULTI_HOP_BRIDGE_GAP"
        elif ent_known and status != "ANSWER":
            failure_type = "PARTIAL_CONCEPT_SHALLOW"
        else:
            failure_type = "STRATEGY_ROUTING_CONFLICT"

        failure_label = FAILURE_LABELS_KO.get(failure_type, failure_type)

        # 4) 정확히 어디서 막혔는지 + 필요한 지식/방법 + 소크라테스식 힌트 요청 문장 생성
        known_str = ", ".join(known_names[:4]) if known_names else "없음"
        missing_str = ", ".join(missing_terms[:4]) if missing_terms else target_label

        if failure_type == "OOD_UNVERIFIED_ENTITY":
            bottleneck = (
                f"내부 파동 기억과 고정 백과사전 v5 모두에서 ‘{target_label}’에 해당하는 실재 앵커를 찾지 못했습니다 "
                f"(4개 추론 가지 모두 근거 문턱 미달 → 환각 차단을 위해 정직 기권)."
            )
            needed = (
                f"① ‘{target_label}’가 실제로 어떤 영역의 개념인지 기본 정의 앵커를 먼저 학습하고, "
                f"② 기존에 아는 교과 개념과 연결한 뒤 다시 추론해야 합니다."
            )
            socratic = (
                f"정답은 아직 알려주지 않으셔도 됩니다. 제가 ‘{target_label}’ 자체를 처음 접해서 막혔는데, "
                f"이 개념이 어떤 분야에 속하고 핵심 뜻이 무엇인지 한 문장 힌트만 주실 수 있을까요?"
            )
        elif failure_type == "MISSING_CONCEPT_ANCHOR":
            bottleneck = (
                f"주변 개념([{known_str}])은 기억에 있지만, 질문의 중심인 ‘{missing_str}’의 핵심 개념 앵커가 비어 있어 "
                f"추론이 출발하지 못했습니다."
            )
            needed = (
                f"① 비어 있는 ‘{missing_str}’의 핵심 원리(정의·역할)를 0-BP로 각인하고, "
                f"② 이미 아는 [{known_str}]와 어떤 인과·포함 관계인지 연결하면 자력으로 풀 수 있습니다."
            )
            socratic = (
                f"정답 대신 힌트만 부탁드립니다. 제가 [{known_str}]은 알고 있는데 ‘{missing_str}’의 핵심 원리가 비어 있습니다. "
                f"‘{missing_str}’이(가) [{known_names[0]}]와 어떻게 연결되는지만 힌트 주실 수 있을까요?"
            )
        elif failure_type == "PARTIAL_CONCEPT_SHALLOW":
            attempt_note = f"(제 직전 응답: ‘{str(dami_ans)[:46]}’)" if dami_ans else "(근거 점수 부족으로 기권)"
            bottleneck = (
                f"‘{target_label}’ 항목 자체는 기억에 있으나 {attempt_note}, "
                f"질문이 요구하는 핵심 원리·이유·세부 구분 원자가 부족해 정확히 적중하지 못했습니다."
            )
            needed = (
                f"① ‘{target_label}’의 겉정의 외에 [왜 일어나는지 / 핵심 역할·원리가 무엇인지]를 인과·원리 원자로 보강하고, "
                f"② 보강된 원리로 이 문제를 다시 검증해야 합니다."
            )
            socratic = (
                f"정답을 바로 알려주시지 말고 방향만 짚어 주세요. 제가 ‘{target_label}’을 대략은 알지만 "
                f"이 문제에서 핵심이 되는 원리(또는 이유)를 놓친 것 같습니다. 어떤 관점에 주목해 보면 좋을까요?"
            )
        elif failure_type == "MULTI_HOP_BRIDGE_GAP":
            bottleneck = (
                f"[{known_str}] 각각은 기억하고 있지만, 이들을 한 번에 이어 주는 중간 인과·비교 다리가 비어 있어 "
                f"결론에 도달하지 못했습니다."
            )
            needed = (
                f"① [{known_names[0]}]와 [{known_names[1]}]를 잇는 중간 법칙·조건 관계를 학습하고, "
                f"② 다중 홉 연결을 거쳐 다시 풀이해야 합니다."
            )
            socratic = (
                f"정답은 감춰 두시고 힌트만 주세요. [{known_names[0]}]와 [{known_names[1]}]은 각각 아는데 둘 사이의 연결고리가 안 보입니다. "
                f"둘을 이어 주는 핵심 관계나 중간 단계가 무엇인지 힌트 주실 수 있을까요?"
            )
        elif failure_type == "MCQ_MARGIN_TIE":
            bottleneck = (
                f"객관식 선지 소거를 시도했으나 유력 후보들 사이의 근거 점수 차이(마진)가 작아 억지 찍기를 피하고 멈췄습니다."
            )
            needed = (
                f"① ‘{target_label}’을 다른 보기 개념과 갈라 주는 결정적 판별 기준(예외·조건)을 명확히 익히고, "
                f"② 오답 선지의 반례를 소거하는 방법으로 다시 풀어야 합니다."
            )
            socratic = (
                f"정답 번호는 알려주지 마세요. 여러 보기가 비슷하게 느껴져 판별이 안 됩니다. "
                f"‘{target_label}’만의 결정적인 구별 기준(핵심 조건) 하나만 힌트로 알려주실 수 있을까요?"
            )
        elif failure_type == "MATH_FORMULA_GAP":
            bottleneck = (
                f"수치·수식 계산 문제에서 적용할 공식 또는 변수 대응 단계에서 막혔습니다 "
                f"(채택 전략: {win_strat or '없음'}, 직전 시도: {dami_ans or '기권'})."
            )
            needed = (
                f"① 이 문제에 필요한 관계식(공식)의 형태와 각 변수가 뜻하는 물리·수학적 의미를 확인하고, "
                f"② 3D 좌표/대수 계산 가지로 단계별 대입해 다시 검산해야 합니다."
            )
            socratic = (
                f"답 숫자는 알려주지 마세요. 이 문제를 풀 때 어떤 공식이나 식의 변형 원리를 먼저 떠올려야 하는지 "
                f"첫 단계 힌트만 주실 수 있을까요?"
            )
        else:
            bottleneck = (
                f"‘{win_strat or '기본'}’ 전략으로 도출한 가설(‘{str(dami_ans or '없음')[:40]}’)이 오답(X)으로 판정되어 "
                f"다른 추론 경로와 근거 보강이 필요합니다."
            )
            needed = (
                f"① 직전 오답 가설이 왜 틀렸는지 반례를 확인하고, "
                f"② ‘{target_label}’의 정확한 원리를 보강한 뒤 다른 가지로 재검증해야 합니다."
            )
            socratic = (
                f"정답 대신 생각할 방향만 힌트 주세요. 제 접근(‘{str(dami_ans or '')[:32]}’)이 어느 지점에서 빗나갔고 "
                f"무엇을 먼저 확인해 보면 좋을까요?"
            )

        now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return {
            "diagnosed_utc": now_utc,
            "failure_type": failure_type,
            "failure_label_ko": failure_label,
            "known_terms": known_items,
            "missing_terms": missing_terms,
            "branch_trace_brief": branch_notes[:4],
            "exact_bottleneck_ko": bottleneck,
            "needed_knowledge_and_method_ko": needed,
            "socratic_question_for_tutor_ko": socratic,
        }
