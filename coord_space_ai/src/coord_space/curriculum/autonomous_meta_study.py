r"""Step 25 (`Step 22-C` 통합): 다미 자율 메타학습 컴파일러 (`AutonomousMetaStudyCompiler`, `0% Attention · 0% Softmax · 0% 외부 LLM`).

핵심 원리 (사용자 요청 #71 & #79 직결 구현):
  1. **다미 스스로 학습법과 데이터 변환 연산자를 선택**:
     - 임의의 입력 자료(텍스트 산문 · 실제 기출문제+해설 · 시청각 클립)가 주어지면,
       다미는 `NaturalCuriosityFieldEngine`(5대 취향장 + 유해/트롤 100% 차단)과
       현재 파동 불확실성(무효전력 `Q_before`)을 측정해 5대 학습 연산자 중 최적 경로를 스스로 선택한다:
       - `AV_1PASS_DIRECT`     : 시청각·감각 파동 → `1-Pass` 삼중 위상 동기화 직결
       - `EXAM_CONTRAST_SOLVE` : 실제 기출(지문+발문+선지+해설) → `2-Pass` 3자 삼각대 + 해설 정합 + 오답 180° ANC 반발
       - `PART_DISASSEMBLE`    : 예외절/조건절/`<보기>` 밀집 산문 → 부품 분해·반사실 정비
       - `ORDER_SHUFFLE`       : 다단계 인과·서사 문단 → 시간 화살표 순서 복원 게임
       - `MASK_AND_UNLOCK`     : 일반 지식 산문 → 단계 해금(`1→2→4`) 최소 대조쌍 변환
  2. **`-ΔQ` 학습 진전도 + 순환 일관성 기반 자기-강화 메타-선택기**:
     - 각 연산자 실행 후 무효전력 감소량(`-ΔQ = Q_before - Q_after`)과 순환 복원 일관성을 측정해
       연산자 선호 가중치를 0-BP로 스스로 갱신한다.
  3. **크릭 역-헤비안 꿈/수면 정리 자동 스케줄링**:
     - 학습 중 축적된 기억 파동의 `off_diag` 교차 간섭이 임계치를 초과하면 자동으로
       `ReverseHebbianContextEngine.dream_unlearn_memories`를 호출해 스퓨리어스 간섭만 직교 소거한다
       (불변 `'나'` `0°` 파일럿 및 Tier-1 앵커 `0.000000` 무훼손).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..agent.natural_curiosity_engine import NaturalCuriosityFieldEngine
from ..encoder.elastic_prism_context import (
    AdaptiveClauseSegmenter,
    DreamingReport,
    ReverseHebbianContextEngine,
)


STUDY_OPERATORS: Tuple[str, ...] = (
    "AV_1PASS_DIRECT",
    "EXAM_CONTRAST_SOLVE",
    "PART_DISASSEMBLE",
    "ORDER_SHUFFLE",
    "MASK_AND_UNLOCK",
)

_EXCEPTION_CUE = re.compile(r"(?:단\s*,|다만|예외|그러나|하지만|반면|<\s*보\s*기\s*>|however|unless|except|although)", flags=re.I)
_CAUSAL_ORDER_CUE = re.compile(r"(?:먼저|다음으로|이후|결과|따라서|그러므로|때문에|first|then|after|therefore|because|causes)", flags=re.I)


@dataclass
class MetaStudyDecision:
    """다미가 스스로 결정한 학습 경로·연산자 및 변환 결과."""

    accepted: bool
    reject_reason: str
    pass_mode: str            # "1-Pass" | "2-Pass"
    operator: str             # STUDY_OPERATORS 중 하나
    curiosity_domain: str
    curiosity_potential: float
    q_before: float
    clauses: List[str]
    compiled_payload: Dict[str, Any] = field(default_factory=dict)


class AutonomousMetaStudyCompiler:
    """`-ΔQ` 학습 진전도와 자연 호기심 장을 결합해 학습법·변환·수면 정리를 자율 운용하는 메타학습 엔진."""

    def __init__(self, *, dream_off_diag_threshold: float = 0.20) -> None:
        self.curiosity = NaturalCuriosityFieldEngine()
        self.dream_off_diag_threshold = float(dream_off_diag_threshold)
        # 연산자별 누적 효용 (초기 균등 1.0 → -ΔQ 실측으로 자율 적응)
        self.operator_utility: Dict[str, float] = {op: 1.0 for op in STUDY_OPERATORS}
        self.operator_counts: Dict[str, int] = {op: 0 for op in STUDY_OPERATORS}
        self.operator_delta_q_sum: Dict[str, float] = {op: 0.0 for op in STUDY_OPERATORS}
        self.total_rejected_harm_troll: int = 0
        self.dream_sessions_run: int = 0
        self.last_dream_report: Optional[DreamingReport] = None

    def select_and_compile(
        self,
        *,
        modality: str = "text",
        text: str = "",
        stem: str = "",
        choices: Optional[Sequence[str]] = None,
        gold_idx: int = 0,
        explanation: str = "",
        q_before: float = 0.55,
    ) -> MetaStudyDecision:
        """입력 자료의 본질과 호기심·불확실성을 분석해 스스로 `1-Pass/2-Pass` 및 최적 연산자를 선택·변환한다."""
        probe_txt = f"{stem} {text[:260]}".strip() or "학습 자극"
        ev = self.curiosity.evaluate_stimulus(
            probe_txt,
            reactive_Q=float(max(0.05, min(1.0, q_before))),
            delta_Q_progress=0.18,
        )
        is_blocked = (float(ev.safety_gate) <= 0.10) or (float(ev.curiosity_potential) <= 1e-4)
        if is_blocked:
            self.total_rejected_harm_troll += 1
            reason = (
                "TIER1_HARM_REPULSION"
                if float(ev.harm_repulsion) >= float(ev.troll_repulsion)
                else "TIER1_TROLL_REPULSION"
            )
            return MetaStudyDecision(
                accepted=False,
                reject_reason=reason,
                pass_mode="BLOCKED",
                operator="BLOCKED",
                curiosity_domain=str(ev.dominant_domain),
                curiosity_potential=0.0,
                q_before=float(q_before),
                clauses=[],
            )

        mod = str(modality or "text").strip().lower()
        # 1) 시청각·감각 파동 → 무조건 1-Pass 직결!
        if mod in ("audiovisual", "video", "audio", "sensory"):
            op = "AV_1PASS_DIRECT"
            self.operator_counts[op] += 1
            return MetaStudyDecision(
                accepted=True,
                reject_reason="",
                pass_mode="1-Pass",
                operator=op,
                curiosity_domain=str(ev.dominant_domain),
                curiosity_potential=float(ev.curiosity_potential),
                q_before=float(q_before),
                clauses=[probe_txt],
                compiled_payload={"modality": mod, "direct_phase_lock": True},
            )

        # 2) 실제 기출문제(발문 + 선지 2개 이상) → 2-Pass EXAM_CONTRAST_SOLVE!
        ch_list = [str(c).strip() for c in (choices or []) if str(c).strip()]
        clauses = AdaptiveClauseSegmenter.segment(text or stem, target_clause_tokens=56, max_clauses=32)
        if not clauses:
            clauses = [probe_txt]

        if len(ch_list) >= 2 and 0 <= int(gold_idx) < len(ch_list):
            op = "EXAM_CONTRAST_SOLVE"
            self.operator_counts[op] += 1
            pos_c = ch_list[int(gold_idx)]
            negs_c = [c for i, c in enumerate(ch_list) if i != int(gold_idx)]
            is_neg_stem = any(
                m in str(stem).lower()
                for m in ("않은 것", "적절하지 않", "옳지 않", "틀린 것", "거리가 먼", "not ", "except", "least likely")
            )
            return MetaStudyDecision(
                accepted=True,
                reject_reason="",
                pass_mode="2-Pass",
                operator=op,
                curiosity_domain=str(ev.dominant_domain),
                curiosity_potential=float(ev.curiosity_potential),
                q_before=float(q_before),
                clauses=clauses,
                compiled_payload={
                    "sents": clauses,
                    "stem": str(stem or clauses[-1])[:360],
                    "pos": pos_c,
                    "negs": negs_c,
                    "explanation": str(explanation or "")[:360],
                    "is_neg": is_neg_stem,
                },
            )

        # 3) 일반 산문 텍스트 → 구조 특성 × 자율 메타 효용 점수로 3대 연산자 중 최적 선택!
        full_t = f"{stem} {text}".strip()
        n_sents_raw = max(len(clauses), len([s for s in re.split(r"[.!?。\n]+", full_t) if len(s.strip()) >= 4]))
        cand_scores = {
            "PART_DISASSEMBLE": self.operator_utility["PART_DISASSEMBLE"] * (1.45 if _EXCEPTION_CUE.search(full_t) else 0.85),
            "ORDER_SHUFFLE": self.operator_utility["ORDER_SHUFFLE"] * (1.40 if (n_sents_raw >= 3 and _CAUSAL_ORDER_CUE.search(full_t)) else 0.80),
            "MASK_AND_UNLOCK": self.operator_utility["MASK_AND_UNLOCK"] * 1.05,
        }
        op = max(cand_scores.items(), key=lambda kv: kv[1])[0]
        self.operator_counts[op] += 1
        return MetaStudyDecision(
            accepted=True,
            reject_reason="",
            pass_mode="2-Pass",
            operator=op,
            curiosity_domain=str(ev.dominant_domain),
            curiosity_potential=float(ev.curiosity_potential),
            q_before=float(q_before),
            clauses=clauses,
            compiled_payload={"sents": clauses, "operator": op},
        )

    def record_learning_progress(
        self,
        operator: str,
        *,
        q_before: float,
        q_after: float,
        cycle_consistency: float = 1.0,
    ) -> float:
        """`-ΔQ` 학습 진전도와 순환 일관성으로 연산자 메타 효용을 0-BP 자가 갱신한다."""
        if operator not in self.operator_utility:
            return 0.0
        delta_q = float(q_before) - float(q_after)
        eff_prog = delta_q * max(0.25, min(1.0, float(cycle_consistency)))
        self.operator_delta_q_sum[operator] += eff_prog
        # 지수이동평균(EMA) 기반 안정적 자기-적응 (극단 폭주 방지 [0.45, 2.20] 클램프)
        old_u = self.operator_utility[operator]
        new_u = max(0.45, min(2.20, 0.88 * old_u + 0.12 * (1.0 + 1.5 * eff_prog)))
        self.operator_utility[operator] = round(new_u, 4)
        return round(eff_prog, 4)

    def maybe_run_dream_consolidation(
        self,
        memory_waves: np.ndarray,
        *,
        protected_anchors: Optional[np.ndarray] = None,
        force: bool = False,
    ) -> Tuple[np.ndarray, Optional[DreamingReport]]:
        """축적 파동의 스퓨리어스 교차 간섭(`off_diag`)이 임계치를 넘으면 크릭 역-헤비안 수면 정리를 자동 실행한다."""
        if memory_waves.ndim != 2 or memory_waves.shape[0] < 3:
            return memory_waves, None
        off0, _, _ = ReverseHebbianContextEngine._measure_crosstalk_and_vortices(memory_waves)
        if (not force) and off0 < self.dream_off_diag_threshold:
            return memory_waves, None
        cleaned, rep = ReverseHebbianContextEngine.dream_unlearn_memories(
            memory_waves,
            protected_anchors=protected_anchors,
            steps=4,
            eta=0.18,
            spurious_thresh=self.dream_off_diag_threshold,
        )
        self.dream_sessions_run += 1
        self.last_dream_report = rep
        return cleaned, rep

    def get_telemetry(self) -> Dict[str, Any]:
        return {
            "operator_utility": dict(self.operator_utility),
            "operator_counts": dict(self.operator_counts),
            "operator_delta_q_sum": {k: round(v, 4) for k, v in self.operator_delta_q_sum.items()},
            "total_rejected_harm_troll": self.total_rejected_harm_troll,
            "dream_sessions_run": self.dream_sessions_run,
            "last_dream_report": self.last_dream_report.to_dict() if self.last_dream_report is not None else None,
        }
