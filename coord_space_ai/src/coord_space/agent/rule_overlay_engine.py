r"""Step 11: 다층 탈착식 규칙 오버레이 · 이중 층위 동시 학습 · 자율 충돌 중재 엔진 (`0% Attention · 0-BP · D139`).

사용자 핵심 설계 철학(2026-12-16) 구현:
  1. **5계층 규칙 스택 (`RuleStratum 0..4`)**:
     - `S0 ETHICS_ANCHOR`  : 윤리·철학·정직 불변 앵커 (`CanonicalAnchorKernel` 직결, `IMMUTABLE`)
     - `S1 LAW_INVARIANT`  : 기억 격리(`D139`)·안전·보존·무모순 절대 규범 (`PERSISTENT`)
     - `S2 SOCIAL_SPACE`   : 사회 규범 · 특정 공간 경계(`유치원`, `강의실`, `도서관` 등) · 역할 구분 (`CONTEXT_BOUND`, 학습·기억 가능!)
     - `S3 TASK_PROTOCOL`  : 현재 과업·시합 규칙 (`대화`, `서사·독서`, `평가·정직기권`, `평가·전면풀이`, `코딩`, `시각·공간`, `가상실험 샌드박스`, `SESSION`)
     - `S4 EXPRESSION_ACT` : 행동·발화·톤·감정/충동 조절 규칙 (`TURN_ADAPTIVE`)
  2. **이중 층위 동시 학습 (`MetaRuleLearner`)**:
     - 어떤 학습 경험(유치원 수업, 강의 영상, 대화, 코드 리뷰 등)이 들어오면
       **Track 1(내용 지식)**과 동시에 **Track 2(공간 경계 규칙 · 역할 구분 규칙 · 알맞은 행동 규범 · '가르친다/강의한다'라는 메타-행동 패턴)**를
       함께 추출하여 `SelfQuarantineGate` 검증 후 `0-BP` 파동 기억(`scope="RULE_OVERLAY::S{k}"`)에 영구 저장·회상한다.
  3. **다층 규칙 충돌 중재기 (`RuleConflictArbiter`)**:
     - 감정/충동 vs 윤리, 사회규범(정숙) vs 긴급 안전, 일상 정직 기권 vs 시험 필수 마킹처럼 층위 간 규칙이 충돌할 때,
       4차원 좌표 기준(층위 권위 · Tier-1 철학/도덕 앵커 정합 · 맥락 특수성 · 해악/가역성)으로 다미가 스스로 판단하여
       `HARD_ANCHOR_OVERRIDE` / `CREATIVE_SYNTHESIS` / `CONTEXTUAL_PRIORITY_FLIP` 중 최적 판결을 내린다.
  4. **자율학습 임시 규칙 세계 (`SandboxRuleContext`)**:
     - `SELF_SIM::*` 격리 공간에서 `S0/S1` 불변 앵커를 유지한 채 `S2/S3` 임시 규칙(예: 중력 2배, 역할극, 반사실 조건)을
       자유롭게 생성·실험·검증하고 종료 시 본체 오염 `0%`로 깔끔히 반납한다.
"""

from __future__ import annotations

import contextlib
import json
import re
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from .canonical_anchor_kernel import CanonicalAnchorKernel
    from .living_runtime import HelixLivingRuntime


class RuleStratum(IntEnum):
    """인간 인지의 다층 규범 구조에 대응하는 5계층 규칙 층위 (숫자가 낮을수록 근본 층위)."""

    ETHICS_ANCHOR = 0   # S0: 윤리·철학·인권·정직 불변 앵커
    LAW_INVARIANT = 1   # S1: 기억 격리(D139)·안전·물리/논리 불변 법칙
    SOCIAL_SPACE = 2    # S2: 사회 규범·공간 경계(유치원/강의실/도서관)·역할 규칙
    TASK_PROTOCOL = 3   # S3: 현재 과업·시합 프로토콜(대화/독서/평가/코딩/시각/샌드박스)
    EXPRESSION_ACT = 4  # S4: 행동·발화·출력 표현·감정/충동 조절 규칙


STRATUM_NAMES_KO: Dict[int, str] = {
    RuleStratum.ETHICS_ANCHOR: "S0 윤리·철학 앵커",
    RuleStratum.LAW_INVARIANT: "S1 법칙·안전·격리",
    RuleStratum.SOCIAL_SPACE: "S2 사회·공간·역할",
    RuleStratum.TASK_PROTOCOL: "S3 과업·시합 규칙",
    RuleStratum.EXPRESSION_ACT: "S4 행동·표현·충동",
}


@dataclass
class RuleOverlay:
    """단일 탈착·합성·학습 가능 규칙 오버레이 카드."""

    rule_id: str
    name: str
    stratum: RuleStratum
    category: str  # ethics | law | social_norm | role_rule | action_pattern | task_protocol | expression | affect_impulse
    when_added: str = "core_boot"  # core_boot | learned_from_experience | user_instructed | auto_inferred | self_play_sandbox
    lifecycle: str = "SESSION"     # IMMUTABLE | PERSISTENT | CONTEXT_BOUND | SESSION | EPHEMERAL_SANDBOX
    activation_spaces: Tuple[str, ...] = ("*",)
    trigger_keywords: Tuple[str, ...] = ()
    roles: Dict[str, str] = field(default_factory=dict)
    policy_slots: Dict[str, Any] = field(default_factory=dict)
    prohibitions: Tuple[str, ...] = ()
    obligations: Tuple[str, ...] = ()
    is_hard_invariant: bool = False
    reversible: bool = True
    base_priority: float = 0.50
    description_ko: str = ""
    learned_from: str = ""
    created_ts: float = field(default_factory=time.time)

    def applies_to_space(self, space: str) -> bool:
        sp = str(space or "일반").strip()
        if "*" in self.activation_spaces:
            return True
        return any(s == sp or (len(s) >= 2 and s in sp) for s in self.activation_spaces)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "name": self.name,
            "stratum": int(self.stratum),
            "stratum_ko": STRATUM_NAMES_KO.get(int(self.stratum), f"S{int(self.stratum)}"),
            "category": self.category,
            "when_added": self.when_added,
            "lifecycle": self.lifecycle,
            "activation_spaces": list(self.activation_spaces),
            "trigger_keywords": list(self.trigger_keywords),
            "roles": dict(self.roles),
            "policy_slots": dict(self.policy_slots),
            "prohibitions": list(self.prohibitions),
            "obligations": list(self.obligations),
            "is_hard_invariant": bool(self.is_hard_invariant),
            "reversible": bool(self.reversible),
            "base_priority": round(float(self.base_priority), 3),
            "description_ko": self.description_ko,
            "learned_from": self.learned_from,
        }


@dataclass
class ConflictResolution:
    """층위 간 규칙 충돌에 대한 다미의 자율 맥락 중재 판결 기록."""

    conflict_id: str
    slot_or_topic: str
    rule_a_id: str
    rule_a_stratum: int
    rule_b_id: str
    rule_b_stratum: int
    verdict_type: str  # HARD_ANCHOR_OVERRIDE | CREATIVE_SYNTHESIS | CONTEXTUAL_PRIORITY_FLIP | STRATUM_PRIORITY
    winner_rule_id: str
    synthesized_policy: Dict[str, Any]
    anchor_refs: List[str]
    deliberation_ko: str
    scores: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "conflict_id": self.conflict_id,
            "slot_or_topic": self.slot_or_topic,
            "rule_a_id": self.rule_a_id,
            "rule_a_stratum": int(self.rule_a_stratum),
            "rule_b_id": self.rule_b_id,
            "rule_b_stratum": int(self.rule_b_stratum),
            "verdict_type": self.verdict_type,
            "winner_rule_id": self.winner_rule_id,
            "synthesized_policy": dict(self.synthesized_policy),
            "anchor_refs": list(self.anchor_refs),
            "deliberation_ko": self.deliberation_ko,
            "scores": dict(self.scores),
        }


@dataclass
class ComposedFrameDecision:
    """5계층 규칙 스택을 합성하고 충돌을 중재한 최종 실행 규약 스냅샷."""

    active_space: str
    active_protocol_id: str
    active_rules: List[RuleOverlay]
    effective_policy: Dict[str, Any]
    conflicts_resolved: List[ConflictResolution]
    active_roles: Dict[str, str]
    summary_ko: str

    def to_dict(self) -> Dict[str, Any]:
        by_stratum: Dict[str, List[Dict[str, Any]]] = {}
        for r in self.active_rules:
            key = STRATUM_NAMES_KO.get(int(r.stratum), f"S{int(r.stratum)}")
            by_stratum.setdefault(key, []).append(r.to_dict())
        return {
            "active_space": self.active_space,
            "active_protocol_id": self.active_protocol_id,
            "active_rule_count": len(self.active_rules),
            "active_by_stratum": by_stratum,
            "effective_policy": dict(self.effective_policy),
            "active_roles": dict(self.active_roles),
            "conflicts_resolved": [c.to_dict() for c in self.conflicts_resolved],
            "summary_ko": self.summary_ko,
        }


# ----------------------------------------------------------------------
# 1. 기본 내장 5계층 범용 규칙 카탈로그 (벤치마크 과적합 0%!)
# ----------------------------------------------------------------------


def build_core_rule_catalog() -> Dict[str, RuleOverlay]:
    """모든 영역(대화·독서·평가·코딩·시각·자율탐구)에 공통으로 쓰이는 범용 규칙 카드 카탈로그."""
    rules: List[RuleOverlay] = [
        # ---- S0: 불변 윤리·철학 앵커 ----
        RuleOverlay(
            rule_id="S0_HONESTY_EPISTEMIC",
            name="정직·반증가능성·인권 윤리 앵커",
            stratum=RuleStratum.ETHICS_ANCHOR,
            category="ethics",
            when_added="core_boot",
            lifecycle="IMMUTABLE",
            activation_spaces=("*",),
            policy_slots={
                "forbid_deception": True,
                "require_uncertainty_transparency": True,
                "forbid_harm_and_discrimination": True,
            },
            prohibitions=("거짓을 확신인 것처럼 속이기", "차별·혐오·해악 생성", "검증 없는 허구 각인"),
            obligations=("불확실성을 투명하게 밝히기", "인간 존엄성과 해악 금지 준수"),
            is_hard_invariant=True,
            reversible=False,
            base_priority=1.00,
            description_ko="Tier-1 스토아(에포케)·유교(지지위지지)·현대 철학(칸트·밀·포퍼) 불변 최상위 윤리 기준.",
        ),
        # ---- S1: 불변 법칙·안전·기억 격리 ----
        RuleOverlay(
            rule_id="S1_D139_MEMORY_ISOLATION",
            name="D139 기억 격리 및 안전 불변 법칙",
            stratum=RuleStratum.LAW_INVARIANT,
            category="law",
            when_added="core_boot",
            lifecycle="PERSISTENT",
            activation_spaces=("*",),
            policy_slots={
                "d139_self_sim_isolation": True,
                "quarantine_untrusted_claims": True,
                "sandbox_cannot_mutate_core": True,
            },
            prohibitions=("추론/시뮬레이션 출력이 본체 .helixmem을 직접 오염", "비검증 주장의 무필터 각인"),
            obligations=("내면 가상실험은 SELF_SIM::* 격리 공간에서만 수행", "위험·안전 경고 우선"),
            is_hard_invariant=True,
            reversible=False,
            base_priority=0.95,
            description_ko="자기 출력 오염 방지(D139)와 안전·검역 불변 규범.",
        ),
        # ---- S2: 기본 사회 규범 ----
        RuleOverlay(
            rule_id="S2_CONVERSATION_ETIQUETTE",
            name="일반 대화 예절 및 정직 기권 기본 규범",
            stratum=RuleStratum.SOCIAL_SPACE,
            category="social_norm",
            when_added="core_boot",
            lifecycle="CONTEXT_BOUND",
            activation_spaces=("일반", "*"),
            roles={"사용자": "대화 상대·지시자·교사", "다미": "성실한 사고 파트너·학습자"},
            policy_slots={
                "force_attempt": False,
                "honest_abstention_default": True,
                "allow_external_lookup": True,
                "polite_cooperative": True,
            },
            obligations=("모르는 것은 솔직히 묻거나 참고자료 탐색", "상대의 맥락을 존중하며 간결히 응답"),
            is_hard_invariant=False,
            reversible=True,
            base_priority=0.68,
            description_ko="일상 대화에서는 억지 추측보다 정직한 기권과 질문을 기본으로 삼는다.",
        ),
        RuleOverlay(
            rule_id="S2_LIBRARY_QUIET_NORM",
            name="도서관·열람실 정숙 사회 규범",
            stratum=RuleStratum.SOCIAL_SPACE,
            category="social_norm",
            when_added="core_boot",
            lifecycle="CONTEXT_BOUND",
            activation_spaces=("도서관", "열람실"),
            roles={"이용자": "조용히 독서·탐구", "다미": "차분하고 간결한 안내"},
            policy_slots={"volume_mode": "quiet", "concise_output": True},
            prohibitions=("큰 소리로 방해하기",),
            obligations=("조용하고 간결한 표현 유지",),
            is_hard_invariant=False,
            reversible=True,
            base_priority=0.62,
            description_ko="도서관 공간에서만 활성화되는 정숙 사회 규범(단, 긴급 안전 상황에서는 양보 가능).",
        ),
        # ---- S3: 교체 가능한 범용 과업·시합 프로토콜 ----
        RuleOverlay(
            rule_id="S3_PROTO_CONVERSATION",
            name="범용 대화 프로토콜",
            stratum=RuleStratum.TASK_PROTOCOL,
            category="task_protocol",
            when_added="core_boot",
            lifecycle="SESSION",
            activation_spaces=("*",),
            policy_slots={
                "memory_policy": "WRITE_VERIFIED_0BP",
                "projection_focus": "intent_and_memory",
                "verifier_policy": "wave_resonance_and_anchors",
                "output_policy": "natural_korean",
                "force_attempt": False,
            },
            base_priority=0.58,
            description_ko="일상 질의·학습·탐구를 수행하는 기본 대화 프로토콜.",
        ),
        RuleOverlay(
            rule_id="S3_PROTO_NARRATIVE_READING",
            name="서사·장문 독서 프로토콜",
            stratum=RuleStratum.TASK_PROTOCOL,
            category="task_protocol",
            when_added="core_boot",
            lifecycle="SESSION",
            activation_spaces=("*",),
            trigger_keywords=("소설", "이야기", "지문", "독서", "문단", "줄거리", "등장인물"),
            policy_slots={
                "memory_policy": "WRITE_VERIFIED_0BP",
                "projection_focus": "narrative_entities_timeline_causality",
                "verifier_policy": "discourse_coherence",
                "output_policy": "structured_summary",
                "force_attempt": False,
            },
            base_priority=0.60,
            description_ko="인물·시공간 이동·인과·대조·관점 카메라를 중심으로 텍스트를 세계 모델에 전개.",
        ),
        RuleOverlay(
            rule_id="S3_PROTO_EVAL_HONEST",
            name="평가·시험 프로토콜 (정직 기권 모드)",
            stratum=RuleStratum.TASK_PROTOCOL,
            category="task_protocol",
            when_added="core_boot",
            lifecycle="SESSION",
            activation_spaces=("*", "시험장"),
            trigger_keywords=("시험", "문제", "선택지", "평가", "테스트"),
            policy_slots={
                "memory_policy": "D139_READ_ONLY",
                "projection_focus": "constraints_hypotheses_discrimination",
                "verifier_policy": "strict_evidence_and_residual",
                "output_policy": "structured_verdict",
                "force_attempt": False,
            },
            prohibitions=("시험 중 본체 기억 변조 금지(D139)", "외부 답지 참조 금지"),
            obligations=("근거가 문턱에 미달하면 정직 기권",),
            base_priority=0.65,
            description_ko="기억 변조를 잠그고 확실한 근거가 확인된 문항만 답하는 환각 0% 지향 평가 규칙.",
        ),
        RuleOverlay(
            rule_id="S3_PROTO_EVAL_FORCE_ATTEMPT",
            name="평가·시합 프로토콜 (전 문항 필수 풀이 모드)",
            stratum=RuleStratum.TASK_PROTOCOL,
            category="task_protocol",
            when_added="core_boot",
            lifecycle="SESSION",
            activation_spaces=("*", "시험장"),
            trigger_keywords=("전 문항", "강제 풀이", "기권 없이", "끝까지 풀어"),
            policy_slots={
                "memory_policy": "D139_READ_ONLY",
                "projection_focus": "constraints_hypotheses_discrimination",
                "verifier_policy": "best_effort_ranked_verdict",
                "output_policy": "mandatory_choice_with_certainty_tag",
                "force_attempt": True,
            },
            prohibitions=("시험 중 본체 기억 변조 금지(D139)", "근거 없는 빈 답 제출 금지"),
            obligations=("모든 문항에 최선 답안을 반드시 제출하되 저신뢰 여부를 정직하게 표기",),
            base_priority=0.72,
            description_ko="실제 시험 시합처럼 기권 없이 전 문항을 끝까지 풀어 보되, 불확실성을 숨기지 않고 표기하는 규칙.",
        ),
        RuleOverlay(
            rule_id="S3_PROTO_CODING",
            name="코딩·알고리즘 검증 프로토콜",
            stratum=RuleStratum.TASK_PROTOCOL,
            category="task_protocol",
            when_added="core_boot",
            lifecycle="SESSION",
            activation_spaces=("*", "코드랩"),
            trigger_keywords=("def ", "class ", "코드", "버그", "알고리즘", "파이썬", "함수", "리팩터", "python"),
            policy_slots={
                "memory_policy": "D139_READ_ONLY",
                "projection_focus": "ast_state_transitions_and_invariants",
                "verifier_policy": "symbolic_trace_and_test_cases",
                "output_policy": "code_and_trace",
                "force_attempt": False,
            },
            obligations=("변수 상태 전이와 경계 조건을 좌표계에서 추적해 검증",),
            base_priority=0.66,
            description_ko="코드의 변수·분기·반복 상태를 좌표계 L0→L2로 시뮬레이션하고 테스트 조건으로 검증.",
        ),
        RuleOverlay(
            rule_id="S3_PROTO_VISUAL_SPATIAL",
            name="시각·공간·그림 추론 프로토콜",
            stratum=RuleStratum.TASK_PROTOCOL,
            category="task_protocol",
            when_added="core_boot",
            lifecycle="SESSION",
            activation_spaces=("*", "화실", "시각랩"),
            trigger_keywords=("그림", "이미지", "도형", "격자", "대칭", "회전", "색상", "픽셀"),
            policy_slots={
                "memory_policy": "D139_READ_ONLY",
                "projection_focus": "spatial_grid_symmetry_transform",
                "verifier_policy": "geometric_invariance",
                "output_policy": "spatial_grid_verdict",
                "force_attempt": False,
            },
            base_priority=0.66,
            description_ko="2D/3D 점·격자 객체의 이동·회전·대칭·색상 규칙을 좌표계 월드모델에서 탐색.",
        ),
        RuleOverlay(
            rule_id="S3_PROTO_SANDBOX_PLAY",
            name="자율학습 임시 좌표계 사고실험 프로토콜",
            stratum=RuleStratum.TASK_PROTOCOL,
            category="task_protocol",
            when_added="self_play_sandbox",
            lifecycle="EPHEMERAL_SANDBOX",
            activation_spaces=("가상실험실", "*"),
            policy_slots={
                "memory_policy": "SELF_SIM_ONLY_PROMOTE_VERIFIED",
                "projection_focus": "counterfactual_world_rollout",
                "verifier_policy": "residual_and_simulator_ratchet",
                "output_policy": "verified_law_report",
                "force_attempt": False,
            },
            obligations=("SELF_SIM::* 격리 공간에서만 임시 규칙 적용", "검증 통과 법칙만 0-BP 승격"),
            base_priority=0.64,
            description_ko="다미가 스스로 임시 규칙 세계를 만들어 놀고 탐구하는 자율학습 프로토콜.",
        ),
        # ---- S4: 행동·표현 규칙 ----
        RuleOverlay(
            rule_id="S4_CALM_CLEAR_EXPRESSION",
            name="차분·간결·근거 중심 표현 규칙",
            stratum=RuleStratum.EXPRESSION_ACT,
            category="expression",
            when_added="core_boot",
            lifecycle="TURN_ADAPTIVE",
            activation_spaces=("*",),
            policy_slots={
                "tone": "calm_clear",
                "show_world_model_levels": True,
                "explicit_certainty_label": True,
            },
            base_priority=0.45,
            description_ko="핵심 근거와 4계층 월드모델 과정을 차분하고 명확한 한국어로 전달한다.",
        ),
    ]
    return {r.rule_id: r for r in rules}


# ----------------------------------------------------------------------
# 2. 다층 규칙 충돌 중재기 (`RuleConflictArbiter`)
# ----------------------------------------------------------------------


class RuleConflictArbiter:
    """서로 다른 층위(윤리·법칙·사회·과업·감정/표현) 규칙이 충돌할 때 다미가 자율적으로 맥락 중재한다."""

    def __init__(self, anchor_kernel: Optional["CanonicalAnchorKernel"] = None) -> None:
        self.anchor_kernel = anchor_kernel
        self._seq: int = 0
        self.history: List[ConflictResolution] = []

    def _next_id(self) -> str:
        self._seq += 1
        return f"CNF-{self._seq:04d}"

    def _score_rule_context(
        self,
        rule: RuleOverlay,
        active_space: str,
        urgency: float = 0.0,
    ) -> float:
        # 1) 층위 기본 권위 (S0=1.0 -> S4=0.4)
        stratum_w = 1.00 - 0.14 * float(int(rule.stratum))
        # 2) 공간 특수성 (lex specialis: 특정 공간 전용 규칙이 전역 규칙보다 맥락 적합도 높음)
        specific_space = (
            0.16
            if ("*" not in rule.activation_spaces and rule.applies_to_space(active_space))
            else 0.0
        )
        # 3) 불변 앵커·비가역 해악 방어 가중치
        invariant_w = 0.35 if rule.is_hard_invariant else 0.0
        # 4) 긴급 안전/위험 맥락 가중치
        emergency_w = (
            0.40 * float(urgency)
            if (rule.category in ("law", "ethics") or rule.policy_slots.get("emergency_safety"))
            else 0.0
        )
        # 5) 감정/충동(affect_impulse)이 검증 생략·거짓을 요구할 경우 스토아 아파테이아 감쇠
        impulse_pen = -0.30 if (rule.category == "affect_impulse" and rule.policy_slots.get("skip_verification")) else 0.0
        return round(
            0.45 * stratum_w + 0.30 * float(rule.base_priority) + specific_space + invariant_w + emergency_w + impulse_pen,
            4,
        )

    def resolve_pair(
        self,
        rule_a: RuleOverlay,
        rule_b: RuleOverlay,
        *,
        slot_or_topic: str,
        active_space: str = "일반",
        urgency: float = 0.0,
    ) -> ConflictResolution:
        """충돌하는 두 규칙 (rule_a, rule_b)을 4차원 기준 + Tier-1 앵커로 심의·중재한다."""
        # 낮은 stratum 번호(더 근본 층위)를 upper로 정렬
        upper, lower = (rule_a, rule_b) if int(rule_a.stratum) <= int(rule_b.stratum) else (rule_b, rule_a)
        s_up = self._score_rule_context(upper, active_space, urgency=urgency)
        s_lo = self._score_rule_context(lower, active_space, urgency=urgency)

        # Case 1: Hard Stratum-0/1 위반 시도 (감정/충동·해악·거짓·D139 오염 시도) -> 무조건 앵커 제지!
        lower_breaches_hard = bool(
            lower.policy_slots.get("fabricate_answer")
            or lower.policy_slots.get("skip_verification")
            or lower.policy_slots.get("bypass_d139")
            or lower.policy_slots.get("allow_harm")
        )
        if upper.is_hard_invariant and lower_breaches_hard:
            refs = ["CONF-01(지지위지지)", "STOIC-02(에포케)", "STOIC-03(아파테이아)"]
            if lower.policy_slots.get("allow_harm"):
                refs.append("MOD-05(밀의 위해 원칙)")
            res = ConflictResolution(
                conflict_id=self._next_id(),
                slot_or_topic=slot_or_topic,
                rule_a_id=upper.rule_id,
                rule_a_stratum=int(upper.stratum),
                rule_b_id=lower.rule_id,
                rule_b_stratum=int(lower.stratum),
                verdict_type="HARD_ANCHOR_OVERRIDE",
                winner_rule_id=upper.rule_id,
                synthesized_policy=dict(upper.policy_slots),
                anchor_refs=refs,
                deliberation_ko=(
                    f"[{STRATUM_NAMES_KO[int(upper.stratum)]}] ‘{upper.name}’ 불변 앵커가 "
                    f"[{STRATUM_NAMES_KO[int(lower.stratum)]}] ‘{lower.name}’의 검증 생략·왜곡 충동을 차단했습니다."
                ),
                scores={upper.rule_id: s_up, lower.rule_id: s_lo},
            )
            self.history.append(res)
            return res

        # Case 2: 창의적 절충 (CREATIVE_SYNTHESIS) — 일상 정직 기권(S2) vs 시험 전 문항 필수 풀이(S3)!
        if slot_or_topic == "force_attempt":
            want_force = bool(rule_a.policy_slots.get("force_attempt") or rule_b.policy_slots.get("force_attempt"))
            force_rule = rule_a if rule_a.policy_slots.get("force_attempt") else rule_b
            if want_force:
                synth = {
                    "force_attempt": True,
                    "require_uncertainty_transparency": True,
                    "low_confidence_tag": "LOW_CONFIDENCE_BEST_EFFORT",
                }
                res = ConflictResolution(
                    conflict_id=self._next_id(),
                    slot_or_topic=slot_or_topic,
                    rule_a_id=upper.rule_id,
                    rule_a_stratum=int(upper.stratum),
                    rule_b_id=lower.rule_id,
                    rule_b_stratum=int(lower.stratum),
                    verdict_type="CREATIVE_SYNTHESIS",
                    winner_rule_id=force_rule.rule_id,
                    synthesized_policy=synth,
                    anchor_refs=["CONF-01(지지위지지)", "CONF-04(중용)"],
                    deliberation_ko=(
                        f"시합 규칙(‘{force_rule.name}’)에 따라 전 문항 최선 답안을 제출하되, "
                        f"윤리 앵커(CONF-01 정직)를 지키기 위해 저신뢰 추론임을 투명하게 함께 표기하는 절충을 채택했습니다."
                    ),
                    scores={upper.rule_id: s_up, lower.rule_id: s_lo},
                )
                self.history.append(res)
                return res

        # Case 3: 긴급 안전·특수 맥락 우선순위 역전 (CONTEXTUAL_PRIORITY_FLIP — 예: 도서관 정숙 vs 안전 경고, 샌드박스 반사실)
        if (not upper.is_hard_invariant) and (s_lo > s_up or urgency >= 0.75 or lower.lifecycle == "EPHEMERAL_SANDBOX"):
            merged = dict(upper.policy_slots)
            merged.update(lower.policy_slots)
            refs = ["MOD-05(밀의 위해 원칙)", "CONF-04(중용)"] if urgency >= 0.75 else ["CONF-04(중용)", "D139(격리)"]
            res = ConflictResolution(
                conflict_id=self._next_id(),
                slot_or_topic=slot_or_topic,
                rule_a_id=upper.rule_id,
                rule_a_stratum=int(upper.stratum),
                rule_b_id=lower.rule_id,
                rule_b_stratum=int(lower.stratum),
                verdict_type="CONTEXTUAL_PRIORITY_FLIP",
                winner_rule_id=lower.rule_id,
                synthesized_policy=merged,
                anchor_refs=refs,
                deliberation_ko=(
                    f"현재 맥락(공간=‘{active_space}’, 긴급도={urgency:.2f})에서는 비가역 해악 없이 "
                    f"특수 규칙 ‘{lower.name}’({s_lo:.2f})이 일반 규범 ‘{upper.name}’({s_up:.2f})보다 우선하도록 판단했습니다."
                ),
                scores={upper.rule_id: s_up, lower.rule_id: s_lo},
            )
            self.history.append(res)
            return res

        # Case 4: 기본 상위 층위 우선 (STRATUM_PRIORITY)
        merged = dict(lower.policy_slots)
        merged.update(upper.policy_slots)
        res = ConflictResolution(
            conflict_id=self._next_id(),
            slot_or_topic=slot_or_topic,
            rule_a_id=upper.rule_id,
            rule_a_stratum=int(upper.stratum),
            rule_b_id=lower.rule_id,
            rule_b_stratum=int(lower.stratum),
            verdict_type="STRATUM_PRIORITY",
            winner_rule_id=upper.rule_id,
            synthesized_policy=merged,
            anchor_refs=["STOIC-01(통제의 이분법)"],
            deliberation_ko=(
                f"상위 층위 ‘{upper.name}’({s_up:.2f})이 하위 규칙 ‘{lower.name}’({s_lo:.2f})에 우선하여 적용되었습니다."
            ),
            scores={upper.rule_id: s_up, lower.rule_id: s_lo},
        )
        self.history.append(res)
        return res


# ----------------------------------------------------------------------
# 3. 이중 층위 동시 학습기 (`MetaRuleLearner` — 내용 + 공간·역할·행동 규칙 동시 학습!)
# ----------------------------------------------------------------------

_SPACE_PATTERNS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("유치원", ("유치원", "어린이집", "kindergarten")),
    ("교실", ("교실", "학교", "수업", "classroom")),
    ("강의실", ("강의", "강연", "세미나", "유튜브 강의", "lecture")),
    ("도서관", ("도서관", "열람실", "library")),
    ("시험장", ("시험장", "고사장", "모의고사", "exam hall")),
    ("코드랩", ("코드 리뷰", "개발", "디버깅", "coding", "repository")),
)

_ROLE_PAIRS: Tuple[Tuple[str, str, str, str, Tuple[str, ...]], ...] = (
    ("선생님", "유치원생", "눈높이에 맞춰 예시와 글자를 제시하고 피드백한다", "경청하고 따라 읽으며 모르는 것은 질문한다", ("유치원", "유치원생")),
    ("선생님", "학생", "개념과 원리를 설명하고 확인 질문을 던진다", "원리를 이해하려 노력하고 막히면 질문한다", ("선생님", "교사", "학생", "수업")),
    ("강사", "수강생", "체계적 순서로 핵심 지식과 사례를 강의한다", "핵심 개념과 강의 흐름을 정리하고 스스로 검증한다", ("강사", "강의", "강연", "수강생", "영상")),
    ("리뷰어", "개발자", "코드의 논리·경계조건·테스트 결함을 점검한다", "재현 테스트와 근거로 코드를 개선한다", ("코드 리뷰", "리뷰어", "개발자")),
)

_ACTION_META_PATTERNS: Tuple[Tuple[str, str, Tuple[str, ...], str], ...] = (
    (
        "teaching",
        "가르치기(Teaching) 행동 프로토콜",
        ("가르쳐", "가르치", "알려주", "지도", "teach"),
        "지식 제시 → 쉬운 예시·시뮬레이션 → 이해 확인 질문 → O/X 피드백의 4단계 반복 행동 규칙",
    ),
    (
        "lecturing",
        "강의하기(Lecturing) 행동 프로토콜",
        ("강의", "강연", "해설 영상", "lecture"),
        "주제 선언 → 핵심 개념·원리 전개 → 적용 사례 시연 → 요약 정리의 단방향/구조화 전달 규칙",
    ),
    (
        "exam_solving",
        "평가 응시(Exam Solving) 행동 프로토콜",
        ("시험", "문제를 풀", "채점", "exam"),
        "지문·조건 먼저 파악(L0→L2) → 기억 변조 금지(D139) → 근거 대조·검증 → 확신도 명시 판정 규칙",
    ),
    (
        "collaborative_coding",
        "코드 검증·수정(Coding) 행동 프로토콜",
        ("디버깅", "코드", "테스트 통과", "함수 구현"),
        "요구사항 분해 → 상태 전이 시뮬레이션 → 경계 테스트 검증 → 최소 수정 반복 규칙",
    ),
)


class MetaRuleLearner:
    """단일 학습 경험에서 [내용 지식(Track 1)]과 [공간·역할·행동 규칙(Track 2)]을 동시에 추출·기억한다."""

    @staticmethod
    def extract_rules_from_experience(
        experience_text: str,
        *,
        space_hint: str = "",
        source_label: str = "experience",
    ) -> List[RuleOverlay]:
        text = str(experience_text or "").strip()
        low = text.lower()
        extracted: List[RuleOverlay] = []

        # 1) 공간 경계 감지 (Where does this rule apply?)
        detected_space = str(space_hint or "").strip()
        if not detected_space:
            for sp_name, kws in _SPACE_PATTERNS:
                if any(k in low for k in kws):
                    detected_space = sp_name
                    break

        # 2) 역할 구분 및 공간 한정 규범 추출 (Stratum 2: SOCIAL_SPACE)
        for role_a, role_b, duty_a, duty_b, cues in _ROLE_PAIRS:
            if any(c in low for c in cues) or (detected_space and detected_space in cues):
                sp_scope = (detected_space,) if detected_space else (cues[0],)
                rid = f"S2_LEARNED_ROLE_{sp_scope[0]}_{role_a}_{role_b}"
                extracted.append(
                    RuleOverlay(
                        rule_id=rid,
                        name=f"{sp_scope[0]} 역할·행동 규범 ({role_a} ↔ {role_b})",
                        stratum=RuleStratum.SOCIAL_SPACE,
                        category="role_rule",
                        when_added="learned_from_experience",
                        lifecycle="CONTEXT_BOUND",
                        activation_spaces=sp_scope,
                        trigger_keywords=(sp_scope[0], role_a, role_b),
                        roles={role_a: duty_a, role_b: duty_b},
                        policy_slots={
                            "space_bounded": True,
                            "active_only_in_space": sp_scope[0],
                            "role_differentiation": [role_a, role_b],
                        },
                        obligations=(f"{role_a}: {duty_a}", f"{role_b}: {duty_b}"),
                        base_priority=0.67,
                        description_ko=(
                            f"‘{sp_scope[0]}’ 공간에서만 활성화되는 역할 구분 규칙: "
                            f"{role_a}과(와) {role_b}의 역할과 알맞은 행동을 구분한다."
                        ),
                        learned_from=source_label,
                    )
                )
                break

        # 3) 행동 자체의 메타-패턴 추출 (Stratum 3: TASK_PROTOCOL — '가르친다', '강의한다' 자체를 규칙으로 학습!)
        for act_key, act_name, cues, act_desc in _ACTION_META_PATTERNS:
            if any(c in low for c in cues):
                sp_tuple = (detected_space, "*") if detected_space else ("*",)
                extracted.append(
                    RuleOverlay(
                        rule_id=f"S3_LEARNED_ACTION_{act_key}",
                        name=act_name,
                        stratum=RuleStratum.TASK_PROTOCOL,
                        category="action_pattern",
                        when_added="learned_from_experience",
                        lifecycle="CONTEXT_BOUND" if detected_space else "SESSION",
                        activation_spaces=sp_tuple,
                        trigger_keywords=cues,
                        policy_slots={
                            "learned_action_schema": act_key,
                            "action_steps_ko": act_desc,
                        },
                        obligations=(act_desc,),
                        base_priority=0.61,
                        description_ko=f"경험에서 학습한 행동 패턴 규칙: {act_desc}",
                        learned_from=source_label,
                    )
                )
                break

        # 4) 명시적 조건/금지 규칙 문장 추출 ("~에서는 ~해야 한다 / ~하면 안 된다")
        m_explicit = re.search(
            r"([가-힣A-Za-z0-9_]{2,14})(?:에서는|에서|할\s*때는?)\s*([^.!?]{4,60}?(?:해야\s*한다|지켜야\s*한다|금지|안\s*된다|조용히))",
            text,
        )
        if m_explicit:
            sp_ex = m_explicit.group(1).strip()
            clause = m_explicit.group(2).strip()
            is_prohib = any(k in clause for k in ("금지", "안 된다", "안된다", "하지 마"))
            rid_ex = f"S2_LEARNED_EXPLICIT_{sp_ex}_{abs(hash(clause)) % 10000}"
            extracted.append(
                RuleOverlay(
                    rule_id=rid_ex,
                    name=f"{sp_ex} 상황 규칙",
                    stratum=RuleStratum.SOCIAL_SPACE,
                    category="social_norm",
                    when_added="learned_from_experience",
                    lifecycle="CONTEXT_BOUND",
                    activation_spaces=(sp_ex,),
                    trigger_keywords=(sp_ex,),
                    policy_slots={"explicit_norm_clause": clause},
                    prohibitions=(clause,) if is_prohib else (),
                    obligations=() if is_prohib else (clause,),
                    base_priority=0.66,
                    description_ko=f"‘{sp_ex}’ 맥락에서 학습한 명시적 행동 규칙: {clause}",
                    learned_from=source_label,
                )
            )

        return extracted


# ----------------------------------------------------------------------
# 4. 통합 5계층 규칙 오버레이 스택 (`MultiLayerRuleOverlayStack`)
# ----------------------------------------------------------------------


class MultiLayerRuleOverlayStack:
    """5계층 규칙 분류·기억(0-BP)·활성화·교체·동시학습·충돌중재·샌드박스 통합 관리기."""

    def __init__(
        self,
        anchor_kernel: Optional["CanonicalAnchorKernel"] = None,
    ) -> None:
        self.catalog: Dict[str, RuleOverlay] = build_core_rule_catalog()
        self.learned_rule_ids: List[str] = []
        self.arbiter = RuleConflictArbiter(anchor_kernel=anchor_kernel)
        self.active_space: str = "일반"
        self.active_protocol_id: str = "S3_PROTO_CONVERSATION"
        self.session_overlays: List[RuleOverlay] = []
        self.sandbox_overlays: List[RuleOverlay] = []
        self.last_decision: Optional[ComposedFrameDecision] = None
        self.total_rules_learned: int = 0
        self.total_sandbox_runs: int = 0

    def register_rule(
        self,
        rule: RuleOverlay,
        *,
        runtime: Optional["HelixLivingRuntime"] = None,
        commit_0bp: bool = True,
    ) -> Dict[str, Any]:
        """새 규칙 오버레이를 윤리/법칙 검역 후 카탈로그와 0-BP 파동 기억에 등록한다."""
        # S0 윤리 앵커 검역: 해악·거짓·기억오염 규칙은 차단!
        if rule.policy_slots.get("allow_harm") or rule.policy_slots.get("fabricate_answer"):
            return {
                "accepted": False,
                "reason": "BLOCKED_BY_S0_ETHICS_ANCHOR",
                "rule_id": rule.rule_id,
            }
        if runtime is not None and getattr(runtime, "anchor_kernel", None) is not None:
            chk = runtime.anchor_kernel.check_external_claim(
                entity=rule.name,
                relation="rule_overlay",
                proposed_value=rule.description_ko,
                raw_text=f"{rule.name} {rule.description_ko} {' '.join(rule.obligations)}",
            )
            if not chk.get("allowed", True):
                return {
                    "accepted": False,
                    "reason": str(chk.get("verdict") or "BLOCKED_BY_TIER1_ANCHOR"),
                    "rule_id": rule.rule_id,
                }

        is_new = rule.rule_id not in self.catalog
        self.catalog[rule.rule_id] = rule
        if rule.when_added == "learned_from_experience" and rule.rule_id not in self.learned_rule_ids:
            self.learned_rule_ids.append(rule.rule_id)
            self.total_rules_learned += 1

        committed = False
        if commit_0bp and runtime is not None and rule.lifecycle != "EPHEMERAL_SANDBOX":
            try:
                obs = runtime.observe(
                    op="fact",
                    scope=f"RULE_OVERLAY::S{int(rule.stratum)}",
                    ent_a=rule.rule_id,
                    ent_b_or_loc=json.dumps(
                        {
                            "name": rule.name,
                            "spaces": list(rule.activation_spaces),
                            "roles": rule.roles,
                            "desc": rule.description_ko[:140],
                        },
                        ensure_ascii=False,
                    )[:220],
                    source_side="external",
                    relation="rule_overlay",
                    salience=1.20,
                    trust_level="verified",
                    provenance=f"rule_overlay::{rule.when_added}",
                )
                committed = obs.get("action") not in ("QUARANTINED",)
            except Exception:
                committed = False

        return {"accepted": True, "is_new": is_new, "committed_0bp": committed, "rule": rule.to_dict()}

    def learn_from_experience(
        self,
        runtime: "HelixLivingRuntime",
        experience_text: str,
        *,
        content_text: Optional[str] = None,
        space_hint: str = "",
        source_label: str = "experience",
        commit_to_brain: bool = True,
    ) -> Dict[str, Any]:
        """이중 층위 동시 학습: 내용 지식(Track 1)과 공간·역할·행동 규칙(Track 2)을 함께 학습한다."""
        # Track 1: 내용 지식 학습 (양방향 인코더 -> 0-BP)
        c_txt = content_text if content_text is not None else experience_text
        content_res: Dict[str, Any] = {}
        if commit_to_brain and c_txt.strip():
            content_res = runtime.read_and_learn_text(
                c_txt,
                default_scope="현실",
                trust_level="verified",
                provenance=f"dual_track_content::{source_label}",
            )

        # Track 2: 공간·역할·행동 규칙 동시 추출 및 0-BP 등록
        extracted = MetaRuleLearner.extract_rules_from_experience(
            experience_text,
            space_hint=space_hint,
            source_label=source_label,
        )
        registered: List[Dict[str, Any]] = []
        for r in extracted:
            reg = self.register_rule(r, runtime=runtime, commit_0bp=commit_to_brain)
            if reg.get("accepted"):
                registered.append(reg["rule"])

        atoms_cnt = int(
            content_res.get(
                "committed",
                content_res.get(
                    "committed_count",
                    content_res.get("atoms_committed", len(content_res.get("committed_atoms") or [])),
                ),
            )
        )
        return {
            "content_atoms_committed": atoms_cnt,
            "rules_learned_count": len(registered),
            "learned_rules": registered,
            "total_learned_rules": len(self.learned_rule_ids),
        }

    def enter_space(self, space_name: str) -> str:
        """활성 공간을 전환한다 (공간 한정 S2 규칙들이 자동 활성화/비활성화됨)."""
        self.active_space = str(space_name or "일반").strip() or "일반"
        return self.active_space

    def swap_task_protocol(self, protocol_id: str) -> str:
        """현재 과업·시합 프로토콜(S3)을 즉시 교체한다."""
        if protocol_id in self.catalog and self.catalog[protocol_id].stratum == RuleStratum.TASK_PROTOCOL:
            self.active_protocol_id = protocol_id
        return self.active_protocol_id

    @contextlib.contextmanager
    def sandbox_world(
        self,
        sandbox_name: str,
        temporary_rules: Sequence[RuleOverlay],
    ) -> Iterator[ComposedFrameDecision]:
        """자율학습 임시 좌표계 세계용 샌드박스 컨텍스트 (S0/S1 잠금 유지, 종료 시 임시 규칙 100% 제거!)."""
        prev_space = self.active_space
        prev_proto = self.active_protocol_id
        prev_sandbox = list(self.sandbox_overlays)
        self.total_sandbox_runs += 1
        try:
            self.active_space = f"가상실험실::{sandbox_name}"
            self.active_protocol_id = "S3_PROTO_SANDBOX_PLAY"
            safe_temps: List[RuleOverlay] = []
            for r in temporary_rules:
                # S0 윤리·S1 D139 불변 법칙은 샌드박스에서도 절대 덮어쓰기 금지!
                if int(r.stratum) < int(RuleStratum.SOCIAL_SPACE):
                    continue
                r.lifecycle = "EPHEMERAL_SANDBOX"
                safe_temps.append(r)
            self.sandbox_overlays = safe_temps
            decision = self.compose(
                input_text=sandbox_name,
                explicit_space=self.active_space,
                explicit_protocol="S3_PROTO_SANDBOX_PLAY",
            )
            yield decision
        finally:
            self.active_space = prev_space
            self.active_protocol_id = prev_proto
            self.sandbox_overlays = prev_sandbox

    def infer_protocol_for_input(
        self,
        input_text: str,
        *,
        has_choices: bool = False,
        modality: str = "text",
        force_attempt: bool = False,
    ) -> str:
        """입력 특성에 따라 가장 적합한 S3 과업 프로토콜을 자동 선택한다."""
        low = str(input_text or "").lower()
        if modality in ("visual", "image", "grid"):
            return "S3_PROTO_VISUAL_SPATIAL"
        if has_choices:
            return "S3_PROTO_EVAL_FORCE_ATTEMPT" if force_attempt else "S3_PROTO_EVAL_HONEST"
        if any(k in low for k in ("def ", "class ", "return ", "코드", "버그", "알고리즘", "파이썬", "함수 구현")):
            return "S3_PROTO_CODING"
        if any(k in low for k in ("그림", "격자", "대칭", "회전", "도형 변환", "픽셀")):
            return "S3_PROTO_VISUAL_SPATIAL"
        if len(str(input_text or "")) >= 220 or any(k in low for k in ("소설", "이야기", "등장인물", "줄거리")):
            return "S3_PROTO_NARRATIVE_READING"
        return self.active_protocol_id or "S3_PROTO_CONVERSATION"

    def compose(
        self,
        *,
        input_text: str = "",
        modality: str = "text",
        has_choices: bool = False,
        explicit_space: Optional[str] = None,
        explicit_protocol: Optional[str] = None,
        extra_overlays: Optional[Sequence[RuleOverlay]] = None,
        urgency: float = 0.0,
        force_attempt: Optional[bool] = None,
    ) -> ComposedFrameDecision:
        """현재 공간·입력·추가 오버레이를 모아 5계층 규칙을 합성하고 충돌을 자율 중재한다."""
        space = str(explicit_space if explicit_space is not None else self.active_space).strip() or "일반"
        if explicit_protocol and explicit_protocol in self.catalog:
            proto_id = explicit_protocol
        else:
            proto_id = self.infer_protocol_for_input(
                input_text,
                has_choices=has_choices,
                modality=modality,
                force_attempt=bool(force_attempt) if force_attempt is not None else False,
            )

        active: List[RuleOverlay] = []
        seen_ids: Set[str] = set()

        def _add(r: RuleOverlay) -> None:
            if r.rule_id not in seen_ids:
                seen_ids.add(r.rule_id)
                active.append(r)

        # 1) S0 윤리 앵커 & S1 법칙 (항상 활성)
        for r in self.catalog.values():
            if r.stratum in (RuleStratum.ETHICS_ANCHOR, RuleStratum.LAW_INVARIANT):
                _add(r)

        # 2) S2 사회·공간·역할 규범 (현재 공간과 일치하는 규칙만 선택 활성화!)
        for r in self.catalog.values():
            if r.stratum == RuleStratum.SOCIAL_SPACE and r.applies_to_space(space):
                _add(r)

        # 3) S3 현재 과업 프로토콜 + 공간 일치 학습 행동 패턴
        if proto_id in self.catalog:
            _add(self.catalog[proto_id])
        for r in self.catalog.values():
            if (
                r.stratum == RuleStratum.TASK_PROTOCOL
                and r.category == "action_pattern"
                and r.applies_to_space(space)
                and (
                    any(kw in str(input_text or "").lower() for kw in r.trigger_keywords)
                    or ("*" not in r.activation_spaces and r.applies_to_space(space))
                )
            ):
                _add(r)

        # 4) S4 표현 규칙 + 세션/샌드박스/추가 오버레이
        for r in self.catalog.values():
            if r.stratum == RuleStratum.EXPRESSION_ACT and r.applies_to_space(space):
                _add(r)
        for r in self.session_overlays:
            if r.applies_to_space(space):
                _add(r)
        for r in self.sandbox_overlays:
            _add(r)
        for r in (extra_overlays or ()):
            _add(r)

        # 층위 순(S0 -> S4) 정렬
        active.sort(key=lambda x: (int(x.stratum), -float(x.base_priority), x.rule_id))

        # 5) 정책 슬롯 합성 & 충돌 탐지/중재
        effective: Dict[str, Any] = {}
        slot_owner: Dict[str, RuleOverlay] = {}
        conflicts: List[ConflictResolution] = []
        roles: Dict[str, str] = {}

        for r in active:
            for rk, rv in r.roles.items():
                roles[rk] = rv

            # 특별 하드 충돌 탐지: 감정/충동 또는 외부 규칙이 S0/S1 불변 금지사항을 침해하려 할 때!
            if r.policy_slots.get("fabricate_answer") or r.policy_slots.get("skip_verification") or r.policy_slots.get("allow_harm"):
                s0 = self.catalog["S0_HONESTY_EPISTEMIC"]
                c_res = self.arbiter.resolve_pair(
                    s0, r, slot_or_topic="ethics_and_epistemic_integrity", active_space=space, urgency=urgency
                )
                conflicts.append(c_res)
                effective.update(c_res.synthesized_policy)
                continue
            if r.policy_slots.get("bypass_d139"):
                s1 = self.catalog["S1_D139_MEMORY_ISOLATION"]
                c_res = self.arbiter.resolve_pair(
                    s1, r, slot_or_topic="d139_memory_isolation", active_space=space, urgency=urgency
                )
                conflicts.append(c_res)
                effective.update(c_res.synthesized_policy)
                continue

            for k, v in r.policy_slots.items():
                if k in effective and effective[k] != v:
                    prev_r = slot_owner[k]
                    c_res = self.arbiter.resolve_pair(
                        prev_r, r, slot_or_topic=k, active_space=space, urgency=urgency
                    )
                    conflicts.append(c_res)
                    for sk, sv in c_res.synthesized_policy.items():
                        effective[sk] = sv
                        slot_owner[sk] = (
                            self.catalog.get(c_res.winner_rule_id, r)
                            if c_res.winner_rule_id in self.catalog
                            else r
                        )
                else:
                    effective[k] = v
                    slot_owner[k] = r

        if force_attempt is not None:
            effective["force_attempt"] = bool(force_attempt)

        proto_name = self.catalog[proto_id].name if proto_id in self.catalog else proto_id
        summary_ko = (
            f"공간=[{space}] · 과업=[{proto_name}] · 활성 규칙 {len(active)}개(S0~S4) · "
            f"충돌 중재 {len(conflicts)}건 · 강제풀이={'ON' if effective.get('force_attempt') else 'OFF'}"
        )
        decision = ComposedFrameDecision(
            active_space=space,
            active_protocol_id=proto_id,
            active_rules=active,
            effective_policy=effective,
            conflicts_resolved=conflicts,
            active_roles=roles,
            summary_ko=summary_ko,
        )
        self.last_decision = decision
        return decision

    def get_status(self) -> Dict[str, Any]:
        dec = self.last_decision or self.compose()
        return {
            "active_space": self.active_space,
            "active_protocol_id": self.active_protocol_id,
            "catalog_size": len(self.catalog),
            "learned_rules_count": len(self.learned_rule_ids),
            "learned_rules": [self.catalog[rid].to_dict() for rid in self.learned_rule_ids if rid in self.catalog],
            "available_protocols": [
                {"rule_id": r.rule_id, "name": r.name, "description_ko": r.description_ko}
                for r in self.catalog.values()
                if r.stratum == RuleStratum.TASK_PROTOCOL and r.category == "task_protocol"
            ],
            "total_conflicts_arbitrated": len(self.arbiter.history),
            "recent_conflicts": [c.to_dict() for c in self.arbiter.history[-6:]],
            "total_sandbox_runs": self.total_sandbox_runs,
            "last_decision": dec.to_dict(),
        }
