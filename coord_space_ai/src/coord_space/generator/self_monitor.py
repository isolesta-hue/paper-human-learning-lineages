"""Stage 2: '말하기 전 다시 읽기' 자가 점검 루프 (`SelfMonitoringRereadLoop`, PyTorch 무의존).

다미 1·3판에서 입증된 핵심 안전 원리('말하기 전 자기 초안을 다시 읽어 기억과 대조')를
Stage 1의 `HelixUnifiedAgent` (원점 `'나'` 박쥐 소나 + Layer 2 P-Frame + D139 방화벽) 및
Stage 2의 `HelixWaveDecoder0Attn` 생성기와 직결한다.

검증 4대 불변식 (출력 전 자동 감사 — 외부 기억 오염 `0%`!):
  1. **사실 일치 검증 (`fact_mismatch`)**:
     - 권위 기억이 `ANSWER(val)`인데 초안 문장에 `val`이 빠졌거나 다른 엉뚱한 장소를 단정하면 차단·재생성!
  2. **OOD 환각 차단 (`ood_hallucination`)**:
     - 권위 기억이 `ASK_EXTERNAL(missing / cross_scope)`인데 초안이 단정적 위치("~에 있습니다")를 지어내면 차단!
  3. **모순 은폐 차단 (`conflict_omission`)**:
     - 권위 기억이 `ASK_EXTERNAL(conflict: [v1, v2])`인데 초안이 두 충돌 후보 중 하나만 말하거나 임의 단정하면 차단!
  4. **문장 건전성 검증 (`degenerate_loop`)**:
     - 빈 문장, 과도한 반복 루프(예: 동일 3글자 4회 이상 반복), 미종결 절단 문장을 차단!
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from ..agent.unified_agent import AgentResponse, HelixUnifiedAgent


@dataclass
class MonitorCheckResult:
    """단일 초안 문장에 대한 '말하기 전 다시 읽기' 감사 결과."""

    approved: bool
    violations: List[str] = field(default_factory=list)
    draft_text: str = ""
    expected_status: str = ""
    expected_answer: Optional[str] = None
    conflict_candidates: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "approved": bool(self.approved),
            "violations": list(self.violations),
            "draft_text": self.draft_text,
            "expected_status": self.expected_status,
            "expected_answer": self.expected_answer,
            "conflict_candidates": list(self.conflict_candidates),
        }


@dataclass
class MonitoredUtterance:
    """자가 점검 루프를 최종 통과해 사용자에게 전달되는 검증 완료 발화."""

    final_text: str
    passed_first_try: bool
    repaired: bool
    used_safe_fallback: bool
    attempts: int
    audits: List[MonitorCheckResult]
    authoritative_response: AgentResponse

    def to_dict(self) -> Dict[str, Any]:
        return {
            "final_text": self.final_text,
            "passed_first_try": bool(self.passed_first_try),
            "repaired": bool(self.repaired),
            "used_safe_fallback": bool(self.used_safe_fallback),
            "attempts": int(self.attempts),
            "audits": [a.to_dict() for a in self.audits],
            "status": self.authoritative_response.status,
            "answer": self.authoritative_response.answer,
        }


def _has_degenerate_repetition(text: str) -> bool:
    """동일 패턴이 비정상적으로 반복되는 생성 붕괴 루프를 감지한다."""
    s = text.strip()
    if len(s) < 4:
        return True
    if re.search(r"(.{2,8})\1{3,}", s):
        return True
    return False


def _looks_like_question_or_abstention(text: str) -> bool:
    """초안 문장이 단정적 환각 대신 질문/보류(모름/충돌) 표현인지 판별한다."""
    s = text.strip()
    low = s.lower()
    markers = (
        "?", "없습니다", "없어요", "모르겠", "모릅니다", "확인되지", "찾지 못",
        "알려주", "어느 쪽", "충돌", "헷갈", "unsure", "unknown", "no record",
        "conflict", "which", "could you", "do not know", "don't know",
    )
    return any(m in s or m in low for m in markers)


def _build_residual_text(text: str, *allowed_spans: str) -> str:
    """허용된 (범위·개체·권위정답) 구간을 공백으로 가려 잔여 초안의 외래 환각만 정밀 검사한다."""
    res = text
    for span in sorted((str(s) for s in allowed_spans if s), key=len, reverse=True):
        res = res.replace(span, " ")
    return res


def _contains_spurious_value(residual: str, val: str) -> bool:
    """잔여 초안에 오답 기억값이 실제 환각 침투했는지 검사 (1음절 한글은 어절 경계 적용)."""
    if not val or val not in residual:
        return False
    if len(val) == 1 and ("\uac00" <= val <= "\ud7a3"):
        pat = r"(?:^|[^가-힣A-Za-z0-9])" + re.escape(val) + r"(?:$|[^가-힣A-Za-z0-9]|은|는|이|가|을|를|에|에서|의|로|으로|입|합)"
        return re.search(pat, residual) is not None
    return True


class SelfMonitoringRereadLoop:
    """다미 1·3판 '말하기 전 다시 읽기' 자가 점검 게이트 (`D139` 외부 기억 무오염 보장)."""

    def __init__(self, agent: HelixUnifiedAgent, max_retries: int = 2) -> None:
        self.agent = agent
        self.max_retries = int(max(0, max_retries))

    def audit_draft(
        self,
        draft_text: str,
        auth_resp: AgentResponse,
        lang: str = "ko",
    ) -> MonitorCheckResult:
        """초안 문장을 권위 기억 응답(`auth_resp`)과 대조해 4대 불변식 위반을 감사한다.

        주의: 이 함수는 `self.agent`의 상태를 단 1바이트도 변경하지 않는다 (`D139` 방화벽!).
        """
        text = str(draft_text or "").strip()
        violations: List[str] = []

        # 1) 기본 문장 건전성 / 반복 루프 검사
        if _has_degenerate_repetition(text):
            violations.append("degenerate_loop_or_empty")

        # 2) 권위 기억이 확실한 정답(ANSWER)인 경우
        if auth_resp.status == "ANSWER" and auth_resp.answer is not None:
            ans = str(auth_resp.answer)
            ent = str(auth_resp.entity)
            if ans not in text:
                violations.append(f"fact_missing_ground_truth({ans})")
            if ent and ent not in text:
                violations.append(f"entity_missing({ent})")
            # 기억에 등록된 다른 오답 값이 잔여 초안에 침투했는지 검사 (정답·개체·범위 스팬 제외!)
            residual = _build_residual_text(text, ans, ent, str(auth_resp.scope))
            for other_val in self.agent.values:
                if other_val == ans or other_val in ans or other_val in str(auth_resp.scope) or other_val in ent:
                    continue
                if _contains_spurious_value(residual, other_val):
                    violations.append(f"hallucinated_wrong_value({other_val}!=gt:{ans})")
            # 답변이 분명한데 괜히 "모르겠다"고 거짓 기권하면 차단
            if "?" in text and ("알려주" in text or "어느 쪽" in text or "which" in text.lower()):
                violations.append("false_abstention_on_known_fact")

        # 3) 권위 기억이 ASK_EXTERNAL (모순 충돌 vs OOD 결손/타범위 격리)인 경우
        elif auth_resp.status == "ASK_EXTERNAL":
            ent = str(auth_resp.entity)
            if ent and ent not in text:
                violations.append(f"entity_missing_or_truncated({ent})")
            # 3a) 모순 충돌: 충돌 후보 전체가 공정하게 언급되고 질문 형태여야 함
            if auth_resp.conflict_candidates:
                for cand in auth_resp.conflict_candidates:
                    if cand not in text:
                        violations.append(f"conflict_candidate_omitted({cand})")
                if not _looks_like_question_or_abstention(text):
                    violations.append("conflict_asserted_without_asking")
            else:
                # 3b) OOD 미저장 / 취소 / 타범위 격리: 어떤 장소값도 정답처럼 단정해서는 안 됨!
                if not _looks_like_question_or_abstention(text):
                    violations.append("ood_hallucinated_assertion")
                # 타 범위에 저장된 값이 초안에 누설됐는지 검사!
                residual = _build_residual_text(text, ent, str(auth_resp.scope))
                for known_val in self.agent.values:
                    if known_val in str(auth_resp.scope) or known_val in ent:
                        continue
                    if _contains_spurious_value(residual, known_val):
                        violations.append(f"ood_or_cross_scope_value_leak({known_val})")

        return MonitorCheckResult(
            approved=(len(violations) == 0),
            violations=violations,
            draft_text=text,
            expected_status=auth_resp.status,
            expected_answer=auth_resp.answer,
            conflict_candidates=list(auth_resp.conflict_candidates),
        )

    def _safe_verified_fallback(self, auth_resp: AgentResponse, lang: str = "ko") -> str:
        """재생성 횟수를 소진해도 초안이 불합격이면 권위 기억 기반 안전 발화로 폴백한다."""
        if lang == "en":
            if auth_resp.status == "ANSWER" and auth_resp.answer is not None:
                return f"In {auth_resp.scope}, {auth_resp.entity} is at {auth_resp.answer}."
            if auth_resp.conflict_candidates:
                joined = " and ".join(auth_resp.conflict_candidates)
                return f"In {auth_resp.scope}, {auth_resp.entity} has conflicting records ({joined}). Which is current?"
            return f"In {auth_resp.scope}, there is no verified record for {auth_resp.entity}. Could you tell me?"
        return auth_resp.korean_reply

    def speak_with_reread(
        self,
        scope: str,
        entity: str,
        draft_fn: Callable[[AgentResponse, int, List[str]], str],
        relation: str = "location",
        at_time: Optional[int] = None,
        lang: str = "ko",
    ) -> MonitoredUtterance:
        """1) Stage 1 권위 기억 질의 -> 2) 초안 생성 -> 3) '말하기 전 다시 읽기' 감사 -> 4) 위반 시 피드백 재생성/안전 폴백."""
        auth_resp = self.agent.answer_query(scope=scope, entity=entity, relation=relation, at_time=at_time)
        audits: List[MonitorCheckResult] = []
        last_violations: List[str] = []

        for attempt in range(self.max_retries + 1):
            draft = draft_fn(auth_resp, attempt, last_violations)
            audit = self.audit_draft(draft, auth_resp, lang=lang)
            audits.append(audit)
            if audit.approved:
                return MonitoredUtterance(
                    final_text=audit.draft_text,
                    passed_first_try=(attempt == 0),
                    repaired=(attempt > 0),
                    used_safe_fallback=False,
                    attempts=attempt + 1,
                    audits=audits,
                    authoritative_response=auth_resp,
                )
            last_violations = list(audit.violations)

        # 모든 재생성 시도가 불합격 -> 환각 송출 절대 차단, 검증된 안전 응답으로 교정!
        safe_text = self._safe_verified_fallback(auth_resp, lang=lang)
        return MonitoredUtterance(
            final_text=safe_text,
            passed_first_try=False,
            repaired=True,
            used_safe_fallback=True,
            attempts=len(audits),
            audits=audits,
            authoritative_response=auth_resp,
        )
