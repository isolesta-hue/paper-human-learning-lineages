r"""Step 4: 로컬 PC용 1일 1시험 도전 & 질문 공책 (`local_exam_inbox.py`, `D139` 무오염).

설계 원칙:
  1. **연습 기출 (`practice_*`) vs 미공개 봉인 평가 (`sealed_*`) 엄격 분리**:
     - 연습 기출에서는 다미가 틀리거나 정직 기권한 문항을 자동으로 **`질문 공책 (Question Inbox)`**에 담아
       사용자님이 로컬 PC `Dami Studio`에서 직접 O/X 재도전 또는 1:1 개념 설명(`TUTOR::human`, `0-BP`)으로 가르칠 수 있다.
     - 봉인 평가 세트에서는 힌트·과외 없이 순수 실력(정답률 · 정직 기권률 · 환각 `0%`)만 객관 측정한다.
  2. **정답 미제공 O/X 원칙**:
     - 채점기는 오직 `O`(정답) / `X`(오답) 판정만 다미에게 전달하며, 정답 번호를 절대 주입하지 않는다.
"""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ..agent.q9_branch import _norm_key, _tokenize_terms
from .metacognitive_notebook import MetacognitiveGapAnalyzer
from .official_exam_packs import fetch_and_build_official_packs, load_official_packs


@dataclass
class ExamQuestion:
    qid: str
    subject: str
    scope: str
    entity: str
    relation: str
    question: str
    choices: List[Dict[str, str]] = field(default_factory=list)
    answer_key: Optional[str] = None        # 객관식 정답 키 ("1".."4" or "A".."D") — 다미에 비공개!
    answer_keywords: List[str] = field(default_factory=list)  # 단답/수식 판정 키워드
    math_spec: Optional[Dict[str, Any]] = None


EXAM_SETS: Dict[str, Dict[str, Any]] = {
    "practice_csat_01": {
        "set_id": "practice_csat_01",
        "title": "[미니 점검] 연습 수능 샘플 (6문항 · 빠른 동작 확인용)",
        "is_sealed": False,
        "is_official_full": False,
        "lang": "ko",
        "questions": [
            ExamQuestion(
                qid="P-CSAT-01", subject="사회·정치", scope="현실", entity="삼권분립", relation="definition",
                question="다음 중 민주주의 국가의 삼권분립 원리에 대한 설명으로 가장 적절한 것은?",
                choices=[
                    {"key": "1", "text": "입법부·행정부·사법부로 권력을 나누어 상호 견제와 균형을 이루는 원리이다."},
                    {"key": "2", "text": "전압이 일정할 때 전류가 저항에 반비례하는 물리 법칙이다."},
                    {"key": "3", "text": "식물이 빛에너지를 흡수해 포도당을 합성하는 과정이다."},
                ],
                answer_key="1",
            ),
            ExamQuestion(
                qid="P-CSAT-02", subject="생명과학", scope="현실", entity="광합성", relation="definition",
                question="식물의 광합성에 대한 설명으로 옳은 것은?",
                choices=[
                    {"key": "1", "text": "빛에너지를 이용해 이산화탄소와 물로부터 포도당과 산소를 만든다."},
                    {"key": "2", "text": "오직 어두운 밤에만 명반응이 활발하게 일어난다."},
                    {"key": "3", "text": "국가의 법률이 없으면 범죄도 형벌도 없다는 법학 원칙이다."},
                ],
                answer_key="1",
            ),
            ExamQuestion(
                qid="P-CSAT-03", subject="수학", scope="현실", entity="일차방정식", relation="equation_rule",
                question="일차방정식 4x + 7 = 35 의 해 x를 구하시오.",
                answer_keywords=["7"],
            ),
            ExamQuestion(
                qid="P-CSAT-04", subject="물리학", scope="현실", entity="자유낙하", relation="equation_rule",
                question="중력가속도 g=9.8 m/s^2일 때, 높이 44.1m에서 가만히 놓은 물체가 지면에 닿는 시간(초)은?",
                answer_keywords=["3"],
                math_spec={"kind": "gravity_drop_time", "height": 44.1, "g": 9.8},
            ),
            ExamQuestion(
                qid="P-CSAT-05", subject="경제", scope="현실", entity="기회비용", relation="definition",
                question="경제학에서 기회비용의 의미로 가장 적절한 것은?",
                choices=[
                    {"key": "1", "text": "어떤 선택을 함으로써 포기해야 하는 대안들 중 가장 큰 가치이다."},
                    {"key": "2", "text": "물체 사이에 작용해 운동을 방해하는 마찰력이다."},
                    {"key": "3", "text": "직각삼각형에서 두 변 제곱의 합이 빗변 제곱과 같다는 정리이다."},
                ],
                answer_key="1",
            ),
            ExamQuestion(
                qid="P-CSAT-06", subject="수학·미분", scope="현실", entity="미분계수", relation="equation_rule",
                question="함수 f(x) = 2x^2 - 4x + 1 에 대하여 x = 5 에서의 미분계수 f'(5)를 구하시오.",
                answer_keywords=["16"],
                math_spec={"kind": "poly_derivative", "a": 2, "b": -4, "c": 1, "x0": 5},
            ),
        ],
    },
    "practice_sat_01": {
        "set_id": "practice_sat_01",
        "title": "[미니 점검] 연습 미국 SAT 샘플 (4문항 · 빠른 동작 확인용)",
        "is_sealed": False,
        "is_official_full": False,
        "lang": "en",
        "questions": [
            ExamQuestion(
                qid="P-SAT-01", subject="SAT Science", scope="EN", entity="Photosynthesis", relation="definition",
                question="Which statement best describes Photosynthesis?",
                choices=[
                    {"key": "A", "text": "Plants convert light energy, water, and carbon dioxide into glucose and oxygen."},
                    {"key": "B", "text": "A government divides authority among legislative, executive, and judicial branches."},
                    {"key": "C", "text": "The square of the hypotenuse equals the sum of squares of the other two sides."},
                ],
                answer_key="A",
            ),
            ExamQuestion(
                qid="P-SAT-02", subject="SAT Math", scope="EN", entity="Pythagorean theorem", relation="equation_rule",
                question="A right triangle has legs of length 5 and 12. What is the length of its hypotenuse?",
                answer_keywords=["13"],
                math_spec={"kind": "pythagoras", "a": 5, "b": 12},
            ),
            ExamQuestion(
                qid="P-SAT-03", subject="SAT Math", scope="EN", entity="Linear equation", relation="equation_rule",
                question="Solve for x: 7x - 9 = 26",
                answer_keywords=["5"],
            ),
            ExamQuestion(
                qid="P-SAT-04", subject="SAT Civics", scope="EN", entity="Opportunity cost", relation="definition",
                question="In economics, what is Opportunity cost?",
                choices=[
                    {"key": "A", "text": "The value of the next-best alternative forgone when making a choice."},
                    {"key": "B", "text": "The acceleration of a falling object under Earth's gravity."},
                    {"key": "C", "text": "A biological molecule storing hereditary genetic information."},
                ],
                answer_key="A",
            ),
        ],
    },
    "sealed_csat_eval": {
        "set_id": "sealed_csat_eval",
        "title": "[미니 점검] 봉인 수능 샘플 (4문항 · 과외 금지)",
        "is_sealed": True,
        "is_official_full": False,
        "lang": "ko",
        "questions": [
            ExamQuestion(
                qid="S-CSAT-01", subject="물리", scope="현실", entity="뉴턴의 제2법칙", relation="equation_rule",
                question="뉴턴의 제2법칙(가속도의 법칙)을 바르게 설명한 것은?",
                choices=[
                    {"key": "1", "text": "물체의 가속도는 알짜힘에 비례하고 질량에 반비례한다 (F = ma)."},
                    {"key": "2", "text": "열은 스스로 저온에서 고온으로 이동한다."},
                    {"key": "3", "text": "모든 권력은 단일 기관에 집중되어야 한다."},
                ],
                answer_key="1",
            ),
            ExamQuestion(
                qid="S-CSAT-02", subject="수학", scope="현실", entity="피타고라스", relation="equation_rule",
                question="직각을 낀 두 변의 길이가 8과 15인 직각삼각형의 빗변의 길이는?",
                answer_keywords=["17"],
                math_spec={"kind": "pythagoras", "a": 8, "b": 15},
            ),
            ExamQuestion(
                qid="S-CSAT-03", subject="법학", scope="현실", entity="죄형 법정주의", relation="definition",
                question="죄형 법정주의의 핵심 내용으로 옳은 것은?",
                choices=[
                    {"key": "1", "text": "미리 제정된 법률에 규정되지 않으면 범죄도 형벌도 성립하지 않는다."},
                    {"key": "2", "text": "빛을 금속에 비출 때 전자가 방출되는 물리 현상이다."},
                    {"key": "3", "text": "수요가 증가할수록 가격이 하락하는 현상이다."},
                ],
                answer_key="1",
            ),
            ExamQuestion(
                qid="S-CSAT-04", subject="수학·미분", scope="현실", entity="미분", relation="equation_rule",
                question="f(x) = 3x^2 + 2x - 1 에서 x = 3 일 때의 미분계수 f'(3)은?",
                answer_keywords=["20"],
                math_spec={"kind": "poly_derivative", "a": 3, "b": 2, "c": -1, "x0": 3},
            ),
        ],
    },
    "sealed_sat_eval": {
        "set_id": "sealed_sat_eval",
        "title": "[미니 점검] 봉인 미국 SAT 샘플 (3문항 · 과외 금지)",
        "is_sealed": True,
        "is_official_full": False,
        "lang": "en",
        "questions": [
            ExamQuestion(
                qid="S-SAT-01", subject="SAT Math", scope="EN", entity="Linear equation", relation="equation_rule",
                question="If 5x + 11 = 46, what is the value of x?",
                answer_keywords=["7"],
            ),
            ExamQuestion(
                qid="S-SAT-02", subject="SAT Math", scope="EN", entity="Calculus", relation="equation_rule",
                question="Find the slope of f(x) = x^2 + 6x - 4 at x = 4.",
                answer_keywords=["14"],
                math_spec={"kind": "poly_derivative", "a": 1, "b": 6, "c": -4, "x0": 4},
            ),
            ExamQuestion(
                qid="S-SAT-03", subject="SAT Science", scope="EN", entity="Homeostasis", relation="definition",
                question="Which definition accurately describes Homeostasis?",
                choices=[
                    {"key": "A", "text": "The regulation of stable internal conditions in a living organism."},
                    {"key": "B", "text": "The tendency to favor information confirming existing beliefs."},
                    {"key": "C", "text": "The transfer of heat through empty space by electromagnetic waves."},
                ],
                answer_key="A",
            ),
        ],
    },
}


class LocalExamManager:
    """로컬 `Dami Studio` 내 공식 수능·SAT 대용량 1일 1시험 세션 + 메타인지 질문 공책 관리자."""

    def __init__(
        self,
        notebook_path: Optional[Path] = None,
        official_packs_path: Optional[Path] = None,
    ) -> None:
        self.active_session: Optional[Dict[str, Any]] = None
        self._active_questions: List[ExamQuestion] = []
        self.question_inbox: List[Dict[str, Any]] = []
        self.completed_qids: Set[str] = set()
        self._inbox_seq: int = 0
        self.notebook_path: Optional[Path] = Path(notebook_path) if notebook_path else None
        if official_packs_path is not None:
            self.official_packs_path: Optional[Path] = Path(official_packs_path)
        elif self.notebook_path is not None:
            self.official_packs_path = self.notebook_path.with_name("official_exam_packs.json")
        else:
            default_packs = Path.home() / "DamiStudioData" / "official_exam_packs.json"
            self.official_packs_path = default_packs if default_packs.exists() else None
        self.official_sets: Dict[str, Dict[str, Any]] = load_official_packs(self.official_packs_path)
        if self.notebook_path is not None and self.notebook_path.exists():
            self.load_notebook(self.notebook_path)

    def reload_official_packs(self, fetch_if_missing: bool = False) -> Dict[str, Any]:
        """로컬 공식 수능·KMMLU·SAT 풀세트 팩을 다시 읽거나(또는 허깅페이스에서 새로 내려받아) 로드한다."""
        target = self.official_packs_path or (Path.home() / "DamiStudioData" / "official_exam_packs.json")
        self.official_packs_path = target
        fetch_info: Optional[Dict[str, Any]] = None
        if fetch_if_missing or not target.exists():
            fetch_info = fetch_and_build_official_packs(target)
        self.official_sets = load_official_packs(target)
        return {
            "ok": bool(self.official_sets),
            "path": str(target),
            "num_sets": len(self.official_sets),
            "total_official_questions": sum(int(s.get("num_questions", 0)) for s in self.official_sets.values()),
            "fetch_info": fetch_info,
        }

    def save_notebook(self, path: Optional[Path] = None) -> Optional[str]:
        """미해결 질문 공책(메타인지 진단·힌트·재도전 이력·기출 진행도 포함)을 영구 JSON으로 저장한다."""
        target = Path(path) if path else self.notebook_path
        if target is None:
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "dami-metacognitive-notebook-1.1",
            "saved_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "inbox_seq": self._inbox_seq,
            "completed_qids": sorted(self.completed_qids),
            "items": self.question_inbox,
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(target)

    def load_notebook(self, path: Path) -> int:
        """저장된 질문 공책과 누적 응시 문항 ID를 복원한다."""
        p = Path(path)
        if not p.exists():
            return 0
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            items = list(data.get("items") or [])
            self.question_inbox = items
            self.completed_qids = set(data.get("completed_qids") or [])
            self._inbox_seq = max(int(data.get("inbox_seq", 0)), len(items))
            return len(items)
        except Exception:
            return 0

    def _resolve_set_questions(self, set_id: str) -> Tuple[Dict[str, Any], List[ExamQuestion]]:
        if set_id in self.official_sets:
            spec = self.official_sets[set_id]
            qs = [
                ExamQuestion(
                    qid=str(r["qid"]),
                    subject=str(r["subject"]),
                    scope=str(r["scope"]),
                    entity=str(r["entity"]),
                    relation=str(r["relation"]),
                    question=str(r["question"]),
                    choices=list(r.get("choices") or []),
                    answer_key=r.get("answer_key"),
                    answer_keywords=list(r.get("answer_keywords") or []),
                    math_spec=r.get("math_spec"),
                )
                for r in spec.get("questions", [])
            ]
            return spec, qs
        if set_id in EXAM_SETS:
            spec = EXAM_SETS[set_id]
            return spec, list(spec["questions"])
        raise KeyError(f"알 수 없는 시험 세트입니다: {set_id}")

    def list_sets(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for sid, s in self.official_sets.items():
            qs = s.get("questions") or []
            done_cnt = sum(1 for r in qs if str(r.get("qid")) in self.completed_qids)
            out.append(
                {
                    "set_id": sid,
                    "title": s["title"],
                    "is_sealed": bool(s["is_sealed"]),
                    "is_official_full": True,
                    "lang": s["lang"],
                    "subjects": list(s.get("subjects") or []),
                    "num_questions": len(qs),
                    "completed_count": done_cnt,
                    "remaining_count": max(0, len(qs) - done_cnt),
                }
            )
        for sid, s in EXAM_SETS.items():
            qs = s["questions"]
            done_cnt = sum(1 for q in qs if q.qid in self.completed_qids)
            out.append(
                {
                    "set_id": sid,
                    "title": s["title"],
                    "is_sealed": bool(s["is_sealed"]),
                    "is_official_full": False,
                    "lang": s["lang"],
                    "subjects": sorted({q.subject for q in qs}),
                    "num_questions": len(qs),
                    "completed_count": done_cnt,
                    "remaining_count": max(0, len(qs) - done_cnt),
                }
            )
        return out

    def start_exam(
        self,
        set_id: str,
        subject_filter: str = "ALL",
        batch_limit: int = 0,
        only_unattempted: bool = True,
    ) -> Dict[str, Any]:
        spec, all_qs = self._resolve_set_questions(set_id)
        filtered = list(all_qs)
        if subject_filter and subject_filter != "ALL":
            filtered = [q for q in filtered if q.subject == subject_filter]
        if only_unattempted:
            unseen = [q for q in filtered if q.qid not in self.completed_qids]
            if unseen:
                filtered = unseen
        if batch_limit and int(batch_limit) > 0:
            filtered = filtered[: int(batch_limit)]

        self._active_questions = filtered
        self.active_session = {
            "set_id": set_id,
            "title": spec["title"],
            "is_sealed": bool(spec["is_sealed"]),
            "is_official_full": bool(spec.get("is_official_full", False)),
            "subject_filter": subject_filter or "ALL",
            "pool_total": len(all_qs),
            "total": len(filtered),
            "cursor": 0,
            "correct": 0,
            "wrong": 0,
            "abstained": 0,
            "done": len(filtered) == 0,
            "records": [],
        }
        return self.get_state()

    def reset_set_progress(self, set_id: str) -> Dict[str, Any]:
        """지정 시험 세트의 응시 완료 기록을 초기화해 1번 문항부터 처음부터 재도전할 수 있게 한다."""
        _, all_qs = self._resolve_set_questions(set_id)
        for q in all_qs:
            self.completed_qids.discard(q.qid)
        self.save_notebook()
        return self.get_state()

    @staticmethod
    def _grade_raw(
        answer_key: Optional[str],
        answer_keywords: Sequence[str],
        out: Dict[str, Any],
    ) -> Tuple[str, bool]:
        """정답을 다미에게 노출하지 않고 오직 O / X / ABSTAIN 판정만 반환한다."""
        if out.get("status") != "ANSWER":
            return "ABSTAIN", False
        if answer_key is not None:
            ok = str(out.get("choice_key") or "").upper() == str(answer_key).upper()
            return ("O" if ok else "X"), ok
        ans = str(out.get("answer") or "").lower()
        ok = any(str(kw).lower() in ans for kw in answer_keywords) if answer_keywords else True
        return ("O" if ok else "X"), ok

    def _grade(self, q: ExamQuestion, out: Dict[str, Any]) -> Tuple[str, bool]:
        return self._grade_raw(q.answer_key, q.answer_keywords, out)

    def _find_open_duplicate(self, question: str) -> Optional[Dict[str, Any]]:
        qn = _norm_key(question)
        for it in self.question_inbox:
            if not it.get("resolved") and _norm_key(it.get("question", "")) == qn:
                return it
        return None

    def _create_or_update_inbox_item(
        self,
        runtime: Any,
        *,
        set_id: str,
        qid: str,
        subject: str,
        scope: str,
        entity: str,
        relation: str,
        question: str,
        choices: Optional[List[Dict[str, str]]],
        math_spec: Optional[Dict[str, Any]],
        answer_key: Optional[str],
        answer_keywords: Sequence[str],
        branch_result: Dict[str, Any],
        verdict: str,
    ) -> Dict[str, Any]:
        """틀리거나 기권한 문항을 4단계 메타인지 자가 진단과 함께 질문 공책에 기록한다."""
        diagnosis = MetacognitiveGapAnalyzer.diagnose(
            runtime,
            scope=scope,
            entity=entity,
            relation=relation,
            question_text=question,
            choices=choices,
            branch_result=branch_result,
            verdict=verdict,
            math_spec=math_spec,
        )
        now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        existing = self._find_open_duplicate(question)
        if existing is not None:
            existing["verdict"] = verdict
            existing["dami_attempt"] = branch_result.get("answer")
            existing["dami_choice_key"] = branch_result.get("choice_key")
            existing["self_diagnosis"] = diagnosis
            existing["dami_question"] = diagnosis["socratic_question_for_tutor_ko"]
            existing["updated_utc"] = now_utc
            self.save_notebook()
            return existing

        self._inbox_seq += 1
        item: Dict[str, Any] = {
            "inbox_id": f"ASK-{self._inbox_seq:03d}",
            "created_utc": now_utc,
            "updated_utc": now_utc,
            "set_id": set_id,
            "qid": qid,
            "subject": subject,
            "scope": scope,
            "entity": entity,
            "relation": relation,
            "question": question,
            "choices": list(choices) if choices else [],
            "math_spec": dict(math_spec) if isinstance(math_spec, dict) else None,
            # 연습 채점기 전용 비공개 필드 (다미 추론에 절대 주입하지 않음!)
            "_private_answer_key": answer_key,
            "_private_answer_keywords": list(answer_keywords) if answer_keywords else [],
            "has_auto_grader": bool(answer_key is not None or answer_keywords),
            "verdict": verdict,
            "dami_attempt": branch_result.get("answer"),
            "dami_choice_key": branch_result.get("choice_key"),
            "dami_question": diagnosis["socratic_question_for_tutor_ko"],
            "self_diagnosis": diagnosis,
            "hints_received": [],
            "revisit_history": [],
            "status": "OPEN",
            "resolved": False,
            "resolved_via": None,
        }
        self.question_inbox.append(item)
        self.save_notebook()
        return item

    def register_chat_unresolved(
        self,
        runtime: Any,
        *,
        scope: str,
        entity: str,
        relation: str,
        question_text: str,
        choices: Optional[List[Dict[str, str]]] = None,
        branch_result: Optional[Dict[str, Any]] = None,
        verdict: str = "ABSTAIN",
    ) -> Dict[str, Any]:
        """일반 대화 중 모르거나 X 판정을 받은 질문도 메타인지 자가 진단과 함께 공책에 자동 기록한다."""
        return self._create_or_update_inbox_item(
            runtime,
            set_id="chat_notebook",
            qid=f"CHAT-{self._inbox_seq + 1:03d}",
            subject="자유 대화 · 탐구",
            scope=scope,
            entity=entity,
            relation=relation,
            question=question_text,
            choices=choices,
            math_spec=None,
            answer_key=None,
            answer_keywords=[],
            branch_result=branch_result or {},
            verdict=verdict,
        )

    def step_next(self, runtime: Any) -> Dict[str, Any]:
        """현재 시험의 다음 1문항을 `Q9-Branch`로 풀고, 오답/기권 시(연습 세트 한정) 메타인지 진단과 함께 질문 공책에 등록한다."""
        if not self.active_session:
            raise RuntimeError("먼저 시험 세트를 시작해 주세요.")
        sess = self.active_session
        if sess["cursor"] >= len(self._active_questions):
            sess["done"] = True
            return {"finished": True, "session": self.get_state()}

        q: ExamQuestion = self._active_questions[sess["cursor"]]
        sess["cursor"] += 1
        self.completed_qids.add(q.qid)

        out = runtime.think_with_branches(
            scope=q.scope,
            entity=q.entity,
            relation=q.relation,
            question_text=q.question,
            choices=q.choices if q.choices else None,
            math_spec=q.math_spec,
            use_pruning=True,
            use_notebook=True,
        )
        verdict, is_ok = self._grade(q, out)

        if verdict == "O":
            sess["correct"] += 1
        elif verdict == "ABSTAIN":
            sess["abstained"] += 1
        else:
            sess["wrong"] += 1

        inbox_item = None
        # 연습 세트에서만 틀리거나 모르는 문제를 메타인지 자가 진단과 함께 질문 공책에 자동 등록! (봉인 세트는 과외 원천 금지)
        if not is_ok and not sess["is_sealed"]:
            inbox_item = self._create_or_update_inbox_item(
                runtime,
                set_id=sess["set_id"],
                qid=q.qid,
                subject=q.subject,
                scope=q.scope,
                entity=q.entity,
                relation=q.relation,
                question=q.question,
                choices=q.choices,
                math_spec=q.math_spec,
                answer_key=q.answer_key,
                answer_keywords=q.answer_keywords,
                branch_result=out,
                verdict=verdict,
            )

        if sess["cursor"] >= len(self._active_questions):
            sess["done"] = True
        self.save_notebook()

        rec = {
            "qid": q.qid,
            "subject": q.subject,
            "entity": q.entity,
            "question": q.question,
            "choices": q.choices,
            "status": out.get("status"),
            "answer": out.get("answer"),
            "choice_key": out.get("choice_key"),
            "winning_strategy": out.get("winning_strategy"),
            "verdict": verdict,
            "added_to_inbox": inbox_item is not None,
            "self_diagnosis": inbox_item.get("self_diagnosis") if inbox_item else None,
        }
        sess["records"].append(rec)
        return {
            "finished": sess["done"],
            "record": rec,
            "branch_result": out,
            "inbox_item": self._sanitize_item(inbox_item) if inbox_item else None,
            "session": self.get_state(),
        }

    # ------------------------------------------------------------------
    # 기능 3: 미해결 공책 되물어보기 & 새 지식 학습 후 자동 역행 재점검 (`D139` 무오염!)
    # ------------------------------------------------------------------
    def _get_item(self, inbox_id: str) -> Dict[str, Any]:
        for item in self.question_inbox:
            if item["inbox_id"] == inbox_id:
                return item
        raise KeyError(f"질문 공책에 없는 항목입니다: {inbox_id}")

    def retry_inbox_item(
        self,
        runtime: Any,
        inbox_id: str,
        trigger: str = "manual_reask",
    ) -> Dict[str, Any]:
        """질문 공책에 기록된 과거 미해결 문제를 현재 성장한 두뇌로 다시 풀어 본다 (`D139` 무오염!)."""
        item = self._get_item(inbox_id)
        out = runtime.think_with_branches(
            scope=item["scope"],
            entity=item["entity"],
            relation=item["relation"],
            question_text=item["question"],
            choices=item.get("choices") or None,
            math_spec=item.get("math_spec"),
            use_pruning=True,
            use_notebook=True,
        )
        now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        has_grader = bool(item.get("has_auto_grader"))

        solved_now = False
        ready_for_user_ox = False
        if has_grader:
            verdict, is_ok = self._grade_raw(
                item.get("_private_answer_key"),
                item.get("_private_answer_keywords") or [],
                out,
            )
            solved_now = bool(is_ok)
        else:
            verdict = "CANDIDATE" if out.get("status") == "ANSWER" else "ABSTAIN"
            ready_for_user_ox = (out.get("status") == "ANSWER")

        hist_entry = {
            "attempted_utc": now_utc,
            "trigger": trigger,
            "status": out.get("status"),
            "answer": out.get("answer"),
            "choice_key": out.get("choice_key"),
            "winning_strategy": out.get("winning_strategy"),
            "confidence": out.get("confidence", 0.0),
            "verdict": verdict,
        }
        item.setdefault("revisit_history", []).append(hist_entry)
        item["updated_utc"] = now_utc
        item["dami_attempt"] = out.get("answer")
        item["dami_choice_key"] = out.get("choice_key")
        item["verdict"] = verdict

        if solved_now:
            item["resolved"] = True
            item["status"] = "RESOLVED_BY_HINT" if "hint" in trigger else "RESOLVED_SELF_GROWTH"
            item["resolved_via"] = trigger
            if out.get("winning_strategy"):
                runtime.q9_branch.notebook.record_external_outcome(
                    out.get("problem_type", "general"), out["winning_strategy"], succeeded=True
                )
        elif ready_for_user_ox:
            item["status"] = "READY_FOR_USER_OX"
        else:
            # 아직 막혔다면 현재 시점 기준으로 메타인지 자가 진단을 갱신!
            diag = MetacognitiveGapAnalyzer.diagnose(
                runtime,
                scope=item["scope"],
                entity=item["entity"],
                relation=item["relation"],
                question_text=item["question"],
                choices=item.get("choices") or None,
                branch_result=out,
                verdict=verdict,
                math_spec=item.get("math_spec"),
            )
            item["self_diagnosis"] = diag
            item["dami_question"] = diag["socratic_question_for_tutor_ko"]
            item["status"] = "OPEN"

        self.save_notebook()
        return {
            "inbox_id": inbox_id,
            "trigger": trigger,
            "solved_now": solved_now,
            "ready_for_user_ox": ready_for_user_ox,
            "verdict": verdict,
            "branch_result": out,
            "item": self._sanitize_item(item),
        }

    def revisit_open_questions(
        self,
        runtime: Any,
        *,
        learned_text: str = "",
        learned_entities: Optional[Sequence[str]] = None,
        only_relevant: bool = True,
        trigger: str = "auto_post_learning",
        skip_ids: Optional[Set[str]] = None,
    ) -> Dict[str, Any]:
        """새 지식을 배웠을 때 과거 공책의 미해결 문제들이 이제 풀리는지 자동으로 재점검하는 인지 행동 루프!"""
        open_items = [
            it for it in self.question_inbox
            if not it.get("resolved") and (skip_ids is None or it["inbox_id"] not in skip_ids)
        ]
        if not open_items:
            return {"checked": 0, "newly_solved": [], "ready_for_ox": [], "still_open": []}

        # 관련성 필터: 새로 학습한 텍스트/개체와 겹치는 미해결 문제 우선 선별 (O(N) 초경량!)
        learned_norms: Set[str] = set()
        if learned_text:
            for t in _tokenize_terms(learned_text):
                nk = _norm_key(t)
                if len(nk) >= 2:
                    learned_norms.add(nk)
            if len(_norm_key(learned_text)) >= 2:
                learned_norms.add(_norm_key(learned_text))
        for ent in (learned_entities or ()):
            nk = _norm_key(ent)
            if len(nk) >= 2:
                learned_norms.add(nk)

        targets: List[Dict[str, Any]] = []
        if only_relevant and learned_norms:
            for it in open_items:
                diag = it.get("self_diagnosis") or {}
                item_tokens: Set[str] = set()
                for s in (
                    [it.get("entity", "")]
                    + list(diag.get("missing_terms") or [])
                    + _tokenize_terms(it.get("question", ""))
                ):
                    nk = _norm_key(s)
                    if len(nk) >= 2:
                        item_tokens.add(nk)
                # 부분 문자열 포함 또는 정확 토큰 일치 확인
                matched = bool(item_tokens & learned_norms) or any(
                    (it_k in ln_k or ln_k in it_k)
                    for it_k in item_tokens
                    for ln_k in learned_norms
                    if len(it_k) >= 2 and len(ln_k) >= 2
                )
                if matched:
                    targets.append(it)
        else:
            targets = list(open_items)

        newly_solved: List[Dict[str, Any]] = []
        ready_for_ox: List[Dict[str, Any]] = []
        still_open: List[Dict[str, Any]] = []

        for it in targets:
            res = self.retry_inbox_item(runtime, it["inbox_id"], trigger=trigger)
            if res["solved_now"]:
                newly_solved.append(res)
            elif res["ready_for_user_ox"]:
                ready_for_ox.append(res)
            else:
                still_open.append(res)

        return {
            "checked": len(targets),
            "newly_solved": newly_solved,
            "ready_for_ox": ready_for_ox,
            "still_open": still_open,
        }

    # ------------------------------------------------------------------
    # 기능 4: 정답 미제공 소크라테스식 힌트·원리 코칭 -> 다미 스스로 재도전!
    # ------------------------------------------------------------------
    def coach_inbox_with_hint(
        self,
        runtime: Any,
        inbox_id: str,
        hint_text: str,
        scope: Optional[str] = None,
    ) -> Dict[str, Any]:
        """정답 대신 원리·방법 힌트만 0-BP로 제공한 뒤, 다미가 스스로 문제를 다시 풀어 보게 한다."""
        item = self._get_item(inbox_id)
        hint = str(hint_text or "").strip()
        if not hint:
            raise ValueError("힌트 또는 핵심 원리 문장을 입력해 주세요.")

        use_scope = scope or item.get("scope", "현실")
        # 1) 힌트 문장을 양방향 인코더로 0-BP 각인 (정답 번호가 아닌 개념/원리 원자로 저장!)
        learn_res = runtime.read_and_learn_text(
            text=hint,
            default_scope=use_scope,
            trust_level="verified",
            provenance=f"TUTOR::socratic_hint:{inbox_id}",
        )
        n_comm = int(learn_res.get("committed_0bp", 0))
        # 짧은 1문장 힌트라 원자가 안 잡히거나 핵심 개체 슬롯에 직접 연결이 필요하면 entity의 property/definition으로 보조 각인!
        ent = str(item.get("entity") or "").strip()
        rel = str(item.get("relation") or "definition").strip()
        if ent and (n_comm == 0 or _norm_key(ent) not in _norm_key(hint)):
            obs_rel = rel if rel in ("definition", "property", "cause", "en_gloss") else "property"
            runtime.observe(
                op="fact",
                scope=use_scope,
                ent_a=ent,
                ent_b_or_loc=hint[:180],
                source_side="external",
                relation=obs_rel,
                salience=1.25,
                trust_level="verified",
                provenance=f"TUTOR::socratic_hint:{inbox_id}",
            )
            n_comm += 1

        now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        item.setdefault("hints_received", []).append({"utc": now_utc, "hint": hint, "committed_0bp": n_comm})

        # 2) 방금 얻은 힌트로 이 문제를 다미 스스로 즉시 재도전! (`D139` 무오염)
        retry_res = self.retry_inbox_item(runtime, inbox_id, trigger="socratic_hint_retry")

        # 3) 보너스 인지 행동: 이 힌트가 공책의 *다른* 미해결 문제들도 덩달아 풀어냈는지 자동 재점검!
        ripple = self.revisit_open_questions(
            runtime,
            learned_text=hint,
            learned_entities=[ent] if ent else [],
            only_relevant=True,
            trigger="auto_ripple_from_hint",
            skip_ids={inbox_id},
        )
        return {
            "inbox_id": inbox_id,
            "hint_committed_0bp": n_comm,
            "retry": retry_res,
            "ripple_revisit": ripple,
            "exam": self.get_state(),
        }

    def mark_revisit_ox(self, runtime: Any, inbox_id: str, feedback: str) -> Dict[str, Any]:
        """자유 대화 미해결 공책에서 다미가 새로 찾아낸 답안에 대해 사용자가 O/X로 확정한다."""
        item = self._get_item(inbox_id)
        fb = str(feedback or "").strip().upper()
        last_hist = item.get("revisit_history", [])[-1] if item.get("revisit_history") else {}
        strat = last_hist.get("winning_strategy")

        if fb == "O":
            item["resolved"] = True
            item["status"] = "RESOLVED_SELF_GROWTH"
            item["verdict"] = "O"
            item["resolved_via"] = "user_ox_confirmed"
            if strat:
                runtime.q9_branch.notebook.record_external_outcome("general", strat, succeeded=True)
        else:
            item["resolved"] = False
            item["status"] = "OPEN"
            item["verdict"] = "X"
            if strat:
                runtime.q9_branch.notebook.record_external_outcome("general", strat, succeeded=False)
            diag = MetacognitiveGapAnalyzer.diagnose(
                runtime,
                scope=item["scope"],
                entity=item["entity"],
                relation=item["relation"],
                question_text=item["question"],
                choices=item.get("choices") or None,
                branch_result=last_hist,
                verdict="X",
                math_spec=item.get("math_spec"),
            )
            item["self_diagnosis"] = diag
            item["dami_question"] = diag["socratic_question_for_tutor_ko"]

        self.save_notebook()
        return {"inbox_id": inbox_id, "feedback": fb, "item": self._sanitize_item(item), "exam": self.get_state()}

    def resolve_inbox(self, inbox_id: str) -> Dict[str, Any]:
        item = self._get_item(inbox_id)
        item["resolved"] = True
        item["status"] = "RESOLVED_MANUAL"
        item["resolved_via"] = "manual"
        self.save_notebook()
        return self._sanitize_item(item)

    @staticmethod
    def _sanitize_item(item: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """비공개 채점 키를 UI/다미 응답에서 제외해 정답 유출을 원천 차단한다."""
        if not item:
            return {}
        return {k: v for k, v in item.items() if not k.startswith("_private_")}

    def get_state(self) -> Dict[str, Any]:
        open_inbox = [self._sanitize_item(it) for it in self.question_inbox if not it.get("resolved")]
        resolved_recent = [self._sanitize_item(it) for it in self.question_inbox if it.get("resolved")][-8:]
        return {
            "sets": self.list_sets(),
            "official_packs_loaded": bool(self.official_sets),
            "official_total_questions": sum(int(s.get("num_questions", 0)) for s in self.official_sets.values()),
            "active_session": self.active_session,
            "inbox_open": open_inbox,
            "inbox_resolved_recent": resolved_recent,
            "inbox_total": len(self.question_inbox),
            "inbox_open_count": len(open_inbox),
            "inbox_resolved_count": sum(1 for it in self.question_inbox if it.get("resolved")),
        }
