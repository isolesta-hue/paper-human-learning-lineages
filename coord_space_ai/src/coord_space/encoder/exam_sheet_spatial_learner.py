r"""Step 7.1: 시험지 공간 좌표계 매핑 & '시험 보는 방법' 메타-절차 학습기 (`ExamSheetCoordinateLearner`).

사용자 핵심 발상(2026-12-15):
  "이미지를 통하여 좌표계에다가 시험지 자체를 그려넣고 시험지의 각 부분을 가르키며,
   '이 부분은 글이다', '이 부분은 예시와 보기이다. 이것들중 하나를 골라야 한다',
   '가장 알맞은 내용을 고르는 행동을 해야 한다' 같은 식으로
   '시험을 보는 방법에 관한 지식'과 '문제 자체에 대한 지식'과
   '문제라는 것을 입력 받았을때 어떻게 행동 해야하는가에 대한 지식'을 학습시켜야 하는게 아닐까?"

구조 (`0% Attention · 0% Softmax · 0-BP · D139` 준수):
  1. **4-영역 시험지 공간 좌표 지도 (`ExamSheetSpatialMap`, `20×20×20 CoordinateSpace` + `V1` 시각 픽셀 이미지)**:
     - Zone 1 (`y ∈ [15..19]`, 상단): **지시문·목표 행동 영역 (`STEM_GOAL`)** — 무엇을 하라는 문제인가?
     - Zone 2 (`y ∈ [9..14]`, 중상단): **지문·자료·표 영역 (`PASSAGE_EVIDENCE`)** — 읽고 근거를 찾을 본문!
     - Zone 3 (`y ∈ [5..8]`, 중하단): **`<보기>` 검증 주장 영역 (`BOGI_CLAIMS`)** — 참/거짓을 판정할 진술 묶음!
     - Zone 4 (`y ∈ [0..4]`, 하단): **선택지 경쟁 슬롯 (`CHOICE_SLOTS`)** — 이 중 단 하나를 고르는 행동 영역!
  2. **시각·좌표 기반 메타-시험 절차 0-BP 학습 (`teach_meta_exam_knowledge`)**:
     - 실제 시험지 레이아웃 이미지(64×64 RGB)를 생성해 `VisualWaveCortex`로 지각시키고,
       각 공간 영역의 의미와 6대 보편 시험 행동 규칙(`scope="시험전략"`)을 다미의 기억에 `0-BP`로 각인한다.
  3. **실시간 시험지 인식 → 행동 계획 출력 (`perceive_and_plan_exam_sheet`)**:
     - 임의의 시험 문항이 들어오면 4영역 공간 좌표계에 투영하고, 학습된 목표 행동 유형
       (`COMPUTE_EXACT`, `MATCH_BOGI_COMBO`, `CASE_LEGAL_SOCIAL_LOGIC`, `IDENTIFY_ENTITY`,
        `LONG_PASSAGE_INFER`, `SELECT_FALSE_ELIM`, `SELECT_TRUE_DIRECT`)과
       우선 전략 순서를 동적으로 결정한다!
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

import numpy as np

from ..space import CoordinateSpace
from .discourse_coord_encoder import StructuredExamParse, parse_structured_exam_text

if TYPE_CHECKING:
    from ..agent.living_runtime import HelixLivingRuntime


# 다미에게 가르치는 6대 보편 '시험 보는 방법' 메타-절차 지식 (과적합 0% · 전 시험 보편 원리!)
META_EXAM_CURRICULUM: Tuple[Tuple[str, str, str], ...] = (
    (
        "시험지_상단_지시문영역",
        "property",
        "시험지 상단(y=15~19)은 질문의 목표 행동을 알려주는 지시문 영역이며, 긍정(옳은 것/적절한 것)인지 부정(옳지 않은 것/아닌 것)인지 최우선으로 판별해야 한다",
    ),
    (
        "시험지_중상단_지문자료영역",
        "property",
        "시험지 중상단(y=9~14)은 읽고 근거를 찾는 글·사례·표 영역이며, 지문에 직접 제시된 사실과 인물 관계와 수치를 외부 배경지식보다 우선 근거로 삼아야 한다",
    ),
    (
        "시험지_중하단_보기주장영역",
        "property",
        "시험지 중하단(y=5~8)은 참과 거짓을 각각 독립적으로 검증해야 하는 <보기> 진술 영역이며, 각 진술(ㄱ·ㄴ·ㄷ 또는 A~D)의 진위를 먼저 판정한 뒤 조합 선택지와 대조해야 한다",
    ),
    (
        "시험지_하단_선택지영역",
        "property",
        "시험지 하단(y=0~4)은 서로 경쟁하는 선택지 후보 영역이며, 이 중 지시문의 목표 행동에 가장 정확히 부합하는 단 하나를 고르기 위해 선택지 간의 차이점(변별점)을 비교하고 오답을 소거해야 한다",
    ),
    (
        "시험행동_수리좌표계전환",
        "cause",
        "시험지에 방정식·함수·도형·수열·확률·물리/화학 수치가 주어지면 어휘 추측을 즉시 금지하고 연속 좌표계(바둑판·무한 오선지·자율 과학 월드)로 옮겨 정확한 값을 산출해 선택지와 대조한다",
    ),
    (
        "시험행동_사례규칙대입및정직기권",
        "cause",
        "사례 지문과 기호(A~D, (ㄱ)~(ㅂ), 갑·을·병)가 주어지면 먼저 기호가 가리키는 실제 개념을 확정하고 형식 규칙을 대입하며, 모든 근거를 검토해도 확신이 없으면 지지위지지 앵커에 따라 정직하게 기권한다",
    ),
)

_NEG_GOAL_RE = re.compile(
    r"(?:옳지\s*않|틀린|적절하지\s*않|거리가\s*먼|해당하지\s*않|아닌\s*것|잘못\s*설명|부적절|"
    r"\bnot\s+true\b|\bexcept\b|\bleast\s+likely\b|\bincorrect\b|\bdoes\s+not\b|\bnot\s+supported\b)",
    flags=re.I,
)
_ENTITY_ID_GOAL_RE = re.compile(
    r"(?:무엇에\s*대한\s*이야기|누구인가|무엇인가|가리키는|해당하는\s*(?:것은|인물|제도|나라|이념|용어)|표준\s*전문\s*용어|건국\s*이념|밑줄\s*친\s*[‘'\"](?:왕|인물|이\s*나라|이\s*제도))",
    flags=re.I,
)
_CASE_LOGIC_GOAL_RE = re.compile(
    r"(?:법적으로\s*옳은|법적\s*판단|헌법\s*기관|밑줄\s*친\s*\(?ㄱ\)?\s*[~∼\-]|"
    r"\(A\)\s*[~∼\-]\s*\([CD]\)|A\s*[~∼\-]\s*[CD]\s*에\s*대한|각각\s+.{3,60}\s*중\s*하나)",
    flags=re.I,
)
_BOGI_HEADER_RE = re.compile(
    r"<\s*보\s*기\s*>(?!\s*(?:에서|의|에|를|와|과|중))|"
    r"(?:^|[\n\s])[\(\[]?ㄱ[\)\]]?\s*[\.\:\)\-]|"
    r"\bI\s+only\b|\bII\s+only\b|\bI\s+and\s+II\b",
    flags=re.I,
)


@dataclass
class ExamSheetSpatialMap:
    """시험지를 4개 공간 영역으로 좌표화한 시각·구조적 인지 지도."""

    goal_action: str  # COMPUTE_EXACT | MATCH_BOGI_COMBO | CASE_LEGAL_SOCIAL_LOGIC | IDENTIFY_ENTITY | LONG_PASSAGE_INFER | SELECT_FALSE_ELIM | SELECT_TRUE_DIRECT
    is_negated_goal: bool
    has_passage_zone: bool
    has_bogi_zone: bool
    has_table_zone: bool
    has_inline_anchors: bool
    num_choices: int
    parsed: StructuredExamParse
    coord_space: CoordinateSpace
    zone_ascii: str
    action_plan_ko: str
    priority_strategies: Tuple[str, ...] = ()

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "goal_action": self.goal_action,
            "is_negated_goal": self.is_negated_goal,
            "has_passage_zone": self.has_passage_zone,
            "has_bogi_zone": self.has_bogi_zone,
            "has_table_zone": self.has_table_zone,
            "has_inline_anchors": self.has_inline_anchors,
            "num_choices": self.num_choices,
            "priority_strategies": list(self.priority_strategies),
            "action_plan_ko": self.action_plan_ko,
        }


class ExamSheetCoordinateLearner:
    """시험지 자체를 2D 이미지 + 3D 좌표계 4영역으로 그려 다미에게 시험 보는 방법을 가르치고 실행한다."""

    @staticmethod
    def render_exam_sheet_rgb(
        has_passage: bool = True,
        has_bogi: bool = True,
        num_choices: int = 5,
    ) -> np.ndarray:
        """64×64 RGB 시험지 공간 레이아웃 이미지를 생성한다 (`VisualWaveCortex` 입력용)."""
        img = np.full((64, 64, 3), 24, dtype=np.uint8)  # 다크 캔버스 배경
        # Zone 1 (상단 y=4..13): 지시문·목표 행동 영역 (청록색 띠)
        img[4:13, 6:58] = (64, 210, 200)
        # Zone 2 (중상단 y=17..33): 지문·자료 영역 (파란색 글 블록)
        if has_passage:
            img[17:33, 6:58] = (55, 130, 240)
            img[20:22, 10:52] = (140, 195, 255)
            img[25:27, 10:48] = (140, 195, 255)
            img[29:31, 10:44] = (140, 195, 255)
        # Zone 3 (중하단 y=36..45): <보기> 검증 대상 영역 (황금색 박스)
        if has_bogi:
            img[36:45, 8:56] = (220, 165, 50)
        # Zone 4 (하단 y=49..60): 선택지 후보 슬롯들 (초록색 개별 슬롯)
        n_c = max(2, min(5, int(num_choices)))
        slot_w = max(6, (52 - (n_c - 1) * 2) // n_c)
        for i in range(n_c):
            x0 = 6 + i * (slot_w + 2)
            x1 = min(58, x0 + slot_w)
            img[49:60, x0:x1] = (65, 195, 105)
        return img

    @classmethod
    def teach_meta_exam_knowledge(cls, runtime: "HelixLivingRuntime") -> Dict[str, Any]:
        """다미에게 시험지 시각 레이아웃(V1) + 6대 '시험 보는 방법' 메타 지식을 0-BP로 학습시킨다."""
        # 1) 4-영역 시험지 이미지를 시각 피질 V1으로 직접 지각·0-BP 결속
        sheet_img = cls.render_exam_sheet_rgb(has_passage=True, has_bogi=True, num_choices=5)
        ep = runtime.sensory_cortex.learn_sensory_episode(
            concept="시험지_4영역_레이아웃",
            image=sheet_img,
            description_ko="상단 지시문(y=15~19), 중상단 지문·자료(y=9~14), 중하단 <보기>(y=5~8), 하단 선택지 슬롯(y=0~4)으로 이루어진 표준 시험지 구조",
            source_tag="META_EXAM_V1_SHEET",
            commit_to_brain=True,
            trust_level="verified",
        )
        percept = runtime.sensory_cortex.last_percept
        # 2) 6대 보편 시험 행동 절차 지식을 `scope="시험전략"`으로 0-BP 각인
        committed = 0
        for ent, rel, val in META_EXAM_CURRICULUM:
            out = runtime.observe(
                op="fact",
                scope="시험전략",
                ent_a=ent,
                ent_b_or_loc=val,
                source_side="external",
                relation=rel,
                salience=1.35,
                trust_level="verified",
                provenance="META_EXAM_SPATIAL_CURRICULUM",
            )
            if not out.get("quarantined"):
                committed += 1
        vis_snr = round(float(percept.visual.snr if (percept and percept.visual) else 0.0), 3)
        return {
            "ok": True,
            "visual_concept": "시험지_4영역_레이아웃",
            "visual_perception_ok": bool(percept is not None and percept.visual is not None and vis_snr > 0.0),
            "visual_snr": vis_snr,
            "sensory_bound_modalities": list(ep.get("bound_modalities", [])),
            "meta_rules_committed": committed,
            "summary_ko": (
                f"시험지 4-영역 공간 레이아웃(지시문·지문·<보기>·선택지)을 V1 시각 피질로 지각하고 "
                f"보편 시험 풀이 절차 {committed}건을 0-BP로 각인했습니다."
            ),
        }

    @classmethod
    def perceive_and_plan_exam_sheet(
        cls,
        question_text: str,
        choices: Optional[Sequence[Dict[str, Any]]] = None,
        has_math_cue: bool = False,
        math_only_choices: bool = False,
    ) -> ExamSheetSpatialMap:
        """임의의 시험 문항을 20×20×20 4-영역 시험지 좌표계에 투영하고 최적 행동 계획을 수립한다."""
        parsed = parse_structured_exam_text(question_text)
        stem = parsed.stem or question_text
        passage = parsed.passage
        is_neg = bool(_NEG_GOAL_RE.search(stem))
        has_passage = len(passage) >= 35
        if not has_math_cue and re.search(r"\$[^$]+=\$|\d+\s*[xyz]\s*[+\-=]|방정식|미분|적분|확률|삼각형", question_text):
            has_math_cue = True
        has_bogi = bool(_BOGI_HEADER_RE.search(question_text))
        has_table = bool(parsed.table_rows)
        has_anchors = bool(parsed.inline_anchors)
        n_ch = len(choices or [])

        # 20×20×20 좌표계에 시험지 4영역 입자 배치 (`D139` 독립 작업판)
        space = CoordinateSpace(bounds=(20, 20, 20))
        space.add_particle("지시문_목표", (10.0, 17.0, 10.0), charge=-1.0 if is_neg else 1.0, metadata={"zone": "STEM_GOAL"})
        if has_passage:
            space.add_particle("지문_1차근거", (10.0, 12.0, 10.0), charge=1.0, metadata={"zone": "PASSAGE_EVIDENCE"})
        if has_table:
            space.add_particle("표_좌표자료", (15.0, 12.0, 12.0), charge=1.0, metadata={"zone": "TABLE"})
        if has_bogi:
            space.add_particle("보기_검증대상", (10.0, 7.0, 10.0), charge=0.5, metadata={"zone": "BOGI_CLAIMS"})
        for i in range(min(5, n_ch)):
            cx = 3.0 + i * 3.5
            space.add_particle(f"선택지_{i+1}", (cx, 2.0, 10.0), charge=0.3, metadata={"zone": "CHOICE_SLOTS"})

        # 목표 행동(Goal Action) 및 우선 전략 사다리 결정
        if has_math_cue or math_only_choices:
            goal = "COMPUTE_EXACT"
            prios = ("GEO_SCIENCE_WORLD", "GEO_MATH_REASONER", "HOLE_DECOMPOSER", "MATH_PROSE_PARSER")
            plan = "수리·과학 좌표계 전환 → 정확한 값/식 산출 → 유일 선택지 대조 (어휘 추측 금지)"
        elif _CASE_LOGIC_GOAL_RE.search(question_text) or has_anchors:
            goal = "CASE_LEGAL_SOCIAL_LOGIC"
            prios = ("FORMAL_CASE_LOGIC", "REVERSE_DEF", "DISCOURSE_WINDOW", "ELIMINATION")
            plan = "사례 지문 기호(A~D/(ㄱ)~(ㅂ)) 바인딩 → Tier-1 법리/사회 공리 & 백과 대조 → 참/거짓 판정"
        elif has_bogi:
            goal = "MATCH_BOGI_COMBO"
            prios = ("FORMAL_CASE_LOGIC", "BOGI_VERIFIER", "TWO_HOP_BRIDGE")
            plan = "<보기> 개별 진술 독립 참/거짓 판정 → 진리표 조합과 일치하는 선택지 선택"
        elif _ENTITY_ID_GOAL_RE.search(stem) and len(passage) < 420:
            goal = "IDENTIFY_ENTITY"
            prios = ("REVERSE_DEF", "TWO_HOP_BRIDGE", "ELIMINATION")
            plan = "단서 어근 추출 → 독립 선지 역정의 공명 및 2-홉 숨은 개체 브리지로 대상 특정"
        elif len(passage) >= 350:
            goal = "LONG_PASSAGE_INFER"
            prios = ("DISCOURSE_WINDOW", "BIDIRECTIONAL_PASSAGE", "ELIMINATION")
            plan = "지문 초점 창 추출 → 절 단위 극성·접속사·양화사 정렬 → 변별 대조 선택"
        elif is_neg:
            goal = "SELECT_FALSE_ELIM"
            prios = ("REVERSE_DEF", "DISCOURSE_WINDOW", "ELIMINATION_NEG")
            plan = "부정 지시문 확인 → 근거로 지지되는 참 선택지 소거 → 반례/불일치 선택지 도출"
        else:
            goal = "SELECT_TRUE_DIRECT"
            prios = ("REVERSE_DEF", "TWO_HOP_BRIDGE", "DISCOURSE_WINDOW", "ELIMINATION_POS")
            plan = "지시문 긍정 목표 확인 → Tier-1 앵커·역정의·2-홉 근거 대조 → 최고 마진 선택지 선택"

        zone_ascii = (
            f"┌─ [시험지 4-영역 공간 지도: {goal}] ──────────────┐\n"
            f"│ Zone1 상단(지시문): {'부정(옳지 않은 것)' if is_neg else '긍정(옳은/알맞은 것)'}\n"
            f"│ Zone2 중상(지문/표): {'있음(' + str(len(passage)) + '자)' if has_passage else '단문형'} | 표={'O' if has_table else 'X'} | 밑줄태그={len(parsed.inline_anchors)}건\n"
            f"│ Zone3 중하(<보기>): {'검증 주장 묶음 있음' if has_bogi else '없음'}\n"
            f"│ Zone4 하단(선택지): 경쟁 후보 {n_ch}개 중 단 1개 선택\n"
            f"└─ 행동 계획: {plan}\n"
        )

        return ExamSheetSpatialMap(
            goal_action=goal,
            is_negated_goal=is_neg,
            has_passage_zone=has_passage,
            has_bogi_zone=has_bogi,
            has_table_zone=has_table,
            has_inline_anchors=has_anchors,
            num_choices=n_ch,
            parsed=parsed,
            coord_space=space,
            zone_ascii=zone_ascii,
            action_plan_ko=plan,
            priority_strategies=prios,
        )
