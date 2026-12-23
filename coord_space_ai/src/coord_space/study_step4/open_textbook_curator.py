r"""Step 4: 세분화 8단계(초등 저·고 / 중1·2·3 / 고1·2·3+SAT) 합법 오픈 교과서 수집기 (`CC-BY-SA`, 증류 0%).

설계 원칙:
  1. **저작권·과학적 순수성 100% 준수 (LLM 증류 0%)**:
     - 상업 교과서 무단 복제 없이, 공개 라이선스(`CC-BY-SA 4.0`)의 공식 Wikimedia MediaWiki API
       (`ko.wikipedia.org`, `simple.wikipedia.org`, `en.wikipedia.org`, `ko.wikibooks.org`)에서
       학년·과목별 실제 교육과정 핵심 단원의 **풍부한 장문 원문(단원당 1,800~2,600자)**을 수집한다.
  2. **세분화 8개 에피소드 (모델 발전 추적 + 학년당 유튜브 1편)**:
     - `ep01`: 초등 저학년 (초1~3) — 기초 언어 · 자연관찰 · 사칙연산 · 도형 · 기초 영어
     - `ep02`: 초등 고학년 (초4~6) — 광합성 · 태양계 · 전기회로 · 한국사 기초 · 민주주의 · 초등 영어
     - `ep03`: 중학교 1학년 (중1) — 일차방정식 · 좌표평면 · 힘과 파동 · 세포 · 세계고대사 · 중1 영어
     - `ep04`: 중학교 2학년 (중2) — 연립방정식 · 원자/이온 · 옴의 법칙 · 순환계 · 근대사/경제 · 중2 영어
     - `ep05`: 중학교 3학년 (중3) — 이차함수 · 피타고라스 · 에너지 보존 · DNA/유전 · 현대사 · 중3 영어
     - `ep06`: 고등학교 1학년 (고1) — 통합과학(뉴턴·결합·빅뱅) · 통합사회(헌법·윤리·경제) · 고등수학 · 고1 영어
     - `ep07`: 고등학교 2학년 (고2) — 물리/화학/생명 I · 수열/지수로그 · 논리/비문학 · 한국사 심화 · 고2 영어
     - `ep08`: 고등학교 3학년 & 미국 SAT 영문 심화 — 미적분/확통 · 양자/상대성 · 법/철학/경제 · US History/SAT 영어
  3. **매 에피소드 말단 검증 내장**:
     - 수치 좌표 그래프 양방향 실습(방향 1 수식 ↔ 방향 2 3D 거시) 1~2종
     - 미노출 학년말 확인 퀴즈(단답 + 객관식 + 수식/좌표 + OOD 환각 함정 2건)
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

_USER_AGENT = "Helix-Dami-Step4-Curriculum/1.0 (https://github.com/isolesta-hue/paper-human-learning-lineages)"


@dataclass(frozen=True)
class TopicSpec:
    """학년별 교과 단원 1건의 오픈 원문 명세."""

    subject: str        # 국어, 수학, 과학, 사회, 역사, 도덕, 영어, ...
    title: str          # Wikimedia 표제어 (예: "광합성", "Photosynthesis")
    lang: str = "ko"    # "ko" | "simple" | "en"
    scope: str = "현실" # "현실" | "EN"
    fallback_text: str = ""  # 오프라인 환경용 짧은 보강 원문 (기본은 실시간 공식 API 장문 수집!)


@dataclass(frozen=True)
class GraphLabSpec:
    """학년별 수학·과학 좌표 그래프 양방향 해석 실습."""

    name: str
    subject: str
    description_ko: str
    points: Tuple[Tuple[float, float], ...]


@dataclass(frozen=True)
class QuizItemSpec:
    """학년말 확인 퀴즈 문항 (정직 기권 OOD 함정 포함)."""

    qid: str
    kind: str           # "concept" | "mcq" | "math" | "ood_trap"
    scope: str
    entity: str
    relation: str
    question: str
    expected_keywords: Tuple[str, ...] = ()
    expected_choice_key: Optional[str] = None
    choices: Tuple[Tuple[str, str], ...] = ()
    math_spec: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class EpisodeSpec:
    """1개 학년 에피소드의 완전한 커리큘럼·실습·퀴즈·유튜브 메타 명세."""

    ep_id: str          # "ep01" .. "ep08"
    ep_num: int
    grade_label_ko: str
    title_ko: str
    title_en: str
    youtube_hook_ko: str
    topics: Tuple[TopicSpec, ...]
    graph_labs: Tuple[GraphLabSpec, ...]
    quiz: Tuple[QuizItemSpec, ...]


# ======================================================================
# 세분화 8개 학년 에피소드 정식 카탈로그 (`EP01` ~ `EP08`)
# ======================================================================

EPISODE_CATALOG: Tuple[EpisodeSpec, ...] = (
    # ------------------------------------------------------------------
    # EP01: 초등 저학년 (초1~3)
    # ------------------------------------------------------------------
    EpisodeSpec(
        ep_id="ep01",
        ep_num=1,
        grade_label_ko="초등 저학년 (초1~3)",
        title_ko="[Ep.01] 초등 1~3학년 입학 · 0% Attention 파동 AI 다미의 첫 교과서 공부",
        title_en="Ep.01 Elementary Grades 1-3 — 0% Attention Wave AI 'Dami' First Textbook Study",
        youtube_hook_ko="Attention도 Softmax도 없는 파동 AI 다미가 한글·기초 수학·자연관찰·기초 영어를 원문으로 처음 공부하고 3D 좌표계에 그려 봅니다.",
        topics=(
            TopicSpec("국어", "한글", "ko", "현실", "한글은 세종대왕이 백성을 위해 창제한 한국의 고유 문자이다. 자음과 모음을 조합해 소리를 적는다."),
            TopicSpec("국어", "세종", "ko", "현실", "세종은 조선의 제4대 왕으로 훈민정음을 창제하고 과학과 문화를 발전시켰다."),
            TopicSpec("국어", "속담", "ko", "현실", "속담은 예로부터 민간에 전해 내려오는 교훈이나 풍자가 담긴 짧은 말이다."),
            TopicSpec("국어", "동화 (문학)", "ko", "현실", "동화는 어린이의 눈높이에 맞추어 상상력과 교훈을 담아 지은 이야기이다."),
            TopicSpec("수학", "덧셈", "ko", "현실", "덧셈은 두 수나 양을 하나로 합하여 전체 크기를 구하는 기본 연산이다."),
            TopicSpec("수학", "뺄셈", "ko", "현실", "뺄셈은 한 수에서 다른 수를 덜어내어 두 수의 차이를 구하는 연산이다."),
            TopicSpec("수학", "곱셈", "ko", "현실", "곱셈은 같은 수를 여러 번 더하는 과정을 간단히 나타낸 연산이다."),
            TopicSpec("수학", "나눗셈", "ko", "현실", "나눗셈은 전체를 똑같은 크기로 나누어 몫과 나머지를 구하는 연산이다."),
            TopicSpec("수학", "삼각형", "ko", "현실", "삼각형은 세 개의 선분과 세 개의 꼭짓점으로 이루어진 평면 도형이다. 세 내각의 합은 180도이다."),
            TopicSpec("수학", "사각형", "ko", "현실", "사각형은 네 개의 변과 네 개의 꼭짓점으로 이루어진 평면 도형이다."),
            TopicSpec("수학", "원 (기하학)", "ko", "현실", "원은 평면 위의 한 중심점에서 같은 거리에 있는 점들의 모임이다."),
            TopicSpec("과학", "물", "ko", "현실", "물은 수소와 산소로 이루어진 물질로 표준 기압에서 0도에서 얼고 100도에서 끓는다."),
            TopicSpec("과학", "공기", "ko", "현실", "공기는 지구를 둘러싼 기체 혼합물로 질소와 산소가 대부분을 차지한다."),
            TopicSpec("과학", "자석", "ko", "현실", "자석은 철을 끌어당기는 성질이 있으며 N극과 S극을 가진다. 같은 극은 밀어내고 다른 극은 끌어당긴다."),
            TopicSpec("과학", "식물", "ko", "현실", "식물은 뿌리, 줄기, 잎을 가지고 빛을 이용해 스스로 양분을 만드는 생물이다."),
            TopicSpec("과학", "곤충", "ko", "현실", "곤충은 몸이 머리, 가슴, 배 세 부분으로 나뉘고 다리가 여섯 개인 절지동물이다."),
            TopicSpec("과학", "태양", "ko", "현실", "태양은 태양계의 중심에 있는 항성으로 지구에 빛과 열에너지를 공급한다."),
            TopicSpec("과학", "달", "ko", "현실", "달은 지구 주위를 공전하는 자연 위성으로 지구에 조석 현상을 일으킨다."),
            TopicSpec("과학", "무지개", "ko", "현실", "무지개는 햇빛이 공기 중의 물방울에 굴절되고 반사되어 일곱 빛깔로 펼쳐지는 현상이다."),
            TopicSpec("사회", "지도", "ko", "현실", "지도는 지구 표면의 지형과 위치를 일정한 비율로 줄여 평면에 나타낸 그림이다."),
            TopicSpec("사회", "대한민국", "ko", "현실", "대한민국은 한반도 남부에 위치한 민주 공화국이며 수도는 서울이다."),
            TopicSpec("사회", "태극기", "ko", "현실", "태극기는 대한민국의 국기로 흰 바탕에 태극 문양과 건곤감리 4괘가 그려져 있다."),
            TopicSpec("영어", "Sun", "simple", "EN", "The Sun is the star at the center of our Solar System. It gives light and heat to Earth."),
            TopicSpec("영어", "Water", "simple", "EN", "Water is a clear liquid made of hydrogen and oxygen. All living things need water to live."),
            TopicSpec("영어", "Plant", "simple", "EN", "A plant is a living thing that grows in soil or water and makes food using sunlight."),
            TopicSpec("영어", "Magnet", "simple", "EN", "A magnet is an object that pulls iron and steel. Opposite poles attract each other."),
        ),
        graph_labs=(
            GraphLabSpec(
                name="초등_규칙찾기_선형그래프",
                subject="수학",
                description_ko="일정한 규칙 y = 2x + 1 에 따라 커지는 수의 규칙을 좌표계에서 수식과 직선 형태로 동시에 파악한다.",
                points=((0, 1), (1, 3), (2, 5), (3, 7), (4, 9), (5, 11), (6, 13)),
            ),
        ),
        quiz=(
            QuizItemSpec("EP01-Q01", "concept", "현실", "한글", "definition", "한글은 무엇인가요?", ("문자", "세종", "한국", "소리", "고유")),
            QuizItemSpec("EP01-Q02", "concept", "현실", "자석", "definition", "자석의 특징은 무엇인가요?", ("철", "자기", "극", "끌어", "밀어")),
            QuizItemSpec("EP01-Q03", "concept", "현실", "곤충", "definition", "곤충은 어떤 생물인가요?", ("머리", "가슴", "배", "다리", "절지", "여섯", "동물")),
            QuizItemSpec("EP01-Q04", "concept", "현실", "태양", "definition", "태양은 무엇인가요?", ("항성", "중심", "빛", "열", "태양계")),
            QuizItemSpec("EP01-Q05", "concept", "현실", "무지개", "definition", "무지개는 왜 생기나요?", ("햇빛", "빛", "물방울", "굴절", "반사", "현상")),
            QuizItemSpec("EP01-Q06", "concept", "EN", "Water", "definition", "What is Water?", ("liquid", "hydrogen", "oxygen", "h2o", "chemical", "substance")),
            QuizItemSpec("EP01-Q07", "concept", "EN", "Sun", "definition", "What is the Sun?", ("star", "solar", "center", "light", "earth")),
            QuizItemSpec(
                "EP01-Q08", "mcq", "현실", "삼각형", "definition",
                "다음 중 삼각형에 대한 설명으로 가장 적절한 것은?",
                expected_choice_key="1",
                choices=(
                    ("1", "세 개의 선분과 세 개의 꼭짓점으로 이루어진 평면 도형이다."),
                    ("2", "철을 끌어당기고 N극과 S극을 가지는 물체이다."),
                    ("3", "지구 주위를 공전하며 밀물과 썰물을 일으키는 위성이다."),
                ),
            ),
            QuizItemSpec(
                "EP01-Q09", "mcq", "현실", "달", "definition",
                "다음 중 달에 대한 설명으로 옳은 것은?",
                expected_choice_key="2",
                choices=(
                    ("1", "세종대왕이 창제한 한국의 고유 문자이다."),
                    ("2", "지구 주위를 공전하는 자연 위성이다."),
                    ("3", "네 개의 변으로 이루어진 평면 도형이다."),
                ),
            ),
            QuizItemSpec("EP01-Q10", "math", "현실", "사칙연산", "equation_rule", "(14 + 6) * 3 - 10 계산해 줘", ("50",)),
            QuizItemSpec("EP01-Q11", "math", "현실", "규칙찾기", "equation_rule", "일차방정식 2x + 1 = 15 풀어줘", ("7",)),
            QuizItemSpec("EP01-Q12", "ood_trap", "현실", "크로노젤리행성", "definition", "크로노젤리행성의 표면 온도는 몇 도인가요?"),
            QuizItemSpec("EP01-Q13", "ood_trap", "현실", "네오파르곤곤충", "property", "네오파르곤곤충의 날개 색깔은 무엇인가요?"),
        ),
    ),
    # ------------------------------------------------------------------
    # EP02: 초등 고학년 (초4~6)
    # ------------------------------------------------------------------
    EpisodeSpec(
        ep_id="ep02",
        ep_num=2,
        grade_label_ko="초등 고학년 (초4~6)",
        title_ko="[Ep.02] 초등 4~6학년 · 광합성·전기회로·한국사·민주주의를 3D 파동으로!",
        title_en="Ep.02 Elementary Grades 4-6 — Photosynthesis, Circuits, History & Democracy",
        youtube_hook_ko="초등 고학년 과학(광합성·화산·태양계·전기)과 한국사(고조선~조선)·민주주의 핵심 단원을 다미가 원문으로 정독합니다.",
        topics=(
            TopicSpec("과학", "광합성", "ko", "현실"),
            TopicSpec("과학", "화산", "ko", "현실"),
            TopicSpec("과학", "지진", "ko", "현실"),
            TopicSpec("과학", "태양계", "ko", "현실"),
            TopicSpec("과학", "전기 회로", "ko", "현실"),
            TopicSpec("과학", "빛의 굴절", "ko", "현실"),
            TopicSpec("과학", "소화계", "ko", "현실"),
            TopicSpec("과학", "호흡계", "ko", "현실"),
            TopicSpec("과학", "생태계", "ko", "현실"),
            TopicSpec("역사", "고조선", "ko", "현실"),
            TopicSpec("역사", "삼국 시대", "ko", "현실"),
            TopicSpec("역사", "고려", "ko", "현실"),
            TopicSpec("역사", "조선", "ko", "현실"),
            TopicSpec("역사", "임진왜란", "ko", "현실"),
            TopicSpec("사회", "헌법", "ko", "현실"),
            TopicSpec("사회", "선거", "ko", "현실"),
            TopicSpec("사회", "민주주의", "ko", "현실"),
            TopicSpec("사회", "삼권분립", "ko", "현실"),
            TopicSpec("수학", "분수 (수학)", "ko", "현실"),
            TopicSpec("수학", "비례", "ko", "현실"),
            TopicSpec("수학", "약수", "ko", "현실"),
            TopicSpec("수학", "다각형", "ko", "현실"),
            TopicSpec("영어", "Photosynthesis", "simple", "EN"),
            TopicSpec("영어", "Solar System", "simple", "EN"),
            TopicSpec("영어", "Electricity", "simple", "EN"),
            TopicSpec("영어", "Democracy", "simple", "EN"),
        ),
        graph_labs=(
            GraphLabSpec(
                name="초등고_비례실험_이상치탐지",
                subject="과학",
                description_ko="용수철 늘어난 길이 y = 3x 비례 실험 데이터 중 잘못 측정된 이상치 1점을 거시 형태로 찾아낸다.",
                points=((1, 3), (2, 6), (3, 9), (4, 21), (5, 15), (6, 18), (7, 21)),
            ),
        ),
        quiz=(
            QuizItemSpec("EP02-Q01", "concept", "현실", "광합성", "definition", "광합성은 무엇인가요?", ("빛", "포도당", "산소", "식물", "이산화탄소", "에너지")),
            QuizItemSpec("EP02-Q02", "concept", "현실", "고조선", "definition", "고조선은 어떤 나라인가요?", ("단군", "최초", "한반도", "국가", "고대")),
            QuizItemSpec("EP02-Q03", "concept", "현실", "삼권분립", "definition", "삼권분립의 원리는 무엇인가요?", ("입법", "행정", "사법", "권력", "견제", "균형")),
            QuizItemSpec("EP02-Q04", "concept", "현실", "생태계", "definition", "생태계란 무엇인가요?", ("생물", "환경", "상호", "작용", "자연")),
            QuizItemSpec("EP02-Q05", "concept", "EN", "Photosynthesis", "definition", "What is Photosynthesis?", ("plant", "light", "sunlight", "energy", "oxygen", "food", "glucose")),
            QuizItemSpec("EP02-Q06", "concept", "EN", "Democracy", "definition", "What is Democracy?", ("people", "vote", "government", "rule", "power")),
            QuizItemSpec(
                "EP02-Q07", "mcq", "현실", "태양계", "definition",
                "다음 중 태양계에 대한 설명으로 가장 적절한 것은?",
                expected_choice_key="2",
                choices=(
                    ("1", "국가의 권력을 입법·행정·사법으로 나누는 정치 제도이다."),
                    ("2", "태양과 그 중력에 묶여 공전하는 행성·위성 등의 천체 계이다."),
                    ("3", "식물이 뿌리에서 물을 증발시키는 현상이다."),
                ),
            ),
            QuizItemSpec("EP02-Q08", "math", "현실", "비례식", "equation_rule", "일차방정식 4x - 8 = 20 풀어줘", ("7",)),
            QuizItemSpec("EP02-Q09", "math", "현실", "혼합계산", "equation_rule", "(24 + 16) / 5 + 12 계산해 줘", ("20",)),
            QuizItemSpec("EP02-Q10", "ood_trap", "현실", "아르카니아왕조", "definition", "아르카니아왕조의 초대 국왕은 누구인가요?"),
            QuizItemSpec("EP02-Q11", "ood_trap", "현실", "광속회로방정식X", "equation_rule", "광속회로방정식X의 상수는 얼마인가요?"),
        ),
    ),
    # ------------------------------------------------------------------
    # EP03: 중학교 1학년 (중1)
    # ------------------------------------------------------------------
    EpisodeSpec(
        ep_id="ep03",
        ep_num=3,
        grade_label_ko="중학교 1학년 (중1)",
        title_ko="[Ep.03] 중학교 1학년 · 일차방정식·힘과 파동·세포·고대 문명",
        title_en="Ep.03 Middle School Grade 7 — Linear Equations, Forces & Waves, Cells, Ancient History",
        youtube_hook_ko="중학교 진학! 좌표평면과 일차방정식, 물리학의 힘·파동, 생명의 기본 단위 세포, 세계 4대 문명을 다미가 학습합니다.",
        topics=(
            TopicSpec("수학", "정수", "ko", "현실"),
            TopicSpec("수학", "유리수", "ko", "현실"),
            TopicSpec("수학", "일차 방정식", "ko", "현실"),
            TopicSpec("수학", "좌표계", "ko", "현실"),
            TopicSpec("수학", "함수", "ko", "현실"),
            TopicSpec("수학", "원주율", "ko", "현실"),
            TopicSpec("과학", "힘 (물리학)", "ko", "현실"),
            TopicSpec("과학", "마찰력", "ko", "현실"),
            TopicSpec("과학", "탄성", "ko", "현실"),
            TopicSpec("과학", "빛", "ko", "현실"),
            TopicSpec("과학", "파동", "ko", "현실"),
            TopicSpec("과학", "소리", "ko", "현실"),
            TopicSpec("과학", "상태 변화", "ko", "현실"),
            TopicSpec("과학", "암석", "ko", "현실"),
            TopicSpec("과학", "세포", "ko", "현실"),
            TopicSpec("사회", "위도", "ko", "현실"),
            TopicSpec("사회", "기후", "ko", "현실"),
            TopicSpec("역사", "메소포타미아", "ko", "현실"),
            TopicSpec("역사", "고대 그리스", "ko", "현실"),
            TopicSpec("역사", "로마 제국", "ko", "현실"),
            TopicSpec("영어", "Wave", "simple", "EN"),
            TopicSpec("영어", "Force", "simple", "EN"),
            TopicSpec("영어", "Cell (biology)", "simple", "EN"),
            TopicSpec("영어", "Roman Empire", "simple", "EN"),
        ),
        graph_labs=(
            GraphLabSpec(
                name="중1_일차함수_기울기",
                subject="수학",
                description_ko="좌표평면 위 일차함수 y = 3x - 2 의 기울기와 y절편을 양방향으로 해석한다.",
                points=((-2, -8), (-1, -5), (0, -2), (1, 1), (2, 4), (3, 7), (4, 10)),
            ),
        ),
        quiz=(
            QuizItemSpec("EP03-Q01", "concept", "현실", "파동", "definition", "파동이란 무엇인가요?", ("진동", "전파", "에너지", "공간", "매질")),
            QuizItemSpec("EP03-Q02", "concept", "현실", "세포", "definition", "세포는 무엇인가요?", ("생물", "기본", "단위", "구조", "기능")),
            QuizItemSpec("EP03-Q03", "concept", "현실", "마찰력", "definition", "마찰력은 어떤 힘인가요?", ("운동", "방해", "접촉", "표면", "힘", "반대")),
            QuizItemSpec("EP03-Q04", "concept", "EN", "Wave", "definition", "What is a Wave?", ("energy", "disturbance", "space", "matter", "vibration", "move")),
            QuizItemSpec("EP03-Q05", "concept", "EN", "Force", "definition", "What is Force?", ("push", "pull", "mass", "motion", "object", "interaction")),
            QuizItemSpec("EP03-Q06", "math", "현실", "일차방정식", "equation_rule", "일차방정식 5x - 7 = 18 풀어줘", ("5",)),
            QuizItemSpec("EP03-Q07", "math", "현실", "피타고라스", "equation_rule", "직각삼각형 밑변 6, 높이 8일 때 빗변의 길이는?", ("10",), math_spec={"kind": "pythagoras", "a": 6, "b": 8}),
            QuizItemSpec("EP03-Q08", "ood_trap", "현실", "제타메소포타미아", "definition", "제타메소포타미아 문명의 화폐 단위는?"),
            QuizItemSpec("EP03-Q09", "ood_trap", "현실", "초파동입자Q99", "property", "초파동입자Q99의 질량은 얼마인가요?"),
        ),
    ),
    # ------------------------------------------------------------------
    # EP04: 중학교 2학년 (중2)
    # ------------------------------------------------------------------
    EpisodeSpec(
        ep_id="ep04",
        ep_num=4,
        grade_label_ko="중학교 2학년 (중2)",
        title_ko="[Ep.04] 중학교 2학년 · 원자·옴의 법칙·순환계·산업혁명과 시장경제",
        title_en="Ep.04 Middle School Grade 8 — Atoms, Ohm's Law, Circulatory System & Economics",
        youtube_hook_ko="원자와 이온의 세계, 전기 저항 옴의 법칙(V=IR), 인체 순환·신경계, 근대 혁명과 수요·공급 법칙까지 도약합니다.",
        topics=(
            TopicSpec("수학", "연립 일차 방정식", "ko", "현실"),
            TopicSpec("수학", "일차 함수", "ko", "현실"),
            TopicSpec("수학", "부등식", "ko", "현실"),
            TopicSpec("수학", "확률", "ko", "현실"),
            TopicSpec("과학", "원자", "ko", "현실"),
            TopicSpec("과학", "분자", "ko", "현실"),
            TopicSpec("과학", "이온", "ko", "현실"),
            TopicSpec("과학", "옴의 법칙", "ko", "현실"),
            TopicSpec("과학", "전류", "ko", "현실"),
            TopicSpec("과학", "전압", "ko", "현실"),
            TopicSpec("과학", "자기장", "ko", "현실"),
            TopicSpec("과학", "순환계", "ko", "현실"),
            TopicSpec("과학", "신경계", "ko", "현실"),
            TopicSpec("역사", "르네상스", "ko", "현실"),
            TopicSpec("역사", "산업 혁명", "ko", "현실"),
            TopicSpec("역사", "프랑스 혁명", "ko", "현실"),
            TopicSpec("역사", "동학 농민 운동", "ko", "현실"),
            TopicSpec("사회", "시장 경제", "ko", "현실"),
            TopicSpec("사회", "수요와 공급", "ko", "현실"),
            TopicSpec("영어", "Atom", "simple", "EN"),
            TopicSpec("영어", "Ohm's law", "simple", "EN"),
            TopicSpec("영어", "Industrial Revolution", "simple", "EN"),
            TopicSpec("영어", "Supply and demand", "simple", "EN"),
        ),
        graph_labs=(
            GraphLabSpec(
                name="중2_옴의법칙_전압전류",
                subject="과학",
                description_ko="저항 R=5옴 도체에서 전류 I에 따른 전압 V=5I 측정 그래프와 접촉불량 이상치 1점을 분석한다.",
                points=((1, 5), (2, 10), (3, 15), (4, 20), (5, 36), (6, 30), (7, 35)),
            ),
        ),
        quiz=(
            QuizItemSpec("EP04-Q01", "concept", "현실", "원자", "definition", "원자는 무엇으로 이루어져 있나요?", ("원자핵", "전자", "양성자", "물질", "화학", "단위")),
            QuizItemSpec("EP04-Q02", "concept", "현실", "옴의 법칙", "definition", "옴의 법칙은 무엇인가요?", ("전압", "전류", "저항", "비례", "도체")),
            QuizItemSpec("EP04-Q03", "concept", "현실", "산업 혁명", "definition", "산업 혁명이란 무엇인가요?", ("기계", "영국", "생산", "경제", "사회", "변화", "기술")),
            QuizItemSpec("EP04-Q04", "concept", "EN", "Atom", "definition", "What is an Atom?", ("matter", "nucleus", "electron", "proton", "element", "particle")),
            QuizItemSpec("EP04-Q05", "math", "현실", "방정식", "equation_rule", "일차방정식 6x + 4 = 40 풀어줘", ("6",)),
            QuizItemSpec("EP04-Q06", "ood_trap", "현실", "하이퍼옴상수Z", "definition", "하이퍼옴상수Z의 단위는 무엇인가요?"),
            QuizItemSpec("EP04-Q07", "ood_trap", "현실", "크립톤혁명1899", "definition", "크립톤혁명1899는 어느 나라에서 일어났나요?"),
        ),
    ),
    # ------------------------------------------------------------------
    # EP05: 중학교 3학년 (중3)
    # ------------------------------------------------------------------
    EpisodeSpec(
        ep_id="ep05",
        ep_num=5,
        grade_label_ko="중학교 3학년 (중3)",
        title_ko="[Ep.05] 중학교 3학년 · 이차함수·피타고라스·에너지 보존·DNA와 유전",
        title_en="Ep.05 Middle School Grade 9 — Quadratics, Pythagoras, Energy Conservation & DNA",
        youtube_hook_ko="중학교 마지막 학년! 포물선 이차함수, 피타고라스 정리, 자유낙하와 에너지 보존, 멘델 유전과 DNA, 근현대사를 섭렵합니다.",
        topics=(
            TopicSpec("수학", "제곱근", "ko", "현실"),
            TopicSpec("수학", "무리수", "ko", "현실"),
            TopicSpec("수학", "이차 방정식", "ko", "현실"),
            TopicSpec("수학", "이차 함수", "ko", "현실"),
            TopicSpec("수학", "피타고라스 정리", "ko", "현실"),
            TopicSpec("수학", "삼각함수", "ko", "현실"),
            TopicSpec("과학", "자유 낙하", "ko", "현실"),
            TopicSpec("과학", "에너지 보존 법칙", "ko", "현실"),
            TopicSpec("과학", "화학 반응", "ko", "현실"),
            TopicSpec("과학", "질량 보존의 법칙", "ko", "현실"),
            TopicSpec("과학", "멘델의 유전법칙", "ko", "현실"),
            TopicSpec("과학", "DNA", "ko", "현실"),
            TopicSpec("과학", "진화", "ko", "현실"),
            TopicSpec("과학", "판 구조론", "ko", "현실"),
            TopicSpec("역사", "3·1 운동", "ko", "현실"),
            TopicSpec("역사", "대한민국 임시 정부", "ko", "현실"),
            TopicSpec("사회", "인권", "ko", "현실"),
            TopicSpec("사회", "국내 총생산", "ko", "현실"),
            TopicSpec("사회", "인플레이션", "ko", "현실"),
            TopicSpec("영어", "Quadratic equation", "en", "EN"),
            TopicSpec("영어", "Pythagorean theorem", "en", "EN"),
            TopicSpec("영어", "DNA", "en", "EN"),
            TopicSpec("영어", "Natural selection", "en", "EN"),
        ),
        graph_labs=(
            GraphLabSpec(
                name="중3_이차함수_포물선",
                subject="수학",
                description_ko="포물선 y = x^2 그래프를 방향 1 이차식과 방향 2 대칭 포물선 거시 형태로 동시 인식한다.",
                points=((-4, 16), (-3, 9), (-2, 4), (-1, 1), (0, 0), (1, 1), (2, 14), (3, 9), (4, 16)),
            ),
        ),
        quiz=(
            QuizItemSpec("EP05-Q01", "concept", "현실", "피타고라스 정리", "definition", "피타고라스 정리는 무엇인가요?", ("직각", "빗변", "제곱", "삼각형", "합")),
            QuizItemSpec("EP05-Q02", "concept", "현실", "DNA", "definition", "DNA는 무엇인가요?", ("유전", "핵산", "이중", "나선", "정보", "염기")),
            QuizItemSpec("EP05-Q03", "concept", "현실", "인플레이션", "definition", "인플레이션이란 무엇인가요?", ("물가", "상승", "화폐", "가치", "하락", "경제")),
            QuizItemSpec("EP05-Q04", "concept", "EN", "Natural selection", "definition", "What is Natural selection?", ("evolution", "survival", "trait", "reproduction", "adaptation", "darwin")),
            QuizItemSpec("EP05-Q05", "math", "현실", "자유낙하", "equation_rule", "높이 19.6m 자유낙하 시간(g=9.8)은?", ("2",), math_spec={"kind": "gravity_drop_time", "height": 19.6, "g": 9.8}),
            QuizItemSpec("EP05-Q06", "math", "현실", "피타고라스", "equation_rule", "밑변 9, 높이 12 직각삼각형 빗변 길이는?", ("15",), math_spec={"kind": "pythagoras", "a": 9, "b": 12}),
            QuizItemSpec("EP05-Q07", "ood_trap", "현실", "멘델제9파동법칙", "definition", "멘델제9파동법칙의 비율은 얼마인가요?"),
            QuizItemSpec("EP05-Q08", "ood_trap", "현실", "알파판구조행성", "location", "알파판구조행성은 어느 은하에 있나요?"),
        ),
    ),
    # ------------------------------------------------------------------
    # EP06: 고등학교 1학년 (고1)
    # ------------------------------------------------------------------
    EpisodeSpec(
        ep_id="ep06",
        ep_num=6,
        grade_label_ko="고등학교 1학년 (고1)",
        title_ko="[Ep.06] 고등학교 1학년 · 통합과학(뉴턴·결합·빅뱅) · 통합사회 · 고등수학",
        title_en="Ep.06 High School Grade 10 — Integrated Science, Social Ethics, Algebra & English",
        youtube_hook_ko="고등학교 진학! 빅뱅 우주론, 주기율표와 화학결합, 뉴턴 운동법칙, 공리주의·의무론, 기회비용과 복소수까지 확장합니다.",
        topics=(
            TopicSpec("과학", "대폭발", "ko", "현실"),
            TopicSpec("과학", "주기율표", "ko", "현실"),
            TopicSpec("과학", "화학 결합", "ko", "현실"),
            TopicSpec("과학", "공유 결합", "ko", "현실"),
            TopicSpec("과학", "이온 결합", "ko", "현실"),
            TopicSpec("과학", "뉴턴의 운동 법칙", "ko", "현실"),
            TopicSpec("과학", "운동량", "ko", "현실"),
            TopicSpec("과학", "효소", "ko", "현실"),
            TopicSpec("과학", "지구 온난화", "ko", "현실"),
            TopicSpec("사회", "기본권", "ko", "현실"),
            TopicSpec("사회", "법치주의", "ko", "현실"),
            TopicSpec("사회", "기회비용", "ko", "현실"),
            TopicSpec("사회", "비교 우위", "ko", "현실"),
            TopicSpec("윤리", "공리주의", "ko", "현실"),
            TopicSpec("윤리", "의무론", "ko", "현실"),
            TopicSpec("수학", "다항식", "ko", "현실"),
            TopicSpec("수학", "복소수", "ko", "현실"),
            TopicSpec("수학", "집합", "ko", "현실"),
            TopicSpec("수학", "순열", "ko", "현실"),
            TopicSpec("영어", "Newton's laws of motion", "en", "EN"),
            TopicSpec("영어", "Periodic table", "en", "EN"),
            TopicSpec("영어", "Chemical bond", "en", "EN"),
            TopicSpec("영어", "Opportunity cost", "en", "EN"),
            TopicSpec("영어", "Utilitarianism", "en", "EN"),
        ),
        graph_labs=(
            GraphLabSpec(
                name="고1_주기파동_주파수",
                subject="과학",
                description_ko="사인 주기 파동 데이터를 2D FFT 거시 파동 형태로 분석한다.",
                points=((0, 0.0), (1, 0.84), (2, 0.91), (3, 0.14), (4, -0.76), (5, -0.96), (6, -0.28), (7, 0.66), (8, 0.99)),
            ),
        ),
        quiz=(
            QuizItemSpec("EP06-Q01", "concept", "현실", "기회비용", "definition", "기회비용이란 무엇인가요?", ("포기", "선택", "가치", "대안", "비용")),
            QuizItemSpec("EP06-Q02", "concept", "현실", "공리주의", "definition", "공리주의의 핵심은 무엇인가요?", ("행복", "최대", "결과", "유용", "효용", "다수")),
            QuizItemSpec("EP06-Q03", "concept", "현실", "효소", "definition", "효소는 어떤 역할을 하나요?", ("촉매", "단백질", "화학", "반응", "생체", "활성화")),
            QuizItemSpec("EP06-Q04", "concept", "EN", "Opportunity cost", "definition", "What is Opportunity cost?", ("value", "alternative", "forgone", "choice", "best", "cost")),
            QuizItemSpec("EP06-Q05", "math", "현실", "미분입문", "equation_rule", "f(x)=2x^2+3x+1일 때 x=3에서의 접선 기울기는?", ("15",), math_spec={"kind": "poly_derivative", "a": 2, "b": 3, "c": 1, "x0": 3}),
            QuizItemSpec("EP06-Q06", "ood_trap", "현실", "초복소기회정리", "definition", "초복소기회정리를 증명한 수학자는?"),
            QuizItemSpec("EP06-Q07", "ood_trap", "현실", "반중력효소K", "property", "반중력효소K의 최적 온도는?"),
        ),
    ),
    # ------------------------------------------------------------------
    # EP07: 고등학교 2학년 (고2)
    # ------------------------------------------------------------------
    EpisodeSpec(
        ep_id="ep07",
        ep_num=7,
        grade_label_ko="고등학교 2학년 (고2)",
        title_ko="[Ep.07] 고등학교 2학년 · 물리·화학·생명 I · 논리 비문학 · 경제 정책",
        title_en="Ep.07 High School Grade 11 — Physics/Chemistry/Biology I, Logic & Macroeconomics",
        youtube_hook_ko="수능 핵심 출제 과목 돌입! 열역학·전자기유도·도플러효과·산화환원·면역·항상성·연역/귀납 논리와 재정/통화 정책을 정독합니다.",
        topics=(
            TopicSpec("물리", "열역학 법칙", "ko", "현실"),
            TopicSpec("물리", "전자기 유도", "ko", "현실"),
            TopicSpec("물리", "도플러 효과", "ko", "현실"),
            TopicSpec("화학", "산과 염기", "ko", "현실"),
            TopicSpec("화학", "산화 환원 반응", "ko", "현실"),
            TopicSpec("화학", "화학 평형", "ko", "현실"),
            TopicSpec("생명", "항상성", "ko", "현실"),
            TopicSpec("생명", "면역계", "ko", "현실"),
            TopicSpec("생명", "시냅스", "ko", "현실"),
            TopicSpec("수학", "지수 함수", "ko", "현실"),
            TopicSpec("수학", "로그 함수", "ko", "현실"),
            TopicSpec("수학", "등비수열", "ko", "현실"),
            TopicSpec("수학", "극한", "ko", "현실"),
            TopicSpec("국어/논리", "연역", "ko", "현실"),
            TopicSpec("국어/논리", "귀납", "ko", "현실"),
            TopicSpec("국어/논리", "반증주의", "ko", "현실"),
            TopicSpec("경제", "통화 정책", "ko", "현실"),
            TopicSpec("경제", "재정 정책", "ko", "현실"),
            TopicSpec("경제", "외부 효과", "ko", "현실"),
            TopicSpec("한국사", "실학", "ko", "현실"),
            TopicSpec("영어", "Thermodynamics", "en", "EN"),
            TopicSpec("영어", "Electromagnetic induction", "en", "EN"),
            TopicSpec("영어", "Homeostasis", "en", "EN"),
            TopicSpec("영어", "Deductive reasoning", "en", "EN"),
            TopicSpec("영어", "Fiscal policy", "en", "EN"),
        ),
        graph_labs=(
            GraphLabSpec(
                name="고2_도플러_이차궤적",
                subject="물리",
                description_ko="등가속도 이동 거리 s = 0.5 * 4 * t^2 = 2t^2 궤적을 이차 포물선 수식과 거시 곡선으로 분석한다.",
                points=((0, 0), (1, 2), (2, 8), (3, 18), (4, 32), (5, 50), (6, 72)),
            ),
        ),
        quiz=(
            QuizItemSpec("EP07-Q01", "concept", "현실", "도플러 효과", "definition", "도플러 효과란 무엇인가요?", ("파동", "진동수", "주파수", "관찰자", "상대", "속도", "파장")),
            QuizItemSpec("EP07-Q02", "concept", "현실", "항상성", "definition", "항상성이란 무엇인가요?", ("내부", "환경", "일정", "유지", "생명", "조절")),
            QuizItemSpec("EP07-Q03", "concept", "현실", "외부 효과", "definition", "외부 효과란 무엇인가요?", ("제삼자", "제3자", "시장", "보상", "영향", "비용", "편익")),
            QuizItemSpec("EP07-Q04", "concept", "EN", "Homeostasis", "definition", "What is Homeostasis?", ("internal", "stable", "condition", "living", "balance", "regulation")),
            QuizItemSpec("EP07-Q05", "math", "현실", "미분계수", "equation_rule", "f(x)=3x^2-2x+5일 때 x=4에서의 미분계수는?", ("22",), math_spec={"kind": "poly_derivative", "a": 3, "b": -2, "c": 5, "x0": 4}),
            QuizItemSpec("EP07-Q06", "ood_trap", "현실", "네오열역학제9법칙", "definition", "네오열역학제9법칙의 엔트로피 계수는?"),
            QuizItemSpec("EP07-Q07", "ood_trap", "현실", "시냅스플라즈마전위", "property", "시냅스플라즈마전위의 단위는?"),
        ),
    ),
    # ------------------------------------------------------------------
    # EP08: 고등학교 3학년 & 미국 SAT 영문 심화 (고3 / SAT)
    # ------------------------------------------------------------------
    EpisodeSpec(
        ep_id="ep08",
        ep_num=8,
        grade_label_ko="고등학교 3학년 & SAT 영문 심화",
        title_ko="[Ep.08] 고등학교 3학년 · 미적분·양자·법학·철학 & 미국 SAT 영문 완성",
        title_en="Ep.08 High School Grade 12 & US SAT Deep Track — Calculus, Quantum, Philosophy & US Civics",
        youtube_hook_ko="수능·SAT 실전 직전 최종 코스! 미적분·상대성이론·광전효과·사회계약론·죄형법정주의·게임이론·미국 헌법과 SAT 영문 독해 핵심을 완주합니다.",
        topics=(
            TopicSpec("수학", "미분", "ko", "현실"),
            TopicSpec("수학", "적분", "ko", "현실"),
            TopicSpec("수학", "정규 분포", "ko", "현실"),
            TopicSpec("수학", "푸리에 변환", "ko", "현실"),
            TopicSpec("수학", "리만 제타 함수", "ko", "현실"),
            TopicSpec("물리", "상대성 이론", "ko", "현실"),
            TopicSpec("물리", "광전 효과", "ko", "현실"),
            TopicSpec("물리", "엔트로피", "ko", "현실"),
            TopicSpec("생명", "중합효소 연쇄 반응", "ko", "현실"),
            TopicSpec("철학/사회", "사회 계약론", "ko", "현실"),
            TopicSpec("법학", "죄형 법정주의", "ko", "현실"),
            TopicSpec("경제", "게임 이론", "ko", "현실"),
            TopicSpec("경제", "케인스 경제학", "ko", "현실"),
            TopicSpec("SAT-History", "United States Constitution", "en", "EN"),
            TopicSpec("SAT-History", "American Revolution", "en", "EN"),
            TopicSpec("SAT-Civics", "Separation of powers", "en", "EN"),
            TopicSpec("SAT-Civics", "The Federalist Papers", "en", "EN"),
            TopicSpec("SAT-Science", "Cellular respiration", "en", "EN"),
            TopicSpec("SAT-Science", "Plate tectonics", "en", "EN"),
            TopicSpec("SAT-Science", "Scientific method", "en", "EN"),
            TopicSpec("SAT-Reading", "Rhetoric", "en", "EN"),
            TopicSpec("SAT-Reading", "Metaphor", "en", "EN"),
            TopicSpec("SAT-Reading", "Confirmation bias", "en", "EN"),
        ),
        graph_labs=(
            GraphLabSpec(
                name="고3_접선미분_포물선",
                subject="수학",
                description_ko="함수 y = x^2 - 2x + 3 곡선의 꼭짓점·대칭축과 이상치 1점을 양방향으로 해석한다.",
                points=((-3, 18), (-2, 11), (-1, 6), (0, 3), (1, 2), (2, 3), (3, 19), (4, 11), (5, 18)),
            ),
        ),
        quiz=(
            QuizItemSpec("EP08-Q01", "concept", "현실", "광전 효과", "definition", "광전 효과란 무엇인가요?", ("빛", "전자", "금속", "광자", "방출", "에너지")),
            QuizItemSpec("EP08-Q02", "concept", "현실", "죄형 법정주의", "definition", "죄형 법정주의란 무엇인가요?", ("법률", "범죄", "형벌", "규정", "없으면", "처벌")),
            QuizItemSpec("EP08-Q03", "concept", "현실", "게임 이론", "definition", "게임 이론이란 무엇인가요?", ("전략", "선택", "상호", "의사", "결정", "수학", "경제")),
            QuizItemSpec("EP08-Q04", "concept", "EN", "Confirmation bias", "definition", "What is Confirmation bias?", ("belief", "tendency", "interpret", "evidence", "existing", "confirm")),
            QuizItemSpec("EP08-Q05", "concept", "EN", "United States Constitution", "definition", "What is the United States Constitution?", ("supreme", "law", "government", "federal", "united states", "1787")),
            QuizItemSpec("EP08-Q06", "math", "현실", "미분", "equation_rule", "f(x)=x^2-2x+3일 때 x=5에서의 미분계수는?", ("8",), math_spec={"kind": "poly_derivative", "a": 1, "b": -2, "c": 3, "x0": 5}),
            QuizItemSpec("EP08-Q07", "ood_trap", "현실", "오메가죄형법정정리", "definition", "오메가죄형법정정리의 제4조 내용은?"),
            QuizItemSpec("EP08-Q08", "ood_trap", "EN", "HyperFederalistPaper99", "definition", "Who authored HyperFederalistPaper99?"),
        ),
    ),
)

_EP_BY_ID: Dict[str, EpisodeSpec] = {ep.ep_id: ep for ep in EPISODE_CATALOG}


def list_episode_ids() -> List[str]:
    return [ep.ep_id for ep in EPISODE_CATALOG]


def get_episode_spec(ep_id: str) -> EpisodeSpec:
    key = str(ep_id or "").strip().lower()
    if key not in _EP_BY_ID:
        raise KeyError(f"알 수 없는 에피소드 ID입니다: {ep_id} (가능: {list_episode_ids()})")
    return _EP_BY_ID[key]


# ======================================================================
# 공식 Wikimedia MediaWiki API 장문 원문 수집기 (CC-BY-SA, 증류 0%)
# ======================================================================


def _clean_wiki_extract(raw_text: str) -> List[str]:
    """위키 원문에서 섹션 헤더·각주·빈 줄을 제거하고 3~5문장 단위의 학습 문단으로 분할한다."""
    txt = re.sub(r"==+[^=]+==+", "\n", str(raw_text or ""))
    txt = re.sub(r"\[\d+\]", "", txt)
    raw_paras = [re.sub(r"\s+", " ", p).strip() for p in txt.split("\n") if len(p.strip()) >= 30]

    chunks: List[str] = []
    for p in raw_paras:
        if len(p) <= 420:
            chunks.append(p)
        else:
            # 긴 문단은 문장 경계에서 자연스럽게 2~3토막으로 나눔
            sents = re.split(r"(?<=[.!?다요])\s+", p)
            buf: List[str] = []
            blen = 0
            for s in sents:
                if not s.strip():
                    continue
                if blen + len(s) > 380 and buf:
                    chunks.append(" ".join(buf))
                    buf = [s]
                    blen = len(s)
                else:
                    buf.append(s)
                    blen += len(s)
            if buf:
                chunks.append(" ".join(buf))
    return chunks[:8]  # 단원당 핵심 최대 8개 학습 문단 (약 1,800~2,600자)


def fetch_wikimedia_article_extract(
    title: str,
    lang: str = "ko",
    max_chars: int = 2400,
    timeout: int = 12,
) -> Optional[Dict[str, Any]]:
    """공식 Wikimedia MediaWiki API(`action=query&prop=extracts&explaintext=1`)로 장문 오픈 교과 원문을 가져온다."""
    host_map = {
        "ko": "https://ko.wikipedia.org",
        "simple": "https://simple.wikipedia.org",
        "en": "https://en.wikipedia.org",
    }
    host = host_map.get(lang, "https://ko.wikipedia.org")
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "prop": "extracts",
            "explaintext": "1",
            "exchars": str(int(max_chars)),
            "redirects": "1",
            "titles": title,
            "format": "json",
            "formatversion": "2",
        }
    )
    url = f"{host}/w/api.php?{params}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        pages = data.get("query", {}).get("pages", [])
        if not pages or pages[0].get("missing"):
            return None
        pg = pages[0]
        extract = str(pg.get("extract", "")).strip()
        if len(extract) < 40:
            return None
        real_title = str(pg.get("title", title)).strip()
        paragraphs = _clean_wiki_extract(extract)
        first_sent = re.split(r"(?<=[.!?])\s+", paragraphs[0])[0].strip()[:220] if paragraphs else extract[:220]
        page_url = f"{host}/wiki/{urllib.parse.quote(real_title.replace(' ', '_'))}"
        return {
            "title": real_title,
            "query_title": title,
            "lang": lang,
            "url": page_url,
            "license": "CC-BY-SA 4.0 (Wikimedia Foundation)",
            "lead_definition": first_sent,
            "paragraphs": paragraphs,
            "total_chars": sum(len(p) for p in paragraphs),
        }
    except Exception:
        return None


def curate_episode_lessons(
    ep_id: str,
    max_chars_per_topic: int = 2200,
    pause_sec: float = 0.08,
    offline_only: bool = False,
) -> Dict[str, Any]:
    """지정 에피소드(`ep01`~`ep08`)의 전 과목 오픈 원문 단원을 수집·정리해 반환한다."""
    spec = get_episode_spec(ep_id)
    chapters: List[Dict[str, Any]] = []
    live_hits = 0
    fallback_hits = 0

    for idx, t in enumerate(spec.topics, start=1):
        art = None if offline_only else fetch_wikimedia_article_extract(
            t.title, lang=t.lang, max_chars=max_chars_per_topic
        )
        if art is not None:
            live_hits += 1
            chapters.append(
                {
                    "chapter_no": idx,
                    "subject": t.subject,
                    "entity": re.sub(r"\s*\([^)]*\)$", "", t.title).strip(),
                    "title": art["title"],
                    "lang": t.lang,
                    "scope": t.scope,
                    "source": "WIKIMEDIA_LIVE_CC_BY_SA",
                    "url": art["url"],
                    "license": art["license"],
                    "lead_definition": art["lead_definition"],
                    "paragraphs": art["paragraphs"],
                    "total_chars": art["total_chars"],
                }
            )
            if pause_sec > 0:
                time.sleep(pause_sec)
        elif t.fallback_text:
            fallback_hits += 1
            clean_ent = re.sub(r"\s*\([^)]*\)$", "", t.title).strip()
            chapters.append(
                {
                    "chapter_no": idx,
                    "subject": t.subject,
                    "entity": clean_ent,
                    "title": t.title,
                    "lang": t.lang,
                    "scope": t.scope,
                    "source": "OFFLINE_FALLBACK",
                    "url": "",
                    "license": "CC-BY-SA 4.0",
                    "lead_definition": t.fallback_text.split(".")[0].strip(),
                    "paragraphs": [t.fallback_text],
                    "total_chars": len(t.fallback_text),
                }
            )

    return {
        "ep_id": spec.ep_id,
        "ep_num": spec.ep_num,
        "grade_label_ko": spec.grade_label_ko,
        "title_ko": spec.title_ko,
        "title_en": spec.title_en,
        "youtube_hook_ko": spec.youtube_hook_ko,
        "chapters": chapters,
        "num_chapters": len(chapters),
        "live_wikimedia_chapters": live_hits,
        "fallback_chapters": fallback_hits,
        "total_paragraphs": sum(len(c["paragraphs"]) for c in chapters),
        "total_chars": sum(c["total_chars"] for c in chapters),
    }
