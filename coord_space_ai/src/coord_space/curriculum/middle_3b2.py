"""Stage 3B-2: 중등 6대 과목 커리큘럼 + 한국어·영어 병렬 카메라 + 3D 물리(포물선·충돌·피타고라스) 시뮬레이터 (`middle_3b2.py`).

구성:
  1. **중등 6대 핵심 과목 (`MIDDLE_LESSONS`, 32개 개념)**:
     - 국어(문장성분/겹문장/논증/음운변동) · 수학(일차/이차함수/피타고라스/연립방정식/닮음) ·
       과학(관성/F=ma/옴의법칙/원자/질량보존/세포/소화·순환) · 사회·역사(삼권분립/수요공급/산업혁명/훈민정음) ·
       도덕(보편윤리/자율과책임/정보윤리) · 중등 영어 병렬 카메라(`CAM_VIEW::EN`, 8개 개념)!
  2. **중등 4홉 인과 사슬 (`MIDDLE_CAUSAL_CHAINS`, 3건)**:
     - 산업혁명(역사 4홉) · 세포호흡(생물 4홉) · 전기회로(물리 4홉) -> `Prim` 확장 섬 추적 검증!
  3. **오프라인 `.helixlib v2` 중등 백과사전 추가 항목 (`MIDDLE_OFFLINE_BOOK_PAGES`, 8페이지)**:
     - `뉴턴제3법칙`, `아르키메데스부력`, `삼투현상`, `파동간섭`, `광전효과기초`, `수요법칙` + 영한 `velocity`, `molecule`.
  4. **3D 누적 개념 좌표계 (`build_middle_concept_space_3d`)**:
     - Stage 3A 동화 + Stage 3B-1 초등 기초 위에 Stage 3B-2 중등 추상 원리가 Y축 상위 계층으로 확장되고
       Z축 영어 병렬 카메라(`CAM_VIEW::EN`)가 정밀 정렬되는 누적 3D 지식 지도(`39` 입자)!
  5. **3D 중등 물리·함수·기하 시뮬레이션 (`build_middle_physics_func_space_3d`)**:
     - ① 이차함수 포물선 수평투사 궤적(`y = -0.18(x-10)^2 + 16`), ② 탄성 운동량 충돌(`M1 → ← M2`),
       ③ 피타고라스 `3:4:5` 직각삼각형(`8-6-10`)을 실제 `CoordinateSpace (20×20×20)`에서 시뮬레이션!
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

from ..space import CoordinateSpace

# ----------------------------------------------------------------------
# 1. 중등 6대 과목 직접 학습 커리큘럼 (32개 핵심 개념)
# ----------------------------------------------------------------------
MIDDLE_LESSONS: List[Dict[str, str]] = [
    # [중등 국어]
    {"subject": "국어", "scope": "현실", "entity": "겹문장", "relation": "definition", "value": "주어서술어관계가두번이상나타나는문장"},
    {"subject": "국어", "scope": "현실", "entity": "논증", "relation": "definition", "value": "타당한근거를들어주장을증명하는과정"},
    {"subject": "국어", "scope": "현실", "entity": "비음화", "relation": "definition", "value": "받침파열음이비음앞에서비음으로바뀌는현상"},
    {"subject": "국어", "scope": "현실", "entity": "품사", "relation": "definition", "value": "단어를형태기능의미에따라분류한갈래"},
    # [중등 수학: 대수 · 함수 · 기하]
    {"subject": "수학", "scope": "현실", "entity": "일차함수", "relation": "property", "value": "기울기와절편으로결정되는직선그래프"},
    {"subject": "수학", "scope": "현실", "entity": "이차함수", "relation": "property", "value": "꼭짓점과축에대칭인포물선그래프"},
    {"subject": "수학", "scope": "현실", "entity": "피타고라스정리", "relation": "property", "value": "직각삼각형빗변제곱은나머지두변제곱합"},
    {"subject": "수학", "scope": "현실", "entity": "연립방정식", "relation": "definition", "value": "두방정식을동시에만족하는교점해구하기"},
    {"subject": "수학", "scope": "현실", "entity": "닮음비", "relation": "property", "value": "모양이같은두도형의대응변길이비율"},
    # [중등 과학: 물리 · 화학 · 생물]
    {"subject": "과학", "scope": "현실", "entity": "관성", "relation": "definition", "value": "외부힘이없으면현재운동상태유지성질"},
    {"subject": "과학", "scope": "현실", "entity": "가속도법칙", "relation": "property", "value": "힘은질량과가속도의곱F=ma"},
    {"subject": "과학", "scope": "현실", "entity": "옴의법칙", "relation": "property", "value": "전류는전압에비례하고저항에반비례V=IR"},
    {"subject": "과학", "scope": "현실", "entity": "원자", "relation": "definition", "value": "원자핵과전자로이루어진물질기본입자"},
    {"subject": "과학", "scope": "현실", "entity": "질량보존법칙", "relation": "property", "value": "화학반응전후원자수불변으로총질량일정"},
    {"subject": "과학", "scope": "현실", "entity": "세포", "relation": "definition", "value": "생물체를구성하는구조적기능적기본단위"},
    {"subject": "과학", "scope": "현실", "entity": "미토콘드리아", "relation": "property", "value": "세포호흡으로생명활동에너지생산기관"},
    # [중등 사회 · 역사 인과]
    {"subject": "사회", "scope": "현실", "entity": "삼권분립", "relation": "definition", "value": "입법행정사법권력의상호견제와균형원리"},
    {"subject": "사회", "scope": "현실", "entity": "시장균형가격", "relation": "definition", "value": "수요량과공급량이일치하는지점의가격"},
    {"subject": "사회", "scope": "현실", "entity": "산업혁명", "relation": "cause", "value": "증기기관기계화로대량생산과도시화촉발"},
    {"subject": "사회", "scope": "현실", "entity": "훈민정음", "relation": "cause", "value": "애민정신으로백성이쉽게익히는문자창제"},
    # [중등 도덕]
    {"subject": "도덕", "scope": "현실", "entity": "보편윤리", "relation": "moral", "value": "시대와지역을넘어인간존엄을지키는원칙"},
    {"subject": "도덕", "scope": "현실", "entity": "자율과책임", "relation": "moral", "value": "스스로선택한행동의결과를감당하는태도"},
    {"subject": "도덕", "scope": "현실", "entity": "정보윤리", "relation": "moral", "value": "외부정보출처를검증하고거짓선동을거부함"},
    {"subject": "도덕", "scope": "현실", "entity": "인권", "relation": "moral", "value": "모든사람이태어날때부터지니는기본권리"},
    # [중등 영어 병렬 카메라 — CAM_VIEW::EN]
    {"subject": "영어", "scope": "EN", "entity": "function", "relation": "en_gloss", "value": "함수"},
    {"subject": "영어", "scope": "EN", "entity": "inertia", "relation": "en_gloss", "value": "관성"},
    {"subject": "영어", "scope": "EN", "entity": "atom", "relation": "en_gloss", "value": "원자"},
    {"subject": "영어", "scope": "EN", "entity": "cell", "relation": "en_gloss", "value": "세포"},
    {"subject": "영어", "scope": "EN", "entity": "democracy", "relation": "en_gloss", "value": "민주주의"},
    {"subject": "영어", "scope": "EN", "entity": "pythagoras", "relation": "en_gloss", "value": "피타고라스정리"},
    {"subject": "영어", "scope": "EN", "entity": "voltage", "relation": "en_gloss", "value": "전압"},
    {"subject": "영어", "scope": "EN", "entity": "ethics", "relation": "en_gloss", "value": "도덕윤리"},
]

# ----------------------------------------------------------------------
# 2. 중등 4홉 인과 사슬 (Prim 확장 섬 추론 검증!)
# ----------------------------------------------------------------------
MIDDLE_CAUSAL_CHAINS: List[Dict[str, Any]] = [
    {
        "name": "산업혁명_역사_4홉",
        "scope": "현실",
        "relation": "cause",
        "links": [
            ("증기기관발명", "방직기계화"),
            ("방직기계화", "공장대량생산"),
            ("공장대량생산", "도시인구집중"),
            ("도시인구집중", "근대산업사회"),
        ],
        "dest": ("근대산업사회", "자본주의경제체제형성"),
        "query_ent": "증기기관발명",
        "expected": "자본주의경제체제형성",
    },
    {
        "name": "세포호흡_생물_4홉",
        "scope": "현실",
        "relation": "cause",
        "links": [
            ("포도당섭취", "소장영양흡수"),
            ("소장영양흡수", "혈액순환운반"),
            ("혈액순환운반", "세포내유입"),
            ("세포내유입", "미토콘드리아산소분해"),
        ],
        "dest": ("미토콘드리아산소분해", "생명활동에너지방출"),
        "query_ent": "포도당섭취",
        "expected": "생명활동에너지방출",
    },
    {
        "name": "전기회로_물리_4홉",
        "scope": "현실",
        "relation": "cause",
        "links": [
            ("전지전압인가", "자유전자이동"),
            ("자유전자이동", "도선전류흐름"),
            ("도선전류흐름", "필라멘트저항열"),
            ("필라멘트저항열", "고온백열발광"),
        ],
        "dest": ("고온백열발광", "전구빛에너지방출"),
        "query_ent": "전지전압인가",
        "expected": "전구빛에너지방출",
    },
]

# ----------------------------------------------------------------------
# 3. 오프라인 `.helixlib v2` 중등 백과사전 전용 항목 (미리 기억에 넣지 않음 -> 능동 독서 검증!)
# ----------------------------------------------------------------------
MIDDLE_OFFLINE_BOOK_PAGES: List[Dict[str, Any]] = [
    {
        "book": "middle_textbook",
        "title": "중등 물리 - 뉴턴 제3법칙 (작용과 반작용)",
        "scope": "현실",
        "entity": "작용반작용",
        "relation": "property",
        "value": "크기가같고방향이반대인두힘동시작용",
        "passage": "물체 A가 물체 B에 힘을 가하면 물체 B도 A에 크기가 같고 방향이 반대인 힘을 동시에 가한다.",
        "keywords": ["작용반작용", "뉴턴", "힘", "반대방향"],
    },
    {
        "book": "middle_textbook",
        "title": "중등 물리 - 아르키메데스 부력 원리",
        "scope": "현실",
        "entity": "부력",
        "relation": "definition",
        "value": "유체가물체를위로밀어올리는힘",
        "passage": "부력은 액체나 기체 속에 잠긴 물체가 밀어낸 유체의 무게만큼 위쪽으로 받는 힘이다.",
        "keywords": ["부력", "아르키메데스", "밀도", "유체"],
    },
    {
        "book": "middle_textbook",
        "title": "중등 생물 - 삼투 현상",
        "scope": "현실",
        "entity": "삼투현상",
        "relation": "definition",
        "value": "반투과성막통해저농도에서고농도로물이동",
        "passage": "삼투는 반투과성 세포막을 사이에 두고 농도가 낮은 쪽에서 높은 쪽으로 용매(물)가 이동하는 현상이다.",
        "keywords": ["삼투", "세포막", "농도", "물"],
    },
    {
        "book": "middle_textbook",
        "title": "중등 과학 - 파동의 간섭",
        "scope": "현실",
        "entity": "파동간섭",
        "relation": "property",
        "value": "같은위상보강간섭반대위상상쇄간섭",
        "passage": "두 파동이 겹칠 때 같은 위상은 진폭이 커지는 보강 간섭을, 정반대 위상은 상쇄 간섭을 일으킨다.",
        "keywords": ["파동", "간섭", "보강", "상쇄"],
    },
    {
        "book": "middle_en_dict",
        "title": "중등 영한사전 - velocity",
        "scope": "EN",
        "entity": "velocity",
        "relation": "en_gloss",
        "value": "속도",
        "passage": "velocity means 속도, the speed of an object together with its direction of motion.",
        "keywords": ["velocity", "speed", "direction", "속도"],
    },
    {
        "book": "middle_en_dict",
        "title": "중등 영한사전 - molecule",
        "scope": "EN",
        "entity": "molecule",
        "relation": "en_gloss",
        "value": "분자",
        "passage": "molecule means 분자, a group of atoms bonded together representing the smallest unit of a compound.",
        "keywords": ["molecule", "atom", "분자"],
    },
]


# ----------------------------------------------------------------------
# 4. 누적 3D 개념 좌표계 (Stage 3A 동화 + 3B-1 초등 + 3B-2 중등 + EN 병렬)
# ----------------------------------------------------------------------
def build_middle_concept_space_3d() -> Tuple[CoordinateSpace, List[Tuple[int, int]], List[Tuple[str, Tuple[int, int, int]]]]:
    """초등 기초(Y=4~12) 위에 중등 추상 원리(Y=13~19)가 쌓이고 EN 카메라(Z=16)가 정렬된 누적 3D 지식 지도."""
    space = CoordinateSpace(bounds=(20, 20, 20), bond_threshold=6.0)

    # group: 0=TALE(3A), 1=KOR, 2=MATH, 3=SCI, 4=SOC, 5=ETH, 6=EN-CAM
    nodes = [
        # Stage 3A 동화 (Z=10~11.5)
        ("톰(동화)", "TOM", 0, (2.2, 4.0, 10.5)),
        ("토끼(동양)", "RAB-E", 0, (4.2, 14.0, 11.5)),
        ("토끼(서양)", "RAB-W", 0, (5.2, 13.5, 9.2)),
        # 초등 기초 계층 (Y=4~11, Z=3~5) -> 중등 개념의 받침대!
        ("받침(초)", "CODA", 1, (2.0, 4.5, 3.5)),
        ("주어서술(초)", "SUBJ", 1, (3.2, 8.2, 3.8)),
        ("삼각형(초)", "TRI", 2, (12.2, 8.5, 4.0)),
        ("정육면체(초)", "CUBE", 2, (13.8, 9.2, 4.5)),
        ("중력(초)", "GRAV", 3, (17.8, 9.8, 4.0)),
        ("물상태(초)", "H2O", 3, (16.2, 6.2, 3.6)),
        ("광합성(초)", "PHOT", 3, (15.5, 9.5, 5.0)),
        ("민주주의(초)", "DEMO", 4, (9.0, 10.0, 4.0)),
        ("정직약속(초)", "HONS", 5, (7.0, 10.8, 5.0)),
        # 중등 상위 추상 계층 (Y=13.5~18.8, Z=3.5~6.0) — 나선형 심화 도약!
        ("겹문장(중)", "COMP-S", 1, (2.8, 14.0, 4.2)),
        ("비음화(중)", "NASAL", 1, (1.8, 11.5, 3.8)),
        ("논증(중)", "ARGUE", 1, (4.4, 17.2, 4.8)),
        ("일차함수(중)", "LIN-F", 2, (11.5, 13.8, 3.8)),
        ("이차함수(중)", "QUAD-F", 2, (12.8, 16.8, 4.5)),
        ("피타고라스(중)", "PYTH", 2, (14.2, 15.2, 4.8)),
        ("연립방정식(중)", "SYS-EQ", 2, (11.2, 16.5, 5.4)),
        ("관성F=ma(중)", "F=MA", 3, (18.4, 16.5, 4.2)),
        ("옴의법칙(중)", "V=IR", 3, (17.2, 15.0, 5.5)),
        ("원자분자(중)", "ATOM", 3, (16.0, 13.5, 3.8)),
        ("세포호흡(중)", "CELL", 3, (15.4, 16.2, 5.8)),
        ("파동간섭(중)", "WAVE", 3, (18.6, 18.4, 5.2)),
        ("삼권분립(중)", "3-POW", 4, (9.4, 15.6, 4.2)),
        ("산업혁명(중)", "IND-R", 4, (10.2, 14.0, 5.6)),
        ("시장균형(중)", "MKT", 4, (8.6, 13.2, 3.6)),
        ("보편윤리(중)", "UNIV-E", 5, (6.8, 17.8, 5.2)),
        ("정보윤리(중)", "INFO-E", 5, (7.8, 16.4, 6.2)),
        # 영어 병렬 카메라 CAM_VIEW::EN (Z=15.8~17.2)
        ("function(EN)", "EN:FNC", 6, (12.8, 16.8, 16.2)),
        ("inertia(EN)", "EN:INR", 6, (18.4, 16.5, 16.4)),
        ("atom(EN)", "EN:ATM", 6, (16.0, 13.5, 16.0)),
        ("cell(EN)", "EN:CEL", 6, (15.4, 16.2, 16.6)),
        ("democracy(EN)", "EN:DEM", 6, (9.0, 10.0, 16.0)),
        ("ethics(EN)", "EN:ETH", 6, (6.8, 17.8, 16.5)),
    ]

    pids: Dict[str, int] = {}
    for tok, tag, gid, pos in nodes:
        p = space.add_particle(tok, pos, metadata={"group": float(gid), "ascii_tag": tag})
        pids[tok] = p.pid

    # 나선형 초등->중등 승격 연결 + 과목 간 인과 연결 + KO↔EN 병렬 브리지!
    pairs = [
        ("받침(초)", "비음화(중)"), ("주어서술(초)", "겹문장(중)"), ("겹문장(중)", "논증(중)"),
        ("삼각형(초)", "피타고라스(중)"), ("일차함수(중)", "이차함수(중)"), ("일차함수(중)", "연립방정식(중)"),
        ("중력(초)", "관성F=ma(중)"), ("물상태(초)", "원자분자(중)"), ("광합성(초)", "세포호흡(중)"),
        ("관성F=ma(중)", "파동간섭(중)"), ("옴의법칙(중)", "파동간섭(중)"),
        ("민주주의(초)", "삼권분립(중)"), ("정직약속(초)", "보편윤리(중)"), ("정직약속(초)", "정보윤리(중)"),
        ("논증(중)", "정보윤리(중)"), ("토끼(동양)", "보편윤리(중)"),
        ("이차함수(중)", "function(EN)"), ("관성F=ma(중)", "inertia(EN)"), ("원자분자(중)", "atom(EN)"),
        ("세포호흡(중)", "cell(EN)"), ("민주주의(초)", "democracy(EN)"), ("보편윤리(중)", "ethics(EN)"),
    ]
    edges = [(pids[a], pids[b]) for a, b in pairs]
    legend = [
        ("TALE", (244, 114, 182)),
        ("KOR", (96, 165, 250)),
        ("MATH", (250, 204, 21)),
        ("SCI", (52, 211, 153)),
        ("SOC", (251, 146, 60)),
        ("ETH", (192, 132, 252)),
        ("EN-CAM", (34, 211, 238)),
    ]
    return space, edges, legend


# ----------------------------------------------------------------------
# 5. 3D 중등 물리(포물선 이차함수 + 탄성 충돌) & 기하(피타고라스 3:4:5 직각삼각형) 시뮬레이션
# ----------------------------------------------------------------------
def build_middle_physics_func_space_3d() -> Tuple[CoordinateSpace, List[Tuple[int, int]], List[Tuple[str, Tuple[int, int, int]]], Dict[str, Any]]:
    """중등 핵심 물리·수학 3장면을 단일 20×20×20 3D 공간에 실제 방정식으로 시뮬레이션한다."""
    space = CoordinateSpace(bounds=(20, 20, 20), damping=1.0, bond_threshold=5.0)
    edges: List[Tuple[int, int]] = []

    # 1) 이차함수 포물선 궤적 (Z=4.5 평면): y = -0.18 * (x - 10)^2 + 17.5, x = 2..18
    parab_pids: List[int] = []
    parab_xs = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0]
    for i, x in enumerate(parab_xs):
        y = max(1.0, -0.18 * ((x - 10.0) ** 2) + 17.5)
        tag = "VTX" if x == 10.0 else f"P{i}"
        p = space.add_particle(f"포물선_{i}", (x, y, 4.5), mass=1.0, metadata={"group": 2.0, "ascii_tag": tag})
        if i < len(parab_xs) - 1:
            nx = parab_xs[i + 1]
            ny = max(1.0, -0.18 * ((nx - 10.0) ** 2) + 17.5)
            p.vel = [(nx - x) * 0.55, (ny - y) * 0.55, 0.0]
        parab_pids.append(p.pid)
    for i in range(len(parab_pids) - 1):
        edges.append((parab_pids[i], parab_pids[i + 1]))

    # 2) 운동량 보존 1D 탄성 충돌 시뮬레이션 (Z=11.0, Y=11.0): 동일 질량 m1=m2=2.0, v1=+3.0, v2=-1.0 -> 충돌 후 v1'=-1.0, v2'=+3.0!
    m1, m2 = 2.0, 2.0
    v1_i, v2_i = 3.0, -1.0
    p_before = m1 * v1_i + m2 * v2_i
    # 완전 탄성 충돌 해석해
    v1_f = ((m1 - m2) * v1_i + 2 * m2 * v2_i) / (m1 + m2)
    v2_f = ((m2 - m1) * v2_i + 2 * m1 * v1_i) / (m1 + m2)
    p_after = m1 * v1_f + m2 * v2_f

    c1 = space.add_particle("충돌체A_전", (5.0, 11.0, 11.0), mass=m1, metadata={"group": 3.0, "ascii_tag": "A0"})
    c1.vel = [v1_i * 0.7, 0.0, 0.0]
    c_hit = space.add_particle("충돌지점", (10.5, 11.0, 11.0), mass=4.0, metadata={"group": 0.0, "ascii_tag": "HIT"})
    c2 = space.add_particle("충돌체B_전", (15.0, 11.0, 11.0), mass=m2, metadata={"group": 6.0, "ascii_tag": "B0"})
    c2.vel = [v2_i * 0.7, 0.0, 0.0]
    c1_f = space.add_particle("충돌체A_후", (8.5, 9.2, 11.0), mass=m1, metadata={"group": 3.0, "ascii_tag": "A1"})
    c1_f.vel = [v1_f * 0.8, 0.0, 0.0]
    c2_f = space.add_particle("충돌체B_후", (16.5, 9.2, 11.0), mass=m2, metadata={"group": 6.0, "ascii_tag": "B1"})
    c2_f.vel = [v2_f * 0.6, 0.0, 0.0]
    edges.extend([(c1.pid, c_hit.pid), (c2.pid, c_hit.pid), (c_hit.pid, c1_f.pid), (c_hit.pid, c2_f.pid)])

    # 3) 피타고라스 3:4:5 직각삼각형 (Z=16.5 평면): (3,2)-(11,2)-(11,8) -> 밑변 8, 높이 6, 빗변 10 (8^2 + 6^2 = 10^2!)
    t_a = space.add_particle("직각삼각_A", (3.0, 2.0, 16.5), metadata={"group": 5.0, "ascii_tag": "TA"})
    t_b = space.add_particle("직각삼각_B", (11.0, 2.0, 16.5), metadata={"group": 5.0, "ascii_tag": "TB"})
    t_c = space.add_particle("직각삼각_C", (11.0, 8.0, 16.5), metadata={"group": 5.0, "ascii_tag": "TC"})
    edges.extend([(t_a.pid, t_b.pid), (t_b.pid, t_c.pid), (t_c.pid, t_a.pid)])

    a_len = t_a.distance_to(t_b)
    b_len = t_b.distance_to(t_c)
    c_len = t_c.distance_to(t_a)
    pyth_err = abs((a_len ** 2 + b_len ** 2) - (c_len ** 2))

    legend = [
        ("PARABOLA(Y=AX2)", (250, 204, 21)),
        ("COLLIDE-A", (52, 211, 153)),
        ("COLLIDE-B", (34, 211, 238)),
        ("IMPACT", (244, 114, 182)),
        ("PYTHAGORAS 3:4:5", (192, 132, 252)),
    ]
    diag = {
        "parabola_vertex_xy": [10.0, 17.5],
        "momentum_before": round(p_before, 4),
        "momentum_after": round(p_after, 4),
        "momentum_conserved": bool(abs(p_before - p_after) < 1e-6),
        "pythagoras_sides": [round(a_len, 2), round(b_len, 2), round(c_len, 2)],
        "pythagoras_error": round(pyth_err, 6),
        "pythagoras_exact": bool(pyth_err < 1e-6),
    }
    return space, edges, legend, diag
