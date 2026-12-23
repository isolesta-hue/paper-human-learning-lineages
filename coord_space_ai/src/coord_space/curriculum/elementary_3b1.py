"""Stage 3B-1: 한국어 우선 초등 6대 과목 커리큘럼 + 3D 개념/물리·도형 좌표계 생성기 (`elementary_3b1.py`).

구성:
  1. **초등 6대 핵심 과목 (`ELEMENTARY_LESSONS`)**:
     - 국어(KOR) · 수학/도형(MATH) · 자연과학(SCI) · 사회(SOC) · 도덕(ETH) · 기초 영어 병렬(`CAM_VIEW::EN`)
     - 다중 관계(`definition`, `property`, `cause`, `moral`, `en_gloss`) + 다중 홉 인과 체인 포함!
  2. **오프라인 `.helixlib` 초등 백과사전 항목 (`ELEMENTARY_ENCYCLOPEDIA_PAGES`)**:
     - 내부 기억에는 미리 넣지 않고 오프라인 `.helixlib` 책장에만 수록해,
       에이전트가 인터넷 없이 스스로 책을 펼쳐 읽고 `0-BP`로 흡수하는지 검증!
  3. **3D 개념 좌표계 (`build_elementary_concept_space_3d`)**:
     - X축(도메인: 동화/국어 → 사회/도덕 → 수학 → 과학), Y축(추상도: 감각 → 규칙/도형 → 원리/가치),
       Z축(관점 카메라: 현실 → 동화/교훈 → 영어 병렬 `EN`)에 Stage 3A 동화 + Stage 3B-1 초등 개념을 배치!
  4. **3D 초등 기하·물리 시뮬레이션 (`build_elementary_physics_geom_space_3d`)**:
     - 실제 `CoordinateSpace (20×20×20)` + `GravityRule`을 구동해
       ① 정육면체(8개 꼭짓점, 12개 모서리), ② 중력 낙하 블록 → 받침대 정지, ③ 지구-달 공전 궤도를
       실제 3D 입자와 `XY/ZY/XZ` 3면도로 시각화한다!
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from ..rules import GravityRule
from ..space import CoordinateSpace

# ----------------------------------------------------------------------
# 1. 초등 6대 과목 직접 수업 커리큘럼 (한국어 우선 + 기초 영어 병렬 카메라)
# ----------------------------------------------------------------------
ELEMENTARY_LESSONS: List[Dict[str, str]] = [
    # [국어]
    {"subject": "국어", "scope": "현실", "entity": "주어", "relation": "definition", "value": "동작의주체"},
    {"subject": "국어", "scope": "현실", "entity": "서술어", "relation": "definition", "value": "주어의동작상태설명"},
    {"subject": "국어", "scope": "현실", "entity": "받침", "relation": "definition", "value": "음절끝자음종성"},
    {"subject": "국어", "scope": "현실", "entity": "비유", "relation": "definition", "value": "비슷한성질빗대기"},
    # [수학 · 도형]
    {"subject": "수학", "scope": "현실", "entity": "삼각형", "relation": "property", "value": "내각의합180도"},
    {"subject": "수학", "scope": "현실", "entity": "정사각형", "relation": "property", "value": "네변과네각이같음"},
    {"subject": "수학", "scope": "현실", "entity": "정육면체", "relation": "property", "value": "꼭짓점8개모서리12개면6개"},
    {"subject": "수학", "scope": "현실", "entity": "분수", "relation": "definition", "value": "전체를나눈부분비율"},
    {"subject": "수학", "scope": "현실", "entity": "곱셈", "relation": "definition", "value": "같은수의반복덧셈"},
    # [자연과학]
    {"subject": "과학", "scope": "현실", "entity": "중력", "relation": "definition", "value": "지구가물체를당기는힘"},
    {"subject": "과학", "scope": "현실", "entity": "얼음", "relation": "property", "value": "물의고체상태"},
    {"subject": "과학", "scope": "현실", "entity": "수증기", "relation": "property", "value": "물의기체상태"},
    {"subject": "과학", "scope": "현실", "entity": "자석", "relation": "property", "value": "다른극인력같은극척력"},
    {"subject": "과학", "scope": "현실", "entity": "지구", "relation": "property", "value": "태양주위공전행성"},
    {"subject": "과학", "scope": "현실", "entity": "달", "relation": "property", "value": "지구주위공전위성"},
    # [사회]
    {"subject": "사회", "scope": "현실", "entity": "나침반", "relation": "definition", "value": "방위동서남북지시도구"},
    {"subject": "사회", "scope": "현실", "entity": "민주주의", "relation": "definition", "value": "대화타협다수결의사결정"},
    {"subject": "사회", "scope": "현실", "entity": "생산", "relation": "definition", "value": "생활필요재화만들기"},
    {"subject": "사회", "scope": "현실", "entity": "소비", "relation": "definition", "value": "재화와서비스사용하기"},
    # [도덕]
    {"subject": "도덕", "scope": "현실", "entity": "정직", "relation": "moral", "value": "거짓없이사실말하기"},
    {"subject": "도덕", "scope": "현실", "entity": "약속", "relation": "moral", "value": "서로의신뢰지키기"},
    {"subject": "도덕", "scope": "현실", "entity": "배려", "relation": "moral", "value": "타인의입장먼저생각"},
    {"subject": "도덕", "scope": "현실", "entity": "공정", "relation": "moral", "value": "규칙따라치우침없이대함"},
    # [기초 영어 병렬 카메라 — CAM_VIEW::EN]
    {"subject": "영어", "scope": "EN", "entity": "water", "relation": "en_gloss", "value": "물"},
    {"subject": "영어", "scope": "EN", "entity": "gravity", "relation": "en_gloss", "value": "중력"},
    {"subject": "영어", "scope": "EN", "entity": "triangle", "relation": "en_gloss", "value": "삼각형"},
    {"subject": "영어", "scope": "EN", "entity": "cube", "relation": "en_gloss", "value": "정육면체"},
    {"subject": "영어", "scope": "EN", "entity": "honesty", "relation": "en_gloss", "value": "정직"},
    {"subject": "영어", "scope": "EN", "entity": "earth", "relation": "en_gloss", "value": "지구"},
]

# 초등 과학 다중 홉 인과 사슬 (Prim 확장 섬으로 추론 검증!)
ELEMENTARY_CAUSAL_CHAINS: List[Dict[str, Any]] = [
    {
        "name": "물의순환_3홉",
        "scope": "현실",
        "relation": "cause",
        "links": [("태양열", "바닷물증발"), ("바닷물증발", "구름응결"), ("구름응결", "빗방울형성")],
        "dest": ("빗방울형성", "강수순환"),
        "query_ent": "태양열",
        "expected": "강수순환",
    },
    {
        "name": "식물성장_3홉",
        "scope": "현실",
        "relation": "cause",
        "links": [("햇빛에너지", "잎엽록체"), ("잎엽록체", "광합성작용"), ("광합성작용", "포도당합성")],
        "dest": ("포도당합성", "식물성장"),
        "query_ent": "햇빛에너지",
        "expected": "식물성장",
    },
]

# ----------------------------------------------------------------------
# 2. 오프라인 `.helixlib` 백과사전 전용 항목 (내부 기억에 미리 넣지 않음 -> 능동 독서 검증!)
# ----------------------------------------------------------------------
ELEMENTARY_OFFLINE_BOOK_PAGES: List[Dict[str, Any]] = [
    {
        "book": "elem_textbook",
        "title": "초등 과학 - 지레의 원리",
        "scope": "현실",
        "entity": "지레",
        "relation": "definition",
        "value": "받침점이용작은힘큰물체이동",
        "passage": "지레는 받침점, 힘점, 작용점을 이용해 작은 힘으로 무거운 물체를 쉽게 들어 올리는 도구이다.",
        "keywords": ["지레", "받침점", "힘점", "도구"],
    },
    {
        "book": "elem_textbook",
        "title": "초등 수학 - 원주율 기초",
        "scope": "현실",
        "entity": "원주율",
        "relation": "property",
        "value": "원둘레를지름으로나눈약3.14",
        "passage": "원주율은 원의 둘레(원주)를 지름으로 나눈 일정한 비율로 약 3.14이다.",
        "keywords": ["원주율", "지름", "원둘레", "3.14"],
    },
    {
        "book": "elem_textbook",
        "title": "초등 사회 - 삼권분립 기초",
        "scope": "현실",
        "entity": "국회",
        "relation": "definition",
        "value": "국민대표로법률을만드는기관",
        "passage": "국회는 국민이 뽑은 대표들이 모여 나라에 필요한 법을 만들고 예산을 심의하는 기관이다.",
        "keywords": ["국회", "법률", "입법", "대표"],
    },
    {
        "book": "elem_textbook",
        "title": "초등 과학 - 증산작용",
        "scope": "현실",
        "entity": "증산작용",
        "relation": "definition",
        "value": "잎의기공으로물이수증기배출",
        "passage": "증산작용은 식물의 뿌리에서 흡수한 물이 잎의 기공을 통해 수증기 형태로 공기 중으로 빠져나가는 현상이다.",
        "keywords": ["증산작용", "기공", "수증기", "식물"],
    },
    {
        "book": "elem_en_dict",
        "title": "초등 영한사전 - compass",
        "scope": "EN",
        "entity": "compass",
        "relation": "en_gloss",
        "value": "나침반",
        "passage": "compass means 나침반, an instrument showing north, south, east, and west.",
        "keywords": ["compass", "north", "나침반"],
    },
    {
        "book": "elem_en_dict",
        "title": "초등 영한사전 - magnet",
        "scope": "EN",
        "entity": "magnet",
        "relation": "en_gloss",
        "value": "자석",
        "passage": "magnet means 자석, an object that attracts iron and has N and S poles.",
        "keywords": ["magnet", "pole", "자석"],
    },
]


# ----------------------------------------------------------------------
# 3. 3D 개념 좌표계 (20×20×20): Stage 3A 동화 + Stage 3B-1 초등 6대 과목
# ----------------------------------------------------------------------
def build_elementary_concept_space_3d() -> Tuple[CoordinateSpace, List[Tuple[int, int]], List[Tuple[str, Tuple[int, int, int]]]]:
    """Stage 3A 동화 + Stage 3B-1 초등 6대 과목 개념을 의미 물리축 (X=도메인, Y=추상도, Z=관점카메라)에 배치."""
    space = CoordinateSpace(bounds=(20, 20, 20), bond_threshold=5.5)

    # (token, ascii_tag, group_id, (x, y, z))
    # group: 0=TALE, 1=KOR, 2=MATH, 3=SCI, 4=SOC, 5=ETH, 6=ENG
    nodes = [
        # Stage 3A 동화 & 다중 관점 (Z=10..12)
        ("톰(동화)", "TOM", 0, (2.5, 4.5, 10.5)),
        ("토끼(동양)", "RAB-E", 0, (4.5, 15.5, 11.5)),
        ("토끼(서양)", "RAB-W", 0, (5.5, 15.0, 9.0)),
        ("아기여우", "FOX", 0, (3.2, 7.5, 10.0)),
        # 국어 (X=2..5, Z=3..5)
        ("받침(종성)", "CODA", 1, (2.2, 5.5, 3.5)),
        ("주어", "SUBJ", 1, (3.5, 9.5, 4.0)),
        ("서술어", "PRED", 1, (4.8, 10.0, 4.2)),
        ("비유", "META", 1, (4.0, 14.2, 5.5)),
        # 사회 & 도덕 (X=7..10, Z=3..6)
        ("나침반", "COMP", 4, (7.5, 5.0, 3.5)),
        ("생산소비", "ECON", 4, (8.8, 9.5, 4.5)),
        ("민주주의", "DEMO", 4, (9.8, 15.5, 4.0)),
        ("정직", "HONS", 5, (7.2, 16.5, 5.2)),
        ("약속", "PROM", 5, (8.0, 15.0, 6.2)),
        ("배려공정", "FAIR", 5, (9.2, 17.2, 5.8)),
        # 수학 & 도형 (X=11.5..14.8, Z=3..6)
        ("곱셈분수", "FRAC", 2, (11.8, 7.5, 3.5)),
        ("삼각형", "TRI", 2, (13.0, 11.2, 4.5)),
        ("정육면체", "CUBE", 2, (14.4, 12.0, 5.0)),
        ("원주율", "PI", 2, (13.6, 15.8, 4.0)),
        # 자연과학 (X=16..19, Z=3..6)
        ("물상태변화", "H2O", 3, (16.5, 7.0, 3.5)),
        ("자석", "MAG", 3, (17.2, 10.5, 4.8)),
        ("중력", "GRAV", 3, (18.4, 14.5, 4.0)),
        ("지구와달", "ERTH", 3, (18.8, 11.8, 5.8)),
        ("광합성", "PHOT", 3, (16.2, 13.8, 5.5)),
        # 영어 병렬 카메라 CAM_VIEW::EN (Z=15.5..17.5 — 현실 개념과 수직 Z축 정렬!)
        ("water(EN)", "EN:WTR", 6, (16.5, 7.0, 16.0)),
        ("gravity(EN)", "EN:GRV", 6, (18.4, 14.5, 16.5)),
        ("cube(EN)", "EN:CUB", 6, (14.4, 12.0, 16.0)),
        ("honesty(EN)", "EN:HNS", 6, (7.2, 16.5, 16.5)),
    ]

    name_to_pid: Dict[str, int] = {}
    for tok, tag, gid, pos in nodes:
        p = space.add_particle(tok, pos, metadata={"group": float(gid), "ascii_tag": tag})
        name_to_pid[tok] = p.pid

    # 의미론적/교차 카메라 결합선 (현실 개념 간 인과·분류 연결 + KO↔EN 병렬 연결!)
    semantic_pairs = [
        ("주어", "서술어"), ("받침(종성)", "주어"), ("비유", "토끼(동양)"),
        ("정직", "약속"), ("약속", "배려공정"), ("약속", "토끼(동양)"), ("정직", "민주주의"),
        ("삼각형", "정육면체"), ("곱셈분수", "원주율"), ("삼각형", "원주율"),
        ("중력", "지구와달"), ("물상태변화", "광합성"), ("자석", "나침반"),
        ("물상태변화", "water(EN)"), ("중력", "gravity(EN)"), ("정육면체", "cube(EN)"), ("정직", "honesty(EN)"),
    ]
    explicit_edges = [(name_to_pid[a], name_to_pid[b]) for a, b in semantic_pairs]

    legend = [
        ("TALE", (244, 114, 182)),
        ("KOR", (96, 165, 250)),
        ("MATH", (250, 204, 21)),
        ("SCI", (52, 211, 153)),
        ("SOC", (251, 146, 60)),
        ("ETH", (192, 132, 252)),
        ("EN-CAM", (34, 211, 238)),
    ]
    return space, explicit_edges, legend


# ----------------------------------------------------------------------
# 4. 3D 초등 기하(정육면체) + 물리(중력 낙하·받침) 실제 CoordinateSpace 시뮬레이션!
# ----------------------------------------------------------------------
def build_elementary_physics_geom_space_3d() -> Tuple[CoordinateSpace, List[Tuple[int, int]], List[Tuple[str, Tuple[int, int, int]]], Dict[str, Any]]:
    """초등 수학 정육면체(꼭짓점 8·모서리 12) + 초등 과학 중력 낙하(`GravityRule`) 실제 물리 시뮬레이션!"""
    space = CoordinateSpace(bounds=(20, 20, 20), damping=0.92, bond_threshold=6.0)
    edges: List[Tuple[int, int]] = []

    # 1) 초등 수학 도형: 좌측(X=2..7, Y=3..8, Z=4..9)에 실제 정육면체 꼭짓점 8개 + 모서리 12개 배치!
    c_pids: List[int] = []
    c_coords = [
        (2.5, 3.0, 4.0), (7.5, 3.0, 4.0), (7.5, 8.0, 4.0), (2.5, 8.0, 4.0),
        (2.5, 3.0, 9.0), (7.5, 3.0, 9.0), (7.5, 8.0, 9.0), (2.5, 8.0, 9.0),
    ]
    for i, pos in enumerate(c_coords):
        p = space.add_particle(f"정육면체_V{i}", pos, mass=10.0, metadata={"group": 2.0, "ascii_tag": f"C{i}"})
        c_pids.append(p.pid)
    cube_edge_idx = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for a, b in cube_edge_idx:
        edges.append((c_pids[a], c_pids[b]))

    # 2) 초등 과학 중력 낙하 실험: 우측(X=14, Z=13)에서 높이 Y=17.5 -> 받침대(Y=4.0)로 실제 중력 적분!
    p_sup = space.add_particle("받침대(지구)", (14.0, 4.0, 13.0), mass=100.0, metadata={"group": 4.0, "ascii_tag": "SUPP"})
    p_ball = space.add_particle("낙하공", (14.0, 17.5, 13.0), mass=1.0, metadata={"group": 3.0, "ascii_tag": "FALL"})
    y_start = p_ball.pos[1]

    # 실제 중력 규칙(아래 방향 -Y 가속 + 지면/받침대 정지 충돌) 12스텝 실행!
    gravity_y = -9.8
    trace_pids: List[int] = []
    for step in range(12):
        # 궤적 잔상 기록 (3스텝마다)
        if step in (0, 4, 8):
            tr = space.add_particle(f"궤적_t{step}", tuple(p_ball.pos), mass=1.0, metadata={"group": 0.0, "ascii_tag": f"T{step}"})
            trace_pids.append(tr.pid)
        forces = {p_ball.pid: (0.0, gravity_y * p_ball.mass, 0.0)}
        space.apply_forces(forces, dt=0.18)
        # 받침대 위(Y=5.2)에 닿으면 지지력(수직항력)으로 정지!
        if p_ball.pos[1] <= 5.2:
            p_ball.pos[1] = 5.2
            p_ball.vel[1] = 0.0

    for idx in range(len(trace_pids) - 1):
        edges.append((trace_pids[idx], trace_pids[idx + 1]))
    edges.append((trace_pids[-1], p_ball.pid))
    edges.append((p_ball.pid, p_sup.pid))

    # 3) 태양-지구-달 공전 배치 (X=12..18, Y=14, Z=4..6)
    p_sun = space.add_particle("태양", (14.5, 14.5, 5.0), mass=50.0, metadata={"group": 5.0, "ascii_tag": "SUN"})
    p_earth = space.add_particle("지구", (17.8, 14.5, 5.0), mass=3.0, metadata={"group": 6.0, "ascii_tag": "EARTH"})
    p_moon = space.add_particle("달", (18.8, 16.0, 6.2), mass=0.5, metadata={"group": 1.0, "ascii_tag": "MOON"})
    p_earth.vel = [0.0, 1.8, 1.2]
    edges.append((p_sun.pid, p_earth.pid))
    edges.append((p_earth.pid, p_moon.pid))

    legend = [
        ("CUBE(MATH)", (250, 204, 21)),
        ("FALL(GRAV)", (52, 211, 153)),
        ("TRACE", (244, 114, 182)),
        ("SUPPORT", (251, 146, 60)),
        ("SUN", (192, 132, 252)),
        ("EARTH", (34, 211, 238)),
        ("MOON", (96, 165, 250)),
    ]
    sim_diag = {
        "cube_vertices": len(c_pids),
        "cube_edges": len(cube_edge_idx),
        "ball_y_start": round(y_start, 2),
        "ball_y_final": round(p_ball.pos[1], 2),
        "landed_on_support": bool(abs(p_ball.pos[1] - 5.2) < 0.05),
        "gravity_steps": 12,
    }
    return space, edges, legend, sim_diag
