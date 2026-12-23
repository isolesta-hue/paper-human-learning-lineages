r"""Stage 3B-4: 대학 입문 6대 학문군 공통 기초 + 전공별 동음이의어 직교 카메라 + 다학제 6홉 복합 인과 + 학습속도/내부고민 계측 + 3D 푸리에 파동합성·고유벡터 3면도 (`univ_3b4.py`).

핵심 설계:
  1. **대학 1~2학년 6대 학문군 공통 기초 (`UNIV_LESSONS`, 36개 개념, 100% 자연 띄어쓰기 + OpenStax EN)**:
     - 수학(선형대수·확률통계·해석) · 물리(전자기·양자·통계역학) · 전산(정보이론·알고리즘) ·
       생명·신경(활동전위·시냅스가소성) · 경제(게임이론·거시) · 철학·인지(반증가능성·메타인지) + OpenStax EN!
  2. **전공별 동음이의어 직교 카메라 (`UNIV_DISCIPLINE_HOMONYMS`, 8건)**:
     - 같은 단어(`평형`, `장`, `핵`)가 `물리 / 화학 / 경제 / 수학 / 전산` 카메라에서 간섭 0%로 분리 공존!
  3. **다학제 6홉 복합 인과 사슬 (`UNIV_MULTIDISCIPLINE_6HOP_CHAINS`, 3건)**:
     - 광통신(물리->전산) · 기억응고화(분자생물->신경->인지) · 시장정보균형(정보이론->게임이론->경제)
  4. **오프라인 `.helixlib v4` 대학 전공·OpenStax 추가 항목 (`UNIV_OFFLINE_BOOK_PAGES`, 6페이지)**
  5. **사용자 요청 3대 심층 계측 모듈**:
     - 누적 규모별 학습 속도(`ms/concept` 0-BP 쓰기 속도 추이 + 선행 지식 스캐폴딩 학습 횟수 단축 + 독서 후 직답 가속비)
     - 백과사전 열람 직전 내부 고민 단계·소요시간·타 전공 카메라 스캔 추적
     - 내부 해결 불가 판정 기준(Gate 1: `top1_echo / SCR / H_norm / p_unknown / P-Frame`) & 백과사전 미발견 판정 기준(Gate 2: `wave_score < 0.58`)
  6. **3D 좌표계(`20×20×20`) & `XY/ZY/XZ` 3면도 2종**:
     - 5단계 누적 다학제 3D 지식 성좌 + 전공 동음이의어 카메라
     - 푸리에 파동 합성($f(\theta)=\sin\theta + \frac{1}{3}\sin 3\theta + \frac{1}{5}\sin 5\theta$) 분해 & 선형대수 고유벡터 불변 변환($A\mathbf{v}=\lambda\mathbf{v}$)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np

from ..space import CoordinateSpace

# ----------------------------------------------------------------------
# 1. 대학 입문 6대 학문군 공통 기초 (36개 개념, 100% 자연 띄어쓰기 + OpenStax EN)
# ----------------------------------------------------------------------
UNIV_LESSONS: List[Dict[str, str]] = [
    # [대학 수학: 선형대수 · 확률통계 · 최적화]
    {"subject": "수학", "scope": "현실", "entity": "고유벡터", "relation": "definition", "value": "선형 변환을 적용해도 방향은 변하지 않고 상수배 크기만 변하는 영이 아닌 벡터"},
    {"subject": "수학", "scope": "현실", "entity": "행렬식", "relation": "definition", "value": "선형 변환이 공간의 부피를 확대하거나 축소하는 비율과 가역성을 판별하는 스칼라 값"},
    {"subject": "수학", "scope": "현실", "entity": "푸리에급수", "relation": "definition", "value": "주기 함수를 서로 직교하는 기본 주파수와 정수배 고조파 정현파의 합으로 전개하는 표현"},
    {"subject": "수학", "scope": "현실", "entity": "중심극한정리", "relation": "property", "value": "독립 표본의 평균 분포는 표본 수가 커질수록 원래 분포와 무관하게 정규분포에 수렴함"},
    {"subject": "수학", "scope": "현실", "entity": "경사하강법", "relation": "definition", "value": "손실 함수의 기울기 반대 방향으로 매개변수를 반복 갱신해 최솟값을 찾는 최적화 기법"},
    {"subject": "수학", "scope": "현실", "entity": "라그랑주승수", "relation": "definition", "value": "등식 제약 조건 아래에서 다변수 함수의 극값을 구하기 위해 보조 변수를 도입하는 방법"},
    # [대학 물리: 전자기 · 양자 · 통계역학]
    {"subject": "물리", "scope": "현실", "entity": "맥스웰방정식", "relation": "property", "value": "전기장과 자기장의 상호 유도와 빛이 전자기파임을 네 개의 장 방정식으로 통합 설명함"},
    {"subject": "물리", "scope": "현실", "entity": "파동함수", "relation": "definition", "value": "양자계의 상태를 기술하며 절댓값 제곱이 입자의 관측 확률 밀도를 결정하는 복소 함수"},
    {"subject": "물리", "scope": "현실", "entity": "불확정성원리", "relation": "property", "value": "입자의 위치와 운동량은 동시에 임의의 정밀도로 측정할 수 없으며 오차 곱의 하한이 존재함"},
    {"subject": "물리", "scope": "현실", "entity": "볼츠만엔트로피", "relation": "definition", "value": "거시 상태에 대응하는 미시 상태의 경우의 수 로그에 비례하는 통계역학적 무질서도 척도"},
    {"subject": "물리", "scope": "현실", "entity": "공명진동수", "relation": "definition", "value": "외부 구동 진동수가 계의 고유 진동수와 일치해 진폭이 극대화되는 주파수"},
    # [대학 전산: 정보이론 · 알고리즘 · 복잡도]
    {"subject": "전산", "scope": "현실", "entity": "섀넌엔트로피", "relation": "definition", "value": "확률 분포의 평균 정보량이자 불확실성을 비트 단위로 정량화하는 정보이론 핵심 척도"},
    {"subject": "전산", "scope": "현실", "entity": "시간복잡도", "relation": "definition", "value": "입력 크기 증가에 따라 알고리즘의 기본 연산 횟수가 증가하는 점근적 성장률"},
    {"subject": "전산", "scope": "현실", "entity": "해시충돌", "relation": "definition", "value": "서로 다른 두 입력 키가 동일한 해시 주소로 사상되어 별도 해소 전략이 필요한 현상"},
    {"subject": "전산", "scope": "현실", "entity": "동적계획법", "relation": "definition", "value": "중복되는 부분 문제의 해를 저장해 재사용함으로써 전체 최적화 계산을 가속하는 기법"},
    {"subject": "전산", "scope": "현실", "entity": "베이즈추론", "relation": "definition", "value": "사전 믿음과 관측 데이터의 우도를 결합해 가설의 사후 확률 분포를 갱신하는 통계 추론"},
    # [대학 생명·신경: 분자생물 · 뇌과학]
    {"subject": "생명", "scope": "현실", "entity": "활동전위", "relation": "definition", "value": "뉴런 축삭 막을 가로지르는 이온 통로 개폐로 발생하는 실무율 전기 신호 스파이크"},
    {"subject": "생명", "scope": "현실", "entity": "시냅스가소성", "relation": "definition", "value": "반복된 신경 활동 패턴에 따라 시냅스 연결 강도가 강화되거나 약화되는 학습과 기억의 기전"},
    {"subject": "생명", "scope": "현실", "entity": "후성유전학", "relation": "definition", "value": "DNA 염기서열 자체는 바꾸지 않고 메틸화 등 조절 표지로 유전자 발현을 변화시키는 현상"},
    {"subject": "생명", "scope": "현실", "entity": "항체항원반응", "relation": "definition", "value": "면역계 항체가 특정 외부 항원의 입체 구조에 특이적으로 결합해 무력화하는 방어 기전"},
    # [대학 경제: 게임이론 · 미시 · 거시]
    {"subject": "경제", "scope": "현실", "entity": "내쉬균형", "relation": "definition", "value": "상대방의 전략이 주어졌을 때 어느 참여자도 단독으로 전략을 바꿀 유인이 없는 균형 상태"},
    {"subject": "경제", "scope": "현실", "entity": "정보비대칭", "relation": "definition", "value": "거래 당사자 간 보유 정보의 격차로 역선택이나 도덕적 해이가 발생하는 시장 실패 원인"},
    {"subject": "경제", "scope": "현실", "entity": "외부효과", "relation": "definition", "value": "한 경제 주체의 행위가 시장 가격을 거치지 않고 제삼자의 후생에 의도치 않은 영향을 미치는 현상"},
    {"subject": "경제", "scope": "현실", "entity": "실질금리", "relation": "definition", "value": "명목 금리에서 기대 인플레이션율을 차감해 실제 화폐 구매력 기준 자본 비용을 나타낸 이자율"},
    # [대학 철학·인지: 인식론 · 과학철학 · 메타인지]
    {"subject": "철학", "scope": "현실", "entity": "반증가능성", "relation": "definition", "value": "과학 이론이 경험적 관찰과 실험을 통해 틀렸음을 입증할 수 있는 조건을 갖추어야 한다는 기준"},
    {"subject": "철학", "scope": "현실", "entity": "오컴의면도날", "relation": "property", "value": "동일한 현상을 똑같이 잘 설명하는 가설 중 불필요한 가정이 가장 적은 단순한 설명을 우선함"},
    {"subject": "철학", "scope": "현실", "entity": "패러다임전환", "relation": "definition", "value": "기존 이론이 설명하지 못하는 변칙 사례가 누적되어 과학 공동체의 기본 이론 틀이 교체되는 과정"},
    {"subject": "철학", "scope": "현실", "entity": "메타인지", "relation": "definition", "value": "자신이 무엇을 알고 무엇을 모르는지 스스로 점검하고 탐색 전략을 조절하는 고차 인지 능력"},
    # [OpenStax 대학 영문 병렬 카메라 — CAM_VIEW::EN]
    {"subject": "영어", "scope": "EN", "entity": "eigenvector", "relation": "en_gloss", "value": "고유벡터 (선형 변환 후에도 방향이 보존되는 핵심 축 벡터)"},
    {"subject": "영어", "scope": "EN", "entity": "shannon_entropy", "relation": "en_gloss", "value": "섀넌 엔트로피 (확률 분포의 불확실성과 평균 정보량 척도)"},
    {"subject": "영어", "scope": "EN", "entity": "nash_equilibrium", "relation": "en_gloss", "value": "내쉬 균형 (어느 참여자도 단독 이탈할 유인이 없는 게임이론 균형)"},
    {"subject": "영어", "scope": "EN", "entity": "falsifiability", "relation": "en_gloss", "value": "반증 가능성 (경험적 실험으로 거짓을 가릴 수 있는 과학 이론의 기준)"},
    {"subject": "영어", "scope": "EN", "entity": "action_potential", "relation": "en_gloss", "value": "활동 전위 (뉴런 축삭을 따라 전파되는 전기적 신경 신호)"},
    {"subject": "영어", "scope": "EN", "entity": "fourier_series", "relation": "en_gloss", "value": "푸리에 급수 (주기 신호를 직교 정현파 성분으로 분해하는 급수)"},
    {"subject": "영어", "scope": "EN", "entity": "uncertainty_principle", "relation": "en_gloss", "value": "불확정성 원리 (위치와 운동량의 동시 정밀 측정 한계)"},
    {"subject": "영어", "scope": "EN", "entity": "metacognition", "relation": "en_gloss", "value": "메타인지 (자신의 지식 한계와 불확실성을 스스로 감시하는 능력)"},
]

# ----------------------------------------------------------------------
# 2. 대학 전공별 동음이의어 직교 카메라 (같은 용어, 다른 학과 뜻 0% 간섭 공존!)
# ----------------------------------------------------------------------
UNIV_DISCIPLINE_HOMONYMS: List[Dict[str, str]] = [
    {"discipline": "물리", "scope": "물리", "entity": "평형", "relation": "definition", "value": "물체에 작용하는 알짜힘과 알짜돌림힘이 모두 0인 역학적 정지 또는 등속 상태"},
    {"discipline": "화학", "scope": "화학", "entity": "평형", "relation": "definition", "value": "정반응 속도와 역반응 속도가 같아져 겉보기 농도 변화가 멈춘 동적 가역 상태"},
    {"discipline": "경제", "scope": "경제", "entity": "평형", "relation": "definition", "value": "시장 수요량과 공급량이 일치하거나 모든 참여자가 전략을 바꿀 유인이 없는 균형 상태"},
    {"discipline": "물리", "scope": "물리", "entity": "장", "relation": "definition", "value": "공간의 모든 점에 스칼라나 벡터 물리량이 연속적으로 분포된 물리적 매개 공간"},
    {"discipline": "수학", "scope": "수학", "entity": "장", "relation": "definition", "value": "덧셈과 곱셈 및 0이 아닌 원소의 역원이 닫혀 있는 대수 구조인 체"},
    {"discipline": "전산", "scope": "전산", "entity": "장", "relation": "definition", "value": "데이터베이스 레코드나 구조체 내부에서 단일 속성을 저장하는 개별 데이터 칸"},
    {"discipline": "수학", "scope": "수학", "entity": "핵", "relation": "definition", "value": "선형 변환에 의해 영벡터로 사상되는 정의역 원소들의 부분 공간"},
    {"discipline": "전산", "scope": "전산", "entity": "핵", "relation": "definition", "value": "운영체제에서 하드웨어 자원 할당과 프로세스 스케줄링을 직접 제어하는 핵심 커널"},
]

# ----------------------------------------------------------------------
# 3. 다학제 6홉 복합 인과 사슬 (`prim_expanding_island_6hop` 검증!)
# ----------------------------------------------------------------------
UNIV_MULTIDISCIPLINE_6HOP_CHAINS: List[Dict[str, Any]] = [
    {
        "name": "양자광통신_물리전산_6홉",
        "scope": "현실",
        "relation": "cause",
        "links": [
            ("반도체레이저방출", "광섬유전반사전파"),
            ("광섬유전반사전파", "광검출기전류변환"),
            ("광검출기전류변환", "아날로그디지털샘플링"),
            ("아날로그디지털샘플링", "푸리에주파수복조"),
            ("푸리에주파수복조", "오류정정부호복원"),
            ("오류정정부호복원", "원거리패킷무손실수신"),
        ],
        "dest": ("원거리패킷무손실수신", "잡음 채널 너머 무손실 원거리 디지털 정보 전송"),
        "query_ent": "반도체레이저방출",
        "expected": "잡음 채널 너머 무손실 원거리 디지털 정보 전송",
    },
    {
        "name": "기억응고화_생물신경인지_6홉",
        "scope": "현실",
        "relation": "cause",
        "links": [
            ("감각자극수용체활성", "나트륨이온통로개방"),
            ("나트륨이온통로개방", "축삭활동전위전도"),
            ("축삭활동전위전도", "시냅스전달물질방출"),
            ("시냅스전달물질방출", "장기강화시냅스가소성"),
            ("장기강화시냅스가소성", "수면중해마재생파"),
            ("수면중해마재생파", "신피질회로재조직"),
        ],
        "dest": ("신피질회로재조직", "일시적 경험의 안정적 장기 기억 정착"),
        "query_ent": "감각자극수용체활성",
        "expected": "일시적 경험의 안정적 장기 기억 정착",
    },
    {
        "name": "시장정보균형_정보게임경제_6홉",
        "scope": "현실",
        "relation": "cause",
        "links": [
            ("신규거시지표공시", "정보엔트로피급감"),
            ("정보엔트로피급감", "투자자사후확률갱신"),
            ("투자자사후확률갱신", "기대수익포트폴리오조정"),
            ("기대수익포트폴리오조정", "시장호가주문재배치"),
            ("시장호가주문재배치", "초과수요수렴소멸"),
            ("초과수요수렴소멸", "균형가격재형성"),
        ],
        "dest": ("균형가격재형성", "새로운 정보가 반영된 효율적 시장 균형 가격 형성"),
        "query_ent": "신규거시지표공시",
        "expected": "새로운 정보가 반영된 효율적 시장 균형 가격 형성",
    },
]

# ----------------------------------------------------------------------
# 4. 오프라인 `.helixlib v4` 대학 전공·OpenStax 백과사전 전용 항목 (능동 고민·독서·가속 계측용)
# ----------------------------------------------------------------------
UNIV_OFFLINE_BOOK_PAGES: List[Dict[str, Any]] = [
    {
        "book": "univ_stem_ref",
        "title": "대학 선형대수 - 고유값 분해 (Eigendecomposition)",
        "scope": "현실",
        "entity": "고유값분해",
        "relation": "definition",
        "value": "정사각 행렬을 고유벡터 기저와 고유값 대각 행렬의 곱으로 분해해 선형 연산을 단순화하는 기법",
        "passage": "고유값 분해는 행렬을 독립된 고유 축 방향으로 분리해 거듭제곱 연산과 진동 모드 해석을 직관적으로 수행하게 한다.",
        "keywords": ["고유값", "고유벡터", "대각화", "선형대수"],
    },
    {
        "book": "univ_stem_ref",
        "title": "대학 정보통신 - 나이퀴스트 표본화 정리",
        "scope": "현실",
        "entity": "나이퀴스트정리",
        "relation": "property",
        "value": "연속 신호를 왜곡 없이 복원하려면 최고 주파수의 2배 이상 속도로 표본화해야 함",
        "passage": "나이퀴스트-섀넌 표본화 정리는 에일리어싱 없이 아날로그 파동을 디지털 샘플로 무손실 재구성하는 최소 표본화 주파수를 규정한다.",
        "keywords": ["나이퀴스트", "표본화", "주파수", "에일리어싱"],
    },
    {
        "book": "univ_stem_ref",
        "title": "대학 물리화학 - 깁스 자유 에너지 (Gibbs Free Energy)",
        "scope": "현실",
        "entity": "깁스자유에너지",
        "relation": "definition",
        "value": "일정한 온도와 압력에서 화학 반응의 자발적 진행 방향과 최대 유용 일을 판별하는 열역학 함수",
        "passage": "깁스 자유 에너지 변화량 ΔG가 음수이면 해당 정온·정압 화학 반응은 외부 도움 없이 자발적으로 진행된다.",
        "keywords": ["깁스", "자유에너지", "자발성", "열역학"],
    },
    {
        "book": "univ_stem_ref",
        "title": "대학 신경과학 - 시냅스 가지치기 (Synaptic Pruning)",
        "scope": "현실",
        "entity": "시냅스가지치기",
        "relation": "definition",
        "value": "발달과 학습 과정에서 덜 쓰이는 약한 시냅스를 제거하고 핵심 회로의 효율과 신호대잡음비를 높이는 과정",
        "passage": "뇌는 초기 과잉 생성된 시냅스 가운데 자주 활성화되는 연결만 보존하고 불필요한 잡음 연결을 정리해 연산 효율을 극대화한다.",
        "keywords": ["시냅스", "가지치기", "신경회로", "발달"],
    },
    {
        "book": "univ_openstax_en",
        "title": "OpenStax Linear Algebra - Singular Value Decomposition",
        "scope": "EN",
        "entity": "singular_value",
        "relation": "en_gloss",
        "value": "특잇값 (임의 직사각 행렬의 직교 축별 신축 크기를 나타내는 비음수 스칼라)",
        "passage": "Singular value decomposition generalizes eigendecomposition to any rectangular matrix for compression and denoising.",
        "keywords": ["singular", "svd", "matrix", "orthogonal"],
    },
    {
        "book": "univ_openstax_en",
        "title": "OpenStax Economics - Pareto Efficiency",
        "scope": "EN",
        "entity": "pareto_efficiency",
        "relation": "en_gloss",
        "value": "파레토 효율 (다른 사람의 후생을 해치지 않고는 누구의 후생도 더 개선할 수 없는 자원 배분 상태)",
        "passage": "An allocation is Pareto efficient when no reallocation can make at least one individual better off without making another worse off.",
        "keywords": ["pareto", "efficiency", "allocation", "economics"],
    },
]

# 대학 심화 개념 학습 시 기존 초·중·고 선행 지식 재사용(스캐폴딩 전이) 매핑
UNIV_SCAFFOLDING_REUSE_MAP: List[Dict[str, Any]] = [
    {
        "univ_concept": "푸리에급수",
        "prerequisites": [("현실", "복소수", "definition"), ("현실", "오일러공식", "property"), ("현실", "푸리에변환", "definition")],
    },
    {
        "univ_concept": "섀넌엔트로피",
        "prerequisites": [("현실", "조건부확률", "definition"), ("현실", "열역학제2법칙", "property"), ("현실", "베이즈정리", "definition")],
    },
    {
        "univ_concept": "고유벡터",
        "prerequisites": [("현실", "벡터", "definition"), ("현실", "피타고라스정리", "property"), ("현실", "미분", "definition")],
    },
    {
        "univ_concept": "내쉬균형",
        "prerequisites": [("현실", "기회비용", "definition"), ("현실", "비교우위", "property"), ("현실", "시장균형가격", "definition")],
    },
]


# ----------------------------------------------------------------------
# 5. 5단계 누적 다학제 3D 개념 좌표계 + 전공 동음이의어 직교 카메라
# ----------------------------------------------------------------------
def build_univ_concept_space_3d() -> Tuple[CoordinateSpace, List[Tuple[int, int]], List[Tuple[str, Tuple[int, int, int]]]]:
    """초·중·고 토대 -> 대학 6대 학문군 최상층 + 중앙 전공 동음이의어 카메라(Z=9~13) + 후방 OpenStax EN(Z=16.5)."""
    space = CoordinateSpace(bounds=(20, 20, 20), bond_threshold=6.0)
    nodes = [
        # 초·중·고 토대 (Y=4~12, Z=3.5~5.0)
        ("초중고_논리", "LOGIC", 1, (2.8, 8.0, 4.0)),
        ("고등_미적분", "CALC", 2, (11.5, 10.5, 4.0)),
        ("고등_오일러푸리에", "EUL-F", 2, (14.0, 11.5, 4.6)),
        ("고등_열역학광전", "THERM", 3, (17.6, 11.0, 4.2)),
        ("고등_유전자발현", "DNA-E", 3, (15.5, 9.8, 4.8)),
        ("고등_기회비용", "OPP-C", 4, (8.5, 10.5, 4.0)),
        ("고등_AI안전윤리", "AI-SF", 5, (5.5, 11.2, 4.8)),
        # 대학 6대 학문군 최상층 (Y=14.8~19.2, Z=3.5~5.6)
        ("고유벡터행렬", "EIGEN", 2, (11.2, 16.2, 4.0)),
        ("푸리에급수", "F-SER", 2, (13.4, 18.8, 4.6)),
        ("중심극한경사", "CLT-G", 2, (12.2, 14.8, 5.2)),
        ("맥스웰양자파동", "Q-WAV", 3, (18.4, 17.5, 4.2)),
        ("볼츠만공명", "BOLTZ", 3, (17.2, 15.2, 5.0)),
        ("섀넌엔트로피", "SHANN", 1, (14.8, 17.2, 5.4)),
        ("알고리즘DP", "ALG-D", 1, (15.2, 14.6, 3.8)),
        ("활동전위시냅스", "NEURO", 3, (16.4, 19.0, 5.4)),
        ("내쉬균형", "NASH", 4, (8.8, 16.5, 4.2)),
        ("정보비대칭외부", "ASYM", 4, (9.8, 18.6, 5.0)),
        ("반증오컴패러", "FALSI", 5, (4.2, 16.6, 4.2)),
        ("메타인지", "META", 5, (6.2, 19.0, 5.2)),
        # 중앙 전공별 동음이의어 직교 카메라 (Z=8.8~13.2, 분홍 DISC-CAM)
        ("평형(물리)", "EQ:PH", 0, (17.8, 14.0, 9.4)),
        ("평형(화학)", "EQ:CH", 0, (16.6, 14.0, 11.4)),
        ("평형(경제)", "EQ:EC", 0, (8.8, 14.0, 13.0)),
        ("장(물리)", "FD:PH", 0, (18.4, 18.2, 9.6)),
        ("장(수학)", "FD:MA", 0, (11.2, 18.2, 11.4)),
        ("장(전산)", "FD:CS", 0, (14.8, 18.2, 13.0)),
        # 후방 OpenStax 대학 영문 병렬 카메라 (Z=16.2~17.2, 청록 OPENSTAX-U)
        ("eigenvector", "EN:EG", 6, (11.2, 16.2, 16.4)),
        ("shannon_ent", "EN:SH", 6, (14.8, 17.2, 16.6)),
        ("action_pot", "EN:AP", 6, (16.4, 19.0, 16.5)),
        ("nash_eq", "EN:NS", 6, (8.8, 16.5, 16.4)),
        ("falsify", "EN:FL", 6, (4.2, 16.6, 16.4)),
        ("metacog", "EN:MC", 6, (6.2, 19.0, 16.8)),
    ]

    pids: Dict[str, int] = {}
    for tok, tag, gid, pos in nodes:
        p = space.add_particle(tok, pos, metadata={"group": float(gid), "ascii_tag": tag})
        pids[tok] = p.pid

    pairs = [
        ("고등_미적분", "고유벡터행렬"), ("고등_미적분", "중심극한경사"), ("고등_오일러푸리에", "푸리에급수"),
        ("푸리에급수", "섀넌엔트로피"), ("고등_열역학광전", "맥스웰양자파동"), ("고등_열역학광전", "볼츠만공명"),
        ("볼츠만공명", "섀넌엔트로피"), ("섀넌엔트로피", "알고리즘DP"), ("고등_유전자발현", "활동전위시냅스"),
        ("고등_기회비용", "내쉬균형"), ("내쉬균형", "정보비대칭외부"), ("초중고_논리", "반증오컴패러"),
        ("고등_AI안전윤리", "메타인지"), ("반증오컴패러", "메타인지"),
        ("볼츠만공명", "평형(물리)"), ("볼츠만공명", "평형(화학)"), ("내쉬균형", "평형(경제)"),
        ("맥스웰양자파동", "장(물리)"), ("고유벡터행렬", "장(수학)"), ("섀넌엔트로피", "장(전산)"),
        ("고유벡터행렬", "eigenvector"), ("섀넌엔트로피", "shannon_ent"), ("활동전위시냅스", "action_pot"),
        ("내쉬균형", "nash_eq"), ("반증오컴패러", "falsify"), ("메타인지", "metacog"),
    ]
    edges = [(pids[a], pids[b]) for a, b in pairs]
    legend = [
        ("DISC-CAM", (244, 114, 182)),
        ("CS-INFO", (96, 165, 250)),
        ("MATH-LA", (250, 204, 21)),
        ("PHY-BIO", (52, 211, 153)),
        ("ECON", (251, 146, 60)),
        ("PHIL-COG", (192, 132, 252)),
        ("OPENSTAX-U", (34, 211, 238)),
    ]
    return space, edges, legend


# ----------------------------------------------------------------------
# 6. 3D 대학 푸리에 파동 합성(1+3+5 고조파) + 선형대수 고유벡터 불변 변환 시뮬레이터
# ----------------------------------------------------------------------
def build_univ_fourier_eigen_space_3d() -> Tuple[CoordinateSpace, List[Tuple[int, int]], List[Tuple[str, Tuple[int, int, int]]], Dict[str, Any]]:
    """푸리에 정현파 합성(k=1, k=3 -> 사각파 근사 k=1+3+5, Z축 분리) + 대칭행렬 고유벡터 불변 변환 시뮬레이션."""
    space = CoordinateSpace(bounds=(20, 20, 20), damping=1.0, bond_threshold=5.0)
    edges: List[Tuple[int, int]] = []

    # 1) 푸리에 고조파 분해 & 합성 (x in [2..18], theta in [0..2*pi])
    #    - Z=9.0  : 기본파 k=1 (청록)
    #    - Z=13.2 : 3고조파 k=3 (보라)
    #    - Z=17.4 : 푸리에 합성파 k=1 + (1/3)k=3 + (1/5)k=5 (초록, 사각파 근사!)
    n_pts = 17
    f1_pids, f3_pids, fsum_pids = [], [], []
    sum_vals = []
    for i in range(n_pts):
        x = 2.0 + i * 1.0
        th = (i / (n_pts - 1)) * 2.0 * math.pi
        y1 = 14.2 + 2.6 * math.sin(th)
        y3 = 14.2 + 1.4 * math.sin(3.0 * th)
        s_raw = math.sin(th) + (1.0 / 3.0) * math.sin(3.0 * th) + (1.0 / 5.0) * math.sin(5.0 * th)
        sum_vals.append(s_raw)
        ys = 14.2 + 2.6 * s_raw

        t1 = "K1" if i == 4 else ""
        t3 = "K3" if i == 2 else ""
        ts = "SUM" if i == 4 else ("S0" if i == 0 else ("SN" if i == 16 else ""))

        f1_pids.append(space.add_particle(f"F1_{i}", (x, y1, 9.0), metadata={"group": 6.0, "ascii_tag": t1}).pid)
        f3_pids.append(space.add_particle(f"F3_{i}", (x, y3, 13.2), metadata={"group": 5.0, "ascii_tag": t3}).pid)
        fsum_pids.append(space.add_particle(f"FS_{i}", (x, ys, 17.4), metadata={"group": 3.0, "ascii_tag": ts}).pid)

    for arr in (f1_pids, f3_pids, fsum_pids):
        for i in range(len(arr) - 1):
            edges.append((arr[i], arr[i + 1]))

    # 2) 선형대수 고유벡터 변환 (Z=3.5 평면, 중심 O=(8.0, 5.0, 3.5))
    #    대칭 행렬 A = [[1.25, 0.75], [0.75, 1.25]] ->
    #    고유값 λ1 = 2.0, v1 = (1/√2, 1/√2) (방향 불변 2배 신장!)
    #    고유값 λ2 = 0.5, v2 = (-1/√2, 1/√2) (방향 불변 0.5배 축소!)
    A = np.array([[1.25, 0.75], [0.75, 1.25]], dtype=np.float64)
    v1 = np.array([2.2, 2.2], dtype=np.float64)
    v2 = np.array([-2.8, 2.8], dtype=np.float64)
    av1 = A @ v1  # (4.4, 4.4) -> 정확히 2.0 * v1
    av2 = A @ v2  # (-1.4, 1.4) -> 정확히 0.5 * v2

    cos1 = float(np.dot(v1, av1) / (np.linalg.norm(v1) * np.linalg.norm(av1)))
    cos2 = float(np.dot(v2, av2) / (np.linalg.norm(v2) * np.linalg.norm(av2)))
    ang_err_deg = float(math.degrees(math.acos(min(1.0, max(-1.0, cos1)))) + math.degrees(math.acos(min(1.0, max(-1.0, cos2)))))
    ratio1 = float(np.linalg.norm(av1) / np.linalg.norm(v1))
    ratio2 = float(np.linalg.norm(av2) / np.linalg.norm(v2))

    ox, oy, oz = 8.0, 5.0, 3.5
    p_o = space.add_particle("원점O", (ox, oy, oz), metadata={"group": 2.0, "ascii_tag": "O"})
    p_v1 = space.add_particle("고유v1", (ox + v1[0], oy + v1[1], oz), metadata={"group": 2.0, "ascii_tag": "V1"})
    p_av1 = space.add_particle("변환Av1", (ox + av1[0], oy + av1[1], oz), metadata={"group": 0.0, "ascii_tag": "AV1"})
    p_v2 = space.add_particle("고유v2", (ox + v2[0], oy + v2[1], oz), metadata={"group": 4.0, "ascii_tag": "V2"})
    p_av2 = space.add_particle("변환Av2", (ox + av2[0], oy + av2[1], oz), metadata={"group": 0.0, "ascii_tag": "AV2"})
    edges.extend([(p_o.pid, p_v1.pid), (p_v1.pid, p_av1.pid), (p_o.pid, p_av2.pid), (p_av2.pid, p_v2.pid)])

    # 푸리에 고조파 직교성 수치 검증 (<sin(th), sin(3th)> == 0)
    th_grid = np.linspace(0.0, 2.0 * math.pi, 1024, endpoint=False)
    orth_1_3 = float(abs(np.mean(np.sin(th_grid) * np.sin(3.0 * th_grid))))

    legend = [
        ("FOURIER K=1", (34, 211, 238)),
        ("FOURIER K=3", (192, 132, 252)),
        ("SUM K=1+3+5", (52, 211, 153)),
        ("EIGENVEC V1/V2", (250, 204, 21)),
        ("SCALED AV", (244, 114, 182)),
    ]
    diag = {
        "fourier_points_per_wave": n_pts,
        "harmonic_orthogonality_err": round(orth_1_3, 8),
        "eigen_lambda1_measured": round(ratio1, 6),
        "eigen_lambda2_measured": round(ratio2, 6),
        "eigen_direction_angle_err_deg": round(ang_err_deg, 6),
        "eigen_invariance_exact": bool(ang_err_deg < 1e-4 and abs(ratio1 - 2.0) < 1e-6 and abs(ratio2 - 0.5) < 1e-6),
    }
    return space, edges, legend, diag
