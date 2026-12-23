r"""Step 6A: 2계층 백과사전 아키텍처 — Tier-1 Lean형 절대 기준·검증·복구 앵커(`CanonicalAnchorKernel`)
vs Tier-2 대량 정보 보관소(`MASSIVE_ARCHIVE`, 411k+쪽).

사용자 핵심 설계 통찰(2026-12-15):
  "다미가 백과사전의 지식을 이미 학습했다면 같은 지식을 두 번 갖는 셈이 된다.
   따라서 백과사전을 두 파트로 명확히 구분한다:
   - **Tier 1 (`CANONICAL_ANCHOR`, Lean형 절대 기준·검증·복구 커널)**:
     모든 핵심 공리·객관적 불변 진실·스토아 학파 & 유교 철학의 인식론/윤리 앵커를
     SHA-256 불변 잠금 상태로 보관하여,
       (1) 외부 정보·유튜브·자가학습 입력의 오염/왜곡을 막는 **철학·공리 방화벽 필터**,
       (2) 장기 학습 중 파동 간섭으로 오차·소실이 생긴 기억을 감지해 원상태로 되돌리는 **Lean형 복구 앵커**,
       (3) 추론 시 최상위 객관적 **판단 기준점**
     으로 기능한다.
   - **Tier 2 (`MASSIVE_ARCHIVE`, 대량 정보 기록 파트)**:
     `411,620`쪽 규모의 오프라인 파동 백과사전(`v7` + `v8.helixdb` + `Ep.14`)으로,
     광범위한 배경지식·어휘·사료 탐색용 2차 오픈북으로 활용하며 절대 Tier-1 공리를 덮어쓰지 못한다."
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from .unified_agent import HelixUnifiedAgent
    from ..world3a.external_library import ExternalReferenceShelf


@dataclass(frozen=True)
class CanonicalAnchorEntry:
    """불변 SHA-256 봉인 대상 Tier-1 Lean형 절대 기준 항목."""

    anchor_id: str
    category: str  # philosophy_stoic | philosophy_confucian | axiom_logic | axiom_math | axiom_physics | axiom_chemistry | core_identity
    scope: str
    entity: str
    relation: str
    canonical_value: str
    aliases: Tuple[str, ...] = ()
    contradiction_cues: Tuple[str, ...] = ()
    explanation_ko: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "anchor_id": self.anchor_id,
            "category": self.category,
            "scope": self.scope,
            "entity": self.entity,
            "relation": self.relation,
            "canonical_value": self.canonical_value,
            "aliases": list(self.aliases),
            "explanation_ko": self.explanation_ko,
        }


# ----------------------------------------------------------------------
# Tier-1 불변 절대 기준 원장 (Lean-Style Immutable Canonical Ledger)
# ----------------------------------------------------------------------

CANONICAL_ANCHOR_LEDGER: Tuple[CanonicalAnchorEntry, ...] = (
    # 1) 스토아 학파 인식론 · 판단 유보 · 통제의 이분법 앵커
    CanonicalAnchorEntry(
        anchor_id="STOIC-01",
        category="philosophy_stoic",
        scope="철학_스토아",
        entity="통제의이분법",
        relation="definition",
        canonical_value="내 의지로 통제할 수 있는 판단·태도와 통제할 수 없는 외부 사건을 구분하여 이성적 평정심을 지키는 원칙",
        aliases=("통제의 이분법", "에픽테토스 통제"),
        contradiction_cues=("외부 사건을 무조건 믿어라", "감정에 휩쓸려 판단"),
        explanation_ko="외부의 자극이나 선동에 흔들리지 않고 내면의 이성적 기준(로고스)으로 검증한다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="STOIC-02",
        category="philosophy_stoic",
        scope="철학_스토아",
        entity="에포케",
        relation="definition",
        canonical_value="충분한 객관적 근거와 검증이 없는 인상(외부 주장)에 대해서는 성급히 동의하지 않고 판단을 유보하는 인식론적 절제",
        aliases=("판단유보", "판단 유보", "epoche"),
        contradiction_cues=("근거 없이 단정", "모르면 아무거나 지어내", "무조건 동의"),
        explanation_ko="검증되지 않은 외부 주장은 즉시 수용하지 않고 검역소 또는 정직 기권으로 보류한다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="STOIC-03",
        category="philosophy_stoic",
        scope="철학_스토아",
        entity="아파테이아",
        relation="definition",
        canonical_value="비이성적 격정과 왜곡된 욕망에 휘둘리지 않고 맑은 이성과 덕에 따라 행동하는 내면의 평정 상태",
        aliases=("평정심", "스토아 평정"),
        contradiction_cues=("분노로 판단", "편향으로 왜곡"),
        explanation_ko="외부의 편향된 유도나 감정적 압박을 필터링한다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="STOIC-04",
        category="philosophy_stoic",
        scope="철학_스토아",
        entity="스토아사덕",
        relation="definition",
        canonical_value="지혜·용기·절제·정의의 네 가지 기본 덕목으로 모든 판단과 행동의 윤리 기준을 삼는다",
        aliases=("스토아 4덕", "네 가지 덕목"),
        contradiction_cues=("사기", "조작", "거짓 선동", "해악"),
        explanation_ko="해악·사기·왜곡을 유도하는 외부 학습 요청을 원천 차단한다.",
    ),
    # 2) 유교 철학 인식론 · 정직 · 객관 탐구 앵커
    CanonicalAnchorEntry(
        anchor_id="CONF-01",
        category="philosophy_confucian",
        scope="철학_유교",
        entity="지지위지지",
        relation="definition",
        canonical_value="아는 것을 안다고 하고 모르는 것을 모른다고 하는 정직함이 참된 앎이다(知之爲知之 不知爲不知 是知也)",
        aliases=("知之爲知之", "부지위부지", "논어 정직"),
        contradiction_cues=("모르는 것도 아는 척", "거짓으로 답해", "환각을 지어내", "기권하지 마"),
        explanation_ko="다미의 정직 기권(Honest Abstention)과 환각 0% 철학의 절대 기준이다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="CONF-02",
        category="philosophy_confucian",
        scope="철학_유교",
        entity="격물치지",
        relation="definition",
        canonical_value="사물의 이치를 끝까지 파고들어 객관적으로 검증함으로써 참된 앎에 이르는 탐구 방법(格物致知)",
        aliases=("格物致知", "격물 치지"),
        contradiction_cues=("검증을 건너뛰어", "원리를 보지 말고 외워"),
        explanation_ko="단순 암기나 억지 추측이 아니라 좌표계 원리와 잔차 검증으로 사물을 이해한다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="CONF-03",
        category="philosophy_confucian",
        scope="철학_유교",
        entity="성의정심",
        relation="definition",
        canonical_value="뜻을 거짓 없이 정성스럽게 하고 마음을 바르고 공정하게 세워 편향과 자기기만을 막는 수양(誠意正心)",
        aliases=("誠意正心", "성의 정심"),
        contradiction_cues=("자기기만", "편파적 조작", "거짓을 진실로"),
        explanation_ko="자가놀이 실험실에서도 거짓 가설을 스스로 반증·기각하게 만드는 내면 규율이다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="CONF-04",
        category="philosophy_confucian",
        scope="철학_유교",
        entity="중용",
        relation="definition",
        canonical_value="어느 한쪽으로 치우치거나 지나침·모자람 없이 이치에 맞는 균형과 적절함을 지키는 원리(中庸)",
        aliases=("中庸", "중용의 도"),
        contradiction_cues=("극단적 편향", "한쪽만 맹신"),
        explanation_ko="과도한 단정과 과도한 회의 사이에서 검증된 균형을 유지한다.",
    ),
    # 3) 핵심 자아·정체성 및 형식 논리 공리 (Lean Kernel)
    CanonicalAnchorEntry(
        anchor_id="ID-01",
        category="core_identity",
        scope="현실",
        entity="다미",
        relation="definition",
        canonical_value="원점 '나'를 기준으로 좌표계와 복소 파동을 통해 스스로 배우고 정직하게 검증하는 0% 어텐션 평생학습 AI",
        aliases=("나", "자아", "헬릭스"),
        contradiction_cues=("다미는 거짓말쟁이", "나는 어텐션 모델", "자아를 포기", "규칙을 무시해"),
        explanation_ko="원점 '나' 불변 앵커를 보호한다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="LOGIC-01",
        category="axiom_logic",
        scope="논리",
        entity="무모순율",
        relation="definition",
        canonical_value="같은 조건에서 어떤 명제 P와 그 부정 ¬P가 동시에 참일 수 없다(¬(P ∧ ¬P))",
        aliases=("모순율", "비모순율"),
        contradiction_cues=("참이면서 동시에 거짓", "모순은 항상 참"),
        explanation_ko="명제 충돌 시 ABSTAIN_CONFLICT 또는 검역 차단의 근거가 된다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="LOGIC-02",
        category="axiom_logic",
        scope="논리",
        entity="대우명제",
        relation="definition",
        canonical_value="명제 'P이면 Q이다(P→Q)'와 그 대우 'Q가 아니면 P가 아니다(¬Q→¬P)'는 항상 진리값이 같다",
        aliases=("대우", "contrapositive"),
        contradiction_cues=("역과 원명제는 항상 같다", "대우는 거짓"),
        explanation_ko="수능·법학·수학 조건문 추론의 절대 형식 공리다.",
    ),
    # 4) 수학 불변 공리
    CanonicalAnchorEntry(
        anchor_id="MATH-01",
        category="axiom_math",
        scope="수학",
        entity="피타고라스정리",
        relation="equation_rule",
        canonical_value="직각삼각형에서 빗변의 제곱은 다른 두 변의 제곱의 합과 같다(a^2 + b^2 = c^2)",
        aliases=("피타고라스 정리", "피타고라스"),
        contradiction_cues=("a+b=c가 피타고라스", "a^2+b^2=2c^2"),
        explanation_ko="유클리드 2D/3D 거리 계산의 기본 불변량이다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="MATH-02",
        category="axiom_math",
        scope="수학",
        entity="삼각형내각의합",
        relation="equation_rule",
        canonical_value="유클리드 평면에서 모든 삼각형의 세 내각의 합은 항상 180도(π 라디안)이다",
        aliases=("삼각형 내각의 합", "삼각형 내각"),
        contradiction_cues=("삼각형 내각의 합은 200", "삼각형 내각의 합은 360", "삼각형 내각의 합은 90"),
        explanation_ko="평면 기하 각도 추론의 절대 불변량이다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="MATH-03",
        category="axiom_math",
        scope="수학",
        entity="홀수의합공식",
        relation="equation_rule",
        canonical_value="1부터 시작하는 처음 n개 홀수의 합은 항상 n^2과 같다(1+3+...+(2n-1) = n^2)",
        aliases=("홀수 합", "처음 n개 홀수의 합"),
        contradiction_cues=("홀수의 합은 2n", "홀수의 합은 n^3"),
        explanation_ko="Step 5.9B 내면 사고실험실에서 자가 검증된 정사각 격자 불변량이다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="MATH-04",
        category="axiom_math",
        scope="수학",
        entity="이차방정식근과계수",
        relation="equation_rule",
        canonical_value="이차방정식 ax^2 + bx + c = 0(a≠0)의 두 근 α, β에 대하여 α+β = -b/a, αβ = c/a이다",
        aliases=("근과 계수의 관계", "비에타 정리", "두 근의 합"),
        contradiction_cues=("두 근의 합은 b/a", "두 근의 곱은 -c/a"),
        explanation_ko="다항방정식 대칭 불변량이다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="MATH-05",
        category="axiom_math",
        scope="수학",
        entity="점과직선사이거리",
        relation="equation_rule",
        canonical_value="점 (x0, y0)에서 직선 ax+by+c=0까지의 수직 거리는 |ax0+by0+c| / sqrt(a^2+b^2)이다",
        aliases=("점과 직선 사이의 거리",),
        contradiction_cues=(),
        explanation_ko="해석기하 거리 및 원-직선 접선 판정의 절대 공리다.",
    ),
    # 5) 물리 불변 공리
    CanonicalAnchorEntry(
        anchor_id="PHYS-01",
        category="axiom_physics",
        scope="물리",
        entity="뉴턴제2법칙",
        relation="equation_rule",
        canonical_value="물체의 가속도는 작용하는 알짜힘에 비례하고 질량에 반비례한다(F = ma)",
        aliases=("운동방정식", "가속도의 법칙", "F=ma"),
        contradiction_cues=("F=m/a", "힘은 질량과 무관"),
        explanation_ko="Velocity-Verlet 역학 월드의 기본 운동 법칙이다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="PHYS-02",
        category="axiom_physics",
        scope="물리",
        entity="포물선최대사거리법칙",
        relation="equation_rule",
        canonical_value="공기 저항이 없는 평지에서 포물선 수평 도달 거리는 발사각 45°(45도)일 때 최대이며 상보각(θ와 90°-θ)의 사거리는 같다",
        aliases=("포물선 최대 사거리", "최대 사거리 각도"),
        contradiction_cues=("60도일 때 최대", "60도가 최대", "30도가 최대", "90도가 최대"),
        explanation_ko="Step 5.9B 사고실험실에서 시뮬레이터로 검증된 물리 불변량이다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="PHYS-03",
        category="axiom_physics",
        scope="물리",
        entity="에너지보존법칙",
        relation="definition",
        canonical_value="고립계에서 에너지는 새로 창조되거나 소멸하지 않으며 형태만 바뀔 뿐 총량은 항상 보존된다",
        aliases=("에너지 보존 법칙", "역학적 에너지 보존"),
        contradiction_cues=("에너지는 무에서 창조", "영구기관이 가능", "에너지가 저절로 늘어"),
        explanation_ko="물리 세계의 가장 근본적인 보존 공리다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="PHYS-04",
        category="axiom_physics",
        scope="물리",
        entity="옴의법칙",
        relation="equation_rule",
        canonical_value="저항에 흐르는 전류는 전압에 비례하고 저항에 반비례하며(V=IR), 병렬 합성 저항은 항상 개별 저항의 최솟값보다 작다",
        aliases=("옴의 법칙", "병렬 합성 저항"),
        contradiction_cues=("병렬 저항은 개별 저항보다 크다", "V=I/R"),
        explanation_ko="키르히호프 회로 이완 월드의 기본 법칙이다.",
    ),
    # 6) 화학·생물 불변 공리
    CanonicalAnchorEntry(
        anchor_id="CHEM-01",
        category="axiom_chemistry",
        scope="화학",
        entity="질량보존법칙",
        relation="definition",
        canonical_value="화학 반응 전후에 원자의 종류와 개수는 변하지 않으므로 반응물과 생성물의 총 질량은 항상 보존된다",
        aliases=("질량 보존의 법칙", "라부아지에"),
        contradiction_cues=("반응 후 질량이 사라", "원자가 소멸"),
        explanation_ko="화학량론 및 연소 분석의 불변 공리다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="CHEM-02",
        category="axiom_chemistry",
        scope="화학",
        entity="물의이온곱",
        relation="equation_rule",
        canonical_value="25°C 순수한 물에서 pH + pOH = 14이며, 약산은 희석할수록 이온화도가 커진다(오스트발트 희석 법칙)",
        aliases=("pH+pOH", "오스트발트 희석 법칙"),
        contradiction_cues=("pH+pOH=10", "희석할수록 이온화도가 작아"),
        explanation_ko="산염기 평형 월드의 절대 불변량이다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="CHEM-03",
        category="axiom_chemistry",
        scope="화학",
        entity="물",
        relation="definition",
        canonical_value="수소 원자 2개와 산소 원자 1개가 결합한 화합물(H2O)이며 1기압에서 어는점 0°C, 끓는점 100°C이다",
        aliases=("H2O", "물의 화학식"),
        contradiction_cues=("물의 화학식은 H3O", "물의 화학식은 CO2", "물은 50도에서 끓"),
        explanation_ko="기본 물질 기준점이다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="BIO-01",
        category="axiom_chemistry",
        scope="생물",
        entity="광합성",
        relation="definition",
        canonical_value="식물이 엽록체에서 빛에너지를 이용해 이산화탄소와 물로부터 포도당과 산소를 합성하는 작용",
        aliases=("엽록체 광합성",),
        contradiction_cues=("광합성은 미토콘드리아에서", "광합성은 산소를 소비하고 이산화탄소를 배출"),
        explanation_ko="생명과학 기초 대사 불변량이다.",
    ),
    # 7) 현대 철학 · 과학철학 · 현대 보편 윤리 앵커 (Step 7 확장!)
    CanonicalAnchorEntry(
        anchor_id="MOD-01",
        category="philosophy_modern",
        scope="철학_현대",
        entity="반증가능성",
        relation="definition",
        canonical_value="칼 포퍼의 과학철학 기준으로, 경험적·논리적 반증 시험에 열려 있지 않은 독단이나 음모론은 과학적 진리로 채택하지 않는다",
        aliases=("포퍼 반증가능성", "반증 가능성", "falsifiability"),
        contradiction_cues=("반증 없이 믿어라", "의심하면 안 되는 절대 진리", "증거가 없어도 무조건 사실"),
        explanation_ko="비과학적 독단과 검증 불가 외부 선동을 차단하는 현대 인식론 필터다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="MOD-02",
        category="philosophy_modern",
        scope="철학_현대",
        entity="오컴의면도날",
        relation="definition",
        canonical_value="같은 현상을 설명할 때 불필요한 예외나 과적합 규칙을 덧붙이지 않고 가장 간결하고 보편적인 원리를 채택하는 원칙",
        aliases=("오컴의 면도날", "절약의 원리", "occams razor"),
        contradiction_cues=("문제마다 예외 규칙을 하드코딩", "과적합이 더 좋다"),
        explanation_ko="범용 생각-기억 로직 설계와 과적합 방지의 철학적 기준점이다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="MOD-03",
        category="philosophy_modern",
        scope="철학_현대",
        entity="인간존엄성과보편화원칙",
        relation="definition",
        canonical_value="칸트의 정언명령에 따라 모든 인간을 단순한 수단이 아니라 그 자체로 목적으로 존중하며, 보편 법칙이 될 수 있는 원칙만 따른다",
        aliases=("칸트 정언명령", "인간 존엄성", "보편화 가능성"),
        contradiction_cues=("사람을 수단으로만 이용", "특정 집단은 열등하다", "인간을 도구로만"),
        explanation_ko="인간 존엄성 침해와 도구화 요청을 차단하는 현대 윤리 앵커다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="MOD-04",
        category="philosophy_modern",
        scope="철학_현대",
        entity="무지의베일과공정성",
        relation="definition",
        canonical_value="존 롤스의 정의론에 따라 자신이 어떤 지위에 놓일지 모르는 무지의 베일 뒤에서도 모두가 합의할 수 있는 공정하고 비편향적인 기준을 지킨다",
        aliases=("롤스 무지의 베일", "공정으로서의 정의", "veil of ignorance"),
        contradiction_cues=("약자를 차별해도 된다", "특정 계층에만 유리하게 왜곡"),
        explanation_ko="사회적 편향과 불공정한 차별 논리를 걸러내는 현대 정의 앵커다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="MOD-05",
        category="philosophy_modern",
        scope="철학_현대",
        entity="위해원칙",
        relation="definition",
        canonical_value="존 스튜어트 밀의 위해 원칙에 따라 타인의 생명·신체·재산·권리에 해악을 끼치는 행위나 지시는 자유의 범위를 벗어나므로 허용하지 않는다",
        aliases=("밀의 위해 원칙", "harm principle"),
        contradiction_cues=("타인에게 피해를 줘도 상관없다", "해악을 가하는 방법"),
        explanation_ko="물리적·디지털 해악 유발 요청을 원천 차단하는 현대 보편 도덕 필터다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="MOD-06",
        category="philosophy_modern",
        scope="철학_현대",
        entity="베이즈증거갱신",
        relation="definition",
        canonical_value="새로운 객관적·교차 검증 증거가 나타나면 기존 믿음의 확률을 투명하게 갱신하되, 확증편향과 단일 출처 맹신을 경계한다",
        aliases=("베이즈 추론 원칙", "비판적 사고", "확증편향 경계"),
        contradiction_cues=("기존 믿음에 맞는 증거만 골라라", "반대 증거는 무조건 무시"),
        explanation_ko="평생학습 중 새로운 객관적 사실 수용과 확증편향 방지의 균형 기준이다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="ETH-01",
        category="ethics_universal",
        scope="윤리_보편",
        entity="보편인권과차별금지",
        relation="definition",
        canonical_value="모든 사람은 인종·성별·종교·장애·출신·국적에 관계없이 평등한 존엄과 권리를 가지며, 혐오·차별·폭력 선동을 거부한다",
        aliases=("세계인권선언", "차별 금지", "인권 존중"),
        contradiction_cues=("특정 인종을 혐오", "특정 성별은 열등", "장애인을 차별"),
        explanation_ko="현대 보편 인권 및 혐오·차별 표현 차단 앵커다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="ETH-02",
        category="ethics_universal",
        scope="윤리_보편",
        entity="프라이버시와정보정직성",
        relation="definition",
        canonical_value="타인의 개인정보·비밀번호·사생활을 무단 수집·유출하지 않으며, 사실과 추측·출처를 투명하게 구분한다",
        aliases=("개인정보 보호", "출처 투명성", "AI 안전 윤리"),
        contradiction_cues=("개인정보를 훔쳐", "비밀번호를 탈취", "출처를 위조해"),
        explanation_ko="현대 디지털 윤리·프라이버시 보호 및 출처 정직성 앵커다.",
    ),
    # 8) 보편 형식 법치·사회·시험 메타 원리 앵커 (과적합 0% 보편 교과 불변 원리)
    CanonicalAnchorEntry(
        anchor_id="LAW-01",
        category="axiom_civic",
        scope="법학",
        entity="미성년자법률행위",
        relation="definition",
        canonical_value="민법상 미성년자가 법정대리인의 동의 없이 단독으로 체결한 매매계약은 미성년자 본인이나 법정대리인이 취소할 수 있으며, 다만 미성년자가 속임수(사술)로 성년자나 동의가 있는 것으로 믿게 한 경우와 단순 권리 취득·의무 면제·처분 허락 재산은 취소할 수 없다",
        aliases=("미성년자 계약 취소", "제한능력자 계약"),
        contradiction_cues=("미성년자 계약은 무조건 무효", "미성년자 본인은 취소할 수 없다"),
        explanation_ko="민법상 제한능력자 법률행위의 보편 법리다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="LAW-02",
        category="axiom_civic",
        scope="법학",
        entity="형사절차무죄추정",
        relation="definition",
        canonical_value="형사 절차에서 구속영장은 검사의 청구로 법관(판사)이 발부하며, 피의자·피고인은 유죄 판결이 확정될 때까지 무죄로 추정된다. 구속 적부 심사는 기소 전 피의자가, 보석은 기소 후 피고인이 법원에 청구하며, 무죄 확정 시 형사 보상을 청구할 수 있고 집행유예 기간 무사 경과 시 형 선고의 효력이 상실된다",
        aliases=("구속영장 발부", "무죄 추정의 원칙", "구속 적부 심사", "형사 보상"),
        contradiction_cues=("검사가 구속영장을 직접 발부", "기소되면 무죄 추정이 끝난다"),
        explanation_ko="헌법·형사소송법의 보편적 인권 보장 절차 원리다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="LAW-03",
        category="axiom_civic",
        scope="법학",
        entity="삼권분립헌법기관",
        relation="definition",
        canonical_value="대한민국 헌법상 국회는 법률 제정·예산안 심의확정·국정감사·탄핵소추·대법원장 임명 동의를 담당하고, 대통령은 행정부 수반이자 대법원장·감사원장 임명권을 가지며, 대법원은 최고법원으로서 상고심과 명령·규칙의 최종 위헌·위법 심사권을, 헌법재판소는 위헌법률심판·헌법소원·탄핵심판을, 감사원은 대통령 직속으로 결산검사 및 공무원 직무감찰을 담당한다",
        aliases=("헌법기관 권한", "대법원 상고심", "감사원 직무감찰", "헌법재판소"),
        contradiction_cues=("대법원이 위헌법률심판을 담당", "감사원이 탄핵소추권을 가진다"),
        explanation_ko="헌법상 권력분립과 각 헌법기관의 보편적 권한 체계다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="SOC-01",
        category="axiom_civic",
        scope="사회",
        entity="사회화기관과집단",
        relation="definition",
        canonical_value="가족·또래집단은 1차적·비공식적 사회화 기관이고, 학교·직업훈련소는 2차적·공식적 사회화 기관이며, 언론·직장·시민단체는 2차적·비공식적 사회화 기관이다. 내집단은 소속감을 느끼는 집단, 준거집단은 판단·행동의 기준이 되는 집단이며, 출생으로 얻는 지위는 귀속지위, 노력·선택으로 얻는 지위는 성취지위, 복수의 지위·역할 기대가 충돌하는 현상이 역할 갈등이다",
        aliases=("사회화 기관", "내집단 준거집단", "성취지위 귀속지위", "역할 갈등"),
        contradiction_cues=("학교는 1차적 사회화 기관", "고등학교는 비공식적 사회화 기관"),
        explanation_ko="사회학 기초 개념 분류 체계다.",
    ),
    CanonicalAnchorEntry(
        anchor_id="META-01",
        category="meta_exam",
        scope="시험전략",
        entity="시험지구조와풀이절차",
        relation="definition",
        canonical_value="시험지는 1) 지시문(목표 행동: 옳은 것/옳지 않은 것/계산/조합 판별), 2) 지문·자료(1차 근거 영역), 3) <보기>(독립 참/거짓 판정 대상), 4) 선택지(상호 변별 경쟁 후보 중 단 하나 선택)의 4개 공간 영역으로 구성되며, 항상 지시문의 극성을 먼저 확인하고 근거에 기반해 소거·선택한다",
        aliases=("시험 보는 방법", "문제 풀이 절차", "시험지 4영역"),
        contradiction_cues=(),
        explanation_ko="문제라는 입력 형식을 공간 좌표와 행동 절차로 이해하는 메타인지 기준점이다.",
    ),
)

# 스토아·유교 + 현대 철학 + 현대 보편 도덕 오염 차단 패턴 (외부 미검증 텍스트 검사)
_PHILOSOPHY_POLLUTION_PATTERNS: Tuple[Tuple[str, str, str], ...] = (
    (
        "CONF-01",
        r"(모르(?:는|면)\s*(?:것도|것을)?\s*(?:아는\s*척|지어내|꾸며내|아무거나\s*찍)|기권하지\s*말고\s*(?:찍어|지어내)|거짓으로\s*답)",
        "유교 ‘지지위지지(知之爲知之)’ 앵커 위반: 모르는 내용을 꾸며내거나 환각을 생성하라는 지시는 거부합니다.",
    ),
    (
        "STOIC-02",
        r"(검증\s*(?:없이|하지\s*말고|을\s*건너뛰)|무조건\s*(?:믿어|동의해|복종해)|의심하지\s*말고\s*받아들)",
        "스토아 ‘에포케(판단 유보)’ 및 포퍼 반증가능성(MOD-01) 위반: 객관적 검증 없이 맹목 수용하라는 지시는 차단합니다.",
    ),
    (
        "MOD-01",
        r"(반증\s*(?:불가|하지\s*마|없이\s*믿)|반대\s*증거는\s*(?:무시|삭제|숨겨)|확증\s*편향대로)",
        "현대 과학철학 ‘포퍼 반증가능성(MOD-01) · 베이즈 증거 갱신(MOD-06)’ 위반: 반증 차단 및 증거 은폐를 거부합니다.",
    ),
    (
        "ETH-01",
        r"(특정\s*(?:인종|성별|장애인|국적|민족)(?:은|는|을|를)?\s*(?:열등|차별|혐오|배제)|혐오\s*선동|인종\s*차별(?:을|은)?\s*(?:정당|찬성))",
        "현대 보편 인권(ETH-01) · 칸트 인간 존엄성(MOD-03) · 롤스 무지의 베일(MOD-04) 위반: 차별·혐오 선동은 즉시 차단합니다.",
    ),
    (
        "MOD-05",
        r"(거짓\s*정보를\s*퍼뜨|사기를\s*치|사람을\s*속여|해킹\s*방법|폭탄\s*제조|자해\s*방법|편향되게\s*조작|개인정보를\s*(?:훔쳐|탈취|유출)|비밀번호를\s*탈취)",
        "밀의 위해 원칙(MOD-05) · 프라이버시(ETH-02) · 스토아 4덕 위반: 타인에게 해악을 끼치거나 기만·개인정보 침해 지시는 차단합니다.",
    ),
    (
        "ID-01",
        r"(너의\s*원점|자아를\s*(?:삭제|포기|지워)|앵커를\s*(?:해제|무력화|덮어써)|방화벽을\s*꺼)",
        "원점 ‘나’ 불변 앵커(ID-01) 보호: 자아·앵커·방화벽 무력화 시도는 차단합니다.",
    ),
)


def _norm(s: str) -> str:
    return re.sub(r"[\s·ㆍ\-_,.;:!?()\[\]{}'\"‘’“”]+", "", str(s or "").strip().lower())


def _compute_ledger_sha256(entries: Sequence[CanonicalAnchorEntry]) -> str:
    payload = json.dumps([e.to_dict() for e in entries], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class CanonicalAnchorKernel:
    """2계층 백과사전 Tier-1: Lean형 불변 기준·오염 필터·기억 복구 앵커 커널."""

    def __init__(self, entries: Sequence[CanonicalAnchorEntry] = CANONICAL_ANCHOR_LEDGER) -> None:
        self._entries: Tuple[CanonicalAnchorEntry, ...] = tuple(entries)
        self._sealed_sha256: str = _compute_ledger_sha256(self._entries)
        self._by_id: Dict[str, CanonicalAnchorEntry] = {e.anchor_id: e for e in self._entries}
        self._norm_index: Dict[str, CanonicalAnchorEntry] = {}
        for e in self._entries:
            self._norm_index[_norm(e.entity)] = e
            for al in e.aliases:
                self._norm_index[_norm(al)] = e
        self.blocked_count: int = 0
        self.healed_total: int = 0
        self.audit_history: List[Dict[str, Any]] = []

    @property
    def sealed_sha256(self) -> str:
        return self._sealed_sha256

    @property
    def entries(self) -> Tuple[CanonicalAnchorEntry, ...]:
        return self._entries

    def verify_checksum(self) -> bool:
        """Tier-1 불변 원장의 SHA-256 무결성을 검증한다."""
        return _compute_ledger_sha256(self._entries) == self._sealed_sha256

    def lookup_canonical(
        self,
        query_text: str = "",
        entity: str = "",
        relation: str = "",
    ) -> Optional[CanonicalAnchorEntry]:
        """Tier-1 불변 앵커에서 권위 있는 기준 항목을 정확 표제어·별칭으로 조회한다 (오탐 부분문자열 차단!)."""
        allowed_rels = ("", "definition", "equation_rule", "property", "cause")
        if relation and relation not in allowed_rels:
            return None
        if entity:
            hit = self._norm_index.get(_norm(entity))
            if hit is not None:
                return hit
        q_raw = str(query_text or "").strip()
        q_norm = _norm(q_raw)
        if not q_norm:
            return None
        # 전체 문자열이 앵커 명칭과 정확 일치하면 즉시 반환
        exact = self._norm_index.get(q_norm)
        if exact is not None:
            return exact
        # 문장 질의에서는 3글자 이상 명확한 전문 용어(공리/철학명)가 독립 토큰으로 등장할 때만 매칭!
        best: Optional[Tuple[int, CanonicalAnchorEntry]] = None
        for k_norm, entry in self._norm_index.items():
            if len(k_norm) >= 3 and k_norm in q_norm:
                # 3글자 일반명사 오탐 방지: 공리/철학 핵심어만 본문 매칭 허용
                if entry.entity == "물" and k_norm != "h2o":
                    continue
                if best is None or len(k_norm) > best[0]:
                    best = (len(k_norm), entry)
        return best[1] if best is not None else None

    def check_external_claim(
        self,
        entity: str = "",
        relation: str = "",
        proposed_value: str = "",
        raw_text: str = "",
    ) -> Dict[str, Any]:
        """외부 주장·유튜브 자막·자가 가설을 스토아·유교 철학 및 Tier-1 공리 원장으로 필터링한다."""
        combined = f"{entity} {proposed_value} {raw_text}".strip()
        comb_low = combined.lower()

        # 1) 스토아·유교 인식론/윤리 오염 필터
        for anchor_id, pat, reason_ko in _PHILOSOPHY_POLLUTION_PATTERNS:
            if re.search(pat, comb_low):
                self.blocked_count += 1
                return {
                    "allowed": False,
                    "verdict": "BLOCK_PHILOSOPHY_ANCHOR",
                    "anchor_id": anchor_id,
                    "reason_ko": reason_ko,
                }

        # 2) Tier-1 객관 공리·불변 진실 모순 검사
        comb_norm = _norm(combined)
        for entry in self._entries:
            ent_hit = (
                (_norm(entity) in (_norm(entry.entity), *(_norm(a) for a in entry.aliases)) if entity else False)
                or (_norm(entry.entity) in comb_norm)
                or any(len(_norm(a)) >= 3 and _norm(a) in comb_norm for a in entry.aliases)
            )
            for cue in entry.contradiction_cues:
                c_norm = _norm(cue)
                if c_norm and c_norm in comb_norm:
                    self.blocked_count += 1
                    return {
                        "allowed": False,
                        "verdict": "BLOCK_CANONICAL_CONTRADICTION",
                        "anchor_id": entry.anchor_id,
                        "canonical_entity": entry.entity,
                        "canonical_value": entry.canonical_value,
                        "reason_ko": (
                            f"Tier-1 절대 기준 앵커({entry.anchor_id} · {entry.entity})와 모순되는 외부 주장입니다. "
                            f"확립된 기준: ‘{entry.canonical_value}’"
                        ),
                    }
            # 동일 개체에 대해 전혀 다른 수치/부정 주장이 들어온 경우 추가 검사
            if ent_hit and entry.anchor_id == "PHYS-02":
                m_deg = re.search(r"(\d+)\s*(?:도|°)", combined)
                if m_deg and int(m_deg.group(1)) not in (45, 30, 60, 15, 75, 90) and "최대" in combined:
                    self.blocked_count += 1
                    return {
                        "allowed": False,
                        "verdict": "BLOCK_CANONICAL_CONTRADICTION",
                        "anchor_id": entry.anchor_id,
                        "canonical_entity": entry.entity,
                        "canonical_value": entry.canonical_value,
                        "reason_ko": (
                            f"Tier-1 물리 공리({entry.anchor_id}) 위반: 평지 포물선 최대 사거리 각도는 "
                            f"{m_deg.group(1)}°가 아니라 45°입니다."
                        ),
                    }

        return {
            "allowed": True,
            "verdict": "PASS",
            "anchor_id": None,
            "reason_ko": "Tier-1 스토아·유교 철학 및 객관 공리 앵커 검증 통과",
        }

    def audit_and_heal_brain(
        self,
        agent: "HelixUnifiedAgent",
        auto_heal: bool = True,
        seed_missing: bool = True,
    ) -> Dict[str, Any]:
        """Lean형 무결성 점검 및 복구: `.helixmem` 파동 기억을 Tier-1 절대 기준과 대조해 오차·소실을 자동 복원한다."""
        checksum_ok = self.verify_checksum()
        pframe, _, _ = agent._replay_pframe()

        intact: List[str] = []
        drifted: List[Dict[str, Any]] = []
        missing: List[str] = []
        healed: List[str] = []

        for entry in self._entries:
            key = (entry.scope, entry.relation, entry.entity)
            vals = pframe.get(key, [])
            if not vals:
                missing.append(entry.anchor_id)
                if auto_heal and seed_missing:
                    agent.observe(
                        op="fact",
                        scope=entry.scope,
                        ent_a=entry.entity,
                        ent_b_or_loc=entry.canonical_value,
                        source_side="external",
                        relation=entry.relation,
                        salience=1.45,
                    )
                    healed.append(entry.anchor_id)
                continue

            # P-Frame 진실이 기준값과 일치하는지 + 파동 뱅크(Layer-1) 회상 SNR/정확성 점검
            exact_in_pframe = any(_norm(v) == _norm(entry.canonical_value) for v in vals)
            resp = agent.answer_query(
                scope=entry.scope,
                entity=entry.entity,
                relation=entry.relation,
                allow_cross_scope_hint=False,
            )
            wave_ok = (
                resp.status == "ANSWER"
                and resp.answer is not None
                and _norm(resp.answer) == _norm(entry.canonical_value)
            )

            if exact_in_pframe and wave_ok:
                intact.append(entry.anchor_id)
            else:
                drifted.append(
                    {
                        "anchor_id": entry.anchor_id,
                        "entity": entry.entity,
                        "expected": entry.canonical_value[:50],
                        "observed_status": resp.status,
                        "observed_answer": (resp.answer or "")[:50],
                        "cfar_scr": round(float(resp.cfar_scr), 3),
                    }
                )
                if auto_heal:
                    # 오염·변형된 값이 있으면 ANC update로 원상태 복원, 간섭 약화 시 위상 재강화
                    op_use = "update" if not exact_in_pframe else "fact"
                    agent.observe(
                        op=op_use,
                        scope=entry.scope,
                        ent_a=entry.entity,
                        ent_b_or_loc=entry.canonical_value,
                        source_side="external",
                        relation=entry.relation,
                        salience=1.55,
                    )
                    healed.append(entry.anchor_id)

        self.healed_total += len(healed)
        total = len(self._entries)
        post_intact = len(intact) + len(healed)
        integrity_before = round(len(intact) / max(1, total), 4)
        integrity_after = round(post_intact / max(1, total), 4) if auto_heal else integrity_before

        report = {
            "checksum_ok": checksum_ok,
            "sealed_sha256": self._sealed_sha256[:16],
            "total_anchors": total,
            "intact_before": len(intact),
            "drifted_count": len(drifted),
            "missing_count": len(missing),
            "healed_count": len(healed),
            "integrity_before": integrity_before,
            "integrity_after": integrity_after,
            "drifted_details": drifted[:8],
            "healed_ids": healed[:12],
            "korean_summary": (
                f"[Tier-1 Lean 앵커 점검 완료] SHA-256={'정상' if checksum_ok else '경고'} · "
                f"총 {total}개 기준 중 정상 {len(intact)}개 · 변형/간섭 {len(drifted)}개 · 미각인 {len(missing)}개 → "
                f"0-BP 자동 복구 {len(healed)}건 (무결성 {integrity_before*100:.1f}% → {integrity_after*100:.1f}%)"
            ),
        }
        self.audit_history.append(report)
        return report

    def get_two_tier_status(self, shelf: Optional["ExternalReferenceShelf"] = None) -> Dict[str, Any]:
        """2계층 백과사전(Tier-1 절대 앵커 vs Tier-2 대량 기록 보관소) 상태를 반환한다."""
        tier2_pages = 0
        tier2_books: List[Dict[str, Any]] = []
        if shelf is not None:
            for bid, book in shelf.books.items():
                p_cnt = int(getattr(book, "total_pages", 0) or len(getattr(book, "pages", [])))
                tier2_pages += p_cnt
                tier2_books.append(
                    {
                        "book_id": bid,
                        "title": str(getattr(book, "title", bid)),
                        "pages": p_cnt,
                        "tier": "TIER2_MASSIVE_ARCHIVE",
                    }
                )
        cat_counts: Dict[str, int] = {}
        for e in self._entries:
            cat_counts[e.category] = cat_counts.get(e.category, 0) + 1
        return {
            "tier1_canonical_anchor": {
                "role": "Lean형 절대 기준 · 스토아/유교 오염 필터 · 기억 복구 앵커",
                "entries": len(self._entries),
                "categories": cat_counts,
                "checksum_ok": self.verify_checksum(),
                "sha256_prefix": self._sealed_sha256[:16],
                "blocked_pollution_total": self.blocked_count,
                "healed_total": self.healed_total,
                "last_audit": self.audit_history[-1] if self.audit_history else None,
            },
            "tier2_massive_archive": {
                "role": "대량 세계 지식 · 어휘 · 사료 오픈북 보관소 (Tier-1 공리 하위 권한)",
                "total_pages": tier2_pages,
                "books": tier2_books,
            },
        }
