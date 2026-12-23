r"""Step 9B: 슈퍼마리오 1-1식 4단계 좌표계 게임 학습 아레나 (`Mario11CurriculumArena`, `0% Attention · 0-BP · 0% 봉인 유출`).

사용자 게임 설계·튜토리얼 통찰(2026-12-16)을 다미 4판(`HelixLivingRuntime`)에 정식 구현한다:
  - **World 1-1 (유치원 — 시각 V1 그림 → `1→2→5` 단어 카드 매칭)**:
    실제 `64×64` RGB 그림(빨간 사과·파란 책·초록 나무·노란 별·검은 바둑돌·하얀 달 등)을 `VisualWaveCortex(V1)`로
    직접 보고, `1지선다(확인) → 2지선다(대조) → 5지선다(실전)`으로 선택지를 단계 해금하며 시각-언어 `0-BP` 접지!
  - **World 1-2 (초등 — 추론 트랙 vs 연산 트랙 분리 · 1-스텝 점 이동/면적 애니메이션)**:
    연산(수직선 점 이동·직사각형 면적 팽창)과 추론(1-스텝 기초 사실)을 명확히 나누고,
    **슈퍼마리오 1-1 순차 공개(지문·애니메이션 먼저 → 내부 가설 수립 → `1→2→5` 선택지 해금)**로 행동 절차 훈련!
  - **World 1-3 (중등 — 2-스텝 방정식/기하/표 시뮬레이션 + 인과·대조 추론)**:
    1D 수직선 이상치 제거, 2D 표 비교, 방정식 교점 줌, 2-스텝 인과/사회이론 전단사 바인딩을 순차 공개로 체득!
  - **World 1-4 (고등/수능·SAT 입문 보스전 — 연습 기출 한정 `0%` 봉인 유출 + 자동 영점 캘리브레이션)**:
    공식 연습 기출(`sealed` 포함 시 즉시 `ValueError` 차단!)을 `COMPUTATION / TABLE_DATA / INFERENCE` 트랙으로
    분리해 `1→2→5` 단계 해금 훈련을 수행하고, 외부 O/X 결과만으로 `MethodNotebook`과 `ThresholdAutoCalibrator`를
    자동 보정한다!
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw

from ..encoder.animated_coord_simulator import AnimatedCoordinateSimulator, _render_1d_numberline_ascii

if TYPE_CHECKING:
    from ..agent.living_runtime import HelixLivingRuntime


@dataclass
class MarioStageLevel:
    """슈퍼마리오 1-1 아레나의 단일 스테이지 정의."""

    world_id: str  # "W1-1_KINDERGARTEN" | "W1-2_ELEMENTARY" | "W1-3_MIDDLE" | "W1-4_HIGH"
    level_id: str
    track: str  # "VISUAL_CARD" | "COMPUTATION" | "TABLE_DATA" | "INFERENCE"
    prompt_text: str
    correct_text: str
    distractors: List[str]  # [easy_distractor, medium1, medium2, hard_distractor]
    scope: str = "현실"
    entity: str = ""
    relation: str = "definition"
    image_rgb: Optional[np.ndarray] = None
    teach_fact: Optional[Tuple[str, str, str, str]] = None  # (scope, ent, rel, val) for 0-BP stage clear!
    animation_seed_ascii: str = ""


@dataclass
class StagePlayTrace:
    """단일 스테이지의 `1지선다 → 2지선다 → 5지선다` 순차 해금 플레이 텔레메트리 (영상 녹화 겸용!)."""

    world_id: str
    level_id: str
    track: str
    prompt_preview: str
    hypothesis_before_choices: str
    frames_ascii: List[str]
    unlock_results: Dict[int, Dict[str, Any]]  # {1: {...}, 2: {...}, 5: {...}}
    cleared_all_unlocks: bool
    committed_0bp: bool


# ----------------------------------------------------------------------
# World 1-1 유치원: 실제 64x64 RGB 그림 생성기 (외부 파일 의존 0%)
# ----------------------------------------------------------------------

_KINDERGARTEN_ITEMS: Tuple[Tuple[str, str, Tuple[int, int, int], str], ...] = (
    ("빨간 사과", "circle", (220, 45, 45), "빨간색 둥근 원 모양의 과일 사과"),
    ("파란 책", "rect", (45, 110, 225), "파란색 네모 사각형 모양의 책"),
    ("초록 나무", "triangle", (45, 185, 75), "초록색 세모 삼각형 모양의 나무"),
    ("노란 별", "diamond", (235, 205, 40), "노란색 마름모 별 모양의 빛나는 별"),
    ("주황 공", "circle_small", (240, 130, 30), "주황색 작은 동그라미 공"),
    ("보라 상자", "rect_tall", (155, 65, 210), "보라색 세로로 긴 직사각형 상자"),
    ("하늘 텐트", "triangle_wide", (65, 195, 235), "하늘색 넓은 삼각형 텐트"),
    ("분홍 꽃", "cross", (235, 95, 165), "분홍색 십자 꽃잎 모양의 꽃"),
)


def _draw_kindergarten_card_rgb(shape: str, color: Tuple[int, int, int]) -> np.ndarray:
    im = Image.new("RGB", (64, 64), (16, 20, 28))
    d = ImageDraw.Draw(im)
    if shape == "circle":
        d.ellipse((14, 14, 50, 50), fill=color, outline=(255, 255, 255), width=1)
    elif shape == "circle_small":
        d.ellipse((20, 20, 44, 44), fill=color, outline=(255, 255, 255), width=1)
    elif shape == "rect":
        d.rectangle((14, 16, 50, 48), fill=color, outline=(255, 255, 255), width=1)
    elif shape == "rect_tall":
        d.rectangle((20, 10, 44, 54), fill=color, outline=(255, 255, 255), width=1)
    elif shape == "triangle":
        d.polygon([(32, 10), (12, 52), (52, 52)], fill=color, outline=(255, 255, 255))
    elif shape == "triangle_wide":
        d.polygon([(32, 16), (6, 50), (58, 50)], fill=color, outline=(255, 255, 255))
    elif shape == "diamond":
        d.polygon([(32, 8), (54, 32), (32, 56), (10, 32)], fill=color, outline=(255, 255, 255))
    else:  # cross
        d.rectangle((25, 10, 39, 54), fill=color)
        d.rectangle((10, 25, 54, 39), fill=color)
    return np.asarray(im, dtype=np.uint8)


def build_mario11_core_stages() -> List[MarioStageLevel]:
    """World 1-1(유치원) → 1-2(초등) → 1-3(중등) 표준 튜토리얼 스테이지 24종을 구성한다."""
    stages: List[MarioStageLevel] = []

    # ---- World 1-1: 유치원 (시각 V1 그림 → 1→2→5 단어 카드 매칭, 8스테이지) ----
    all_names = [it[0] for it in _KINDERGARTEN_ITEMS]
    for idx, (name, shape, color, desc) in enumerate(_KINDERGARTEN_ITEMS, 1):
        others = [n for n in all_names if n != name]
        dists = others[:4]
        stages.append(
            MarioStageLevel(
                world_id="W1-1_KINDERGARTEN",
                level_id=f"1-1-{idx}",
                track="VISUAL_CARD",
                prompt_text=f"화면에 나타난 그림을 보고 가장 알맞은 단어 카드를 고르시오. (시각 특징: {desc})",
                correct_text=name,
                distractors=dists,
                scope="현실",
                entity=name,
                relation="definition",
                image_rgb=_draw_kindergarten_card_rgb(shape, color),
                teach_fact=("현실", name, "definition", desc),
            )
        )

    # ---- World 1-2: 초등 (연산 점 이동/면적 + 1-스텝 기초 추론, 8스테이지) ----
    elem_specs = [
        (
            "1-2-1", "COMPUTATION",
            "수직선 위 7에서 오른쪽으로 8만큼 이동한 좌표의 값은? ($7 + 8$)",
            "15", ["1", "13", "14", "16"],
            _render_1d_numberline_ascii([0, 7, 15], highlight=15, label="점 이동: 7 ──(+8)──▶ 15"),
            None,
        ),
        (
            "1-2-2", "COMPUTATION",
            "가로 길이가 6, 세로 길이가 4인 직사각형의 넓이는? ($6 * 4$)",
            "24", ["10", "20", "22", "28"],
            "면적 팽창 (6×4):\n  ┌──────┐\n  │██████│ 4\n  └──────┘\n     6   → 넓이 = 24",
            None,
        ),
        (
            "1-2-3", "COMPUTATION",
            "방정식 $3x + 5 = 20$을 만족시키는 x의 값은?",
            "5", ["3", "4", "6", "15"],
            _render_1d_numberline_ascii([0, 5, 20], highlight=5, label="균형 저울: 3x=15 → x=5"),
            None,
        ),
        (
            "1-2-4", "COMPUTATION",
            "밑변이 8이고 높이가 5인 삼각형의 넓이는? ($8 * 5 / 2$)",
            "20", ["13", "16", "40", "25"],
            "삼각형 이중벡터 넓이 = (1/2)×8×5 = 20",
            None,
        ),
        (
            "1-2-5", "INFERENCE",
            "### 지문:\n식물의 엽록체는 빛에너지를 흡수하여 이산화탄소와 물로부터 포도당과 산소를 만든다. 이 과정을 광합성이라고 한다.\n### 질문:\n식물이 광합성을 통해 만들어 내는 물질로 옳은 것은?",
            "포도당과 산소",
            ["질소와 암모니아", "이산화탄소와 물만 생성", "철과 구리", "수소와 메탄"],
            "인과 화살표: [빛+CO₂+H₂O] ──(엽록체)──▶ [포도당+산소]",
            ("현실", "광합성", "definition", "식물이 엽록체에서 빛에너지로 이산화탄소와 물로부터 포도당과 산소를 만드는 과정"),
        ),
        (
            "1-2-6", "INFERENCE",
            "### 지문:\n표준 기압에서 순수한 물은 0도에서 얼어 고체(얼음)가 되고, 100도에서 끓어 기체(수증기)가 된다.\n### 질문:\n표준 기압에서 물이 끓어 기체가 되는 온도는?",
            "100도에서 끓어 기체(수증기)가 된다",
            ["0도에서 끓어 기체가 된다", "50도에서 얼어 고체가 된다", "200도에서 액체가 된다", "영하 10도에서 기체가 된다"],
            "상태 축: [0°C 얼음] ──▶ [액체 물] ──▶ [100°C 수증기]",
            ("현실", "물의끓는점", "property", "표준 기압에서 물은 100도에서 끓어 기체가 된다"),
        ),
        (
            "1-2-7", "INFERENCE",
            "### 지문:\n민주주의 국가는 권력 남용을 막기 위해 국가 권력을 입법부, 행정부, 사법부로 나누어 서로 견제하고 균형을 이루는 삼권분립 원리를 따른다.\n### 질문:\n삼권분립 원리의 핵심 목적으로 옳은 것은?",
            "국가 권력을 입법·행정·사법으로 나누어 권력 남용을 막고 상호 견제와 균형을 이룬다",
            ["모든 권력을 한 기관에 집중시킨다", "사법부를 폐지하고 행정부가 재판한다", "입법부가 모든 행정 명령을 집행한다", "국민의 선거권을 없앤다"],
            "삼각 균형: [입법부] ⇄ [행정부] ⇄ [사법부]",
            ("현실", "삼권분립", "definition", "권력 남용을 막기 위해 입법부·행정부·사법부로 나누어 상호 견제와 균형을 이루는 원리"),
        ),
        (
            "1-2-8", "INFERENCE",
            "### 지문:\n빛은 매질이 달라질 때 속력이 변하여 진행 방향이 꺾이는 굴절 현상을 일으킨다. 그러나 거울 표면에서는 입사각과 반사각이 같게 튕겨 나오는 반사 현상이 일어난다.\n### 질문:\n지문의 설명과 일치하는 것은?",
            "매질이 달라져 빛의 속력이 변하면 진행 방향이 꺾이는 굴절이 일어난다",
            ["거울에서는 입사각과 반사각이 항상 다르다", "빛은 매질이 바뀌어도 속력이 전혀 변하지 않는다", "굴절은 거울 표면에서만 일어나는 반사다", "빛은 모든 상황에서 직선으로만 꺾이지 않고 통과한다"],
            "광선 좌표: [매질1] ──(속력변화→굴절)──▶ [매질2] | Z=4 예외: 거울 반사",
            ("현실", "빛의굴절", "definition", "매질이 달라질 때 빛의 속력이 변하여 진행 방향이 꺾이는 현상"),
        ),
    ]
    for lid, trk, qtxt, corr, dists, anim, tf in elem_specs:
        stages.append(
            MarioStageLevel(
                world_id="W1-2_ELEMENTARY",
                level_id=lid,
                track=trk,
                prompt_text=qtxt,
                correct_text=corr,
                distractors=dists,
                teach_fact=tf,
                animation_seed_ascii=anim,
            )
        )

    # ---- World 1-3: 중등 (방정식·기하·표 좌표 시뮬레이션 + 사회/법/인과 추론, 8스테이지) ----
    mid_specs = [
        (
            "1-3-1", "COMPUTATION",
            "What is the sum of the solutions to the equation $x^2 - 7x + 10 = 0$?",
            "7", ["-7", "10", "5", "2"],
            "포물선 교점: x=2, x=5 → 합 = 7",
            None,
        ),
        (
            "1-3-2", "COMPUTATION",
            "What is the radius of the circle given by $x^2 + y^2 - 4x + 6y = 3$?",
            "4", ["2", "3", "9", "16"],
            "원 중심 (2,-3), R²=16 → 반지름 R=4",
            None,
        ),
        (
            "1-3-3", "COMPUTATION",
            "In a right triangle, $\\sin(x^\\circ) = \\frac{3}{5}$. What is $\\cos(90^\\circ - x^\\circ)$?",
            "3/5", ["4/5", "3/4", "5/3", "1/5"],
            "직각삼각형 여각 대칭: sin(x) = cos(90°-x) = 3/5",
            None,
        ),
        (
            "1-3-4", "TABLE_DATA",
            "\\begin{tabular}{|c|c|c|c|c|}\\hline 10 & 11 & 12 & 12 & 35 \\\\\\hline\\end{tabular}\nThe table above lists five measurements. If the outlier measurement of 35 is removed, of the mean, median, and range, which will change the most?",
            "Range", ["Mean", "Median", "They will all change by the same amount.", "Mode"],
            "1D 수직선 이상치 35 제거: Δrange=23 >> Δmean=4.75 >> Δmedian=0.5",
            None,
        ),
        (
            "1-3-5", "TABLE_DATA",
            "갑국의 계층 비율은 상층 20%, 중층 60%, 하층 20%이다. 갑국의 사회 계층 구조 형태는?",
            "다이아몬드형 계층 구조",
            ["피라미드형 계층 구조", "모래시계형 계층 구조", "역피라미드형 계층 구조", "단일계층 구조"],
            "계층 비율 막대: 상(20%) < 중(60%) > 하(20%) → 다이아몬드형",
            None,
        ),
        (
            "1-3-6", "INFERENCE",
            "우리나라 헌법 기관 A~D의 관계이다. 이에 대한 설명으로 옳은 것은?\nA는 B의 동의를 얻어 C의 장인 대법원장을 임명한다. D는 위헌 법률 심판과 헌법 소원 심판을 담당한다.",
            "B는 예산안 심의 및 확정 권한을 가진다.",
            ["A는 위헌 법률 심판 권한을 가진다.", "C는 탄핵 소추 권한을 가진다.", "D는 대통령 직속 기관으로 직무 감찰을 담당한다.", "B는 상고심 최종 재판 권한을 가진다."],
            "헌법 행위자 바인딩: A=대통령, B=국회, C=대법원, D=헌법재판소",
            None,
        ),
        (
            "1-3-7", "INFERENCE",
            "사회 현상을 바라보는 관점 A~C에 대한 옳은 설명은?\nA는 사회를 유기체에 비유하며 조화와 균형, 사회 전체의 합의를 중시한다. B는 지배 계급의 기득권 유지와 불평등, 투쟁을 강조한다. C는 상징을 통한 상호 작용과 상황 정의를 중시한다.",
            "C는 행위자의 상황 정의와 주관적 의미 해석을 중시하는 미시적 관점이다.",
            ["A는 미시적 관점에 해당한다.", "B는 사회 전체의 합의와 조화를 중시한다.", "C는 거시적 사회 구조 중심 관점이다.", "A는 지배 계급의 착취를 강조한다."],
            "3대 이론 바인딩: A=기능론(거시·합의), B=갈등론(거시·투쟁), C=상징적상호작용론(미시)",
            None,
        ),
        (
            "1-3-8", "INFERENCE",
            "다음 자료에 대한 옳은 설명은? 전형적인 정부 형태를 채택한 갑국에서는 행정부 수반은 국민의 직접 선거로 선출되며 총의석수는 200석이다. 의석수(석): A당 70, B당 60, C당 50, D당 20.",
            "갑국에서는 의회 의원이 각료를 겸직할 수 없다.",
            ["갑국에서는 행정부 수반이 법률안 제출권을 가진다.", "갑국에서는 여대야소 현상이 나타난다.", "갑국 의회는 내각 불신임권을 가진다.", "갑국 행정부는 의회 해산권을 가진다."],
            "정부형태 바인딩: 대통령제 + 최다당 70/200 (과반 부재 → 여대야소 불가)",
            None,
        ),
    ]
    for lid, trk, qtxt, corr, dists, anim, tf in mid_specs:
        stages.append(
            MarioStageLevel(
                world_id="W1-3_MIDDLE",
                level_id=lid,
                track=trk,
                prompt_text=qtxt,
                correct_text=corr,
                distractors=dists,
                teach_fact=tf,
                animation_seed_ascii=anim,
            )
        )

    return stages


class Mario11CurriculumArena:
    """슈퍼마리오 1-1식 4단계 좌표계 게임 학습 아레나 (`1→2→5` 선택지 해금 · 추론/연산 분리 · 자동 영점 보정)."""

    def __init__(self, runtime: "HelixLivingRuntime", seed: int = 42) -> None:
        self.runtime = runtime
        self.rng = random.Random(int(seed))
        self.simulator = AnimatedCoordinateSimulator()
        self.traces: List[StagePlayTrace] = []

    def _build_progressive_choices(self, stage: MarioStageLevel, n_choices: int) -> Tuple[List[Dict[str, str]], str]:
        """지정된 선택지 개수(`1`, `2`, 또는 `5`)로 단계 해금 선지 리스트와 정답 키를 구성한다."""
        if n_choices <= 1:
            return [{"key": "A", "text": stage.correct_text}], "A"
        pool = [stage.correct_text] + list(stage.distractors[: max(1, n_choices - 1)])
        # 결정론적 셔플 (항상 A가 정답이 되지 않도록!)
        idx_list = list(range(len(pool)))
        self.rng.shuffle(idx_list)
        choices: List[Dict[str, str]] = []
        gold_key = "A"
        for pos, orig_i in enumerate(idx_list):
            ck = chr(ord("A") + pos)
            choices.append({"key": ck, "text": pool[orig_i]})
            if orig_i == 0:
                gold_key = ck
        return choices, gold_key

    def _play_visual_card_stage(self, stage: MarioStageLevel, commit_to_brain: bool = True) -> StagePlayTrace:
        """World 1-1 유치원: V1 시각 피질 직접 지각 → `1→2→5` 단어 카드 단계 해금 학습."""
        assert stage.image_rgb is not None
        # 1) 먼저 시각 피질 V1로 그림을 관찰하고 개념을 0-BP로 접지(유치원 그림책 학습!)
        vis_mp = self.runtime.sensory_cortex.perceive(image=stage.image_rgb, recognize=False)
        vis_ascii = vis_mp.visual.ascii_retina if vis_mp.visual is not None else ""
        vis_snr = float(vis_mp.visual.snr) if vis_mp.visual is not None else 0.0

        committed = False
        if commit_to_brain:
            self.runtime.sensory_cortex.learn_sensory_episode(
                concept=stage.correct_text,
                image=stage.image_rgb,
                description_ko=stage.teach_fact[3] if stage.teach_fact else stage.correct_text,
                source_tag=f"MARIO11::{stage.level_id}",
                commit_to_brain=True,
                trust_level="verified",
            )
            committed = True

        # 2) 이제 그림만 다시 보여주고(라벨 숨김!) V1 인식 결과를 내부 가설로 삼아 1→2→5 카드 매칭!
        rec_mp = self.runtime.sensory_cortex.perceive(image=stage.image_rgb, recognize=True)
        v1_pred = str(rec_mp.recognized_concept or "")
        v1_conf = float(rec_mp.recognition_score or 0.0)
        hyp_ko = f"[VISUAL_CARD V1 선지각] 그림 인식 가설 = '{v1_pred}' (V1 SNR={vis_snr:.3f}, 공명={v1_conf:.2f})"

        unlock_results: Dict[int, Dict[str, Any]] = {}
        for k in (1, 2, 5):
            ch_k, gold_k = self._build_progressive_choices(stage, k)
            chosen_k = ""
            for ch in ch_k:
                if v1_pred and v1_pred == ch["text"]:
                    chosen_k = ch["key"]
                    break
            ok = (chosen_k == gold_k)
            unlock_results[k] = {
                "n_choices": k,
                "gold_key": gold_k,
                "pred_key": chosen_k,
                "correct": ok,
                "confidence": round(v1_conf, 3),
                "source_tag": "V1_SENSORY_CARD_MATCH",
            }
            self.runtime.q9_branch.notebook.record_external_outcome("visual_kindergarten_card", "direct_wave_sonar", succeeded=ok)

        frames = [
            f"[Frame 1/4 · W1-1 유치원 시각 지각]\n{vis_ascii[:260]}",
            f"[Frame 2/4 · V1 내부 가설 (카드 비공개)]\n{hyp_ko}",
            f"[Frame 3/4 · 카드 단계 해금 1→2→5]\n"
            + "\n".join(
                f"  {k}지선다: {'✅ O' if unlock_results[k]['correct'] else '❌ X'} (선택={unlock_results[k]['pred_key']} / 정답={unlock_results[k]['gold_key']})"
                for k in (1, 2, 5)
            ),
            f"[Frame 4/4 · CLEAR] '{stage.correct_text}' V1↔언어 0-BP 접지 완료!",
        ]
        return StagePlayTrace(
            world_id=stage.world_id,
            level_id=stage.level_id,
            track=stage.track,
            prompt_preview=stage.prompt_text[:180],
            hypothesis_before_choices=hyp_ko,
            frames_ascii=frames,
            unlock_results=unlock_results,
            cleared_all_unlocks=all(unlock_results[k]["correct"] for k in (1, 2, 5)),
            committed_0bp=committed,
        )

    def _play_reasoning_stage(
        self,
        stage: MarioStageLevel,
        commit_to_brain: bool = True,
        use_reflect_2x: bool = False,
    ) -> StagePlayTrace:
        """World 1-2 ~ 1-4: 지문·좌표 시뮬레이션 선공개 → `1→2→5` 단계 해금 → O/X 정책·영점 자동 학습!"""
        # Phase 1: 선택지 0개(완전 비공개!) 상태에서 내부 가설 선(先)수립!
        hyp = self.simulator.perceive_and_hypothesize(stage.prompt_text, has_math_cue=(stage.track == "COMPUTATION"))

        unlock_results: Dict[int, Dict[str, Any]] = {}
        last_frames: List[str] = []
        for k in (1, 2, 5):
            ch_k, gold_k = self._build_progressive_choices(stage, k)
            eff_choices = ch_k + [{"key": "B", "text": "해당 내용과 무관한 거짓 진술이다"}] if k == 1 else ch_k
            if use_reflect_2x and k >= 2:
                out = self.runtime.think_with_reflective_loop_2x(
                    scope=stage.scope,
                    entity=stage.entity,
                    relation=stage.relation,
                    question_text=stage.prompt_text,
                    choices=eff_choices,
                    use_pruning=False,
                    record_gap_on_fail=False,
                )
            else:
                out = self.runtime.think_with_branches(
                    scope=stage.scope,
                    entity=stage.entity,
                    relation=stage.relation,
                    question_text=stage.prompt_text,
                    choices=eff_choices,
                    use_pruning=False,
                    use_notebook=True,
                )

            pred_k = str(out.get("choice_key") or "").strip().upper() if out.get("status") == "ANSWER" else ""
            ok = bool(pred_k and pred_k == gold_k)
            src = str(out.get("source_tag") or "")
            conf = float(out.get("confidence") or 0.0)
            strat = str(out.get("winning_strategy") or "")
            prob_t = str(out.get("problem_type") or stage.track.lower())

            # 외부 O/X 피드백만으로 MethodNotebook 정책 학습 (반-굿하트 원칙!)
            if strat:
                self.runtime.q9_branch.notebook.record_external_outcome(prob_t, strat, succeeded=ok)
            # 자동 문턱 영점 보정기에 연습/게임 관찰 기록 (답안 확정 + 근접 기권 후보 곡선 전체 수집 · 봉인 시험 아님!)
            if src in ("Q9_REFLECT_PASS2_ANALOGICAL", "ELIMINATION_NEG", "BOGI_STATEMENT_VERIFIER"):
                raw_margin = out.get("decision_margin")
                eff_margin = float(raw_margin) if raw_margin is not None else max(0.035, conf - 0.50)
                eff_score = float(out.get("decision_score") or conf)
                self.runtime.q9_branch.threshold_calibrator.record(
                    strategy=src,
                    score=eff_score,
                    margin=eff_margin,
                    is_correct=ok,
                    n_choices=k,
                )
            nm = out.get("near_miss_candidate")
            if isinstance(nm, dict) and nm.get("choice_key") and nm.get("strategy"):
                nm_ok = str(nm["choice_key"]).strip().upper() == gold_k
                self.runtime.q9_branch.threshold_calibrator.record(
                    strategy=str(nm["strategy"]),
                    score=float(nm.get("score") or 0.0),
                    margin=float(nm.get("margin") or 0.0),
                    is_correct=nm_ok,
                    n_choices=k,
                )

            unlock_results[k] = {
                "n_choices": k,
                "gold_key": gold_k,
                "pred_key": pred_k,
                "correct": ok,
                "confidence": round(conf, 3),
                "source_tag": src,
            }
            ca = out.get("coord_animation")
            if isinstance(ca, dict) and ca.get("frames_ascii"):
                last_frames = list(ca["frames_ascii"])

        # 스테이지 클리어 보상으로 검증된 기초 원리(교과 사실)만 0-BP 각인 (번호 암기 0%!)
        committed = False
        if commit_to_brain and stage.teach_fact is not None:
            sc, ent, rel, val = stage.teach_fact
            res_obs = self.runtime.observe(
                op="fact",
                scope=sc,
                ent_a=ent,
                ent_b_or_loc=val,
                source_side="external",
                relation=rel,
                salience=1.15,
                trust_level="verified",
                provenance=f"MARIO11::{stage.level_id}",
            )
            committed = not bool(res_obs.get("quarantined"))

        if not last_frames:
            last_frames = [
                f"[Frame 1/4 · {stage.world_id} ({stage.track})]\n{hyp.summary_ko}",
                f"[Frame 2/4 · 좌표 애니메이션 시뮬레이션]\n{stage.animation_seed_ascii or hyp.summary_ko}",
                "[Frame 3/4 · 선택지 해금 1→2→5]\n"
                + "\n".join(
                    f"  {k}지선다: {'✅ O' if unlock_results[k]['correct'] else '❌ X'} ({unlock_results[k]['source_tag'][:24]})"
                    for k in (1, 2, 5)
                ),
                f"[Frame 4/4 · STAGE {'CLEAR' if unlock_results[5]['correct'] else 'TRAINING'}]",
            ]
        return StagePlayTrace(
            world_id=stage.world_id,
            level_id=stage.level_id,
            track=stage.track,
            prompt_preview=stage.prompt_text[:200],
            hypothesis_before_choices=hyp.summary_ko,
            frames_ascii=last_frames,
            unlock_results=unlock_results,
            cleared_all_unlocks=all(unlock_results[k]["correct"] for k in (1, 2, 5)),
            committed_0bp=committed,
        )

    def run_world_campaign(
        self,
        *,
        practice_boss_items: Optional[Sequence[Dict[str, Any]]] = None,
        practice_split_name: str = "practice_only",
        max_boss_items: int = 24,
        commit_to_brain: bool = True,
        world_filter: str = "all",
        use_reflect_2x: bool = False,
    ) -> Dict[str, Any]:
        """World 1-1(유치원) → 1-2(초등) → 1-3(중등) → 1-4(고등 연습 보스전) 전체 또는 선택 월드를 완주한다."""
        if "sealed" in str(practice_split_name).lower() or "blind" in str(practice_split_name).lower():
            raise ValueError("SECURITY GUARD: Sealed/Blind 시험 문항은 Mario11 게임 훈련에 절대 투입할 수 없습니다!")

        t0 = time.perf_counter()
        ev_before = len(self.runtime.agent.event_log)
        stages = build_mario11_core_stages()

        # World 1-4: 공식 연습 기출에서 추론/연산/표 보스 스테이지 자동 편성 (봉인 0%!)
        if practice_boss_items and int(max_boss_items) > 0:
            added = 0
            for it in practice_boss_items:
                if added >= int(max_boss_items):
                    break
                ch_raw = it.get("choices") or []
                gold_k = str(it.get("answer_key") or it.get("gold_key") or "").strip().upper()
                if len(ch_raw) < 3 or not gold_k:
                    continue
                corr_txt = ""
                dists: List[str] = []
                for ch in ch_raw:
                    ck = str(ch.get("key") or "").strip().upper()
                    ct = str(ch.get("text") or "").strip()
                    if ck == gold_k:
                        corr_txt = ct
                    elif ct:
                        dists.append(ct)
                if not corr_txt or len(dists) < 2:
                    continue
                qt = str(it.get("question") or "")
                subj = str(it.get("subject") or "")
                if r"\begin{tabular}" in qt:
                    trk = "TABLE_DATA"
                elif any(w in subj.lower() for w in ("math", "수학", "화학", "물리")):
                    trk = "COMPUTATION"
                else:
                    trk = "INFERENCE"
                added += 1
                stages.append(
                    MarioStageLevel(
                        world_id="W1-4_HIGH",
                        level_id=f"1-4-{added}",
                        track=trk,
                        prompt_text=qt,
                        correct_text=corr_txt,
                        distractors=dists[:4],
                        scope=str(it.get("scope") or ("EN" if "sat" in subj.lower() else "현실")),
                    )
                )

        wf = str(world_filter or "all").strip().upper()
        if wf and wf != "ALL":
            stages = [st for st in stages if st.world_id.upper() == wf or st.world_id.upper().startswith(wf)]

        self.traces = []
        world_stats: Dict[str, Dict[str, int]] = {}
        track_stats: Dict[str, Dict[str, int]] = {}

        for st in stages:
            if st.track == "VISUAL_CARD":
                tr = self._play_visual_card_stage(st, commit_to_brain=commit_to_brain)
            else:
                tr = self._play_reasoning_stage(
                    st,
                    commit_to_brain=commit_to_brain,
                    use_reflect_2x=(use_reflect_2x and st.world_id == "W1-4_HIGH"),
                )
            self.traces.append(tr)

            ws = world_stats.setdefault(st.world_id, {"stages": 0, "u1_ok": 0, "u2_ok": 0, "u5_ok": 0, "full_clear": 0})
            ws["stages"] += 1
            ws["u1_ok"] += int(bool(tr.unlock_results[1]["correct"]))
            ws["u2_ok"] += int(bool(tr.unlock_results[2]["correct"]))
            ws["u5_ok"] += int(bool(tr.unlock_results[5]["correct"]))
            ws["full_clear"] += int(bool(tr.cleared_all_unlocks))

            ts = track_stats.setdefault(st.track, {"stages": 0, "u5_ok": 0})
            ts["stages"] += 1
            ts["u5_ok"] += int(bool(tr.unlock_results[5]["correct"]))

        # 캠페인 종료 시 축적된 연습 O/X 기록으로 문턱 영점 자동 보정 실행! (균형 β=1.10: 재현율·정밀도 동반 최적화!)
        calib_res = self.runtime.q9_branch.threshold_calibrator.calibrate_from_history(beta=1.10, min_samples=4)
        ev_after = len(self.runtime.agent.event_log)

        return {
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "total_stages": len(self.traces),
            "events_before": ev_before,
            "events_after": ev_after,
            "new_0bp_events": ev_after - ev_before,
            "world_stats": world_stats,
            "track_stats": track_stats,
            "calibration": calib_res,
            "notebook_summary": self.runtime.q9_branch.notebook.summary(),
        }
