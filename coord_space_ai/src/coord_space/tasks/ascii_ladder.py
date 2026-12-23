"""Phase 5-B (Helix v6.1-AsciiLadder) Task S: 5계단 고해상도(24×24) 아스키 아트 아동 발달 사다리 (1~2계단).

ROADMAP.md Phase 5-B 1~2계단 규격을 100% 공정·결정론적 순수 Python(PyTorch 무의존)으로 구현:
  - 8대 아동기 대표 사물 (고유 기하 + 위상 불변량 β₀/β₁ + 응집물리 결정/비정질/화합물 구조):
      0: 고리   (β₀=1, β₁=1, 둥근 단일 고리)
      1: 안경   (β₀=1, β₁=2, 쌍고리 + 코받침 다리)
      2: 별     (β₀=1, β₁=0, 5각 대칭 방사형 뾰족 별 — 높은 결정 질서도)
      3: 사과   (β₀=1, β₁=0, 둥근 몸통 + 꼭지·잎 화합물)
      4: 집     (β₀=1, β₁=1, 삼각 지붕 + 직선 벽 + 사각 창문 구멍 — 고리와 위상 동일, 기하로 구별!)
      5: 나무   (β₀=1, β₁=0, 위쪽 삼각 수관 + 아래쪽 가는 기둥)
      6: 배     (β₀=1, β₁=0, 아래쪽 사다리꼴 선체 + 돛대 + 비대칭 돛)
      7: 쌍둥이 (β₀=2, β₁=0, 분리된 두 사과 — "양손의 사과 1+1=2")
  - 4대 발달 하위유형 (표면 통계·단일 모달 지름길 완전 차단!):
      1) stage1_invariance         : 크기·위치·미학습 아스키 문자셋·배경 잡음 불변 인식 (텍스트 100% 중립!)
      2) stage1_d22_scope          : D22 그림판 vs 글판 이중 표상 엄격 격리 (그림판과 글판이 서로 다른 사물 + 글자에 기호 혼합!)
      3) stage2_covering_novelty   : 20% 획 가림·결손 + 미세 변형(ε-잔차 집중 & 커버링 가능성 시험, 텍스트 100% 중립!)
      4) stage2_compression_identity: 단어→4D점(VQ)→24×24 아스키 생성 & 양방향 압축 동일성 시험 (테스트 시 미학습 묘사 표현 포함!)
  - 엄격한 OOD 일반화 분할:
      Train : 표준 크기(0.86~1.04), 중앙(±2칸), 학습 문자셋 A (# * O + / \\ | - _ =), 잡음 0~1개
      Val   : 이동(±3칸), 크기(0.78~1.10), 혼합 문자셋, 잡음 1~3개
      Test  : ★ 미학습 극단 크기(0.70~0.78 소형 또는 1.06~1.16 대형) + 구석 이동(±3~4칸)
              + 100% 미학습 아스키 문자셋 B (@ % & $ ~ ^ : ; x m w v) + 배경 잡음(2~5개)!
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple

GRID_SIZE: int = 24

ASCII_CLASSES: Tuple[str, ...] = (
    "고리",
    "안경",
    "별",
    "사과",
    "집",
    "나무",
    "배",
    "쌍둥이",
)

# Train / Val / Test 문자셋 엄격 분리!
# 각 문자셋은 (fill_chars, horiz_chars, vert_chars, diag_pos_chars, diag_neg_chars, curve_chars)
TRAIN_CHARSET: Dict[str, Tuple[str, ...]] = {
    "fill": ("#", "*", "+"),
    "horiz": ("-", "="),
    "vert": ("|",),
    "diag_pos": ("/",),
    "diag_neg": ("\\",),
    "curve": ("O", "*"),
    "accent": ("+", "_"),
}

TEST_UNSEEN_CHARSET: Dict[str, Tuple[str, ...]] = {
    "fill": ("@", "%", "&", "$", "m", "w"),
    "horiz": ("~", "^"),
    "vert": (":", ";"),
    "diag_pos": ("x", "v"),
    "diag_neg": ("x", "v"),
    "curve": ("@", "%", "m"),
    "accent": ("$", "&"),
}

CLUTTER_CHARS: Tuple[str, ...] = (".", ",", "'", "`")

# 전체 아스키 문자 어휘 (ID 0 = 공백 ' ')
ALL_ASCII_CHARS: Tuple[str, ...] = (
    " ",
    "#", "*", "O", "+", "/", "\\", "|", "-", "_", "=",   # Train charset (1..10)
    "@", "%", "&", "$", "~", "^", ":", ";", "x", "m", "w", "v",  # Test unseen charset (11..22)
    ".", ",", "'", "`",  # Clutter (23..26)
)
ASCII_CHAR_TO_ID: Dict[str, int] = {ch: i for i, ch in enumerate(ALL_ASCII_CHARS)}
NUM_ASCII_CHARS: int = len(ALL_ASCII_CHARS)  # 27

# 시각적 글리프 기본 특성 (Helix와 Transformer 양쪽에 100% 동일하게 제공되는 순수 글리프 잉크/방향 채널!)
# [ink_density, horiz_stroke, vert_stroke, diag_pos, diag_neg]
_CHAR_VISUAL_FEATS: Dict[str, Tuple[float, float, float, float, float]] = {
    " ": (0.00, 0.0, 0.0, 0.0, 0.0),
    # Train charset
    "#": (1.00, 0.5, 0.5, 0.0, 0.0),
    "*": (0.90, 0.3, 0.3, 0.4, 0.4),
    "O": (0.90, 0.4, 0.4, 0.3, 0.3),
    "+": (0.85, 0.6, 0.6, 0.0, 0.0),
    "/": (0.75, 0.0, 0.0, 1.0, 0.0),
    "\\": (0.75, 0.0, 0.0, 0.0, 1.0),
    "|": (0.75, 0.0, 1.0, 0.0, 0.0),
    "-": (0.70, 1.0, 0.0, 0.0, 0.0),
    "_": (0.70, 1.0, 0.0, 0.0, 0.0),
    "=": (0.80, 1.0, 0.0, 0.0, 0.0),
    # Unseen test charset
    "@": (1.00, 0.4, 0.4, 0.3, 0.3),
    "%": (0.95, 0.2, 0.2, 0.8, 0.2),
    "&": (0.95, 0.3, 0.3, 0.4, 0.4),
    "$": (0.95, 0.3, 0.7, 0.2, 0.2),
    "~": (0.70, 1.0, 0.0, 0.0, 0.0),
    "^": (0.75, 0.3, 0.0, 0.5, 0.5),
    ":": (0.65, 0.0, 1.0, 0.0, 0.0),
    ";": (0.65, 0.0, 1.0, 0.0, 0.0),
    "x": (0.85, 0.0, 0.0, 0.7, 0.7),
    "m": (0.95, 0.4, 0.6, 0.0, 0.0),
    "w": (0.95, 0.4, 0.5, 0.3, 0.3),
    "v": (0.80, 0.0, 0.2, 0.6, 0.6),
    # Clutter (약한 잉크 밀도 -> 실제 아스키 아트의 배경 점묘)
    ".": (0.28, 0.0, 0.0, 0.0, 0.0),
    ",": (0.30, 0.0, 0.1, 0.1, 0.0),
    "'": (0.28, 0.0, 0.2, 0.0, 0.0),
    "`": (0.28, 0.0, 0.1, 0.0, 0.1),
}

# 한국어 자모 쿼크 100% 호환(UNK=0, <=6음절) 2계단 표현 사전 (Train/Val/Test 표현 다양화!)
_CLASS_WORD_PROMPTS: Dict[str, Dict[str, Tuple[Tuple[str, ...], ...]]] = {
    "고리": {
        "train": (("고리", "모양", "그려"), ("둥근", "고리", "떠올려"), ("가운데", "빈", "고리")),
        "val": (("고리", "그림", "맞춰"), ("동그란", "고리", "생각")),
        "test": (("둥글고", "속빈", "고리"), ("한개", "구멍", "고리"), ("고리", "형태", "그려")),
    },
    "안경": {
        "train": (("안경", "모양", "그려"), ("쌍고리", "안경", "떠올려"), ("구멍", "두개", "안경")),
        "val": (("안경", "그림", "맞춰"), ("양쪽", "렌즈", "안경")),
        "test": (("두개", "구멍", "안경"), ("나란한", "렌즈", "안경"), ("안경", "형태", "그려")),
    },
    "별": {
        "train": (("별", "모양", "그려"), ("뾰족한", "별", "떠올려"), ("빛나는", "별", "생각")),
        "val": (("별", "그림", "맞춰"), ("다섯", "뿔", "별")),
        "test": (("다섯", "끝", "별"), ("반짝", "뾰족", "별"), ("별", "형태", "그려")),
    },
    "사과": {
        "train": (("사과", "모양", "그려"), ("꼭지", "사과", "떠올려"), ("둥근", "사과", "생각")),
        "val": (("사과", "그림", "맞춰"), ("열매", "사과", "그려")),
        "test": (("꼭지", "달린", "사과"), ("통통한", "과일", "사과"), ("사과", "형태", "그려")),
    },
    "집": {
        "train": (("집", "모양", "그려"), ("지붕", "창문", "집"), ("세모", "지붕", "집")),
        "val": (("집", "그림", "맞춰"), ("창문", "있는", "집")),
        "test": (("뾰족", "지붕", "집"), ("네모", "벽과", "집"), ("집", "형태", "그려")),
    },
    "나무": {
        "train": (("나무", "모양", "그려"), ("잎과", "기둥", "나무"), ("푸른", "나무", "떠올려")),
        "val": (("나무", "그림", "맞춰"), ("기둥", "선", "나무")),
        "test": (("위쪽", "잎", "나무"), ("곧은", "기둥", "나무"), ("나무", "형태", "그려")),
    },
    "배": {
        "train": (("배", "모양", "그려"), ("돛단", "배", "떠올려"), ("바다", "돛", "배")),
        "val": (("배", "그림", "맞춰"), ("선체", "돛", "배")),
        "test": (("돛대", "세운", "배"), ("물위", "돛단", "배"), ("배", "형태", "그려")),
    },
    "쌍둥이": {
        "train": (("쌍둥이", "모양", "그려"), ("양손", "사과", "쌍둥이"), ("두개", "쌍둥이", "떠올려")),
        "val": (("쌍둥이", "그림", "맞춰"), ("둘로", "나뉜", "쌍둥이")),
        "test": (("떨어진", "두개", "쌍둥이"), ("양쪽", "사과", "쌍둥이"), ("쌍둥이", "형태", "그려")),
    },
}

# D22 글판 내 리터럴 기호 토큰 (jamo.py QUARK_TO_ID 100% 호환 -> UNK=0!)
_TEXT_LITERAL_SYMBOLS: Tuple[str, ...] = ("/", "-", ":", "(", ")", "o", "x", "m", "w", "v")


def _render_shape_roles(
    cls_idx: int,
    cx: float,
    cy: float,
    scale: float,
    grid_size: int = GRID_SIZE,
) -> List[List[str]]:
    """각 픽셀의 기하학적 획 역할(' ', 'fill', 'horiz', 'vert', 'diag_pos', 'diag_neg', 'curve', 'accent')을 계산한다."""
    roles = [[" " for _ in range(grid_size)] for _ in range(grid_size)]
    s = max(0.55, float(scale))

    for r in range(grid_size):
        dy = (r - cy) / s
        for c in range(grid_size):
            dx = (c - cx) / s
            role = " "

            if cls_idx == 0:
                # 0: 고리 (Ring, β₀=1, β₁=1) — 둥근 도넛 링
                rad = math.hypot(dx, dy)
                if 4.0 <= rad <= 7.4:
                    if abs(dy) > abs(dx) * 1.6:
                        role = "horiz"
                    elif abs(dx) > abs(dy) * 1.6:
                        role = "vert"
                    elif dx * dy < 0:
                        role = "diag_pos"
                    else:
                        role = "curve"

            elif cls_idx == 1:
                # 1: 안경 (Glasses, β₀=1, β₁=2) — 좌우 쌍고리 + 중앙 코받침 다리
                r_left = math.hypot(dx + 4.4, dy)
                r_right = math.hypot(dx - 4.4, dy)
                in_left = 1.9 <= r_left <= 4.1
                in_right = 1.9 <= r_right <= 4.1
                in_bridge = (abs(dx) <= 1.2) and (abs(dy) <= 0.85)
                if in_bridge:
                    role = "horiz"
                elif in_left or in_right:
                    lx = (dx + 4.4) if in_left else (dx - 4.4)
                    if abs(dy) > abs(lx) * 1.5:
                        role = "horiz"
                    elif abs(lx) > abs(dy) * 1.5:
                        role = "vert"
                    else:
                        role = "curve"

            elif cls_idx == 2:
                # 2: 별 (5-Point Star, β₀=1, β₁=0) — 5각 대칭 방사형 별 (소형 스케일에서도 팔 단절 방지!)
                rad = math.hypot(dx, dy)
                ang = math.atan2(dy, dx) + math.pi * 0.5
                star_r = 5.1 + 2.9 * math.cos(5.0 * ang)
                if rad <= star_r:
                    if rad >= star_r - 1.5:
                        role = "accent" if abs(math.cos(5.0 * ang)) > 0.5 else "diag_pos"
                    else:
                        role = "fill"

            elif cls_idx == 3:
                # 3: 사과 (Apple, β₀=1, β₁=0) — 둥근 과실 + 상단 꼭지 & 잎
                # 과실 몸통 (하단 중심 cy + 1.0s)
                ay = dy - 1.1
                indent = 0.85 * math.exp(-((dx / 1.8) ** 2))
                body_d = (dx / 5.7) ** 2 + ((ay + indent * (1.0 if ay < 0 else -0.4)) / 5.2) ** 2
                in_body = body_d <= 1.0
                in_stem = (abs(dx - 0.15 * max(0.0, -dy - 3.5)) <= 0.75) and (-7.4 <= dy <= -3.2)
                in_leaf = (0.7 <= dx <= 3.8) and (-7.1 <= dy <= -4.7) and (abs((dy + 5.9) + 0.45 * (dx - 2.2)) <= 1.05)
                if in_stem:
                    role = "vert"
                elif in_leaf:
                    role = "diag_pos"
                elif in_body:
                    role = "curve" if body_d >= 0.72 else "fill"

            elif cls_idx == 4:
                # 4: 집 (House, β₀=1, β₁=1) — 삼각 지붕 + 직선 사각 벽 + 중앙 사각 창문 구멍!
                in_roof = (-7.5 <= dy <= -1.0) and (abs(dx) <= (dy + 7.8) * 1.05)
                in_wall = (-1.0 < dy <= 6.8) and (abs(dx) <= 5.6)
                in_window = (1.1 <= dy <= 4.3) and (abs(dx) <= 1.9)
                if in_roof:
                    edge_d = abs(abs(dx) - (dy + 7.8) * 1.05)
                    if edge_d <= 1.15:
                        role = "diag_pos" if dx < 0 else "diag_neg"
                    elif dy >= -1.8:
                        role = "horiz"
                    else:
                        role = "fill"
                elif in_wall and not in_window:
                    if abs(dx) >= 4.5:
                        role = "vert"
                    elif dy >= 5.7 or dy <= 0.1:
                        role = "horiz"
                    else:
                        role = "fill"

            elif cls_idx == 5:
                # 5: 나무 (Tree, β₀=1, β₁=0) — 위쪽 2단 삼각 수관 + 아래쪽 가는 수직 기둥
                in_top_crown = (-7.6 <= dy <= -2.2) and (abs(dx) <= (dy + 7.9) * 0.92)
                in_mid_crown = (-3.4 <= dy <= 2.0) and (abs(dx) <= (dy + 4.4) * 1.05)
                in_trunk = (2.0 < dy <= 7.4) and (abs(dx) <= 1.55)
                if in_top_crown or in_mid_crown:
                    if abs(dx) >= 4.2:
                        role = "diag_pos" if dx < 0 else "diag_neg"
                    else:
                        role = "fill"
                elif in_trunk:
                    role = "vert"

            elif cls_idx == 6:
                # 6: 배 (Boat / Sailboat, β₀=1, β₁=0) — 아래쪽 사다리꼴 선체 + 돛대 + 오른쪽 삼각 돛
                in_hull = (2.4 <= dy <= 6.8) and (abs(dx) <= 7.2 - 0.55 * (dy - 2.4))
                in_mast = (-6.8 <= dy <= 2.6) and (abs(dx + 0.8) <= 0.78)
                in_sail = (-6.2 <= dy <= 1.6) and (dx >= -0.2) and (dx <= (dy + 6.8) * 0.78)
                if in_mast:
                    role = "vert"
                elif in_hull:
                    role = "horiz" if (dy <= 3.3 or dy >= 5.8) else "fill"
                elif in_sail:
                    if abs(dx - (dy + 6.8) * 0.78) <= 1.1:
                        role = "diag_neg"
                    else:
                        role = "fill"

            elif cls_idx == 7:
                # 7: 쌍둥이 (Twin Apples, β₀=2, β₁=0) — 공간적으로 확실히 분리된 두 덩어리 ("1+1=2")
                r_l = ((dx + 4.6) / 3.0) ** 2 + ((dy - 0.8) / 3.1) ** 2
                r_r = ((dx - 4.6) / 3.0) ** 2 + ((dy + 0.6) / 3.1) ** 2
                stem_l = (abs(dx + 4.6) <= 0.65) and (-4.0 <= dy <= -2.0)
                stem_r = (abs(dx - 4.6) <= 0.65) and (-5.3 <= dy <= -3.3)
                if stem_l or stem_r:
                    role = "vert"
                elif r_l <= 1.0 or r_r <= 1.0:
                    d_cur = r_l if r_l <= 1.0 else r_r
                    role = "curve" if d_cur >= 0.68 else "fill"

            roles[r][c] = role
    return roles


def render_canonical_occupancy(cls_idx: int, grid_size: int = GRID_SIZE) -> List[List[float]]:
    """정규 중앙(scale=0.95) 24×24 이진 점유 맵 [0.0 / 1.0] (양방향 복원·Word→ASCII 생성 정답 타겟!)."""
    mid = (grid_size - 1) * 0.5
    roles = _render_shape_roles(cls_idx, cx=mid, cy=mid, scale=0.95, grid_size=grid_size)
    return [[1.0 if ch != " " else 0.0 for ch in row] for row in roles]


def _roles_to_ascii_grid(
    roles: List[List[str]],
    charset: Dict[str, Tuple[str, ...]],
    rng: random.Random,
    stroke_drop_prob: float = 0.0,
    n_clutter: int = 0,
    heavy_inpaint: bool = False,
) -> List[List[str]]:
    """기하학적 획 역할 격자를 실제 아스키 문자 24×24 격자로 렌더링한다 (획 가림·3계단 대형 마스킹·잡음 지원)."""
    H = len(roles)
    W = len(roles[0])
    # 스타일 일관성: 샘플 내 주요 채우기 문자를 골라 실제 아스키 아트처럼 자연스럽게 렌더링
    primary_fill = rng.choice(charset["fill"])
    primary_curve = rng.choice(charset["curve"])
    grid: List[List[str]] = [[" " for _ in range(W)] for _ in range(H)]

    # 선택적 국소/대형 연속 블록 가림 (2계단 20% 결손 vs 3계단 35~45% 대형 가림 빈칸 복원!)
    occ_r0 = occ_r1 = occ_c0 = occ_c1 = -1
    if heavy_inpaint:
        # 활성 전경 영역의 무게중심을 기준으로 35~45%를 덮는 대형 연속 사분면/띠 가림!
        active_pts = [(r, c) for r in range(H) for c in range(W) if roles[r][c] != " "]
        if active_pts:
            r_min = min(r for r, _ in active_pts)
            r_max = max(r for r, _ in active_pts)
            c_min = min(c for _, c in active_pts)
            c_max = max(c for _, c in active_pts)
            r_mid = (r_min + r_max) // 2
            c_mid = (c_min + c_max) // 2
            mode = rng.randrange(4)
            if mode == 0:
                # 좌측 ~40% 대형 가림
                occ_r0, occ_r1 = r_min, r_max + 1
                occ_c0, occ_c1 = c_min, max(c_min + 3, c_mid)
            elif mode == 1:
                # 우측 ~40% 대형 가림
                occ_r0, occ_r1 = r_min, r_max + 1
                occ_c0, occ_c1 = c_mid, c_max + 1
            elif mode == 2:
                # 상단 ~40% 대형 가림
                occ_r0, occ_r1 = r_min, max(r_min + 3, r_mid)
                occ_c0, occ_c1 = c_min, c_max + 1
            else:
                # 하단 ~40% 대형 가림
                occ_r0, occ_r1 = r_mid, r_max + 1
                occ_c0, occ_c1 = c_min, c_max + 1
    elif stroke_drop_prob > 0.0:
        occ_r0 = rng.randint(4, H - 9)
        occ_c0 = rng.randint(4, W - 9)
        occ_r1 = occ_r0 + rng.randint(4, 6)
        occ_c1 = occ_c0 + rng.randint(4, 6)

    for r in range(H):
        for c in range(W):
            rl = roles[r][c]
            if rl == " ":
                continue
            if occ_r0 <= r < occ_r1 and occ_c0 <= c < occ_c1:
                continue
            if (not heavy_inpaint) and stroke_drop_prob > 0.0 and rng.random() < stroke_drop_prob * 0.45:
                continue
            if rl == "fill":
                grid[r][c] = primary_fill if rng.random() < 0.78 else rng.choice(charset["fill"])
            elif rl == "curve":
                grid[r][c] = primary_curve if rng.random() < 0.75 else rng.choice(charset["curve"])
            else:
                grid[r][c] = rng.choice(charset.get(rl, charset["fill"]))

    # 배경 잡음 점묘 (빈 칸에만 배치 — 덩어리 구조는 유지하되 원시 픽셀 계수를 방해!)
    if n_clutter > 0:
        empty_cells = [(r, c) for r in range(1, H - 1) for c in range(1, W - 1) if grid[r][c] == " "]
        rng.shuffle(empty_cells)
        for r, c in empty_cells[:n_clutter]:
            grid[r][c] = rng.choice(CLUTTER_CHARS)

    return grid


def ascii_grid_to_tensors(
    grid: List[List[str]],
) -> Tuple[List[List[int]], List[List[List[float]]], float]:
    """24×24 아스키 문자 격자 -> (char_ids [24x24], visual_feats [5x24x24], whitespace_ratio).

    Helix와 SmallAsciiTransformer 양쪽에 100% 동일한 입력 규격으로 전달된다!
    """
    H = len(grid)
    W = len(grid[0])
    char_ids = [[ASCII_CHAR_TO_ID.get(grid[r][c], 0) for c in range(W)] for r in range(H)]
    feats = [[[0.0 for _ in range(W)] for _ in range(H)] for _ in range(5)]
    n_space = 0
    for r in range(H):
        for c in range(W):
            ch = grid[r][c]
            if ch == " ":
                n_space += 1
            f5 = _CHAR_VISUAL_FEATS.get(ch, (0.85, 0.25, 0.25, 0.25, 0.25))
            for k in range(5):
                feats[k][r][c] = f5[k]
    ws_ratio = n_space / float(max(1, H * W))
    return char_ids, feats, ws_ratio


def make_empty_ascii_grid(grid_size: int = GRID_SIZE) -> List[List[str]]:
    return [[" " for _ in range(grid_size)] for _ in range(grid_size)]


def generate_unknown_scribble_grid(rng: random.Random, grid_size: int = GRID_SIZE) -> List[List[str]]:
    """Test C1 (Conway-Soifer Covering Feasibility & D193 기권 시험)용 미지 괴물/무작위 낙서 24×24 아스키."""
    grid = make_empty_ascii_grid(grid_size)
    syms = tuple(TEST_UNSEEN_CHARSET["fill"] + TEST_UNSEEN_CHARSET["horiz"] + TEST_UNSEEN_CHARSET["vert"])
    # 무작위 지그재그 선분 4~6개 + 흩어진 파편 -> 어떤 8개 정상 사물과도 다른 미지 패턴!
    n_strokes = rng.randint(4, 6)
    for _ in range(n_strokes):
        r = rng.randint(2, grid_size - 3)
        c = rng.randint(2, grid_size - 3)
        length = rng.randint(8, 16)
        dr = rng.choice((-1, 0, 1))
        dc = rng.choice((-1, 0, 1))
        if dr == 0 and dc == 0:
            dc = 1
        sym = rng.choice(syms)
        for _step in range(length):
            if 1 <= r < grid_size - 1 and 1 <= c < grid_size - 1:
                grid[r][c] = sym
            if rng.random() < 0.35:
                dr = rng.choice((-1, 0, 1))
                dc = rng.choice((-1, 0, 1))
            r = max(1, min(grid_size - 2, r + dr))
            c = max(1, min(grid_size - 2, c + dc))
    return grid


def format_ascii_grid(grid: List[List[str]]) -> str:
    """24×24 아스키 격자를 테두리가 있는 보기 좋은 문자열로 출력한다."""
    W = len(grid[0])
    border = "+" + ("-" * W) + "+"
    lines = [border] + ["|" + "".join(row) + "|" for row in grid] + [border]
    return "\n".join(lines)


def render_prob_grid_as_ascii(prob_grid: Sequence[Sequence[float]], thresh: float = 0.42) -> str:
    """모델이 복원·생성한 24×24 확률 맵을 고해상도 음영 아스키 아트로 렌더링한다."""
    H = len(prob_grid)
    W = len(prob_grid[0])
    border = "+" + ("-" * W) + "+"
    lines = [border]
    for r in range(H):
        chars = []
        for c in range(W):
            v = float(prob_grid[r][c])
            if v >= 0.72:
                chars.append("#")
            elif v >= thresh:
                chars.append("*")
            elif v >= thresh * 0.65:
                chars.append(".")
            else:
                chars.append(" ")
        lines.append("|" + "".join(chars) + "|")
    lines.append(border)
    return "\n".join(lines)


def _sample_transform(split: str, rng: random.Random) -> Tuple[float, float, float, Dict[str, Tuple[str, ...]], int]:
    """Train / Val / Test OOD 변환(위치·크기·문자셋·배경 잡음)을 엄격히 분리해 샘플링한다."""
    mid = (GRID_SIZE - 1) * 0.5
    if split == "train":
        scale = rng.uniform(0.86, 1.04)
        dx = rng.uniform(-2.0, 2.0)
        dy = rng.uniform(-2.0, 2.0)
        charset = TRAIN_CHARSET
        n_clutter = rng.choice((0, 0, 1))
    elif split == "val":
        scale = rng.uniform(0.78, 1.10)
        dx = rng.uniform(-3.0, 3.0)
        dy = rng.uniform(-3.0, 3.0)
        charset = TRAIN_CHARSET if rng.random() < 0.5 else TEST_UNSEEN_CHARSET
        n_clutter = rng.randint(1, 3)
    else:
        # Strict OOD Test: 미학습 극단 크기(작거나 큼) + 구석 이동 + 100% 미학습 아스키 문자셋 B + 잡음!
        if rng.random() < 0.55:
            scale = rng.uniform(0.70, 0.79)
            max_shift = 4.2
        else:
            scale = rng.uniform(1.06, 1.15)
            max_shift = 2.4
        # 중앙 피해서 구석 방향으로 확실히 이동!
        sx = rng.choice((-1.0, 1.0)) * rng.uniform(1.8, max_shift)
        sy = rng.choice((-1.0, 1.0)) * rng.uniform(1.6, max_shift)
        dx, dy = sx, sy
        charset = TEST_UNSEEN_CHARSET
        n_clutter = rng.randint(2, 5)
    return mid + dx, mid + dy, scale, charset, n_clutter


def generate_ascii_ladder(
    n_samples: int = 2400,
    seed: int = 42,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]], List[str]]:
    """Phase 5-B Task S (ascii_ladder) Train/Val/Test OOD 분할 데이터셋 생성.

    Returns:
        (train_raw, val_raw, test_raw, classes)
    """
    rng = random.Random(seed)
    classes = list(ASCII_CLASSES)
    n_cls = len(classes)
    canon_maps = [render_canonical_occupancy(ci) for ci in range(n_cls)]

    n_train = int(n_samples * 0.70)
    n_val = int(n_samples * 0.15)
    n_test = n_samples - n_train - n_val

    subtypes = (
        "stage1_invariance",
        "stage1_d22_scope",
        "stage2_covering_novelty",
        "stage2_compression_identity",
        "stage3_masked_inpainting",
    )

    def _build_split(split: str, count: int) -> List[Dict[str, object]]:
        rows: List[Dict[str, object]] = []
        for idx in range(count):
            subtype = subtypes[idx % len(subtypes)]
            cls_idx = (idx // len(subtypes)) % n_cls
            cls_name = classes[cls_idx]

            cx, cy, scale, charset, n_clutter = _sample_transform(split, rng)

            if subtype == "stage1_invariance":
                # 1계단 불변성: 텍스트 100% 중립 -> 순수 24x24 OOD 아스키 형상으로만 분류+복원!
                roles = _render_shape_roles(cls_idx, cx=cx, cy=cy, scale=scale)
                grid = _roles_to_ascii_grid(roles, charset, rng, stroke_drop_prob=0.0, n_clutter=n_clutter)
                char_ids, ink_feats, ws_ratio = ascii_grid_to_tensors(grid)
                tokens = ["그림판", ":", "이", "모양은", "무엇", "?"]
                has_ascii = True
                scope_target = 0  # 0=그림판(Canvas)
                target_occ = canon_maps[cls_idx]

            elif subtype == "stage1_d22_scope":
                # 1계단 D22 그림판 vs 글판 이중 표상 격리:
                # 그림판 객체 != 글판 언급 객체 + 글판에 아스키 리터럴 기호 혼합!
                other_idx = (cls_idx + rng.randint(1, n_cls - 1)) % n_cls
                other_name = classes[other_idx]
                lit_sym = rng.choice(_TEXT_LITERAL_SYMBOLS)
                ask_canvas = (idx // (len(subtypes) * n_cls)) % 2 == 0
                if ask_canvas:
                    # 정답은 그림판(cls_idx), 글판에는 오답(other_name) + 리터럴 기호!
                    canvas_cls = cls_idx
                    text_cls_name = other_name
                    tokens = ["글판", ":", text_cls_name, lit_sym, "말고", "그림판", "모양은", "?"]
                    scope_target = 0
                else:
                    # 정답은 글판(cls_idx), 그림판에는 오답(other_idx)!
                    canvas_cls = other_idx
                    text_cls_name = cls_name
                    tokens = ["글판", ":", text_cls_name, lit_sym, "적힘", ".", "글판", "단어는", "?"]
                    scope_target = 1  # 1=글판(Text)
                roles = _render_shape_roles(canvas_cls, cx=cx, cy=cy, scale=scale)
                grid = _roles_to_ascii_grid(roles, charset, rng, stroke_drop_prob=0.0, n_clutter=n_clutter)
                char_ids, ink_feats, ws_ratio = ascii_grid_to_tensors(grid)
                has_ascii = True
                target_occ = canon_maps[cls_idx]

            elif subtype == "stage2_covering_novelty":
                # 2계단 커버링·ε-잔차: 20% 획 가림 + 잡음 속에서 온전한 원래 개념 인식 & 24x24 복원!
                roles = _render_shape_roles(cls_idx, cx=cx, cy=cy, scale=scale)
                grid = _roles_to_ascii_grid(
                    roles, charset, rng, stroke_drop_prob=0.22, n_clutter=max(2, n_clutter + 1)
                )
                char_ids, ink_feats, ws_ratio = ascii_grid_to_tensors(grid)
                tokens = ["그림판", ":", "가려진", "모양", "복원", "?"]
                has_ascii = True
                scope_target = 0
                target_occ = canon_maps[cls_idx]

            elif subtype == "stage3_masked_inpainting":
                # 3계단 대형 빈칸 복원(35~45% 사분면/절반 연속 블록 가림 + 미학습 기호셋!):
                # 가려진 절반의 구조를 머릿속 4D 개념 점에서 완전히 되살려 24x24 빈칸 복원!
                roles = _render_shape_roles(cls_idx, cx=cx, cy=cy, scale=scale)
                grid = _roles_to_ascii_grid(
                    roles, charset, rng, stroke_drop_prob=0.0, n_clutter=n_clutter, heavy_inpaint=True
                )
                char_ids, ink_feats, ws_ratio = ascii_grid_to_tensors(grid)
                tokens = ["그림판", ":", "빈칸", "채워", "그려", "?"]
                has_ascii = True
                scope_target = 0
                target_occ = canon_maps[cls_idx]

            else:
                # stage2_compression_identity (2->3계단 자유 그리기 & 4D 압축 동일성):
                # 그림 입력 없이 순수 한국어 단어/묘사만으로 4D 점(5비트 VQ) 압축 -> 24x24 자유 그리기!
                grid = make_empty_ascii_grid()
                char_ids, ink_feats, ws_ratio = ascii_grid_to_tensors(grid)
                phrase = rng.choice(_CLASS_WORD_PROMPTS[cls_name][split])
                tokens = ["글판", ":"] + list(phrase) + ["?"]
                has_ascii = False
                scope_target = 1
                target_occ = canon_maps[cls_idx]

            rows.append(
                {
                    "tokens": tokens,
                    "ascii_char_ids": char_ids,
                    "ascii_ink_feats": ink_feats,
                    "has_ascii": has_ascii,
                    "scope_target": scope_target,
                    "target_occupancy": target_occ,
                    "whitespace_ratio": round(ws_ratio, 4),
                    "label": cls_idx,
                    "subtype": subtype,
                    "ascii_preview": grid if idx < 16 else None,
                }
            )
        rng.shuffle(rows)
        return rows

    return (
        _build_split("train", n_train),
        _build_split("val", n_val),
        _build_split("test", n_test),
        classes,
    )
