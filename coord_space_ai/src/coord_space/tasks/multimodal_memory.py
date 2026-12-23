"""Task M (Phase 5): 체화 멀티모달 시각–언어–기억 벤치마크 (3면도 3D 시각 + 한국어 규칙 + 143b 해마 기억).

순수 텍스트 모델이나 순수 시각 모델 어느 한쪽만으로는 절대 풀 수 없도록 설계된 공정 교차 모달 과제:
  - 6개 균형 물리·응집물질 결과 클래스 (우연 = 16.7%):
      0: fall_to_floor           (받침 없는 공중 블록 낙하)
      1: solid_crystal_stack     (규칙 정렬된 고체 결정/받침 안정 구조)
      2: fluid_scatter_flow      (독립 유체 입자 분산 흐름/충돌 확산)
      3: compound_anchored_hold  (언어 화합물·자석 고정 규칙이 시각 물리를 변환!)
      4: push_momentum_shift     (추진체가 가벼운 블록을 밀어 이동)
      5: blocked_high_hardness   (고경도/무거운 고체 장벽에 막힘)
  - 24개 한국어 개체명 완전 분리 (Train 12 / Val 4 / Test 8 미학습 신조어 -> 어휘 암기 지름길 0%!)
  - 4가지 균형 하위 유형 (각 25%):
      1) vision_memory_binding : 여러 3면도 시각 관찰 중 질문된 미학습 신조어의 시각 물리를 해마에서 회상
      2) cross_modal_compound  : 3면도 시각 장면 + 한국어 상전이/화합물 규칙(일반 혼합물 vs 화합물/경도/유체 변환) 결합!
      3) scope_visual_isolation: 동일 개체의 '현실' 3면도 장면과 '동화' 3면도 장면을 D22 범위 꼬리표로 격리!
      4) multimodal_cancel_upd : 옛 시각 관찰 후 '취소'+'새 시각 장면' 또는 '수정'으로 D188/D190 멀티모달 갱신!
"""

from __future__ import annotations

import random
from typing import Dict, List, Sequence, Tuple

from .physics_3d import OBJ_BLOCK, OBJ_CONTAINER, OBJ_MOVER, OBJ_SUPPORT
from .triplane_vision import (
    VISION_GRID_SIZE,
    VISION_IN_CHANNELS,
    VISION_OUT_CHANNELS,
    render_objects_to_triplane_grids,
)

MULTIMODAL_CLASSES: List[str] = [
    "fall_to_floor",
    "solid_crystal_stack",
    "fluid_scatter_flow",
    "compound_anchored_hold",
    "push_momentum_shift",
    "blocked_high_hardness",
]
MM_SCOPES: List[str] = ["현실", "동화"]

MM_TRAIN_ENTITIES: List[str] = [
    "미루", "소라", "다미", "보리", "하늘", "토토",
    "두리", "나비", "달빛", "별이", "모래", "구름",
]
MM_VAL_ENTITIES: List[str] = ["초롱", "연두", "은하", "노을"]
MM_TEST_NOVEL_ENTITIES: List[str] = ["자두", "루나", "포도", "살구", "라임", "키위", "코코", "피치"]
MM_ALL_ENTITIES: List[str] = MM_TRAIN_ENTITIES + MM_VAL_ENTITIES + MM_TEST_NOVEL_ENTITIES

MM_CHATTER_TEMPLATES: List[List[str]] = [
    ["잡담", ":", "오늘", "바람", "이", "부드럽다", "."],
    ["잡담", ":", "창밖", "풍경", "이", "조용하다", "."],
    ["잡담", ":", "시계", "소리", "가", "일정하다", "."],
    ["잡담", ":", "가벼운", "안개", "가", "지나간다", "."],
]


def _zero_views(n_ch: int = VISION_IN_CHANNELS) -> List[List[List[List[float]]]]:
    return [
        [[[0.0 for _ in range(VISION_GRID_SIZE)] for _ in range(VISION_GRID_SIZE)] for _ in range(n_ch)]
        for _ in range(3)
    ]


def _build_visual_scene(
    rng: random.Random,
    base_outcome: str,
) -> Tuple[List[List[List[List[float]]]], List[List[List[List[float]]]], List[List[List[List[float]]]]]:
    """물리·응집물질 원형 장면을 3D 물체 목록 -> (init_views 3x7x10x10, init_target 3x4x10x10, future_views 3x4x10x10)로 렌더."""
    cx = rng.uniform(5.5, 14.5)
    cz = rng.uniform(5.5, 14.5)
    init_objs: List[Dict[str, object]] = []
    fut_objs: List[Dict[str, object]] = []

    if base_outcome == "fall_to_floor":
        # 받침 없는 공중 블록(y 높음) + 멀리 떨어진 받침 -> 바닥(y=1.2)으로 낙하!
        cy = rng.uniform(11.5, 16.5)
        sx = (cx + rng.choice([-6.0, 6.0]))
        sx = max(2.0, min(18.0, sx))
        init_objs = [
            {"type_id": OBJ_BLOCK, "pos": [cx, cy, cz], "vel": [0.0, -0.5, 0.0], "is_heavy": 0.0, "is_inside": 0.0},
            {"type_id": OBJ_SUPPORT, "pos": [sx, 3.0, cz], "vel": [0.0, 0.0, 0.0], "is_heavy": 1.0, "is_inside": 0.0},
        ]
        fut_objs = [
            {"type_id": OBJ_BLOCK, "pos": [cx, 1.5, cz], "vel": [0.0, 0.0, 0.0], "is_heavy": 0.0, "is_inside": 0.0},
            {"type_id": OBJ_SUPPORT, "pos": [sx, 3.0, cz], "vel": [0.0, 0.0, 0.0], "is_heavy": 1.0, "is_inside": 0.0},
        ]
    elif base_outcome == "solid_crystal_stack":
        # 규칙 정렬된 고체 결정 탑 (받침 위 수직 정렬된 블록 2개, 속도 0 -> 완벽 정지!)
        base_y = rng.uniform(3.0, 6.0)
        init_objs = [
            {"type_id": OBJ_SUPPORT, "pos": [cx, base_y, cz], "vel": [0.0, 0.0, 0.0], "is_heavy": 1.0, "is_inside": 0.0},
            {"type_id": OBJ_BLOCK, "pos": [cx, base_y + 2.4, cz], "vel": [0.0, 0.0, 0.0], "is_heavy": 1.0, "is_inside": 0.0},
            {"type_id": OBJ_CONTAINER, "pos": [cx, base_y + 4.8, cz], "vel": [0.0, 0.0, 0.0], "is_heavy": 1.0, "is_inside": 0.0},
        ]
        fut_objs = [dict(o) for o in init_objs]
    elif base_outcome == "fluid_scatter_flow":
        # 흩어져 사방으로 흐르는 독립 유체 입자 3개 (받침 없음, 다방향 속도 벡터!)
        vx1 = rng.choice([-3.0, 3.0])
        vz2 = rng.choice([-3.0, 3.0])
        y0 = rng.uniform(4.0, 10.0)
        init_objs = [
            {"type_id": OBJ_BLOCK, "pos": [cx, y0, cz], "vel": [vx1, 0.5, vz2 * 0.5], "is_heavy": 0.0, "is_inside": 1.0},
            {"type_id": OBJ_MOVER, "pos": [max(2.0, cx - 3.0), y0 + 1.5, min(18.0, cz + 2.5)], "vel": [-vx1 * 0.8, -0.4, vz2], "is_heavy": 0.0, "is_inside": 1.0},
            {"type_id": OBJ_MOVER, "pos": [min(18.0, cx + 3.0), max(2.0, y0 - 1.5), max(2.0, cz - 2.5)], "vel": [vx1 * 0.6, 0.6, -vz2], "is_heavy": 0.0, "is_inside": 1.0},
        ]
        fut_objs = [
            {"type_id": OBJ_BLOCK, "pos": [max(1.5, min(18.5, cx + vx1 * 1.4)), y0 + 0.8, max(1.5, min(18.5, cz + vz2))], "vel": [0.0, 0.0, 0.0], "is_heavy": 0.0, "is_inside": 1.0},
            {"type_id": OBJ_MOVER, "pos": [max(1.5, min(18.5, cx - 3.0 - vx1)), y0 + 1.0, max(1.5, min(18.5, cz + 2.5 + vz2))], "vel": [0.0, 0.0, 0.0], "is_heavy": 0.0, "is_inside": 1.0},
            {"type_id": OBJ_MOVER, "pos": [max(1.5, min(18.5, cx + 3.0 + vx1)), max(1.5, y0 - 1.0), max(1.5, min(18.5, cz - 2.5 - vz2))], "vel": [0.0, 0.0, 0.0], "is_heavy": 0.0, "is_inside": 1.0},
        ]
    elif base_outcome == "push_momentum_shift":
        # 가벼운 블록 옆에서 추진체가 빠르게 접근 -> 크게 밀려남!
        d = rng.choice([-1.0, 1.0])
        bx = max(5.0, min(15.0, cx))
        mx = max(1.5, min(18.5, bx - d * 3.2))
        y0 = rng.uniform(3.0, 7.0)
        init_objs = [
            {"type_id": OBJ_BLOCK, "pos": [bx, y0, cz], "vel": [0.0, 0.0, 0.0], "is_heavy": 0.0, "is_inside": 0.0},
            {"type_id": OBJ_MOVER, "pos": [mx, y0, cz], "vel": [d * 3.8, 0.0, 0.0], "is_heavy": 0.0, "is_inside": 0.0},
        ]
        fut_objs = [
            {"type_id": OBJ_BLOCK, "pos": [max(1.5, min(18.5, bx + d * 4.5)), y0, cz], "vel": [0.0, 0.0, 0.0], "is_heavy": 0.0, "is_inside": 0.0},
            {"type_id": OBJ_MOVER, "pos": [max(1.5, min(18.5, mx + d * 2.2)), y0, cz], "vel": [0.0, 0.0, 0.0], "is_heavy": 0.0, "is_inside": 0.0},
        ]
    elif base_outcome == "blocked_high_hardness":
        # 무거운 고경도 블록 + 뒤쪽 받침 장벽 -> 추진체가 부딪혀도 꼼짝 않음!
        d = rng.choice([-1.0, 1.0])
        bx = max(5.0, min(15.0, cx))
        mx = max(1.5, min(18.5, bx - d * 3.0))
        wx = max(1.5, min(18.5, bx + d * 2.2))
        y0 = rng.uniform(3.0, 7.0)
        init_objs = [
            {"type_id": OBJ_BLOCK, "pos": [bx, y0, cz], "vel": [0.0, 0.0, 0.0], "is_heavy": 1.0, "is_inside": 0.0},
            {"type_id": OBJ_MOVER, "pos": [mx, y0, cz], "vel": [d * 3.6, 0.0, 0.0], "is_heavy": 0.0, "is_inside": 0.0},
            {"type_id": OBJ_SUPPORT, "pos": [wx, y0, cz], "vel": [0.0, 0.0, 0.0], "is_heavy": 1.0, "is_inside": 0.0},
        ]
        fut_objs = [
            {"type_id": OBJ_BLOCK, "pos": [bx, y0, cz], "vel": [0.0, 0.0, 0.0], "is_heavy": 1.0, "is_inside": 0.0},
            {"type_id": OBJ_MOVER, "pos": [max(1.5, min(18.5, mx + d * 0.8)), y0, cz], "vel": [0.0, 0.0, 0.0], "is_heavy": 0.0, "is_inside": 0.0},
            {"type_id": OBJ_SUPPORT, "pos": [wx, y0, cz], "vel": [0.0, 0.0, 0.0], "is_heavy": 1.0, "is_inside": 0.0},
        ]
    else:
        # compound_anchored_hold (시각적 결합 화합물: 용기+블록이 중앙에 공중 결합 고정)
        cy = rng.uniform(9.5, 13.5)
        init_objs = [
            {"type_id": OBJ_BLOCK, "pos": [cx, cy, cz], "vel": [0.0, 0.0, 0.0], "is_heavy": 1.0, "is_inside": 1.0},
            {"type_id": OBJ_CONTAINER, "pos": [cx, cy, cz], "vel": [0.0, 0.0, 0.0], "is_heavy": 1.0, "is_inside": 1.0},
        ]
        fut_objs = [dict(o) for o in init_objs]

    init_v = render_objects_to_triplane_grids(init_objs, include_motion=True)
    init_t = render_objects_to_triplane_grids(init_objs, include_motion=False)
    fut_v = render_objects_to_triplane_grids(fut_objs, include_motion=False)
    return init_v, init_t, fut_v


def _make_vis_turn(
    rng: random.Random,
    scope: str,
    entity: str,
    base_outcome: str,
) -> Dict[str, object]:
    iv, it, fv = _build_visual_scene(rng, base_outcome)
    return {
        "tokens": ["시각", ":", scope, entity, "관찰", "."],
        "views": iv,
        "init_target": it,
        "future_views": fv,
        "has_vision": True,
        "modal_id": 0,
        "is_noise": False,
        "entity": entity,
        "role": "vision_obs",
        "base_outcome": base_outcome,
    }


ALL_RULE_KINDS: List[str] = ["compound_magnet", "high_hardness", "fluid_melt", "neutral_mixture"]


def _make_rule_turn(scope: str, entity: str, rule_kind: str) -> Dict[str, object]:
    if rule_kind == "compound_magnet":
        toks = ["규칙", ":", scope, entity, "는", "자석", "화합물", "고정", "이다", "."]
    elif rule_kind == "high_hardness":
        toks = ["규칙", ":", scope, entity, "는", "다이아몬드", "경도", "고체", "이다", "."]
    elif rule_kind == "fluid_melt":
        toks = ["규칙", ":", scope, entity, "는", "뜨거운", "유체", "흐름", "이다", "."]
    elif rule_kind == "neutral_mixture":
        toks = ["규칙", ":", scope, entity, "는", "일반", "혼합물", "상태", "이다", "."]
    elif rule_kind == "update_hardness":
        toks = ["수정", ":", scope, entity, "는", "이제", "다이아몬드", "경도", "고체", "이다", "."]
    elif rule_kind == "update_fluid":
        toks = ["수정", ":", scope, entity, "는", "이제", "뜨거운", "유체", "흐름", "이다", "."]
    else:
        toks = ["수정", ":", scope, entity, "는", "이제", "자석", "화합물", "고정", "이다", "."]
    return {
        "tokens": toks,
        "views": _zero_views(),
        "init_target": _zero_views(VISION_OUT_CHANNELS),
        "future_views": _zero_views(VISION_OUT_CHANNELS),
        "has_vision": False,
        "modal_id": 1,
        "is_noise": False,
        "entity": entity,
        "role": "update" if rule_kind.startswith("update_") else "fact",
    }


def _make_cancel_turn(scope: str, entity: str) -> Dict[str, object]:
    return {
        "tokens": ["취소", ":", scope, entity, "이전", "관찰", "취소", "."],
        "views": _zero_views(),
        "init_target": _zero_views(VISION_OUT_CHANNELS),
        "future_views": _zero_views(VISION_OUT_CHANNELS),
        "has_vision": False,
        "modal_id": 1,
        "is_noise": False,
        "entity": entity,
        "role": "cancel",
    }


def _make_chatter_turn(rng: random.Random) -> Dict[str, object]:
    return {
        "tokens": list(rng.choice(MM_CHATTER_TEMPLATES)),
        "views": _zero_views(),
        "init_target": _zero_views(VISION_OUT_CHANNELS),
        "future_views": _zero_views(VISION_OUT_CHANNELS),
        "has_vision": False,
        "modal_id": 1,
        "is_noise": True,
        "entity": "",
        "role": "chatter",
    }


def _make_query(scope: str, entity: str) -> List[str]:
    return ["질문", ":", scope, entity, "물리", "결과", "?"]


def _interleave_preserving_order(
    rng: random.Random,
    ordered_core: Sequence[Dict[str, object]],
    distractors: Sequence[Dict[str, object]],
) -> List[Dict[str, object]]:
    """핵심 인과 순서(ordered_core)는 100% 유지하면서 방해 턴을 모든 슬롯에 균등 배치해 위치 지름길을 차단한다."""
    n_tot = len(ordered_core) + len(distractors)
    core_slots = set(rng.sample(range(n_tot), len(ordered_core)))
    dist_list = list(distractors)
    rng.shuffle(dist_list)
    out: List[Dict[str, object]] = []
    ci = 0
    di = 0
    for idx in range(n_tot):
        if idx in core_slots:
            out.append(ordered_core[ci])
            ci += 1
        else:
            out.append(dist_list[di])
            di += 1
    return out


def _build_mm_episode(rng: random.Random, entities: Sequence[str], kind: str) -> Dict[str, object]:
    e1, e2, e3 = rng.sample(list(entities), 3)
    s1, s2 = rng.sample(MM_SCOPES, 2)
    vis_outcomes = [
        "fall_to_floor",
        "solid_crystal_stack",
        "fluid_scatter_flow",
        "push_momentum_shift",
        "blocked_high_hardness",
    ]

    if kind == "vision_memory_binding":
        # 7턴 규격(Task E 동일): 3개 개체 시각 + 타개체 대칭 방해 규칙 + 잡담 2턴 -> 해마 p_write 잡담 억제 학습!
        o1, o2, o3 = rng.sample(vis_outcomes, 3)
        t_tgt = _make_vis_turn(rng, s1, e1, o1)
        turns = [
            t_tgt,
            _make_vis_turn(rng, s1, e2, o2),
            _make_vis_turn(rng, s1, e3, o3),
            _make_rule_turn(s1, e2, rng.choice(ALL_RULE_KINDS)),
            _make_rule_turn(s2, e3, rng.choice(ALL_RULE_KINDS)),
            _make_chatter_turn(rng),
            _make_chatter_turn(rng),
        ]
        rng.shuffle(turns)
        target = o1
        q_vis = t_tgt
        q_tokens = _make_query(s1, e1)

    elif kind == "cross_modal_compound":
        # 7턴 규격: 시각 3면도 + 한국어 상전이/화합물 규칙 + 타개체 대칭 방해 + 잡담 2턴!
        o_base = rng.choice(["fall_to_floor", "solid_crystal_stack", "push_momentum_shift"])
        rule_k = rng.choice(ALL_RULE_KINDS)
        dist_rule = rng.choice([r for r in ALL_RULE_KINDS if r != rule_k])
        t_vis = _make_vis_turn(rng, s1, e1, o_base)
        t_rule = _make_rule_turn(s1, e1, rule_k)
        # 화합물/상전이 물리 규칙 적용:
        if rule_k == "compound_magnet":
            target = "compound_anchored_hold"
        elif rule_k == "high_hardness" and o_base == "push_momentum_shift":
            target = "blocked_high_hardness"
        elif rule_k == "high_hardness":
            target = "solid_crystal_stack"
        elif rule_k == "fluid_melt":
            target = "fluid_scatter_flow"
        else:
            # 일반 혼합물: 시각 3면도 원래 물리가 그대로 유지됨! (텍스트만 보면 알 수 없음!)
            target = o_base
        o_d2, o_d3 = rng.sample(vis_outcomes, 2)
        turns = [
            t_vis,
            t_rule,
            _make_vis_turn(rng, s1, e2, o_d2),
            _make_rule_turn(s1, e2, dist_rule),
            _make_vis_turn(rng, s2, e3, o_d3),
            _make_chatter_turn(rng),
            _make_chatter_turn(rng),
        ]
        rng.shuffle(turns)
        q_vis = t_vis
        q_tokens = _make_query(s1, e1)

    elif kind == "scope_visual_isolation":
        # 7턴 규격: D22 현실/동화 양면 시각 격리 + 대칭 방해 규칙 + 잡담 2턴!
        o_r, o_s = rng.sample(vis_outcomes, 2)
        t_r = _make_vis_turn(rng, s1, e1, o_r)
        t_s = _make_vis_turn(rng, s2, e1, o_s)
        o_d2 = rng.choice(vis_outcomes)
        turns = [
            t_r,
            t_s,
            _make_vis_turn(rng, s1, e2, o_d2),
            _make_rule_turn(s1, e3, rng.choice(ALL_RULE_KINDS)),
            _make_rule_turn(s2, e2, rng.choice(ALL_RULE_KINDS)),
            _make_chatter_turn(rng),
            _make_chatter_turn(rng),
        ]
        rng.shuffle(turns)
        ask_s1 = rng.choice([True, False])
        q_tokens = _make_query(s1 if ask_s1 else s2, e1)
        target = o_r if ask_s1 else o_s
        q_vis = t_r if ask_s1 else t_s

    else:
        # 7턴 규격: multimodal_cancel_update (인과 순서 100% 유지 + 방해·잡담 2턴 전 슬롯 균등 삽입!)
        o_old, o_new = rng.sample(vis_outcomes, 2)
        o_d2 = rng.choice(vis_outcomes)
        use_update_rule = rng.random() < 0.35
        t_old = _make_vis_turn(rng, s1, e1, o_old)
        if use_update_rule:
            upd_k, target = rng.choice([
                ("update_compound", "compound_anchored_hold"),
                ("update_hardness", "blocked_high_hardness"),
                ("update_fluid", "fluid_scatter_flow"),
            ])
            dist_upd = rng.choice([u for u in ("update_compound", "update_hardness", "update_fluid") if u != upd_k])
            core_seq = [t_old, _make_rule_turn(s1, e1, upd_k)]
            dists = [
                _make_vis_turn(rng, s1, e2, o_d2),
                _make_rule_turn(s1, e2, rng.choice(ALL_RULE_KINDS)),
                _make_rule_turn(s2, e3, dist_upd),
                _make_chatter_turn(rng),
                _make_chatter_turn(rng),
            ]
            turns = _interleave_preserving_order(rng, core_seq, dists)
            q_vis = t_old
        else:
            t_new = _make_vis_turn(rng, s1, e1, o_new)
            core_seq = [t_old, _make_cancel_turn(s1, e1), t_new]
            dists = [
                _make_vis_turn(rng, s1, e2, o_d2),
                _make_rule_turn(s2, e3, rng.choice(("update_compound", "update_hardness", "update_fluid"))),
                _make_chatter_turn(rng),
                _make_chatter_turn(rng),
            ]
            turns = _interleave_preserving_order(rng, core_seq, dists)
            target = o_new
            q_vis = t_new
        q_tokens = _make_query(s1, e1)

    return {
        "support_turns": turns,
        "query_tokens": q_tokens,
        "query_init_views": q_vis["views"],
        "query_init_target": q_vis["init_target"],
        "query_future_views": q_vis["future_views"],
        "target": target,
        "subtype": kind,
    }


def generate_multimodal_memory(
    n_samples: int = 1200,
    seed: int = 202606,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]], List[str]]:
    """Train(12개체) / Val(4개체) / Test(8 미학습 신조어) 완전 분리 멀티모달 데이터셋 생성."""
    rng = random.Random(seed)
    kinds = [
        "vision_memory_binding",
        "cross_modal_compound",
        "scope_visual_isolation",
        "multimodal_cancel_update",
    ]
    n_train = int(n_samples * 0.70)
    n_val = int(n_samples * 0.15)
    n_test = max(24, n_samples - n_train - n_val)

    def _gen(cnt: int, pool: Sequence[str]) -> List[Dict[str, object]]:
        items = [_build_mm_episode(rng, pool, kinds[i % len(kinds)]) for i in range(cnt)]
        rng.shuffle(items)
        return items

    tr = _gen(n_train, MM_TRAIN_ENTITIES)
    va = _gen(n_val, MM_VAL_ENTITIES)
    te = _gen(n_test, MM_TEST_NOVEL_ENTITIES)
    return tr, va, te, list(MULTIMODAL_CLASSES)


def generate_multimodal_stream_trials(
    n_trials: int = 8,
    n_noise_turns: int = 16,
    seed: int = 202660,
) -> List[Dict[str, object]]:
    """0-역전파 온라인 멀티모달 장거리 스트림 (미학습 신조어 8개체 전용, 시각+언어+취소+잡담 36턴 -> 24슬롯!)."""
    cls_to_id = {c: i for i, c in enumerate(MULTIMODAL_CLASSES)}
    vis_outcomes = [
        "fall_to_floor",
        "solid_crystal_stack",
        "fluid_scatter_flow",
        "push_momentum_shift",
        "blocked_high_hardness",
    ]
    trials: List[Dict[str, object]] = []
    for t_idx in range(n_trials):
        rng = random.Random(seed + t_idx * 107)
        ents = list(MM_TEST_NOVEL_ENTITIES)
        rng.shuffle(ents)
        g_vis = ents[0:3]     # 순수 시각 원샷 바인딩 (3개체)
        g_scope = ents[3:5]   # D22 현실/동화 양면 시각 격리 (2개체 -> 4문항)
        g_upd = ents[5:8]     # D188/D190 시각 취소+교체 (3개체)

        p1: List[Dict[str, object]] = []
        p2: List[Dict[str, object]] = []
        p3: List[Dict[str, object]] = []
        queries: List[Dict[str, object]] = []

        for e in g_vis:
            o = rng.choice(vis_outcomes)
            p1.append(_make_vis_turn(rng, "현실", e, o))
            queries.append({"tokens": _make_query("현실", e), "label": cls_to_id[o], "category": "vision_binding"})

        for e in g_scope:
            o_r, o_s = rng.sample(vis_outcomes, 2)
            p1.append(_make_vis_turn(rng, "현실", e, o_r))
            p2.append(_make_vis_turn(rng, "동화", e, o_s))
            queries.append({"tokens": _make_query("현실", e), "label": cls_to_id[o_r], "category": "scope_visual"})
            queries.append({"tokens": _make_query("동화", e), "label": cls_to_id[o_s], "category": "scope_visual"})

        for e in g_upd:
            o_old, o_new = rng.sample(vis_outcomes, 2)
            p1.append(_make_vis_turn(rng, "현실", e, o_old))
            p2.append(_make_cancel_turn("현실", e))
            p3.append(_make_vis_turn(rng, "현실", e, o_new))
            queries.append({"tokens": _make_query("현실", e), "label": cls_to_id[o_new], "category": "multimodal_update"})

        # 잡담 16턴을 3단계 전체에 골고루 섞음
        for i in range(n_noise_turns):
            ch = _make_chatter_turn(rng)
            if i % 3 == 0:
                p1.append(ch)
            elif i % 3 == 1:
                p2.append(ch)
            else:
                p3.append(ch)

        rng.shuffle(p1)
        rng.shuffle(p2)
        rng.shuffle(p3)
        stream = p1 + p2 + p3
        rng.shuffle(queries)
        trials.append({
            "trial_id": t_idx,
            "stream": stream,
            "queries": queries,
            "n_turns": len(stream),
            "n_noise_turns": n_noise_turns,
        })
    return trials
