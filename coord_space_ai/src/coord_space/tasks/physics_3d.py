"""Task C: 20x20x20 3D 물리 현상 예측 벤치마크 생성기.

모든 장면에 4종 물체(블록·받침·상자·추진체)를 공통 배치하여
물체 유형 빈도만으로는 어떤 시나리오인지 알 수 없게 만들고,
오직 3D 좌표·속도·질량·담김 관계의 상호작용으로만 6개 물리 결과를 예측하도록 구성한다.
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

OBJ_PAD = 0
OBJ_BLOCK = 1
OBJ_SUPPORT = 2
OBJ_CONTAINER = 3
OBJ_MOVER = 4
NUM_OBJ_TYPES = 5

PHYSICS_CLASSES = [
    "fall_to_floor",      # 0: 받침 없이 바닥(y=1)까지 낙하
    "land_on_support",    # 1: 아래 받침 물체 위에서 멈춤
    "push_light_target",  # 2: 가벼운 장애물을 밀고 이동
    "blocked_by_heavy",   # 3: 무거운 장애물에 막혀 멈춤
    "carry_inside_box",   # 4: 상자 안에 담겨 상자와 함께 이동 (대상 영속성)
    "stay_outside_box",   # 5: 상자 바깥에 있어 제자리에 남음
]


def _far_idle_pos(rng: random.Random, avoid_x: float, avoid_z: float, y: float = 1.0) -> List[float]:
    """주 상호작용 영역과 간섭하지 않는 원거리 배경 좌표."""
    x = 2.0 if avoid_x > 10.0 else 18.0
    z = 2.0 if avoid_z > 10.0 else 18.0
    return [
        max(1.5, min(18.5, x + rng.uniform(-1.0, 1.0))),
        y,
        max(1.5, min(18.5, z + rng.uniform(-1.0, 1.0))),
    ]


def _make_gravity_support(rng: random.Random) -> Dict[str, object]:
    has_support = rng.choice([True, False])
    qx = rng.uniform(4.0, 16.0)
    qz = rng.uniform(4.0, 16.0)
    qy = rng.uniform(11.0, 18.0)

    support_y = rng.uniform(3.0, 8.0)
    if has_support:
        sx = qx + rng.uniform(-0.4, 0.4)
        sz = qz + rng.uniform(-0.4, 0.4)
        final_pos = [qx, support_y + 1.5, qz]
        label = "land_on_support"
    else:
        dx = rng.choice([-1.0, 1.0]) * rng.uniform(3.8, 6.5)
        sx = max(2.0, min(18.0, qx + dx))
        sz = max(2.0, min(18.0, qz + rng.uniform(-2.5, 2.5)))
        final_pos = [qx, 1.0, qz]
        label = "fall_to_floor"

    objects = [
        {
            "type_id": OBJ_BLOCK,
            "pos": [qx, qy, qz],
            "vel": [0.0, -1.5, 0.0],
            "mass": 1.0,
            "is_heavy": 0.0,
            "is_inside": 0.0,
            "is_query": 1.0,
        },
        {
            "type_id": OBJ_SUPPORT,
            "pos": [sx, support_y, sz],
            "vel": [0.0, 0.0, 0.0],
            "mass": 2.0,
            "is_heavy": 1.0,
            "is_inside": 0.0,
            "is_query": 0.0,
        },
        {
            "type_id": OBJ_CONTAINER,
            "pos": _far_idle_pos(rng, qx, qz, y=1.0),
            "vel": [0.0, 0.0, 0.0],
            "mass": 1.5,
            "is_heavy": 0.0,
            "is_inside": 0.0,
            "is_query": 0.0,
        },
        {
            "type_id": OBJ_MOVER,
            "pos": _far_idle_pos(rng, 20.0 - qx, qz, y=1.0),
            "vel": [0.0, 0.0, 0.0],
            "mass": 1.2,
            "is_heavy": 0.0,
            "is_inside": 0.0,
            "is_query": 0.0,
        },
    ]
    rng.shuffle(objects)
    return {
        "objects": objects,
        "target": label,
        "target_pos": final_pos,
        "subtype": "gravity_support",
    }


def _make_collision_push(rng: random.Random) -> Dict[str, object]:
    heavy_obstacle = rng.choice([True, False])
    direction = rng.choice([-1.0, 1.0])
    y = rng.uniform(2.0, 10.0)
    z = rng.uniform(4.0, 16.0)
    mx = rng.uniform(6.0, 14.0)
    ox = mx + direction * 2.4

    if heavy_obstacle:
        final_pos = [ox, y, z]
        label = "blocked_by_heavy"
        obs_mass = 2.2
    else:
        final_pos = [max(1.0, min(19.0, ox + direction * 3.5)), y, z]
        label = "push_light_target"
        obs_mass = 0.4

    objects = [
        {
            "type_id": OBJ_MOVER,
            "pos": [mx, y, z],
            "vel": [direction * 2.2, 0.0, 0.0],
            "mass": 1.2,
            "is_heavy": 0.0,
            "is_inside": 0.0,
            "is_query": 0.0,
        },
        {
            "type_id": OBJ_BLOCK,
            "pos": [ox, y, z],
            "vel": [0.0, 0.0, 0.0],
            "mass": obs_mass,
            "is_heavy": 1.0 if heavy_obstacle else 0.0,
            "is_inside": 0.0,
            "is_query": 1.0,
        },
        {
            "type_id": OBJ_SUPPORT,
            "pos": _far_idle_pos(rng, ox, z, y=1.0),
            "vel": [0.0, 0.0, 0.0],
            "mass": 2.0,
            "is_heavy": 1.0,
            "is_inside": 0.0,
            "is_query": 0.0,
        },
        {
            "type_id": OBJ_CONTAINER,
            "pos": _far_idle_pos(rng, 20.0 - ox, z, y=1.0),
            "vel": [0.0, 0.0, 0.0],
            "mass": 1.5,
            "is_heavy": 0.0,
            "is_inside": 0.0,
            "is_query": 0.0,
        },
    ]
    rng.shuffle(objects)
    return {
        "objects": objects,
        "target": label,
        "target_pos": final_pos,
        "subtype": "collision_push",
    }


def _make_containment_move(rng: random.Random) -> Dict[str, object]:
    is_inside = rng.choice([True, False])
    bx = rng.uniform(5.0, 14.0)
    by = rng.uniform(2.0, 10.0)
    bz = rng.uniform(5.0, 14.0)

    vx = rng.choice([-1.0, 1.0]) * rng.uniform(2.5, 4.5)
    vz = rng.choice([-1.0, 1.0]) * rng.uniform(2.5, 4.5)
    box_final = [max(1.0, min(19.0, bx + vx)), by, max(1.0, min(19.0, bz + vz))]

    if is_inside:
        qx, qy, qz = bx, by, bz
        final_pos = list(box_final)
        label = "carry_inside_box"
    else:
        qx = max(1.0, min(19.0, bx + rng.choice([-1.0, 1.0]) * rng.uniform(3.2, 5.2)))
        qy = by
        qz = max(1.0, min(19.0, bz + rng.uniform(-2.0, 2.0)))
        final_pos = [qx, qy, qz]
        label = "stay_outside_box"

    objects = [
        {
            "type_id": OBJ_CONTAINER,
            "pos": [bx, by, bz],
            "vel": [vx, 0.0, vz],
            "mass": 1.5,
            "is_heavy": 0.0,
            "is_inside": 0.0,
            "is_query": 0.0,
        },
        {
            "type_id": OBJ_BLOCK,
            "pos": [qx, qy, qz],
            "vel": [0.0, 0.0, 0.0],
            "mass": 0.6,
            "is_heavy": 0.0,
            "is_inside": 1.0 if is_inside else 0.0,
            "is_query": 1.0,
        },
        {
            "type_id": OBJ_SUPPORT,
            "pos": _far_idle_pos(rng, bx, bz, y=1.0),
            "vel": [0.0, 0.0, 0.0],
            "mass": 2.0,
            "is_heavy": 1.0,
            "is_inside": 0.0,
            "is_query": 0.0,
        },
        {
            "type_id": OBJ_MOVER,
            "pos": _far_idle_pos(rng, 20.0 - bx, bz, y=1.0),
            "vel": [0.0, 0.0, 0.0],
            "mass": 1.2,
            "is_heavy": 0.0,
            "is_inside": 0.0,
            "is_query": 0.0,
        },
    ]
    rng.shuffle(objects)
    return {
        "objects": objects,
        "target": label,
        "target_pos": final_pos,
        "subtype": "containment_move",
    }


def generate_physics_3d(
    n_samples: int = 2400,
    seed: int = 202,
) -> Tuple[List[Dict[str, object]], List[str]]:
    """Task C 3D 물리 현상 예측 샘플과 결과 클래스 목록을 생성한다."""
    rng = random.Random(seed)
    builders = [_make_gravity_support, _make_collision_push, _make_containment_move]
    samples: List[Dict[str, object]] = []
    for idx in range(n_samples):
        fn = builders[idx % len(builders)]
        samples.append(fn(rng))
    rng.shuffle(samples)
    return samples, list(PHYSICS_CLASSES)
