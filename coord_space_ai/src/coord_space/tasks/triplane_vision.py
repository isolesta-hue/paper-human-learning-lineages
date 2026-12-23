"""Task V (Phase 4): 3면도 도트/ASCII 그림 ↔ 3D 물리 추론 ↔ 미래 3면도 복원 벤치마크 생성기.

기존 Task C(3D 수치 좌표 직접 입력)와 결정적 차이:
  - 모델에게 [x, y, z] 3D 수치 좌표를 단 하나도 주지 않는다!
  - 오직 정면(XY)·측면(ZY)·상면(XZ) 10x10 2D 도트 그림 3장(init_views: 3 x 7 x 10 x 10)만 입력으로 준다.
    * 채널 0: Q-블록 (질문 대상) 점유 도트
    * 채널 1: 받침/고정 장애물(support) 점유 도트
    * 채널 2: 상자/용기(container) 점유 도트
    * 채널 3: 추진체(mover) 점유 도트
    * 채널 4: 물리 성질 밀도 (+1=무거움/고정, -1=담김/가벼움)
    * 채널 5: 해당 2D 평면 가로축 광학 흐름(속도 방향 잔상, 깊이축 속도 숨김!)
    * 채널 6: 해당 2D 평면 세로축 광학 흐름(속도 방향 잔상, 깊이축 속도 숨김!)
  - 모델은 이 3면도 그림을 내부 3D ParticleState로 압축한 뒤, 물리 규칙으로 미래를 추론하여:
    1) 6개 물리 사건 결과 분류 (낙하/받침/밀림/막힘/담김/분리)
    2) 현재 3면도 도트 그림 자기복원 (init_recon: 3 x 4 x 10 x 10)
    3) 미래 3면도 도트 그림 생성 (future_views: 3 x 4 x 10 x 10)
    4) D17 가림면 시험: 상면(XZ)을 0으로 완전히 가린 입력에서 가려진 상면(XZ)까지 3D 역투영 복원!
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple

from .physics_3d import (
    OBJ_BLOCK,
    OBJ_CONTAINER,
    OBJ_MOVER,
    OBJ_SUPPORT,
    PHYSICS_CLASSES,
    generate_physics_3d,
)

VISION_GRID_SIZE: int = 10
VISION_IN_CHANNELS: int = 7
VISION_OUT_CHANNELS: int = 4  # [Q-block, support, container, mover]
BOUNDS: float = 20.0


def _splat_gaussian_2d(
    grid: List[List[float]],
    u: float,
    v: float,
    val: float,
    grid_size: int = VISION_GRID_SIZE,
    sigma: float = 0.65,
) -> None:
    """연속 좌표 (u, v) in [0, grid_size-1]을 2D 도트 격자에 부드럽게 찍는다(3x3 국소 커널)."""
    cu = int(round(u))
    cv = int(round(v))
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    for dy in (-1, 0, 1):
        ry = cv + dy
        if ry < 0 or ry >= grid_size:
            continue
        for dx in (-1, 0, 1):
            rx = cu + dx
            if rx < 0 or rx >= grid_size:
                continue
            d2 = (rx - u) ** 2 + (ry - v) ** 2
            w = math.exp(-d2 * inv_2s2)
            # 점유 채널(val>0)은 최댓값 유지, 부호 있는 채널은 가산 후 클램프
            if val >= 0.0:
                cur = grid[ry][rx]
                grid[ry][rx] = max(cur, val * w) if cur >= 0.0 else cur + val * w
            else:
                grid[ry][rx] = max(-1.0, min(1.0, grid[ry][rx] + val * w))


def _obj_type_to_ch(type_id: int) -> int:
    if type_id == OBJ_BLOCK:
        return 0
    if type_id == OBJ_SUPPORT:
        return 1
    if type_id == OBJ_CONTAINER:
        return 2
    if type_id == OBJ_MOVER:
        return 3
    return 0


def render_objects_to_triplane_grids(
    objects: Sequence[Dict[str, object]],
    include_motion: bool = True,
    grid_size: int = VISION_GRID_SIZE,
    bounds: float = BOUNDS,
) -> List[List[List[List[float]]]]:
    """물체 목록 -> 3면도 도트 격자 (3, C, G, G): [XY(정면), ZY(측면), XZ(상면)].

    격자 인덱스 규칙: grid[plane][ch][row_v][col_u]
      - plane 0 (XY 정면): col_u = x, row_v = y
      - plane 1 (ZY 측면): col_u = z, row_v = y
      - plane 2 (XZ 상면): col_u = x, row_v = z
    """
    n_ch = VISION_IN_CHANNELS if include_motion else VISION_OUT_CHANNELS
    views = [[[[0.0 for _ in range(grid_size)] for _ in range(grid_size)] for _ in range(n_ch)] for _ in range(3)]
    scale = float(grid_size - 1) / max(1e-6, bounds)

    for obj in objects:
        pos = obj["pos"]  # type: ignore[index]
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])  # type: ignore[index]
        gx = max(0.0, min(float(grid_size - 1), x * scale))
        gy = max(0.0, min(float(grid_size - 1), y * scale))
        gz = max(0.0, min(float(grid_size - 1), z * scale))

        ch = _obj_type_to_ch(int(obj["type_id"]))  # type: ignore[arg-type]
        coords_3 = [(gx, gy), (gz, gy), (gx, gz)]
        for p_idx, (u, v) in enumerate(coords_3):
            _splat_gaussian_2d(views[p_idx][ch], u, v, 1.0, grid_size=grid_size)

        if include_motion:
            is_heavy = float(obj.get("is_heavy", 0.0))  # type: ignore[arg-type]
            is_inside = float(obj.get("is_inside", 0.0))  # type: ignore[arg-type]
            prop_val = 0.9 if is_heavy > 0.5 else (-0.9 if is_inside > 0.5 else 0.15)
            vel = obj["vel"]  # type: ignore[index]
            vx = max(-1.0, min(1.0, float(vel[0]) / 4.5))  # type: ignore[index]
            vy = max(-1.0, min(1.0, float(vel[1]) / 4.5))  # type: ignore[index]
            vz = max(-1.0, min(1.0, float(vel[2]) / 4.5))  # type: ignore[index]
            vels_3 = [(vx, vy), (vz, vy), (vx, vz)]
            for p_idx, ((u, v), (vu, vv)) in enumerate(zip(coords_3, vels_3)):
                _splat_gaussian_2d(views[p_idx][4], u, v, prop_val, grid_size=grid_size)
                if abs(vu) > 1e-4:
                    _splat_gaussian_2d(views[p_idx][5], u, v, vu, grid_size=grid_size)
                if abs(vv) > 1e-4:
                    _splat_gaussian_2d(views[p_idx][6], u, v, vv, grid_size=grid_size)
    return views


def _compute_future_objects(
    objects: Sequence[Dict[str, object]],
    target_pos: Sequence[float],
    target_label: str,
) -> List[Dict[str, object]]:
    """물리 사건 결과에 따라 Q-블록·상자·추진체까지 모두 이동한 정확한 미래 3D 장면을 계산한다."""
    fut: List[Dict[str, object]] = []
    # 상자 이동 및 추진체 이동 반영
    for obj in objects:
        o = dict(obj)
        pos = list(obj["pos"])  # type: ignore[arg-type]
        vel = obj["vel"]  # type: ignore[index]
        tid = int(obj["type_id"])  # type: ignore[arg-type]
        is_q = float(obj.get("is_query", 0.0)) > 0.5  # type: ignore[arg-type]

        if is_q:
            o["pos"] = [float(target_pos[0]), float(target_pos[1]), float(target_pos[2])]
        elif tid == OBJ_CONTAINER and target_label in ("carry_inside_box", "stay_outside_box"):
            vx, vz = float(vel[0]), float(vel[2])  # type: ignore[index]
            o["pos"] = [
                max(1.0, min(19.0, float(pos[0]) + vx)),
                float(pos[1]),
                max(1.0, min(19.0, float(pos[2]) + vz)),
            ]
        elif tid == OBJ_MOVER and target_label in ("push_light_target", "blocked_by_heavy"):
            vx = float(vel[0])  # type: ignore[index]
            shift = 2.0 if target_label == "push_light_target" else 0.8
            direction = 1.0 if vx >= 0.0 else -1.0
            o["pos"] = [
                max(1.0, min(19.0, float(pos[0]) + direction * shift)),
                float(pos[1]),
                float(pos[2]),
            ]
        else:
            o["pos"] = [float(pos[0]), float(pos[1]), float(pos[2])]
        o["vel"] = [0.0, 0.0, 0.0]
        fut.append(o)
    return fut


def render_grid_views_ascii(
    views_3x4: Sequence[Sequence[Sequence[Sequence[float]]]],
    threshold: float = 0.35,
) -> str:
    """3면도 도트 격자 (3, 4, G, G)를 사람이 눈으로 검증할 수 있는 3면도 ASCII 그림으로 변환한다."""
    symbols = ("Q", "S", "C", "M")  # Q=질문블록, S=받침, C=상자, M=추진체
    G = len(views_3x4[0][0])

    def _plane_rows(plane_4gg: Sequence[Sequence[Sequence[float]]]) -> List[str]:
        rows: List[str] = []
        # 위쪽이 큰 좌표(y 또는 z)가 되도록 행을 거꾸로 출력
        for r in range(G - 1, -1, -1):
            chars = []
            for c in range(G):
                best_ch = "."
                best_v = threshold
                for ch_idx in range(min(4, len(plane_4gg))):
                    val = float(plane_4gg[ch_idx][r][c])
                    if val >= best_v:
                        best_v = val
                        best_ch = symbols[ch_idx]
                chars.append(best_ch)
            rows.append(" ".join(chars))
        return rows

    r_xy = _plane_rows(views_3x4[0])
    r_zy = _plane_rows(views_3x4[1])
    r_xz = _plane_rows(views_3x4[2])

    w = G * 2 - 1
    header = f"{'정면 (XY)':<{w}}   |   {'측면 (ZY)':<{w}}   |   {'상면 (XZ)':<{w}}"
    lines = [header, "-" * len(header)]
    for i in range(G):
        lines.append(f"{r_xy[i]}   |   {r_zy[i]}   |   {r_xz[i]}")
    return "\n".join(lines)


def generate_triplane_vision(
    n_samples: int = 2400,
    seed: int = 303,
    grid_size: int = VISION_GRID_SIZE,
) -> Tuple[List[Dict[str, object]], List[str]]:
    """Task V: 3면도 도트 그림 입력 -> 미래 3면도 도트 그림 + 사건 분류 샘플을 생성한다."""
    raw_phys, classes = generate_physics_3d(n_samples=n_samples, seed=seed)
    samples: List[Dict[str, object]] = []
    for item in raw_phys:
        objs = item["objects"]  # type: ignore[assignment]
        t_pos = item["target_pos"]  # type: ignore[assignment]
        t_lbl = str(item["target"])
        fut_objs = _compute_future_objects(objs, t_pos, t_lbl)  # type: ignore[arg-type]

        init_views = render_objects_to_triplane_grids(objs, include_motion=True, grid_size=grid_size)  # type: ignore[arg-type]
        init_target = [plane[:VISION_OUT_CHANNELS] for plane in init_views]
        future_views = render_objects_to_triplane_grids(fut_objs, include_motion=False, grid_size=grid_size)

        samples.append(
            {
                "init_views": init_views,
                "init_target": init_target,
                "future_views": future_views,
                "target": t_lbl,
                "target_pos": list(t_pos),  # type: ignore[arg-type]
                "subtype": str(item["subtype"]),
            }
        )
    rng = random.Random(seed + 17)
    rng.shuffle(samples)
    return samples, list(PHYSICS_CLASSES)
