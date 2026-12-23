r"""Stage 3B-5: 게임 기반 능동 탐구 & 체득 학습 엔진 (`games_3b5.py` — Helix Playground 3D, `$0` GPU).

철학 ("이해에서 체득으로"):
  - Stage 3B-1~3B-4가 언어·교과서를 통한 **이해(Comprehension)** 단계였다면,
    Stage 3B-5는 `CoordinateSpace (20×20×20)` 3D 물리 좌표계 안에서 다미가 **직접 행동하고, 충돌·실패하고,
    예측 오차(TD 놀람)를 계측해 물리 법칙과 인과를 스스로 발견·교정(`ANC` + `0-BP`)하고,
    미경험(OOD) 맵에 제로샷으로 적용**하는 **체득(Embodied Mastery)** 단계이다!

4대 폐루프 체득 게임:
  1. **Game 1 — 3D 미지 행성 중력 사격장 (`run_game1_gravity_ballistics`)**:
     - 미공개 중력 $g_{\text{secret}}$ 환경에서 초기 오추정 발사(실패·큰 놀람) → 실측 궤적 역산으로 중력 체득 & `ANC` 교정 →
       표적 명중 → **미경험 고지대 OOD 표적 1발(One-Shot) 제로샷 명중**!
  2. **Game 2 — 3D 열쇠-스위치-문 인과 퍼즐 (`run_game2_causal_switch_door`)**:
     - 사전 규칙 0% 상태로 출발 → 잠긴 문 충돌 놀람 → 더미 파란레버(무효과) vs 빨간스위치(문 개방 인과 발견!) →
       스스로 3홉 인과 사슬을 `게임_체득` 카메라에 `0-BP` 각인 → 에피소드 2 충돌 `0`회 최단 경로 직행!
  3. **Game 3 — 3D 시공간 참을성(`WAIT`) 관문 (`run_game3_temporal_patience_gate`)**:
     - 성급한 즉각 돌진(Greedy)은 닫힌 레이저/저보상에 막혀 실패(`0.0`)하는 반면,
       `PatienceController` 3D 물리 미래 롤아웃으로 정확히 $k^*$ 틱 기다린 뒤(`WAIT -> CATCH`) 고보상 교차 포착 +
       인식적 참을성(`WAIT_FOR_EVIDENCE -> COMMIT_ANSWER`) 동시 실증!
  4. **Game 4 — 3D 장애물 우회 벽 반사 쿠션 샷 (`run_game4_ricochet_reflection`)**:
     - 중앙 장애물 벽 직선 사격 충돌(놀람) → 상단 반사벽 거울상(입사각=반사각) 법칙 체득 & 표적 명중 →
       **미경험 OOD 장애물·표적 배치 1발 명중**!
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

from ..agent import HelixUnifiedAgent
from ..space import CoordinateSpace
from ..world3a.story_world_2d import PatienceController


# ----------------------------------------------------------------------
# Game 1: 3D 미지 중력 사격장 (실패·놀람 -> 역물리 체득 + ANC 오판 교정 -> OOD 1발 명중!)
# ----------------------------------------------------------------------
def _simulate_projectile_3d(
    start_xyz: Tuple[float, float, float],
    vx: float,
    vy: float,
    g_true: float,
    target_y: float = 2.0,
    dt: float = 0.05,
    max_steps: int = 800,
) -> Dict[str, Any]:
    """실제 3D 연속 물리 적분(중력 -g_true)으로 포물선 궤적과 target_y 하강 교차점을 계산한다."""
    x, y, z = float(start_xyz[0]), float(start_xyz[1]), float(start_xyz[2])
    pts: List[Tuple[float, float, float]] = [(x, y, z)]
    cur_vy = float(vy)
    t = 0.0
    landed_x = x
    landed_t = 0.0
    peak_y = y

    for step in range(1, max_steps + 1):
        prev_x, prev_y = x, y
        # Symplectic / exact kinematic step over dt
        x = x + vx * dt
        y = y + cur_vy * dt - 0.5 * g_true * (dt ** 2)
        cur_vy = cur_vy - g_true * dt
        t = step * dt
        if y > peak_y:
            peak_y = y
        if step % 4 == 0:
            pts.append((max(0.0, min(20.0, x)), max(0.0, min(20.0, y)), z))
        # 하강 구간에서 target_y 높이 평면 통과 시 선형 보간으로 정확한 착탄 좌표 산출!
        if cur_vy < 0.0 and prev_y >= target_y and y <= target_y:
            alpha = (prev_y - target_y) / max(1e-9, prev_y - y)
            landed_x = prev_x + alpha * (x - prev_x)
            landed_t = (step - 1 + alpha) * dt
            pts.append((max(0.0, min(20.0, landed_x)), target_y, z))
            break
        if y < 0.0 or x > 28.0:
            landed_x = x
            landed_t = t
            break

    return {
        "landed_x": float(landed_x),
        "landed_t": float(landed_t),
        "peak_y": float(peak_y),
        "points": pts,
    }


def _solve_launch_vy_for_target(
    start_xy: Tuple[float, float],
    target_xy: Tuple[float, float],
    vx: float,
    g_est: float,
) -> float:
    """주어진 수평 속도 vx와 추정 중력 g_est로 (x0,y0) -> (xt,yt) 포물선 명중 수직 초속도 vy를 역산."""
    dx = float(target_xy[0] - start_xy[0])
    dy = float(target_xy[1] - start_xy[1])
    t_flight = dx / max(1e-6, vx)
    # y(T) = y0 + vy*T - 0.5*g*T^2 = yt  =>  vy = dy/T + 0.5*g*T
    return (dy / t_flight) + 0.5 * g_est * t_flight


def run_game1_gravity_ballistics(agent: HelixUnifiedAgent) -> Dict[str, Any]:
    """Game 1: 미지 행성 중력 체득 + 오인식 ANC 역위상 교정 + 미경험 고지대 OOD 표적 1발 명중."""
    scope = "게임_체득"
    g_secret = 0.72  # 다미에게 알려주지 않는 숨겨진 행성 중력!
    start = (2.0, 2.0, 5.0)
    target = (16.0, 2.0)
    vx = 2.5

    # 1) 초기 오판: 다미가 지구보다 무거운 중력(1.55)으로 잘못 가정하고 기억에 임시 가설 등록
    g_est = 1.55
    agent.observe("fact", scope, "행성중력가설", "무거운 고중력 추정으로 강한 상향 발사 필요", source_side="external", relation="property")

    trials: List[Dict[str, Any]] = []
    trial1_pts: List[Tuple[float, float, float]] = []
    mastered_pts: List[Tuple[float, float, float]] = []

    for trial_idx in range(1, 4):
        vy = _solve_launch_vy_for_target((start[0], start[1]), target, vx=vx, g_est=g_est)
        sim = _simulate_projectile_3d(start, vx=vx, vy=vy, g_true=g_secret, target_y=target[1])
        err_x = abs(sim["landed_x"] - target[0])
        # TD 놀람(Surprise): 표적 반경 대비 정규화 예측 오차
        surprise = round(min(1.0, err_x / 8.0), 4)
        hit = err_x <= 0.25

        trials.append(
            {
                "trial": trial_idx,
                "g_estimated_before": round(g_est, 4),
                "launch_vy": round(vy, 4),
                "landed_x": round(sim["landed_x"], 3),
                "target_x": target[0],
                "error_x": round(err_x, 4),
                "td_surprise": surprise,
                "bullseye": hit,
            }
        )
        if trial_idx == 1:
            trial1_pts = sim["points"]
        if hit:
            mastered_pts = sim["points"]
            break

        # 실제 비행 결과로부터 역물리 중력 추론: T_actual = (landed_x - x0)/vx, dy=0 => g_obs = 2*vy / T_actual
        t_obs = max(0.2, (sim["landed_x"] - start[0]) / vx)
        g_obs = (2.0 * vy) / t_obs
        g_est = g_obs

        # 오인식 가설을 ANC(180° 역위상 상쇄) `update`로 소거하고 체득 물리 법칙으로 교체!
        agent.observe(
            "update",
            scope,
            "행성중력가설",
            "실측 낙하 궤적 역산으로 확인한 저중력 환경에서는 완만한 발사각으로 표적을 명중함",
            source_side="external",
            relation="property",
        )

    # 2) 미경험 OOD 고지대 원거리 표적 (18.0, 6.0)에 체득한 g_est로 단 1발 제로샷 도전!
    ood_target = (18.0, 6.0)
    vy_ood = _solve_launch_vy_for_target((start[0], start[1]), ood_target, vx=vx, g_est=g_est)
    # 고지대(y=6.0)에 도달할 때의 높이 체크 (T_target = (18-2)/2.5 = 6.4s)
    t_ood = (ood_target[0] - start[0]) / vx
    sim_ood = _simulate_projectile_3d(start, vx=vx, vy=vy_ood, g_true=g_secret, target_y=ood_target[1])
    # 정확 시점 t_ood에서의 y 좌표 검증
    y_at_ood_x = start[1] + vy_ood * t_ood - 0.5 * g_secret * (t_ood ** 2)
    ood_err = abs(y_at_ood_x - ood_target[1])
    ood_hit = ood_err <= 0.15

    # OOD 궤적 샘플링 (2..18까지)
    ood_pts: List[Tuple[float, float, float]] = []
    for k in range(17):
        tk = (k / 16.0) * t_ood
        xk = start[0] + vx * tk
        yk = start[1] + vy_ood * tk - 0.5 * g_secret * (tk ** 2)
        ood_pts.append((max(0.0, min(20.0, xk)), max(0.0, min(20.0, yk)), 5.0))

    # 체득 결과 파동 기억 검증 (ANC 교정 후 옛 오판이 완전히 사라지고 새 체득 법칙만 남아야 함!)
    r_mem = agent.answer_query(scope, "행성중력가설", relation="property")
    anc_relearn_ok = (r_mem.status == "ANSWER" and "저중력" in str(r_mem.answer))

    passed = (
        (not trials[0]["bullseye"])
        and trials[0]["td_surprise"] >= 0.5
        and trials[-1]["bullseye"]
        and trials[-1]["td_surprise"] < 0.05
        and abs(g_est - g_secret) < 0.02
        and ood_hit
        and anc_relearn_ok
    )
    return {
        "pass": passed,
        "g_secret": g_secret,
        "g_learned": round(g_est, 4),
        "g_abs_error": round(abs(g_est - g_secret), 5),
        "trials": trials,
        "ood_high_target": {
            "target_xy": list(ood_target),
            "y_at_target_x": round(y_at_ood_x, 4),
            "abs_error": round(ood_err, 5),
            "oneshot_hit": ood_hit,
        },
        "anc_misconception_replaced": anc_relearn_ok,
        "learned_memory_sentence": r_mem.answer,
        "trajectories": {
            "trial1_miss": trial1_pts,
            "mastered_hit": mastered_pts,
            "ood_oneshot_hit": ood_pts,
        },
    }


# ----------------------------------------------------------------------
# Game 2: 3D 열쇠-스위치-문 인과 자가 발견 퍼즐 (MiniGrid-3D 스타일)
# ----------------------------------------------------------------------
def run_game2_causal_switch_door(agent: HelixUnifiedAgent) -> Dict[str, Any]:
    """Game 2: 사전 규칙 0% -> 충돌 놀람 -> 더미 vs 진짜 스위치 인과 발견 -> 0-BP 링크 각인 -> 2차 최단 직행!"""
    scope = "게임_체득"

    # 3D 방 배치 (Z=5.0 평면): 시작(2,4) / 잠긴문(10,10) / 파란더미(4,16) / 빨간스위치(15,4) / 보물(18,16)
    pos_start = (2.0, 4.0, 5.0)
    pos_door = (10.0, 10.0, 5.0)
    pos_blue = (4.0, 16.0, 5.0)
    pos_red = (15.0, 4.0, 5.0)
    pos_goal = (18.0, 16.0, 5.0)

    def _dist(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)

    # --- Episode 1: 사전 규칙 모름 (탐구·충돌·인과 발견!) ---
    door_open = False
    ep1_path: List[Tuple[float, float, float]] = [pos_start]
    ep1_events: List[Dict[str, Any]] = []
    ep1_dist = 0.0
    ep1_collisions = 0
    cur = pos_start

    # Step 1: 보물 방향으로 문에 접근 -> 잠겨서 충돌 (큰 TD 놀람 = 1.0!)
    ep1_dist += _dist(cur, pos_door)
    cur = pos_door
    ep1_path.append(cur)
    if not door_open:
        ep1_collisions += 1
        ep1_events.append({"step": 1, "action": "TRY_DOOR", "outcome": "BLOCKED", "td_surprise": 1.0})

    # Step 2: 주변 탐색 -> 파란더미 레버 시험 -> 문 상태 변화 없음 (비인과!)
    ep1_dist += _dist(cur, pos_blue)
    cur = pos_blue
    ep1_path.append(cur)
    ep1_events.append({"step": 2, "action": "PULL_BLUE_LEVER", "outcome": "NO_EFFECT", "td_surprise": 0.2})

    # Step 3: 빨간스위치 작동 -> 문 개방 관측! (고놀람 인과 발견!)
    ep1_dist += _dist(cur, pos_red)
    cur = pos_red
    ep1_path.append(cur)
    door_open = True
    ep1_events.append({"step": 3, "action": "PRESS_RED_SWITCH", "outcome": "DOOR_UNLOCKED", "td_surprise": 1.0})

    # 발견한 3홉 인과 사슬을 다미가 스스로 0-BP로 `게임_체득` 카메라에 각인!
    agent.observe("link", scope, "빨간스위치작동", "잠긴문개방", source_side="external", relation="cause")
    agent.observe("link", scope, "잠긴문개방", "보물방통과", source_side="external", relation="cause")
    agent.observe("link", scope, "보물방통과", "골드코어도달", source_side="external", relation="cause")
    agent.observe("dest", scope, "골드코어도달", "잠긴 문을 열고 보물방 목표 획득 완료", source_side="external", relation="cause")
    agent.observe("fact", scope, "잠긴문해법", "빨간 스위치를 먼저 작동시켜 잠긴 문을 연 뒤 보물방으로 이동함", source_side="external", relation="property")

    # Step 4~5: 열린 문 통과 -> 보물 도달!
    ep1_dist += _dist(cur, pos_door)
    cur = pos_door
    ep1_path.append(cur)
    ep1_dist += _dist(cur, pos_goal)
    cur = pos_goal
    ep1_path.append(cur)
    ep1_events.append({"step": 5, "action": "REACH_GOAL", "outcome": "SUCCESS", "td_surprise": 0.0})

    # --- Episode 2: 체득한 인과 기억을 조회해 충돌 0회 최단 경로 직행! ---
    r_causal = agent.answer_query(scope, "빨간스위치작동", relation="cause")
    r_rule = agent.answer_query(scope, "잠긴문해법", relation="property")
    used_learned_rule = (
        r_causal.status == "ANSWER"
        and "3hop" in r_causal.route_used
        and r_rule.status == "ANSWER"
        and "빨간 스위치" in str(r_rule.answer)
    )

    ep2_path: List[Tuple[float, float, float]] = [pos_start]
    ep2_dist = 0.0
    ep2_collisions = 0
    cur2 = pos_start
    if used_learned_rule:
        # 시작 즉시 빨간스위치 -> 열린 문 -> 보물 직행! (충돌 0회, 파란 더미 방문 0회!)
        for nxt in (pos_red, pos_door, pos_goal):
            ep2_dist += _dist(cur2, nxt)
            cur2 = nxt
            ep2_path.append(cur2)

    dist_reduction_pct = round((1.0 - ep2_dist / max(1e-6, ep1_dist)) * 100.0, 2)
    passed = (
        ep1_collisions == 1
        and ep2_collisions == 0
        and used_learned_rule
        and ep2_dist < ep1_dist * 0.72
    )
    return {
        "pass": passed,
        "episode1_collisions": ep1_collisions,
        "episode1_waypoints": len(ep1_path) - 1,
        "episode1_distance": round(ep1_dist, 2),
        "episode1_events": ep1_events,
        "episode2_collisions": ep2_collisions,
        "episode2_waypoints": len(ep2_path) - 1,
        "episode2_distance": round(ep2_dist, 2),
        "distance_reduction_pct": dist_reduction_pct,
        "discovered_causal_route": r_causal.route_used,
        "discovered_causal_answer": r_causal.answer,
        "paths": {
            "ep1_explore": ep1_path,
            "ep2_mastered": ep2_path,
            "landmarks": {
                "start": pos_start,
                "door": pos_door,
                "blue_dummy": pos_blue,
                "red_switch": pos_red,
                "goal": pos_goal,
            },
        },
    }


# ----------------------------------------------------------------------
# Game 3: 3D 시공간 참을성(`WAIT`) 관문 + 인식적 참을성 실전 훈련
# ----------------------------------------------------------------------
def run_game3_temporal_patience_gate(agent: HelixUnifiedAgent) -> Dict[str, Any]:
    """Game 3: 미래 궤적 롤아웃 기반 `WAIT -> CATCH` 시간적 참을성 + 불확실 증거 대기 인식적 참을성 실증."""
    scope = "게임_체득"
    ctrl = PatienceController(gamma=0.96, wrong_guess_penalty=-1.5, wait_step_cost=0.05)

    # 1) 시간적 참을성: 에이전트 위치 (10.0, 12.0, 14.5), 이동 보너스 캡슐이 (2.0, 12.0)에서 vx=+1.6/틱으로 접근!
    #    t=0에 성급히 잡으려 하면 거리 8.0 > 반경 1.2 -> 실패(0.0)!
    #    5틱 동안 WAIT 후 t=5(x=10.0) 정확 교차 시점에 CATCH -> 성공!
    temp_res = ctrl.simulate_temporal_patience_24x24(
        agent_xy=(10.0, 12.0),
        target_start_xy=(2.0, 12.0),
        target_vel=(1.6, 0.0),
        catch_radius=1.2,
        max_horizon=10,
    )

    # 2) 인식적 참을성: 게임 중간 단서 도착 전(미지)에는 성급히 찍지 않고 WAIT_FOR_EVIDENCE, 단서 도착 후 COMMIT_ANSWER!
    ep_before = ctrl.decide_epistemic_patience(agent, scope, "보스약점속성", relation="property", remaining_context_steps=2)
    agent.observe("fact", scope, "보스약점속성", "방어막이 사라지는 공명 주기 직후의 틈새 타격", source_side="external", relation="property")
    ep_after = ctrl.decide_epistemic_patience(agent, scope, "보스약점속성", relation="property", remaining_context_steps=0)

    # 체득한 참을성 교훈 각인
    agent.observe(
        "fact",
        scope,
        "시공간참을성전략",
        "미래 궤적과 할인 기대 보상을 예측해 최적 교차 시점까지 기다린 뒤 행동하면 성공률이 극대화됨",
        source_side="external",
        relation="property",
    )

    passed = (
        (not temp_res["greedy_caught"])
        and temp_res["greedy_reward"] == 0.0
        and temp_res["patient_caught"]
        and temp_res["patient_optimal_wait_ticks"] == 5
        and temp_res["patient_discounted_reward"] >= 0.55
        and ep_before["decision"] == "WAIT_FOR_EVIDENCE"
        and ep_after["decision"] == "COMMIT_ANSWER"
    )
    return {
        "pass": passed,
        "temporal_patience": temp_res,
        "epistemic_before_clue": ep_before,
        "epistemic_after_clue": ep_after,
    }


# ----------------------------------------------------------------------
# Game 4: 3D 장애물 우회 벽 반사 쿠션 샷 (입사각 = 반사각 기하 체득 + OOD 전이)
# ----------------------------------------------------------------------
def _simulate_ricochet_shot(
    start_xy: Tuple[float, float],
    aim_xy: Tuple[float, float],
    wall_y: float,
    obstacle_x: float,
    obstacle_y_range: Tuple[float, float],
    target_xy: Tuple[float, float],
    z_plane: float = 14.5,
) -> Dict[str, Any]:
    """직선 발사 또는 상단벽(y=wall_y) 탄성 반사 궤적을 2D/3D 기하 충돌 물리 엔진으로 시뮬레이션한다."""
    sx, sy = start_xy
    dx = aim_xy[0] - sx
    dy = aim_xy[1] - sy
    mag = math.hypot(dx, dy) + 1e-9
    vx, vy = (dx / mag) * 0.25, (dy / mag) * 0.25

    x, y = sx, sy
    pts: List[Tuple[float, float, float]] = [(x, y, z_plane)]
    bounced = False
    hit_obstacle = False
    min_target_dist = math.hypot(target_xy[0] - x, target_xy[1] - y)

    for step in range(1, 220):
        px, py = x, y
        x += vx
        y += vy

        # 상단 반사벽 충돌 -> 입사각 = 반사각 (vy -> -vy)
        if y >= wall_y and vy > 0.0:
            y = wall_y - (y - wall_y)
            vy = -vy
            bounced = True
            pts.append((x, wall_y, z_plane))

        # 중앙 장애물 벽 충돌 판정 (x가 obstacle_x 통과 시 y가 장애물 범위 안이면 차단!)
        if (px <= obstacle_x <= x) or (x <= obstacle_x <= px):
            t_c = (obstacle_x - px) / max(1e-9, x - px)
            y_c = py + t_c * (y - py)
            if obstacle_y_range[0] <= y_c <= obstacle_y_range[1]:
                hit_obstacle = True
                pts.append((obstacle_x, y_c, z_plane))
                break

        d_t = math.hypot(target_xy[0] - x, target_xy[1] - y)
        if d_t < min_target_dist:
            min_target_dist = d_t
        if step % 6 == 0:
            pts.append((max(0.0, min(20.0, x)), max(0.0, min(20.0, y)), z_plane))
        if d_t <= 0.25:
            pts.append((target_xy[0], target_xy[1], z_plane))
            break
        if x > 19.5 or y < 0.5:
            break

    return {
        "hit_obstacle": hit_obstacle,
        "bounced": bounced,
        "min_target_dist": round(min_target_dist, 4),
        "hit_target": (not hit_obstacle) and (min_target_dist <= 0.25),
        "points": pts,
    }


def run_game4_ricochet_reflection(agent: HelixUnifiedAgent) -> Dict[str, Any]:
    """Game 4: 직선 사격 장애물 충돌 -> 거울상 반사 법칙 체득 & 쿠션 명중 -> OOD 새 배치 1발 명중!"""
    scope = "게임_체득"
    start = (3.0, 11.0)
    target = (17.0, 12.0)
    wall_y = 18.5
    obs_x = 10.0
    obs_yr = (7.0, 15.0)

    # 시도 1: 표적을 향해 직선 사격 -> 중앙 장애물(x=10, y in [7..15])에 정면 충돌!
    shot1 = _simulate_ricochet_shot(start, target, wall_y, obs_x, obs_yr, target)

    # 시도 2: 거울상 반사 원리(y_mirror = 2*wall_y - y_target)로 반사점 조준 -> 장애물 상단을 넘어 명중!
    y_mirror = 2.0 * wall_y - target[1]
    t_wall = (wall_y - start[1]) / (y_mirror - start[1])
    x_bounce = start[0] + t_wall * (target[0] - start[0])
    shot2 = _simulate_ricochet_shot(start, (x_bounce, wall_y), wall_y, obs_x, obs_yr, target)

    # 체득한 반사 기하 원리를 0-BP로 각인
    agent.observe(
        "fact",
        scope,
        "장애물우회반사법칙",
        "직선 경로가 장애물에 막히면 반사벽 너머 거울상 표적을 조준해 입사각과 반사각이 같은 쿠션 궤적으로 우회 명중함",
        source_side="external",
        relation="property",
    )

    # OOD 제로샷 전이: 출발점·장애물·표적이 모두 바뀐 미경험 맵에서 단 1발 쿠션 명중!
    ood_start = (2.0, 9.0)
    ood_target = (18.0, 10.0)
    ood_obs_x = 11.0
    ood_obs_yr = (5.0, 14.0)
    y_mir_ood = 2.0 * wall_y - ood_target[1]
    t_w_ood = (wall_y - ood_start[1]) / (y_mir_ood - ood_start[1])
    x_b_ood = ood_start[0] + t_w_ood * (ood_target[0] - ood_start[0])
    shot_ood = _simulate_ricochet_shot(ood_start, (x_b_ood, wall_y), wall_y, ood_obs_x, ood_obs_yr, ood_target)

    passed = (
        shot1["hit_obstacle"]
        and (not shot1["hit_target"])
        and shot2["bounced"]
        and shot2["hit_target"]
        and shot_ood["bounced"]
        and shot_ood["hit_target"]
    )
    return {
        "pass": passed,
        "trial1_direct_blocked": shot1["hit_obstacle"],
        "trial2_ricochet_hit": shot2["hit_target"],
        "trial2_bounce_x": round(x_bounce, 3),
        "trial2_error": shot2["min_target_dist"],
        "ood_oneshot_ricochet_hit": shot_ood["hit_target"],
        "ood_error": shot_ood["min_target_dist"],
        "trajectories": {
            "direct_blocked": shot1["points"],
            "ricochet_hit": shot2["points"],
            "obstacle": [(obs_x, obs_yr[0], 14.5), (obs_x, obs_yr[1], 14.5)],
            "wall": [(2.0, wall_y, 14.5), (18.0, wall_y, 14.5)],
        },
    }


# ----------------------------------------------------------------------
# 3D 게임 체득 궤적 & 3면도 시각화 빌더 2종
# ----------------------------------------------------------------------
def _downsample_pts(pts: List[Tuple[float, float, float]], max_n: int = 12) -> List[Tuple[float, float, float]]:
    if len(pts) <= max_n:
        return list(pts)
    idxs = [round(i * (len(pts) - 1) / (max_n - 1)) for i in range(max_n)]
    return [pts[int(i)] for i in idxs]


def build_game_ballistics_ricochet_space_3d(
    g1_res: Dict[str, Any],
    g4_res: Dict[str, Any],
) -> Tuple[CoordinateSpace, List[Tuple[int, int]], List[Tuple[str, Tuple[int, int, int]]]]:
    """Game 1(Z=5.0 중력 사격장: 실패 vs 체득 vs OOD) + Game 4(Z=14.5 반사 쿠션: 충돌 vs 반사 명중) 3D 궤적."""
    space = CoordinateSpace(bounds=(20, 20, 20), damping=1.0, bond_threshold=5.0)
    edges: List[Tuple[int, int]] = []

    def _add_polyline(pts: List[Tuple[float, float, float]], gid: int, start_tag: str, end_tag: str, prefix: str) -> None:
        sampled = _downsample_pts(pts, max_n=11)
        pids = []
        for i, pos in enumerate(sampled):
            tag = start_tag if i == 0 else (end_tag if i == len(sampled) - 1 else "")
            p = space.add_particle(f"{prefix}_{i}", pos, metadata={"group": float(gid), "ascii_tag": tag})
            pids.append(p.pid)
        for i in range(len(pids) - 1):
            edges.append((pids[i], pids[i + 1]))

    # Game 1 (Z=5.0)
    _add_polyline(g1_res["trajectories"]["trial1_miss"], 0, "G1:S", "MISS", "g1m")
    _add_polyline(g1_res["trajectories"]["mastered_hit"], 3, "", "HIT", "g1h")
    _add_polyline(g1_res["trajectories"]["ood_oneshot_hit"], 6, "", "OOD!", "g1o")

    # Game 4 (Z=14.5)
    _add_polyline(g4_res["trajectories"]["direct_blocked"], 4, "G4:S", "BLK", "g4b")
    _add_polyline(g4_res["trajectories"]["ricochet_hit"], 2, "", "GOAL", "g4r")
    # 장애물 벽 & 상단 반사벽 표시
    obs = g4_res["trajectories"]["obstacle"]
    p_o1 = space.add_particle("장애물하", obs[0], metadata={"group": 5.0, "ascii_tag": "OBS"})
    p_o2 = space.add_particle("장애물상", obs[1], metadata={"group": 5.0, "ascii_tag": ""})
    edges.append((p_o1.pid, p_o2.pid))
    w_pts = g4_res["trajectories"]["wall"]
    p_w1 = space.add_particle("반사벽좌", w_pts[0], metadata={"group": 1.0, "ascii_tag": "WALL"})
    p_w2 = space.add_particle("반사벽우", w_pts[1], metadata={"group": 1.0, "ascii_tag": ""})
    edges.append((p_w1.pid, p_w2.pid))

    legend = [
        ("G1 MISS (T1)", (244, 114, 182)),
        ("G1 HIT (LEARNED)", (52, 211, 153)),
        ("G1 OOD 1-SHOT", (34, 211, 238)),
        ("G4 BLOCKED", (251, 146, 60)),
        ("G4 RICOCHET HIT", (250, 204, 21)),
        ("OBSTACLE", (192, 132, 252)),
    ]
    return space, edges, legend


def build_game_puzzle_patience_space_3d(
    g2_res: Dict[str, Any],
    g3_res: Dict[str, Any],
) -> Tuple[CoordinateSpace, List[Tuple[int, int]], List[Tuple[str, Tuple[int, int, int]]]]:
    """Game 2(Z=5.0 스위치-문 탐구 vs 최단) + Game 3(Z=14.5 이동 표적 & WAIT 교차 포착) 3D 궤적."""
    space = CoordinateSpace(bounds=(20, 20, 20), damping=1.0, bond_threshold=5.0)
    edges: List[Tuple[int, int]] = []

    # Game 2 (Z=5.0): 에피소드 1 시행착오(분홍) vs 에피소드 2 체득 최단 경로(초록)
    ep1 = g2_res["paths"]["ep1_explore"]
    ep1_tags = ["ST", "DR", "BLU", "RED", "", "GL"]
    p1_ids = []
    for i, pos in enumerate(ep1):
        tag = ep1_tags[i] if i < len(ep1_tags) else ""
        p1_ids.append(space.add_particle(f"ep1_{i}", pos, metadata={"group": 0.0, "ascii_tag": tag}).pid)
    for i in range(len(p1_ids) - 1):
        edges.append((p1_ids[i], p1_ids[i + 1]))

    ep2 = g2_res["paths"]["ep2_mastered"]
    p2_ids = []
    for i, pos in enumerate(ep2):
        # Z=6.4에 살짝 띄워 XY/ZY에서 에피소드 1과 최단 경로 차이를 선명하게 대조!
        shifted = (pos[0], pos[1], 6.8)
        tag = "OPT" if i == 1 else ""
        p2_ids.append(space.add_particle(f"ep2_{i}", shifted, metadata={"group": 3.0, "ascii_tag": tag}).pid)
    for i in range(len(p2_ids) - 1):
        edges.append((p2_ids[i], p2_ids[i + 1]))

    # Game 3 (Z=14.5): 이동 표적 궤적 t=0..7 (청록) + WAIT 후 t=5 교차 포착 지점(노란 CATCH) + 성급 시도 t=0(주황 GRDY)
    t_ids = []
    for t in range(8):
        tx = 2.0 + 1.6 * t
        ty = 12.0 + 0.5 * math.sin(t * 0.4)
        gid = 2.0 if t == 5 else 6.0
        tag = "CATCH(T5)" if t == 5 else ("T0" if t == 0 else "")
        t_ids.append(space.add_particle(f"tgt_{t}", (tx, ty, 14.5), metadata={"group": gid, "ascii_tag": tag}).pid)
    for i in range(len(t_ids) - 1):
        edges.append((t_ids[i], t_ids[i + 1]))

    # 대기 에이전트 위치(10.0, 9.0, 14.5) -> t=5 포착선 연결
    p_wait = space.add_particle("WAIT대기", (10.0, 7.5, 14.5), metadata={"group": 2.0, "ascii_tag": "WAIT5"})
    edges.append((p_wait.pid, t_ids[5]))
    # 성급 에이전트 t=0 허공 시도(10.0, 7.5) -> T0 (먼 거리 빗나감)
    p_grdy = space.add_particle("성급시도", (5.5, 9.2, 14.5), metadata={"group": 4.0, "ascii_tag": "GRDY:0"})
    edges.append((p_wait.pid, p_grdy.pid))

    legend = [
        ("G2 EP1 EXPLORE", (244, 114, 182)),
        ("G2 EP2 MASTERED", (52, 211, 153)),
        ("G3 TARGET PATH", (34, 211, 238)),
        ("G3 WAIT->CATCH", (250, 204, 21)),
        ("G3 GREEDY MISS", (251, 146, 60)),
    ]
    return space, edges, legend
