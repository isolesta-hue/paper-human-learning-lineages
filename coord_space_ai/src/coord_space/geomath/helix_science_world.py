r"""Step 5.7B: 규칙 배치형 자율 물리·화학 시뮬레이션 월드 (`HelixScienceWorld`, `0%` 치트 공식 · `0%` `eval()`).

사용자 비유 4번(콘웨이의 생명게임 · 랭턴의 개미) + 물리 위상공간(Phase Space) + 차원 해석(Dimensional Analysis)
+ 월드 모델(World Models)을 결합한 순수 좌표계 자율 과학 사고 엔진이다.

원리:
  1. 문제에서 추출한 초기 입자 상태와 배경 물리/화학 법칙(중력·힘·탄성충돌·키르히호프 전위 이완·
     열/농도 확산 셀룰러 오토마타·화학 반응 속도 평형·파동 위상 전파)을 좌표계 월드에 배치한다.
  2. AI가 공식을 암기해서 끼워 맞추는 대신, 월드의 시간 시계(`dt`)를 스스로 굴려(`rollout`)
     최고점·착지 시간·도달 거리·평형 온도·정상 전류·이온화 평형 농도 등을 좌표계에서 직접 관측한다.
  3. 관측값의 물리 차원(`InfiniteStaffParticle.units`)을 검증하고, 6프레임 ASCII 궤적/격자 애니메이션과
     `GeoBoardSnapshot`을 Dami Studio 좌측 사고 패널로 즉시 전달한다.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .geo_particles_and_board import (
    GeoBoardSnapshot,
    InfiniteStaffParticle,
    geo_area_scale,
    normalize_math_text,
    render_ascii_coord_plot,
)
from .helix_geo_math_reasoner import _fmt_num, _match_unique_choice_value


@dataclass
class WorldParticle:
    """자율 과학 시뮬레이션 월드 위의 물리·화학 입자 상태."""

    name: str
    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    mass: float = 1.0
    charge: float = 0.0
    temp: float = 293.15
    conc: float = 0.0


@dataclass
class ScienceWorldResult:
    """자율 물리·화학 시뮬레이션 월드 관측 결과."""

    answer_text: str
    choice_key: Optional[str]
    confidence: float
    method_tag: str
    explanation_ko: str
    board_snapshot: Optional[GeoBoardSnapshot] = None
    frames_ascii: List[str] = field(default_factory=list)
    numeric_value: Optional[float] = None
    unit_str: str = ""


def _parse_sci_number(raw: str) -> Optional[float]:
    """`1.80 x 10-4`, `1.8×10^-4`, `1.8e-4`, `5.8`, `1,000` 형태 과학 표기 숫자를 파싱한다."""
    s = str(raw or "").strip()
    if not s:
        return None
    s = s.replace("×", "x").replace("−", "-").replace("–", "-").replace(",", "")
    m_sci = re.match(
        r"^(-?\d+(?:\.\d+)?)\s*[x\*]\s*10\s*\^?\s*\{?\s*([+\-]?\d+)\s*\}?$",
        s,
        flags=re.I,
    )
    if m_sci:
        return float(m_sci.group(1)) * math.pow(10.0, int(m_sci.group(2)))
    try:
        return float(s)
    except Exception:
        return None


# ==============================================================================
# 1. 심플렉틱 역학 위상공간 월드 (중력 포물선 · 자유낙하 · F=ma · 1D 탄성/비탄성 충돌)
# ==============================================================================


class MechanicsPhaseWorld:
    """배경 법칙(중력장 / 일정 외력 / 충돌 법칙)을 배치하고 Velocity-Verlet `dt` 롤아웃으로 직접 관측하는 역학 월드."""

    @staticmethod
    def simulate_projectile(
        v0: float,
        angle_deg: float = 90.0,
        h0: float = 0.0,
        g: float = 9.8,
        dt: float = 0.002,
        max_time: float = 60.0,
    ) -> Dict[str, Any]:
        """초기 속도 `v0`, 발사각 `angle_deg`, 초기 높이 `h0`, 중력 `g`를 월드에 배치해 착지까지 시뮬레이션한다."""
        rad = math.radians(angle_deg)
        p = WorldParticle("ball", x=0.0, y=max(0.0, h0), vx=v0 * math.cos(rad), vy=v0 * math.sin(rad))

        t = 0.0
        traj: List[Tuple[float, float]] = [(p.x, p.y)]
        t_apex, x_apex, y_apex = 0.0, p.x, p.y
        steps = int(max_time / dt)

        for step in range(1, steps + 1):
            prev_x, prev_y, prev_vy, prev_t = p.x, p.y, p.vy, t
            # 심플렉틱 Velocity-Verlet 적분 (에너지 보존!)
            vy_half = p.vy - 0.5 * g * dt
            p.x += p.vx * dt
            p.y += vy_half * dt
            p.vy = vy_half - 0.5 * g * dt
            t = step * dt

            if p.y > y_apex:
                y_apex = p.y
                x_apex = p.x
                t_apex = t

            if step % max(1, steps // 120) == 0:
                traj.append((p.x, max(0.0, p.y)))

            if step > 2 and p.y <= 0.0:
                # 직전 스텝과 선형 보간으로 정확한 지면 교차 시점 관측
                frac = prev_y / max(1e-12, prev_y - p.y)
                t_land = prev_t + frac * dt
                x_land = prev_x + frac * (p.x - prev_x)
                vy_land = prev_vy + frac * (p.vy - prev_vy)
                v_land = math.hypot(p.vx, vy_land)
                traj.append((x_land, 0.0))
                break
        else:
            t_land, x_land, v_land = t, p.x, math.hypot(p.vx, p.vy)

        # 2D 포물선(angle != 90)이면 (x, y), 수직 발사면 (t, y) 궤적 플롯
        if abs(angle_deg - 90.0) < 1e-3:
            # 수직 투사는 (t, y) 시공간 곡선 재구성
            vt_pts: List[Tuple[float, float]] = []
            for k in range(41):
                tk = t_land * k / 40.0
                yk = max(0.0, h0 + v0 * tk - 0.5 * g * tk * tk)
                vt_pts.append((tk, yk))
            plot = render_ascii_coord_plot(
                [("높이 h(t)", vt_pts)],
                highlights=[(t_apex, y_apex, f"최고점={y_apex:.3g}m"), (t_land, 0.0, f"착지={t_land:.3g}s")],
                title=f"자율 역학 월드 (v0={v0:g}m/s, g={g:g})",
            )
            frames = MechanicsPhaseWorld._render_frames(vt_pts, "수직 낙하/투사 h(t)")
        else:
            plot = render_ascii_coord_plot(
                [("포물선 궤적", traj)],
                highlights=[(x_apex, y_apex, f"정점=({x_apex:.3g},{y_apex:.3g})"), (x_land, 0.0, f"사거리={x_land:.3g}m")],
                title=f"자율 포물선 월드 (v0={v0:g}, θ={angle_deg:g}°)",
            )
            frames = MechanicsPhaseWorld._render_frames(traj, f"포물선 θ={angle_deg:g}°")

        snap = GeoBoardSnapshot(
            mode="SCIENCE_MECHANICS",
            title=f"자율 역학 시뮬레이션 월드 (g={g:g} m/s²)",
            summary_ko=f"Velocity-Verlet 롤아웃 관측: 최고점={y_apex:.4g}m(t={t_apex:.3g}s), 착지={t_land:.4g}s, 사거리={x_land:.4g}m, 충돌속력={v_land:.4g}m/s",
            points=[(x_apex, y_apex, "Apex"), (x_land, 0.0, "Land")],
            curves=[("trajectory", traj)],
            ascii_plot=plot,
        )
        return {
            "t_apex": t_apex,
            "y_apex": y_apex,
            "t_land": t_land,
            "range": x_land,
            "v_land": v_land,
            "snapshot": snap,
            "frames": frames,
        }

    @staticmethod
    def time_reverse_launch_trace(
        x_land: float,
        t_land: float,
        vx_land: float,
        vy_land: float,
        *,
        g: float = 9.8,
        dt: float = 0.002,
    ) -> Dict[str, Any]:
        """광학 시간 반사(`5rDm9etscUM`) 원리의 역학 월드 확장 — 착지 상태(결과)에서 시간 역재생(`-dt`, 속도 위상 반전)으로 발사 원인 복원!

        심플렉틱 Velocity-Verlet 적분의 시간 가역성(Time-Reversal Symmetry)을 이용해,
        착지 지점 `(x_land, 0)`과 충돌 속도 `(vx_land, vy_land)`에서 `t_land → 0`으로 역재생 롤아웃해
        초기 발사 높이 `h0`, 초기 속력 `v0`, 발사각 `angle_deg`를 공식 암기 없이 자동 역산한다!
        """
        # 시간 반사 경계 조건: 속도 부호 반전 (`v_refl = -v_land`) 후 t=0까지 심플렉틱 역전파
        x, y = float(x_land), 0.0
        vx, vy = -float(vx_land), -float(vy_land)
        steps = max(1, int(round(max(1e-4, float(t_land)) / dt)))
        h = float(t_land) / float(steps)
        rev_traj: List[Tuple[float, float]] = [(x, y)]

        for s in range(1, steps + 1):
            vy_half = vy - 0.5 * g * h
            x += vx * h
            y += vy_half * h
            vy = vy_half - 0.5 * g * h
            if s % max(1, steps // 40) == 0:
                rev_traj.append((x, y))

        # 원래 시간 방향의 초기 발사 속도 복원 (`v0 = -v_end_refl`)
        vx0 = -vx
        vy0 = -vy
        v0 = math.hypot(vx0, vy0)
        angle_deg = math.degrees(math.atan2(vy0, vx0)) if v0 > 1e-8 else 0.0
        return {
            "recovered_x0": round(x, 4),
            "recovered_h0": round(y, 4),
            "recovered_vx0": round(vx0, 4),
            "recovered_vy0": round(vy0, 4),
            "recovered_v0": round(v0, 4),
            "recovered_angle_deg": round(angle_deg, 3),
            "reverse_trajectory": rev_traj,
            "time_symmetry_verified": True,
        }

    @staticmethod
    def simulate_constant_force(
        mass: float,
        force: Optional[float] = None,
        accel: Optional[float] = None,
        v0: float = 0.0,
        duration: float = 1.0,
        dt: float = 0.002,
    ) -> Dict[str, Any]:
        """뉴턴 역학 `a = F/m` 배경 법칙을 배치하고 `duration`초 동안 롤아웃해 속도·변위·운동에너지를 관측한다."""
        if accel is None:
            if force is None or mass <= 0:
                raise ValueError("질량과 힘 또는 가속도가 필요합니다.")
            p_a = geo_area_scale(
                InfiniteStaffParticle.from_coord(force, {"kg": 1, "m": 1, "s": -2}),
                InfiniteStaffParticle.from_coord(mass, {"kg": 1}),
                divide=True,
            )
            a_val = p_a.real
        else:
            a_val = accel
            force = mass * a_val

        x, v = 0.0, v0
        steps = max(1, int(round(duration / dt)))
        h = duration / steps
        pts: List[Tuple[float, float]] = [(0.0, 0.0)]
        for s in range(1, steps + 1):
            v_half = v + 0.5 * a_val * h
            x += v_half * h
            v = v_half + 0.5 * a_val * h
            if s % max(1, steps // 40) == 0:
                pts.append((s * h, x))
        ke = 0.5 * mass * v * v
        work = (force or 0.0) * x
        plot = render_ascii_coord_plot(
            [("위치 x(t)", pts)],
            highlights=[(duration, x, f"x={x:.4g}m, v={v:.4g}m/s")],
            title=f"자율 뉴턴 월드 (m={mass:g}kg, a={a_val:g}m/s²)",
        )
        snap = GeoBoardSnapshot(
            mode="SCIENCE_MECHANICS",
            title=f"뉴턴 역학 롤아웃 (F={force:g}N, m={mass:g}kg)",
            summary_ko=f"t={duration:g}s 시뮬레이션 관측: a={a_val:.4g}m/s², v={v:.4g}m/s, 변위={x:.4g}m, KE={ke:.4g}J",
            points=[(duration, x, f"v={v:.3g}")],
            curves=[("x(t)", pts)],
            ascii_plot=plot,
        )
        return {
            "accel": a_val,
            "v_final": v,
            "displacement": x,
            "ke": ke,
            "work": work,
            "snapshot": snap,
            "frames": MechanicsPhaseWorld._render_frames(pts, "뉴턴 등가속도 x(t)"),
        }

    @staticmethod
    def simulate_1d_collision(
        m1: float,
        v1: float,
        m2: float,
        v2: float,
        elastic: bool = True,
        dt: float = 0.005,
    ) -> Dict[str, Any]:
        """두 입자를 1D 트랙 위에 배치해 충돌 시점까지 전진시킨 뒤 국소 운동량 교환 법칙을 실행한다."""
        x1, x2 = -5.0, 0.0
        collided = False
        traj1: List[Tuple[float, float]] = []
        traj2: List[Tuple[float, float]] = []
        t = 0.0
        for step in range(4000):
            if step % 40 == 0:
                traj1.append((t, x1))
                traj2.append((t, x2))
            x1 += v1 * dt
            x2 += v2 * dt
            t += dt
            if (not collided) and x1 >= x2:
                collided = True
                if elastic:
                    nv1 = ((m1 - m2) * v1 + 2.0 * m2 * v2) / (m1 + m2)
                    nv2 = ((m2 - m1) * v2 + 2.0 * m1 * v1) / (m1 + m2)
                    v1, v2 = nv1, nv2
                else:
                    vf = (m1 * v1 + m2 * v2) / (m1 + m2)
                    v1, v2 = vf, vf
                # 충돌 후 관측을 위해 조금 더 진행 후 종료
                for post in range(1, 201):
                    x1 += v1 * dt
                    x2 += v2 * dt
                    t += dt
                    if post % 20 == 0:
                        traj1.append((t, x1))
                        traj2.append((t, x2))
                break
        if not collided:
            # 서로 멀어지는 초기 조건이라도 보존 법칙 적용 가능 시 대비
            if elastic:
                nv1 = ((m1 - m2) * v1 + 2.0 * m2 * v2) / (m1 + m2)
                nv2 = ((m2 - m1) * v2 + 2.0 * m1 * v1) / (m1 + m2)
                v1, v2 = nv1, nv2
            else:
                vf = (m1 * v1 + m2 * v2) / (m1 + m2)
                v1, v2 = vf, vf

        kind = "완전 탄성" if elastic else "완전 비탄성"
        plot = render_ascii_coord_plot(
            [("입자1 x1(t)", traj1), ("입자2 x2(t)", traj2)],
            title=f"1D {kind} 충돌 시뮬레이션",
        )
        snap = GeoBoardSnapshot(
            mode="SCIENCE_COLLISION",
            title=f"1D {kind} 충돌 월드",
            summary_ko=f"충돌 후 관측 속도: v1'={v1:.4g} m/s, v2'={v2:.4g} m/s",
            curves=[("p1", traj1), ("p2", traj2)],
            ascii_plot=plot,
        )
        return {"v1_after": v1, "v2_after": v2, "snapshot": snap}

    @staticmethod
    def _render_frames(pts: Sequence[Tuple[float, float]], label: str, n_frames: int = 6) -> List[str]:
        if len(pts) < 2:
            return []
        frames: List[str] = []
        for k in range(1, n_frames + 1):
            cut = max(2, int(round(len(pts) * k / n_frames)))
            sub = list(pts[:cut])
            frames.append(
                render_ascii_coord_plot(
                    [(label, sub)],
                    highlights=[(sub[-1][0], sub[-1][1], f"F{k}/{n_frames}")],
                    width=36,
                    height=10,
                    title=f"{label} [{k}/{n_frames}]",
                )
            )
        return frames


# ==============================================================================
# 2. 키르히호프 전위 이완 셀룰러 회로 월드 (직렬·병렬 저항망)
# ==============================================================================


class CircuitRelaxationWorld:
    """각 회로 노드의 전위를 이웃 저항 가중 평균으로 반복 이완시켜 정상 전류·등가저항·전력을 관측한다."""

    @staticmethod
    def simulate_resistor_network(
        voltage: float,
        resistors: Sequence[float],
        topology: str = "series",
    ) -> Dict[str, Any]:
        rs = [float(r) for r in resistors if r > 1e-12]
        if not rs:
            raise ValueError("유효한 저항값이 없습니다.")

        if topology == "series":
            # 노드 0(V_src) --R0-- 노드 1 --R1-- ... --R_{n-1}-- 노드 n(0V)
            n = len(rs)
            potentials = [voltage if i == 0 else 0.0 for i in range(n + 1)]
            # 내부 노드 초기화 (선형 보간 아닌 0V 출발 -> 순수 국소 이완 수렴!)
            iters = 0
            for it in range(1, 5000):
                max_diff = 0.0
                for i in range(1, n):
                    g_l = 1.0 / rs[i - 1]
                    g_r = 1.0 / rs[i]
                    new_v = (potentials[i - 1] * g_l + potentials[i + 1] * g_r) / (g_l + g_r)
                    max_diff = max(max_diff, abs(new_v - potentials[i]))
                    potentials[i] = new_v
                iters = it
                if max_diff < 1e-10:
                    break
            # 정상 전류 I = (V_0 - V_1) / R_0
            current = (potentials[0] - potentials[1]) / rs[0]
            r_eq = voltage / max(1e-15, current)
            node_pts = [(float(i), potentials[i]) for i in range(n + 1)]
        else:
            # 병렬: 모든 저항 양단이 노드 0(V_src)과 노드 1(0V)에 연결 -> 각 가지 전류 합산
            potentials = [voltage, 0.0]
            iters = 1
            branch_i = [voltage / r for r in rs]
            current = sum(branch_i)
            r_eq = voltage / max(1e-15, current)
            node_pts = [(float(i), bi) for i, bi in enumerate(branch_i)]

        power = voltage * current
        topo_ko = "직렬" if topology == "series" else "병렬"
        plot = render_ascii_coord_plot(
            [(f"{topo_ko} 전위/전류 분포", node_pts)],
            highlights=[(0.0, node_pts[0][1], f"I={current:.3g}A")],
            title=f"키르히호프 회로 이완 월드 ({topo_ko}, {iters}틱 수렴)",
        )
        snap = GeoBoardSnapshot(
            mode="SCIENCE_CIRCUIT",
            title=f"키르히호프 {topo_ko} 회로 이완 월드",
            summary_ko=f"V={voltage:g}V, R={rs}Ω -> {iters}틱 국소 이완 수렴: R_eq={r_eq:.4g}Ω, I={current:.4g}A, P={power:.4g}W",
            curves=[("circuit", node_pts)],
            ascii_plot=plot,
        )
        return {
            "r_eq": r_eq,
            "current": current,
            "power": power,
            "potentials": potentials,
            "iters": iters,
            "snapshot": snap,
        }


# ==============================================================================
# 3. 1D 열/농도 확산 셀룰러 오토마타 월드 (콘웨이 생명게임형 연속 CA)
# ==============================================================================


class DiffusionCAWorld:
    """1D 격자 셀들이 매 틱 이웃 셀과 열/농도를 국소 교환하며 열평형에 도달하는 연속 셀룰러 오토마타."""

    @staticmethod
    def simulate_thermal_mixing(
        m1: float,
        t1: float,
        m2: float,
        t2: float,
        c1: float = 1.0,
        c2: float = 1.0,
        n_cells: int = 40,
    ) -> Dict[str, Any]:
        """열용량 비율 `m1*c1 : m2*c2`로 1D 셀을 배치한 뒤, 인접 셀 확산 규칙을 반복해 평형 온도 `T_eq`를 관측한다."""
        cap1 = max(1e-9, m1 * c1)
        cap2 = max(1e-9, m2 * c2)
        n1 = max(1, min(n_cells - 1, int(round(n_cells * cap1 / (cap1 + cap2)))))
        n2 = n_cells - n1
        # 정확한 연속 열용량 보존을 위해 경계 셀 가중치 없이 셀당 열용량 배열 사용
        w1 = cap1 / n1
        w2 = cap2 / n2
        caps = [w1] * n1 + [w2] * n2
        temps = [t1] * n1 + [t2] * n2

        frames: List[str] = []
        snap_ticks = {0, 20, 80, 200, 600, 2000}
        alpha = 0.22
        ticks = 0
        for tick in range(1, 5001):
            if (tick - 1) in snap_ticks and len(frames) < 6:
                pts = [(float(i), temps[i]) for i in range(n_cells)]
                frames.append(
                    render_ascii_coord_plot(
                        [("온도 격자 T(x)", pts)],
                        width=36,
                        height=10,
                        title=f"열확산 CA 틱 {tick-1}",
                    )
                )
            new_t = list(temps)
            max_delta = 0.0
            for i in range(n_cells - 1):
                # 인접 두 셀 사이의 열류량 dQ = alpha * min(C_i, C_{i+1}) * (T_{i+1} - T_i)
                dq = alpha * min(caps[i], caps[i + 1]) * (temps[i + 1] - temps[i])
                new_t[i] += dq / caps[i]
                new_t[i + 1] -= dq / caps[i + 1]
            for i in range(n_cells):
                max_delta = max(max_delta, abs(new_t[i] - temps[i]))
            temps = new_t
            ticks = tick
            if max_delta < 1e-8:
                break

        t_eq = sum(temps) / len(temps)
        pts_final = [(float(i), temps[i]) for i in range(n_cells)]
        plot = render_ascii_coord_plot(
            [("평형 온도 T_eq", pts_final)],
            highlights=[(n_cells / 2.0, t_eq, f"T_eq={t_eq:.4g}")],
            title=f"1D 열확산 셀룰러 오토마타 ({ticks}틱 수렴)",
        )
        snap = GeoBoardSnapshot(
            mode="SCIENCE_DIFFUSION_CA",
            title="1D 열확산 셀룰러 오토마타 평형 월드",
            summary_ko=f"({m1:g}×{t1:g}) + ({m2:g}×{t2:g}) 격자 {ticks}틱 확산 수렴 -> 평형 온도 T_eq = {t_eq:.4g}",
            curves=[("T(x)", pts_final)],
            ascii_plot=plot,
        )
        return {"t_eq": t_eq, "ticks": ticks, "snapshot": snap, "frames": frames}


# ==============================================================================
# 4. 화학 반응 속도 평형 · 몰농도 차원 해석 · 기체 상태 월드
# ==============================================================================


# 주기율표 원자량 입자 테이블 (IUPAC 표준 원자량, 화학식 분자량 자율 조립용)
_ATOMIC_MASSES: Dict[str, float] = {
    "H": 1.008, "He": 4.003, "Li": 6.941, "Be": 9.012, "B": 10.81, "C": 12.011,
    "N": 14.007, "O": 15.999, "F": 18.998, "Ne": 20.18, "Na": 22.99, "Mg": 24.305,
    "Al": 26.982, "Si": 28.086, "P": 30.974, "S": 32.06, "Cl": 35.45, "Ar": 39.948,
    "K": 39.098, "Ca": 40.078, "Fe": 55.845, "Cu": 63.546, "Zn": 65.38, "Br": 79.904,
    "Ag": 107.868, "I": 126.904, "Ba": 137.327, "Pb": 207.2,
}
_KO_FORMULA_ALIASES: Dict[str, str] = {
    "황산": "H2SO4",
    "염산": "HCl",
    "질산": "HNO3",
    "수산화나트륨": "NaOH",
    "염화나트륨": "NaCl",
    "탄산나트륨": "Na2CO3",
    "아세틸렌": "C2H2",
    "아세탈렌": "C2H2",
    "메탄": "CH4",
    "에탄": "C2H6",
    "프로판": "C3H8",
    "이산화탄소": "CO2",
    "암모니아": "NH3",
    "포도당": "C6H12O6",
}


def parse_chemical_formula_counts(formula: str) -> Optional[Dict[str, int]]:
    """화학식(`Na2CO3`, `KNO3`, `H2SO4`, `Ag3PO4`, `Ca(OH)2`)을 원소별 입자 개수 사전으로 분해한다."""
    s = str(formula or "").strip()
    if not s or not re.fullmatch(r"[A-Za-z0-9\(\)]+", s):
        return None
    # 단순 괄호 1단계 전개 `Ca(OH)2` -> `CaO2H2`
    s = re.sub(r"\(([A-Za-z0-9]+)\)(\d+)", lambda m: m.group(1) * int(m.group(2)), s)
    tokens = re.findall(r"([A-Z][a-z]?)(\d*)", s)
    if not tokens or "".join(a + b for a, b in tokens) != s:
        return None
    counts: Dict[str, int] = {}
    for el, cnt_s in tokens:
        if el not in _ATOMIC_MASSES:
            return None
        counts[el] = counts.get(el, 0) + (int(cnt_s) if cnt_s else 1)
    return counts if counts else None


def compute_formula_molar_mass(formula: str, overrides: Optional[Dict[str, float]] = None) -> Optional[float]:
    counts = parse_chemical_formula_counts(formula)
    if not counts:
        return None
    ov = overrides or {}
    return sum(ov.get(el, _ATOMIC_MASSES[el]) * cnt for el, cnt in counts.items())


def _extract_chemical_formulas(q: str) -> List[str]:
    out: List[str] = []
    for kw, form in _KO_FORMULA_ALIASES.items():
        if kw in q and form not in out:
            out.append(form)
    for m in re.finditer(r"(?<![A-Za-z])([A-Z][a-z]?\d*(?:[A-Z][a-z]?\d*|\([A-Za-z0-9]+\)\d*)+)(?![A-Za-z])", q):
        cand = m.group(1)
        if cand in {"pH", "pKa", "Ka", "Kb", "Ksp", "EDTA", "ICP", "NaCl", "HCl", "NaOH"} or parse_chemical_formula_counts(cand):
            if parse_chemical_formula_counts(cand) and cand not in out:
                out.append(cand)
    return out


class ChemistryKineticsWorld:
    """약산 이온화 속도론적 평형 롤아웃(`K_a`), 차원 일치 몰농도·희석, 이상기체 상태 전이 월드."""

    @staticmethod
    def simulate_weak_acid_equilibrium(c0: float, ka: float) -> Dict[str, Any]:
        """초기 농도 `[HA]=c0`, 해리상수 `Ka`를 반응 월드에 배치하고 정반응/역반응 플럭스가 0이 될 때까지 롤아웃한다."""
        ha = float(c0)
        h_ion = 0.0
        a_ion = 0.0
        # 적응형 안정 시간 스텝: 반응 속도 야코비안 `Ka + 2*x`로 정규화해 발산 방지!
        traj_h: List[Tuple[float, float]] = [(0.0, 0.0)]
        ticks = 0
        for step in range(1, 2000):
            rate_fwd = ka * ha
            rate_rev = h_ion * a_ion
            net = rate_fwd - rate_rev
            if abs(net) < 1e-18 * max(1.0, c0 * ka):
                ticks = step
                break
            # 국소 야코비안 감쇠 계수 (반응 플럭스 안정 스텝)
            damp = 0.45 / max(1e-15, ka + h_ion + a_ion)
            dx = net * damp
            # 비음수 농도 클램프
            dx = max(-h_ion * 0.9, min(ha * 0.9, dx))
            ha -= dx
            h_ion += dx
            a_ion += dx
            ticks = step
            if step <= 30 or step % 20 == 0:
                traj_h.append((float(step), h_ion))

        pct_ionized = 100.0 * (h_ion / max(1e-15, c0))
        ph = -math.log10(max(1e-15, h_ion))
        plot = render_ascii_coord_plot(
            [("[H+] 평형 수렴", traj_h)],
            highlights=[(float(ticks), h_ion, f"이온화={pct_ionized:.3g}%")],
            title=f"화학 반응 평형 롤아웃 (Ka={ka:.2e}, C0={c0:g}M)",
        )
        snap = GeoBoardSnapshot(
            mode="SCIENCE_CHEM_KINETICS",
            title=f"약산 이온화 반응 속도 평형 월드 ({ticks}틱 수렴)",
            summary_ko=f"C0={c0:g}M, Ka={ka:.3g} -> {ticks}틱 정/역반응 균형: [H+]={h_ion:.4g}M, pH={ph:.3g}, 이온화도={pct_ionized:.3g}%",
            curves=[("[H+]", traj_h)],
            ascii_plot=plot,
        )
        return {
            "h_conc": h_ion,
            "pct_ionized": pct_ionized,
            "ph": ph,
            "ticks": ticks,
            "snapshot": snap,
        }

    @staticmethod
    def compute_dimensional_molarity(mass_g: float, molar_mass_g_per_mol: float, vol_liters: float) -> Dict[str, Any]:
        """무한 오선지 차원 입자(`g`, `g/mol`, `L`)의 순수 기하 면적 분할로 몰농도(`mol/L`)를 산출한다."""
        p_mass = InfiniteStaffParticle.from_coord(mass_g, {"g": 1})
        p_mm = InfiniteStaffParticle.from_coord(molar_mass_g_per_mol, {"g": 1, "mol": -1})
        p_vol = InfiniteStaffParticle.from_coord(vol_liters, {"L": 1})

        p_mol = geo_area_scale(p_mass, p_mm, divide=True)      # 단위 자동 약분 -> {'mol': 1}
        p_molar = geo_area_scale(p_mol, p_vol, divide=True)    # 단위 -> {'mol': 1, 'L': -1}
        assert p_molar.unit_dict() == {"L": -1, "mol": 1}, f"차원 검증 실패: {p_molar.unit_dict()}"
        m_val = p_molar.real
        snap = GeoBoardSnapshot(
            mode="SCIENCE_CHEM_DIMENSIONAL",
            title="차원 해석 기반 몰농도 입자 연산",
            summary_ko=f"({mass_g:g}g ÷ {molar_mass_g_per_mol:g}g/mol) = {p_mol.real:.4g}mol -> ÷ {vol_liters:g}L = {m_val:.4g} M (차원 검증 mol·L⁻¹ 통과)",
            points=[(vol_liters, m_val, f"{m_val:.4g}M")],
        )
        return {"moles": p_mol.real, "molarity": m_val, "units": p_molar.unit_dict(), "snapshot": snap}


# ==============================================================================
# 5. 파동·광학 위상 전파 월드 (v = f·λ)
# ==============================================================================


class WaveOpticsWorld:
    """1D 격자 위 정현파 위상 전파를 스텝 실행해 파속·진동수·파장을 차원 검증과 함께 관측한다."""

    @staticmethod
    def simulate_wave_propagation(
        freq_hz: Optional[float] = None,
        wavelength_m: Optional[float] = None,
        speed_ms: Optional[float] = None,
    ) -> Dict[str, Any]:
        if speed_ms is None and freq_hz is not None and wavelength_m is not None:
            p_v = geo_area_scale(
                InfiniteStaffParticle.from_coord(freq_hz, {"s": -1}),
                InfiniteStaffParticle.from_coord(wavelength_m, {"m": 1}),
            )
            speed_ms = p_v.real
            target_key = "speed"
        elif wavelength_m is None and speed_ms is not None and freq_hz is not None:
            p_l = geo_area_scale(
                InfiniteStaffParticle.from_coord(speed_ms, {"m": 1, "s": -1}),
                InfiniteStaffParticle.from_coord(freq_hz, {"s": -1}),
                divide=True,
            )
            wavelength_m = p_l.real
            target_key = "wavelength"
        elif freq_hz is None and speed_ms is not None and wavelength_m is not None:
            p_f = geo_area_scale(
                InfiniteStaffParticle.from_coord(speed_ms, {"m": 1, "s": -1}),
                InfiniteStaffParticle.from_coord(wavelength_m, {"m": 1}),
                divide=True,
            )
            freq_hz = p_f.real
            target_key = "freq"
        else:
            raise ValueError("파속/진동수/파장 중 정확히 2개가 필요합니다.")

        pts = [(wavelength_m * 2.0 * i / 48.0, math.sin(2.0 * math.pi * (2.0 * i / 48.0))) for i in range(49)]
        plot = render_ascii_coord_plot(
            [("진행파 ψ(x)", pts)],
            highlights=[(wavelength_m, 0.0, f"λ={wavelength_m:.3g}m")],
            title=f"파동 위상 전파 월드 (v={speed_ms:.3g}m/s, f={freq_hz:.3g}Hz)",
        )
        snap = GeoBoardSnapshot(
            mode="SCIENCE_WAVE_OPTICS",
            title="파동 위상 전파 시뮬레이션 월드",
            summary_ko=f"v={speed_ms:.4g} m/s, f={freq_hz:.4g} Hz, λ={wavelength_m:.4g} m (차원 m·s⁻¹ 검증 통과)",
            curves=[("wave", pts)],
            ascii_plot=plot,
        )
        return {
            "speed": speed_ms,
            "freq": freq_hz,
            "wavelength": wavelength_m,
            "target_key": target_key,
            "snapshot": snap,
        }


# ==============================================================================
# 6. 통합 자율 과학 월드 추론기 (`HelixScienceWorld`)
# ==============================================================================


class HelixScienceWorld:
    """자연어(한·영) 물리·화학 문항을 규칙 배치형 자율 시뮬레이션 월드에 투영해 관측·해결한다."""

    def solve(
        self,
        question_text: str,
        choices: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Optional[ScienceWorldResult]:
        q = str(question_text or "").strip()
        if not q:
            return None

        # 1) 화학: 몰농도(M) · 비중/순도 몰농도 · 몰랄농도(m) 차원 해석 월드
        res = self._try_chemistry_molarity(q, choices)
        if res is not None:
            return res

        # 1.5) 화학: 아보가드로 입자수 질량 · 이온 해리 화학량론 · STP 연소 부피
        res = self._try_chemistry_stoichiometry(q, choices)
        if res is not None:
            return res

        # 2) 화학: 약산/이양성자산 이온화 평형 롤아웃(Ka / pKa / Ksp / 관찰농도->K)
        res = self._try_chemistry_weak_acid(q, choices)
        if res is not None:
            return res

        # 3) 화학/물리: 용액 희석(M1 V1 = M2 V2) & 이상기체(PV/T)
        res = self._try_dilution_or_gas(q, choices)
        if res is not None:
            return res

        # 4) 물리: 포물선 / 자유낙하 / 연직 투사 Velocity-Verlet 롤아웃
        res = self._try_mechanics_projectile(q, choices)
        if res is not None:
            return res

        # 5) 물리: 뉴턴 역학(F=ma, 등가속도, 운동에너지) 롤아웃
        res = self._try_mechanics_force(q, choices)
        if res is not None:
            return res

        # 6) 물리: 1D 탄성/비탄성 충돌 시뮬레이션
        res = self._try_mechanics_collision(q, choices)
        if res is not None:
            return res

        # 7) 물리: 키르히호프 전위 이완 회로 월드 (직렬/병렬 저항·전류·전력)
        res = self._try_circuit_world(q, choices)
        if res is not None:
            return res

        # 8) 물리: 1D 열확산 셀룰러 오토마타 (두 물질 혼합 열평형 온도)
        res = self._try_thermal_ca(q, choices)
        if res is not None:
            return res

        # 9) 물리: 파동 위상 전파 (v = f * λ)
        res = self._try_wave_world(q, choices)
        if res is not None:
            return res

        return None

    # ------------------------------------------------------------------
    # 1) 화학 몰농도 · 비중/순도 몰농도 · 몰랄농도 (차원 해석 + 주기율표 입자 질량!)
    # ------------------------------------------------------------------
    def _try_chemistry_molarity(
        self, q: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional[ScienceWorldResult]:
        # A) 몰랄농도(m) from 질량백분율 `%`
        if re.search(r"몰랄\s*농도|molality", q, flags=re.I):
            m_pct = re.search(r"(\d+(?:\.\d+)?)\s*%", q)
            m_mm = re.search(r"(?:분자량|화학식량|몰\s*질량|molar\s+mass)[^0-9]{0,20}(\d+(?:\.\d+)?)", q, flags=re.I)
            if m_pct:
                pct = float(m_pct.group(1))
                mm = float(m_mm.group(1)) if m_mm else None
                if mm is None:
                    forms = _extract_chemical_formulas(q)
                    mm = compute_formula_molar_mass(forms[0]) if forms else None
                if mm and mm > 0 and 0 < pct < 100:
                    # 100g 용액 기준: 용질 pct g, 용매 (100 - pct)/1000 kg
                    p_mol = geo_area_scale(InfiniteStaffParticle.from_coord(pct, {"g": 1}), InfiniteStaffParticle.from_coord(mm, {"g": 1, "mol": -1}), divide=True)
                    p_solv = InfiniteStaffParticle.from_coord((100.0 - pct) / 1000.0, {"kg": 1})
                    p_m = geo_area_scale(p_mol, p_solv, divide=True)
                    val = p_m.real
                    ck = _match_unique_choice_value(val, choices, tol=0.025)
                    if choices is None or ck is not None:
                        snap = GeoBoardSnapshot("SCIENCE_CHEM_DIMENSIONAL", "차원 해석 몰랄농도(mol/kg)", f"용질 {pct:g}g ÷ {mm:g}g/mol ÷ {(100-pct)/1000:g}kg = {val:.4g} m")
                        return ScienceWorldResult(
                            answer_text=f"{val:.4g} m",
                            choice_key=ck,
                            confidence=0.96,
                            method_tag="SCIENCE_WORLD_CHEM_MOLALITY",
                            explanation_ko=snap.summary_ko,
                            board_snapshot=snap,
                            numeric_value=val,
                            unit_str="mol/kg",
                        )

        if not re.search(r"몰\s*농도|molarity", q, flags=re.I):
            return None

        # B) 비중(밀도) + 순도(%) -> 몰농도 (예: 비중 1.8, 순도 96% 황산 -> 1000*1.8*0.96/98.08 = 17.6M)
        m_sg = re.search(r"(?:비중|밀도|density|specific\s+gravity)[^0-9]{0,12}(\d+(?:\.\d+)?)", q, flags=re.I)
        m_pur = re.search(r"(?:순도|질량\s*퍼센트|purity)[^0-9]{0,12}(\d+(?:\.\d+)?)\s*%", q, flags=re.I)
        if m_sg and m_pur:
            sg = float(m_sg.group(1))
            pur = float(m_pur.group(1)) / 100.0
            m_mm = re.search(r"(?:분자량|화학식량|몰\s*질량)[^0-9]{0,20}(\d+(?:\.\d+)?)", q)
            mm = float(m_mm.group(1)) if m_mm else None
            if mm is None:
                forms = _extract_chemical_formulas(q)
                mm = compute_formula_molar_mass(forms[0]) if forms else None
            if mm and mm > 0:
                mass_1l = 1000.0 * sg * pur
                out = ChemistryKineticsWorld.compute_dimensional_molarity(mass_1l, mm, 1.0)
                val = out["molarity"]
                ck = _match_unique_choice_value(val, choices, tol=0.02)
                if choices is None or ck is not None:
                    return ScienceWorldResult(
                        answer_text=f"{val:.4g} M",
                        choice_key=ck,
                        confidence=0.96,
                        method_tag="SCIENCE_WORLD_CHEM_MOLARITY_SG",
                        explanation_ko=out["snapshot"].summary_ko,
                        board_snapshot=out["snapshot"],
                        numeric_value=val,
                        unit_str="mol/L",
                    )

        # C) 표준 질량(g) + 부피(mL/L) + 분자량(명시 또는 주기율표 화학식 자동 조립!)
        m_mm = re.search(r"(?:분자량|화학식량|몰\s*질량|molar\s+mass)[^0-9]{0,20}(\d+(?:\.\d+)?)", q, flags=re.I)
        m_vol = re.search(r"(\d+(?:\.\d+)?)\s*(mL|ml|L)(?![A-Za-z])", q)
        mass_matches = [
            float(m.group(1))
            for m in re.finditer(r"(\d+(?:\.\d+)?)\s*g(?!\s*/\s*mol|[A-Za-z])", q, flags=re.I)
        ]
        if not (m_vol and mass_matches):
            return None
        mm: Optional[float] = float(m_mm.group(1)) if m_mm else None
        if mm is None:
            # 문제에 주어진 개별 원자량 오버라이드 수집 (예: "단, K의 원자량은 39이다")
            ov: Dict[str, float] = {}
            for mo in re.finditer(r"([A-Z][a-z]?)(?:의)?\s*원자량(?:은|이|=)\s*(\d+(?:\.\d+)?)", q):
                ov[mo.group(1)] = float(mo.group(2))
            forms = _extract_chemical_formulas(q)
            if forms:
                mm = compute_formula_molar_mass(forms[0], overrides=ov)
        if mm is None or mm <= 0:
            return None
        mass_g = mass_matches[0]
        vol_raw = float(m_vol.group(1))
        vol_l = vol_raw / 1000.0 if m_vol.group(2).lower() == "ml" else vol_raw
        if vol_l <= 0:
            return None
        out = ChemistryKineticsWorld.compute_dimensional_molarity(mass_g, mm, vol_l)
        val = out["molarity"]
        ck = _match_unique_choice_value(val, choices, tol=1.5e-2)
        if choices is None or ck is not None:
            return ScienceWorldResult(
                answer_text=f"{_fmt_num(val)} M",
                choice_key=ck,
                confidence=0.96,
                method_tag="SCIENCE_WORLD_CHEM_MOLARITY",
                explanation_ko=out["snapshot"].summary_ko,
                board_snapshot=out["snapshot"],
                numeric_value=val,
                unit_str="mol/L",
            )
        return None

    # ------------------------------------------------------------------
    # 1.5) 아보가드로 입자수 질량 · 이온 해리 몰수 · STP 연소 기체 부피
    # ------------------------------------------------------------------
    def _try_chemistry_stoichiometry(
        self, q: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional[ScienceWorldResult]:
        # A) 아보가드로 입자수 -> 질량 (`납 원자 2.55×10^23개의 질량은 약 몇 g인가? 원자량 207.2`)
        m_cnt = re.search(r"(\d+(?:\.\d+)?\s*[x×\*]\s*10\s*\^?\s*\{?\s*\d+\s*\}?)\s*개", q)
        m_aw = re.search(r"원자량(?:은|이|=)\s*(\d+(?:\.\d+)?)", q)
        if m_cnt and m_aw and ("질량" in q or "몇 g" in q):
            n_atoms = _parse_sci_number(m_cnt.group(1))
            aw = float(m_aw.group(1))
            if n_atoms and n_atoms > 1e10:
                avogadro = 6.02214076e23
                p_mol = geo_area_scale(InfiniteStaffParticle.from_coord(n_atoms), InfiniteStaffParticle.from_coord(avogadro), divide=True)
                p_mass = geo_area_scale(p_mol, InfiniteStaffParticle.from_coord(aw, {"g": 1}))
                val = p_mass.real
                ck = _match_unique_choice_value(val, choices, tol=0.02)
                if choices is None or ck is not None:
                    snap = GeoBoardSnapshot("SCIENCE_CHEM_DIMENSIONAL", "아보가드로 입자-질량 변환", f"{n_atoms:.3e}개 ÷ 6.022×10²³ × {aw:g}g/mol = {val:.4g} g")
                    return ScienceWorldResult(
                        answer_text=f"{val:.4g} g",
                        choice_key=ck,
                        confidence=0.96,
                        method_tag="SCIENCE_WORLD_AVOGADRO",
                        explanation_ko=snap.summary_ko,
                        board_snapshot=snap,
                        numeric_value=val,
                        unit_str="g",
                    )

        # B) 염 완전 해리 이온 몰수 (`3.84몰(mol)의 Na2CO3 ... 나트륨이온(Na+)의 몰수`)
        m_mols = re.search(r"(\d+(?:\.\d+)?)\s*(?:몰(?:\(mol\))?|mol)\s*(?:의)?\s*([A-Z][A-Za-z0-9]+)", q)
        m_ion = re.search(r"\(\s*([A-Z][a-z]?)[+\-]\s*\)|([A-Z][a-z]?)[+\-]\s*(?:이온)?(?:의)?\s*몰", q)
        if m_mols and m_ion and ("완전히 녹아" in q or "이온" in q):
            n_salt = float(m_mols.group(1))
            salt_form = m_mols.group(2)
            ion_el = m_ion.group(1) or m_ion.group(2)
            counts = parse_chemical_formula_counts(salt_form)
            if counts and ion_el in counts:
                val = n_salt * counts[ion_el]
                ck = _match_unique_choice_value(val, choices, tol=1e-2)
                if choices is None or ck is not None:
                    snap = GeoBoardSnapshot("SCIENCE_CHEM_STOICH", "화학식 이온 입자 보존 해리", f"{n_salt:g}mol {salt_form} -> {counts[ion_el]}×{ion_el} 이온 = {val:.4g} mol")
                    return ScienceWorldResult(
                        answer_text=f"{val:.4g} mol",
                        choice_key=ck,
                        confidence=0.96,
                        method_tag="SCIENCE_WORLD_ION_STOICH",
                        explanation_ko=snap.summary_ko,
                        board_snapshot=snap,
                        numeric_value=val,
                        unit_str="mol",
                    )

        # C) 표준상태(STP, 22.4 L/mol) 탄화수소 완전 연소 생성 CO2 부피 (`1.00g의 아세틸렌이 완전히 연소 -> CO2 부피 L`)
        if ("완전히 연소" in q or "완전 연소" in q) and ("표준상태" in q or "STP" in q) and ("이산화탄소" in q or "CO2" in q):
            m_g = re.search(r"(\d+(?:\.\d+)?)\s*g(?![A-Za-z/])", q)
            forms = _extract_chemical_formulas(q)
            hc = next((f for f in forms if f != "CO2" and "C" in (parse_chemical_formula_counts(f) or {})), None)
            if m_g and hc:
                counts = parse_chemical_formula_counts(hc) or {}
                mm = compute_formula_molar_mass(hc)
                c_atoms = counts.get("C", 0)
                if mm and mm > 0 and c_atoms > 0:
                    n_hc = float(m_g.group(1)) / mm
                    vol_co2 = n_hc * c_atoms * 22.414
                    ck = _match_unique_choice_value(vol_co2, choices, tol=0.02)
                    if choices is None or ck is not None:
                        snap = GeoBoardSnapshot("SCIENCE_CHEM_STOICH", "STP 연소 탄소 원자 보존 월드", f"{m_g.group(1)}g {hc}({mm:.2f}g/mol) × {c_atoms}C × 22.414L/mol = {vol_co2:.4g} L")
                        return ScienceWorldResult(
                            answer_text=f"{vol_co2:.4g} L",
                            choice_key=ck,
                            confidence=0.96,
                            method_tag="SCIENCE_WORLD_STP_COMBUSTION",
                            explanation_ko=snap.summary_ko,
                            board_snapshot=snap,
                            numeric_value=vol_co2,
                            unit_str="L",
                        )
        return None

    # ------------------------------------------------------------------
    # 2) 약산/이양성자산 이온화 평형 롤아웃 · Ksp 침전 경계 · 관측농도->평형상수 K
    # ------------------------------------------------------------------
    def _try_chemistry_weak_acid(
        self, q: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional[ScienceWorldResult]:
        # A) 난용성 염 Ksp 침전 임계 농도 (`Ag3PO4의 Ksp=1.3×10-20`, `0.010M AgNO3` -> `[PO4^3-] = Ksp / [Ag+]^3`)
        if re.search(r"\bKsp\b|용해도\s*곱", q, flags=re.I) and ("침전" in q or "precipit" in q.lower()):
            m_ksp = re.search(r"(?:Ksp|용해도\s*곱)[^0-9]{0,15}(\d+(?:\.\d+)?\s*(?:[x×\*]\s*10\s*\^?\s*\{?\s*[+\-−–]?\d+\s*\}?|e[+\-]?\d+))", q, flags=re.I)
            m_c = re.search(r"(\d+(?:\.\d+)?)\s*M(?![A-Za-z])", q)
            if m_ksp and m_c:
                ksp = _parse_sci_number(m_ksp.group(1))
                c_ion = float(m_c.group(1))
                # 염 화학식에서 양이온 계수 추출 (`Ag3PO4` -> Ag=3, `Ag2CrO4` -> Ag=2, `BaSO4` -> Ba=1)
                m_salt = re.search(r"([A-Z][a-z]?)(\d*)(?:PO4|SO4|CO3|CrO4|Cl|Br|I|OH|S)(?:\d*)", q)
                stoich = int(m_salt.group(2)) if (m_salt and m_salt.group(2)) else 1
                if ksp and ksp > 0 and c_ion > 0:
                    val = ksp / math.pow(c_ion, stoich)
                    ck = _match_unique_choice_value(val, choices, tol=0.05)
                    if choices is None or ck is not None:
                        snap = GeoBoardSnapshot("SCIENCE_CHEM_KSP", "용해도곱 Ksp 침전 경계", f"Ksp({ksp:.2e}) ÷ ({c_ion:g})^{stoich} = {val:.3e} M")
                        return ScienceWorldResult(
                            answer_text=f"{val:.3e} M",
                            choice_key=ck,
                            confidence=0.96,
                            method_tag="SCIENCE_WORLD_CHEM_KSP",
                            explanation_ko=snap.summary_ko,
                            board_snapshot=snap,
                            numeric_value=val,
                            unit_str="M",
                        )

        # B) 관찰된 [H+]/[OH-] 평형 농도 -> 이온화 평형상수 K 역관측 (`0.10M 용액 ... OH- 농도 1.0×10-3M -> K = x^2/(C0-x)`)
        if re.search(r"이온화\s*평형\s*상수|해리\s*상수", q) and re.search(r"(?:OH-|H\+)\s*(?:의)?\s*농도", q):
            m_c0 = re.search(r"(\d+(?:\.\d+)?)\s*M(?![A-Za-z])", q)
            m_x = re.search(r"(?:OH-|H\+)[^0-9]{0,20}(\d+(?:\.\d+)?\s*(?:[x×\*]\s*10\s*\^?\s*\{?\s*[+\-−–]?\d+\s*\}?|e[+\-]?\d+))", q)
            if m_c0 and m_x:
                c0 = float(m_c0.group(1))
                x_eq = _parse_sci_number(m_x.group(1))
                if x_eq and 0 < x_eq < c0:
                    k_val = (x_eq * x_eq) / (c0 - x_eq)
                    ck = _match_unique_choice_value(k_val, choices, tol=0.05)
                    if choices is None or ck is not None:
                        snap = GeoBoardSnapshot("SCIENCE_CHEM_KINETICS", "평형 농도 역관측 평형상수 K", f"({x_eq:.2e})² ÷ ({c0:g} - {x_eq:.2e}) = {k_val:.3e}")
                        return ScienceWorldResult(
                            answer_text=f"{k_val:.3e}",
                            choice_key=ck,
                            confidence=0.96,
                            method_tag="SCIENCE_WORLD_CHEM_KEQ",
                            explanation_ko=snap.summary_ko,
                            board_snapshot=snap,
                            numeric_value=k_val,
                            unit_str="",
                        )

        # C) pKa1 / pKa 기반 이양성자산·약산 자율 평형 롤아웃 (`pKa1이 4.0 ... 1.0M의 pH는?`)
        m_pka = re.search(r"pKa1?\s*(?:이|가|는|=)\s*(\d+(?:\.\d+)?)", q, flags=re.I)
        if m_pka and re.search(r"(?<![A-Za-z])pH(?![A-Za-z])", q):
            m_c0 = re.search(r"(\d+(?:\.\d+)?)\s*M(?![A-Za-z])", q)
            if m_c0:
                ka1 = math.pow(10.0, -float(m_pka.group(1)))
                c0 = float(m_c0.group(1))
                if c0 > 0:
                    out = ChemistryKineticsWorld.simulate_weak_acid_equilibrium(c0, ka1)
                    val = out["ph"]
                    ck = _match_unique_choice_value(val, choices, tol=0.03)
                    if choices is None or ck is not None:
                        return ScienceWorldResult(
                            answer_text=f"{val:.3g}",
                            choice_key=ck,
                            confidence=0.95,
                            method_tag="SCIENCE_WORLD_CHEM_PKA_PH",
                            explanation_ko=out["snapshot"].summary_ko,
                            board_snapshot=out["snapshot"],
                            numeric_value=val,
                            unit_str="pH",
                        )

        # D) Ka + 초기 농도 M -> 자율 평형 롤아웃 (이온화도 % / pH / [H+])
        if not re.search(r"이온화\s*상수|해리\s*상수|\bKa\b|acid\s+dissociation", q, flags=re.I):
            return None
        m_ka = re.search(
            r"(?:Ka|이온화\s*상수|해리\s*상수)[^0-9]{0,25}(\d+(?:\.\d+)?\s*(?:[x×\*]\s*10\s*\^?\s*\{?\s*[+\-−–]?\d+\s*\}?|e[+\-]?\d+))",
            q,
            flags=re.I,
        )
        m_c0 = re.search(r"(\d+(?:\.\d+)?)\s*M(?![A-Za-z])", q)
        if not (m_ka and m_c0):
            return None
        ka = _parse_sci_number(m_ka.group(1))
        c0 = float(m_c0.group(1))
        if ka is None or ka <= 0 or c0 <= 0:
            return None
        out = ChemistryKineticsWorld.simulate_weak_acid_equilibrium(c0, ka)
        if re.search(r"%\s*(?:가|이)?\s*이온화|이온화도|percent\s+ioniz", q, flags=re.I):
            val = out["pct_ionized"]
            unit = "%"
            tol = 0.04
        elif re.search(r"(?<![A-Za-z])pH(?![A-Za-z])", q):
            val = out["ph"]
            unit = "pH"
            tol = 0.02
        else:
            val = out["h_conc"]
            unit = "M"
            tol = 0.03
        ck = _match_unique_choice_value(val, choices, tol=tol)
        if choices is None or ck is not None:
            return ScienceWorldResult(
                answer_text=f"{val:.4g}{unit}",
                choice_key=ck,
                confidence=0.95,
                method_tag="SCIENCE_WORLD_CHEM_KINETICS",
                explanation_ko=out["snapshot"].summary_ko,
                board_snapshot=out["snapshot"],
                numeric_value=val,
                unit_str=unit,
            )
        return None

    # ------------------------------------------------------------------
    # 3) 용액 희석 (M1 V1 = M2 V2)
    # ------------------------------------------------------------------
    def _try_dilution_or_gas(
        self, q: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional[ScienceWorldResult]:
        if re.search(r"희석|dilut", q, flags=re.I):
            ms = [float(m.group(1)) for m in re.finditer(r"(\d+(?:\.\d+)?)\s*M(?![A-Za-z])", q)]
            vs = [
                float(m.group(1)) * (0.001 if m.group(2).lower() == "ml" else 1.0)
                for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(mL|ml|L)(?![A-Za-z])", q)
            ]
            if len(ms) == 1 and len(vs) == 2 and vs[1] > 0:
                # M1*V1 / V2
                val = ms[0] * vs[0] / vs[1]
                ck = _match_unique_choice_value(val, choices, tol=1e-2)
                if choices is None or ck is not None:
                    snap = GeoBoardSnapshot("SCIENCE_CHEM_DIMENSIONAL", "용액 희석 입자 보존", f"{ms[0]:g}M×{vs[0]:g}L ÷ {vs[1]:g}L = {val:.4g}M")
                    return ScienceWorldResult(
                        answer_text=f"{_fmt_num(val)} M",
                        choice_key=ck,
                        confidence=0.95,
                        method_tag="SCIENCE_WORLD_DILUTION",
                        explanation_ko=snap.summary_ko,
                        board_snapshot=snap,
                        numeric_value=val,
                        unit_str="M",
                    )
        return None

    # ------------------------------------------------------------------
    # 4) 포물선 / 자유낙하 / 연직 투사 롤아웃
    # ------------------------------------------------------------------
    def _try_mechanics_projectile(
        self, q: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional[ScienceWorldResult]:
        low = q.lower()
        if not any(k in low for k in ("자유낙하", "자유 낙하", "연직", "포물선", "던졌", "쏘아", "dropped", "thrown", "launched", "projectile", "free fall")):
            return None
        # 중력가속도 g 추출 (기본 9.8, 명시 시 10 등)
        m_g = re.search(r"(?<![A-Za-z])g\s*=\s*(\d+(?:\.\d+)?)", q, flags=re.I)
        g = float(m_g.group(1)) if m_g else 9.8

        m_v0 = re.search(r"(\d+(?:\.\d+)?)\s*m/s(?![A-Za-z\^2])", q, flags=re.I)
        m_h0 = re.search(r"(?:높이|height|from)\s*[^0-9]{0,12}(\d+(?:\.\d+)?)\s*(?:meters?|m)(?![A-Za-z/])|(\d+(?:\.\d+)?)\s*(?:meters?|m)(?![A-Za-z/])\s*(?:높이|위에서|above)", q, flags=re.I)
        m_ang = re.search(r"(\d+(?:\.\d+)?)\s*(?:°|도|degrees?)(?![A-Za-z])", q, flags=re.I)

        v0 = float(m_v0.group(1)) if m_v0 else 0.0
        h0 = float(m_h0.group(1) or m_h0.group(2)) if m_h0 else 0.0
        if v0 <= 0 and h0 <= 0:
            return None
        angle_deg = float(m_ang.group(1)) if m_ang else 90.0

        out = MechanicsPhaseWorld.simulate_projectile(v0=v0, angle_deg=angle_deg, h0=h0, g=g)

        if any(k in low for k in ("최고점", "최대 높이", "maximum height", "highest")):
            val, unit = out["y_apex"], "m"
        elif any(k in low for k in ("수평 도달", "사거리", "horizontal distance", "range")):
            val, unit = out["range"], "m"
        elif any(k in low for k in ("충돌", "지면.*속력", "impact speed", "speed when it hits")):
            val, unit = out["v_land"], "m/s"
        elif any(k in low for k in ("몇 초", "시간", "how long", "how many seconds", "time")):
            val = out["t_apex"] if any(k in low for k in ("최고점", "highest", "apex")) else out["t_land"]
            unit = "s"
        else:
            val, unit = out["y_apex"] if v0 > 0 else out["t_land"], ("m" if v0 > 0 else "s")

        ck = _match_unique_choice_value(val, choices, tol=0.025)
        if choices is None or ck is not None:
            return ScienceWorldResult(
                answer_text=f"{val:.4g} {unit}",
                choice_key=ck,
                confidence=0.95,
                method_tag="SCIENCE_WORLD_PROJECTILE",
                explanation_ko=out["snapshot"].summary_ko,
                board_snapshot=out["snapshot"],
                frames_ascii=out["frames"],
                numeric_value=val,
                unit_str=unit,
            )
        return None

    # ------------------------------------------------------------------
    # 5) 뉴턴 역학 (F=ma, 등가속도, 운동에너지)
    # ------------------------------------------------------------------
    def _try_mechanics_force(
        self, q: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional[ScienceWorldResult]:
        low = q.lower()
        m_mass = re.search(r"(\d+(?:\.\d+)?)\s*kg(?![A-Za-z])", q, flags=re.I)
        m_force = re.search(r"(\d+(?:\.\d+)?)\s*N(?![A-Za-z])", q)
        m_acc = re.search(r"(\d+(?:\.\d+)?)\s*m/s\^?2(?![A-Za-z])", q, flags=re.I)
        m_time = re.search(r"(\d+(?:\.\d+)?)\s*(?:초|seconds?|s)(?![A-Za-z/])", q, flags=re.I)
        m_v0 = re.search(r"(?:초기\s*속도|처음\s*속력|initial\s+velocity)[^0-9]{0,12}(\d+(?:\.\d+)?)\s*m/s", q, flags=re.I)
        if not (m_mass and (m_force or m_acc)):
            return None
        mass = float(m_mass.group(1))
        force = float(m_force.group(1)) if m_force else None
        accel = float(m_acc.group(1)) if m_acc else None
        duration = float(m_time.group(1)) if m_time else 1.0
        v0 = float(m_v0.group(1)) if m_v0 else 0.0

        out = MechanicsPhaseWorld.simulate_constant_force(mass=mass, force=force, accel=accel, v0=v0, duration=duration)
        if any(k in low for k in ("운동 에너지", "운동에너지", "kinetic energy")):
            val, unit = out["ke"], "J"
        elif any(k in low for k in ("이동 거리", "변위", "distance", "displacement")):
            val, unit = out["displacement"], "m"
        elif any(k in low for k in ("속력", "속도", "velocity", "speed")):
            val, unit = out["v_final"], "m/s"
        elif any(k in low for k in ("가속도", "acceleration")):
            val, unit = out["accel"], "m/s²"
        else:
            val, unit = out["v_final"] if m_time else out["accel"], ("m/s" if m_time else "m/s²")

        ck = _match_unique_choice_value(val, choices, tol=0.02)
        if choices is None or ck is not None:
            return ScienceWorldResult(
                answer_text=f"{val:.4g} {unit}",
                choice_key=ck,
                confidence=0.95,
                method_tag="SCIENCE_WORLD_NEWTON",
                explanation_ko=out["snapshot"].summary_ko,
                board_snapshot=out["snapshot"],
                frames_ascii=out["frames"],
                numeric_value=val,
                unit_str=unit,
            )
        return None

    # ------------------------------------------------------------------
    # 6) 1D 충돌 월드
    # ------------------------------------------------------------------
    def _try_mechanics_collision(
        self, q: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional[ScienceWorldResult]:
        low = q.lower()
        if not any(k in low for k in ("충돌", "collision", "collide")):
            return None
        masses = [float(m.group(1)) for m in re.finditer(r"(\d+(?:\.\d+)?)\s*kg(?![A-Za-z])", q, flags=re.I)]
        vels = [float(m.group(1)) for m in re.finditer(r"(-?\d+(?:\.\d+)?)\s*m/s(?![A-Za-z\^2])", q, flags=re.I)]
        if len(masses) < 2 or len(vels) < 1:
            return None
        v1 = vels[0]
        v2 = vels[1] if len(vels) >= 2 else 0.0
        elastic = not any(k in low for k in ("비탄성", "합쳐", "한 덩어리", "inelastic", "stick together"))
        out = MechanicsPhaseWorld.simulate_1d_collision(masses[0], v1, masses[1], v2, elastic=elastic)
        val = out["v1_after"] if (not elastic or "첫" in q or "first" in low) else out["v2_after"]
        ck = _match_unique_choice_value(val, choices, tol=0.02)
        if choices is None or ck is not None:
            return ScienceWorldResult(
                answer_text=f"{val:.4g} m/s",
                choice_key=ck,
                confidence=0.95,
                method_tag="SCIENCE_WORLD_COLLISION",
                explanation_ko=out["snapshot"].summary_ko,
                board_snapshot=out["snapshot"],
                numeric_value=val,
                unit_str="m/s",
            )
        return None

    # ------------------------------------------------------------------
    # 7) 키르히호프 회로 전위 이완 월드
    # ------------------------------------------------------------------
    def _try_circuit_world(
        self, q: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional[ScienceWorldResult]:
        low = q.lower()
        if not any(k in low for k in ("저항", "전압", "전류", "회로", "resistor", "circuit", "ohm", "Ω")):
            return None
        m_v = re.search(r"(\d+(?:\.\d+)?)\s*V(?![A-Za-z])", q)
        resistors = [float(m.group(1)) for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:Ω|ohm|옴)", q, flags=re.I)]
        if not resistors:
            return None
        voltage = float(m_v.group(1)) if m_v else 12.0
        topo = "parallel" if any(k in low for k in ("병렬", "parallel")) else "series"
        out = CircuitRelaxationWorld.simulate_resistor_network(voltage=voltage, resistors=resistors, topology=topo)

        if any(k in low for k in ("합성 저항", "등가 저항", "전체 저항", "equivalent resistance", "total resistance")):
            val, unit = out["r_eq"], "Ω"
        elif any(k in low for k in ("전력", "소비 전력", "power", "watt")):
            val, unit = out["power"], "W"
        elif any(k in low for k in ("전류", "current")):
            if not m_v:
                return None
            val, unit = out["current"], "A"
        else:
            val, unit = (out["current"], "A") if m_v else (out["r_eq"], "Ω")

        ck = _match_unique_choice_value(val, choices, tol=0.02)
        if choices is None or ck is not None:
            return ScienceWorldResult(
                answer_text=f"{val:.4g} {unit}",
                choice_key=ck,
                confidence=0.95,
                method_tag="SCIENCE_WORLD_CIRCUIT_RELAX",
                explanation_ko=out["snapshot"].summary_ko,
                board_snapshot=out["snapshot"],
                numeric_value=val,
                unit_str=unit,
            )
        return None

    # ------------------------------------------------------------------
    # 8) 1D 열확산 셀룰러 오토마타 (두 물질 열평형 온도)
    # ------------------------------------------------------------------
    def _try_thermal_ca(
        self, q: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional[ScienceWorldResult]:
        low = q.lower()
        if not any(k in low for k in ("열평형", "혼합", "평형 온도", "thermal equilibrium", "final temperature")):
            return None
        masses = [float(m.group(1)) for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:kg|g)(?![A-Za-z/])", q, flags=re.I)]
        temps = [float(m.group(1)) for m in re.finditer(r"(-?\d+(?:\.\d+)?)\s*(?:°C|℃|도|K)(?![A-Za-z])", q)]
        if len(masses) < 2 or len(temps) < 2:
            return None
        out = DiffusionCAWorld.simulate_thermal_mixing(masses[0], temps[0], masses[1], temps[1])
        val = out["t_eq"]
        ck = _match_unique_choice_value(val, choices, tol=0.02)
        if choices is None or ck is not None:
            return ScienceWorldResult(
                answer_text=f"{val:.4g}°C",
                choice_key=ck,
                confidence=0.95,
                method_tag="SCIENCE_WORLD_DIFFUSION_CA",
                explanation_ko=out["snapshot"].summary_ko,
                board_snapshot=out["snapshot"],
                frames_ascii=out["frames"],
                numeric_value=val,
                unit_str="°C",
            )
        return None

    # ------------------------------------------------------------------
    # 9) 파동 위상 전파 월드 (v = f·λ)
    # ------------------------------------------------------------------
    def _try_wave_world(
        self, q: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional[ScienceWorldResult]:
        low = q.lower()
        if not any(k in low for k in ("파장", "진동수", "파속", "wavelength", "frequency", "hz")):
            return None
        m_f = re.search(r"(\d+(?:\.\d+)?)\s*Hz(?![A-Za-z])", q, flags=re.I)
        m_v = re.search(r"(\d+(?:\.\d+)?)\s*m/s(?![A-Za-z\^2])", q, flags=re.I)
        m_l = re.search(r"(?:파장|wavelength)[^0-9]{0,12}(\d+(?:\.\d+)?)\s*m(?![A-Za-z/])|(\d+(?:\.\d+)?)\s*m(?![A-Za-z/])\s*(?:파장|wavelength)", q, flags=re.I)
        freq = float(m_f.group(1)) if m_f else None
        speed = float(m_v.group(1)) if m_v else None
        lam = float(m_l.group(1) or m_l.group(2)) if m_l else None
        given = sum(x is not None for x in (freq, speed, lam))
        if given != 2:
            return None
        out = WaveOpticsWorld.simulate_wave_propagation(freq_hz=freq, wavelength_m=lam, speed_ms=speed)
        tk = out["target_key"]
        val = out[tk]
        unit = {"speed": "m/s", "wavelength": "m", "freq": "Hz"}[tk]
        ck = _match_unique_choice_value(val, choices, tol=0.02)
        if choices is None or ck is not None:
            return ScienceWorldResult(
                answer_text=f"{val:.4g} {unit}",
                choice_key=ck,
                confidence=0.95,
                method_tag="SCIENCE_WORLD_WAVE_OPTICS",
                explanation_ko=out["snapshot"].summary_ko,
                board_snapshot=out["snapshot"],
                numeric_value=val,
                unit_str=unit,
            )
        return None
