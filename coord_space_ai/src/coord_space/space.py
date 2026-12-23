"""고정 크기(기본 20x20x20) 3차원 좌표계와 입자(토큰) 상태 관리 모듈."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

Vec3 = Tuple[float, float, float]


@dataclass
class Particle:
    """좌표계에 배치되는 단일 토큰(원자/입자) 표현."""

    pid: int
    token: str
    pos: List[float]
    vel: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    charge: float = 0.0
    mass: float = 1.0
    energy: float = 1.0
    metadata: Dict[str, float] = field(default_factory=dict)

    def distance_to(self, other: "Particle") -> float:
        dx = other.pos[0] - self.pos[0]
        dy = other.pos[1] - self.pos[1]
        dz = other.pos[2] - self.pos[2]
        return math.sqrt(dx * dx + dy * dy + dz * dz)


class CoordinateSpace:
    """고정 크기(bounds)의 3D 좌표계에서 입자의 배치·이동·결합·삭제를 관리한다."""

    def __init__(
        self,
        bounds: Tuple[int, int, int] = (20, 20, 20),
        damping: float = 0.85,
        bond_threshold: float = 3.0,
    ) -> None:
        self.bounds = bounds
        self.damping = damping
        self.bond_threshold = bond_threshold
        self.particles: Dict[int, Particle] = {}
        self._next_id = 0
        self.step_count = 0

    def add_particle(
        self,
        token: str,
        pos: Vec3,
        charge: float = 0.0,
        mass: float = 1.0,
        energy: float = 1.0,
        metadata: Optional[Dict[str, float]] = None,
    ) -> Particle:
        """좌표계에 새 입자를 배치하고 반환한다."""
        pid = self._next_id
        self._next_id += 1
        clamped = [
            max(0.0, min(float(self.bounds[i]), float(pos[i])))
            for i in range(3)
        ]
        p = Particle(
            pid=pid,
            token=token,
            pos=clamped,
            charge=charge,
            mass=max(1e-3, mass),
            energy=energy,
            metadata=dict(metadata) if metadata else {},
        )
        self.particles[pid] = p
        return p

    def remove_particle(self, pid: int) -> Optional[Particle]:
        """특정 ID의 입자를 좌표계에서 삭제한다."""
        return self.particles.pop(pid, None)

    def apply_forces(self, forces: Dict[int, Vec3], dt: float = 0.2) -> None:
        """각 입자에 계산된 힘(가속도)을 적분하여 위치와 속도를 갱신한다."""
        for pid, p in self.particles.items():
            fx, fy, fz = forces.get(pid, (0.0, 0.0, 0.0))
            ax = fx / p.mass
            ay = fy / p.mass
            az = fz / p.mass

            p.vel[0] = (p.vel[0] + ax * dt) * self.damping
            p.vel[1] = (p.vel[1] + ay * dt) * self.damping
            p.vel[2] = (p.vel[2] + az * dt) * self.damping

            for axis in range(3):
                nxt = p.pos[axis] + p.vel[axis] * dt
                limit = float(self.bounds[axis])
                if nxt < 0.0:
                    nxt = 0.0
                    p.vel[axis] *= -0.5
                elif nxt > limit:
                    nxt = limit
                    p.vel[axis] *= -0.5
                p.pos[axis] = nxt

        self.step_count += 1

    def get_bonds(self, threshold: Optional[float] = None) -> List[Tuple[int, int, float]]:
        """거리 임계값 이내에 있는 입자 쌍(분자 결합 관계)을 반환한다."""
        cutoff = self.bond_threshold if threshold is None else threshold
        items = list(self.particles.values())
        bonds: List[Tuple[int, int, float]] = []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                d = items[i].distance_to(items[j])
                if d <= cutoff:
                    bonds.append((items[i].pid, items[j].pid, d))
        return bonds

    def snapshot(self) -> Dict[str, object]:
        """현재 좌표계 상태를 직렬화 가능한 딕셔너리로 반환한다."""
        return {
            "step": self.step_count,
            "bounds": list(self.bounds),
            "particles": [
                {
                    "pid": p.pid,
                    "token": p.token,
                    "pos": [round(v, 4) for v in p.pos],
                    "charge": p.charge,
                    "mass": p.mass,
                }
                for p in self.particles.values()
            ],
            "bonds": [
                {"a": a, "b": b, "dist": round(d, 4)}
                for a, b, d in self.get_bonds()
            ],
        }
