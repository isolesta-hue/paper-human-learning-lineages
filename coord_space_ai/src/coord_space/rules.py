"""교체·조합 가능한 물리/수학 규칙 엔진 모듈."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple

from .space import CoordinateSpace, Vec3


class BaseRule(ABC):
    """좌표계 내 입자들 사이의 상호작용 규칙 인터페이스."""

    name: str = "base"

    @abstractmethod
    def compute_forces(self, space: CoordinateSpace) -> Dict[int, Vec3]:
        """현재 좌표계 상태를 받아 각 입자 ID별 힘 벡터 (fx, fy, fz)를 반환한다."""


class ElectromagneticRule(BaseRule):
    """쿨롱 법칙 유사 규칙: 같은 전하는 밀어내고, 반대 전하는 끌어당긴다."""

    name = "electromagnetic"

    def __init__(self, k: float = 2.0, softening: float = 0.5, min_dist: float = 1.2) -> None:
        self.k = k
        self.softening = softening
        self.min_dist = min_dist

    def compute_forces(self, space: CoordinateSpace) -> Dict[int, Vec3]:
        forces = {pid: [0.0, 0.0, 0.0] for pid in space.particles}
        items = list(space.particles.values())

        for i in range(len(items)):
            pi = items[i]
            for j in range(i + 1, len(items)):
                pj = items[j]
                dx = pj.pos[0] - pi.pos[0]
                dy = pj.pos[1] - pi.pos[1]
                dz = pj.pos[2] - pi.pos[2]
                dist_sq = dx * dx + dy * dy + dz * dz + self.softening
                dist = math.sqrt(dist_sq)

                # 반대 전하 -> 인력(+), 같은 전하 -> 척력(-)
                mag = -self.k * (pi.charge * pj.charge) / dist_sq

                # 너무 가까워져 겹치는 현상을 막기 위한 단거리 반발력(파울리 배타 유사)
                if dist < self.min_dist:
                    mag -= 3.0 * (self.min_dist - dist)

                fx = mag * (dx / dist)
                fy = mag * (dy / dist)
                fz = mag * (dz / dist)

                forces[pi.pid][0] += fx
                forces[pi.pid][1] += fy
                forces[pi.pid][2] += fz
                forces[pj.pid][0] -= fx
                forces[pj.pid][1] -= fy
                forces[pj.pid][2] -= fz

        return {pid: (v[0], v[1], v[2]) for pid, v in forces.items()}


class GravityRule(BaseRule):
    """만유인력 유사 규칙: 질량이 큰 핵심 토큰 주변으로 군집이 형성되도록 유도한다."""

    name = "gravity"

    def __init__(self, g: float = 0.4, softening: float = 1.0) -> None:
        self.g = g
        self.softening = softening

    def compute_forces(self, space: CoordinateSpace) -> Dict[int, Vec3]:
        forces = {pid: [0.0, 0.0, 0.0] for pid in space.particles}
        items = list(space.particles.values())

        for i in range(len(items)):
            pi = items[i]
            for j in range(i + 1, len(items)):
                pj = items[j]
                dx = pj.pos[0] - pi.pos[0]
                dy = pj.pos[1] - pi.pos[1]
                dz = pj.pos[2] - pi.pos[2]
                dist_sq = dx * dx + dy * dy + dz * dz + self.softening
                dist = math.sqrt(dist_sq)

                mag = self.g * (pi.mass * pj.mass) / dist_sq
                fx = mag * (dx / dist)
                fy = mag * (dy / dist)
                fz = mag * (dz / dist)

                forces[pi.pid][0] += fx
                forces[pi.pid][1] += fy
                forces[pi.pid][2] += fz
                forces[pj.pid][0] -= fx
                forces[pj.pid][1] -= fy
                forces[pj.pid][2] -= fz

        return {pid: (v[0], v[1], v[2]) for pid, v in forces.items()}


class HarmonicBondRule(BaseRule):
    """문장 내 인접 순서 토큰끼리 적정 거리(rest_length)를 유지하려는 탄성 규칙."""

    name = "harmonic_bond"

    def __init__(self, stiffness: float = 0.5, rest_length: float = 2.0) -> None:
        self.stiffness = stiffness
        self.rest_length = rest_length

    def compute_forces(self, space: CoordinateSpace) -> Dict[int, Vec3]:
        forces = {pid: [0.0, 0.0, 0.0] for pid in space.particles}
        ordered = sorted(space.particles.values(), key=lambda p: p.pid)

        for idx in range(len(ordered) - 1):
            pi = ordered[idx]
            pj = ordered[idx + 1]
            dx = pj.pos[0] - pi.pos[0]
            dy = pj.pos[1] - pi.pos[1]
            dz = pj.pos[2] - pi.pos[2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6

            mag = self.stiffness * (dist - self.rest_length)
            fx = mag * (dx / dist)
            fy = mag * (dy / dist)
            fz = mag * (dz / dist)

            forces[pi.pid][0] += fx
            forces[pi.pid][1] += fy
            forces[pi.pid][2] += fz
            forces[pj.pid][0] -= fx
            forces[pj.pid][1] -= fy
            forces[pj.pid][2] -= fz

        return {pid: (v[0], v[1], v[2]) for pid, v in forces.items()}


class RuleComposer:
    """여러 규칙에 가중치를 부여해 자유롭게 조합·교체하여 실행하는 엔진."""

    def __init__(self, weighted_rules: List[Tuple[BaseRule, float]]) -> None:
        self.weighted_rules = weighted_rules

    def step(self, space: CoordinateSpace, dt: float = 0.2) -> None:
        total: Dict[int, List[float]] = {pid: [0.0, 0.0, 0.0] for pid in space.particles}
        for rule, weight in self.weighted_rules:
            if weight == 0.0:
                continue
            rule_forces = rule.compute_forces(space)
            for pid, (fx, fy, fz) in rule_forces.items():
                total[pid][0] += fx * weight
                total[pid][1] += fy * weight
                total[pid][2] += fz * weight

        merged: Dict[int, Vec3] = {
            pid: (v[0], v[1], v[2]) for pid, v in total.items()
        }
        space.apply_forces(merged, dt=dt)

    def run(self, space: CoordinateSpace, steps: int = 30, dt: float = 0.2) -> None:
        for _ in range(steps):
            self.step(space, dt=dt)
