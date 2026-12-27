r"""Sia 2.0 공유 3D 입체 멤리스터 뉴런 기판 (`MemristorLattice`).

핵심 구조:
  1. **조류형 3D 입체 핵(Avian Nuclei) + 포유류형 2×2×2 동일 타일 반복**:
     - 다축 좌표계 `(gx, gy, gz)`의 모든 교차점 `N = gx * gy * gz`에 뉴런 소자가 처음부터 존재한다.
     - 각 `2×2×2` 미니 타일은 흥분성 6개(75%) + 억제성 2개(25%)로 구성된 동일 범용 타일(Dale's Law).
     - 각 교차점은 6방향 직교 이웃(`+x, -x, +y, -y, +z, -z`)과 멤리스터 전도도 지형(`conductance[N, 6]`)으로 연결된다.
  2. **꿀벌 버섯체 희소 점화 (`k-WTA` Fixed Sparse Expansion)**:
     - 감각 입력 벡터를 고정 시드 무작위 투영(`0 params`)으로 전체 입체 격자에 쫙 펼친 뒤
       상위 `k%` 교차점만 점화해 단일 공유 기판 위 기억 간섭을 차단한다.
  3. **2채널 장노출 숫자 패턴 필름 (실시간 사고 중 행동 무영향!)**:
     - `activation_count[N]` (채널 A: 뉴런 활성화 누적, 상한 `exposure_cap`)
     - `traffic_count[N, 6]` (채널 B: 랭턴 개미 신호 통과 누적, 상한 `exposure_cap`)
     - 실시간 사이클 동안에는 규칙 1·2·3에 전혀 피드백을 주지 않아 고착화·폭주를 원천 차단한다.
  4. **사후 흙바닥 지형 침식 (`sculpt_terrain`, `0% Backprop` 3인자 도파민 가소성)**:
     - 사고 사이클이 끝난 뒤 도파민 스칼라 `DA ∈ [-1, +1]`가 방송될 때만,
       방금 기록된 2채널 장노출 흔적(자격 흔적)을 바탕으로 멤리스터 전도도 지형을 천천히 깎고 다듬는다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np


# 6방향 직교 단위 이동 벡터: (+x, -x, +y, -y, +z, -z)
DIR_OFFSETS_3D: Tuple[Tuple[int, int, int], ...] = (
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
)
OPPOSITE_DIR: Tuple[int, ...] = (1, 0, 3, 2, 5, 4)


@dataclass
class LatticeConfig:
    shape: Tuple[int, int, int] = (8, 8, 8)   # 기본 512 뉴런 (4GB PC 초고속 구동)
    sensory_dim: int = 16                     # 감각 입력 벡터 차원
    kwta_ratio: float = 0.08                  # 꿀벌 버섯체 희소 점화 비율 (~8%)
    exposure_cap: float = 24.0                # 2채널 장노출 누적 숫자 상한
    cond_min: float = 0.10                    # 멤리스터 전도도 하한
    cond_max: float = 2.80                    # 멤리스터 전도도 상한
    base_threshold: float = 1.22              # 뉴런 기본 발화 문턱 (자발 임계 평형점 σ ≈ 1.0)
    thr_min: float = 0.55                     # 콘웨이 고립 시 하한 문턱
    thr_max: float = 3.20                     # 콘웨이 과밀 시 상한 문턱
    seed: int = 2026

    @property
    def num_neurons(self) -> int:
        return int(self.shape[0] * self.shape[1] * self.shape[2])


class MemristorLattice:
    """단일 공유 3D 다축 좌표계 멤리스터 기판 및 2채널 장노출 필름."""

    def __init__(self, config: LatticeConfig | None = None) -> None:
        self.cfg = config or LatticeConfig()
        gx, gy, gz = self.cfg.shape
        N = self.cfg.num_neurons
        self.N = N
        rng = np.random.default_rng(self.cfg.seed)

        # 1) 6방향 토러스 이웃 인덱스 테이블 (N, 6) 및 역방향 수신 이웃 테이블
        self.neighbors = np.zeros((N, 6), dtype=np.int32)
        self.coords = np.zeros((N, 3), dtype=np.int32)
        for x in range(gx):
            for y in range(gy):
                for z in range(gz):
                    idx = (x * gy + y) * gz + z
                    self.coords[idx] = (x, y, z)
                    for d_i, (dx, dy, dz) in enumerate(DIR_OFFSETS_3D):
                        nx = (x + dx) % gx
                        ny = (y + dy) % gy
                        nz = (z + dz) % gz
                        self.neighbors[idx, d_i] = (nx * gy + ny) * gz + nz

        # 2) 포유류형 2×2×2 동일 범용 타일 반복: 6 흥분(75%) + 2 억제(25%)
        #    (x%2, y%2, z%2)가 (1,1,1) 또는 (0,1,1)이면 억제 뉴런(Interneuron)!
        cx, cy, cz = self.coords[:, 0] % 2, self.coords[:, 1] % 2, self.coords[:, 2] % 2
        self.inhibitory_mask = ((cy == 1) & (cz == 1)).astype(bool)
        self.excitatory_mask = ~self.inhibitory_mask

        # 3) 공유 멤리스터 전도도 지형 (N, 6): 초기 평균 1.0 + 미세 비대칭(자연 계곡 씨앗)
        self.conductance = np.clip(
            1.0 + rng.normal(0.0, 0.14, size=(N, 6)),
            self.cfg.cond_min,
            self.cfg.cond_max,
        ).astype(np.float32)

        # 4) 랭턴 개미용 교차점 스핀 상태 (+1 / -1): 빠른 사이클 상태(초기 기저 스핀 보관) 및 콘웨이 항상성 문턱
        self.base_spin = rng.choice(np.array([-1, 1], dtype=np.int8), size=N).astype(np.int8)
        self.node_spin = self.base_spin.copy()
        self.node_threshold = np.full(N, self.cfg.base_threshold, dtype=np.float32)

        # 5) 꿀벌 버섯체 고정 희소 감각 투영 (0 params 학습 — 불변 직교/희소 해시 확장!)
        raw_w = rng.standard_normal((self.cfg.sensory_dim, N)).astype(np.float32)
        # 각 뉴런이 감각 차원의 일부에만 반응하는 희소 수용장(50% 연결) + 단위 정규화
        mask = (rng.random((self.cfg.sensory_dim, N)) < 0.55).astype(np.float32)
        raw_w = raw_w * mask
        col_norm = np.sqrt(np.sum(raw_w * raw_w, axis=0, keepdims=True) + 1e-6)
        self.W_sensory = (raw_w / col_norm).astype(np.float32)
        # 비선형 조합 감각 확장용 2차 교차 특징(입력이 2개 이상 동시에 켜질 때 전용 교차점 자극!)
        self.sensory_bias = rng.uniform(-0.18, 0.18, size=N).astype(np.float32)

        # 6) 2채널 장노출 숫자 패턴 필름 (실시간 사고 중 행동에 0% 영향!)
        self.activation_count = np.zeros(N, dtype=np.float32)
        self.traffic_count = np.zeros((N, 6), dtype=np.float32)
        self.coactive_edge_count = np.zeros((N, 6), dtype=np.float32)

        # 통계
        self.total_sculpt_steps: int = 0

    def reset_exposure(self) -> None:
        """새 사고 사이클 시작 시 2채널 장노출 숫자 필름을 초기화한다 (공유 지형은 유지!)."""
        self.activation_count.fill(0.0)
        self.traffic_count.fill(0.0)
        self.coactive_edge_count.fill(0.0)

    def reset_fast_states(self) -> np.ndarray:
        """빠른 사이클 상태(뉴런 발화·불응 상태 및 랭턴 일시 스핀)를 초기화한다 (느린 공유 멤리스터 지형은 100% 유지!)."""
        self.node_spin = self.base_spin.copy()
        return np.zeros(self.N, dtype=np.int8)

    def encode_sensory_kwta(
        self,
        sensory_vec: np.ndarray,
        *,
        drive_strength: float = 2.4,
        kwta_ratio: float | None = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """꿀벌 버섯체 `k-WTA` 희소 확장: 감각 입력으로 상위 k% 교차점만 선명하게 깨운다."""
        u = np.asarray(sensory_vec, dtype=np.float32).reshape(-1)
        if u.size < self.cfg.sensory_dim:
            u = np.pad(u, (0, self.cfg.sensory_dim - u.size))
        elif u.size > self.cfg.sensory_dim:
            u = u[: self.cfg.sensory_dim]

        # 선형 투영 + 비선형 쌍선형(절댓값·부호 대칭 방지) 수용장 반응
        proj = (u @ self.W_sensory).astype(np.float32) + self.sensory_bias
        # L2 정규화 감각 크기 보존 (영벡터면 자극 0)
        u_norm = float(np.linalg.norm(u))
        if u_norm < 1e-8:
            return np.zeros(self.N, dtype=np.float32), np.array([], dtype=np.int32)

        ratio = self.cfg.kwta_ratio if kwta_ratio is None else float(kwta_ratio)
        k = max(4, min(self.N // 2, int(round(self.N * ratio))))
        top_idx = np.argpartition(proj, -k)[-k:]
        # 상위 k개만 양의 감각 구동력 부여 (나머지는 측면 억제로 0!)
        drive = np.zeros(self.N, dtype=np.float32)
        top_vals = proj[top_idx]
        v_min = float(np.min(top_vals))
        v_span = float(np.max(top_vals) - v_min) + 1e-6
        drive[top_idx] = (drive_strength * (0.65 + 0.35 * (top_vals - v_min) / v_span)).astype(np.float32)
        return drive, top_idx.astype(np.int32)

    def record_activation(self, firing_mask: np.ndarray, prev_firing_mask: np.ndarray | None = None) -> None:
        """채널 A (활성화 누적 수) 및 인접 동시발화(STDP 자격 흔적)를 상한 내에서 기록한다."""
        cap = np.float32(self.cfg.exposure_cap)
        self.activation_count = np.minimum(cap, self.activation_count + firing_mask.astype(np.float32))
        if prev_firing_mask is not None:
            # 직전 틱에 발화한 교차점 i → 이번 틱에 발화한 이웃 j (인과적 Pre→Post STDP 흔적!)
            pre = prev_firing_mask.astype(np.float32)[:, None]       # (N, 1)
            post_nbr = firing_mask[self.neighbors].astype(np.float32)  # (N, 6)
            self.coactive_edge_count = np.minimum(cap, self.coactive_edge_count + pre * post_nbr)

    def record_walker_edge(self, src_nodes: np.ndarray, dirs: np.ndarray) -> None:
        """채널 B (랭턴 개미 신호 통과 누적 수)를 상한 내에서 기록한다."""
        if src_nodes.size == 0:
            return
        cap = np.float32(self.cfg.exposure_cap)
        np.add.at(self.traffic_count, (src_nodes, dirs), 1.0)
        np.minimum(self.traffic_count, cap, out=self.traffic_count)

    def get_exposure_fingerprint(self, *, lateral_contrast: bool = True) -> np.ndarray:
        """2채널 장노출 숫자 패턴을 정규화된 2N 차원 지문 벡터 `[채널A(활성), 채널B(경로)]`로 반환한다.

        - `lateral_contrast=True` (기본): 망막·대뇌 피질의 측면 억제(Center-Surround) 원리대로
          균일 배경 안개(평균+0.35·표준편차)를 제거해 입력 고유의 봉우리·고속도로 능선만 선명히 추출한다.
        """
        cap = float(max(1.0, self.cfg.exposure_cap))
        ch_a = (self.activation_count / cap).astype(np.float32)
        ch_b = np.minimum(1.0, np.sum(self.traffic_count, axis=-1) / (2.0 * cap)).astype(np.float32)
        if lateral_contrast:
            thr_a = float(np.mean(ch_a) + 0.45 * np.std(ch_a))
            thr_b = float(np.mean(ch_b) + 0.45 * np.std(ch_b))
            ch_a = np.maximum(0.0, ch_a - thr_a).astype(np.float32)
            ch_b = np.maximum(0.0, ch_b - thr_b).astype(np.float32)
        return np.concatenate([ch_a, ch_b], axis=0).astype(np.float32)

    def sculpt_terrain(
        self,
        dopamine: float,
        *,
        lr: float = 0.06,
        decay_rate: float = 0.002,
    ) -> Dict[str, float]:
        """사후 흙바닥 지형 침식 (`0% Backprop` 3인자 도파민 가소성).

        - 사고 사이클이 끝난 뒤에만 호출된다.
        - 방금 기록된 개미 경로 흔적(`traffic_count`) + 인과적 STDP 흔적(`coactive_edge_count`)이
          있는 엣지의 멤리스터 전도도만 도파민 부호에 따라 강화(계곡 파기) 또는 감쇠(가지치기)한다.
        - 동시에 세로토닌 기반 약한 자연 평탄화(`decay_rate`)로 지형 고착화를 방지한다.
        """
        cap = float(max(1.0, self.cfg.exposure_cap))
        elig_walk = (self.traffic_count / cap).astype(np.float32)
        elig_stdp = (self.coactive_edge_count / cap).astype(np.float32)
        elig = (0.60 * elig_walk + 0.40 * elig_stdp).astype(np.float32)

        before = self.conductance.copy()
        da = float(np.clip(dopamine, -1.0, 1.0))
        if abs(da) > 1e-6:
            # 포화 방지 소프트 바운드: 상한 근처에서는 강화 둔화, 하한 근처에서는 감쇠 둔화
            if da > 0.0:
                headroom = (self.cfg.cond_max - self.conductance) / (self.cfg.cond_max - self.cfg.cond_min)
                delta = (lr * da) * elig * np.clip(headroom, 0.05, 1.0)
            else:
                floorroom = (self.conductance - self.cfg.cond_min) / (self.cfg.cond_max - self.cfg.cond_min)
                delta = (lr * da) * elig * np.clip(floorroom, 0.05, 1.0)
            self.conductance = np.clip(self.conductance + delta, self.cfg.cond_min, self.cfg.cond_max).astype(
                np.float32
            )

        # 느린 세로토닌 평탄화 (안 쓰는 낡은 잡음 흔적만 기준값 1.0 쪽으로 서서히 복원)
        if decay_rate > 0.0:
            unused = (elig < 0.02).astype(np.float32)
            self.conductance = np.clip(
                self.conductance + (decay_rate * unused) * (1.0 - self.conductance),
                self.cfg.cond_min,
                self.cfg.cond_max,
            ).astype(np.float32)

        self.total_sculpt_steps += 1
        diff = np.abs(self.conductance - before)
        return {
            "mean_conductance": round(float(np.mean(self.conductance)), 4),
            "std_conductance": round(float(np.std(self.conductance)), 4),
            "max_delta": round(float(np.max(diff)), 5),
            "active_elig_edges": int(np.sum(elig > 0.01)),
        }

    def terrain_stats(self) -> Dict[str, Any]:
        return {
            "shape": list(self.cfg.shape),
            "num_neurons": self.N,
            "excitatory_count": int(np.sum(self.excitatory_mask)),
            "inhibitory_count": int(np.sum(self.inhibitory_mask)),
            "mean_conductance": round(float(np.mean(self.conductance)), 4),
            "std_conductance": round(float(np.std(self.conductance)), 4),
            "mean_threshold": round(float(np.mean(self.node_threshold)), 4),
            "total_sculpt_steps": self.total_sculpt_steps,
        }
