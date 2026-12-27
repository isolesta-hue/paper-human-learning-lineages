r"""Sia 2.0 3대 완전 분리 국소 규칙 엔진 (`Tri-Rule Decoupled Dynamics`).

사용자 핵심 설계 철학:
  - 개별 교차점(뉴런)과 이동 신호(개미)는 '생각 로직'과 아무 상관이 없이 오직 정해진 국소 규칙대로만 작동한다.
  - 3가지 규칙은 서로 완전히 독립된 함수·상태로 분리되어 작동하며, 그 종합적 시공간 패턴 자체가 사고가 된다:
      1. `step_neuron_gates`: 다입력 가변 논리 게이트 뉴런 (8:2 E/I + 불응기 + 화학물질 모드 전환)
      2. `step_conway_homeostatic_ca`: 외부 입력을 전혀 보지 않는 콘웨이형 자발 항상성 CA (분기비 σ ≈ 1.0 자동 유지)
      3. `step_langton_signal_walkers`: 뉴런 규칙과 무관하게 교차점 스핀과 지형 경사를 따라 걷는 랭턴 개미 신호 보행자
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .memristor_lattice import MemristorLattice, OPPOSITE_DIR
from .neuromodulator_bus import GateModeParameters

# 3D 6방향(+x, -x, +y, -y, +z, -z) 직교 회전 테이블 (랭턴 개미 3D 확장)
TURN_RIGHT_3D = np.array([2, 3, 4, 5, 0, 1], dtype=np.int8)
TURN_LEFT_3D = np.array([5, 4, 1, 0, 3, 2], dtype=np.int8)
OPPOSITE_ARR = np.array(OPPOSITE_DIR, dtype=np.int8)


@dataclass
class WalkerPopulation:
    """격자 위를 독립 규칙으로 누비는 랭턴 개미형 정보 신호 패킷 집단."""

    positions: np.ndarray    # (W,) int32 현재 위치한 교차점 인덱스
    directions: np.ndarray   # (W,) int8  현재 이동 방향 (0..5)

    @classmethod
    def spawn_on_nodes(
        cls,
        seed_nodes: np.ndarray,
        num_walkers: int,
        rng: np.random.Generator,
        total_neurons: int,
    ) -> "WalkerPopulation":
        w = max(1, int(num_walkers))
        if seed_nodes.size > 0:
            pos = rng.choice(seed_nodes, size=w, replace=True).astype(np.int32)
        else:
            pos = rng.integers(0, total_neurons, size=w, dtype=np.int32)
        dirs = rng.integers(0, 6, size=w, dtype=np.int8)
        return cls(positions=pos, directions=dirs)


# ----------------------------------------------------------------------
# 규칙 1: 가변 논리 게이트 뉴런 소자 (Multi-Input Configurable Logic Gate)
# ----------------------------------------------------------------------


def step_neuron_gates(
    lattice: MemristorLattice,
    state: np.ndarray,
    mod_params: GateModeParameters,
    *,
    external_drive: np.ndarray | None = None,
    walker_ping: np.ndarray | None = None,
    record_exposure: bool = True,
) -> np.ndarray:
    """규칙 1: 각 교차점 뉴런이 6방향 입력과 현재 화학물질 게이트 성격에 따라 기계적으로 발화/불응한다.

    상태 전이:
      - 발화 중(`+1`) → 무조건 불응기(`-1`)
      - 불응기(`-1`)  → 휴지(`0`) 회복
      - 휴지(`0`)     → 화학물질 가변 게이트(`AND / OR / XOR / BALANCED`) 조건 충족 시 발화(`+1`)
    """
    nbr = lattice.neighbors  # (N, 6)
    # 이웃 j에서 나 i로 들어오는 유향 멤리스터 전도도 G[j, opposite(d)]
    incoming_g = lattice.conductance[nbr, OPPOSITE_ARR[None, :]]  # (N, 6)

    prev_firing = state == 1
    nbr_firing = prev_firing[nbr]  # (N, 6)
    nbr_exc = nbr_firing & lattice.excitatory_mask[nbr]
    nbr_inh = nbr_firing & lattice.inhibitory_mask[nbr]

    exc_sum = np.sum(incoming_g * nbr_exc.astype(np.float32), axis=-1)
    inh_sum = np.sum(incoming_g * nbr_inh.astype(np.float32), axis=-1)
    exc_count = np.sum(nbr_exc, axis=-1)

    # 화학물질에 따른 실시간 소자 종류 전환 (유선 배선 변경 0%!)
    coinc_bonus = np.float32(mod_params.and_coincidence_gain) * (exc_count >= 2).astype(np.float32)
    single_pen = np.float32(mod_params.and_single_penalty) * (exc_count == 1).astype(np.float32)
    xor_bonus = np.float32(mod_params.xor_novelty_gain) * (
        (exc_count == 1) | ((exc_count >= 1) & (inh_sum > 0.05))
    ).astype(np.float32)

    drive = exc_sum - np.float32(1.65) * inh_sum + coinc_bonus - single_pen + xor_bonus
    if external_drive is not None:
        drive = drive + external_drive.astype(np.float32)
    if walker_ping is not None:
        drive = drive + walker_ping.astype(np.float32)

    eff_thr = np.clip(
        lattice.node_threshold + np.float32(mod_params.threshold_bias),
        np.float32(0.30),
        np.float32(3.80),
    )

    next_state = np.zeros_like(state, dtype=np.int8)
    next_state[state == 1] = -1   # 절대 불응기 진입
    next_state[state == -1] = 0   # 휴지 회복
    resting = state == 0
    ignite = resting & (drive >= eff_thr)
    next_state[ignite] = 1

    # 채널 A (실시간 행동에 0% 영향인 순수 장노출 기록!)
    if record_exposure:
        lattice.record_activation(ignite, prev_firing_mask=prev_firing)

    return next_state


# ----------------------------------------------------------------------
# 규칙 2: 외부 입력 무관 콘웨이 생명게임형 자발 항상성 CA
# ----------------------------------------------------------------------


def step_conway_homeostatic_ca(
    lattice: MemristorLattice,
    state: np.ndarray,
    rng: np.random.Generator,
    *,
    allow_pacemaker: bool = True,
) -> np.ndarray:
    """규칙 2: 외부 입력을 일절 참조하지 않고, 오직 이웃 활성 밀도만으로 뉴런 자체의 흥분성(문턱)을 변화시킨다.

    - 고립(이웃 활성 0): 문턱 서서히 하강 (자발 기저 활동 유지 → 사멸 0%)
    - 적정 생존(이웃 활성 1~2): 기준 문턱으로 완만 복원 (혼돈의 가장자리 σ ≈ 1.0)
    - 과밀(이웃 활성 ≥3): 문턱 급상승 (콘웨이 과밀사 / 간질 발작 브레이크!)
    """
    alive_nbrs = np.sum(state[lattice.neighbors] == 1, axis=-1)
    thr = lattice.node_threshold

    overcrowded = alive_nbrs >= 3
    goldilocks = (alive_nbrs >= 1) & (alive_nbrs <= 2)
    isolated = (alive_nbrs == 0) & (state == 0)

    # 콘웨이형 자발 문턱 동역학
    thr = thr + np.float32(0.18) * overcrowded.astype(np.float32)
    thr = thr - np.float32(0.065) * isolated.astype(np.float32)
    thr = thr + np.float32(0.035) * goldilocks.astype(np.float32) * (
        np.float32(lattice.cfg.base_threshold) - thr
    )
    np.clip(thr, lattice.cfg.thr_min, lattice.cfg.thr_max, out=thr)
    lattice.node_threshold = thr.astype(np.float32)

    out_state = state
    # 완전 암흑(외부 자극 0)에서도 뇌가 영구 사멸하지 않도록 극심한 고립 교차점에서 희소 자발 점화(기저 뇌파)
    if allow_pacemaker:
        starved = (state == 0) & (thr <= np.float32(lattice.cfg.thr_min + 0.04))
        if np.any(starved):
            spont = starved & (rng.random(lattice.N) < 0.09)
            if np.any(spont):
                out_state = state.copy()
                out_state[spont] = 1
                lattice.node_threshold[spont] = np.float32(lattice.cfg.base_threshold)

    return out_state


# ----------------------------------------------------------------------
# 규칙 3: 랭턴 개미형 독립 신호 보행자 (Stigmergic Signal Walkers)
# ----------------------------------------------------------------------


def step_langton_signal_walkers(
    lattice: MemristorLattice,
    walkers: WalkerPopulation,
    mod_params: GateModeParameters,
    rng: np.random.Generator,
    *,
    record_exposure: bool = True,
) -> Tuple[WalkerPopulation, np.ndarray]:
    """규칙 3: 뉴런 논리 게이트와 무관한 독립 이동 규칙으로 정보 신호가 교차점 사이를 이동한다.

    - 현재 교차점의 스핀(`+1/-1`)에 따라 직교 우회전/좌회전 선호 방향을 선택하고,
      6방향 멤리스터 전도도 지형(`conductance`)의 경사를 반영해 다음 방향을 결정한다.
    - 지나간 교차점의 스핀을 뒤집고(`node_spin *= -1`), 채널 B(경로 누적 수)에 흔적을 기록한다.
    - 도착한 교차점에 미세한 신호 도달 자극(`walker_ping`)을 전달한다.
    """
    pos = walkers.positions
    dirs = walkers.directions
    W = pos.size
    walker_ping = np.zeros(lattice.N, dtype=np.float32)
    if W == 0:
        return walkers, walker_ping

    # 현재 교차점 스핀 기반 랭턴 선호 회전 방향 계산
    spins = lattice.node_spin[pos]  # (W,) in {-1, +1}
    pref_dir = np.where(spins > 0, TURN_RIGHT_3D[dirs], TURN_LEFT_3D[dirs])  # (W,)
    opp_dir = OPPOSITE_ARR[dirs]  # 직전 칸 즉시 유턴 억제

    # 6방향 지형 전도도 기반 경로 점수 산출 (W, 6)
    g_out = lattice.conductance[pos]  # (W, 6)
    scores = np.float32(mod_params.walker_terrain_beta) * np.log(g_out + np.float32(0.05))
    w_idx = np.arange(W)
    scores[w_idx, pref_dir] += np.float32(1.15)
    scores[w_idx, dirs] += np.float32(0.25)
    scores[w_idx, opp_dir] -= np.float32(0.85)

    # ACh 집중 모드면 최고 점수 경로를 정밀 추적, NE 탐색 모드면 확률적으로 새 길 개척!
    explore_mask = rng.random(W) < mod_params.walker_explore_prob
    chosen_dirs = np.argmax(scores, axis=-1).astype(np.int8)
    if np.any(explore_mask):
        sub_scores = scores[explore_mask]
        sub_scores = sub_scores - np.max(sub_scores, axis=-1, keepdims=True)
        probs = np.exp(np.clip(sub_scores, -20.0, 20.0))
        probs = probs / (np.sum(probs, axis=-1, keepdims=True) + 1e-12)
        exp_indices = np.where(explore_mask)[0]
        for row_i, wi in enumerate(exp_indices):
            chosen_dirs[wi] = np.int8(rng.choice(6, p=probs[row_i]))

    # 랭턴의 개미 스핀 반전 (유일한 교차점 스핀 토글)
    unique_pos = np.unique(pos)
    lattice.node_spin[unique_pos] *= np.int8(-1)

    # 채널 B 장노출 기록 (실시간 규칙 무간섭!)
    if record_exposure:
        lattice.record_walker_edge(pos, chosen_dirs)

    next_pos = lattice.neighbors[pos, chosen_dirs].astype(np.int32)
    # 도착 교차점에 신호 패킷 에너지 전달
    np.add.at(walker_ping, next_pos, np.float32(0.45))
    np.minimum(walker_ping, np.float32(1.35), out=walker_ping)

    return WalkerPopulation(positions=next_pos, directions=chosen_dirs), walker_ping
