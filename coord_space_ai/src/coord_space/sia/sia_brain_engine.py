r"""Sia 2.0 닫힌 순환 두뇌 엔진 (`SiaBrainEngine`) & 아라 2.0 3계보 합체 어댑터 (`SiaReasoningCoreAdapter`).

핵심 순환 고리 (`0% Attention · 0% Softmax · 0% Backprop`):
  1. **감각 입력** → 꿀벌 버섯체 `k-WTA` 희소 점화 + 랭턴 개미 신호 패킷 발사
  2. **실시간 사고 사이클 (`n_ticks`)**:
     - 규칙 1(가변 논리 게이트) + 규칙 2(콘웨이 자발 항상성 CA) + 규칙 3(랭턴 개미 보행)
     - 2채널 장노출 필름(`활성화 누적`, `개미 경로 누적`)이 행동 규칙에 0% 간섭 없이 패턴 촬영
  3. **운동 출력 판독 & 패턴 연쇄 재귀 (`Attractor Loop`)**:
     - 2채널 장노출 지문 `φ ∈ ℝ^{2N}`으로 국소 운동 포트 출력 산출
     - 필요 시 `φ`가 국소 헤비안 연상 행렬(`W_assoc`)을 통해 다음 사이클의 내부 자극으로 되먹임(`A → B → C`)
  4. **사후 피드백 & 흙바닥 지형 침식 (`learn_step`)**:
     - 예측 오차 → 전역 도파민 스칼라 `DA ∈ {-1, +1}` 방송
     - 방금 찍힌 장노출 자격 흔적과 `DA`의 곱으로 **공유 멤리스터 지형**과 **국소 운동 시냅스**를 침식 학습!
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..ara.transformer_reasoning_core import ReasoningCoreOutput, ReasoningCoreProtocol
from .memristor_lattice import LatticeConfig, MemristorLattice
from .neuromodulator_bus import GateModeParameters, NeuromodulatorBus
from .tri_rule_dynamics import (
    WalkerPopulation,
    step_conway_homeostatic_ca,
    step_langton_signal_walkers,
    step_neuron_gates,
)


@dataclass
class SiaCycleReport:
    """시아 2.0 1회 사고 사이클 실행 및 관측 리포트."""

    dominant_mode: str
    num_ticks: int
    predicted_class: int
    motor_potentials: List[float]
    confidence_margin: float
    fingerprint: np.ndarray                 # (2N,) float32 2채널 장노출 지문
    mean_active_ratio: float                # 평균 동시 발화 뉴런 비율
    branching_ratio_sigma: float            # 평균 분기비 σ ≈ A_{t+1} / A_t
    unique_walker_nodes: int                # 개미 신호가 탐색한 고유 교차점 수
    active_ratio_trace: List[float] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "dominant_mode": self.dominant_mode,
            "num_ticks": int(self.num_ticks),
            "predicted_class": int(self.predicted_class),
            "motor_potentials": [round(float(v), 4) for v in self.motor_potentials],
            "confidence_margin": round(float(self.confidence_margin), 4),
            "mean_active_ratio": round(float(self.mean_active_ratio), 4),
            "branching_ratio_sigma": round(float(self.branching_ratio_sigma), 4),
            "unique_walker_nodes": int(self.unique_walker_nodes),
            "ch_a_active_nodes": int(np.sum(self.fingerprint[: len(self.fingerprint) // 2] > 0.0)),
            "ch_b_visited_nodes": int(np.sum(self.fingerprint[len(self.fingerprint) // 2 :] > 0.0)),
        }


class SiaBrainEngine:
    """시아 2.0 (`Sia-Next`): 자가재구성 뉴로모픽 가변 반도체 두뇌."""

    def __init__(
        self,
        *,
        lattice_config: LatticeConfig | None = None,
        num_classes: int = 4,
        seed: int = 2026,
    ) -> None:
        self.lattice = MemristorLattice(lattice_config or LatticeConfig(seed=seed))
        self.bus = NeuromodulatorBus()
        self.num_classes = max(2, int(num_classes))
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed + 101)

        # 국소 운동 출력 포트 시냅스 (0% Backprop — 3인자 도파민 국소 헤비안 가소성만 적용!)
        self.W_motor = np.zeros((self.num_classes, 2 * self.lattice.N), dtype=np.float32)

        # 패턴 연쇄 재귀용 국소 연상 기억 버퍼 (φ_pre → sensory_post, 1-스텝 국소 헤비안!)
        self._assoc_keys: List[np.ndarray] = []
        self._assoc_targets: List[np.ndarray] = []
        self._assoc_labels: List[str] = []

    def run_autonomous_criticality(
        self,
        *,
        n_ticks: int = 200,
        n_walkers: int = 24,
        initial_active_ratio: float = 0.10,
    ) -> Dict[str, Any]:
        """외부 입력 `0` 상태에서 3대 분리 규칙만으로 임계 생태계(사멸 0 · 폭발 0 · σ ≈ 1.0)를 검증한다."""
        self.lattice.reset_exposure()
        state = self.lattice.reset_fast_states()
        # 독립 사고 사이클 시작 시 피로 문턱만 기준 평형점으로 회복 (느린 멤리스터 지형 기억은 100% 유지!)
        self.lattice.node_threshold.fill(np.float32(self.lattice.cfg.base_threshold))
        init_k = max(4, int(round(self.lattice.N * initial_active_ratio)))
        seed_idx = self.rng.choice(self.lattice.N, size=init_k, replace=False).astype(np.int32)
        state[seed_idx] = 1
        walkers = WalkerPopulation.spawn_on_nodes(seed_idx, n_walkers, self.rng, self.lattice.N)
        mod_params = self.bus.compute_gate_params()

        active_counts: List[int] = []
        sigmas: List[float] = []
        prev_cnt = int(np.sum(state == 1))

        for _ in range(int(n_ticks)):
            walkers, ping = step_langton_signal_walkers(
                self.lattice, walkers, mod_params, self.rng, record_exposure=True
            )
            state = step_neuron_gates(
                self.lattice, state, mod_params, external_drive=None, walker_ping=ping, record_exposure=True
            )
            state = step_conway_homeostatic_ca(self.lattice, state, self.rng, allow_pacemaker=True)
            cur_cnt = int(np.sum(state == 1))
            active_counts.append(cur_cnt)
            if prev_cnt > 0:
                sigmas.append(float(cur_cnt) / float(prev_cnt))
            prev_cnt = cur_cnt

        ratios = [c / float(self.lattice.N) for c in active_counts]
        # 후반 안정 구간(워밍업 30틱 이후) 통계
        tail_ratios = ratios[min(30, len(ratios) // 3) :]
        tail_sigmas = sigmas[min(30, len(sigmas) // 3) :]
        return {
            "n_ticks": int(n_ticks),
            "extinction_ticks": int(sum(1 for c in active_counts if c == 0)),
            "explosion_ticks_gt45pct": int(sum(1 for r in ratios if r > 0.45)),
            "mean_active_ratio": round(float(np.mean(tail_ratios)), 4),
            "min_active_ratio": round(float(np.min(tail_ratios)), 4),
            "max_active_ratio": round(float(np.max(tail_ratios)), 4),
            "mean_branching_sigma": round(float(np.mean(tail_sigmas)) if tail_sigmas else 0.0, 4),
            "final_mean_threshold": round(float(np.mean(self.lattice.node_threshold)), 4),
        }

    def run_cycle(
        self,
        sensory_vec: np.ndarray,
        *,
        n_ticks: int = 18,
        inject_ticks: int = 4,
        n_walkers: int = 28,
        preset_mode: Optional[str] = None,
        deterministic_seed: Optional[int] = None,
    ) -> SiaCycleReport:
        """1회 사고 사이클 실행: 감각 k-WTA → 3대 분리 규칙 n_ticks → 2채널 장노출 지문 & 운동 판독."""
        if preset_mode is not None:
            self.bus.set_preset(preset_mode)
        mod_params: GateModeParameters = self.bus.compute_gate_params()

        # 입력별 재현성 확보를 위한 국소 RNG (deterministic_seed 지정 시 동일 입력→안정 패턴)
        if deterministic_seed is not None:
            cyc_rng = np.random.default_rng(int(deterministic_seed))
        else:
            u_bytes = np.asarray(sensory_vec, dtype=np.float32).tobytes()
            h = hashlib.sha256(u_bytes + mod_params.dominant_mode.encode("utf-8")).digest()
            cyc_rng = np.random.default_rng(int.from_bytes(h[:8], "little") % (2**32 - 1))

        self.lattice.reset_exposure()
        state = self.lattice.reset_fast_states()
        # 독립 사고 사이클 시작 시 피로 문턱만 기준 평형점으로 회복 (느린 멤리스터 지형 기억은 100% 유지!)
        self.lattice.node_threshold.fill(np.float32(self.lattice.cfg.base_threshold))

        # 1) 꿀벌 버섯체 희소 감각 자극 + 랭턴 개미 패킷 발사
        sens_drive, seed_nodes = self.lattice.encode_sensory_kwta(sensory_vec)
        walkers = WalkerPopulation.spawn_on_nodes(seed_nodes, n_walkers, cyc_rng, self.lattice.N)

        visited_nodes = set(int(i) for i in walkers.positions)
        active_trace: List[float] = []
        sigmas: List[float] = []
        prev_cnt = 0

        # 2) 실시간 사고 틱 (장노출 숫자는 기록만 할 뿐, 3대 규칙에 0% 간섭!)
        for t in range(max(1, int(n_ticks))):
            walkers, ping = step_langton_signal_walkers(
                self.lattice, walkers, mod_params, cyc_rng, record_exposure=True
            )
            visited_nodes.update(int(i) for i in walkers.positions)

            ext = sens_drive if t < inject_ticks else None
            state = step_neuron_gates(
                self.lattice, state, mod_params, external_drive=ext, walker_ping=ping, record_exposure=True
            )
            state = step_conway_homeostatic_ca(self.lattice, state, cyc_rng, allow_pacemaker=False)

            cur_cnt = int(np.sum(state == 1))
            active_trace.append(cur_cnt / float(self.lattice.N))
            if prev_cnt > 0:
                sigmas.append(float(cur_cnt) / float(prev_cnt))
            prev_cnt = cur_cnt

        # 3) 2채널 장노출 지문 추출 및 국소 운동 포트 판독
        fp = self.lattice.get_exposure_fingerprint()
        potentials = (self.W_motor @ fp).astype(np.float32)
        pred_cls = int(np.argmax(potentials))
        sorted_p = np.sort(potentials)
        margin = float(sorted_p[-1] - sorted_p[-2]) if len(sorted_p) >= 2 else float(sorted_p[-1])

        return SiaCycleReport(
            dominant_mode=mod_params.dominant_mode,
            num_ticks=int(n_ticks),
            predicted_class=pred_cls,
            motor_potentials=[float(v) for v in potentials],
            confidence_margin=margin,
            fingerprint=fp,
            mean_active_ratio=float(np.mean(active_trace)) if active_trace else 0.0,
            branching_ratio_sigma=float(np.mean(sigmas)) if sigmas else 1.0,
            unique_walker_nodes=len(visited_nodes),
            active_ratio_trace=active_trace,
        )

    def learn_step(
        self,
        sensory_vec: np.ndarray,
        target_class: int,
        *,
        n_ticks: int = 18,
        lr_motor: float = 0.14,
        lr_terrain: float = 0.05,
        sculpt_terrain: bool = True,
    ) -> Dict[str, Any]:
        """`0% Backprop · 0% Attention` 3인자 도파민 국소 학습 1스텝.

        1) 실시간 사고 사이클 실행 (장노출 필름만 기록, 폭주 0%)
        2) 예측 적중/오차 → 전역 도파민 스칼라 `DA ∈ {+1, -1}` 방송
        3) 사후 흙바닥 멤리스터 지형 침식 + 국소 운동 포트 3인자 헤비안 갱신!
        """
        rep = self.run_cycle(sensory_vec, n_ticks=n_ticks)
        tgt = int(target_class)
        correct = rep.predicted_class == tgt
        da = 1.0 if correct else -1.0
        self.bus.broadcast_dopamine(da)
        mod_params = self.bus.compute_gate_params()

        # 사후 흙바닥 지형 침식
        sculpt_info = (
            self.lattice.sculpt_terrain(da, lr=lr_terrain, decay_rate=mod_params.terrain_decay_rate)
            if sculpt_terrain
            else {}
        )

        # 국소 3인자 운동 포트 헤비안 갱신 (역전파 0%!)
        fp = rep.fingerprint
        fp_nrm = fp / (float(np.linalg.norm(fp)) + 1e-6)
        if not correct:
            self.W_motor[tgt] += np.float32(lr_motor) * fp_nrm
            # 오답 클래스가 실제로 양의 활성 반응을 보였을 때만 억제 (무관한 타 기억 침해 방지!)
            if rep.motor_potentials[rep.predicted_class] > 0.0:
                self.W_motor[rep.predicted_class] -= np.float32(0.75 * lr_motor) * fp_nrm
        else:
            if rep.confidence_margin < 0.35:
                self.W_motor[tgt] += np.float32(0.25 * lr_motor) * fp_nrm

        # 시냅스 노름 상한 정규화 (발산 방지)
        row_norms = np.linalg.norm(self.W_motor, axis=-1, keepdims=True)
        too_big = row_norms > 5.0
        if np.any(too_big):
            self.W_motor = np.where(too_big, self.W_motor * (5.0 / (row_norms + 1e-8)), self.W_motor).astype(
                np.float32
            )

        return {
            "correct": bool(correct),
            "predicted_class": rep.predicted_class,
            "target_class": tgt,
            "dopamine": da,
            "confidence_margin": round(rep.confidence_margin, 4),
            "sculpt": sculpt_info,
        }

    def learn_association(self, sensory_pre: np.ndarray, sensory_post: np.ndarray, label_post: str) -> None:
        """국소 1-스텝 헤비안 연상 등록 (`패턴 A 장노출 지문 → 개념 B 내부 감각 자극`)."""
        rep = self.run_cycle(sensory_pre, n_ticks=14)
        fp = rep.fingerprint
        fp_unit = (fp / (float(np.linalg.norm(fp)) + 1e-6)).astype(np.float32)
        self._assoc_keys.append(fp_unit)
        self._assoc_targets.append(np.asarray(sensory_post, dtype=np.float32).copy())
        self._assoc_labels.append(str(label_post))

    def think_chain(
        self,
        sensory_start: np.ndarray,
        *,
        steps: int = 3,
        n_ticks: int = 14,
    ) -> List[Dict[str, Any]]:
        """패턴 연쇄 재귀 (Attractor Thought Chain): `A`의 장노출 패턴이 내부 되먹임으로 `B → C`를 연쇄 점화한다."""
        chain: List[Dict[str, Any]] = []
        cur_vec = np.asarray(sensory_start, dtype=np.float32)
        for st in range(max(1, int(steps))):
            rep = self.run_cycle(cur_vec, n_ticks=n_ticks)
            fp = rep.fingerprint
            fp_unit = fp / (float(np.linalg.norm(fp)) + 1e-6)

            next_label = ""
            best_sim = -1.0
            next_vec = cur_vec
            if self._assoc_keys:
                sims = [float(np.dot(fp_unit, k)) for k in self._assoc_keys]
                best_i = int(np.argmax(sims))
                best_sim = sims[best_i]
                next_label = self._assoc_labels[best_i]
                next_vec = self._assoc_targets[best_i]

            chain.append(
                {
                    "step": st,
                    "predicted_class": rep.predicted_class,
                    "evoked_next_label": next_label,
                    "attractor_cosine": round(best_sim, 4),
                    "mean_active_ratio": round(rep.mean_active_ratio, 4),
                }
            )
            cur_vec = next_vec
        return chain

    def sleep_consolidate(self, *, steps: int = 4) -> Dict[str, Any]:
        """세로토닌 수면 정리 모드: 약한 잡음 흔적만 평탄화하고 강한 기억 고속도로는 보존한다."""
        prev_state = self.bus.state
        self.bus.set_preset("sleep")
        mod_params = self.bus.compute_gate_params()
        self.lattice.reset_exposure()
        info: Dict[str, Any] = {}
        for _ in range(max(1, int(steps))):
            info = self.lattice.sculpt_terrain(0.0, lr=0.0, decay_rate=mod_params.terrain_decay_rate)
        self.bus.state = prev_state
        return info

    def save_npz(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            shape=np.array(self.lattice.cfg.shape, dtype=np.int32),
            sensory_dim=np.array([self.lattice.cfg.sensory_dim], dtype=np.int32),
            num_classes=np.array([self.num_classes], dtype=np.int32),
            seed=np.array([self.seed], dtype=np.int32),
            conductance=self.lattice.conductance,
            base_spin=self.lattice.base_spin,
            node_spin=self.lattice.node_spin,
            node_threshold=self.lattice.node_threshold,
            W_motor=self.W_motor,
        )
        return p

    @classmethod
    def load_npz(cls, path: str | Path) -> "SiaBrainEngine":
        with np.load(path, allow_pickle=False) as z:
            shape = tuple(int(v) for v in z["shape"])
            cfg = LatticeConfig(shape=shape, sensory_dim=int(z["sensory_dim"][0]), seed=int(z["seed"][0]))
            eng = cls(lattice_config=cfg, num_classes=int(z["num_classes"][0]), seed=int(z["seed"][0]))
            eng.lattice.conductance = np.asarray(z["conductance"], dtype=np.float32).copy()
            if "base_spin" in z.files:
                eng.lattice.base_spin = np.asarray(z["base_spin"], dtype=np.int8).copy()
            eng.lattice.node_spin = np.asarray(z["node_spin"], dtype=np.int8).copy()
            eng.lattice.node_threshold = np.asarray(z["node_threshold"], dtype=np.float32).copy()
            eng.W_motor = np.asarray(z["W_motor"], dtype=np.float32).copy()
        return eng


# ----------------------------------------------------------------------
# 3계보 합체 어댑터: Sia 2.0 격자 두뇌를 Ara 2.0 파동장 몸통에 핫스왑 장착!
# ----------------------------------------------------------------------


class SiaReasoningCoreAdapter(ReasoningCoreProtocol):
    """Sia 2.0 뉴로모픽 격자 두뇌를 Ara 2.0 (`AraHybridEngine`)의 사고 코어로 장착하는 공식 어댑터.

    - Pass 0: `ACh` 집중(AND) 또는 균형 모드로 다미 파동장 압축 입자를 시아 3D 격자에 주입해 사고 패턴 생성.
    - Pass 1 (아라 `180° ANC` 모순 반성 시): `steering_particle`을 감지해 자동으로 시아의 무선
      **노르에피네프린(`NE` 놀람·탐색)**을 급상승시켜 `XOR_NOVELTY` 탐색 모드로 재추론!
    """

    core_name = "sia_2_neuromorphic_lattice_asic"
    core_kind = "sia_bio_derivative"

    def __init__(self, sia_engine: SiaBrainEngine, *, d_model: int = 128, n_ticks: int = 16) -> None:
        self.sia = sia_engine
        self.d_model = int(d_model)
        self.n_ticks = int(n_ticks)
        rng = np.random.default_rng(self.sia.seed + 777)
        s_dim = self.sia.lattice.cfg.sensory_dim
        fp_dim = 2 * self.sia.lattice.N
        # 직교 입자→감각 압축 & 2채널 장노출 지문→입자 복원 브리지
        self.W_p2s = (rng.standard_normal((self.d_model, s_dim)) / np.sqrt(self.d_model)).astype(np.float32)
        self.W_fp2p = (rng.standard_normal((fp_dim, self.d_model)) / np.sqrt(fp_dim)).astype(np.float32)

    def reason(
        self,
        particles: np.ndarray,
        *,
        causal: bool = False,
        steering_particle: Optional[np.ndarray] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ReasoningCoreOutput:
        p_in = np.asarray(particles, dtype=np.float32)
        if p_in.ndim == 1:
            p_in = p_in[None, :]

        # Ara가 180° ANC 반성 신호(steering)를 보내면 시아 무선 화학물질 NE(놀람·탐색) 자동 발동!
        if steering_particle is not None:
            self.sia.bus.broadcast_surprise(0.95)
            mean_p = (np.mean(p_in, axis=0) + 0.5 * np.asarray(steering_particle, dtype=np.float32)).astype(np.float32)
        else:
            self.sia.bus.set_preset("focus")
            mean_p = np.mean(p_in, axis=0).astype(np.float32)

        sensory = (mean_p @ self.W_p2s).astype(np.float32)
        rep = self.sia.run_cycle(sensory, n_ticks=self.n_ticks)
        delta_p = (rep.fingerprint @ self.W_fp2p).astype(np.float32)
        out_p = (p_in + np.float32(0.25) * delta_p[None, :]).astype(np.float32)
        summary = np.mean(out_p, axis=0).astype(np.float32)

        return ReasoningCoreOutput(
            core_name=self.core_name,
            core_kind=self.core_kind,
            output_particles=out_p,
            summary_particle=summary,
            attention_entropy=0.0,
            top_attended_slots=[0, 1, 2][: out_p.shape[0]],
            response_text="",
            extra={
                "sia_dominant_mode": rep.dominant_mode,
                "sia_mean_active_ratio": round(rep.mean_active_ratio, 4),
                "sia_unique_walker_nodes": rep.unique_walker_nodes,
                "sia_branching_sigma": round(rep.branching_ratio_sigma, 4),
                "neuromodulators": self.sia.bus.state.to_dict(),
                "has_steering": steering_particle is not None,
            },
        )
