r"""Stage 3A: 언어 + 24×24 좌표 시뮬레이션 동시 입력 엔진 · 다중 관계 · 다중 관점 · 기다림/참을성 제어기 (`story_world_2d.py`).

핵심 구현 3축:
  1. **`StoryWorld2D` (아스키 아트 0%, 순수 수치 `6 × 24 × 24` 공간장 + 한국어 동화 문장 자동 동시 생성)**:
     - 캐릭터 위치 `(x, y)`, 소유 물건 위치, 8대 랜드마크 지형, 이동 궤적, 감정 극성장(`+1/-1`), 인과 상호작용 지점을
       실제 `24×24` 좌표 텐서로 자동 렌더링하면서 동시에 한국어 문장과 0-BP 다중 관계(`location`, `possession`,
       `emotion`, `cause`, `moral`)를 `HelixUnifiedAgent`에 교차 바인딩한다.
  2. **2D FFT 파동 교차 모달 바인딩 (`project_grid_to_wave`)**:
     - `24×24` 공간장의 2차원 푸리에 스펙트럼을 Helix의 `wave_dim=256` 복소 파동 공간에 사영해
       언어 기억과 좌표 시뮬레이션 상태의 교차 일관성을 검증한다.
  3. **`PatienceController` (사용자 질문 #6: 인간의 기다림과 참을성의 공학 구현)**:
     - **인식적 참을성(Epistemic Patience)**: 이야기가 전개 중이거나 불확실성(`H_norm`, `p_unknown`)이 높을 때
       성급한 추측(환각 손실 `-1.5`)을 억제하고 `WAIT_FOR_EVIDENCE`를 선택해 결정적 단서 이후 응답!
     - **시간적 참을성(Temporal Patience)**: `24×24` 좌표 물리에서 움직이는 목표(과일/배/공)를
       지금 당장 성급히 잡으려다 놓치는 대신(`reward=0`), 미래 궤적을 예측 롤아웃해
       할인 보상 $\gamma^k \cdot R_{\text{catch}} > 0$ 이 최대화되는 정확한 시점까지 `WAIT` 후 포착!
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..agent.unified_agent import HelixUnifiedAgent
from ..dna_vault.acoustic_wave_memory import _unit_phase_from_seed


LANDMARK_COORDS_24: Dict[str, Tuple[int, int]] = {
    "숲": (4, 4),
    "집": (5, 19),
    "강": (12, 5),
    "성": (20, 4),
    "동굴": (20, 19),
    "정원": (9, 17),
    "마을": (12, 13),
    "산": (18, 11),
}

EMOTION_VALENCE: Dict[str, float] = {
    "기쁨": +1.0,
    "행복": +1.0,
    "감사": +0.9,
    "자부심": +0.8,
    "안도": +0.7,
    "슬픔": -0.9,
    "두려움": -1.0,
    "분노": -0.8,
    "놀람": +0.2,
    "후회": -0.7,
}


def nearest_landmark_24(x: float, y: float) -> str:
    """24×24 연속 좌표 `(x, y)`에서 가장 가까운 이야기 지형 랜드마크를 반환한다."""
    best_name = "마을"
    best_d2 = 1e9
    for name, (lx, ly) in LANDMARK_COORDS_24.items():
        d2 = (x - lx) ** 2 + (y - ly) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_name = name
    return best_name


def project_grid_to_wave(grid: np.ndarray, wave_dim: int = 256, seed: int = 42) -> np.ndarray:
    """`(C, 24, 24)` 2D 공간 좌표장을 2D FFT + 결정론 복소 사영으로 `wave_dim` 파동장(`L2=1`)에 매핑한다."""
    arr = np.asarray(grid, dtype=np.float32)
    # 채널별 2D FFT 스펙트럼 저주파 핵심 8×8 추출 -> 고정 직교 위상 사영 (0% Attention!)
    spec = np.fft.fft2(arr, axes=(-2, -1))
    low = spec[:, :4, :4].reshape(-1).astype(np.complex64)  # C * 16 복소 성분
    rng = np.random.default_rng(seed + 2424)
    angles = rng.uniform(0.0, 2.0 * math.pi, size=(wave_dim, low.shape[0])).astype(np.float32)
    proj = np.exp(1j * angles).astype(np.complex64)
    w = (proj @ low).astype(np.complex64)
    n = float(np.sqrt(np.sum(np.abs(w) ** 2))) + 1e-8
    return (w / n).astype(np.complex64)


@dataclass
class CharacterState2D:
    name: str
    x: float
    y: float
    prev_x: float
    prev_y: float
    possession: Optional[str] = None
    emotion: str = "안도"


class StoryWorld2D:
    """언어 문장과 `6 × 24 × 24` 공간 좌표장을 동시에 자동 생성하는 동화 시뮬레이터."""

    def __init__(self, size: int = 24) -> None:
        self.size = int(size)
        self.characters: Dict[str, CharacterState2D] = {}
        self.last_interaction_xy: Optional[Tuple[float, float]] = None
        self.history_frames: List[Dict[str, Any]] = []

    def place_character(
        self,
        name: str,
        landmark: str,
        possession: Optional[str] = None,
        emotion: str = "안도",
    ) -> Tuple[str, np.ndarray]:
        lx, ly = LANDMARK_COORDS_24[landmark]
        self.characters[name] = CharacterState2D(
            name=name, x=float(lx), y=float(ly), prev_x=float(lx), prev_y=float(ly),
            possession=possession, emotion=emotion,
        )
        grid = self.render_scene_tensor()
        sent = f"{name}는 {landmark}에 있었고" + (f" {possession}을 가지고 있었으며" if possession else "") + f" 기분은 {emotion} 상태였다."
        self.history_frames.append({"event": "place", "name": name, "landmark": landmark, "sentence": sent})
        return sent, grid

    def move_character(
        self,
        name: str,
        new_landmark: str,
        new_emotion: Optional[str] = None,
        cause: Optional[str] = None,
    ) -> Tuple[str, np.ndarray]:
        ch = self.characters[name]
        ch.prev_x, ch.prev_y = ch.x, ch.y
        nx, ny = LANDMARK_COORDS_24[new_landmark]
        ch.x, ch.y = float(nx), float(ny)
        if new_emotion is not None:
            ch.emotion = new_emotion
        self.last_interaction_xy = (ch.x, ch.y)
        grid = self.render_scene_tensor()
        sent = f"{name}는 {new_landmark}로 이동했다."
        if cause:
            sent += f" 이유는 {cause} 때문이었다."
        if new_emotion:
            sent += f" 그래서 {new_emotion}을 느꼈다."
        self.history_frames.append({"event": "move", "name": name, "landmark": new_landmark, "sentence": sent})
        return sent, grid

    def transfer_item(
        self,
        giver: str,
        receiver: str,
        item: str,
        receiver_emotion: str = "감사",
    ) -> Tuple[str, np.ndarray]:
        cg = self.characters[giver]
        cr = self.characters[receiver]
        cg.possession = None
        cr.possession = item
        cr.emotion = receiver_emotion
        self.last_interaction_xy = ((cg.x + cr.x) * 0.5, (cg.y + cr.y) * 0.5)
        grid = self.render_scene_tensor()
        sent = f"{giver}가 {receiver}에게 {item}을 건네주자 {receiver}는 {receiver_emotion}을 느꼈다."
        self.history_frames.append({"event": "transfer", "giver": giver, "receiver": receiver, "item": item, "sentence": sent})
        return sent, grid

    def render_scene_tensor(self) -> np.ndarray:
        """현재 동화 장면의 `6 × 24 × 24` 수치 공간 텐서를 렌더링한다 (아스키 아트 0%!)."""
        S = self.size
        grid = np.zeros((6, S, S), dtype=np.float32)
        yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)

        # Ch 2: 8개 고정 랜드마크 지형장
        for lx, ly in LANDMARK_COORDS_24.values():
            grid[2] += np.exp(-0.5 * ((xx - lx) ** 2 + (yy - ly) ** 2) / 2.0)

        # Ch 0(캐릭터), Ch 1(소유물), Ch 3(이동 궤적), Ch 4(감정 극성장)
        for ch in self.characters.values():
            blob = np.exp(-0.5 * ((xx - ch.x) ** 2 + (yy - ch.y) ** 2) / 1.5)
            grid[0] += blob
            if ch.possession:
                grid[1] += np.exp(-0.5 * ((xx - (ch.x + 0.5)) ** 2 + (yy - (ch.y + 0.5)) ** 2) / 1.2)
            # 이동 궤적 선형 보간 트레이스
            for alpha in (0.25, 0.5, 0.75, 1.0):
                tx = ch.prev_x + alpha * (ch.x - ch.prev_x)
                ty = ch.prev_y + alpha * (ch.y - ch.prev_y)
                grid[3] += 0.25 * np.exp(-0.5 * ((xx - tx) ** 2 + (yy - ty) ** 2) / 1.0)
            val = EMOTION_VALENCE.get(ch.emotion, 0.0)
            grid[4] += val * blob

        # Ch 5: 최근 인과 상호작용/전달 지점 핫스팟
        if self.last_interaction_xy is not None:
            ix, iy = self.last_interaction_xy
            grid[5] += np.exp(-0.5 * ((xx - ix) ** 2 + (yy - iy) ** 2) / 2.0)

        return grid

    def verify_cross_modal_sync(self, agent: HelixUnifiedAgent, scope: str = "동화") -> Dict[str, Any]:
        """24×24 좌표 시뮬레이션 상의 캐릭터 위치·감정·소유 상태와 에이전트 파동 기억의 교차 일치율을 검증한다."""
        checks = 0
        hits = 0
        details: List[Dict[str, Any]] = []
        for name, ch in self.characters.items():
            # 1) 24×24 연속 좌표 -> 가장 가까운 랜드마크 vs 언어 파동 기억 location
            coord_lm = nearest_landmark_24(ch.x, ch.y)
            r_loc = agent.answer_query(scope, name, relation="location")
            loc_ok = (r_loc.status == "ANSWER" and r_loc.answer == coord_lm)
            checks += 1
            hits += int(loc_ok)

            # 2) 24×24 감정장 vs 언어 파동 기억 emotion
            r_emo = agent.answer_query(scope, name, relation="emotion")
            emo_ok = (r_emo.status == "ANSWER" and r_emo.answer == ch.emotion)
            checks += 1
            hits += int(emo_ok)

            details.append(
                {
                    "character": name,
                    "coord_xy": [ch.x, ch.y],
                    "coord_landmark": coord_lm,
                    "mem_location": r_loc.answer,
                    "loc_match": loc_ok,
                    "sim_emotion": ch.emotion,
                    "mem_emotion": r_emo.answer,
                    "emo_match": emo_ok,
                }
            )
        return {
            "cross_modal_sync_acc": round(hits / max(1, checks), 4),
            "matched": f"{hits}/{checks}",
            "details": details,
        }


class PatienceController:
    r"""기다림과 참을성(인식적 참을성 + 시간적 참을성) 의사결정 제어기.

    - **인식적 참을성 (Epistemic Patience)**: 이야기가 아직 진행 중이고 불확실성(`p_unknown`/`H_norm`)이 높으면
      성급한 환각 추측(오답 페널티 `-1.5`)을 억제하고 `WAIT_FOR_EVIDENCE`를 선택한다.
    - **시간적 참을성 (Temporal Patience)**: 24×24 좌표 물리에서 이동 중인 목표의 미래 궤적을 롤아웃해
      할인 미래 기대 보상 $\gamma^k R_{\text{catch}}$ 가 즉각 행동 보상보다 크면 `WAIT`을 선택해 정확한 시점에 행동한다.
    """

    def __init__(
        self,
        gamma: float = 0.96,
        wrong_guess_penalty: float = -1.5,
        wait_step_cost: float = 0.08,
    ) -> None:
        self.gamma = float(gamma)
        self.wrong_guess_penalty = float(wrong_guess_penalty)
        self.wait_step_cost = float(wait_step_cost)

    def decide_epistemic_patience(
        self,
        agent: HelixUnifiedAgent,
        scope: str,
        entity: str,
        relation: str = "location",
        remaining_context_steps: int = 0,
    ) -> Dict[str, Any]:
        """불확실한 중간 시점에서 '지금 추측할지(ANSWER)' vs '단서를 기다릴지(WAIT_FOR_EVIDENCE)' 효용 판단."""
        resp = agent.answer_query(scope=scope, entity=entity, relation=relation)
        p_unk = float(resp.p_unknown)
        h_norm = float(resp.entropy_norm)

        # 지금 답했을 때의 기대 효용 (모르는데 찍으면 큰 페널티!)
        if resp.status == "ANSWER":
            u_answer_now = (1.0 - p_unk) * 1.0 + p_unk * self.wrong_guess_penalty
        else:
            u_answer_now = self.wrong_guess_penalty

        # 다음 문장/단서를 기다렸을 때의 기대 효용 (남은 문맥이 있을 때만 유효!)
        if remaining_context_steps > 0:
            u_wait = (self.gamma ** min(remaining_context_steps, 5)) * 0.95 - self.wait_step_cost
        else:
            u_wait = -1.0

        if resp.status == "ANSWER" and u_answer_now >= u_wait:
            decision = "COMMIT_ANSWER"
        elif remaining_context_steps > 0 and u_wait > u_answer_now:
            decision = "WAIT_FOR_EVIDENCE"
        else:
            decision = "ABSTAIN_ASK"

        return {
            "decision": decision,
            "answer": resp.answer if decision == "COMMIT_ANSWER" else None,
            "p_unknown": round(p_unk, 4),
            "entropy_norm": round(h_norm, 4),
            "u_answer_now": round(u_answer_now, 4),
            "u_wait": round(u_wait, 4),
            "remaining_context_steps": int(remaining_context_steps),
        }

    def simulate_temporal_patience_24x24(
        self,
        agent_xy: Tuple[float, float],
        target_start_xy: Tuple[float, float],
        target_vel: Tuple[float, float],
        catch_radius: float = 1.5,
        max_horizon: int = 12,
    ) -> Dict[str, Any]:
        """24×24 물리 좌표계에서 성급한 즉각 행동(Greedy) vs 미래 예측 기반 기다림(`WAIT -> CATCH`) 비교 시뮬레이션."""
        ax, ay = agent_xy
        tx0, ty0 = target_start_xy
        vx, vy = target_vel

        # 1) 성급한 에이전트 (t=0에 즉시 포착 시도 -> 거리 초과 실패!)
        dist0 = math.hypot(tx0 - ax, ty0 - ay)
        greedy_caught = dist0 <= catch_radius
        greedy_reward = 1.0 if greedy_caught else 0.0

        # 2) 참을성 제어기: 미래 궤적 k=0..max_horizon 물리 롤아웃 -> 할인 기대 보상 최대 시점 계산!
        best_k = -1
        best_val = -1.0
        trajectory_dists: List[float] = []
        for k in range(max_horizon + 1):
            tx = tx0 + vx * k
            ty = ty0 + vy * k
            d = math.hypot(tx - ax, ty - ay)
            trajectory_dists.append(round(d, 3))
            if d <= catch_radius:
                val = (self.gamma ** k) * 1.0 - k * self.wait_step_cost
                if val > best_val:
                    best_val = val
                    best_k = k

        # 실제 시뮬레이션 실행: t < best_k 동안 WAIT, t == best_k에 CATCH!
        actions: List[str] = []
        patient_caught = False
        patient_discounted_reward = 0.0
        if best_k >= 0:
            for t in range(best_k):
                actions.append("WAIT")
            actions.append("CATCH")
            tx_hit = tx0 + vx * best_k
            ty_hit = ty0 + vy * best_k
            patient_caught = math.hypot(tx_hit - ax, ty_hit - ay) <= catch_radius
            patient_discounted_reward = round(best_val, 4) if patient_caught else 0.0

        return {
            "greedy_dist_t0": round(dist0, 3),
            "greedy_caught": greedy_caught,
            "greedy_reward": greedy_reward,
            "patient_optimal_wait_ticks": best_k,
            "patient_actions": actions,
            "patient_caught": patient_caught,
            "patient_discounted_reward": patient_discounted_reward,
            "trajectory_dists": trajectory_dists[: min(len(trajectory_dists), best_k + 3 if best_k >= 0 else 8)],
        }
