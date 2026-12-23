r"""방향 2 (G2): 지뢰찾기 국소 8이웃 제약 전파 엔진 (`0% Attention`, `O(N)` 장거리 논리 추론).

유튜브 아이디어 #9 (`G2_minesweeper_constraint_prop`)의 정식 물리·수학 구현:
  - 전역 Self-Attention (`O(N^2)`)을 0% 사용하지 않고, 오직 **국소 3×3 (8이웃) 제약 방정식**과
    **인접 쌍 차분 연립(Local Coupled Subset-Difference, 5×5 반경 이내 국소 결합)**을
    반복 전파(Local Belief Propagation)시켜 2~8홉 이상의 장거리 논리 연쇄를 해결한다.
  - 두 가지 엔진을 동일 수학 체계로 제공:
      1) `G2DiscreteBeliefPropagator` (순수 NumPy, 0% 학습 파라미터, 정확·해석적 국소 제약 전파기)
         - 규칙 1 (단일 셀 8이웃 제약): `rem_mines == 0` -> 잔여 미지 이웃 전원 안전(0);
           `rem_mines == rem_unknown` -> 잔여 미지 이웃 전원 지뢰(1).
         - 규칙 2 (국소 인접 쌍 차분 제약): 인접 단서 셀 (u, v)의 미지 이웃 집합 U_u, U_v에 대해
           `U_u ⊂ U_v` 이면 차집합 `U_v \ U_u`의 잔여 지뢰 수는 정확히 `r_v - r_u` ->
           다중 홉 교차 연쇄 추론을 `0% Attention`으로 완벽 해소!
         - 규칙 3 (연속 확률장 신념 전파): 확정 불가 영역도 국소 압력장 `p ∈ [0, 1]`로 부드럽게 평형 수렴!
      2) `TaskMMinesweeperDataset` (부분 관측 다중 홉 논리 추론 벤치마크 생성기 — 12×12 ID & 24×24 제로샷 OOD!)
         - 모든 타깃 질의 셀은 단순 찍기가 아니라 **국소 제약 전파로 100% 논리적 유일해가 존재하는
           실제 다중 홉(1~6+홉) 퍼즐**로 생성되며, 홉 깊이(1-hop vs multi-hop)별 정확도를 분리 계측한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

NEIGHBORS_8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
COUPLED_OFFSETS = [
    (dy, dx)
    for dy in range(-2, 3)
    for dx in range(-2, 3)
    if not (dy == 0 and dx == 0)
]


@dataclass
class G2PropResult:
    belief_map: np.ndarray        # (H, W) float32 in [0, 1], 지뢰 확률장
    certain_mine: np.ndarray      # (H, W) bool, 논리 확정 지뢰
    certain_safe: np.ndarray      # (H, W) bool, 논리 확정 안전
    hops_used: int                # 수렴까지 소요된 국소 전파 홉 수
    pair_deductions: int          # 인접 쌍 차분(규칙 2)으로 새로 풀린 셀 수


class G2LocalConstraintPropagator:
    """0% Attention, O(N) 국소 8이웃 + 인접 쌍 차분 제약 전파기 (순수 NumPy)."""

    def __init__(self, max_steps: int = 16, use_pair_diff: bool = True) -> None:
        self.max_steps = int(max_steps)
        self.use_pair_diff = bool(use_pair_diff)

    def propagate(self, revealed_mask: np.ndarray, clue_grid: np.ndarray) -> G2PropResult:
        """관측 마스크(revealed_mask: bool H×W)와 공개 숫자(clue_grid: int H×W)만으로
        국소 제약 전파를 수행해 모든 미지 셀의 지뢰 신념장 p(y,x) ∈ [0, 1]을 산출한다.
        """
        H, W = revealed_mask.shape
        rev = np.asarray(revealed_mask, dtype=bool)
        clues = np.asarray(clue_grid, dtype=np.int32)

        # 상태: -1=미지, 0=확정 안전, 1=확정 지뢰
        state = np.full((H, W), -1, dtype=np.int8)
        state[rev] = 0

        # 공개 숫자 셀 좌표 목록
        clue_cells = list(zip(*np.nonzero(rev)))
        # 각 셀의 8이웃 미리 캐싱 (O(H*W))
        nbrs_cache: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for y, x in clue_cells:
            n_list = []
            for dy, dx in NEIGHBORS_8:
                ny, nx = y + dy, x + dx
                if 0 <= ny < H and 0 <= nx < W:
                    n_list.append((ny, nx))
            nbrs_cache[(y, x)] = n_list

        hops = 0
        pair_hits = 0

        for step in range(1, self.max_steps + 1):
            changed = False
            # 활성 제약 방정식: (y, x) -> (unknown_frozenset, rem_mines)
            active_eqs: Dict[Tuple[int, int], Tuple[frozenset, int]] = {}

            # [규칙 1] 단일 셀 8이웃 국소 제약 전파
            for y, x in clue_cells:
                unk = []
                known_m = 0
                for ny, nx in nbrs_cache[(y, x)]:
                    st = state[ny, nx]
                    if st == 1:
                        known_m += 1
                    elif st == -1:
                        unk.append((ny, nx))
                if not unk:
                    continue
                rem = int(clues[y, x]) - known_m
                if rem <= 0:
                    for uy, ux in unk:
                        if state[uy, ux] == -1:
                            state[uy, ux] = 0
                            changed = True
                elif rem >= len(unk):
                    for uy, ux in unk:
                        if state[uy, ux] == -1:
                            state[uy, ux] = 1
                            changed = True
                else:
                    active_eqs[(y, x)] = (frozenset(unk), rem)

            # [규칙 2] 국소 인접 쌍(5×5 반경 이내, 0% 전역 어텐션!) 차분 연립 전파
            if self.use_pair_diff and active_eqs:
                for (y, x), (u_a, r_a) in active_eqs.items():
                    for dy, dx in COUPLED_OFFSETS:
                        nb_key = (y + dy, x + dx)
                        if nb_key not in active_eqs:
                            continue
                        u_b, r_b = active_eqs[nb_key]
                        if len(u_a) < len(u_b) and u_a.issubset(u_b):
                            diff_u = u_b - u_a
                            diff_r = r_b - r_a
                            if diff_r == 0:
                                for uy, ux in diff_u:
                                    if state[uy, ux] == -1:
                                        state[uy, ux] = 0
                                        changed = True
                                        pair_hits += 1
                            elif diff_r == len(diff_u):
                                for uy, ux in diff_u:
                                    if state[uy, ux] == -1:
                                        state[uy, ux] = 1
                                        changed = True
                                        pair_hits += 1

            hops = step
            if not changed:
                break

        # [규칙 3] 잔여 미지 셀에 대한 연속 국소 신념장 (확정 셀은 0.0 / 1.0 고정, 미지 셀은 국소 제약 비율 평균)
        belief = np.full((H, W), 0.20, dtype=np.float32)  # 사전 지뢰 밀도
        belief[state == 0] = 0.0
        belief[state == 1] = 1.0

        # 미확정 셀에 대해 인접 단서들의 잔여 밀도 평균을 3회 완화 투영 (부드러운 물리 압력장!)
        for _ in range(3):
            acc = np.zeros((H, W), dtype=np.float32)
            cnt = np.zeros((H, W), dtype=np.float32)
            for y, x in clue_cells:
                unk = [(ny, nx) for ny, nx in nbrs_cache[(y, x)] if state[ny, nx] == -1]
                if not unk:
                    continue
                known_m = sum(1 for ny, nx in nbrs_cache[(y, x)] if state[ny, nx] == 1)
                rem = max(0.0, float(clues[y, x] - known_m))
                p_loc = min(1.0, rem / float(len(unk)))
                for uy, ux in unk:
                    acc[uy, ux] += p_loc
                    cnt[uy, ux] += 1.0
            upd_mask = (state == -1) & (cnt > 0.5)
            belief[upd_mask] = 0.5 * belief[upd_mask] + 0.5 * (acc[upd_mask] / cnt[upd_mask])

        return G2PropResult(
            belief_map=belief,
            certain_mine=(state == 1),
            certain_safe=(state == 0),
            hops_used=hops,
            pair_deductions=pair_hits,
        )


def generate_minesweeper_logic_dataset(
    n_samples: int = 800,
    grid_size: int = 12,
    mine_density: float = 0.20,
    reveal_ratio: float = 0.52,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """부분 관측 다중 홉 지뢰찾기 논리 추론 데이터셋 생성기 (100% 결정론적 정답 보장!).

    반환 딕셔너리:
      - `revealed`: (N, H, W) float32 — 공개된 안전 셀 마스크 (1=공개, 0=미지)
      - `clues`   : (N, H, W) float32 — 공개된 셀의 8이웃 지뢰 개수(0..8, 미지 셀은 -1)
      - `query_mask`: (N, H, W) float32 — 질문 대상 미지 셀 1개 위치 (1.0)
      - `labels`  : (N,) int64 — 질문 대상 셀이 지뢰(1)인지 안전(0)인지 (50:50 클래스 균형!)
      - `is_multihop`: (N,) bool — 단순 1-홉 단일규칙으로 풀리지 않고 다중 홉/인접 쌍 차분이 필요한 고난도 샘플!
    """
    rng = np.random.default_rng(seed)
    H = W = int(grid_size)
    prop_1hop = G2LocalConstraintPropagator(max_steps=1, use_pair_diff=False)
    prop_full = G2LocalConstraintPropagator(max_steps=16, use_pair_diff=True)

    rev_list: List[np.ndarray] = []
    clue_list: List[np.ndarray] = []
    qmask_list: List[np.ndarray] = []
    lbl_list: List[int] = []
    mhop_list: List[bool] = []

    target_per_class = n_samples // 2
    counts = {0: 0, 1: 0}
    attempts = 0
    max_attempts = n_samples * 40

    while (counts[0] < target_per_class or counts[1] < target_per_class) and attempts < max_attempts:
        attempts += 1
        mines = rng.random((H, W)) < mine_density
        # 8이웃 지뢰 개수 격자 계산
        full_clues = np.zeros((H, W), dtype=np.int32)
        for dy, dx in NEIGHBORS_8:
            y0_s, y1_s = max(0, -dy), min(H, H - dy)
            x0_s, x1_s = max(0, -dx), min(W, W - dx)
            y0_d, y1_d = max(0, dy), min(H, H + dy)
            x0_d, x1_d = max(0, dx), min(W, W + dx)
            full_clues[y0_d:y1_d, x0_d:x1_d] += mines[y0_s:y1_s, x0_s:x1_s].astype(np.int32)

        # 안전 셀 중 일부만 무작위 공개 (지뢰 셀은 절대 공개하지 않음!)
        safe_cells = ~mines
        revealed = safe_cells & (rng.random((H, W)) < reveal_ratio)
        if revealed.sum() < 4:
            continue

        obs_clues = np.where(revealed, full_clues, -1)
        r1 = prop_1hop.propagate(revealed, obs_clues)
        rf = prop_full.propagate(revealed, obs_clues)

        # 논리적으로 100% 풀리는 미지 셀들 후보 (다중 홉 셀을 우선 가중 선택!)
        deduced_mines = rf.certain_mine & (~revealed)
        deduced_safes = rf.certain_safe & (~revealed)
        mh_mines = deduced_mines & (~r1.certain_mine)
        mh_safes = deduced_safes & (~r1.certain_safe)

        for cls_id, mh_cand, all_cand in [(1, mh_mines, deduced_mines), (0, mh_safes, deduced_safes)]:
            if counts[cls_id] >= target_per_class:
                continue
            # 70% 확률로 다중 홉(2~16홉 + 쌍 차분) 고난도 셀 우선 채택!
            use_mh = bool(mh_cand.any()) and (rng.random() < 0.80)
            pool = np.argwhere(mh_cand if use_mh else all_cand)
            if pool.shape[0] == 0:
                continue
            pick = pool[int(rng.integers(0, pool.shape[0]))]
            qy, qx = int(pick[0]), int(pick[1])
            qm = np.zeros((H, W), dtype=np.float32)
            qm[qy, qx] = 1.0
            is_mh = bool(mh_cand[qy, qx])

            rev_list.append(revealed.astype(np.float32))
            clue_list.append(obs_clues.astype(np.float32))
            qmask_list.append(qm)
            lbl_list.append(cls_id)
            mhop_list.append(is_mh)
            counts[cls_id] += 1

    # 셔플해 클래스 순서 편향 제거
    n_tot = len(lbl_list)
    perm = rng.permutation(n_tot)
    return {
        "revealed": np.stack(rev_list, axis=0)[perm],
        "clues": np.stack(clue_list, axis=0)[perm],
        "query_mask": np.stack(qmask_list, axis=0)[perm],
        "labels": np.asarray(lbl_list, dtype=np.int64)[perm],
        "is_multihop": np.asarray(mhop_list, dtype=bool)[perm],
    }
