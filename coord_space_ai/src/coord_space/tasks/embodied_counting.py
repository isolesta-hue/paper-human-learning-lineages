"""Task D: 언어 ↔ 물리 수량 이동 추론 벤치마크 생성기 (Embodied Counting).

핵심 설계:
  - 두 개체(목표 개체 + 방해 개체)의 초기 수량(1~3)과 다단계 증감/물리 이동
    ('+1 더 얻었다' / '앞으로 1 칸 갔다', '-1 잃었다' / '뒤로 1 칸 갔다') 및
    부정 취소('더 얻지 않았다', '잃지 않았다')를 시간 순서대로 제시한다.
  - 단순 토큰 빈도('더'/'잃' 개수 세기)나 표면 통계로는 풀 수 없으며,
    개체별 상태 추적 + 시간 순서 + 부정 취소를 결합해 최종 수량(0~6, 7클래스)을 맞혀야 한다.
  - target_scalar(정수 0~6)를 함께 제공해, 내부 3D 물리 좌표계에서 질문 입자의 좌표 이동량과
    실제 정답 수량 사이의 상관계수(체화 지표 embodied_pos_corr)를 자동 측정할 수 있게 한다.
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

COUNT_ENTITIES = ["사과", "구슬", "조개", "도토리", "별", "꽃"]
COUNT_CLASSES = [f"{i}개" for i in range(7)]  # 0개 ~ 6개 (7클래스, 우연=0.143)


def _op_tokens(entity: str, delta: int, rng: random.Random, is_negated: bool = False) -> List[str]:
    if is_negated:
        if delta > 0:
            return [entity, "를", "1", "개", "더", "얻지", "않았다", "."]
        return [entity, "를", "1", "개", "잃지", "않았다", "."]
    use_motion = rng.choice([True, False])
    if delta > 0:
        if use_motion:
            return [entity, "가", "앞으로", "1", "칸", "갔다", "."]
        return [entity, "를", "1", "개", "더", "얻었다", "."]
    if use_motion:
        return [entity, "가", "뒤로", "1", "칸", "갔다", "."]
    return [entity, "를", "1", "개", "잃었다", "."]


def _make_counting_sample(rng: random.Random, desired_target: int) -> Dict[str, object]:
    """목표 수량 desired_target(0~6)을 균형 있게 생성하는 다단계 수량·이동 에피소드."""
    e1, e2 = rng.sample(COUNT_ENTITIES, 2)
    # e1을 질문 대상, e2를 방해 개체로 두되 초기 문장 순서와 사건 순서를 균형 무작위화
    c1 = rng.choice([1, 2, 3, 4])
    c2 = rng.choice([1, 2, 3, 4])

    # 목표값 desired_target에 도달할 수 있도록 e1의 실제 증감 시퀀스 구성
    diff = desired_target - c1
    real_deltas: List[int] = []
    if diff > 0:
        real_deltas.extend([1] * diff)
    elif diff < 0:
        real_deltas.extend([-1] * (-diff))

    # 길이를 풍부하게 만들기 위해 (+1, -1) 상쇄 쌍 또는 부정 취소 사건을 무작위 추가
    if len(real_deltas) < 2 and rng.random() < 0.7:
        real_deltas.extend([1, -1])
    rng.shuffle(real_deltas)

    # 중간에 0 미만 또는 6 초과가 나지 않도록 유효 순열 보장
    cur = c1
    valid_e1_ops: List[Tuple[str, int, bool]] = []
    pool = list(real_deltas)
    while pool:
        picked = False
        for i, d in enumerate(pool):
            if 0 <= cur + d <= 6:
                cur += d
                valid_e1_ops.append((e1, d, False))
                pool.pop(i)
                picked = True
                break
        if not picked:
            break

    final_c1 = cur

    # 부정 취소 사건(실제 변화 0) 0~1개 + 방해 개체 e2 사건 1~2개 생성
    extra_ops: List[Tuple[str, int, bool]] = []
    if rng.random() < 0.55:
        extra_ops.append((e1, rng.choice([1, -1]), True))
    n_dist = rng.choice([1, 2])
    cur2 = c2
    for _ in range(n_dist):
        d2 = rng.choice([1, -1])
        if not (0 <= cur2 + d2 <= 6):
            d2 = -d2
        neg2 = rng.random() < 0.25
        if not neg2:
            cur2 += d2
        extra_ops.append((e2, d2, neg2))

    # e1의 유효 순서(valid_e1_ops)는 유지하면서 extra_ops를 자연스럽게 끼워 넣기
    merged_ops = list(valid_e1_ops)
    for op in extra_ops:
        pos = rng.randint(0, len(merged_ops))
        merged_ops.insert(pos, op)

    init_clauses = [
        [e1, "는", str(c1), "개", "있다", "."],
        [e2, "는", str(c2), "개", "있다", "."],
    ]
    rng.shuffle(init_clauses)

    tokens: List[str] = []
    for cl in init_clauses:
        tokens.extend(cl)
    for ent, d, is_neg in merged_ops:
        tokens.extend(_op_tokens(ent, d, rng, is_negated=is_neg))
    tokens.extend(["질문", ":", e1, "의", "개수", "?"])

    subtype = "counting_with_neg" if any(op[2] for op in merged_ops) else "counting_motion"
    return {
        "tokens": tokens,
        "target": COUNT_CLASSES[final_c1],
        "target_scalar": float(final_c1),
        "subtype": subtype,
    }


def generate_embodied_counting(
    n_samples: int = 2400,
    seed: int = 303,
) -> Tuple[List[Dict[str, object]], List[str]]:
    """Task D 언어↔물리 수량 이동 샘플(0~6개 균형 분포)을 결정론적으로 생성한다."""
    rng = random.Random(seed)
    samples: List[Dict[str, object]] = []
    for idx in range(n_samples):
        desired = idx % len(COUNT_CLASSES)
        samples.append(_make_counting_sample(rng, desired))
    rng.shuffle(samples)
    return samples, list(COUNT_CLASSES)
