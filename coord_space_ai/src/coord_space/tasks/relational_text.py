"""Task A: 구조·관계·부정·조건 텍스트 추론 벤치마크 생성기.

표면 통계(다수 답, 바이그램, 고정 문장 틀)로는 풀 수 없도록
개체 이름·장소·부정·조건 순서를 샘플마다 균형 무작위화한다.
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

ENTITIES = ["민수", "지우", "하늘", "보라", "토끼", "여우", "구름", "별빛"]
LOCATIONS = ["북쪽", "남쪽", "동쪽", "서쪽", "언덕", "강가", "숲속", "광장"]


def _make_conditional_push(rng: random.Random) -> Tuple[List[str], str, str]:
    e1, e2, e3 = rng.sample(ENTITIES, 3)
    l1, l2, l3 = rng.sample(LOCATIONS, 3)
    is_light = rng.choice([True, False])
    flip_clause = rng.choice([True, False])

    c_if = ["만약", e2, "가", "가벼우면", e2, "는", l1, "로", "간다", "."]
    c_else = ["아니면", e2, "는", l2, "에", "남는다", "."]
    clauses = [c_else, c_if] if flip_clause else [c_if, c_else]

    fact = [e2, "는", "가볍다", "."] if is_light else [e2, "는", "가볍지", "않다", "."]
    distractor = [e3, "는", l3, "에", "있다", "."]

    parts = [
        [e1, "는", e2, "를", "밀었다", "."],
        *clauses,
        fact,
        distractor,
    ]
    # 배경 문장 순서를 섞어 절대 위치 암기를 차단
    rng.shuffle(parts)
    tokens: List[str] = []
    for p in parts:
        tokens.extend(p)
    tokens.extend(["질문", ":", e2, "의", "위치", "?"])
    target = l1 if is_light else l2
    return tokens, target, "conditional_push"


def _make_swap_tracking(rng: random.Random) -> Tuple[List[str], str, str]:
    e1, e2, e3 = rng.sample(ENTITIES, 3)
    l1, l2, l3 = rng.sample(LOCATIONS, 3)
    did_swap = rng.choice([True, False])
    ask_first = rng.choice([True, False])

    init_clauses = [
        [e1, "는", l1, "에", "있다", "."],
        [e2, "는", l2, "에", "있다", "."],
        [e3, "는", l3, "에", "있다", "."],
    ]
    rng.shuffle(init_clauses)

    event = (
        [e1, "와", e2, "가", "자리를", "바꿨다", "."]
        if did_swap
        else [e1, "와", e2, "가", "자리를", "바꾸지", "않았다", "."]
    )
    query_ent = e1 if ask_first else e2
    if did_swap:
        target = l2 if ask_first else l1
    else:
        target = l1 if ask_first else l2

    tokens: List[str] = []
    for p in init_clauses:
        tokens.extend(p)
    tokens.extend(event)
    tokens.extend(["질문", ":", query_ent, "의", "위치", "?"])
    return tokens, target, "swap_tracking"


def _make_bond_propagation(rng: random.Random) -> Tuple[List[str], str, str]:
    e1, e2, e3 = rng.sample(ENTITIES, 3)
    l1, l2, l3 = rng.sample(LOCATIONS, 3)
    is_bonded = rng.choice([True, False])

    rel_clause = (
        [e1, "는", e2, "와", "연결됐다", "."]
        if is_bonded
        else [e1, "는", e2, "와", "연결되지", "않았다", "."]
    )
    parts = [
        [e1, "는", l1, "에", "있다", "."],
        [e2, "는", l2, "로", "갔다", "."],
        [e3, "는", l3, "에", "있다", "."],
        rel_clause,
        ["연결된", "것은", "함께", "간다", "."],
    ]
    rng.shuffle(parts)
    tokens: List[str] = []
    for p in parts:
        tokens.extend(p)
    tokens.extend(["질문", ":", e1, "의", "위치", "?"])
    target = l2 if is_bonded else l1
    return tokens, target, "bond_propagation"


def generate_relational_text(
    n_samples: int = 2400,
    seed: int = 42,
) -> Tuple[List[Dict[str, object]], List[str]]:
    """Task A 샘플 리스트와 클래스 목록(8개 위치)을 결정론적으로 생성한다."""
    rng = random.Random(seed)
    builders = [_make_conditional_push, _make_swap_tracking, _make_bond_propagation]
    samples: List[Dict[str, object]] = []
    for idx in range(n_samples):
        fn = builders[idx % len(builders)]
        tokens, target, subtype = fn(rng)
        samples.append(
            {
                "tokens": tokens,
                "target": target,
                "subtype": subtype,
            }
        )
    rng.shuffle(samples)
    return samples, list(LOCATIONS)
