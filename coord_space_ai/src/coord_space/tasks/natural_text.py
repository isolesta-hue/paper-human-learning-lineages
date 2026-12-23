"""Task B: 소규모 자연어 단문 코퍼스 (원거리 문맥 선택·부정 포함 빈칸 복원).

인접 바이그램("실제로는 비" 등)으로 답이 새지 않도록,
두 후보 상황을 완전히 대칭적인 틀에 배치하고 떨어진 위치의
선택/부정 표지("앞의/뒤의", "선택했다/포기했다", "첫째/둘째")로 정답을 결정한다.
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

CHARACTERS = ["소년", "소녀", "할머니", "고양이", "강아지", "부엉이", "다람쥐", "여우"]

WEATHER_SCENES = [
    ("비", "우산"),
    ("눈", "장갑"),
    ("밤", "등불"),
    ("더위", "부채"),
    ("안개", "나침반"),
    ("바람", "외투"),
]

PLACE_SCENES = [
    ("바다", "조개"),
    ("숲", "도토리"),
    ("도서관", "동화책"),
    ("빵집", "식빵"),
    ("정원", "장미"),
    ("부엌", "수프"),
    ("언덕", "별빛"),
    ("강가", "조약돌"),
]

EMOTION_SCENES = [
    ("선물", "기뻤다"),
    ("미로", "불안했다"),
    ("친구", "반가웠다"),
    ("고장", "슬펐다"),
    ("천둥", "놀랐다"),
    ("장거리", "피곤했다"),
]

TARGET_WORDS = (
    [w[1] for w in WEATHER_SCENES]
    + [p[1] for p in PLACE_SCENES]
    + [e[1] for e in EMOTION_SCENES]
)


def _sample_weather(rng: random.Random, char: str) -> Tuple[List[str], str, str]:
    c1, c2 = rng.sample(WEATHER_SCENES, 2)
    pick_first = rng.choice([True, False])
    actual = c1 if pick_first else c2
    marker = ["첫째", "예보가", "맞았다"] if pick_first else ["둘째", "예보가", "맞았다"]
    tokens = [
        "첫째", "후보는", c1[0], "이고", "둘째", "후보는", c2[0], "이다", ".",
        *marker, ".", char, "는", "[MASK]", "을", "챙겼다", ".",
    ]
    return tokens, actual[1], "weather_select"


def _sample_place(rng: random.Random, char: str) -> Tuple[List[str], str, str]:
    c1, c2 = rng.sample(PLACE_SCENES, 2)
    keep_first = rng.choice([True, False])
    actual = c1 if keep_first else c2
    action = ["선택했다"] if keep_first else ["포기했다"]
    tokens = [
        c1[0], "와", c2[0], "중에서", char, "는", c1[0], "를", *action, ".",
        "결국", "그곳에서", "[MASK]", "를", "발견했다", ".",
    ]
    return tokens, actual[1], "place_select"


def _sample_emotion(rng: random.Random, char: str) -> Tuple[List[str], str, str]:
    c1, c2 = rng.sample(EMOTION_SCENES, 2)
    pick_first = rng.choice([True, False])
    actual = c1 if pick_first else c2
    which = ["앞의", "일이"] if pick_first else ["뒤의", "일이"]
    tokens = [
        char, "는", "먼저", c1[0], "소식을", "듣고", "다음엔", c2[0], "소식을", "들었다", ".",
        "실제로", "일어난", "것은", *which, "었다", ".", "그래서", "정말", "[MASK]", ".",
    ]
    return tokens, actual[1], "emotion_select"


def generate_natural_text(
    n_samples: int = 2400,
    seed: int = 101,
) -> Tuple[List[Dict[str, object]], List[str]]:
    """Task B 원거리 문맥 선택·부정 포함 소규모 자연어 빈칸 복원 샘플을 생성한다."""
    rng = random.Random(seed)
    builders = [_sample_weather, _sample_place, _sample_emotion]
    samples: List[Dict[str, object]] = []
    for idx in range(n_samples):
        char = rng.choice(CHARACTERS)
        fn = builders[idx % len(builders)]
        tokens, target, subtype = fn(rng, char)
        samples.append(
            {
                "tokens": tokens,
                "target": target,
                "subtype": subtype,
            }
        )
    rng.shuffle(samples)
    return samples, list(TARGET_WORDS)
