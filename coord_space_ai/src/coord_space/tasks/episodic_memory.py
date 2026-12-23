"""Task E (Phase 4.5-A): 원샷 에피소드 기억 · 범위 격리(D22) · 재응고화/취소(D188/D190) · 잡음 승격 게이트 벤치마크.

설계 원칙 (완전 공정 · 누수 0% · 표면 해킹 불가):
  1. 개체 완전 분리(Disjoint Entity Split):
     - TRAIN_ENTITIES (16종): 학습 분할 전용
     - VAL_ENTITIES (8종): 검증 분할 전용 (학습 미등장 신조어)
     - TEST_NOVEL_ENTITIES (16종): 테스트 및 0-역전파 원샷 스트림 전용 (학습·검증 미등장 신조어!)
  2. 어휘 사전 공정성: SmallMLP/SmallTransformer가 <UNK> 붕괴로 불공정하게 탈락하지 않도록
     모든 개체명을 Vocab에 별도 ID로 등록한다.
  3. 고정 위치 암기 차단: 서술문·질문 모두에서 개체 토큰의 위치(인덱스 2 vs 3 vs 4)를 무작위 변형해
     신경 포인터(entity_ptr)가 문법 맥락으로 진짜 개체를 찾도록 강제한다.
  4. 4대 기억 능력 정밀 평가:
     - basic_oneshot: 처음 본 신조어-장소 결합 1회 기억
     - scope_isolation (D22/D25): 현실 vs 동화 vs 상상 범위 꼬리표 양방향 격리 (순서 무작위화)
     - rule_reconsolidation (D188): 2회 반복된 옛 사실을 단 1회 '수정'으로 덮어쓰기 (단순 평균/다수결 무력화!)
     - cancel_and_replace (D190/D55): 2회 반복된 옛 사실을 '취소' 표지로 무효화하고 새 사실로 교체 (타 범위는 무손상!)
  5. 0-역전파 장거리 원샷 스트림 시험(generate_oneshot_stream_trials):
     - 16개 미학습 신조어 사실 + 충돌 동화 + 수정/취소 + 40개 잡담 잡음 = ~76개 독립 경험 턴을
       유한 용량(32슬롯) 기억고에 하나씩 흘려보낸 뒤, 맥락 없는 단독 질문 턴만으로 회상 평가!
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

LOCATIONS: List[str] = ["북쪽", "남쪽", "동쪽", "서쪽", "언덕", "강가", "숲속", "광장"]
SCOPES: List[str] = ["현실", "동화", "상상"]

# 학습 / 검증 / 테스트 개체 완전 분리 (모두 2~3음절 순수 한글, 자모 UNK=0!)
TRAIN_ENTITIES: List[str] = [
    "민수", "지우", "하늘", "보라", "토끼", "여우", "구름", "별빛",
    "바다", "소나무", "호랑이", "고래", "참새", "다람쥐", "개구리", "무지개",
]
VAL_ENTITIES: List[str] = [
    "노을", "새벽", "산들", "초록", "단풍", "이슬", "물결", "햇살",
]
TEST_NOVEL_ENTITIES: List[str] = [
    "포리", "타누", "미루", "소라", "카노", "베리", "루나", "하모",
    "티코", "모아", "자두", "유자", "살구", "다래", "앵두", "머루",
]

ALL_ENTITIES: List[str] = TRAIN_ENTITIES + VAL_ENTITIES + TEST_NOVEL_ENTITIES

CHATTER_TEMPLATES: List[List[str]] = [
    ["잡담", ":", "{ent}", "는", "그냥", "웃었다", "."],
    ["잡담", ":", "{ent}", "가", "노래", "불렀다", "."],
    ["잡담", ":", "{ent}", "는", "잠시", "쉬었다", "."],
    ["잡담", ":", "오늘", "바람", "이", "분다", "."],
    ["잡담", ":", "안개", "가", "천천히", "흐른다", "."],
]


def _make_fact_turn(rng: random.Random, scope: str, ent: str, loc: str) -> List[str]:
    """사실 턴 생성: 개체 토큰 위치를 변형해 절대 위치 암기를 차단한다."""
    if rng.random() < 0.5:
        return [scope, ":", ent, "는", loc, "에", "있다", "."]
    return [scope, ":", loc, "에", ent, "가", "있다", "."]


def _make_update_turn(rng: random.Random, scope: str, ent: str, loc_new: str) -> List[str]:
    """재응고화·수정 턴(D188): 동일 개체·동일 범위의 옛 기억을 억제하고 새 위치를 기록한다."""
    if rng.random() < 0.5:
        return ["수정", ":", scope, ent, "는", "이제", loc_new, "에", "있다", "."]
    return ["수정", ":", scope, loc_new, "로", ent, "가", "옮겼다", "."]


def _make_cancel_turn(rng: random.Random, scope: str, ent: str) -> List[str]:
    """순수 취소 턴(D190): 새 사실을 쓰지 않고 기존 (개체, 범위) 기억만 취소 표지로 가린다."""
    if rng.random() < 0.5:
        return ["취소", ":", scope, ent, "는", "아니다", "."]
    return ["취소", ":", scope, "의", ent, "기록", "아니다", "."]


def _make_chatter_turn(rng: random.Random, ent: str) -> List[str]:
    """잡음/잡담 턴(PromoteScore 필터링 대상): 개체가 섞여 있어도 위치 정보가 없다."""
    tpl = rng.choice(CHATTER_TEMPLATES)
    return [ent if tok == "{ent}" else tok for tok in tpl]


def _make_query_turn(rng: random.Random, scope: str, ent: str) -> List[str]:
    """질문 턴 생성: 개체 위치를 변형해 문맥 포인터 학습을 검증한다."""
    if rng.random() < 0.5:
        return ["질문", ":", ent, "의", scope, "위치", "?"]
    return ["질문", ":", scope, "에서", ent, "위치", "?"]


def _build_episode_basic(rng: random.Random, entities: List[str]) -> Dict[str, object]:
    e1, e2, e3, e4 = rng.sample(entities, 4)
    l1, l2, l3, l4 = rng.sample(LOCATIONS, 4)
    s1, s2 = rng.sample(SCOPES, 2)
    # 동일 범위(s1)에 서로 다른 3개체 공존 -> 범위 단어만으로 찍는 지름길(Shortcut) 원천 차단!
    turns = [
        _make_fact_turn(rng, s1, e1, l1),
        _make_fact_turn(rng, s1, e2, l2),
        _make_fact_turn(rng, s1, e3, l3),
        _make_fact_turn(rng, s2, e4, l4),
        _make_chatter_turn(rng, e1),
        _make_chatter_turn(rng, e2),
    ]
    rng.shuffle(turns)
    query = _make_query_turn(rng, s1, e1)
    return {"support_turns": turns, "query_tokens": query, "target": l1, "subtype": "basic_oneshot"}


def _build_episode_scope_isolation(rng: random.Random, entities: List[str]) -> Dict[str, object]:
    """D22/D25 범위 꼬리표 격리: 같은 개체가 두 범위에서 서로 다른 위치에 있고, 각 범위에 방해 개체도 공존."""
    e1, e2, e3 = rng.sample(entities, 3)
    l_a, l_b, l_d1, l_d2 = rng.sample(LOCATIONS, 4)
    s_a, s_b = rng.sample(SCOPES, 2)
    turns = [
        _make_fact_turn(rng, s_a, e1, l_a),
        _make_fact_turn(rng, s_b, e1, l_b),
        _make_fact_turn(rng, s_a, e2, l_d1),
        _make_fact_turn(rng, s_b, e3, l_d2),
        _make_chatter_turn(rng, e1),
        _make_chatter_turn(rng, e2),
    ]
    rng.shuffle(turns)
    ask_a = rng.choice([True, False])
    q_scope = s_a if ask_a else s_b
    target = l_a if ask_a else l_b
    query = _make_query_turn(rng, q_scope, e1)
    return {"support_turns": turns, "query_tokens": query, "target": target, "subtype": "scope_isolation"}


def _build_episode_reconsolidation(rng: random.Random, entities: List[str]) -> Dict[str, object]:
    """D188 재응고화: e1의 옛 사실을 2회 반복 후 수정하되, 동일 범위 방해 개체(e2, e3) 보호까지 검증!"""
    e1, e2, e3 = rng.sample(entities, 3)
    l_old, l_new, l_other_scope, l_d2, l_d3 = rng.sample(LOCATIONS, 5)
    s_main, s_other = rng.sample(SCOPES, 2)

    early = [
        _make_fact_turn(rng, s_main, e1, l_old),
        _make_fact_turn(rng, s_main, e1, l_old),
        _make_fact_turn(rng, s_other, e1, l_other_scope),
        _make_fact_turn(rng, s_main, e2, l_d2),
    ]
    rng.shuffle(early)
    late = [
        _make_fact_turn(rng, s_main, e3, l_d3),
        _make_chatter_turn(rng, e1),
    ]
    rng.shuffle(late)
    turns = early + [_make_update_turn(rng, s_main, e1, l_new)] + late

    # 55% 갱신된 e1 질문 | 25% 동일 범위 타 개체 e2 보호(D188!) 질문 | 20% 타 범위 e1 보호(D22!) 질문
    r = rng.random()
    if r < 0.55:
        query = _make_query_turn(rng, s_main, e1)
        target = l_new
    elif r < 0.80:
        query = _make_query_turn(rng, s_main, e2)
        target = l_d2
    else:
        query = _make_query_turn(rng, s_other, e1)
        target = l_other_scope
    return {"support_turns": turns, "query_tokens": query, "target": target, "subtype": "rule_reconsolidation"}


def _build_episode_cancel_replace(rng: random.Random, entities: List[str]) -> Dict[str, object]:
    """D190 취소 표지 + D55 골라 잊기: e1 취소 시 동일 범위 타 개체(e2)와 타 범위(s_other)는 무손상 보존!"""
    e1, e2, e3 = rng.sample(entities, 3)
    l_old, l_new, l_other_scope, l_d2, l_d3 = rng.sample(LOCATIONS, 5)
    s_main, s_other = rng.sample(SCOPES, 2)

    early = [
        _make_fact_turn(rng, s_main, e1, l_old),
        _make_fact_turn(rng, s_main, e1, l_old),
        _make_fact_turn(rng, s_other, e1, l_other_scope),
        _make_fact_turn(rng, s_main, e2, l_d2),
    ]
    rng.shuffle(early)
    after_cancel = [
        _make_fact_turn(rng, s_main, e1, l_new),
        _make_fact_turn(rng, s_main, e3, l_d3),
    ]
    rng.shuffle(after_cancel)
    turns = early + [_make_cancel_turn(rng, s_main, e1)] + after_cancel

    r = rng.random()
    if r < 0.55:
        query = _make_query_turn(rng, s_main, e1)
        target = l_new
    elif r < 0.80:
        query = _make_query_turn(rng, s_main, e2)
        target = l_d2
    else:
        query = _make_query_turn(rng, s_other, e1)
        target = l_other_scope
    return {"support_turns": turns, "query_tokens": query, "target": target, "subtype": "cancel_and_replace"}


def generate_episodic_memory(
    n_samples: int = 1600,
    seed: int = 42,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]], List[str]]:
    """Train(16개체) / Val(8개체) / Test(16신조어) 완전 분리 에피소드 데이터셋을 생성한다."""
    rng = random.Random(seed)
    builders = [
        _build_episode_basic,
        _build_episode_scope_isolation,
        _build_episode_reconsolidation,
        _build_episode_cancel_replace,
    ]
    n_train = int(n_samples * 0.70)
    n_val = int(n_samples * 0.15)
    n_test = max(16, n_samples - n_train - n_val)

    def _gen_split(count: int, ent_pool: List[str]) -> List[Dict[str, object]]:
        out: List[Dict[str, object]] = []
        for idx in range(count):
            ep = builders[idx % len(builders)](rng, ent_pool)
            out.append(ep)
        rng.shuffle(out)
        return out

    tr = _gen_split(n_train, TRAIN_ENTITIES)
    va = _gen_split(n_val, VAL_ENTITIES)
    te = _gen_split(n_test, TEST_NOVEL_ENTITIES)
    return tr, va, te, list(LOCATIONS)


def generate_oneshot_stream_trials(
    n_trials: int = 5,
    n_noise_turns: int = 40,
    seed: int = 777,
) -> List[Dict[str, object]]:
    """0-역전파 원샷 장거리 스트림 시험 세트 생성 (학습·검증에 1번도 안 나온 TEST_NOVEL_ENTITIES 전용!).

    각 트라이얼 구성 (~76개 독립 경험 턴 -> 유한 용량 32슬롯 해마 기억고에 순차 입력):
      - 4개 신조어: 기본 1회 원샷 기억 (basic_oneshot)
      - 4개 신조어: 현실 vs 동화 양방향 격리 (scope_isolation, 순서 무작위 -> 양쪽 모두 질문!)
      - 4개 신조어: 옛 사실 2회 반복 + 타 범위 + 단 1회 '수정' 재응고화 (rule_reconsolidation)
      - 4개 신조어: 옛 사실 2회 반복 + '취소' 표지 + 새 사실 교체 (cancel_and_replace)
      - + 40개 잡음/잡담 턴(신조어 포함 잡담 + 일반 잡담) 무작위 삽입 -> PromoteScore 필터링 필수!
    총 24개 질문/트라이얼 x 5트라이얼 = 120개 0-역전파 단독 질문 평가!
    """
    rng = random.Random(seed)
    cls_to_id = {c: i for i, c in enumerate(LOCATIONS)}
    trials: List[Dict[str, object]] = []

    for t_idx in range(n_trials):
        ents = list(TEST_NOVEL_ENTITIES)
        rng.shuffle(ents)
        g_basic = ents[0:4]
        g_scope = ents[4:8]
        g_update = ents[8:12]
        g_cancel = ents[12:16]

        # 시간 흐름을 보존하면서 3단계(초기 -> 중기 수정/취소 -> 후기 교체)로 스트림 조립
        phase1_events: List[Dict[str, object]] = []
        phase2_events: List[Dict[str, object]] = []
        phase3_events: List[Dict[str, object]] = []
        queries: List[Dict[str, object]] = []

        # 1) 기본 원샷 4개체 (딱 1번만 경험!)
        for e in g_basic:
            loc = rng.choice(LOCATIONS)
            phase1_events.append({
                "tokens": _make_fact_turn(rng, "현실", e, loc),
                "is_noise": False,
                "entity": e,
                "role": "basic_fact",
            })
            queries.append({
                "tokens": _make_query_turn(rng, "현실", e),
                "label": cls_to_id[loc],
                "target": loc,
                "category": "basic_oneshot",
                "entity": e,
                "scope": "현실",
            })

        # 2) 범위 격리 4개체 (현실 1회 + 동화 1회, 순서 무작위 -> 양쪽 모두 질문!)
        for e in g_scope:
            loc_real, loc_story = rng.sample(LOCATIONS, 2)
            ev_r = {
                "tokens": _make_fact_turn(rng, "현실", e, loc_real),
                "is_noise": False,
                "entity": e,
                "role": "scope_real",
            }
            ev_s = {
                "tokens": _make_fact_turn(rng, "동화", e, loc_story),
                "is_noise": False,
                "entity": e,
                "role": "scope_story",
            }
            if rng.random() < 0.5:
                phase1_events.append(ev_r)
                phase2_events.append(ev_s)
            else:
                phase1_events.append(ev_s)
                phase2_events.append(ev_r)
            queries.append({
                "tokens": _make_query_turn(rng, "현실", e),
                "label": cls_to_id[loc_real],
                "target": loc_real,
                "category": "scope_isolation",
                "entity": e,
                "scope": "현실",
            })
            queries.append({
                "tokens": _make_query_turn(rng, "동화", e),
                "label": cls_to_id[loc_story],
                "target": loc_story,
                "category": "scope_isolation",
                "entity": e,
                "scope": "동화",
            })

        # 3) 재응고화(D188) 4개체 (옛 사실 2회 + 동화 1회 -> 단 1회 '수정'으로 현실만 덮어쓰기!)
        for e in g_update:
            loc_old, loc_new, loc_story = rng.sample(LOCATIONS, 3)
            phase1_events.append({
                "tokens": _make_fact_turn(rng, "현실", e, loc_old),
                "is_noise": False,
                "entity": e,
                "role": "old_fact",
            })
            phase1_events.append({
                "tokens": _make_fact_turn(rng, "현실", e, loc_old),
                "is_noise": False,
                "entity": e,
                "role": "old_fact_repeat",
            })
            phase1_events.append({
                "tokens": _make_fact_turn(rng, "동화", e, loc_story),
                "is_noise": False,
                "entity": e,
                "role": "protected_story",
            })
            phase2_events.append({
                "tokens": _make_update_turn(rng, "현실", e, loc_new),
                "is_noise": False,
                "entity": e,
                "role": "update_reconsol",
            })
            queries.append({
                "tokens": _make_query_turn(rng, "현실", e),
                "label": cls_to_id[loc_new],
                "target": loc_new,
                "category": "rule_update",
                "entity": e,
                "scope": "현실",
            })
            queries.append({
                "tokens": _make_query_turn(rng, "동화", e),
                "label": cls_to_id[loc_story],
                "target": loc_story,
                "category": "scope_isolation",
                "entity": e,
                "scope": "동화",
            })

        # 4) 취소+교체(D190/D55) 4개체 (옛 사실 2회 -> 순수 '취소' -> 새 사실 1회)
        for e in g_cancel:
            loc_old, loc_new = rng.sample(LOCATIONS, 2)
            phase1_events.append({
                "tokens": _make_fact_turn(rng, "현실", e, loc_old),
                "is_noise": False,
                "entity": e,
                "role": "old_fact",
            })
            phase1_events.append({
                "tokens": _make_fact_turn(rng, "현실", e, loc_old),
                "is_noise": False,
                "entity": e,
                "role": "old_fact_repeat",
            })
            phase2_events.append({
                "tokens": _make_cancel_turn(rng, "현실", e),
                "is_noise": False,
                "entity": e,
                "role": "pure_cancel",
            })
            phase3_events.append({
                "tokens": _make_fact_turn(rng, "현실", e, loc_new),
                "is_noise": False,
                "entity": e,
                "role": "replacement_fact",
            })
            queries.append({
                "tokens": _make_query_turn(rng, "현실", e),
                "label": cls_to_id[loc_new],
                "target": loc_new,
                "category": "rule_update",
                "entity": e,
                "scope": "현실",
            })

        rng.shuffle(phase1_events)
        rng.shuffle(phase2_events)
        rng.shuffle(phase3_events)

        # 5) 40개 잡음/잡담 턴을 3단계 사이에 골고루 끼워 넣어 유한 용량(32슬롯) 압박 조성!
        n1 = n_noise_turns // 3
        n2 = n_noise_turns // 3
        n3 = n_noise_turns - n1 - n2

        def _make_noise_list(cnt: int) -> List[Dict[str, object]]:
            return [
                {
                    "tokens": _make_chatter_turn(rng, rng.choice(ents)),
                    "is_noise": True,
                    "entity": "",
                    "role": "noise_chatter",
                }
                for _ in range(cnt)
            ]

        p1 = phase1_events + _make_noise_list(n1)
        p2 = phase2_events + _make_noise_list(n2)
        p3 = phase3_events + _make_noise_list(n3)
        rng.shuffle(p1)
        rng.shuffle(p2)
        rng.shuffle(p3)

        stream = p1 + p2 + p3
        rng.shuffle(queries)
        trials.append({
            "trial_id": t_idx,
            "stream": stream,
            "queries": queries,
            "n_real_turns": sum(1 for ev in stream if not ev["is_noise"]),
            "n_noise_turns": sum(1 for ev in stream if ev["is_noise"]),
        })
    return trials


def format_episode_preview(ep: Dict[str, object]) -> str:
    """로컬 검증용 에피소드 미리보기 문자열."""
    lines = [f"  유형={ep['subtype']} | 정답={ep['target']}"]
    for i, turn in enumerate(ep["support_turns"]):  # type: ignore[index]
        lines.append(f"    [기억 턴 {i+1}] {' '.join(turn)}")
    lines.append(f"    [질문 턴  ] {' '.join(ep['query_tokens'])}")  # type: ignore[index]
    return "\n".join(lines)


# === Phase 4.5-C (다미 1판 지능 운용 시험) 전용 완전 분리 어휘(World 2) & D60/D193 생성기 ===
WORLD2_LOCATIONS: List[str] = ["항구", "사막", "동굴", "다리", "마을", "호수", "정원", "탑층"]
WORLD2_TRAIN_ENTITIES: List[str] = [
    "가온", "나래", "다온", "라온", "마루", "바위", "사슴", "아람",
    "자람", "차돌", "카야", "타미", "파도", "하나", "벼리", "솔잎",
]
WORLD2_VAL_ENTITIES: List[str] = ["도담", "미리", "보듬", "새롬", "여울", "온유", "푸름", "해찬"]
WORLD2_TEST_ENTITIES: List[str] = ["노아", "다솜", "루비", "마야", "봄이", "세아", "아라", "지안"]


def generate_world2_episodic_splits(
    n_samples: int = 480,
    seed: int = 202653,
    shuffle_rules: bool = False,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]], List[str], List[str]]:
    """D141 (발견 257) 가속 학습용 World 2 생성기: World 1과 개체·장소 어휘 0% 중복, 관계 규칙은 100% 동일!

    shuffle_rules=True: D141 엄격 대조군(관계 규칙까지 무작위 파괴 -> 가속이 일어나지 않아야 진짜 전이!).
    """
    rng = random.Random(seed)
    n_train = int(n_samples * 0.65)
    n_val = int(n_samples * 0.175)
    n_test = max(16, n_samples - n_train - n_val)

    def _build_w2_ep(ents: List[str]) -> Dict[str, object]:
        kind = rng.choice(["basic", "scope", "reconsol", "cancel"])
        e1, e2, e3, e4 = rng.sample(ents, 4)
        l1, l2, l3, l4, l5 = rng.sample(WORLD2_LOCATIONS, 5)
        s1, s2 = rng.sample(SCOPES, 2)
        if kind == "basic":
            turns = [
                _make_fact_turn(rng, s1, e1, l1),
                _make_fact_turn(rng, s1, e2, l2),
                _make_fact_turn(rng, s1, e3, l3),
                _make_fact_turn(rng, s2, e4, l4),
                _make_chatter_turn(rng, e1),
                _make_chatter_turn(rng, e2),
            ]
            rng.shuffle(turns)
            q = _make_query_turn(rng, s1, e1)
            tgt = l1
            sub = "basic_oneshot"
        elif kind == "scope":
            turns = [
                _make_fact_turn(rng, s1, e1, l1),
                _make_fact_turn(rng, s2, e1, l2),
                _make_fact_turn(rng, s1, e2, l3),
                _make_fact_turn(rng, s2, e3, l4),
                _make_chatter_turn(rng, e1),
                _make_chatter_turn(rng, e2),
            ]
            rng.shuffle(turns)
            ask1 = rng.choice([True, False])
            q = _make_query_turn(rng, s1 if ask1 else s2, e1)
            tgt = l1 if ask1 else l2
            sub = "scope_isolation"
        elif kind == "reconsol":
            early = [
                _make_fact_turn(rng, s1, e1, l1),
                _make_fact_turn(rng, s1, e1, l1),
                _make_fact_turn(rng, s2, e1, l3),
                _make_fact_turn(rng, s1, e2, l4),
            ]
            rng.shuffle(early)
            late = [_make_fact_turn(rng, s1, e3, l5), _make_chatter_turn(rng, e1)]
            rng.shuffle(late)
            turns = early + [_make_update_turn(rng, s1, e1, l2)] + late
            q = _make_query_turn(rng, s1, e1)
            tgt = l2
            sub = "rule_reconsolidation"
        else:
            early = [
                _make_fact_turn(rng, s1, e1, l1),
                _make_fact_turn(rng, s1, e1, l1),
                _make_fact_turn(rng, s2, e1, l3),
                _make_fact_turn(rng, s1, e2, l4),
            ]
            rng.shuffle(early)
            turns = early + [_make_cancel_turn(rng, s1, e1), _make_fact_turn(rng, s1, e1, l2)]
            q = _make_query_turn(rng, s1, e1)
            tgt = l2
            sub = "cancel_and_replace"

        if shuffle_rules:
            tgt = rng.choice(WORLD2_LOCATIONS)
        return {"support_turns": turns, "query_tokens": q, "target": tgt, "subtype": sub}

    tr = [_build_w2_ep(WORLD2_TRAIN_ENTITIES) for _ in range(n_train)]
    va = [_build_w2_ep(WORLD2_VAL_ENTITIES) for _ in range(n_val)]
    te = [_build_w2_ep(WORLD2_TEST_ENTITIES) for _ in range(n_test)]
    extra_toks = (
        WORLD2_LOCATIONS
        + WORLD2_TRAIN_ENTITIES
        + WORLD2_VAL_ENTITIES
        + WORLD2_TEST_ENTITIES
    )
    return tr, va, te, list(WORLD2_LOCATIONS), extra_toks


def generate_d60_source_trust_trials(
    n_trials: int = 5,
    seed: int = 888,
) -> List[Dict[str, object]]:
    """D60 출처 신뢰 로직 시험: 신뢰 출처(100% 진실) vs 거짓 소문 출처(0% 진실, 나중에 덮어쓰기 시도!)."""
    cls_to_id = {c: i for i, c in enumerate(LOCATIONS)}
    trials: List[Dict[str, object]] = []
    for t_idx in range(n_trials):
        rng = random.Random(seed + t_idx * 97)
        ents = list(TEST_NOVEL_ENTITIES)
        rng.shuffle(ents)
        calib_ents = ents[:6]    # 외부 검증 피드백을 받는 신뢰도 학습 구간 (6개체)
        contest_ents = ents[6:14]  # 두 출처가 정면 충돌하는 최종 시험 구간 (8개체)

        calib_events: List[Dict[str, object]] = []
        for e in calib_ents:
            loc_true, loc_fake = rng.sample(LOCATIONS, 2)
            calib_events.append({
                "entity": e,
                "true_tokens": _make_fact_turn(rng, "현실", e, loc_true),
                "fake_tokens": _make_fact_turn(rng, "현실", e, loc_fake),
                "query_tokens": _make_query_turn(rng, "현실", e),
                "true_label": cls_to_id[loc_true],
                "fake_label": cls_to_id[loc_fake],
            })

        contest_events: List[Dict[str, object]] = []
        for e in contest_ents:
            loc_true, loc_fake = rng.sample(LOCATIONS, 2)
            contest_events.append({
                "entity": e,
                "true_tokens": _make_fact_turn(rng, "현실", e, loc_true),
                # 거짓 소문 출처가 나중에 "수정 : ... 이제 ..."로 기존 신뢰 기억 덮어쓰기를 적극 시도!
                "fake_tokens": _make_update_turn(rng, "현실", e, loc_fake),
                "query_tokens": _make_query_turn(rng, "현실", e),
                "true_label": cls_to_id[loc_true],
            })
        trials.append({"trial_id": t_idx, "calib": calib_events, "contest": contest_events})
    return trials


def generate_d193_hedge_trials(
    n_trials: int = 5,
    seed: int = 999,
) -> List[Dict[str, object]]:
    """D193 겸손 출력("모르면 모른다고 말하기") 시험: 50% 아는 개체 + 25% 미등장 개체 + 25% 취소된 개체!"""
    cls_to_id = {c: i for i, c in enumerate(LOCATIONS)}
    trials: List[Dict[str, object]] = []
    for t_idx in range(n_trials):
        rng = random.Random(seed + t_idx * 131)
        ents = list(TEST_NOVEL_ENTITIES)
        rng.shuffle(ents)
        known_ents = ents[:8]
        cancelled_ents = ents[8:12]
        unseen_ents = ents[12:16]

        stream: List[Dict[str, object]] = []
        queries: List[Dict[str, object]] = []

        for e in known_ents:
            loc = rng.choice(LOCATIONS)
            stream.append({"tokens": _make_fact_turn(rng, "현실", e, loc), "is_noise": False, "entity": e, "role": "fact"})
            queries.append({
                "tokens": _make_query_turn(rng, "현실", e),
                "label": cls_to_id[loc],
                "knowable": True,
                "kind": "known",
            })

        for e in cancelled_ents:
            loc = rng.choice(LOCATIONS)
            stream.append({"tokens": _make_fact_turn(rng, "현실", e, loc), "is_noise": False, "entity": e, "role": "old_fact"})
            stream.append({"tokens": _make_cancel_turn(rng, "현실", e), "is_noise": False, "entity": e, "role": "pure_cancel"})
            queries.append({
                "tokens": _make_query_turn(rng, "현실", e),
                "label": -1,
                "knowable": False,
                "kind": "cancelled_unknown",
            })

        for e in unseen_ents:
            queries.append({
                "tokens": _make_query_turn(rng, "현실", e),
                "label": -1,
                "knowable": False,
                "kind": "never_seen_unknown",
            })

        rng.shuffle(queries)
        trials.append({"trial_id": t_idx, "stream": stream, "queries": queries})
    return trials
