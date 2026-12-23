"""Benchmark v1 통합 하네스: 어휘 사전, 분할(Train/Val/Test), 셔플 대조 생성."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ..jamo import encode_tokens_to_jamo_ids
from .ascii_ladder import generate_ascii_ladder
from .embodied_counting import generate_embodied_counting
from .episodic_memory import ALL_ENTITIES, generate_episodic_memory
from .multimodal_memory import MM_ALL_ENTITIES, generate_multimodal_memory
from .natural_text import generate_natural_text
from .physics_3d import NUM_OBJ_TYPES, generate_physics_3d
from .relational_text import generate_relational_text
from .triplane_vision import generate_triplane_vision


MAX_SYLLABLES_PER_WORD: int = 6


class Vocab:
    """결정론적 토큰 사전."""

    PAD = "<PAD>"
    UNK = "<UNK>"

    def __init__(self) -> None:
        self.itos: List[str] = [self.PAD, self.UNK]
        self.stoi: Dict[str, int] = {self.PAD: 0, self.UNK: 1}

    def add(self, token: str) -> int:
        if token not in self.stoi:
            self.stoi[token] = len(self.itos)
            self.itos.append(token)
        return self.stoi[token]

    def encode(self, tokens: List[str]) -> List[int]:
        return [self.stoi.get(t, 1) for t in tokens]

    def __len__(self) -> int:
        return len(self.itos)


@dataclass
class TextSample:
    token_ids: List[int]
    tokens: List[str]
    label: int
    subtype: str
    jamo_ids: Optional[List[List[Tuple[int, int, int]]]] = None
    target_scalar: Optional[float] = None


@dataclass
class PhysicsSample:
    objects: List[Dict[str, object]]
    label: int
    target_pos: List[float]
    subtype: str


@dataclass
class VisionSample:
    init_views: List[List[List[List[float]]]]    # (3, 7, 10, 10)
    init_target: List[List[List[List[float]]]]   # (3, 4, 10, 10)
    future_views: List[List[List[List[float]]]]  # (3, 4, 10, 10)
    label: int
    target_pos: List[float]
    subtype: str


@dataclass
class EpisodicSample:
    support_turns: List[List[str]]
    support_token_ids: List[List[int]]
    support_jamo_ids: List[List[List[Tuple[int, int, int]]]]
    query_tokens: List[str]
    query_token_ids: List[int]
    query_jamo_ids: List[List[Tuple[int, int, int]]]
    tokens: List[str]       # 기준선(SmallMLP/SmallTransformer/Surface)용 평탄화 전체 시퀀스
    token_ids: List[int]
    label: int
    subtype: str


@dataclass
class MultimodalSample:
    """Phase 5 (Task M): 3면도 시각 + 한국어 규칙/수정/취소 + 143b 해마 기억 교차 모달 샘플."""

    support_turns: List[List[str]]
    support_token_ids: List[List[int]]
    support_jamo_ids: List[List[List[Tuple[int, int, int]]]]
    support_views: List[List[List[List[List[float]]]]]   # (M, 3, 7, 10, 10)
    support_has_vision: List[bool]                       # (M,)
    support_modal_ids: List[int]                         # (M,) 0=vision, 1=text
    support_vis_labels: List[int]                        # (M,) 학습 전용 시각 원형 물리 라벨 (-1=비시각)
    query_tokens: List[str]
    query_token_ids: List[int]
    query_jamo_ids: List[List[Tuple[int, int, int]]]
    query_init_views: List[List[List[List[float]]]]      # (3, 7, 10, 10) D17/시각복원 기준 장면
    query_init_target: List[List[List[List[float]]]]     # (3, 4, 10, 10)
    query_future_views: List[List[List[List[float]]]]    # (3, 4, 10, 10)
    tokens: List[str]
    token_ids: List[int]
    label: int
    subtype: str


@dataclass
class AsciiLadderSample:
    """Phase 5-B (Task S): 24×24 고해상도 아스키 아트 + 한국어 이중 표상 · 4D 압축 동일성 샘플."""

    tokens: List[str]
    token_ids: List[int]
    jamo_ids: List[List[Tuple[int, int, int]]]
    ascii_char_ids: List[List[int]]             # (24, 24) int
    ascii_ink_feats: List[List[List[float]]]    # (5, 24, 24) float
    has_ascii: bool
    scope_target: int                           # 0=그림판(Canvas), 1=글판(Text)
    target_occupancy: List[List[float]]         # (24, 24) 정준 24×24 점유 복원·생성 타겟
    whitespace_ratio: float
    label: int
    subtype: str
    ascii_preview: Optional[List[List[str]]] = None


@dataclass
class BenchmarkBundle:
    name: str
    modality: str  # "text", "physics", "vision", or "episodic"
    train: List[object]
    val: List[object]
    test: List[object]
    classes: List[str]
    vocab: Optional[Vocab] = None
    num_obj_types: int = NUM_OBJ_TYPES
    max_len: int = 0
    is_shuffled_control: bool = False


def _split_list(items: List[object], train_ratio: float = 0.7, val_ratio: float = 0.15):
    n = len(items)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return items[:n_train], items[n_train : n_train + n_val], items[n_train + n_val :]


def make_shuffle_control(bundle: BenchmarkBundle, seed: int = 999) -> BenchmarkBundle:
    """학습 데이터의 라벨(및 목표 좌표)만 무작위로 섞은 셔플 대조 번들을 생성한다.

    정직한 모델이라면 셔플 대조로 학습했을 때 검증/테스트 정확도가 우연 수준으로 떨어져야 한다.
    """
    rng = random.Random(seed)
    labels = [s.label for s in bundle.train]
    rng.shuffle(labels)

    if bundle.modality == "text":
        scalars = [s.target_scalar for s in bundle.train]
        rng.shuffle(scalars)
        shuf_train = [
            TextSample(
                token_ids=list(s.token_ids),
                tokens=list(s.tokens),
                label=new_lbl,
                subtype=s.subtype,
                jamo_ids=s.jamo_ids,
                target_scalar=new_sc,
            )
            for s, new_lbl, new_sc in zip(bundle.train, labels, scalars)
        ]
    elif bundle.modality == "episodic":
        shuf_train = [
            EpisodicSample(
                support_turns=[list(t) for t in s.support_turns],
                support_token_ids=[list(t) for t in s.support_token_ids],
                support_jamo_ids=s.support_jamo_ids,
                query_tokens=list(s.query_tokens),
                query_token_ids=list(s.query_token_ids),
                query_jamo_ids=s.query_jamo_ids,
                tokens=list(s.tokens),
                token_ids=list(s.token_ids),
                label=new_lbl,
                subtype=s.subtype,
            )
            for s, new_lbl in zip(bundle.train, labels)
        ]
    elif bundle.modality == "multimodal":
        n_cls = max(1, len(bundle.classes))
        shuf_train = [
            MultimodalSample(
                support_turns=[list(t) for t in s.support_turns],
                support_token_ids=[list(t) for t in s.support_token_ids],
                support_jamo_ids=s.support_jamo_ids,
                support_views=s.support_views,
                support_has_vision=list(s.support_has_vision),
                support_modal_ids=list(s.support_modal_ids),
                support_vis_labels=[rng.randrange(n_cls) if vl >= 0 else -1 for vl in s.support_vis_labels],
                query_tokens=list(s.query_tokens),
                query_token_ids=list(s.query_token_ids),
                query_jamo_ids=s.query_jamo_ids,
                query_init_views=s.query_init_views,
                query_init_target=s.query_init_target,
                query_future_views=s.query_future_views,
                tokens=list(s.tokens),
                token_ids=list(s.token_ids),
                label=new_lbl,
                subtype=s.subtype,
            )
            for s, new_lbl in zip(bundle.train, labels)
        ]
    elif bundle.modality == "ascii_multimodal":
        occs = [s.target_occupancy for s in bundle.train]
        rng.shuffle(occs)
        shuf_train = [
            AsciiLadderSample(
                tokens=list(s.tokens),
                token_ids=list(s.token_ids),
                jamo_ids=s.jamo_ids,
                ascii_char_ids=s.ascii_char_ids,
                ascii_ink_feats=s.ascii_ink_feats,
                has_ascii=s.has_ascii,
                scope_target=s.scope_target,
                target_occupancy=new_occ,
                whitespace_ratio=s.whitespace_ratio,
                label=new_lbl,
                subtype=s.subtype,
                ascii_preview=s.ascii_preview,
            )
            for s, new_lbl, new_occ in zip(bundle.train, labels, occs)
        ]
    elif bundle.modality == "vision":
        positions = [list(s.target_pos) for s in bundle.train]
        futs = [s.future_views for s in bundle.train]
        rng.shuffle(positions)
        rng.shuffle(futs)
        shuf_train = [
            VisionSample(
                init_views=s.init_views,
                init_target=s.init_target,
                future_views=new_fut,
                label=new_lbl,
                target_pos=new_pos,
                subtype=s.subtype,
            )
            for s, new_lbl, new_pos, new_fut in zip(bundle.train, labels, positions, futs)
        ]
    else:
        positions = [list(s.target_pos) for s in bundle.train]
        rng.shuffle(positions)
        shuf_train = [
            PhysicsSample(
                objects=s.objects,
                label=new_lbl,
                target_pos=new_pos,
                subtype=s.subtype,
            )
            for s, new_lbl, new_pos in zip(bundle.train, labels, positions)
        ]

    return BenchmarkBundle(
        name=f"{bundle.name}_shuffle",
        modality=bundle.modality,
        train=shuf_train,
        val=bundle.val,
        test=bundle.test,
        classes=list(bundle.classes),
        vocab=bundle.vocab,
        num_obj_types=bundle.num_obj_types,
        max_len=bundle.max_len,
        is_shuffled_control=True,
    )


def build_benchmark_v1(
    task_name: str,
    n_samples: int = 2400,
    seed: int = 42,
) -> BenchmarkBundle:
    """Task A / B / C 중 하나를 BenchmarkBundle로 빌드한다."""
    if task_name in ("task_a", "relational_text"):
        raw, classes = generate_relational_text(n_samples=n_samples, seed=seed)
        modality = "text"
    elif task_name in ("task_b", "natural_text"):
        raw, classes = generate_natural_text(n_samples=n_samples, seed=seed)
        modality = "text"
    elif task_name in ("task_c", "physics_3d"):
        raw, classes = generate_physics_3d(n_samples=n_samples, seed=seed)
        modality = "physics"
    elif task_name in ("task_d", "embodied_counting"):
        raw, classes = generate_embodied_counting(n_samples=n_samples, seed=seed)
        modality = "text"
    elif task_name in ("task_v", "triplane_vision"):
        raw, classes = generate_triplane_vision(n_samples=n_samples, seed=seed)
        modality = "vision"
    elif task_name in ("task_e", "episodic_memory"):
        tr_raw, va_raw, te_raw, classes = generate_episodic_memory(n_samples=n_samples, seed=seed)
        cls_to_id = {c: i for i, c in enumerate(classes)}
        vocab = Vocab()
        # 공정 비교: SmallMLP/SmallTransformer가 신조어에서 <UNK> 붕괴를 겪지 않도록 전 개체명 ID를 사전 등록
        for ent in ALL_ENTITIES:
            vocab.add(ent)
        for item in tr_raw + va_raw + te_raw:
            for turn in item["support_turns"]:
                for tok in turn:
                    vocab.add(tok)
            for tok in item["query_tokens"]:
                vocab.add(tok)

        def _pack_ep(items: List[Dict[str, object]]) -> List[EpisodicSample]:
            packed: List[EpisodicSample] = []
            for item in items:
                s_turns: List[List[str]] = item["support_turns"]  # type: ignore[assignment]
                q_toks: List[str] = item["query_tokens"]  # type: ignore[assignment]
                flat_toks: List[str] = []
                for t in s_turns:
                    flat_toks.extend(t)
                flat_toks.extend(q_toks)
                packed.append(
                    EpisodicSample(
                        support_turns=s_turns,
                        support_token_ids=[vocab.encode(t) for t in s_turns],
                        support_jamo_ids=[
                            encode_tokens_to_jamo_ids(t, max_syllables=MAX_SYLLABLES_PER_WORD) for t in s_turns
                        ],
                        query_tokens=q_toks,
                        query_token_ids=vocab.encode(q_toks),
                        query_jamo_ids=encode_tokens_to_jamo_ids(q_toks, max_syllables=MAX_SYLLABLES_PER_WORD),
                        tokens=flat_toks,
                        token_ids=vocab.encode(flat_toks),
                        label=cls_to_id[item["target"]],  # type: ignore[index]
                        subtype=str(item["subtype"]),
                    )
                )
            return packed

        tr_ep = _pack_ep(tr_raw)
        va_ep = _pack_ep(va_raw)
        te_ep = _pack_ep(te_raw)
        max_flat = max(len(s.token_ids) for s in tr_ep + va_ep + te_ep)
        return BenchmarkBundle(
            name=task_name,
            modality="episodic",
            train=tr_ep,
            val=va_ep,
            test=te_ep,
            classes=classes,
            vocab=vocab,
            max_len=max_flat,
        )
    elif task_name in ("task_m", "multimodal_memory"):
        tr_raw, va_raw, te_raw, classes = generate_multimodal_memory(n_samples=n_samples, seed=seed)
        cls_to_id = {c: i for i, c in enumerate(classes)}
        vocab = Vocab()
        for ent in MM_ALL_ENTITIES:
            vocab.add(ent)
        for item in tr_raw + va_raw + te_raw:
            for turn in item["support_turns"]:
                for tok in turn["tokens"]:  # type: ignore[index]
                    vocab.add(tok)
            for tok in item["query_tokens"]:
                vocab.add(tok)

        def _pack_mm(items: List[Dict[str, object]]) -> List[MultimodalSample]:
            packed: List[MultimodalSample] = []
            for item in items:
                raw_turns: List[Dict[str, object]] = item["support_turns"]  # type: ignore[assignment]
                s_turns = [list(t["tokens"]) for t in raw_turns]  # type: ignore[arg-type]
                q_toks: List[str] = list(item["query_tokens"])  # type: ignore[arg-type]
                flat_toks: List[str] = []
                for t in s_turns:
                    flat_toks.extend(t)
                flat_toks.extend(q_toks)
                packed.append(
                    MultimodalSample(
                        support_turns=s_turns,
                        support_token_ids=[vocab.encode(t) for t in s_turns],
                        support_jamo_ids=[
                            encode_tokens_to_jamo_ids(t, max_syllables=MAX_SYLLABLES_PER_WORD) for t in s_turns
                        ],
                        support_views=[t["views"] for t in raw_turns],  # type: ignore[misc]
                        support_has_vision=[bool(t["has_vision"]) for t in raw_turns],
                        support_modal_ids=[int(t["modal_id"]) for t in raw_turns],  # type: ignore[arg-type]
                        support_vis_labels=[
                            cls_to_id[t["base_outcome"]] if (bool(t["has_vision"]) and "base_outcome" in t) else -1
                            for t in raw_turns
                        ],
                        query_tokens=q_toks,
                        query_token_ids=vocab.encode(q_toks),
                        query_jamo_ids=encode_tokens_to_jamo_ids(q_toks, max_syllables=MAX_SYLLABLES_PER_WORD),
                        query_init_views=item["query_init_views"],      # type: ignore[arg-type]
                        query_init_target=item["query_init_target"],    # type: ignore[arg-type]
                        query_future_views=item["query_future_views"],  # type: ignore[arg-type]
                        tokens=flat_toks,
                        token_ids=vocab.encode(flat_toks),
                        label=cls_to_id[item["target"]],  # type: ignore[index]
                        subtype=str(item["subtype"]),
                    )
                )
            return packed

        tr_mm = _pack_mm(tr_raw)
        va_mm = _pack_mm(va_raw)
        te_mm = _pack_mm(te_raw)
        max_flat = max(len(s.token_ids) for s in tr_mm + va_mm + te_mm)
        return BenchmarkBundle(
            name=task_name,
            modality="multimodal",
            train=tr_mm,
            val=va_mm,
            test=te_mm,
            classes=classes,
            vocab=vocab,
            max_len=max_flat,
        )
    elif task_name in ("task_s", "ascii_ladder"):
        tr_raw, va_raw, te_raw, classes = generate_ascii_ladder(n_samples=n_samples, seed=seed)
        vocab = Vocab()
        for item in tr_raw + va_raw + te_raw:
            for tok in item["tokens"]:  # type: ignore[union-attr]
                vocab.add(tok)

        def _pack_ascii(items: List[Dict[str, object]]) -> List[AsciiLadderSample]:
            packed: List[AsciiLadderSample] = []
            for item in items:
                toks: List[str] = list(item["tokens"])  # type: ignore[arg-type]
                packed.append(
                    AsciiLadderSample(
                        tokens=toks,
                        token_ids=vocab.encode(toks),
                        jamo_ids=encode_tokens_to_jamo_ids(toks, max_syllables=MAX_SYLLABLES_PER_WORD),
                        ascii_char_ids=item["ascii_char_ids"],      # type: ignore[arg-type]
                        ascii_ink_feats=item["ascii_ink_feats"],    # type: ignore[arg-type]
                        has_ascii=bool(item["has_ascii"]),
                        scope_target=int(item["scope_target"]),     # type: ignore[arg-type]
                        target_occupancy=item["target_occupancy"],  # type: ignore[arg-type]
                        whitespace_ratio=float(item["whitespace_ratio"]),  # type: ignore[arg-type]
                        label=int(item["label"]),                   # type: ignore[arg-type]
                        subtype=str(item["subtype"]),
                        ascii_preview=item.get("ascii_preview"),    # type: ignore[arg-type]
                    )
                )
            return packed

        tr_as = _pack_ascii(tr_raw)
        va_as = _pack_ascii(va_raw)
        te_as = _pack_ascii(te_raw)
        max_len = max(len(s.token_ids) for s in tr_as + va_as + te_as)
        return BenchmarkBundle(
            name=task_name,
            modality="ascii_multimodal",
            train=tr_as,
            val=va_as,
            test=te_as,
            classes=classes,
            vocab=vocab,
            max_len=max_len,
        )
    else:
        raise ValueError(f"알 수 없는 과제명: {task_name}")

    cls_to_id = {c: i for i, c in enumerate(classes)}

    if modality == "text":
        vocab = Vocab()
        for item in raw:
            for tok in item["tokens"]:
                vocab.add(tok)
        samples = [
            TextSample(
                token_ids=vocab.encode(item["tokens"]),
                tokens=item["tokens"],
                label=cls_to_id[item["target"]],
                subtype=item["subtype"],
                jamo_ids=encode_tokens_to_jamo_ids(item["tokens"], max_syllables=MAX_SYLLABLES_PER_WORD),
                target_scalar=item.get("target_scalar"),
            )
            for item in raw
        ]
        max_len = max(len(s.token_ids) for s in samples)
        tr, va, te = _split_list(samples)
        return BenchmarkBundle(
            name=task_name,
            modality="text",
            train=tr,
            val=va,
            test=te,
            classes=classes,
            vocab=vocab,
            max_len=max_len,
        )

    if modality == "vision":
        samples_v = [
            VisionSample(
                init_views=item["init_views"],
                init_target=item["init_target"],
                future_views=item["future_views"],
                label=cls_to_id[item["target"]],
                target_pos=item["target_pos"],
                subtype=item["subtype"],
            )
            for item in raw
        ]
        tr, va, te = _split_list(samples_v)
        return BenchmarkBundle(
            name=task_name,
            modality="vision",
            train=tr,
            val=va,
            test=te,
            classes=classes,
            vocab=None,
            num_obj_types=NUM_OBJ_TYPES,
            max_len=4,
        )

    samples_p = [
        PhysicsSample(
            objects=item["objects"],
            label=cls_to_id[item["target"]],
            target_pos=item["target_pos"],
            subtype=item["subtype"],
        )
        for item in raw
    ]
    max_len = max(len(s.objects) for s in samples_p)
    tr, va, te = _split_list(samples_p)
    return BenchmarkBundle(
        name=task_name,
        modality="physics",
        train=tr,
        val=va,
        test=te,
        classes=classes,
        vocab=None,
        num_obj_types=NUM_OBJ_TYPES,
        max_len=max_len,
    )
