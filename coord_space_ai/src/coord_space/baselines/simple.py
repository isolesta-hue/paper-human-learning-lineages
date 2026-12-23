"""순수 Python 단순 기준선 (Majority, Surface Frame/Bigram).

로컬 저사양 PC에서도 1초 안에 과제 공정성(표면 통계 해킹 차단 여부)을 점검한다.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict

from ..tasks.harness import BenchmarkBundle


def _majority_accuracy(bundle: BenchmarkBundle) -> float:
    counts = Counter(s.label for s in bundle.train)
    maj = counts.most_common(1)[0][0]
    correct = sum(1 for s in bundle.test if s.label == maj)
    return correct / max(1, len(bundle.test))


def _surface_token_accuracy(bundle: BenchmarkBundle) -> float:
    """텍스트 과제용: 토큰-라벨 동시출현(표면 통계/틀) 단순 누적 기준선."""
    if bundle.modality == "vision":
        # 3면도 시각 과제에서는 단순 픽셀 총량 구간 기반 표면 다수결만 사용
        counts_by_key = defaultdict(Counter)
        global_cnt = Counter()
        for s in bundle.train:
            # 전체 3면도 점유 픽셀 총합을 4구간으로 양자화 (모든 장면에 4물체라 표면 해킹 불가)
            s_tot = sum(
                sum(sum(row) for row in plane[ch])
                for plane in s.init_views
                for ch in range(4)
            )
            key = int(s_tot // 6.0)
            counts_by_key[key][s.label] += 1
            global_cnt[s.label] += 1
        fallback = global_cnt.most_common(1)[0][0]
        correct = 0
        for s in bundle.test:
            s_tot = sum(
                sum(sum(row) for row in plane[ch])
                for plane in s.init_views
                for ch in range(4)
            )
            key = int(s_tot // 6.0)
            pred = counts_by_key[key].most_common(1)[0][0] if counts_by_key[key] else fallback
            if pred == s.label:
                correct += 1
        return correct / max(1, len(bundle.test))

    if bundle.modality not in ("text", "episodic", "multimodal", "ascii_multimodal"):
        # 물리 과제에서는 물체 유형 집합의 표면 다수결만 사용
        counts_by_key = defaultdict(Counter)
        global_cnt = Counter()
        for s in bundle.train:
            key = tuple(sorted(o["type_id"] for o in s.objects))
            counts_by_key[key][s.label] += 1
            global_cnt[s.label] += 1
        fallback = global_cnt.most_common(1)[0][0]
        correct = 0
        for s in bundle.test:
            key = tuple(sorted(o["type_id"] for o in s.objects))
            pred = counts_by_key[key].most_common(1)[0][0] if counts_by_key[key] else fallback
            if pred == s.label:
                correct += 1
        return correct / max(1, len(bundle.test))

    tok_label = defaultdict(Counter)
    bigram_label = defaultdict(Counter)
    global_cnt = Counter()
    for s in bundle.train:
        global_cnt[s.label] += 1
        for tok in s.tokens:
            tok_label[tok][s.label] += 1
        for i in range(len(s.tokens) - 1):
            bigram_label[(s.tokens[i], s.tokens[i + 1])][s.label] += 1

    n_cls = len(bundle.classes)
    correct = 0
    for s in bundle.test:
        scores = [0.0] * n_cls
        for tok in s.tokens:
            tot = sum(tok_label[tok].values()) + 1e-6
            for lbl, c in tok_label[tok].items():
                scores[lbl] += c / tot
        for i in range(len(s.tokens) - 1):
            bg = (s.tokens[i], s.tokens[i + 1])
            tot = sum(bigram_label[bg].values()) + 1e-6
            for lbl, c in bigram_label[bg].items():
                scores[lbl] += 1.5 * (c / tot)
        pred = max(range(n_cls), key=lambda k: scores[k])
        if pred == s.label:
            correct += 1
    return correct / max(1, len(bundle.test))


def evaluate_simple_baselines(bundle: BenchmarkBundle) -> Dict[str, float]:
    """우연 확률, 다수 클래스, 표면 통계(토큰+바이그램) 정확도를 반환한다."""
    return {
        "chance": 1.0 / len(bundle.classes),
        "majority": _majority_accuracy(bundle),
        "surface_stats": _surface_token_accuracy(bundle),
    }
