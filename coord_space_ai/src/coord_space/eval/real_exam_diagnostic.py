r"""Stage 4A: 실제 공개 공식 기출(한국 수능 HAE_RAE · KMMLU · 미국 College Board SAT) 정직 진단 엔진 (`real_exam_diagnostic.py`).

원칙 (100% 과학적 정직성 · 치팅 0%):
  - 허깅페이스 Datasets Server에서 실시간 스트리밍한 **실제 공식 공개 시험 기출 640문항**
    (`HAERAE-HUB/HAE_RAE_BENCH_1.1` 수능 지리/정법/사문/독해 200문항 +
     `HAERAE-HUB/KMMLU` 수학/화학/생물/경제/전산/한국사 240문항 +
     `dmayhem93/agieval-sat-math` 100문항 + `dmayhem93/agieval-sat-en` 100문항)을
    **현재 다미 Stage 3B-7 졸업 두뇌(`300`건) + 오프라인 `.helixlib v4` (`624`p) 그대로** 응시시킨다.
  - 억지 꼼수나 정답 유출 없이 ① **정직 기권 모드(Abstention-Aware)** ② **강제 선택 모드(Forced-Choice vs 무작위 찍기)**
    ③ **5대 실패 원인(병목) 자동 정량 분류**를 측정해, Stage 4C 성능 도약의 명확한 공학적 기준선(Baseline)을 확립한다!
"""

from __future__ import annotations

import ast
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..agent import HelixUnifiedAgent
from ..dna_vault.acoustic_wave_memory import JamoPhaseWaveEncoder, _unit_phase_from_seed
from ..world3a.external_library import ExternalReferenceShelf
from ..world3a.hf_fairy_loader import fetch_hf_rows


# ----------------------------------------------------------------------
# 1. 실제 공개 기출 3대 코퍼스 로더 (실시간 경량 스트리밍 — 로컬 대용량 다운로드 0!)
# ----------------------------------------------------------------------
def _parse_haerae_options(raw_opt: Any) -> List[str]:
    if isinstance(raw_opt, list):
        return [str(x).strip() for x in raw_opt]
    s = str(raw_opt or "").strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed]
        except Exception:
            pass
    return [p.strip() for p in s.split("|") if p.strip()]


def _parse_letter_answer(ans_str: Any) -> int:
    s = str(ans_str or "").strip().upper()
    m = re.search(r"([A-E])", s)
    if m:
        return ord(m.group(1)) - ord("A")
    m_num = re.search(r"([1-5])", s)
    if m_num:
        return int(m_num.group(1)) - 1
    return -1


def load_real_korean_csat_haerae(per_subject: int = 50) -> List[Dict[str, Any]]:
    """`HAERAE-HUB/HAE_RAE_BENCH_1.1` 실제 한국 수능(지리·정법·사문·장문독해) 기출 스트리밍."""
    specs = [
        ("csat_law", "수능 정치와법"),
        ("csat_socio", "수능 사회문화"),
        ("csat_geo", "수능 지리"),
        ("reading_comprehension", "수능급 국어독해"),
    ]
    items: List[Dict[str, Any]] = []
    for cfg, label in specs:
        rows, _ = fetch_hf_rows("HAERAE-HUB/HAE_RAE_BENCH_1.1", config=cfg, split="test", offset=0, limit=per_subject)
        for i, row in enumerate(rows):
            opts = _parse_haerae_options(row.get("options", ""))
            gold = _parse_letter_answer(row.get("answer", ""))
            if len(opts) < 2 or not (0 <= gold < len(opts)):
                continue
            items.append(
                {
                    "id": f"HAERAE_{cfg}_{i:03d}",
                    "suite": "KR_CSAT_HAERAE",
                    "subject": label,
                    "lang": "ko",
                    "query": str(row.get("query", "")).strip(),
                    "choices": opts,
                    "gold_idx": gold,
                    "num_choices": len(opts),
                }
            )
    return items


def load_real_korean_kmmlu(per_subject: int = 40) -> List[Dict[str, Any]]:
    """`HAERAE-HUB/KMMLU` 실제 한국 국가시험·수능급 객관식 6개 과목 스트리밍."""
    specs = [
        ("Math", "KMMLU 수학"),
        ("Chemistry", "KMMLU 화학"),
        ("Biology", "KMMLU 생물"),
        ("Economics", "KMMLU 경제"),
        ("Computer-Science", "KMMLU 전산"),
        ("Korean-History", "KMMLU 한국사"),
    ]
    items: List[Dict[str, Any]] = []
    for cfg, label in specs:
        rows, _ = fetch_hf_rows("HAERAE-HUB/KMMLU", config=cfg, split="test", offset=0, limit=per_subject)
        for i, row in enumerate(rows):
            opts = [str(row.get(k, "")).strip() for k in ("A", "B", "C", "D")]
            gold = _parse_letter_answer(row.get("answer", ""))
            if not (0 <= gold < 4):
                continue
            items.append(
                {
                    "id": f"KMMLU_{cfg}_{i:03d}",
                    "suite": "KR_KMMLU",
                    "subject": label,
                    "lang": "ko",
                    "query": str(row.get("question", "")).strip(),
                    "choices": opts,
                    "gold_idx": gold,
                    "num_choices": 4,
                }
            )
    return items


def load_real_us_sat_agieval(math_limit: int = 100, en_limit: int = 100) -> List[Dict[str, Any]]:
    """`dmayhem93/agieval-sat-math` & `agieval-sat-en` 실제 College Board SAT 기출 스트리밍."""
    items: List[Dict[str, Any]] = []
    specs = [
        ("dmayhem93/agieval-sat-math", "US_SAT_MATH", "SAT Math (Official)", math_limit),
        ("dmayhem93/agieval-sat-en", "US_SAT_EN", "SAT Reading (Official)", en_limit),
    ]
    for ds, suite, label, lim in specs:
        rows, _ = fetch_hf_rows(ds, config="default", split="test", offset=0, limit=lim)
        for i, row in enumerate(rows):
            raw_choices = row.get("choices", [])
            if isinstance(raw_choices, str):
                try:
                    raw_choices = ast.literal_eval(raw_choices)
                except Exception:
                    raw_choices = []
            choices = [re.sub(r"^\([A-E]\)\s*", "", str(c).strip()) for c in raw_choices]
            gold_raw = row.get("gold", [])
            gold = int(gold_raw[0]) if isinstance(gold_raw, list) and gold_raw else int(gold_raw)
            if len(choices) < 2 or not (0 <= gold < len(choices)):
                continue
            q_txt = str(row.get("query", "")).strip()
            # 'Answer Choices:' 이후 반복 선지 꼬리 제거해 순수 지문·질문만 추출
            q_clean = re.split(r"Answer Choices:", q_txt, maxsplit=1)[0].strip()
            items.append(
                {
                    "id": f"{suite}_{i:03d}",
                    "suite": suite,
                    "subject": label,
                    "lang": "en",
                    "query": q_clean,
                    "choices": choices,
                    "gold_idx": gold,
                    "num_choices": len(choices),
                }
            )
    return items


# ----------------------------------------------------------------------
# 2. 0% Attention 파동 기반 현재 다미 실전 진단 평가기 (치팅 0%!)
# ----------------------------------------------------------------------
_KO_STOP = {
    "다음", "대한", "옳은", "설명", "것은", "무엇", "보기", "고른", "가장", "적절한", "않은",
    "있는", "없는", "하는", "되는", "이다", "있다", "없다", "경우", "관한", "위해", "통해",
    "에서", "으로", "하고", "하며", "때문", "그림", "자료", "지문", "질문", "대답", "밑줄",
}
_EN_STOP = {
    "the", "and", "that", "this", "with", "from", "have", "were", "which", "what", "when",
    "where", "about", "into", "their", "there", "these", "those", "most", "best", "based",
    "passage", "author", "line", "lines", "value", "following", "according", "would", "could",
}


def _extract_tokens(text: str) -> List[str]:
    ko = [w for w in re.findall(r"[가-힣]{2,}", text) if w not in _KO_STOP]
    en = [w.lower() for w in re.findall(r"[A-Za-z]{3,}", text) if w.lower() not in _EN_STOP]
    nums = re.findall(r"\d+(?:\.\d+)?", text)
    return ko + en + nums


def _text_to_wave(text: str, encoder: JamoPhaseWaveEncoder, cache: Dict[str, np.ndarray]) -> np.ndarray:
    """텍스트 토큰 집합을 `0% Attention` 복소 단위 파동 중첩으로 인코딩 (결정론 SHA-256 + 자모 파동)."""
    toks = _extract_tokens(text)[:64]
    if not toks:
        return np.zeros(encoder.wave_dim, dtype=np.complex64)
    acc = np.zeros(encoder.wave_dim, dtype=np.complex64)
    for tk in toks:
        w = cache.get(tk)
        if w is None:
            w = _unit_phase_from_seed(f"EXAM_TOK::{tk}", encoder.wave_dim) / math.sqrt(float(encoder.wave_dim))
            cache[tk] = w
        acc = acc + w
    norm = float(np.sqrt(np.sum(np.abs(acc) ** 2))) + 1e-8
    return (acc / norm).astype(np.complex64)


def _classify_bottleneck(item: Dict[str, Any], brain_hits: int, lib_hits: int) -> str:
    """실패·기권 문항의 5대 근본 병목을 자동 분류한다."""
    q = item["query"]
    opts_joined = " ".join(item["choices"])
    # 1) 한국 수능 <보기> ㄱ,ㄴ,ㄷ,ㄹ 조합 논리
    if ("<보기>" in q or "ㄱ," in opts_joined or "ㄴ," in opts_joined) and item["lang"] == "ko":
        return "MULTI_STATEMENT_LOGIC (<보기> ㄱ·ㄴ·ㄷ 조합 논리)"
    # 2) 범용 수식·대수·미적분·LaTeX 솔버 필요
    if (
        item["suite"] == "US_SAT_MATH"
        or "수학" in item["subject"]
        or bool(re.search(r"(\\frac|\\int|\\sqrt|=|\^2|\$.*\$|[0-9]+\s*[\+\-\*/]\s*[0-9x])", q))
    ):
        return "SYMBOLIC_ALGEBRA_MATH (범용 수식·대수·미적분 솔버 부재)"
    # 3) 장문 독해·부정 질문("적절하지 않은", "NOT", "EXCEPT")
    if len(q) >= 260 or item["suite"] == "US_SAT_EN" or "독해" in item["subject"]:
        return "LONG_PASSAGE_COMPREHENSION (장문 비문학·문맥 독해 파서 부재)"
    # 4) 배경지식·백과사전 규모 부족 (두뇌·624p 백과사전 모두 미등록)
    if brain_hits == 0 and lib_hits == 0:
        return "KNOWLEDGE_GAP (배경지식·오프라인 백과사전 규모 부족)"
    # 5) 지식이 일부 걸렸으나 패러프레이즈·추론 매칭 실패
    return "SEMANTIC_PARAPHRASE_REASONING (간접 표현·고차 의미 추론 한계)"


def diagnose_real_exam_suite(
    agent: HelixUnifiedAgent,
    shelf: ExternalReferenceShelf,
    items: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """현재 다미 두뇌(`agent`) + 624p `.helixlib v4` (`shelf`)로 실제 공개 기출을 0% 치팅으로 진단한다."""
    enc = agent.bank.encoder
    tok_cache: Dict[str, np.ndarray] = {}

    # 두뇌 보유 개체 & 백과사전 보유 개체 빠른 조회 셋(실제 기억 보유율 정밀 계측용!)
    brain_entities = set(agent.known_entities)
    brain_entities_low = {e.lower() for e in brain_entities}
    lib_entities = set()
    lib_entity_to_text: Dict[str, str] = {}
    for book in shelf.books.values():
        for pg in book.pages:
            lib_entities.add(pg.entity)
            lib_entities.add(pg.title)
            lib_entity_to_text[pg.entity] = f"{pg.value} {pg.passage}"
            lib_entity_to_text[pg.title] = f"{pg.value} {pg.passage}"

    by_suite: Dict[str, Dict[str, Any]] = {}
    by_subject: Dict[str, Dict[str, Any]] = {}
    bottleneck_counts: Dict[str, int] = {}
    sample_cases: List[Dict[str, Any]] = []

    tot_n = 0
    tot_forced_ok = 0
    tot_honest_attempted = 0
    tot_honest_ok = 0
    tot_abstained = 0
    tot_brain_hit_q = 0
    tot_lib_hit_q = 0

    for item in items:
        tot_n += 1
        q_text = item["query"]
        q_toks = _extract_tokens(q_text)
        q_tok_set = set(q_toks)
        is_neg = bool(re.search(r"(않은|아닌|틀린|거리가 먼|\bNOT\b|\bEXCEPT\b|\bLEAST\b)", q_text))

        # 1) 현재 다미 두뇌 & 624p 백과사전에서 실제로 지식 단서가 걸리는지 조회!
        matched_brain_texts: List[str] = []
        matched_lib_texts: List[str] = []
        for tk in list(q_tok_set)[:30]:
            if tk in brain_entities or tk.lower() in brain_entities_low:
                sc_try = "EN" if item["lang"] == "en" else "현실"
                for rel_try in ("definition", "property", "en_gloss", "cause", "moral"):
                    r = agent.answer_query(sc_try, tk, relation=rel_try, allow_cross_scope_hint=False)
                    if r.status == "ANSWER" and r.answer:
                        matched_brain_texts.append(r.answer)
                        break
            if tk in lib_entity_to_text:
                matched_lib_texts.append(lib_entity_to_text[tk])

        b_hits = len(matched_brain_texts)
        l_hits = len(matched_lib_texts)
        tot_brain_hit_q += int(b_hits > 0)
        tot_lib_hit_q += int(l_hits > 0)

        # 2) 현재 0% Attention 파동 공명 점수 계산 (질문+인출근거 파동 vs 각 선지 파동)
        context_text = q_text + " " + " ".join(matched_brain_texts[:3]) + " " + " ".join(matched_lib_texts[:3])
        q_wave = _text_to_wave(context_text, enc, tok_cache)
        ch_scores = []
        for ch in item["choices"]:
            c_wave = _text_to_wave(ch, enc, tok_cache)
            sim = float(np.real(np.vdot(c_wave, q_wave)))
            ch_scores.append(sim)

        scores_arr = np.asarray(ch_scores, dtype=np.float64)
        # 부정문("적절하지 않은 것은?")이면 공명 최저 후보, 긍정문이면 공명 최고 후보 선택
        if is_neg:
            order = np.argsort(scores_arr)
            pred_forced = int(order[0])
            top1_s = float(-scores_arr[order[0]])
            top2_s = float(-scores_arr[order[1]]) if len(order) > 1 else top1_s
            margin = float(scores_arr[order[1]] - scores_arr[order[0]]) if len(order) > 1 else 0.0
        else:
            order = np.argsort(scores_arr)[::-1]
            pred_forced = int(order[0])
            top1_s = float(scores_arr[order[0]])
            top2_s = float(scores_arr[order[1]]) if len(order) > 1 else 0.0
            margin = float(top1_s - top2_s)

        forced_ok = (pred_forced == item["gold_idx"])
        tot_forced_ok += int(forced_ok)

        # 3) 정직 기권 게이트(Abstention-Aware): 실제 근거가 있거나 뚜렷한 파동 공명 마진이 있을 때만 답안 제출!
        has_grounding = (b_hits > 0 or l_hits > 0)
        confident = (has_grounding and margin >= 0.08) or (not is_neg and top1_s >= 0.34 and margin >= 0.10)
        if confident:
            tot_honest_attempted += 1
            tot_honest_ok += int(forced_ok)
            honest_verdict = "CORRECT" if forced_ok else "WRONG"
        else:
            tot_abstained += 1
            honest_verdict = "HONEST_ABSTAIN"

        # 4) 실패/기권 문항 병목 분류
        bn = None
        if honest_verdict != "CORRECT":
            bn = _classify_bottleneck(item, b_hits, l_hits)
            bottleneck_counts[bn] = bottleneck_counts.get(bn, 0) + 1

        # 집계 업데이트
        for bucket_dict, key in ((by_suite, item["suite"]), (by_subject, item["subject"])):
            st = bucket_dict.setdefault(
                key,
                {
                    "total": 0,
                    "num_choices": item["num_choices"],
                    "random_baseline": round(1.0 / item["num_choices"], 4),
                    "forced_correct": 0,
                    "honest_attempted": 0,
                    "honest_correct": 0,
                    "abstained": 0,
                    "brain_hit_q": 0,
                    "lib_hit_q": 0,
                },
            )
            st["total"] += 1
            st["forced_correct"] += int(forced_ok)
            st["honest_attempted"] += int(confident)
            st["honest_correct"] += int(confident and forced_ok)
            st["abstained"] += int(not confident)
            st["brain_hit_q"] += int(b_hits > 0)
            st["lib_hit_q"] += int(l_hits > 0)

        # 각 스위트별 대표 실전 샘플 수집 (정답/기권 각 1~2건)
        if sum(1 for x in sample_cases if x["suite"] == item["suite"]) < 3:
            sample_cases.append(
                {
                    "id": item["id"],
                    "suite": item["suite"],
                    "subject": item["subject"],
                    "query_preview": q_text[:180].replace("\n", " "),
                    "gold_idx": item["gold_idx"],
                    "forced_pred": pred_forced,
                    "forced_ok": forced_ok,
                    "honest_verdict": honest_verdict,
                    "brain_hits": b_hits,
                    "lib_hits": l_hits,
                    "top1_wave_sim": round(float(scores_arr[pred_forced]), 4),
                    "margin": round(margin, 4),
                    "bottleneck": bn,
                }
            )

    def _finalize_group(d: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        out = {}
        for k, v in d.items():
            n = max(1, v["total"])
            att = v["honest_attempted"]
            out[k] = {
                **v,
                "forced_acc": round(v["forced_correct"] / n, 4),
                "coverage_rate": round(att / n, 4),
                "attempted_precision": round(v["honest_correct"] / att, 4) if att > 0 else None,
                "abstention_rate": round(v["abstained"] / n, 4),
                "knowledge_hit_rate": round((v["brain_hit_q"] + v["lib_hit_q"]) / n, 4),
            }
        return out

    tot_unsolved = sum(bottleneck_counts.values())
    bn_ranked = [
        {
            "bottleneck": k,
            "count": c,
            "share_pct": round((c / max(1, tot_unsolved)) * 100.0, 1),
        }
        for k, c in sorted(bottleneck_counts.items(), key=lambda x: -x[1])
    ]

    return {
        "overall": {
            "total_real_questions": tot_n,
            "forced_choice_correct": tot_forced_ok,
            "forced_choice_acc": round(tot_forced_ok / max(1, tot_n), 4),
            "honest_attempted": tot_honest_attempted,
            "honest_correct": tot_honest_ok,
            "honest_coverage_rate": round(tot_honest_attempted / max(1, tot_n), 4),
            "honest_attempted_precision": round(tot_honest_ok / tot_honest_attempted, 4) if tot_honest_attempted > 0 else None,
            "honest_abstention_rate": round(tot_abstained / max(1, tot_n), 4),
            "questions_with_brain_concept_hit": tot_brain_hit_q,
            "questions_with_helixlib_hit": tot_lib_hit_q,
        },
        "by_suite": _finalize_group(by_suite),
        "by_subject": _finalize_group(by_subject),
        "bottleneck_taxonomy": bn_ranked,
        "sample_cases": sample_cases,
    }
