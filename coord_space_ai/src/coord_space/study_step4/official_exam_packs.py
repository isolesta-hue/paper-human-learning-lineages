r"""Step 4+: 실제 공식 한국 수능(HAE-RAE · KMMLU) & 미국 SAT(AGIEval) 대용량 기출 시험 팩 다운로더·캐시 로더.

설계 원칙:
  1. **100% 실제 공식 공개 기출 (`0%` 합성·치팅)**:
     - 한국 수능 기출 (`HAERAE-HUB/HAE_RAE_BENCH_1.1`): 정치와법 · 사회문화 · 지리 · 국어독해 · 한국사 · 일반상식 · 표준어
     - 한국 전 과목 국가시험·수능급 기출 (`HAERAE-HUB/KMMLU`): 수학 · 물리 · 화학 · 생물 · 경제 · 한국사 · 법학 · 지리
     - 미국 공식 College Board SAT 전 문항 (`dmayhem93/agieval-sat-math` + `dmayhem93/agieval-sat-en`)
  2. **연습(Practice) vs 봉인 평가(Sealed) 결정론적 50:50 엄격 분리**:
     - 문항 ID의 SHA-256 해시 패리티로 연습 세트와 봉인 평가 세트를 단 1문항도 겹치지 않게 영구 분리한다.
     - 연습 세트에서만 질문 공책 등록·메타인지 자가 진단·소크라테스 힌트 과외를 허용하고,
       봉인 평가 세트에서는 과외 없이 순수 실력만 검증한다.
  3. **로컬 오프라인 캐시 (`official_exam_packs.json`, ~1~2MB)**:
     - 한 번 내려받으면 인터넷 없이도 로컬 4GB PC에서 1,000문항+ 공식 기출 전체를
       1일 1회 회차별(20문항 / 45문항 / 전체)로 이어 풀 수 있다.
"""

from __future__ import annotations

import ast
import datetime
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..world3a.hf_fairy_loader import fetch_hf_rows

_CHOICE_LETTERS = ("A", "B", "C", "D", "E")
_KO_CHOICE_KEYS = ("1", "2", "3", "4", "5")


def _is_sealed_split(qid: str) -> bool:
    """문항 ID 기반 결정론적 50:50 분리 (연습 0 vs 봉인 1, 중복 0% 보장)."""
    h = hashlib.sha256(str(qid).encode("utf-8")).digest()[0]
    return bool(h & 1)


def _parse_haerae_options(raw_opt: Any) -> List[str]:
    if isinstance(raw_opt, list):
        return [str(x).strip() for x in raw_opt if str(x).strip()]
    s = str(raw_opt or "").strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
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


def _fetch_paginated_rows(
    dataset: str,
    config: str,
    split: str = "test",
    max_rows: int = 300,
    page_size: int = 100,
    pause_sec: float = 0.08,
) -> List[Dict[str, Any]]:
    """Hugging Face Datasets Server에서 페이지 단위로 안정적으로 전 문항을 수집한다."""
    out: List[Dict[str, Any]] = []
    offset = 0
    while len(out) < max_rows:
        lim = min(page_size, max_rows - len(out))
        try:
            rows, meta = fetch_hf_rows(dataset, config=config, split=split, offset=offset, limit=lim)
        except Exception:
            break
        if not rows:
            break
        out.extend(rows)
        offset += len(rows)
        total = int(meta.get("num_rows_total", 0)) if isinstance(meta, dict) else (int(meta) if isinstance(meta, int) else 0)
        if len(rows) < lim or (total > 0 and offset >= total):
            break
        if pause_sec > 0:
            time.sleep(pause_sec)
    return out


def _extract_focus_entity(question: str, subject: str, lang: str) -> str:
    """질문에서 핵심 주제 개체를 경량 추출한다(Q9-Branch 탐색 시드용)."""
    q = str(question or "")
    if lang == "ko":
        m = re.search(r"([가-힣]{2,12})(?:이란|란|에\s*대한|의\s*특징|의\s*설명|의\s*원리|은|는)", q)
        if m and m.group(1) not in ("다음", "아래", "보기", "자료", "그림", "지문", "질문", "밑줄"):
            return m.group(1)
        toks = [t for t in re.findall(r"[가-힣]{2,10}", q) if t not in ("다음", "대한", "옳은", "설명", "것은", "가장", "적절한", "보기", "자료", "경우", "않은", "아닌")]
        if toks:
            return toks[0]
    else:
        m = re.search(r"(?:about|describes?|of|regarding)\s+(?:the\s+)?([A-Z][A-Za-z0-9\-]{2,20}(?:\s+[A-Z][A-Za-z0-9\-]{2,16})?)", q)
        if m:
            return m.group(1).strip()
        toks = [t for t in re.findall(r"[A-Za-z]{4,18}", q) if t.lower() not in ("which", "following", "based", "passage", "author", "would", "could", "about", "there", "their", "these", "those", "statement", "value", "equation", "function")]
        if toks:
            return toks[0]
    return subject


def _infer_relation_hint(question: str, subject: str, lang: str) -> str:
    low = str(question or "").lower()
    if "수학" in subject or "math" in subject.lower() or re.search(r"\d+\s*x\s*[+\-=]|\\frac|\^2|방정식|미분|함수", low):
        return "equation_rule"
    if any(k in low for k in ("원인", "왜", "결과", "때문", "why", "cause")):
        return "cause"
    if any(k in low for k in ("위치", "지역", "지리", "어디", "where")):
        return "location"
    return "definition"


def _make_record(
    *,
    qid: str,
    subject: str,
    lang: str,
    question: str,
    choices_list: Sequence[str],
    gold_idx: int,
    source_dataset: str,
) -> Dict[str, Any]:
    keys = _KO_CHOICE_KEYS if lang == "ko" else _CHOICE_LETTERS
    choices = [{"key": keys[i], "text": str(c).strip()} for i, c in enumerate(choices_list[: len(keys)])]
    ans_key = keys[gold_idx]
    return {
        "qid": qid,
        "subject": subject,
        "scope": "현실" if lang == "ko" else "EN",
        "entity": _extract_focus_entity(question, subject, lang),
        "relation": _infer_relation_hint(question, subject, lang),
        "question": question,
        "choices": choices,
        "answer_key": ans_key,
        "answer_keywords": [],
        "math_spec": None,
        "source_dataset": source_dataset,
    }


def fetch_and_build_official_packs(
    cache_path: Path,
    *,
    haerae_max_per_cfg: int = 250,
    kmmlu_max_per_cfg: int = 80,
    sat_max_per_cfg: int = 300,
) -> Dict[str, Any]:
    """실제 공식 한국 수능(HAE-RAE · KMMLU) & 미국 SAT(AGIEval) 전 문항 팩을 수집해 로컬 JSON으로 캐싱한다."""
    t0 = time.perf_counter()
    packs: Dict[str, List[Dict[str, Any]]] = {
        "official_csat_haerae_practice": [],
        "official_csat_haerae_sealed": [],
        "official_kmmlu_practice": [],
        "official_kmmlu_sealed": [],
        "official_sat_practice": [],
        "official_sat_sealed": [],
    }
    stats: Dict[str, int] = {}

    # 1) 한국 실제 수능 기출 (`HAERAE-HUB/HAE_RAE_BENCH_1.1`) — 과목별 고유 QID 접두어 보장!
    haerae_cfgs = [
        ("csat_law", "LAW", "수능 정치와법"),
        ("csat_socio", "SOC", "수능 사회문화"),
        ("csat_geo", "GEO", "수능 지리"),
        ("reading_comprehension", "READ", "수능 국어독해"),
        ("history", "HIST", "수능 한국사"),
        ("general_knowledge", "GENK", "수능 일반상식"),
        ("standard_nomenclature", "NORM", "수능 어문규범"),
    ]
    for cfg, tag, label in haerae_cfgs:
        rows = _fetch_paginated_rows("HAERAE-HUB/HAE_RAE_BENCH_1.1", cfg, split="test", max_rows=haerae_max_per_cfg)
        cnt = 0
        for i, row in enumerate(rows):
            opts = _parse_haerae_options(row.get("options", ""))
            gold = _parse_letter_answer(row.get("answer", ""))
            q_txt = str(row.get("query", "")).strip()
            if not q_txt or len(opts) < 2 or not (0 <= gold < min(5, len(opts))):
                continue
            qid = f"CSAT-{tag}-{i + 1:03d}"
            rec = _make_record(
                qid=qid, subject=label, lang="ko", question=q_txt,
                choices_list=opts, gold_idx=gold, source_dataset=f"HAE_RAE_BENCH_1.1/{cfg}",
            )
            target = "official_csat_haerae_sealed" if _is_sealed_split(qid) else "official_csat_haerae_practice"
            packs[target].append(rec)
            cnt += 1
        stats[f"haerae_{cfg}"] = cnt

    # 2) 한국 전 과목 공식 기출 (`HAERAE-HUB/KMMLU`)
    kmmlu_cfgs = [
        ("Math", "MATH", "KMMLU 수학"),
        ("Computer-Science", "CS", "KMMLU 컴퓨터과학"),
        ("Chemistry", "CHEM", "KMMLU 화학"),
        ("Biology", "BIO", "KMMLU 생물"),
        ("Economics", "ECON", "KMMLU 경제"),
        ("Korean-History", "KHIS", "KMMLU 한국사"),
        ("Law", "LAW", "KMMLU 법학"),
        ("Political-Science-and-Sociology", "POLS", "KMMLU 정치·사회"),
    ]
    for cfg, tag, label in kmmlu_cfgs:
        rows = _fetch_paginated_rows("HAERAE-HUB/KMMLU", cfg, split="test", max_rows=kmmlu_max_per_cfg)
        cnt = 0
        for i, row in enumerate(rows):
            opts = [str(row.get(k, "")).strip() for k in ("A", "B", "C", "D")]
            gold = _parse_letter_answer(row.get("answer", ""))
            q_txt = str(row.get("question", "")).strip()
            if not q_txt or any(not o for o in opts) or not (0 <= gold < 4):
                continue
            qid = f"KMMLU-{tag}-{i + 1:03d}"
            rec = _make_record(
                qid=qid, subject=label, lang="ko", question=q_txt,
                choices_list=opts, gold_idx=gold, source_dataset=f"KMMLU/{cfg}",
            )
            target = "official_kmmlu_sealed" if _is_sealed_split(qid) else "official_kmmlu_practice"
            packs[target].append(rec)
            cnt += 1
        stats[f"kmmlu_{cfg}"] = cnt

    # 3) 미국 공식 College Board SAT 전 문항 (`dmayhem93/agieval-sat-math` + `agieval-sat-en`)
    sat_cfgs = [
        ("dmayhem93/agieval-sat-math", "SAT-MATH", "SAT Math (Official)"),
        ("dmayhem93/agieval-sat-en", "SAT-EN", "SAT Reading & Writing (Official)"),
    ]
    for ds, prefix, label in sat_cfgs:
        rows = _fetch_paginated_rows(ds, "default", split="test", max_rows=sat_max_per_cfg)
        cnt = 0
        for i, row in enumerate(rows):
            raw_choices = row.get("choices", [])
            if isinstance(raw_choices, str):
                try:
                    raw_choices = ast.literal_eval(raw_choices)
                except Exception:
                    raw_choices = []
            opts = [re.sub(r"^\([A-E]\)\s*", "", str(c).strip()) for c in raw_choices if str(c).strip()]
            gold_raw = row.get("gold", [])
            try:
                gold = int(gold_raw[0]) if isinstance(gold_raw, list) and gold_raw else int(gold_raw)
            except Exception:
                continue
            q_raw = str(row.get("query", "")).strip()
            q_clean = re.split(r"Answer Choices:", q_raw, maxsplit=1)[0].strip()
            if not q_clean or len(opts) < 2 or not (0 <= gold < min(5, len(opts))):
                continue
            qid = f"{prefix}-{i + 1:03d}"
            rec = _make_record(
                qid=qid, subject=label, lang="en", question=q_clean,
                choices_list=opts, gold_idx=gold, source_dataset=ds,
            )
            target = "official_sat_sealed" if _is_sealed_split(qid) else "official_sat_practice"
            packs[target].append(rec)
            cnt += 1
        stats[prefix.lower()] = cnt

    meta_defs = [
        ("official_csat_haerae_practice", "실제 한국 수능 공식 기출 풀세트 (HAE-RAE · 연습/공책 지원)", False, "ko"),
        ("official_csat_haerae_sealed", "실제 한국 수능 공식 기출 풀세트 (HAE-RAE · 봉인 평가)", True, "ko"),
        ("official_kmmlu_practice", "실제 한국 전 과목 기출 풀세트 (KMMLU 8과목 · 연습/공책 지원)", False, "ko"),
        ("official_kmmlu_sealed", "실제 한국 전 과목 기출 풀세트 (KMMLU 8과목 · 봉인 평가)", True, "ko"),
        ("official_sat_practice", "실제 미국 College Board SAT 전 문항 (연습/공책 지원)", False, "en"),
        ("official_sat_sealed", "실제 미국 College Board SAT 전 문항 (봉인 평가)", True, "en"),
    ]

    sets_payload: Dict[str, Dict[str, Any]] = {}
    total_q = 0
    for sid, title, is_sealed, lang in meta_defs:
        qs = packs[sid]
        total_q += len(qs)
        subjects = sorted({q["subject"] for q in qs})
        sets_payload[sid] = {
            "set_id": sid,
            "title": title,
            "is_sealed": is_sealed,
            "is_official_full": True,
            "lang": lang,
            "subjects": subjects,
            "num_questions": len(qs),
            "questions": qs,
        }

    bundle = {
        "schema": "dami-official-exam-packs-1.0",
        "built_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_questions": total_q,
        "source_counts": stats,
        "sets": sets_payload,
    }
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    return {
        "ok": True,
        "path": str(cache_path),
        "file_kb": round(cache_path.stat().st_size / 1024.0, 1),
        "total_questions": total_q,
        "elapsed_sec": bundle["elapsed_sec"],
        "source_counts": stats,
        "set_counts": {sid: s["num_questions"] for sid, s in sets_payload.items()},
    }


def load_official_packs(cache_path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    """로컬 캐시된 공식 수능·KMMLU·SAT 풀세트 팩을 로드한다."""
    if cache_path is None:
        return {}
    p = Path(cache_path)
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return dict(data.get("sets") or {})
    except Exception:
        return {}
