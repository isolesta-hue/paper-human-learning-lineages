"""Stage 3A: 허깅페이스 실시간 경량 스트리밍 로더 (`hf_fairy_loader.py`, 순수 표준 라이브러리).

저사양 로컬 PC(4GB RAM, 디스크 여유 부족) 보호 원칙:
  - 수 GB짜리 전체 Parquet 파일을 로컬에 내려받지 않고,
    공식 Hugging Face Datasets Server REST API(`/splits`, `/rows`)를 통해
    필요한 슬라이스(수백 건의 한국어 동화·세계 우화·한국어 위키 백과사전)만 실시간 스트리밍한다.
  - 정제된 데이터셋과 `.helixmem` 영속 기억 파일은 Google Drive에 보관하고 로컬 임시본은 정리한다.
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


HF_DATASETS_SERVER = "https://datasets-server.huggingface.co"


def _http_get_json(url: str, timeout: int = 25, retries: int = 3) -> Dict[str, Any]:
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Helix-CoordSpaceAI-Stage3A/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Hugging Face API 요청 실패 ({url}): {last_err}")


def get_dataset_splits(dataset_id: str) -> List[Dict[str, str]]:
    """허깅페이스 데이터셋의 `(config, split)` 목록을 조회한다."""
    url = f"{HF_DATASETS_SERVER}/splits?dataset={urllib.parse.quote(dataset_id)}"
    data = _http_get_json(url)
    return list(data.get("splits", []))


def fetch_hf_rows(
    dataset_id: str,
    config: Optional[str] = None,
    split: Optional[str] = None,
    offset: int = 0,
    limit: int = 100,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """허깅페이스 Datasets Server에서 지정 개수(`limit`)만큼 행을 100건 청크로 스트리밍한다."""
    if config is None or split is None:
        splits = get_dataset_splits(dataset_id)
        if not splits:
            raise RuntimeError(f"데이터셋 '{dataset_id}'에 조회 가능한 split이 없습니다.")
        chosen = splits[0]
        if config is not None:
            for s in splits:
                if s.get("config") == config and (split is None or s.get("split") == split):
                    chosen = s
                    break
        elif split is not None:
            for s in splits:
                if s.get("split") == split:
                    chosen = s
                    break
        config = chosen["config"]
        split = chosen["split"]

    rows: List[Dict[str, Any]] = []
    num_total = 0
    cur = int(offset)
    remaining = int(limit)

    while remaining > 0:
        chunk = min(100, remaining)
        url = (
            f"{HF_DATASETS_SERVER}/rows"
            f"?dataset={urllib.parse.quote(dataset_id)}"
            f"&config={urllib.parse.quote(config)}"
            f"&split={urllib.parse.quote(split)}"
            f"&offset={cur}&length={chunk}"
        )
        payload = _http_get_json(url)
        num_total = int(payload.get("num_rows_total", num_total))
        batch = [r["row"] for r in payload.get("rows", []) if isinstance(r, dict) and "row" in r]
        if not batch:
            break
        rows.extend(batch)
        cur += len(batch)
        remaining -= len(batch)
        if len(batch) < chunk:
            break

    meta = {
        "dataset_id": dataset_id,
        "config": config,
        "split": split,
        "offset": int(offset),
        "fetched_rows": len(rows),
        "num_rows_total": num_total,
    }
    return rows, meta


def _clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def fetch_korean_fairy_tales(
    limit: int = 80,
    dataset_id: str = "blueapple8259/TinyStories-korean-edu",
    offset: int = 0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """허깅페이스 한국어 동화(`TinyStories-korean-edu` 기본, `g0ster/TinyStories-Korean` 지원)를 스트리밍·정제한다."""
    raw_rows, meta = fetch_hf_rows(dataset_id, offset=offset, limit=limit)
    stories: List[Dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        text = ""
        for key in ("text", "story", "korean", "content", "ko"):
            if key in row and isinstance(row[key], str) and len(row[key].strip()) > 20:
                text = _clean_text(row[key])
                break
        if not text:
            str_vals = [_clean_text(v) for v in row.values() if isinstance(v, str)]
            text = max(str_vals, key=len) if str_vals else ""
        if len(text) < 30:
            continue
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) >= 5]
        stories.append(
            {
                "story_id": f"hf_ko_story_{offset + idx:04d}",
                "source": dataset_id,
                "lang": "ko",
                "scope": "동화",
                "edu_score": row.get("score"),
                "text": text,
                "sentences": sents,
            }
        )
    meta["usable_stories"] = len(stories)
    return stories, meta


def extract_korean_story_facts(story: Dict[str, Any]) -> List[Dict[str, str]]:
    """실제 허깅페이스 한국어 동화 본문에서 주인공·장소·소유·감정 사건을 경량 추출한다."""
    text = str(story.get("text", ""))
    sents = list(story.get("sentences", []))
    facts: List[Dict[str, str]] = []

    # 1) 주인공 이름 탐지 ("X이라는 이름의", "X라는 이름의", 또는 첫 문장 주어)
    hero = ""
    m_name = re.search(r"([가-힣]{1,5}?)(?:이라는|라는)\s*이름의", text)
    if m_name:
        hero = m_name.group(1)
    else:
        for s in sents[:2]:
            m_subj = re.search(r"([가-힣]{2,4})(?:은|는|이|가)\s+", s)
            if m_subj and m_subj.group(1) not in ("어느", "옛날", "오래전", "한때", "그것", "이것", "모든", "작은", "어린"):
                hero = m_subj.group(1)
                break
    if not hero:
        return facts

    # 2) 소유(possession) 탐지
    m_poss = re.search(r"([가-힣]{1,6})(?:을|를)\s*(?:가지고\s*있|갖고\s*있|발견했|주웠|선물받)", text)
    if m_poss and m_poss.group(1) not in ("것", "일", "말", "생각", "마음"):
        facts.append({"scope": "동화", "entity": hero, "relation": "possession", "value": m_poss.group(1)})

    # 3) 장소(location) 탐지
    loc_keywords = ("바다", "숲", "공원", "가게", "집", "정원", "마을", "학교", "해변", "강", "산", "성", "들판", "방", "부엌", "호수", "놀이터")
    for lk in loc_keywords:
        if lk in text:
            facts.append({"scope": "동화", "entity": hero, "relation": "location", "value": lk})
            break

    # 4) 감정(emotion) 탐지
    emo_map = (
        ("행복", "행복"), ("기뻐", "기쁨"), ("기뻤", "기쁨"), ("즐거", "기쁨"), ("좋아했", "기쁨"), ("감사", "감사"),
        ("슬퍼", "슬픔"), ("슬펐", "슬픔"), ("울었", "슬픔"),
        ("무서", "두려움"), ("두려", "두려움"), ("놀랐", "놀람"),
        ("화났", "분노"), ("화가", "분노"), ("자랑", "자부심"),
    )
    for kw, emo in emo_map:
        if kw in text:
            facts.append({"scope": "동화", "entity": hero, "relation": "emotion", "value": emo})
            break

    return facts


def fetch_world_fairytale_qa(limit: int = 60) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """학술 공개 인간 집필 동화 QA(`WorkInTheDark/FairytaleQA`)를 스트리밍한다 (감정·인과·인물·배경)."""
    raw_rows, meta = fetch_hf_rows("WorkInTheDark/FairytaleQA", offset=0, limit=limit)
    entries: List[Dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        story_name = _clean_text(row.get("story_name", f"tale_{idx}"))
        content = _clean_text(row.get("content", ""))
        question = _clean_text(row.get("question", ""))
        answer = _clean_text(row.get("answer1", row.get("answer", "")))
        attr = _clean_text(row.get("attribute", "general"))
        if not content or not question:
            continue
        entries.append(
            {
                "entry_id": f"hf_ftqa_{idx:04d}",
                "source": "WorkInTheDark/FairytaleQA",
                "lang": "en",
                "scope": "서양_교훈",
                "story_name": story_name,
                "attribute": attr,
                "content": content,
                "question": question,
                "answer": answer,
            }
        )
    meta["usable_entries"] = len(entries)
    return entries, meta


def fetch_korean_wikipedia_pages(limit: int = 60, offset: int = 0) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """`wikimedia/wikipedia` (`20231101.ko`)에서 외부 백과사전용 실제 한국어 위키 문서를 스트리밍한다."""
    raw_rows, meta = fetch_hf_rows("wikimedia/wikipedia", config="20231101.ko", split="train", offset=offset, limit=limit)
    pages: List[Dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        title = _clean_text(row.get("title", ""))
        text = _clean_text(row.get("text", ""))
        if not title or len(text) < 40:
            continue
        # 첫 2~3문장(핵심 정의 요약) 추출 + FastCDC 청킹 실증용 본문 앞부분 유지
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) >= 8]
        summary = " ".join(sents[:3])[:420]
        pages.append(
            {
                "page_id": f"kowiki_{offset + idx:05d}",
                "source": "wikimedia/wikipedia (20231101.ko)",
                "title": title,
                "summary": summary,
                "text": text[:1600],
                "url": str(row.get("url", "")),
            }
        )
    meta["usable_pages"] = len(pages)
    return pages, meta


def fetch_english_wikipedia_pages(limit: int = 100, offset: int = 0) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """`wikimedia/wikipedia` (`20231101.en`)에서 영문 백과사전·SAT/학술 참고용 실제 영어 위키 문서를 스트리밍한다."""
    raw_rows, meta = fetch_hf_rows("wikimedia/wikipedia", config="20231101.en", split="train", offset=offset, limit=limit)
    pages: List[Dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        title = _clean_text(row.get("title", ""))
        text = _clean_text(row.get("text", ""))
        if not title or len(text) < 40:
            continue
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) >= 10]
        summary = " ".join(sents[:3])[:360]
        pages.append(
            {
                "page_id": f"enwiki_{offset + idx:05d}",
                "source": "wikimedia/wikipedia (20231101.en)",
                "title": title,
                "summary": summary,
                "text": text[:1000],
                "url": str(row.get("url", "")),
            }
        )
    meta["usable_pages"] = len(pages)
    return pages, meta
