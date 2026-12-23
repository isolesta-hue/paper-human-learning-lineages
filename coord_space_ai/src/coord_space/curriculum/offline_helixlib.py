"""Stage 3B-1: 완전 오프라인 내장 백과사전 패키지 엔진 (`.helixlib`, `schema_version = "helix-lib-6.0"`).

사용자 설계 요구 반영(2026-12-13):
  - 최초 코퍼스 수집 시에만 네트워크를 쓰고, **실제 추론·학습·대화 런타임에서는 인터넷 연결 0%의
    완전 오프라인 내장 백과사전 파일(`.helixlib`)**로 동작한다!
  - `.helixmem` (개인의 살아 있는 경험·대화 기억)과 `.helixlib` (읽기 전용 오프라인 내장 백과사전)을
    이중 파일로 깔끔히 분리해 개인 기억의 SNR을 최고 수준으로 유지하면서도,
    모르는 사실이 나올 때 오프라인 상태에서 스스로 책을 찾아 읽고 `.helixmem`에 `0-BP`로 흡수한다.
  - gzip 압축 + 사전 계산된 `0% Attention` 자모 파동 색인 + SHA-256 무결성 검증을 지원한다.
"""

from __future__ import annotations

import base64
import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np

from ..world3a.external_library import ExternalReferenceBook, ExternalReferenceShelf, ReferencePage

HELIX_LIB_MAGIC = "HELIXLIB"
HELIX_LIB_SCHEMA_VERSION = "helix-lib-6.0"


class HelixLibraryIntegrityError(ValueError):
    """`.helixlib` 오프라인 백과사전 파일의 헤더·스키마·SHA-256 무결성 검증 실패 시 발생."""


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _encode_c64(arr: np.ndarray) -> Dict[str, Any]:
    c = np.ascontiguousarray(arr, dtype=np.complex64)
    return {"shape": list(c.shape), "b64": base64.b64encode(c.tobytes()).decode("ascii")}


def _decode_c64(blob: Dict[str, Any]) -> np.ndarray:
    raw = base64.b64decode(blob["b64"].encode("ascii"))
    return np.frombuffer(raw, dtype=np.complex64).copy().reshape(tuple(int(x) for x in blob["shape"]))


class OfflineHelixLibrary:
    """`.helixlib` 오프라인 백과사전 패키지의 직렬화·역직렬화·무결성 검증기 (인터넷 연결 0%!)."""

    @classmethod
    def save_shelf(
        cls,
        shelf: ExternalReferenceShelf,
        path: Union[str, Path],
        edition_name: str = "elementary_v1",
        locked: bool = False,
    ) -> Dict[str, Any]:
        """`ExternalReferenceShelf`의 모든 도서·페이지·사전 계산 파동 색인을 `.helixlib` 압축 파일로 저장한다."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        books_payload: List[Dict[str, Any]] = []
        total_pages = 0
        for book in shelf.books.values():
            pages_rows = [
                {
                    "page_no": int(p.page_no),
                    "title": p.title,
                    "scope": p.scope,
                    "entity": p.entity,
                    "relation": p.relation,
                    "value": p.value,
                    "passage": p.passage,
                    "keywords": list(p.keywords),
                    "source_tag": p.source_tag,
                }
                for p in book.pages
            ]
            total_pages += len(pages_rows)
            wave_mat = (
                np.stack(book._page_waves, axis=0).astype(np.complex64)
                if book._page_waves
                else np.zeros((0, book.wave_dim), dtype=np.complex64)
            )
            books_payload.append(
                {
                    "book_id": book.book_id,
                    "title": book.title,
                    "domain": book.domain,
                    "wave_dim": int(book.wave_dim),
                    "pages": pages_rows,
                    "wave_index": _encode_c64(wave_mat),
                }
            )

        body: Dict[str, Any] = {
            "magic": HELIX_LIB_MAGIC,
            "schema_version": HELIX_LIB_SCHEMA_VERSION,
            "edition_name": str(edition_name),
            "created_utc": _utc_now_iso(),
            "wave_dim": int(shelf.wave_dim),
            "seed": int(shelf.seed),
            "offline_only": True,
            "locked": bool(locked or shelf.locked),
            "books": books_payload,
        }
        sha = _canonical_sha256(body)
        body["integrity"] = {"payload_sha256": sha}

        raw = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        tmp_path = target.with_suffix(target.suffix + ".tmp")
        with gzip.open(tmp_path, "wb", compresslevel=9) as f:
            f.write(raw)
        os.replace(tmp_path, target)

        fbytes = int(target.stat().st_size)
        return {
            "path": str(target),
            "schema_version": HELIX_LIB_SCHEMA_VERSION,
            "edition_name": edition_name,
            "locked": bool(body["locked"]),
            "file_bytes": fbytes,
            "uncompressed_bytes": len(raw),
            "compression_ratio": round(len(raw) / max(1, fbytes), 2),
            "num_books": len(books_payload),
            "total_pages": total_pages,
            "payload_sha256": sha,
        }

    @classmethod
    def load_shelf(cls, path: Union[str, Path], verify_integrity: bool = True) -> Tuple[ExternalReferenceShelf, Dict[str, Any]]:
        """`.helixlib` 파일에서 인터넷 연결 없이 즉시 오프라인 `ExternalReferenceShelf`를 복원한다."""
        target = Path(path)
        try:
            with gzip.open(target, "rb") as f:
                payload = json.loads(f.read().decode("utf-8"))
        except Exception as exc:
            raise HelixLibraryIntegrityError(f"`.helixlib` 압축 해제/파싱 실패: {exc}") from exc

        if payload.get("magic") != HELIX_LIB_MAGIC:
            raise HelixLibraryIntegrityError(f"잘못된 매직 헤더: {payload.get('magic')!r}")
        if payload.get("schema_version") != HELIX_LIB_SCHEMA_VERSION:
            raise HelixLibraryIntegrityError(f"지원하지 않는 스키마: {payload.get('schema_version')!r}")

        integrity = payload.get("integrity")
        if not isinstance(integrity, dict):
            raise HelixLibraryIntegrityError("무결성 블록 누락")

        body_wo_int = {k: v for k, v in payload.items() if k != "integrity"}
        actual_sha = _canonical_sha256(body_wo_int)
        sha_ok = actual_sha == integrity.get("payload_sha256")
        if verify_integrity and not sha_ok:
            raise HelixLibraryIntegrityError("`.helixlib` SHA-256 체크섬 불일치: 파일이 변조되었거나 손상되었습니다.")

        shelf = ExternalReferenceShelf(wave_dim=int(payload["wave_dim"]), seed=int(payload["seed"]))
        total_pages = 0
        for b_info in payload.get("books", []):
            book = ExternalReferenceBook(
                book_id=str(b_info["book_id"]),
                title=str(b_info["title"]),
                domain=str(b_info["domain"]),
                wave_dim=int(b_info["wave_dim"]),
                seed=int(payload["seed"]),
            )
            wave_mat = _decode_c64(b_info["wave_index"])
            for idx, p_info in enumerate(b_info.get("pages", [])):
                page = ReferencePage(
                    book_id=book.book_id,
                    page_no=int(p_info["page_no"]),
                    title=str(p_info["title"]),
                    scope=str(p_info["scope"]),
                    entity=str(p_info["entity"]),
                    relation=str(p_info["relation"]),
                    value=str(p_info["value"]),
                    passage=str(p_info["passage"]),
                    keywords=list(p_info.get("keywords", [])),
                    source_tag=str(p_info.get("source_tag", "")),
                )
                book.pages.append(page)
                book._page_waves.append(wave_mat[idx].copy())
                total_pages += 1
            book._page_matrix = wave_mat if wave_mat.shape[0] > 0 else None
            shelf.mount_book(book)

        is_locked = bool(payload.get("locked", False))
        if is_locked:
            shelf.lock()

        diag = {
            "path": str(target),
            "edition_name": payload.get("edition_name"),
            "schema_version": payload.get("schema_version"),
            "locked": is_locked,
            "file_bytes": int(target.stat().st_size),
            "num_books": len(shelf.books),
            "total_pages": total_pages,
            "sha256_ok": sha_ok,
            "offline_only": True,
        }
        return shelf, diag
