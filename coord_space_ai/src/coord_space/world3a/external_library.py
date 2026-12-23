"""Stage 3A: 외부 백과사전·도서관 능동 인식/파동검색/읽기 엔진 (`external_library.py`, 0% Attention).

사용자 제안(2026-12-13) 구현 + `DNA Vault` 규모 재소환(`D_rag_hierarchical_gate`):
  - 인간 아동이 모르는 것이 생겼을 때 무조건 어른에게만 묻는 대신,
    ① **외부에 책(백과사전·동화집)이 있음을 인식**하고,
    ② **0% Attention 자모-파동 공명 색인**으로 필요한 페이지를 스스로 찾아 펼친 뒤,
    ③ **책을 직접 읽어 출처(`BOOK::<book_id>:p.<page>`)와 함께 0-BP 장기기억에 흡수**하며,
    ④ 책에도 없는 진짜 미지 정보만 정직하게 사용자에게 역질문(`ASK_EXTERNAL`)하는
       **3단 인지 에스컬레이션 사다리(내부 기억 -> 외부 도서관 -> 사용자 질문)**를 구현한다!
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..agent.unified_agent import AgentResponse, ExplorationStep, HelixUnifiedAgent
from ..dna_vault.acoustic_wave_memory import JamoPhaseWaveEncoder, _unit_phase_from_seed


@dataclass
class ReferencePage:
    """외부 참고 도서(백과사전/동화집)의 단일 페이지."""

    book_id: str
    page_no: int
    title: str
    scope: str
    entity: str
    relation: str
    value: str
    passage: str
    keywords: List[str] = field(default_factory=list)
    source_tag: str = ""

    def citation(self) -> str:
        return f"BOOK::{self.book_id}:p.{self.page_no}({self.title})"


class ExternalReferenceBook:
    """단일 외부 도서(예: 한국어 위키백과, 세계 동화·우화집, 자연과학 입문 사전)."""

    def __init__(self, book_id: str, title: str, domain: str, wave_dim: int = 256, seed: int = 42) -> None:
        self.book_id = str(book_id)
        self.title = str(title)
        self.domain = str(domain)
        self.wave_dim = int(wave_dim)
        self.encoder = JamoPhaseWaveEncoder(wave_dim=wave_dim, seed=seed)
        self.pages: List[ReferencePage] = []
        # 0% Attention 파동 색인: 각 페이지의 정규화 자모-복소 파동 벡터(행렬)
        self._page_waves: List[np.ndarray] = []
        self._page_matrix: Optional[np.ndarray] = None
        # 대규모 백과사전(10,000~25,000쪽) 4GB PC 초고속 검색용 O(1) 정규화 표제어 색인 + 균형 BVH 캐시
        self._norm_title_map: Optional[Dict[str, List[int]]] = None
        self._bvh_centroids: Optional[np.ndarray] = None
        self._bvh_buckets: Optional[List[np.ndarray]] = None

    def _encode_key_wave(self, text: str) -> np.ndarray:
        t = str(text).strip()
        if not t:
            return np.zeros(self.wave_dim, dtype=np.complex64)
        w = self.encoder.encode_word_unit_key(t)
        if len(t) > self.encoder.max_syllables:
            w = (w * _unit_phase_from_seed(f"BOOK_TAIL::{t[self.encoder.max_syllables:]}", self.wave_dim)).astype(np.complex64)
        return w / math.sqrt(float(self.wave_dim))

    def _encode_page_signature(self, page: ReferencePage) -> np.ndarray:
        """페이지의 (제목·개체·관계·키워드)를 단일 정규화 복소 파동으로 중첩 색인 (0% Attention!)."""
        w = np.zeros(self.wave_dim, dtype=np.complex64)
        # 개체/제목에 가장 높은 공명 가중치 + 관계·키워드 보조 중첩
        w = w + 1.5 * self._encode_key_wave(page.entity)
        if page.title and page.title != page.entity:
            w = w + 1.1 * self._encode_key_wave(page.title)
        w = w + 0.7 * _unit_phase_from_seed(f"REL_BOOK::{page.relation}", self.wave_dim) / math.sqrt(float(self.wave_dim))
        w = w + 0.5 * _unit_phase_from_seed(f"SC_BOOK::{page.scope}", self.wave_dim) / math.sqrt(float(self.wave_dim))
        for kw in page.keywords[:6]:
            w = w + 0.4 * self._encode_key_wave(kw)
        norm = float(np.sqrt(np.sum(np.abs(w) ** 2))) + 1e-8
        return (w / norm).astype(np.complex64)

    def add_page(
        self,
        title: str,
        entity: str,
        value: str,
        passage: str,
        scope: str = "현실",
        relation: str = "definition",
        keywords: Optional[Sequence[str]] = None,
        source_tag: str = "",
    ) -> ReferencePage:
        page = ReferencePage(
            book_id=self.book_id,
            page_no=len(self.pages) + 1,
            title=str(title).strip(),
            scope=str(scope).strip(),
            entity=str(entity).strip(),
            relation=str(relation).strip(),
            value=str(value).strip(),
            passage=str(passage).strip(),
            keywords=list(keywords) if keywords else [],
            source_tag=str(source_tag).strip(),
        )
        self.pages.append(page)
        self._page_waves.append(self._encode_page_signature(page))
        self._page_matrix = None
        self._norm_title_map = None
        self._bvh_centroids = None
        self._bvh_buckets = None
        return page

    @staticmethod
    def _norm_key(text: str) -> str:
        return re.sub(r"\s+", "", str(text or "")).lower()

    def _ensure_fast_indexes(self) -> None:
        """O(1) 표제어 정규화 맵과 1,200쪽 이상 도서용 DC-중심화 균형 BVH 파동 색인을 지연 구축한다."""
        if self._page_matrix is None and self._page_waves:
            self._page_matrix = np.stack(self._page_waves, axis=0)  # (P, D)
        if self._norm_title_map is None:
            tmap: Dict[str, List[int]] = {}
            for idx, pg in enumerate(self.pages):
                for raw_k in (pg.entity, pg.title):
                    nk = self._norm_key(raw_k)
                    if nk and len(nk) >= 2:
                        lst = tmap.setdefault(nk, [])
                        if idx not in lst:
                            lst.append(idx)
            self._norm_title_map = tmap
        if self._bvh_centroids is None and self._page_matrix is not None and len(self.pages) >= 1200:
            # DC-중심화 균형 BVH: 무작위 투영 해시 + 1회 Lloyd 정제로 64~128개 균형 파동 클러스터 구축!
            mat = self._page_matrix  # (P, D) complex64
            P = mat.shape[0]
            n_clusters = 128 if P >= 6000 else 64
            # 결정론적 균등 간격 시드 샘플링 + DC 중심화
            mean_w = np.mean(mat, axis=0, keepdims=True)
            centered = mat - mean_w
            norms = np.sqrt(np.sum(np.abs(centered) ** 2, axis=1, keepdims=True)) + 1e-8
            unit_c = (centered / norms).astype(np.complex64)
            seed_idx = np.linspace(0, P - 1, n_clusters, dtype=np.int64)
            cents = unit_c[seed_idx].copy()  # (C, D)
            # 2-pass 고속 분할 (청크 단위로 4GB RAM 피크 방지!)
            assign = np.empty(P, dtype=np.int32)
            chunk = 2048
            for _ in range(2):
                for s in range(0, P, chunk):
                    e = min(P, s + chunk)
                    sims = np.real(unit_c[s:e] @ np.conj(cents.T))
                    assign[s:e] = np.argmax(sims, axis=1)
                new_c = np.zeros_like(cents)
                for cid in range(n_clusters):
                    m_idx = np.where(assign == cid)[0]
                    if m_idx.size > 0:
                        v = np.mean(unit_c[m_idx], axis=0)
                        nv = float(np.sqrt(np.sum(np.abs(v) ** 2))) + 1e-8
                        new_c[cid] = (v / nv).astype(np.complex64)
                    else:
                        new_c[cid] = cents[cid]
                cents = new_c
            buckets: List[np.ndarray] = [np.where(assign == cid)[0].astype(np.int32) for cid in range(n_clusters)]
            self._bvh_centroids = cents
            self._bvh_buckets = buckets

    def lookup_exact_norm(self, term: str, limit: int = 3) -> List[ReferencePage]:
        """O(1) 마이크로초 표제어/개체 정규화 직조회 (대규모 백과사전 v6 고속 근거 수집용)."""
        if not self.pages:
            return []
        self._ensure_fast_indexes()
        nk = self._norm_key(term)
        if not nk or self._norm_title_map is None:
            return []
        idxs = self._norm_title_map.get(nk)
        if not idxs:
            return []
        return [self.pages[i] for i in idxs[:limit]]

    def wave_search(
        self,
        entity: str,
        relation: str = "location",
        scope: str = "현실",
        extra_terms: Optional[Sequence[str]] = None,
        top_k: int = 3,
    ) -> List[Tuple[ReferencePage, float]]:
        """`0% Attention` 복소 파동 공명 내적으로 도서 내 관련 페이지를 즉시 탐색한다 (대규모 도서는 BVH 자동 가속)."""
        if not self.pages:
            return []
        self._ensure_fast_indexes()

        q = np.zeros(self.wave_dim, dtype=np.complex64)
        q = q + 1.5 * self._encode_key_wave(entity)
        q = q + 0.7 * _unit_phase_from_seed(f"REL_BOOK::{relation}", self.wave_dim) / math.sqrt(float(self.wave_dim))
        q = q + 0.5 * _unit_phase_from_seed(f"SC_BOOK::{scope}", self.wave_dim) / math.sqrt(float(self.wave_dim))
        if extra_terms:
            for term in extra_terms[:4]:
                q = q + 0.4 * self._encode_key_wave(term)
        q = (q / (float(np.sqrt(np.sum(np.abs(q) ** 2))) + 1e-8)).astype(np.complex64)

        k = min(int(top_k), len(self.pages))
        assert self._page_matrix is not None

        if self._bvh_centroids is not None and self._bvh_buckets is not None:
            # 1) O(1) 표제어 정확 일치 후보 + 상위 10개 BVH 클러스터만 정밀 파동 공명 (~8~12x 고속화!)
            c_sims = np.real(np.conj(self._bvh_centroids) @ q).astype(np.float32)
            probe_c = min(10, c_sims.shape[0])
            top_c = np.argpartition(c_sims, -probe_c)[-probe_c:]
            cand_parts: List[np.ndarray] = [self._bvh_buckets[int(ci)] for ci in top_c if self._bvh_buckets[int(ci)].size > 0]
            nk = self._norm_key(entity)
            if nk and self._norm_title_map and nk in self._norm_title_map:
                cand_parts.append(np.array(self._norm_title_map[nk], dtype=np.int32))
            if cand_parts:
                cand_idx = np.unique(np.concatenate(cand_parts))
                sub_scores = np.real(np.conj(self._page_matrix[cand_idx]) @ q).astype(np.float32)
                kk = min(k, cand_idx.size)
                loc_top = np.argpartition(sub_scores, -kk)[-kk:]
                loc_top = loc_top[np.argsort(sub_scores[loc_top])[::-1]]
                return [(self.pages[int(cand_idx[int(j)])], float(sub_scores[int(j)])) for j in loc_top]

        scores = np.real(np.conj(self._page_matrix) @ q).astype(np.float32)  # (P,)
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [(self.pages[int(i)], float(scores[int(i)])) for i in top_idx]


class ExternalReferenceShelf:
    """에이전트 외부에 놓인 참고 도서관(백과사전·동화집 묶음) — 에이전트가 스스로 인식·검색·열람 가능."""

    def __init__(self, wave_dim: int = 256, seed: int = 42, locked: bool = False) -> None:
        self.wave_dim = int(wave_dim)
        self.seed = int(seed)
        self.locked: bool = bool(locked)
        self.books: Dict[str, ExternalReferenceBook] = {}
        self.total_searches: int = 0
        self.total_pages_read: int = 0

    def lock(self) -> None:
        """오프라인 백과사전 서가를 읽기 전용 고정(Immutable Lock) 상태로 잠근다."""
        self.locked = True

    def mount_book(self, book: ExternalReferenceBook) -> None:
        if self.locked:
            raise PermissionError(
                f"고정(Locked)된 백과사전 서가에는 도서('{book.book_id}')를 추가하거나 덮어쓸 수 없습니다."
            )
        self.books[book.book_id] = book

    def mount_readonly_archive(self, archive_book: Any) -> None:
        """이미 영구 잠금(`locked=True`)된 읽기 전용 디스크 파동 아카이브(`.helixdb`)를 안전하게 탑재한다."""
        if not getattr(archive_book, "locked", False):
            raise PermissionError("읽기 전용 잠금(locked=True) 상태가 아닌 아카이브는 탑재할 수 없습니다.")
        self.books[str(archive_book.book_id)] = archive_book

    def has_external_books(self) -> bool:
        return any(int(getattr(b, "page_count", len(b.pages))) > 0 for b in self.books.values())

    def total_page_count(self) -> int:
        return sum(int(getattr(b, "page_count", len(b.pages))) for b in self.books.values())

    def list_books(self) -> List[Dict[str, Any]]:
        """에이전트가 '외부에 어떤 책들이 있는지' 스스로 인식하는 메타 목록."""
        return [
            {
                "book_id": b.book_id,
                "title": b.title,
                "domain": b.domain,
                "num_pages": int(getattr(b, "page_count", len(b.pages))),
            }
            for b in self.books.values()
        ]

    def search_shelf(
        self,
        entity: str,
        relation: str = "location",
        scope: str = "현실",
        extra_terms: Optional[Sequence[str]] = None,
        min_wave_score: float = 0.58,
        top_k: int = 3,
    ) -> List[Tuple[ReferencePage, float]]:
        """모든 비치 도서를 `0% Attention` 파동 공명으로 스캔해 문턱 이상의 관련 페이지를 반환한다."""
        self.total_searches += 1
        hits: List[Tuple[ReferencePage, float]] = []
        for book in self.books.values():
            for page, sc in book.wave_search(
                entity=entity,
                relation=relation,
                scope=scope,
                extra_terms=extra_terms,
                top_k=top_k,
            ):
                # 2차 정밀 검증: 파동 공명 문턱 통과 + 핵심 개체/관계 정합성 확인 (오탐·환각 유입 방지!)
                if sc >= min_wave_score and (page.entity == entity or page.title == entity):
                    if page.relation == relation and page.scope == scope:
                        hits.append((page, sc))
        hits.sort(key=lambda x: x[1], reverse=True)
        return hits[:top_k]


class LibraryAwareHelixAgent:
    """3단 인지 사다리 통합 래퍼: [1단 내부 파동 기억] -> [2단 외부 백과사전 능동 열람·0-BP 학습] -> [3단 사용자 역질문]."""

    def __init__(
        self,
        agent: HelixUnifiedAgent,
        shelf: Optional[ExternalReferenceShelf] = None,
    ) -> None:
        self.agent = agent
        self.shelf = shelf or ExternalReferenceShelf(wave_dim=agent.wave_dim, seed=agent.seed)
        self.provenance_log: List[Dict[str, Any]] = []
        self.book_lookup_hits: int = 0
        self.book_lookup_misses: int = 0

    def answer_with_library(
        self,
        scope: str,
        entity: str,
        relation: str = "location",
        at_time: Optional[int] = None,
        allow_book_lookup: bool = True,
        min_wave_score: float = 0.58,
    ) -> Dict[str, Any]:
        """내부 기억 우선 -> 미지(`ABSTAIN_MISSING`) 시 외부 백과사전 능동 검색·읽기·0-BP 흡수 -> 최종 응답 + 고민 텔레메트리!"""
        # Tier 1: 내부 0-BP 파동 기억 + Q9 자가 탐색 (소요 시간 및 판단 근거 정밀 계측!)
        t1_start = time.perf_counter()
        resp = self.agent.answer_query(scope=scope, entity=entity, relation=relation, at_time=at_time)
        t1_ms = (time.perf_counter() - t1_start) * 1000.0

        # 내부 해결 불가 판정 기준(Gate 1) 상세 진단 수집
        failed_gates: List[str] = []
        if resp.status != "ANSWER":
            if resp.top1_echo < self.agent.top1_min_echo:
                failed_gates.append(f"top1_echo({resp.top1_echo:.3f})<{self.agent.top1_min_echo}")
            if resp.cfar_scr < self.agent.scr_missing_thresh:
                failed_gates.append(f"cfar_scr({resp.cfar_scr:.2f})<{self.agent.scr_missing_thresh}")
            if resp.entropy_norm > self.agent.entropy_confident_max:
                failed_gates.append(f"H_norm({resp.entropy_norm:.3f})>{self.agent.entropy_confident_max}")
            if resp.p_unknown > 0.35:
                failed_gates.append(f"p_unknown({resp.p_unknown:.3f})>0.35")
            for st in resp.explore_steps:
                if st.status == "STALLED":
                    failed_gates.append(f"step{st.step_idx}_{st.action}:STALLED")
                elif st.status == "CONVERGENCE_STOP":
                    failed_gates.append(f"step{st.step_idx}_{st.action}:CONVERGENCE_STOP")
                elif st.status == "HINT_ONLY":
                    failed_gates.append(f"step{st.step_idx}_{st.action}:CROSS_SCOPE_ISOLATED")

        alt_scopes_cnt = len([s for s in self.agent.known_scopes if s != scope and not s.startswith("SELF_SIM::")])
        telemetry: Dict[str, Any] = {
            "tier1_deliberation_ms": round(t1_ms, 4),
            "tier1_internal_steps": len(resp.explore_steps),
            "tier1_step_trace": [st.to_dict() for st in resp.explore_steps],
            "tier1_alt_scopes_scanned": alt_scopes_cnt if any(st.action == "cross_scope_camera_scan" for st in resp.explore_steps) else 0,
            "tier1_metrics": {
                "top1_echo": round(float(resp.top1_echo), 4),
                "cfar_scr": round(float(resp.cfar_scr), 4),
                "entropy_norm": round(float(resp.entropy_norm), 4),
                "p_unknown": round(float(resp.p_unknown), 4),
            },
            "tier1_thresholds": {
                "top1_min_echo": float(self.agent.top1_min_echo),
                "scr_missing_thresh": float(self.agent.scr_missing_thresh),
                "entropy_confident_max": float(self.agent.entropy_confident_max),
                "p_unknown_max": 0.35,
                "conflict_ratio_thresh": float(self.agent.conflict_ratio_thresh),
            },
            "tier1_failed_gates": failed_gates,
            "tier2_min_wave_score": float(min_wave_score),
            "tier2_library_search_ms": 0.0,
            "tier2_absorb_0bp_ms": 0.0,
            "tier2_best_raw_wave_score": 0.0,
            "tier2_best_raw_title": None,
        }

        if resp.status == "ANSWER" or resp.conflict_candidates or at_time is not None:
            return {
                "response": resp,
                "tier_used": "tier1_internal_memory",
                "used_external_book": False,
                "citation": None,
                "passage": None,
                "telemetry": telemetry,
            }

        # Tier 2: 내부에 없을 때 외부 도서관 존재를 인식하고 스스로 책을 찾아 읽음!
        if allow_book_lookup and self.shelf.has_external_books():
            t2_start = time.perf_counter()
            hits = self.shelf.search_shelf(
                entity=entity,
                relation=relation,
                scope=scope,
                min_wave_score=min_wave_score,
                top_k=2,
            )
            t2_search_ms = (time.perf_counter() - t2_start) * 1000.0
            telemetry["tier2_library_search_ms"] = round(t2_search_ms, 4)

            if hits:
                best_page, wave_sc = hits[0]
                telemetry["tier2_best_raw_wave_score"] = round(float(wave_sc), 4)
                telemetry["tier2_best_raw_title"] = best_page.title
                self.shelf.total_pages_read += 1
                self.book_lookup_hits += 1

                # D139 준수: 검증된 외부 도서 지식을 0-BP로 장기기억에 흡수(다음 질문부터는 내부 기억 1스텝 직답!)
                t_abs = time.perf_counter()
                self.agent.observe(
                    op="fact",
                    scope=best_page.scope,
                    ent_a=best_page.entity,
                    ent_b_or_loc=best_page.value,
                    source_side="external",
                    relation=best_page.relation,
                    salience=1.2,
                )
                telemetry["tier2_absorb_0bp_ms"] = round((time.perf_counter() - t_abs) * 1000.0, 4)

                cite = best_page.citation()
                self.provenance_log.append(
                    {
                        "tick": self.agent.tick,
                        "scope": best_page.scope,
                        "entity": best_page.entity,
                        "relation": best_page.relation,
                        "value": best_page.value,
                        "citation": cite,
                        "wave_score": round(float(wave_sc), 4),
                    }
                )
                # 책에서 방금 배운 내용을 바탕으로 응답 구성
                steps = list(resp.explore_steps) + [
                    ExplorationStep(
                        step_idx=len(resp.explore_steps) + 1,
                        action="external_book_lookup_and_read",
                        status="ANSWER",
                        candidate=best_page.value,
                        cfar_scr=round(float(wave_sc * 10.0), 3),
                        entropy_norm=0.05,
                        detail=f"외부 도서 능동 열람 및 0-BP 흡수: {cite} (wave_sim={wave_sc:.3f})",
                    )
                ]
                reply = (
                    f"내부 기억에는 없었으나 외부 참고서 [{best_page.title}]에서 직접 찾아 확인했습니다: "
                    f"‘{scope}’ 기준 ‘{entity}’의 [{relation}] 정보는 ‘{best_page.value}’입니다."
                )
                learned_resp = AgentResponse(
                    status="ANSWER",
                    answer=best_page.value,
                    korean_reply=reply,
                    question_for_user=None,
                    scope=scope,
                    entity=entity,
                    relation=relation,
                    route_used=f"tier2_external_book::{best_page.book_id}",
                    cfar_scr=round(float(wave_sc * 10.0), 3),
                    entropy_norm=0.05,
                    top1_echo=float(wave_sc),
                    p_unknown=0.02,
                    explore_steps=steps,
                    workspace=resp.workspace,
                )
                return {
                    "response": learned_resp,
                    "tier_used": "tier2_external_book",
                    "used_external_book": True,
                    "citation": cite,
                    "passage": best_page.passage,
                    "telemetry": telemetry,
                }
            else:
                # 백과사전에도 없을 때 최고 근접 파동 공명값을 기록해 '왜 포기했는지' 투명하게 공개!
                best_raw = -1.0
                best_title = None
                for book in self.shelf.books.values():
                    raw_top = book.wave_search(entity=entity, relation=relation, scope=scope, top_k=1)
                    if raw_top and raw_top[0][1] > best_raw:
                        best_raw = float(raw_top[0][1])
                        best_title = raw_top[0][0].title
                telemetry["tier2_best_raw_wave_score"] = round(max(0.0, best_raw), 4)
                telemetry["tier2_best_raw_title"] = best_title
                self.book_lookup_misses += 1

        # Tier 3: 내부 기억에도 없고 외부 백과사전에도 없는 진짜 미지 정보 -> 정직한 사용자 역질문!
        return {
            "response": resp,
            "tier_used": "tier3_ask_human",
            "used_external_book": False,
            "citation": None,
            "passage": None,
            "telemetry": telemetry,
        }
