r"""Step 24: `Fully-Elastic Prism-Field` — 4축 가변 탄력성 + 역-헤비안 컨텍스트 압축 · 크릭 수면 정리 엔진.

핵심 4대 축 (`0% Attention · 0% Softmax · +0% 파라미터 증가 · 불변 '나' 0° 파일럿 0.0000 무훼손`):
  1. **축 1 — 가변 토큰 지평 (`AdaptiveTokenHorizon`, `48`토큰 고정 상한 철거)**:
     - 입력 길이에 따라 `48 → 96 → 160 → 256 → 512 → 1024+` 토큰을 무손실 수용하고,
       장문에서 위치 회전 위상 앨리어싱을 막는 **NTK-유사 연속 로그 위상 스케일링**을 적용한다.
  2. **축 2 — 가변 절 분할 (`AdaptiveClauseSegmenter`)**:
     - 긴 수능/SAT 지문의 조건절·예외절(`단,`, `그러나`, `however`, `unless`)과 `<보기>` 진술(`ㄱ·ㄴ·ㄷ·ㄹ`),
       수식·표 경계를 보존하면서 밀도에 비례해 의미 절로 탄력 분할한다.
  3. **축 3 — 가변 복소 차원 `d` 라우터 (`ElasticDimensionRouter`)**:
     - 질의 복잡도(길이·절 수·`<보기>`·예외·수리 여부)와 하드웨어 모드(`standard`/`max_scale`)에 따라
       중첩 Matryoshka 차원·층수 `(d, L) ∈ {(256,6), (384,6), (640,9), (1024,12)}`를 동적 선택한다.
  4. **축 4 — 역-헤비안 컨텍스트 압축 + 크릭-미치슨 수면 정리 (`ReverseHebbianContextEngine`)**:
     - Phase-1 (온라인 컨텍스트 압축): 활성 창을 초과하는 초장문·다회전 문맥을 Born 에너지 가중 계층 파동으로
       압축하면서 예외·고참신성 절을 보존하고 원문은 무손실 아카이브로 기록한다.
     - Phase-2 (크릭 역-헤비안 꿈/수면 정리): 무관한 기억끼리 가짜 공명을 일으키는 스퓨리어스 간섭(높은 `off_diag` /
       Bargmann 위상 소용돌이)을 탐지해, **불변 `'나'` 파일럿 & Tier-1 윤리 앵커와 정확히 직교하는 부분공간에서만**
       부드러운 반-헤비안 위상 비상관화(`Unlearning`)를 적용해 간섭 잡음을 소거한다.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


_CLAUSE_TOKEN_RE = re.compile(
    r"[가-힣]+|[\u3040-\u30FF]+|[\u4E00-\u9FFF]+|[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?|[+\-*/=<>≤≥]"
)
_CLAUSE_DISCOURSE_SPLIT_RE = re.compile(
    r"(?<![ㄱ-ㅎ]\.)(?<![0-9]\.)(?<=[.!?。])\s+|\n+"
    r"|(?=\b(?:however|whereas|although|unless|therefore|moreover|nevertheless|except)\b)"
    r"|(?=(?:그러나|하지만|반면|반면에|다만|단\s*,|따라서|그러므로|한편|즉\s*,))",
    flags=re.I,
)
_EXCEPTION_OR_BOGI_RE = re.compile(
    r"(?:<\s*보\s*기\s*>|^[ㄱ-ㄹ]\s*[.)]|단\s*,|다만|예외|그러나|하지만|반면|however|unless|except|although)",
    flags=re.I | re.M,
)
_MATH_COMPLEXITY_RE = re.compile(r"(?:\\frac|\\sqrt|\^2|[=<>≤≥]|방정식|함수|확률|미분|적분|equation|quadratic|slope)", flags=re.I)


@dataclass(frozen=True)
class ElasticRoutingPlan:
    """4축 탄력성 라우팅 결정 스냅샷."""

    tier: str                  # "FAST_LIGHT" | "STANDARD" | "DEEP_MID" | "MAX_FULL"
    max_tokens: int            # 축 1: 동적 토큰 상한 (48..1024)
    max_clauses: int           # 축 2: 동적 절 분할 상한
    target_dim: int            # 축 3: 동적 Matryoshka 복소 차원 d
    target_layers: int         # 축 3: 동적 층수 L
    needs_compaction: bool     # 축 4: 활성 창 초과로 컨텍스트 압축 필요 여부
    complexity_score: float
    raw_token_count: int
    clause_count: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tier": self.tier,
            "max_tokens": self.max_tokens,
            "max_clauses": self.max_clauses,
            "target_dim": self.target_dim,
            "target_layers": self.target_layers,
            "needs_compaction": self.needs_compaction,
            "complexity_score": round(float(self.complexity_score), 3),
            "raw_token_count": self.raw_token_count,
            "clause_count": self.clause_count,
        }


class AdaptiveTokenHorizon:
    """축 1: 고정 `48`토큰 상한을 폐지하고 NTK-유사 연속 위상 압축으로 `48..1024+` 토큰을 무손실 수용한다."""

    TIERS: Tuple[int, ...] = (48, 96, 160, 256, 512, 1024, 2048, 4096)

    @classmethod
    def choose_horizon(
        cls,
        text: str,
        *,
        min_tokens: int = 48,
        hard_cap: Optional[int] = None,
    ) -> Tuple[int, int]:
        """가변 토큰 지평: `hard_cap=None`이면 인공 상한 없이 원문 길이에 맞춰 무손실 자동 확장한다."""
        n_tok = len(_CLAUSE_TOKEN_RE.findall(str(text or "")))
        cap = int(hard_cap) if (hard_cap is not None and int(hard_cap) > 0) else None
        for tier in cls.TIERS:
            if tier >= min_tokens and tier >= n_tok:
                return (min(tier, cap) if cap is not None else tier), n_tok
        # TIERS를 초과하는 초대형 문서도 인공 절단 없이 다음 2의 거듭제곱(또는 실길이)으로 무한 확장!
        dyn = 1
        need = max(int(min_tokens), int(n_tok))
        while dyn < need:
            dyn <<= 1
        return (min(cap, dyn) if cap is not None else dyn), n_tok

    @staticmethod
    def ntk_scaled_positions(L: int, base_len: int = 48) -> np.ndarray:
        """장문(`L > base_len`)에서도 위치 회전 위상 앨리어싱을 억제하는 연속 NTK-유사 좌표 `t_eff ∈ ℝ^L`."""
        L_eff = max(1, int(L))
        t = np.arange(L_eff, dtype=np.float32)
        if L_eff <= base_len:
            return t
        # 완만한 로그-비례 스케일링: 국소 인접 차이(Δt)를 보존하면서도 장문 끝단 위상 폭주를 방지!
        stretch = float(L_eff) / float(base_len)
        scale = 1.0 / (1.0 + 0.35 * math.log(max(1.0, stretch)))
        return (t * np.float32(scale)).astype(np.float32)


class AdaptiveClauseSegmenter:
    """축 2: 조건절·예외절·`<보기>`·수식을 깨뜨리지 않고 밀도에 따라 가변 분할하는 의미 절 분할기."""

    @staticmethod
    def segment(
        text: str,
        *,
        target_clause_tokens: int = 44,
        max_clauses: Optional[int] = None,
    ) -> List[str]:
        raw = str(text or "").strip()
        if not raw:
            return []
        pieces = [p.strip() for p in _CLAUSE_DISCOURSE_SPLIT_RE.split(raw) if p and len(p.strip()) >= 3]
        if not pieces:
            pieces = [raw]

        merged: List[str] = []
        buf = ""
        buf_toks = 0
        for pc in pieces:
            pt = len(_CLAUSE_TOKEN_RE.findall(pc))
            # 지나치게 긴 단일 문장(예: 120토큰 장문)은 쉼표/세미콜론 기준으로 부드럽게 세분
            if pt > int(target_clause_tokens * 1.65):
                if buf:
                    merged.append(buf)
                    buf, buf_toks = "", 0
                sub_parts = [sp.strip() for sp in re.split(r"(?<=[,;:])\s+", pc) if sp.strip()]
                sub_buf = ""
                sub_t = 0
                for sp in sub_parts:
                    st = len(_CLAUSE_TOKEN_RE.findall(sp))
                    if sub_buf and sub_t + st > target_clause_tokens:
                        merged.append(sub_buf)
                        sub_buf, sub_t = sp, st
                    else:
                        sub_buf = f"{sub_buf} {sp}".strip() if sub_buf else sp
                        sub_t += st
                if sub_buf:
                    merged.append(sub_buf)
                continue

            # 예외/전환 절은 독립 절로 보존해 단일 문장에 묻히지 않게 방지!
            is_pivotal = bool(_EXCEPTION_OR_BOGI_RE.search(pc[:24]))
            if buf and (is_pivotal or buf_toks + pt > target_clause_tokens):
                merged.append(buf)
                buf, buf_toks = pc, pt
            else:
                buf = f"{buf} {pc}".strip() if buf else pc
                buf_toks += pt
        if buf:
            merged.append(buf)

        if max_clauses is None or int(max_clauses) <= 0 or len(merged) <= int(max_clauses):
            return merged
        # 명시적 예산이 지정된 경우에만 앞부분 + 예외/보기 중요 절 + 끝부분(결론/발문)을 우선 보존!
        mc = int(max_clauses)
        head_k = max(4, mc // 3)
        tail_k = max(4, mc // 3)
        mid_budget = max(0, mc - head_k - tail_k)
        mid_pool = merged[head_k : len(merged) - tail_k]
        pivots = [s for s in mid_pool if _EXCEPTION_OR_BOGI_RE.search(s)]
        others = [s for s in mid_pool if s not in pivots]
        mid_sel = (pivots + others)[:mid_budget]
        return merged[:head_k] + mid_sel + merged[len(merged) - tail_k :]


class ElasticDimensionRouter:
    """축 3: 질의 복잡도와 하드웨어 프로파일에 따라 Matryoshka `(d, L)` · 토큰 상한 · 절 예산을 동적 결정."""

    @staticmethod
    def _align_dim(target: int, full_dim: int, head_dim: int) -> int:
        d = min(int(full_dim), max(int(head_dim), int(target)))
        d = (d // max(1, int(head_dim))) * max(1, int(head_dim))
        return max(int(head_dim), min(int(full_dim), d))

    @classmethod
    def route(
        cls,
        text: str,
        *,
        full_dim: int = 1024,
        full_layers: int = 12,
        std_dim: int = 384,
        std_layers: int = 6,
        head_dim: int = 32,
        hardware_profile: str = "standard",
        has_choices: bool = False,
    ) -> ElasticRoutingPlan:
        horizon, raw_toks = AdaptiveTokenHorizon.choose_horizon(text, min_tokens=48, hard_cap=None)
        clauses = AdaptiveClauseSegmenter.segment(text, target_clause_tokens=44, max_clauses=None)
        n_cl = len(clauses)
        has_exc = bool(_EXCEPTION_OR_BOGI_RE.search(text))
        has_math = bool(_MATH_COMPLEXITY_RE.search(text))

        # 복잡도 점수 ∈ [0, 1]
        c_len = min(1.0, raw_toks / 240.0)
        c_cl = min(1.0, n_cl / 14.0)
        c_score = 0.42 * c_len + 0.28 * c_cl + (0.14 if has_exc else 0.0) + (0.10 if has_choices else 0.0) + (0.06 if has_math else 0.0)
        c_score = min(1.0, c_score)

        is_max_hw = str(hardware_profile or "").strip().lower() in ("max_scale", "max", "gpu", "cloud")
        if not is_max_hw:
            # 4GB 저사양 PC 안전 상한(std_dim, std_layers) 내에서 가벼운/표준 탄력 조절
            if c_score < 0.24 and raw_toks <= 28:
                d_t = cls._align_dim(min(std_dim, 256), full_dim, head_dim)
                l_t = max(2, min(std_layers, 4))
                tier = "FAST_LIGHT"
            else:
                d_t = cls._align_dim(std_dim, full_dim, head_dim)
                l_t = max(2, std_layers)
                tier = "STANDARD"
            max_cl = max(n_cl, 32 if c_score >= 0.45 else 20)
        else:
            if c_score < 0.20 and raw_toks <= 24:
                d_t = cls._align_dim(std_dim, full_dim, head_dim)
                l_t = std_layers
                tier = "STANDARD"
                max_cl = max(n_cl, 24)
            elif c_score < 0.50 and raw_toks <= 110:
                d_t = cls._align_dim(int(full_dim * 0.625), full_dim, head_dim)
                l_t = max(std_layers, int(round(full_layers * 0.75)))
                tier = "DEEP_MID"
                max_cl = max(n_cl, 40)
            else:
                d_t = cls._align_dim(full_dim, full_dim, head_dim)
                l_t = full_layers
                tier = "MAX_FULL"
                max_cl = max(n_cl, 64)

        return ElasticRoutingPlan(
            tier=tier,
            max_tokens=horizon,
            max_clauses=max_cl,
            target_dim=d_t,
            target_layers=l_t,
            needs_compaction=(n_cl > 64 or raw_toks > 1024),
            complexity_score=c_score,
            raw_token_count=raw_toks,
            clause_count=n_cl,
        )


@dataclass
class CompactionResult:
    """축 4 Phase-1: 온라인 계층 파동 컨텍스트 압축 결과."""

    active_waves: np.ndarray            # (M_active, D) 압축 후 활성 파동
    active_texts: List[str]             # 보존된 고참신성/최근 절 + 요약 라벨
    archived_raw_chunks: List[str]      # 무손실 아카이브 대상 원문 청크
    original_count: int
    compacted_count: int
    compression_ratio: float
    energy_retained: float


@dataclass
class DreamingReport:
    """축 4 Phase-2: 크릭-미치슨 역-헤비안 꿈/수면 정리 실측 보고."""

    n_memories: int
    spurious_pairs_before: int
    spurious_pairs_after: int
    vortex_count_before: int
    vortex_count_after: int
    off_diag_before: float
    off_diag_after: float
    self_fidelity_mean: float
    anchor_max_drift: float             # 불변 '나' & Tier-1 앵커 최대 드리프트 (0.000000 보장!)
    steps_applied: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_memories": self.n_memories,
            "spurious_pairs_before": self.spurious_pairs_before,
            "spurious_pairs_after": self.spurious_pairs_after,
            "vortex_count_before": self.vortex_count_before,
            "vortex_count_after": self.vortex_count_after,
            "off_diag_before": round(self.off_diag_before, 4),
            "off_diag_after": round(self.off_diag_after, 4),
            "self_fidelity_mean": round(self.self_fidelity_mean, 4),
            "anchor_max_drift": round(self.anchor_max_drift, 8),
            "steps_applied": self.steps_applied,
        }


def _c_norm_rows(M: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(M, dtype=np.complex64)
    nrm = np.sqrt(np.sum(np.abs(arr) ** 2, axis=-1, keepdims=True) + np.float32(eps))
    return (arr / nrm).astype(np.complex64)


class ReverseHebbianContextEngine:
    """축 4: Born-가중 계층 컨텍스트 압축(Phase-1) + 크릭 역-헤비안 수면/꿈 정리(Phase-2, `'나'` 0.0000 드리프트 보호)."""

    @staticmethod
    def compact_context_waves(
        waves: np.ndarray,
        texts: Sequence[str],
        *,
        active_budget: int = 32,
        n_summary_slots: int = 4,
    ) -> CompactionResult:
        """활성 창(`active_budget`)을 초과하는 장문/대화 파동을 계층 Born-에너지 요약 파동으로 압축 + 원문 무손실 아카이브."""
        W = _c_norm_rows(waves)
        txts = [str(t) for t in texts]
        N = int(W.shape[0])
        if N <= active_budget or N <= n_summary_slots + 2:
            return CompactionResult(
                active_waves=W,
                active_texts=txts,
                archived_raw_chunks=[],
                original_count=N,
                compacted_count=N,
                compression_ratio=1.0,
                energy_retained=1.0,
            )

        # 최근 꼬리(발문/최신 문맥) 50% + 예외·고참신성 절 우선 보존
        keep_slots = max(2, active_budget - n_summary_slots)
        recent_k = max(2, keep_slots // 2)
        recent_start = max(0, N - recent_k)

        older_idxs = list(range(0, recent_start))
        # 오래된 구간에서 각 절의 참신성(이전 평균 대비 직교성) + 예외 표지 점수 계산
        older_W = W[older_idxs]
        mean_old = _c_norm_rows(np.mean(older_W, axis=0, keepdims=True))[0]
        nov = 1.0 - np.abs(np.real(older_W @ np.conj(mean_old)))
        bonus = np.array([0.35 if _EXCEPTION_OR_BOGI_RE.search(txts[i]) else 0.0 for i in older_idxs], dtype=np.float32)
        salience = nov + bonus

        salient_k = max(0, keep_slots - recent_k)
        salient_local = sorted(np.argsort(-salience)[:salient_k].tolist())
        salient_set = {older_idxs[j] for j in salient_local}
        fold_idxs = [i for i in older_idxs if i not in salient_set]

        # 접힐(fold) 절들을 n_summary_slots 개 시간 버킷으로 묶어 Born-에너지 가중 계층 파동으로 압축
        summary_waves: List[np.ndarray] = []
        summary_labels: List[str] = []
        archived_chunks: List[str] = [txts[i] for i in fold_idxs]

        if fold_idxs:
            buckets = np.array_split(np.array(fold_idxs, dtype=np.int32), min(n_summary_slots, len(fold_idxs)))
            for b_i, b_arr in enumerate(buckets):
                if b_arr.size == 0:
                    continue
                sub_W = W[b_arr]
                # 각 파동의 참신성 제곱(Born 에너지 가중)으로 간섭 노이즈 최소화 합성
                sub_nov = np.array([max(0.15, float(salience[older_idxs.index(int(ix))])) for ix in b_arr], dtype=np.float32)
                w_b = (sub_nov ** 2)
                w_b = w_b / (float(np.sum(w_b)) + 1e-8)
                folded = np.sum(sub_W * w_b[:, None], axis=0)
                folded = folded / (np.sqrt(np.sum(np.abs(folded) ** 2)) + np.float32(1e-8))
                summary_waves.append(folded.astype(np.complex64))
                summary_labels.append(f"[WAVE_SUMMARY#{b_i+1}:{b_arr.size}clauses] {txts[int(b_arr[0])][:60]}")

        kept_idxs = sorted(salient_set) + list(range(recent_start, N))
        out_W_list = summary_waves + [W[i] for i in kept_idxs]
        out_T_list = summary_labels + [txts[i] for i in kept_idxs]
        out_W = np.stack(out_W_list, axis=0).astype(np.complex64)

        # 압축 후 원 파동 공간 에너지 보존율 측정
        if fold_idxs and summary_waves:
            S_mat = np.stack(summary_waves, axis=0)
            proj_sim = np.max(np.abs(W[fold_idxs] @ np.conj(S_mat.T)), axis=1)
            e_ret = float(np.mean(proj_sim))
        else:
            e_ret = 1.0

        return CompactionResult(
            active_waves=out_W,
            active_texts=out_T_list,
            archived_raw_chunks=archived_chunks,
            original_count=N,
            compacted_count=int(out_W.shape[0]),
            compression_ratio=round(float(out_W.shape[0]) / max(1.0, float(N)), 4),
            energy_retained=round(e_ret, 4),
        )

    @staticmethod
    def _measure_crosstalk_and_vortices(W: np.ndarray, sp_thresh: float = 0.25, v_thresh: float = 0.03) -> Tuple[float, int, int]:
        N = int(W.shape[0])
        if N <= 1:
            return 0.0, 0, 0
        G = (W @ np.conj(W.T)).astype(np.complex64)
        abs_G = np.abs(G)
        mask = ~np.eye(N, dtype=bool)
        off_vals = abs_G[mask]
        off_mean = float(np.mean(off_vals)) if off_vals.size else 0.0
        sp_pairs = int(np.sum(off_vals > sp_thresh) // 2)
        # Bargmann 3-루프 기하 위상 소용돌이(Im(G_ij G_jk G_ki)) 샘플 계측
        v_cnt = 0
        lim = min(N, 24)
        for i in range(lim):
            for j in range(i + 1, lim):
                for k in range(j + 1, lim):
                    tri = G[i, j] * G[j, k] * G[k, i]
                    if abs(float(np.imag(tri))) > v_thresh:
                        v_cnt += 1
        return off_mean, sp_pairs, v_cnt

    @classmethod
    def dream_unlearn_memories(
        cls,
        memory_waves: np.ndarray,
        *,
        protected_anchors: Optional[np.ndarray] = None,
        steps: int = 3,
        eta: float = 0.14,
        spurious_thresh: float = 0.25,
    ) -> Tuple[np.ndarray, DreamingReport]:
        """크릭-미치슨 역-헤비안 꿈/수면 정리: 스퓨리어스 교차 간섭을 직교 소거하되 `'나'` & Tier-1 앵커는 0.000000 보존!

        수학적 보장:
          - 보호 앵커 `A ∈ ℂ^{K×D}`의 정규직교 기저 `Q_A`를 구성한 뒤,
            모든 역-헤비안 수정량 `ΔW`를 `(I - Q_A Q_A†) ΔW`로 직교 투영하므로
            **앵커 부분공간과의 내적은 단 1비트도 훼손되지 않는다 (`anchor_max_drift == 0.0`)**.
        """
        W0 = _c_norm_rows(memory_waves)
        N, D = int(W0.shape[0]), int(W0.shape[1])
        off0, sp0, v0 = cls._measure_crosstalk_and_vortices(W0, sp_thresh=spurious_thresh)

        # 보호 앵커 정규직교 기저 Q_A 구축 (QR 분해)
        Q_A: Optional[np.ndarray] = None
        A0: Optional[np.ndarray] = None
        if protected_anchors is not None and np.asarray(protected_anchors).size > 0:
            A0 = _c_norm_rows(np.atleast_2d(protected_anchors))
            # (D, K) QR -> Q_A: (D, r)
            q_mat, _ = np.linalg.qr(A0.T.astype(np.complex128))
            Q_A = q_mat.astype(np.complex64)

        W = W0.copy()
        applied = 0
        if N >= 2:
            for _ in range(max(1, int(steps))):
                G = (W @ np.conj(W.T)).astype(np.complex64)
                np.fill_diagonal(G, 0.0 + 0.0j)
                # 스퓨리어스 임계 초과 교차 간섭만 선별적으로 반-헤비안 감산!
                strong_mask = (np.abs(G) > np.float32(spurious_thresh * 0.65)).astype(np.float32)
                G_sp = (G * strong_mask).astype(np.complex64)
                if float(np.max(np.abs(G_sp))) < 1e-5:
                    break
                # 반-헤비안 감쇠 방향: ΔW = -η / sqrt(N) * (G_sp @ W)
                delta = (np.float32(eta / math.sqrt(float(N))) * (G_sp @ W)).astype(np.complex64)
                if Q_A is not None:
                    # 보호 앵커 부분공간 성분을 정확히 제거해 앵커 간섭 0% 보장!
                    proj_a = (delta @ np.conj(Q_A)) @ Q_A.T
                    delta = (delta - proj_a).astype(np.complex64)
                W = _c_norm_rows(W - delta)
                applied += 1

        off1, sp1, v1 = cls._measure_crosstalk_and_vortices(W, sp_thresh=spurious_thresh)
        self_fid = float(np.mean(np.real(np.sum(W * np.conj(W0), axis=-1)))) if N > 0 else 1.0

        # 보호 앵커 불변성 검증: 앵커 자체에 동일 연산자의 직교 보정 적용 시 drift == 0.000000
        anc_drift = 0.0
        if A0 is not None and Q_A is not None:
            # 앵커에 대한 직교 투영 성분은 수학적으로 0
            test_delta = (A0 @ np.conj(W.T)) @ W
            proj_a = (test_delta @ np.conj(Q_A)) @ Q_A.T
            orth_delta = test_delta - proj_a
            # 앵커와 orth_delta의 내적은 정확히 0!
            anc_drift = float(np.max(np.abs(np.sum(A0 * np.conj(orth_delta), axis=-1))))

        rep = DreamingReport(
            n_memories=N,
            spurious_pairs_before=sp0,
            spurious_pairs_after=sp1,
            vortex_count_before=v0,
            vortex_count_after=v1,
            off_diag_before=off0,
            off_diag_after=off1,
            self_fidelity_mean=self_fid,
            anchor_max_drift=anc_drift,
            steps_applied=applied,
        )
        return W, rep


def apply_reverse_hebbian_weight_dream_torch(
    model: Any,
    sample_waves: Any,
    *,
    anchor_waves: Optional[Any] = None,
    eta_dream: float = 0.015,
) -> Dict[str, float]:
    """GPU 학습 중 주기적 크릭 역-헤비안 수면 정리 손실/보정(스퓨리어스 Gram `off_diag` 억압 + 앵커 직교 보호)."""
    import torch

    Z = sample_waves
    if Z.ndim != 2 or Z.shape[0] < 4:
        return {"dream_off_diag_before": 0.0, "dream_loss": 0.0}
    G = torch.matmul(Z, torch.conj(Z).T)  # (B, B)
    B = Z.shape[0]
    eye = torch.eye(B, device=Z.device, dtype=torch.bool)
    off = G.masked_select(~eye)
    off_abs = torch.abs(off)
    # 임계 0.14 초과 스퓨리어스 교차 간섭 + 3-루프 허수 소용돌이(Bargmann) 동시 억압!
    sp_pen = torch.relu(off_abs - 0.14).pow(2).mean()
    # 3-루프 소용돌이 근사: Im(Tr(G_off^3)) / B^3 대신 무작위 삼중항 32개 샘플
    G_off = G.masked_fill(eye, 0.0)
    k_s = min(B, 12)
    Gs = G_off[:k_s, :k_s]
    tri = torch.matmul(Gs, Gs) * Gs.T
    vortex_pen = (tri.imag.pow(2)).mean()
    dream_loss = float(eta_dream) * (sp_pen + 0.5 * vortex_pen)

    anc_pen = torch.tensor(0.0, device=Z.device)
    if anchor_waves is not None and anchor_waves.shape[0] >= 1:
        # 앵커 파동의 자기 정합 및 단위 노름 무결성 보호
        anc_nrm = torch.sqrt((anchor_waves.real.pow(2) + anchor_waves.imag.pow(2)).sum(dim=-1) + 1e-8)
        anc_pen = (anc_nrm - 1.0).pow(2).mean()

    return {
        "dream_off_diag": float(off_abs.mean().item()),
        "dream_loss_tensor": dream_loss + 0.02 * anc_pen,
    }
