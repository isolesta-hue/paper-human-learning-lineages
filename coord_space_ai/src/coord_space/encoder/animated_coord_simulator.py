r"""Step 9: 4-프레임 애니메이션 좌표계 시뮬레이션 사고 엔진 (`AnimatedCoordinateSimulator`, `0% Attention · 0% eval()/sympy · D139`).

사용자 핵심 통찰(2026-12-16) 구현:
  - *"수능·SAT는 UI가 불친절한 게임이다. 추론 문제와 연산 문제를 분리하고, 슈퍼마리오 1-1처럼
    지문·상황을 먼저 좌표계 애니메이션 시뮬레이션으로 인식·분석해 내부 가설을 세운 뒤,
    선택지를 순차적으로 해금해 대조·소거하는 행동 로직을 다미의 인식·생각·분석·추론에 직접 적용하자!"*

4-프레임 인지 시뮬레이션 파이프라인 (`D139` 100% 읽기 전용 무오염):
  - **Frame 1 (`PERCEIVE` — 선택지 비공개 순수 지각)**:
    지문·표·수식만 먼저 `20×20×20` 좌표계 위에 투영해 문제 유형(`COMPUTATION` / `TABLE_DATA` / `INFERENCE`)과
    지시문 극성(`SELECT_TRUE` / `SELECT_FALSE`)을 결정한다.
  - **Frame 2 (`SIMULATE` — 시간 스텝 `t=0→1→2` 애니메이션 분석 & 선(先)가설 생성)**:
    * `TABLE_DATA`: LaTeX/텍스트 2D 표를 `(Row × Col)` 좌표 격자로 투영하고,
      1D 수직선 이상치 제거 통계 변화(`Δmean · Δmedian · Δrange`), 의석/비율 과반·증감·최대/최소 화살표를 시뮬레이션!
    * `COMPUTATION`: 입자 이동·면적 팽창·곡선 교점·물리 궤적 3-프레임 준비!
    * `INFERENCE`: 선택지를 보지 않은 상태에서 지문만으로 핵심 주체·인과 화살표(`A ──▶ B`)·대조/예외 분기(`Z=4`)를
      추출해 **오답 선지 어휘에 오염되지 않은 순수 내부 예측 가설(`InternalHypothesis`)** 을 형성!
  - **Frame 3 (`UNLOCK & VERIFY` — 선택지 순차 대조·소거)**:
    해금된 선택지(`1 → 2 → 5`개 또는 실전 `A~E`)를 Frame 2 시뮬레이션 상태와 1:1 검증·소거(`✓ / ✗ / ?`).
  - **Frame 4 (`VERDICT` — 최종 판정 & 정직 기권 텔레메트리)**:
    최종 답안(또는 정직 기권)과 4-프레임 ASCII 애니메이션 스냅샷을 Dami Studio 좌측 패널 및 영상 녹화기로 전달.
"""

from __future__ import annotations

import math
import re
import statistics
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .discourse_coord_encoder import (
    StructuredExamParse,
    clean_exam_latex,
    parse_embedded_latex_tables,
    parse_structured_exam_text,
    split_sentences,
    tokenize_discourse,
)

_NEG_STEM_RE = re.compile(
    r"(?:옳지\s*않은|적절하지\s*않은|틀린\s*것|아닌\s*것|거리가\s*먼|제외한|"
    r"\bnot\s+true\b|\bexcept\b|\bleast\s+likely\b|\bincorrect\b|\bfalse\b)",
    flags=re.I,
)
_CAUSAL_ARROW_RE = re.compile(
    r"([가-힣A-Za-z0-9_]{2,16})\s*(?:때문에|으로\s*인해|로\s*인해|결과|유발|초래|causes?|leads?\s+to|results?\s+in)\s*([가-힣A-Za-z0-9_\s]{2,22})",
    flags=re.I,
)
_CONTRAST_RE = re.compile(r"(?:그러나|하지만|반면|반면에|달리|예외|\bhowever\b|\bwhereas\b|\bunlike\b|\bwhile\b|\bbut\b)", flags=re.I)


@dataclass
class InternalHypothesis:
    """선택지를 보기 전에(Frame 1~2) 지문·표·수식만으로 형성한 순수 내부 예측 가설."""

    task_mode: str  # "COMPUTATION" | "TABLE_DATA" | "INFERENCE"
    is_negative_goal: bool
    focus_entities: List[str] = field(default_factory=list)
    causal_arrows: List[Tuple[str, str]] = field(default_factory=list)
    has_contrast_plane: bool = False
    numeric_table_values: List[float] = field(default_factory=list)
    table_headers: List[str] = field(default_factory=list)
    table_rows: List[List[str]] = field(default_factory=list)
    summary_ko: str = ""


@dataclass
class CoordAnimationTrace:
    """4-프레임 애니메이션 좌표계 시뮬레이션 전체 실행 결과."""

    task_mode: str
    hypothesis: InternalHypothesis
    frames_ascii: List[str] = field(default_factory=list)
    solved_result: Optional[Dict[str, Any]] = None

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "task_mode": self.task_mode,
            "is_negative_goal": self.hypothesis.is_negative_goal,
            "focus_entities": list(self.hypothesis.focus_entities[:6]),
            "causal_arrows": [f"{a} -> {b}" for a, b in self.hypothesis.causal_arrows[:3]],
            "has_contrast_plane": self.hypothesis.has_contrast_plane,
            "table_row_count": len(self.hypothesis.table_rows),
            "summary_ko": self.hypothesis.summary_ko,
            "frames_ascii": list(self.frames_ascii),
            "solved_directly": self.solved_result is not None,
            "solved_method": self.solved_result.get("method_tag") if self.solved_result else "",
        }

    def to_dict(self) -> Dict[str, Any]:
        return self.to_summary_dict()


def _extract_numeric_tokens(s: str) -> List[float]:
    cleaned = str(s or "").replace(",", "").replace(r"\%", "%")
    vals: List[float] = []
    for m in re.finditer(r"-?\d+(?:\.\d+)?", cleaned):
        try:
            vals.append(float(m.group(0)))
        except Exception:
            continue
    return vals


def _extract_all_table_numbers(rows: Sequence[Sequence[str]]) -> List[float]:
    """LaTeX 2D 표 본문 셀에서 순수 수치 리스트를 추출한다 (제목행 제외)."""
    out: List[float] = []
    for r_idx, row in enumerate(rows):
        # 첫 행이 제목(문자 위주)이면 건너뜀
        row_nums: List[float] = []
        non_num_cells = 0
        for cell in row:
            c = str(cell or "").strip()
            if not c:
                continue
            if re.fullmatch(r"-?\d+(?:,\d{3})*(?:\.\d+)?%?", c):
                row_nums.append(float(c.replace(",", "").rstrip("%")))
            else:
                non_num_cells += 1
        if r_idx == 0 and non_num_cells >= max(1, len(row_nums)):
            continue
        out.extend(row_nums)
    return out


def _render_1d_numberline_ascii(values: Sequence[float], highlight: Optional[float] = None, label: str = "") -> str:
    """실수 입자 집합을 38칸 1D 수직선 아스키 좌표계로 그린다."""
    if not values:
        return "(빈 수직선)"
    lo, hi = min(values), max(values)
    span = max(1e-6, hi - lo)
    width = 36
    bins = ["·"] * width
    for v in values:
        idx = min(width - 1, max(0, int(round((v - lo) / span * (width - 1)))))
        bins[idx] = "●" if bins[idx] == "·" else "◉"
    if highlight is not None:
        h_idx = min(width - 1, max(0, int(round((highlight - lo) / span * (width - 1)))))
        bins[h_idx] = "✕"
    line = "".join(bins)
    return f"{label}\n[{lo:g}] {line} [{hi:g}]"


def _render_4frame_ascii(
    *,
    mode: str,
    hyp: InternalHypothesis,
    sim_body: str,
    choice_verdicts: Sequence[Tuple[str, str, str]],
    verdict_line: str,
) -> List[str]:
    """인식(F1) → 시뮬레이션(F2) → 선지대조(F3) → 판정(F4) 4-프레임 애니메이션 스냅샷을 생성한다."""
    ents = ", ".join(hyp.focus_entities[:4]) or "(지문 전역)"
    arrows = " | ".join(f"{a}→{b}" for a, b in hyp.causal_arrows[:2]) or "구조 스캔 중"
    f1 = (
        f"[Frame 1/4 · PERCEIVE (선지 비공개)]\n"
        f"모드: {mode} | 목표: {'부정(거짓 찾기)' if hyp.is_negative_goal else '긍정(참/해 찾기)'}\n"
        f"초점 입자: {ents}\n"
        f"표 격자: {len(hyp.table_rows)}행 | 대조축(Z=4): {'ON' if hyp.has_contrast_plane else 'OFF'}"
    )
    f2 = (
        f"[Frame 2/4 · SIMULATE & ANALYZE (t=0→1→2)]\n"
        f"인과/연산 궤적: {arrows}\n"
        f"{sim_body[:220]}"
    )
    ch_lines = [f"  {mark} ({ck}) {note[:38]}" for ck, mark, note in choice_verdicts[:5]]
    f3 = "[Frame 3/4 · UNLOCK & VERIFY CHOICES]\n" + ("\n".join(ch_lines) if ch_lines else "  (선지 대기 / 자유 질의)")
    f4 = f"[Frame 4/4 · VERDICT (D139 0% 무오염)]\n{verdict_line}"
    return [f1, f2, f3, f4]


class AnimatedCoordinateSimulator:
    """4-프레임 애니메이션 좌표계 시뮬레이션 사고 엔진 (인식 → 시뮬레이션 → 선지 대조 → 판정)."""

    # ------------------------------------------------------------------
    # Frame 1 & Frame 2: 선택지 비공개 선(先)지각 + 좌표계 가설 수립!
    # ------------------------------------------------------------------
    def perceive_and_hypothesize(
        self,
        question_text: str,
        has_math_cue: bool = False,
    ) -> InternalHypothesis:
        """선택지를 전혀 보지 않고 지문·표·질문만으로 작업 모드와 순수 내부 가설을 구축한다."""
        parsed: StructuredExamParse = parse_structured_exam_text(question_text)
        stem = parsed.stem or clean_exam_latex(question_text)
        is_neg = bool(_NEG_STEM_RE.search(stem))
        tables = parsed.table_rows or parse_embedded_latex_tables(question_text)
        num_vals = _extract_all_table_numbers(tables) if tables else []

        # 작업 모드 3분류: TABLE_DATA vs COMPUTATION vs INFERENCE
        if tables and (len(num_vals) >= 4 or len(tables) >= 3):
            mode = "TABLE_DATA"
        elif has_math_cue:
            mode = "COMPUTATION"
        else:
            mode = "INFERENCE"

        # 순수 지문·질문 초점 입자 추출 (오답 선지 어휘 오염 0%!)
        stem_toks = tokenize_discourse(stem)
        pass_toks = tokenize_discourse(parsed.passage[:1200]) if parsed.passage else []
        # 질문 핵심어 + 지문 반복 핵심어 상위 6개
        freq: Dict[str, int] = {}
        for t in pass_toks:
            freq[t] = freq.get(t, 0) + 1
        top_pass = [k for k, _ in sorted(freq.items(), key=lambda kv: kv[1], reverse=True)[:5]]
        focus_ents: List[str] = []
        for t in list(parsed.quoted_terms) + stem_toks[:5] + top_pass:
            tl = str(t).strip()
            if len(tl) >= 2 and tl not in focus_ents:
                focus_ents.append(tl)
            if len(focus_ents) >= 8:
                break

        # 인과 화살표 및 대조/예외 평면(Z=4) 탐지
        arrows: List[Tuple[str, str]] = []
        for m in _CAUSAL_ARROW_RE.finditer(f"{parsed.passage[:900]} {stem}"):
            a, b = m.group(1).strip(), m.group(2).strip()[:18]
            if len(a) >= 2 and len(b) >= 2:
                arrows.append((a, b))
            if len(arrows) >= 3:
                break
        has_contrast = bool(_CONTRAST_RE.search(f"{parsed.passage[:1200]} {stem}"))
        headers = list(tables[0]) if tables else []

        summary = (
            f"[{mode}] 초점({', '.join(focus_ents[:4])}) · "
            f"{'부정형 반례 탐색' if is_neg else '긍정형 근거/해 탐색'}"
            + (f" · 표 {len(tables)}행({len(num_vals)}수치)" if tables else "")
        )
        return InternalHypothesis(
            task_mode=mode,
            is_negative_goal=is_neg,
            focus_entities=focus_ents,
            causal_arrows=arrows,
            has_contrast_plane=has_contrast,
            numeric_table_values=num_vals,
            table_headers=headers,
            table_rows=tables,
            summary_ko=summary,
        )

    # ------------------------------------------------------------------
    # Frame 2→3→4 실행: 애니메이션 시뮬레이션 & 표/이상치/통계 직접 해결!
    # ------------------------------------------------------------------
    def simulate_and_solve(
        self,
        question_text: str,
        choices: Optional[Sequence[Dict[str, Any]]] = None,
        has_math_cue: bool = False,
    ) -> CoordAnimationTrace:
        """4-프레임 애니메이션 좌표계 시뮬레이션을 실행하고, 좌표 시뮬레이션으로 직결 해결 가능한 문항은 즉시 판정한다."""
        hyp = self.perceive_and_hypothesize(question_text, has_math_cue=has_math_cue)
        q_clean = clean_exam_latex(question_text)
        ql = q_clean.lower()

        # 1) TABLE_DATA 1D 수직선 이상치 제거 통계 변화 시뮬레이터 (Mean vs Median vs Range 변화량 비교!)
        if hyp.numeric_table_values and len(hyp.numeric_table_values) >= 5 and choices:
            out_stat = self._simulate_outlier_stat_change(q_clean, ql, hyp, choices)
            if out_stat is not None:
                return out_stat

        # 2) TABLE_DATA 2D 표 직접 추세/최댓값/최솟값/차이/비율 수치 시뮬레이터
        if hyp.table_rows and len(hyp.table_rows) >= 2 and choices:
            out_tab = self._simulate_2d_table_lookup_or_compare(q_clean, ql, hyp, choices)
            if out_tab is not None:
                return out_tab

        # 3) 일반 INFERENCE / COMPUTATION 4-프레임 가설 스냅샷 (Q9-Branch 하위 추론기에 순수 가설 앵커 제공!)
        sim_body = (
            f"내부 가설: {hyp.summary_ko}\n"
            f"선택지 비공개 상태에서 지문 핵심 입자 {len(hyp.focus_entities)}개 배치 완료."
        )
        ch_preview = [(str(c.get("key", "")), "?", str(c.get("text", ""))[:36]) for c in (choices or [])[:5]]
        frames = _render_4frame_ascii(
            mode=hyp.task_mode,
            hyp=hyp,
            sim_body=sim_body,
            choice_verdicts=ch_preview,
            verdict_line=f"좌표 가설 수립 완료 → {hyp.task_mode} 전문 추론 가지로 위임",
        )
        return CoordAnimationTrace(
            task_mode=hyp.task_mode,
            hypothesis=hyp,
            frames_ascii=frames,
            solved_result=None,
        )

    # ------------------------------------------------------------------
    # 시뮬레이터 A: 1D 수직선 이상치 제거 통계 변화 (Δmean, Δmedian, Δrange)
    # ------------------------------------------------------------------
    def _simulate_outlier_stat_change(
        self,
        q_clean: str,
        ql: str,
        hyp: InternalHypothesis,
        choices: Sequence[Dict[str, Any]],
    ) -> Optional[CoordAnimationTrace]:
        if not ("mean" in ql and "median" in ql and ("range" in ql or "standard deviation" in ql)):
            return None
        if not any(k in ql for k in ("removed", "remove", "error", "outlier", "excluded", "제거", "제외")):
            return None

        vals = sorted(hyp.numeric_table_values)
        # 제거 대상 수치 추출 (예: "if the 24-inch", "outlier measurement of 24", 또는 최댓값/최솟값 이상치)
        target_val: Optional[float] = None
        for m in re.finditer(r"(?:outlier[^0-9]{0,20}|remove[ds]?\s+(?:the\s+)?|if\s+the\s+)(-?\d+(?:\.\d+)?)", ql):
            cand = float(m.group(1))
            if any(abs(v - cand) < 1e-6 for v in vals):
                target_val = cand
                break
        if target_val is None:
            # 평균에서 가장 멀리 떨어진 끝점 이상치 선택
            mu = statistics.mean(vals)
            target_val = vals[-1] if abs(vals[-1] - mu) >= abs(vals[0] - mu) else vals[0]

        reduced = list(vals)
        for idx, v in enumerate(reduced):
            if abs(v - target_val) < 1e-6:
                reduced.pop(idx)
                break
        if len(reduced) < 3:
            return None

        d_mean = abs(statistics.mean(vals) - statistics.mean(reduced))
        d_med = abs(statistics.median(vals) - statistics.median(reduced))
        d_rng = abs((max(vals) - min(vals)) - (max(reduced) - min(reduced)))

        asks_most = any(k in ql for k in ("change the most", "most affected", "greatest change", "가장 크게 변"))
        asks_least = any(k in ql for k in ("change the least", "least affected", "smallest change", "가장 적게 변"))
        if not (asks_most or asks_least):
            return None

        deltas = {"mean": d_mean, "median": d_med, "range": d_rng}
        ranked = sorted(deltas.items(), key=lambda kv: kv[1], reverse=asks_most)
        winner_stat = ranked[0][0]
        if abs(ranked[0][1] - ranked[1][1]) < 1e-4:
            return None

        stat_kw = {
            "mean": ("mean", "평균"),
            "median": ("median", "중앙값"),
            "range": ("range", "범위"),
        }
        hits: List[Tuple[str, str]] = []
        verdicts: List[Tuple[str, str, str]] = []
        for ch in choices:
            ck = str(ch.get("key", "")).strip().upper()
            ct = str(ch.get("text", "")).strip()
            ctl = ct.lower()
            is_win = any(w in ctl for w in stat_kw[winner_stat]) and not any(
                w in ctl for st_other, ws in stat_kw.items() if st_other != winner_stat for w in ws
            )
            if is_win:
                hits.append((ck, ct))
                verdicts.append((ck, "✓", f"{ct} (Δ={deltas[winner_stat]:.2f} 최대)"))
            else:
                verdicts.append((ck, "✗", ct))

        if len(hits) != 1:
            return None

        win_k, win_t = hits[0]
        nl_before = _render_1d_numberline_ascii(vals, highlight=target_val, label=f"t=0→1 이상치 {target_val:g} 제거:")
        sim_body = f"{nl_before}\nΔmean={d_mean:.2f} | Δmedian={d_med:.2f} | Δrange={d_rng:.2f} → {winner_stat.upper()}"
        frames = _render_4frame_ascii(
            mode="TABLE_DATA",
            hyp=hyp,
            sim_body=sim_body,
            choice_verdicts=verdicts,
            verdict_line=f"★ 정답 {win_k} ({win_t}) — 1D 수직선 이상치 제거 시뮬레이션 확정",
        )
        return CoordAnimationTrace(
            task_mode="TABLE_DATA",
            hypothesis=hyp,
            frames_ascii=frames,
            solved_result={
                "choice_key": win_k,
                "answer": win_t,
                "confidence": 0.97,
                "method_tag": "ANIM_COORD_TABLE_OUTLIER_SIM",
                "detail": f"1D 수직선 표 입자 이상치({target_val:g}) 제거 시뮬레이션: Δmean={d_mean:.2f}, Δmedian={d_med:.2f}, Δrange={d_rng:.2f} → {win_t}",
                "frames_ascii": frames,
            },
        )

    # ------------------------------------------------------------------
    # 시뮬레이터 B: 2D 표 행·열 수치 합계 / 최대·최소 / 과반 / 단일 값 조회
    # ------------------------------------------------------------------
    def _simulate_2d_table_lookup_or_compare(
        self,
        q_clean: str,
        ql: str,
        hyp: InternalHypothesis,
        choices: Sequence[Dict[str, Any]],
    ) -> Optional[CoordAnimationTrace]:
        """2D 표에서 명시적 행·열 수치 합/비율/최대·최소 비교 질문(예: SAT 표 단순 합계/최대 행)을 좌표 시뮬레이션한다."""
        rows = hyp.table_rows
        if len(rows) < 2:
            return None
        # 각 행을 (라벨, 수치 리스트)로 파싱
        labeled_rows: List[Tuple[str, List[float]]] = []
        for row in rows[1:]:
            if len(row) < 2:
                continue
            lbl = str(row[0]).strip()
            nums: List[float] = []
            for cell in row[1:]:
                c = str(cell or "").strip().replace(",", "").replace(r"\%", "").rstrip("%")
                if re.fullmatch(r"-?\d+(?:\.\d+)?", c):
                    nums.append(float(c))
            if lbl and nums:
                labeled_rows.append((lbl, nums))
        if len(labeled_rows) < 2:
            return None

        # 질문이 표의 특정 라벨들에 대해 "greatest / largest / highest / smallest / lowest / 가장 큰 / 가장 작은"을 직접 물을 때
        asks_max = any(k in ql for k in ("greatest", "largest", "highest", "maximum", "most", "가장 큰", "가장 높은", "가장 많은"))
        asks_min = any(k in ql for k in ("smallest", "lowest", "minimum", "fewest", "least", "가장 작은", "가장 낮은", "가장 적은"))
        if not (asks_max or asks_min):
            return None
        # 선택지들이 표의 행 라벨과 직접 1:1 매칭되는지 엄격 검증 (오탐 방지!)
        ch_row_map: List[Tuple[str, str, float]] = []
        header = [h.lower() for h in rows[0]]
        # 어떤 열을 비교하는지 실제 질문 핵심문(`stem`)과 열 헤더 대조 (다중 열일 때는 유일 우세 열이 있을 때만!)
        col_idx: Optional[int] = None
        if all(len(ns) == 1 for _, ns in labeled_rows):
            col_idx = 0
        else:
            parsed_q = parse_structured_exam_text(q_clean)
            stem_only = parsed_q.stem or q_clean[-260:]
            stem_toks = set(tokenize_discourse(stem_only))
            col_ovs = [len(set(tokenize_discourse(htxt)) & stem_toks) for htxt in header[1:]]
            if col_ovs:
                ranked_c = sorted(enumerate(col_ovs), key=lambda x: x[1], reverse=True)
                best_ci, best_ov = ranked_c[0]
                sec_ov = ranked_c[1][1] if len(ranked_c) >= 2 else 0
                if best_ov >= 1 and best_ov > sec_ov:
                    col_idx = best_ci
        if col_idx is None:
            return None

        for ch in choices:
            ck = str(ch.get("key", "")).strip().upper()
            ct = str(ch.get("text", "")).strip()
            ctl = ct.lower()
            matched_rows = [
                (lbl, ns[col_idx])
                for lbl, ns in labeled_rows
                if col_idx < len(ns) and (lbl.lower() == ctl or (len(lbl) >= 3 and lbl.lower() in ctl))
            ]
            if len(matched_rows) == 1:
                ch_row_map.append((ck, ct, matched_rows[0][1]))

        if len(ch_row_map) < max(3, len(choices) - 1):
            return None

        ch_row_map.sort(key=lambda x: x[2], reverse=asks_max)
        if abs(ch_row_map[0][2] - ch_row_map[1][2]) < 1e-6:
            return None

        win_k, win_t, win_v = ch_row_map[0]
        verdicts = [
            (ck, "✓" if ck == win_k else "✗", f"{ct} = {val:g}")
            for ck, ct, val in ch_row_map
        ]
        bar_lines = [f"  {ct[:14]:14s} | {'█' * max(1, int(round(12 * val / max(1e-6, max(x[2] for x in ch_row_map)))))} ({val:g})" for _, ct, val in ch_row_map]
        frames = _render_4frame_ascii(
            mode="TABLE_DATA",
            hyp=hyp,
            sim_body="\n".join(bar_lines),
            choice_verdicts=verdicts,
            verdict_line=f"★ 정답 {win_k} ({win_t} = {win_v:g}) — 2D 표 좌표 막대 시뮬레이션 확정",
        )
        return CoordAnimationTrace(
            task_mode="TABLE_DATA",
            hypothesis=hyp,
            frames_ascii=frames,
            solved_result={
                "choice_key": win_k,
                "answer": win_t,
                "confidence": 0.95,
                "method_tag": "ANIM_COORD_TABLE_COMPARE",
                "detail": f"2D 표 좌표 비교 시뮬레이션({'최대' if asks_max else '최소'}): {win_t}={win_v:g}",
                "frames_ascii": frames,
            },
        )

    # ------------------------------------------------------------------
    # Step 10A: 모든 입력(대화·학습·검역·감각·게임·시험) 통합 4-프레임 월드모델 패킷 생성기
    # ------------------------------------------------------------------
    def build_unified_world_model_4frames(
        self,
        input_text: str,
        *,
        mode_hint: str = "INFERENCE",
        ascii_sim_body: str = "",
        atoms: Optional[Sequence[Dict[str, Any]]] = None,
        formulas: Optional[Sequence[Dict[str, Any]]] = None,
        verify_lines: Optional[Sequence[str]] = None,
        verdict_line: str = "",
        source_tag: str = "",
        confidence: float = 0.0,
        existing_anim: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """채팅·교과서·검역·감각·시험·마리오1-1 등 모든 입력을 동일한 4-프레임 월드모델 애니메이션으로 직렬화한다."""
        labels = ["F1 지각", "F2 시뮬", "F3 검증", "F4 판정"]
        # Q9-Branch에서 이미 정밀 시뮬레이션(1D 수직선 이상치 / 2D 표 비교 등)이 4-프레임을 생성했다면 우선 보존!
        if isinstance(existing_anim, dict) and isinstance(existing_anim.get("frames_ascii"), list) and len(existing_anim["frames_ascii"]) >= 4:
            ex_frames = [str(x) for x in existing_anim["frames_ascii"][:4]]
            ex_hyp = existing_anim.get("hypothesis") or {}
            hyp_ko = str(
                existing_anim.get("summary_ko")
                or ex_hyp.get("summary_ko")
                or f"[{existing_anim.get('task_mode', mode_hint)}] 선택지 비공개 내부 가설 완료"
            )
            if verdict_line and verdict_line not in ex_frames[3]:
                ex_frames[3] = f"{ex_frames[3]}\n→ {verdict_line[:110]}"
            return {
                "track": str(existing_anim.get("task_mode") or mode_hint),
                "hypothesis_ko": hyp_ko,
                "frame_labels": labels,
                "frames_ascii": ex_frames,
                "verdict_ko": verdict_line or str(ex_frames[3]).splitlines()[-1][:110],
                "source_tag": source_tag or str(existing_anim.get("solved_method") or (existing_anim.get("solved_result") or {}).get("method_tag") or "ANIM_WORLD_MODEL"),
                "confidence": round(float(confidence), 3),
                "choice_free_first": True,
            }

        hyp = self.perceive_and_hypothesize(input_text, has_math_cue=(mode_hint == "COMPUTATION"))
        track = mode_hint if mode_hint in ("LEARN", "QUARANTINE", "SENSORY", "VISUAL_CARD", "GRAPH") else hyp.task_mode
        clean_preview = " ".join(str(input_text or "").split())[:130]

        atom_lines = [
            f"  • {a.get('subject', '?')} --[{a.get('relation', 'rel')}]--> {str(a.get('object_val', ''))[:32]}"
            for a in list(atoms or [])[:4]
        ]
        form_lines = [f"  ∑ {f.get('formula') or f.get('kind', '')}" for f in list(formulas or [])[:3]]

        f1 = (
            f"[Frame 1/4 · 지각 PERCEIVE (판정 전)]\n"
            f"트랙: {track} | 극성: {'부정(NOT)' if hyp.is_negative_goal else '긍정'}\n"
            f"입력: {clean_preview or '(빈 입력)'}\n"
            f"내부 가설: {hyp.summary_ko}\n"
            + ("\n".join(atom_lines[:2]) if atom_lines else "  (20×20×20 좌표계 입자 배치 준비)")
        )

        sim_core = str(ascii_sim_body or "").strip()
        if sim_core:
            sim_excerpt = "\n".join(sim_core.splitlines()[:11])
        elif form_lines or atom_lines:
            sim_excerpt = "\n".join(form_lines + atom_lines)
        else:
            sim_excerpt = f"  Self=[10,10,10] 기준 3D 좌표 투영\n  {hyp.summary_ko}"
        f2 = f"[Frame 2/4 · 좌표 시뮬레이션 SIMULATE (t=0→1→2)]\n{sim_excerpt}"

        v_lines = [f"  {ln}" for ln in list(verify_lines or [])[:5]]
        if not v_lines:
            v_lines = [
                f"  • 경로/전략: {source_tag or 'COORDINATE_WORLD_MODEL'}",
                f"  • 신뢰도: {confidence:.2f} | D139 격리 검증",
            ]
        f3 = "[Frame 3/4 · 기억·공리·선지 대조 VERIFY]\n" + "\n".join(v_lines)

        final_v = verdict_line or "좌표계 월드모델 시뮬레이션 완료"
        f4 = (
            f"[Frame 4/4 · 최종 판정 VERDICT]\n"
            f"★ {final_v[:140]}\n"
            f"전략: {source_tag or track} | 신뢰도: {confidence:.2f}"
        )
        return {
            "track": track,
            "hypothesis_ko": hyp.summary_ko,
            "frame_labels": labels,
            "frames_ascii": [f1, f2, f3, f4],
            "verdict_ko": final_v[:140],
            "source_tag": source_tag or track,
            "confidence": round(float(confidence), 3),
            "choice_free_first": True,
        }
