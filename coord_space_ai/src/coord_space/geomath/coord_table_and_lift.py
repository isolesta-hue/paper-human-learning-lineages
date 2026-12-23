r"""Step 5.7+: 과거 다미 3판 핵심 원리 계승 좌표계 확장 연산자 (`coord_table_and_lift.py`, `0% eval()` · `0% sympy`).

과거 다미 3판 연구 아카이브(`DAMI_IDEAS.md`)에서 검증된 4대 보편 원리를 다미 4판 순수 좌표계(`ContinuousGoBoard` +
`InfiniteStaffParticle`) 위의 범용 연산자로 정식 계승한다:
  1. `D152` (행·열 직교 분리 2D 표 좌표계): LaTeX `\begin{tabular}`를 행·열 좌표 행렬로 펼쳐
     1D 점군 통계(평균·중앙값·범위·이상치 영향), 2D 교차표 조건부 확률/비율, `(x, y)` 함수 적합을 직접 관측한다.
  2. `D176` / `D178` (세타 리프트 · 물리/단위 옮김): 단위 환산 사슬 그래프 BFS(`InfiniteStaffParticle` 차원 비),
     초기값+변화율 선형 모델(`y = b ± m*t`), 백분율·비율·표본 확대 리프트를 좌표 바둑판으로 옮겨 푼다.
  3. `D189` (파인만의 특수값 프로브): 다항식 항등식(복수 좌표점·유한차분 프로브), 나머지 정리(제수 영점 대입),
     이산 점화식/등비수열 자율 틱 롤아웃, 이차 매개변수 극값·사잇값 정리(IVT) 정수근 개수 탐색.
  4. `D195` (아르키메데스의 모자 상자 · 단면/부피 보존): 원뿔·원기둥·구·원·삼각형 내각 등 기하 불변식을
     `ContinuousGoBoard` 1D 현미경 줌으로 풀어 반지름·높이·넓이·각도를 도출한다.
"""

from __future__ import annotations

import math
import re
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .geo_particles_and_board import (
    ContinuousGoBoard,
    GeoBoardSnapshot,
    GeoExprNode,
    InfiniteStaffParticle,
    geo_area_scale,
    normalize_math_text,
    parse_geo_expr,
    render_ascii_coord_plot,
)


def normalize_korean_flat_powers(expr: str) -> str:
    """한국어 기출 평문 다항식(`2x2+ax+4`, `x3-5x+1`, `x4+x3+x2+k`, `x2+y2=18`)을 표준 거듭제곱(`x^2`)으로 복원한다."""
    s = str(expr or "")
    # `x1`, `x2`가 비교문 `x1 < x2` / `f(x1)` 속에 쓰인 첨자인 경우는 건드리지 않음!
    if re.search(r"[xy]1\s*[<≤>≥]|[fgh]\s*\(\s*[xy]1\s*\)", s):
        return s
    # 변수 x, y, z 또는 닫는 괄호 `)` 직후의 정수를 거듭제곱으로 변환 (`x2` -> `x^2`, `(z-2)2` -> `(z-2)^2`)
    s = re.sub(r"(?<![A-Za-z])([xyz\)])(\d+)", r"\1^\2", s)
    return s


def _fmt_clean(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.6g}"


def _parse_choice_num(choice_text: str) -> Optional[float]:
    """선지 숫자(과학 표기 `1.3×10-14`, 분수 `\frac{79}{164}`, 쉼표 `20,000`, `%`, 단위 포함)를 실수로 파싱."""
    s = str(choice_text or "").strip()
    if not s:
        return None
    # 과학 표기 우선 (`1.3×10-14`, `2.36x10^-14`)
    s_sci = s.replace("$", "").replace("×", "x").replace("−", "-").replace("–", "-").replace(",", "").strip()
    m_sci = re.match(
        r"^(-?\d+(?:\.\d+)?)\s*[x\*]\s*10\s*\^?\s*\{?\s*([+\-]?\d+)\s*\}?\s*(?:[A-Za-z%/°℃]*)$",
        s_sci,
        flags=re.I,
    )
    if m_sci:
        return float(m_sci.group(1)) * math.pow(10.0, int(m_sci.group(2)))

    s_clean = normalize_math_text(s)
    s_clean = re.sub(r"^[A-Za-z]\s*=\s*", "", s_clean).strip()
    s_clean = re.sub(
        r"\s*(?:degrees|°|meters?|cm|km|seconds?|sec|hours?|minutes?|dollars?|percent|%|mol/L|mol|mL|L|g|kg|M|m|개|명|원|점|도|℃|°C)\s*$",
        "",
        s_clean,
        flags=re.I,
    )
    s_clean = s_clean.strip(" .$")
    if not s_clean or re.search(r"[가-힣]", s_clean):
        return None
    try:
        node = parse_geo_expr(s_clean)
        if node.variables() - {"pi", "e"}:
            return None
        val = node.eval_real({})
        if val is not None and math.isfinite(val):
            return val
    except Exception:
        return None
    return None


def _match_choice_real(
    val: float,
    choices: Optional[Sequence[Dict[str, Any]]],
    tol: float = 1e-5,
) -> Optional[str]:
    if not choices:
        return None
    hits: List[str] = []
    for ch in choices:
        ck = str(ch.get("key") or "").strip().upper()
        cv = _parse_choice_num(str(ch.get("text") or ""))
        if cv is None:
            continue
        scale = max(1e-30, abs(val), abs(cv)) if abs(val) < 1e-4 else max(1.0, abs(val), abs(cv))
        if abs(val - cv) / scale < tol:
            hits.append(ck)
    return hits[0] if len(hits) == 1 else None


# ==============================================================================
# 연산자 1 (`D152`): 행·열 직교 분리 2D 표 좌표계 (`CoordTableBoard`)
# ==============================================================================


class CoordTableBoard:
    """`D152` 행·열 직교 서랍 원리를 구현한 LaTeX `\begin{tabular}` 2D 좌표계 분석기."""

    @staticmethod
    def parse_latex_tabular(text: str) -> Optional[List[List[str]]]:
        m = re.search(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", text, flags=re.S)
        if not m:
            return None
        body = m.group(1)
        body = re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}\{([^}]*)\}", r"\1", body)
        body = re.sub(r"\\hline|\\cline\{[^}]*\}", "", body)
        rows: List[List[str]] = []
        for raw_row in re.split(r"\\\\", body):
            rr = raw_row.strip()
            if not rr:
                continue
            cells = [re.sub(r"\s+", " ", c.replace("$", "").replace(r"\%", "%").strip()) for c in rr.split("&")]
            if any(cells):
                rows.append(cells)
        return rows if len(rows) >= 2 else None

    @staticmethod
    def _extract_cell_number(cell: str) -> Optional[float]:
        s = cell.replace(",", "").replace("%", "").strip()
        if not s:
            return None
        try:
            return float(s)
        except Exception:
            return _parse_choice_num(cell)

    @classmethod
    def solve_table_question(
        cls,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, GeoBoardSnapshot]]:
        rows = cls.parse_latex_tabular(q)
        if not rows:
            return None
        low = q.lower()
        # 표 이후의 본문 질문만 분리
        after_tab = re.split(r"\\end\{tabular\}(?:\s*\\end\{center\})?", q, maxsplit=1)[-1].strip()
        after_low = after_tab.lower()

        # ------------------------------------------------------------------
        # A) 1D 점군 표 + 이상치 제거 시 Mean / Median / Range 변화량 비교!
        # ------------------------------------------------------------------
        if choices and all(
            any(k in str(c.get("text", "")).lower() for k in ("mean", "median", "range", "same"))
            for c in choices
        ):
            all_nums: List[float] = []
            for r in rows:
                if len(r) == 1:
                    continue  # 제목 행 스킵
                for cell in r:
                    v = cls._extract_cell_number(cell)
                    if v is not None:
                        all_nums.append(v)
            if len(all_nums) >= 5:
                nums_sorted = sorted(all_nums)
                # 제거/변경되는 값 추출 (예: "error" / "removed" -> 최댓값 또는 명시된 숫자)
                m_rem = re.search(r"(\d+(?:\.\d+)?)\s*(?:inches|inch|cm|m|is\s+an\s+error|is\s+removed|was\s+removed|removed)", after_low)
                rem_val = float(m_rem.group(1)) if m_rem else nums_sorted[-1]
                after_nums = list(nums_sorted)
                if rem_val in after_nums:
                    after_nums.remove(rem_val)
                else:
                    after_nums.pop()

                def _stats(arr: List[float]) -> Tuple[float, float, float]:
                    a = sorted(arr)
                    n = len(a)
                    mn = sum(a) / n
                    med = a[n // 2] if n % 2 == 1 else 0.5 * (a[n // 2 - 1] + a[n // 2])
                    rng = a[-1] - a[0]
                    return mn, med, rng

                m0, med0, r0 = _stats(nums_sorted)
                m1, med1, r1 = _stats(after_nums)
                deltas = {
                    "mean": abs(m1 - m0),
                    "median": abs(med1 - med0),
                    "range": abs(r1 - r0),
                }
                want_most = any(k in after_low for k in ("change the most", "greatest change", "most affected", "largest change"))
                want_least = any(k in after_low for k in ("change the least", "least affected", "smallest change"))
                if want_most or want_least:
                    best_stat = (max if want_most else min)(deltas.items(), key=lambda kv: kv[1])[0]
                    for ch in choices:
                        ck = str(ch.get("key") or "").strip().upper()
                        ct = str(ch.get("text") or "").strip()
                        if best_stat in ct.lower():
                            snap = GeoBoardSnapshot(
                                mode="D152_TABLE_STATS",
                                title="D152 1D 점군 통계 좌표 변화량",
                                summary_ko=f"원본({len(nums_sorted)}점) vs 제거 후({len(after_nums)}점): ΔMean={deltas['mean']:.3g}, ΔMedian={deltas['median']:.3g}, ΔRange={deltas['range']:.3g} -> {best_stat}",
                            )
                            return ct, ck, 0.96, "GEO_D152_TABLE_STATS", snap.summary_ko, snap

        # ------------------------------------------------------------------
        # B) 2D 교차표(행×열) 조건부 확률 / 비율 (`D152` 행·열 직교 슬라이싱!)
        # ------------------------------------------------------------------
        if choices and any(k in after_low for k in ("probability", "fraction", "percent", "selected at random", "chosen at random")):
            res_prob = cls._solve_2way_table_probability(rows, after_tab, choices)
            if res_prob is not None:
                return res_prob

        # ------------------------------------------------------------------
        # C) 2열/2행 `(x, y)` 표 -> 선지 함수 `f(x)` 적합 또는 `f(k)` 평가
        # ------------------------------------------------------------------
        xy_pairs = cls._extract_xy_pairs_from_table(rows)
        if xy_pairs and len(xy_pairs) >= 2:
            # 선지가 `f(x) = ...` 또는 `y = ...` 형태인지 확인
            if choices:
                matched: List[Tuple[str, str]] = []
                for ch in choices:
                    ck = str(ch.get("key") or "").strip().upper()
                    ct = str(ch.get("text") or "").strip()
                    m_rhs = re.match(r"^(?:[fghy]\s*\(\s*([a-zA-Z])\s*\)|([a-zA-Z]))\s*=\s*(.+)$", normalize_math_text(ct))
                    if not m_rhs:
                        continue
                    vname = m_rhs.group(1) or "x"
                    rhs_str = m_rhs.group(3).strip()
                    try:
                        node = parse_geo_expr(rhs_str)
                    except Exception:
                        continue
                    vs = node.variables() - {"i", "pi", "e"}
                    if len(vs) != 1:
                        continue
                    var = next(iter(vs))
                    ok_all = True
                    for xv, yv in xy_pairs:
                        pv = node.eval_real({var: xv})
                        if pv is None or abs(pv - yv) > 1e-3 * max(1.0, abs(yv)):
                            ok_all = False
                            break
                    if ok_all:
                        matched.append((ck, ct))
                if len(matched) == 1:
                    ck, ct = matched[0]
                    plot = render_ascii_coord_plot([("표 점군", xy_pairs)], highlights=[(xy_pairs[0][0], xy_pairs[0][1], "P0")], title="D152 표 (x,y) 함수 적합")
                    snap = GeoBoardSnapshot("D152_TABLE_FIT", "D152 표 좌표 (x,y) 함수 적합", f"{len(xy_pairs)}개 표 좌표 모두 {ct} 위 일치", curves=[("table", xy_pairs)], ascii_plot=plot)
                    return ct, ck, 0.96, "GEO_D152_TABLE_FUNC_FIT", snap.summary_ko, snap

            # 선형 표의 경우 기울기 또는 특정 x=k 외삽
            slopes = [
                (xy_pairs[i + 1][1] - xy_pairs[i][1]) / (xy_pairs[i + 1][0] - xy_pairs[i][0])
                for i in range(len(xy_pairs) - 1)
                if abs(xy_pairs[i + 1][0] - xy_pairs[i][0]) > 1e-9
            ]
            if slopes and all(abs(s - slopes[0]) < 1e-4 for s in slopes):
                m_sl = slopes[0]
                b_int = xy_pairs[0][1] - m_sl * xy_pairs[0][0]
                if any(k in after_low for k in ("slope", "rate of change", "기울기")):
                    ck = _match_choice_real(m_sl, choices)
                    if choices is None or ck is not None:
                        snap = GeoBoardSnapshot("D152_TABLE_FIT", "D152 선형 표 기울기", f"기울기 m = {m_sl:g}")
                        return _fmt_clean(m_sl), ck, 0.95, "GEO_D152_TABLE_SLOPE", snap.summary_ko, snap
                m_fk = re.search(r"[fgh]\s*\(\s*(-?\d+(?:\.\d+)?)\s*\)", after_tab)
                if m_fk:
                    xk = float(m_fk.group(1))
                    yk = m_sl * xk + b_int
                    ck = _match_choice_real(yk, choices)
                    if choices is None or ck is not None:
                        snap = GeoBoardSnapshot("D152_TABLE_FIT", "D152 선형 표 외삽", f"y = {m_sl:g}x + {b_int:g} -> f({xk:g}) = {yk:g}")
                        return _fmt_clean(yk), ck, 0.95, "GEO_D152_TABLE_EVAL", snap.summary_ko, snap

        return None

    @classmethod
    def _extract_xy_pairs_from_table(cls, rows: List[List[str]]) -> List[Tuple[float, float]]:
        # Case 1: 세로 2열 표 (헤더 1행 + 숫자 2열 행들)
        if len(rows) >= 3 and len(rows[0]) == 2 and cls._extract_cell_number(rows[0][0]) is None:
            pairs: List[Tuple[float, float]] = []
            for r in rows[1:]:
                if len(r) != 2:
                    continue
                x = cls._extract_cell_number(r[0])
                y = cls._extract_cell_number(r[1])
                if x is not None and y is not None:
                    pairs.append((x, y))
            if len(pairs) >= 2:
                return pairs
        # Case 2: 가로 2행 표 (`x | 1 | 2 | 3`, `f(x) | 5 | 7 | 9`)
        if len(rows) == 2 and len(rows[0]) >= 3 and len(rows[0]) == len(rows[1]):
            if cls._extract_cell_number(rows[0][0]) is None and cls._extract_cell_number(rows[1][0]) is None:
                pairs = []
                for c in range(1, len(rows[0])):
                    x = cls._extract_cell_number(rows[0][c])
                    y = cls._extract_cell_number(rows[1][c])
                    if x is not None and y is not None:
                        pairs.append((x, y))
                if len(pairs) >= 2:
                    return pairs
        return []

    @classmethod
    def _solve_2way_table_probability(
        cls,
        rows: List[List[str]],
        after_tab: str,
        choices: Sequence[Dict[str, Any]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, GeoBoardSnapshot]]:
        """`D152` 행·열 직교 슬라이싱 기반 조건부 확률(`P(A | B) = cell / slice_sum`) 계산."""
        if len(rows) < 3 or len(rows[0]) < 2:
            return None
        headers = [h.strip() for h in rows[0]]
        n_cols = len(headers)

        # Case 1: 2열 백분율/빈도 분포표 (예: Answer | Percent -> Never 31.3%, Rarely 24.3%, Often 13.5%, Always 30.9%)
        if n_cols == 2:
            items: List[Tuple[str, float]] = []
            for r in rows[1:]:
                if len(r) != 2:
                    continue
                v = cls._extract_cell_number(r[1])
                if v is not None and "total" not in r[0].lower():
                    items.append((r[0].strip(), v))
            if len(items) >= 3:
                total_v = sum(v for _, v in items)
                if total_v <= 0:
                    return None
                low_q = after_tab.lower()
                # 조건부 분모 필터 ("did not answer 'Never'" / "not 'Never'")
                denom_items = list(items)
                m_not = re.search(r"did\s+not\s+(?:answer|respond|choose|select)\s+[\"']?([A-Za-z0-9 ]+?)[\"']?(?:[,.?]|$)", low_q)
                if m_not:
                    excl = m_not.group(1).strip()
                    filt = [(k, v) for k, v in items if excl not in k.lower()]
                    if filt and len(filt) < len(items):
                        denom_items = filt
                # 분자 타깃 행 ("answered 'Often' or 'Always'", "probability ... is 'Often'")
                num_items: List[Tuple[str, float]] = []
                # 'what is the probability ...' 뒷부분만 분자 대상으로 탐색!
                q_tail = re.split(r"what\s+is\s+the\s+probability|probability\s+that", low_q, maxsplit=1)[-1]
                for k, v in denom_items:
                    if re.search(rf"\b{re.escape(k.lower())}\b", q_tail):
                        num_items.append((k, v))
                if num_items and len(num_items) < len(denom_items):
                    prob = sum(v for _, v in num_items) / sum(v for _, v in denom_items)
                    ck = _match_choice_real(prob, choices, tol=0.025)
                    if ck is not None:
                        snap = GeoBoardSnapshot(
                            mode="D152_TABLE_PROB",
                            title="D152 표 서랍 조건부 확률",
                            summary_ko=f"분자({[k for k,_ in num_items]}={sum(v for _,v in num_items):g}) ÷ 분모({sum(v for _,v in denom_items):g}) = {prob:.4f}",
                        )
                        return f"{prob:.4g}", ck, 0.94, "GEO_D152_TABLE_PROB", snap.summary_ko, snap
            return None

        # Case 2: 다열 2D 교차표 (행 라벨 × 열 라벨)
        col_labels = [h.strip() for h in headers[1:]]
        grid: Dict[str, Dict[str, float]] = {}
        row_labels: List[str] = []
        for r in rows[1:]:
            if len(r) < n_cols:
                continue
            rl = r[0].strip()
            row_labels.append(rl)
            grid[rl] = {}
            for ci, cl in enumerate(col_labels):
                v = cls._extract_cell_number(r[ci + 1])
                if v is not None:
                    grid[rl][cl] = v

        data_rows = [rl for rl in row_labels if "total" not in rl.lower()]
        data_cols = [cl for cl in col_labels if "total" not in cl.lower()]
        if not data_rows or not data_cols:
            return None

        low_q = after_tab.lower()
        # 분모 조건(앞절: "If a person is chosen at random from ...") vs 분자 사건(뒷절: "what is the probability that ...")
        parts = re.split(r"what\s+is\s+the\s+probability|probability\s+that", low_q, maxsplit=1)
        cond_text = parts[0] if len(parts) == 2 else ""
        ev_text = parts[1] if len(parts) == 2 else low_q

        def _match_cols(txt: str) -> List[str]:
            # "at least 1" / "1 or more" -> non-zero numeric columns (excluding "None" / "0")
            if re.search(r"at\s+least\s+1|1\s+or\s+more", txt):
                return [c for c in data_cols if not re.search(r"\bnone\b|^0$", c.lower())]
            matched = [c for c in data_cols if c.lower() in txt]
            return matched

        def _match_rows(txt: str) -> List[str]:
            return [r for r in data_rows if r.lower() in txt]

        cond_rows = _match_rows(cond_text)
        cond_cols = _match_cols(cond_text)
        ev_rows = _match_rows(ev_text)
        ev_cols = _match_cols(ev_text)

        denom_rows = cond_rows if cond_rows else data_rows
        denom_cols = cond_cols if cond_cols else data_cols
        num_rows = [r for r in denom_rows if r in ev_rows] if ev_rows else denom_rows
        num_cols = [c for c in denom_cols if c in ev_cols] if ev_cols else denom_cols

        if (len(num_rows) == len(denom_rows) and len(num_cols) == len(denom_cols)) or not num_rows or not num_cols:
            return None

        denom_sum = sum(grid[r].get(c, 0.0) for r in denom_rows for c in denom_cols)
        num_sum = sum(grid[r].get(c, 0.0) for r in num_rows for c in num_cols)
        if denom_sum <= 0 or num_sum <= 0:
            return None

        prob = num_sum / denom_sum
        ck = _match_choice_real(prob, choices, tol=1e-3)
        if ck is not None:
            snap = GeoBoardSnapshot(
                mode="D152_TABLE_PROB",
                title="D152 2D 교차표 직교 슬라이스 확률",
                summary_ko=f"교집합({num_rows}×{num_cols}={num_sum:g}) ÷ 조건 슬라이스({denom_rows}×{denom_cols}={denom_sum:g}) = {num_sum:g}/{denom_sum:g}",
            )
            return f"{int(round(num_sum))}/{int(round(denom_sum))}", ck, 0.96, "GEO_D152_TABLE_PROB", snap.summary_ko, snap
        return None


# ==============================================================================
# 연산자 2 (`D176` / `D178`): 세타 리프트(단위 환산 사슬 · 선형 문장제 · 백분율 리프트)
# ==============================================================================


class ThetaLiftWordSolver:
    """`D176` 세타 리프트(어려운 말 -> 좌표/차원 공간 -> 풀고 되돌림) 기반 일반 문장제 연산자."""

    @staticmethod
    def solve_unit_conversion_chain(
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, GeoBoardSnapshot]]:
        """명시된 단위 환산표(`1 decagram = 10 grams`, `1,000 milligrams = 1 gram`)를 차원 그래프로 연결해 환산한다."""
        norm_q = re.sub(r"\\text\s*\{([^}]*)\}", r" \1 ", q)
        norm_q = norm_q.replace("&", " ").replace("$", " ")
        # 환산 간선 추출: `N1 unit1 = N2 unit2`
        edges: Dict[str, List[Tuple[str, float]]] = {}
        for m in re.finditer(
            r"(\d[\d,]*(?:\.\d+)?)\s+([A-Za-z]{3,16})\s*=\s*(\d[\d,]*(?:\.\d+)?)\s+([A-Za-z]{3,16})",
            norm_q,
        ):
            n1 = float(m.group(1).replace(",", ""))
            u1 = m.group(2).lower().rstrip("s")
            n2 = float(m.group(3).replace(",", ""))
            u2 = m.group(4).lower().rstrip("s")
            if n1 <= 0 or n2 <= 0 or u1 == u2:
                continue
            # 1 u1 = (n2 / n1) u2
            edges.setdefault(u1, []).append((u2, n2 / n1))
            edges.setdefault(u2, []).append((u1, n1 / n2))
        if len(edges) < 2:
            return None

        # 환산표 이후의 본문에서 (주어진 수량, 단위)와 (목표 1단위 크기, 단위) 추출
        after = re.split(r"\\end\{aligned\}|\$\$", q)[-1]
        after_low = after.lower()
        found_qty: List[Tuple[int, float, str]] = []
        for u in sorted(edges.keys(), key=len, reverse=True):
            for m in re.finditer(rf"(\d[\d,]*(?:\.\d+)?)\s*-?\s*{re.escape(u)}s?(?![a-z])", after_low):
                found_qty.append((m.start(), float(m.group(1).replace(",", "")), u))
        found_qty.sort(key=lambda t: t[0])
        # "how many <size>-<dst_u>" 가 명시되면 그것을 목표 단위로, 다른 단위를 원천 수량으로 지정!
        m_how = re.search(r"how\s+many\s+(\d[\d,]*(?:\.\d+)?)\s*-?\s*([a-z]{3,16})", after_low)
        src_val = dst_unit_size = 0.0
        src_u = dst_u = ""
        if m_how:
            du = m_how.group(2).lower().rstrip("s")
            if du in edges:
                dst_unit_size, dst_u = float(m_how.group(1).replace(",", "")), du
                src_cand = next(((v, u) for _, v, u in found_qty if u != dst_u), None)
                if src_cand:
                    src_val, src_u = src_cand
        if not src_u or not dst_u:
            uniq_u: List[Tuple[float, str]] = []
            seen_u: set[str] = set()
            for _, v, u in found_qty:
                if u not in seen_u:
                    seen_u.add(u)
                    uniq_u.append((v, u))
            if len(uniq_u) < 2:
                return None
            src_val, src_u = uniq_u[0]
            dst_unit_size, dst_u = uniq_u[1]
        if src_u == dst_u:
            return None

        # BFS로 `src_u -> dst_u` 차원 변환 배율 계산 (`InfiniteStaffParticle` 연쇄 곱!)
        dq = deque([(src_u, InfiniteStaffParticle.from_coord(1.0))])
        visited = {src_u}
        ratio_particle: Optional[InfiniteStaffParticle] = None
        while dq:
            cur_u, cur_p = dq.popleft()
            if cur_u == dst_u:
                ratio_particle = cur_p
                break
            for nxt_u, fac in edges.get(cur_u, []):
                if nxt_u not in visited:
                    visited.add(nxt_u)
                    dq.append((nxt_u, geo_area_scale(cur_p, InfiniteStaffParticle.from_coord(fac))))
        if ratio_particle is None or dst_unit_size <= 0:
            return None

        total_dst = geo_area_scale(InfiniteStaffParticle.from_coord(src_val), ratio_particle)
        count_p = geo_area_scale(total_dst, InfiniteStaffParticle.from_coord(dst_unit_size), divide=True)
        val = count_p.real
        ck = _match_choice_real(val, choices, tol=1e-3)
        if choices is None or ck is not None:
            snap = GeoBoardSnapshot(
                mode="D176_UNIT_LIFT",
                title="D176 세타 리프트 차원 단위 환산",
                summary_ko=f"{src_val:g} {src_u} -> {total_dst.real:g} {dst_u} ÷ {dst_unit_size:g} {dst_u} = {val:g}",
            )
            return _fmt_clean(val), ck, 0.96, "GEO_D176_UNIT_CHAIN", snap.summary_ko, snap
        return None

    @staticmethod
    def solve_linear_word_model(
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, GeoBoardSnapshot]]:
        """초기값 + 단위당 변화율 문장제(`initially 40 ... gain at a rate of 21 per second`)를 선지 함수와 기하 대조."""
        if not choices:
            return None
        low = q.lower()
        # 선지 중 최소 2개가 `y = ...` / `f(t) = ...` 일차함수 꼴인지 확인
        func_choices: List[Tuple[str, str, GeoExprNode, str]] = []
        for ch in choices:
            ck = str(ch.get("key") or "").strip().upper()
            ct = str(ch.get("text") or "").strip()
            m_f = re.match(r"^(?:[A-Za-z]\s*\(\s*([a-zA-Z])\s*\)|[A-Za-z])\s*=\s*(.+)$", normalize_math_text(ct))
            if not m_f:
                continue
            try:
                nd = parse_geo_expr(m_f.group(2).strip())
                vs = nd.variables() - {"i", "pi", "e"}
                if len(vs) == 1:
                    func_choices.append((ck, ct, nd, next(iter(vs))))
            except Exception:
                continue
        if len(func_choices) < 2:
            return None

        m_init = re.search(
            r"(?:initially|starts?\s+(?:at|with)|begins?\s+(?:at|with)|base\s+(?:fee|cost|price|salary)|flat\s+fee|initial\s+\w+\s+of)\D{0,25}(\d[\d,]*(?:\.\d+)?)",
            low,
        )
        m_rate = re.search(
            r"(?:rate\s+of|gains?|increases?\s+by|decreases?\s+by|drops?\s+by|loses?|adds?|charges?|costs?)\D{0,15}(\d[\d,]*(?:\.\d+)?)\s*(?:[A-Za-z$]+)?\s*(?:per|each|every)\b",
            low,
        )
        if not (m_init and m_rate):
            return None
        b_val = float(m_init.group(1).replace(",", ""))
        m_mag = float(m_rate.group(1).replace(",", ""))
        is_neg = any(k in low for k in ("decreas", "drops", "loses", "descend", "reduces", "falls", "declines"))
        m_val = -m_mag if is_neg else m_mag

        matched: List[Tuple[str, str]] = []
        for ck, ct, nd, var in func_choices:
            y0 = nd.eval_real({var: 0.0})
            y1 = nd.eval_real({var: 1.0})
            y2 = nd.eval_real({var: 2.0})
            if y0 is None or y1 is None or y2 is None:
                continue
            if abs(y0 - b_val) < 1e-4 and abs((y1 - y0) - m_val) < 1e-4 and abs((y2 - y1) - m_val) < 1e-4:
                matched.append((ck, ct))
        if len(matched) == 1:
            ck, ct = matched[0]
            snap = GeoBoardSnapshot(
                mode="D178_LINEAR_MODEL",
                title="D178 초기값·변화율 선형 좌표 모델",
                summary_ko=f"f(0)={b_val:g}, 단위 변화율={m_val:+g} -> 선지 {ck}({ct}) 유일 일치",
            )
            return ct, ck, 0.95, "GEO_D178_LINEAR_WORD_MODEL", snap.summary_ko, snap
        return None

    @staticmethod
    def solve_percent_equal_lift(
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, GeoBoardSnapshot]]:
        """두 대상의 증감률(`+p1%`, `-p2%`) 후 동일해진 시점에서 역산하는 백분율 세타 리프트."""
        low = q.lower()
        if not ("equal" in low and ("increased by" in low or "decreased by" in low)):
            return None
        changes: List[float] = []
        for m in re.finditer(r"(increased|decreased)\s+by\s+\$?(\d+(?:\.\d+)?)\s*\\?%", low):
            pct = float(m.group(2)) / 100.0
            changes.append(1.0 + pct if m.group(1) == "increased" else 1.0 - pct)
        if len(changes) != 2 or changes[1] <= 0:
            return None
        # 알려진 초기값 추출 (연도 4자리 1900~2099는 제외!)
        m_known = re.search(r"was\s+\$?(\d[\d,]*(?:\.\d+)?)", low)
        if not m_known:
            return None
        v0 = float(m_known.group(1).replace(",", ""))
        if 1900 <= v0 <= 2099:
            return None
        # v0 * c1 = y0 * c2  =>  y0 = v0 * c1 / c2
        ans = v0 * changes[0] / changes[1]
        ck = _match_choice_real(ans, choices, tol=1e-3)
        if choices is None or ck is not None:
            snap = GeoBoardSnapshot(
                mode="D176_PERCENT_LIFT",
                title="D176 백분율 스케일 보존 리프트",
                summary_ko=f"{v0:g} × {changes[0]:g} ÷ {changes[1]:g} = {ans:g}",
            )
            return _fmt_clean(ans), ck, 0.95, "GEO_D176_PERCENT_LIFT", snap.summary_ko, snap
        return None


# ==============================================================================
# 연산자 3 (`D189`): 파인만의 특수값 프로브 (다항식 항등식 · 나머지 정리 · 수열 롤아웃)
# ==============================================================================


class FeynmanSpecialProbeSolver:
    """`D189` 파인만의 방법(쉬운 끝/특수값 대입) + `ContinuousGoBoard` 결합 연산자."""

    def __init__(self, board: ContinuousGoBoard) -> None:
        self.board = board

    def solve_polynomial_identity(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, GeoBoardSnapshot]]:
        """다항식 항등식(`for all values of x` / `x에 대한 항등식`)을 특수점 좌표 프로브로 해결한다."""
        low = q.lower()
        if not any(k in low for k in ("for all values of", "for all x", "항등식")):
            return None

        # Case A: (ax+p)(bx+q) = A x^2 + c x + B with a + b = S
        m_prod = re.search(
            r"\(\s*([a-zA-Z])\s*x\s*([+\-])\s*(\d+)\s*\)\s*\(\s*([a-zA-Z])\s*x\s*([+\-])\s*(\d+)\s*\)\s*=\s*(\d+)\s*x\^?[\{\(]?2[\}\)]?\s*\+\s*([a-zA-Z])\s*x\s*([+\-])\s*(\d+)",
            normalize_math_text(q).replace(" ", ""),
        )
        if m_prod:
            va, sa, pa = m_prod.group(1), (1.0 if m_prod.group(2) == "+" else -1.0), float(m_prod.group(3))
            vb, sb, pb = m_prod.group(4), (1.0 if m_prod.group(5) == "+" else -1.0), float(m_prod.group(6))
            A_coef = float(m_prod.group(7))
            p_signed, q_signed = sa * pa, sb * pb
            m_sum = re.search(rf"{re.escape(va)}\s*\+\s*{re.escape(vb)}\s*=\s*(-?\d+(?:\.\d+)?)", normalize_math_text(q))
            if m_sum:
                S_val = float(m_sum.group(1))
                # 2D 사분트리 교점 줌: va * vb = A_coef, va + vb = S_val
                sols, snap = self.board.solve_2d_system_zoom(
                    parse_geo_expr(f"{va}*{vb}"), parse_geo_expr(str(A_coef)),
                    parse_geo_expr(f"{va}+{vb}"), parse_geo_expr(str(S_val)),
                    v1=va, v2=vb,
                )
                if sols:
                    c_vals = sorted({round(a_v * q_signed + b_v * p_signed, 6) for a_v, b_v in sols})
                    from .helix_geo_math_reasoner import _match_unique_choice_set
                    ck = _match_unique_choice_set(c_vals, choices) if len(c_vals) >= 2 else _match_choice_real(c_vals[0], choices)
                    if choices is None or ck is not None:
                        return f"{c_vals}", ck, 0.96, "GEO_D189_POLY_IDENTITY", f"파인만 항등식 프로브 ({va}{vb}={A_coef:g}, {va}+{vb}={S_val:g}) -> c ∈ {c_vals}", snap

        # Case B: 선형 미정계수 3개 이하 한국어 항등식 (`2x^2+ax+4 = x(x-1)+b(x-1)(x-2)+cx(x-2)`)
        q_flat = normalize_korean_flat_powers(re.sub(r"\(단,[^)]*\)", " ", q))
        m_id = re.search(r"([A-Za-z0-9\(\)\+\-\*/\^]+=[A-Za-z0-9\(\)\+\-\*/\^]+)", q_flat.replace(" ", ""))
        if m_id and "항등식" in q:
            l_s, r_s = m_id.group(1).split("=", 1)
            try:
                ln = parse_geo_expr(l_s.strip())
                rn = parse_geo_expr(r_s.strip())
                all_v = (ln.variables() | rn.variables()) - {"i", "pi", "e"}
                if "x" in all_v and 2 <= len(all_v) <= 4:
                    params = sorted(all_v - {"x"})
                    # x = 0, 1, 2, -1, 3 에서 선형 방정식계 A * p = rhs 구성 (L(x) - R(x) = 0)
                    # 순수 좌표 차분으로 각 파라미터 계수 추출 (파인만 프로브!)
                    xs_probe = [0.0, 1.0, 2.0, -1.0, 3.0][: len(params)]
                    mat: List[List[float]] = []
                    rhs_vec: List[float] = []
                    ok_sys = True
                    for xp in xs_probe:
                        zero_env = {"x": xp, **{p: 0.0 for p in params}}
                        d0 = (ln.eval_real(zero_env) or 0.0) - (rn.eval_real(zero_env) or 0.0)
                        row_c: List[float] = []
                        for p in params:
                            e1 = dict(zero_env)
                            e1[p] = 1.0
                            d1 = (ln.eval_real(e1) or 0.0) - (rn.eval_real(e1) or 0.0)
                            row_c.append(d1 - d0)
                        mat.append(row_c)
                        rhs_vec.append(-d0)
                    # 가우스 소거로 소형(2×2~3×3) 선형계 풀이
                    sol_p = _solve_small_linear(mat, rhs_vec)
                    if sol_p is not None:
                        p_map = dict(zip(params, sol_p))
                        # 추가 검증점 x=4에서 항등식 잔차 0 확인!
                        chk_env = {"x": 4.0, **p_map}
                        res4 = abs((ln.eval_real(chk_env) or 0.0) - (rn.eval_real(chk_env) or 0.0))
                        if res4 < 1e-4:
                            # 목표 식 추출 (`abc의 값`, `a+b+c의 값`)
                            val: Optional[float] = None
                            if re.search(r"abc|a\s*[×\*]\s*b\s*[×\*]\s*c", q) and len(params) == 3:
                                val = sol_p[0] * sol_p[1] * sol_p[2]
                            elif re.search(r"a\s*\+\s*b\s*\+\s*c", q) and len(params) == 3:
                                val = sum(sol_p)
                            elif re.search(r"a\s*\+\s*b", q) and len(params) >= 2:
                                val = p_map.get("a", 0.0) + p_map.get("b", 0.0)
                            if val is not None:
                                ck = _match_choice_real(val, choices)
                                if choices is None or ck is not None:
                                    snap = GeoBoardSnapshot(
                                        mode="D189_FEYNMAN_PROBE",
                                        title="D189 파인만 특수점 항등식 프로브",
                                        summary_ko=f"x={xs_probe} 특수점 프로브 -> {p_map} (x=4 검증 오차 {res4:.1e}) -> 목표값={val:g}",
                                    )
                                    return _fmt_clean(val), ck, 0.96, "GEO_D189_POLY_IDENTITY", snap.summary_ko, snap
            except Exception:
                pass
        return None

    def solve_remainder_theorem(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, GeoBoardSnapshot]]:
        """나머지 정리 (`f(x)`를 `(x-a)`로 나눈 나머지 = `f(a)`): 제수의 영점 좌표 대입만으로 해결!"""
        low = q.lower()
        # Case A (EN 개념적 나머지 정리): "p(3) is -2 ... remainder when p(x) is divided by x - 3 is -2"
        m_en = re.search(r"([a-zA-Z])\s*\(\s*(-?\d+(?:\.\d+)?)\s*\)\s*(?:is|=)\s*(-?\d+(?:\.\d+)?)", q.replace("$", ""))
        if m_en and choices and "polynomial" in low:
            fn, x0, y0 = m_en.group(1), float(m_en.group(2)), float(m_en.group(3))
            sign_tok = f"- {abs(int(x0))}" if x0 >= 0 else f"+ {abs(int(x0))}"
            sign_compact = f"-{abs(int(x0))}" if x0 >= 0 else f"+{abs(int(x0))}"
            for ch in choices:
                ck = str(ch.get("key") or "").strip().upper()
                ct = str(ch.get("text") or "").replace("$", "").strip()
                ctl = ct.lower()
                if "remainder" in ctl and (f"x{sign_compact}" in ctl.replace(" ", "")) and str(int(y0) if y0.is_integer() else y0) in ctl:
                    snap = GeoBoardSnapshot("D189_REMAINDER", "D189 다항식 나머지 정리", f"{fn}({x0:g}) = {y0:g} <=> (x {sign_tok})로 나눈 나머지 = {y0:g}")
                    return ct, ck, 0.96, "GEO_D189_REMAINDER", snap.summary_ko, snap

        # Case B (KO 연쇄 나머지): "f(x)를 x-a로 나누었을 때 몫이 Q(x)이고 나머지가 r1이다. Q(x)를 x-b로 나눈 나머지가 r2일 때, f(x)를 x-b로 나눈 나머지"
        if "나누었을 때" in q and "몫" in q and "나머지" in q:
            m1 = re.search(r"x\s*([+\-−–])\s*(\d+)\s*(?:으)?로\s*나누었을\s*때의?\s*몫이\s*Q\(x\)이고\s*나머지가\s*([+\-−–]?\d+)", q)
            m2 = re.search(r"Q\(x\)를\s*x\s*([+\-−–])\s*(\d+)\s*(?:으)?로\s*나눈\s*나머지가\s*([+\-−–]?\d+)", q)
            m3 = re.search(r"f\(x\)를\s*x\s*([+\-−–])\s*(\d+)\s*(?:으)?로\s*나눈\s*나머지", q)
            if m1 and m2 and m3:
                def _root(sgn: str, num: str) -> float:
                    return -float(num) if sgn == "+" else float(num)
                a_r = _root(m1.group(1), m1.group(2))
                r1 = float(m1.group(3).replace("−", "-").replace("–", "-"))
                b_r = _root(m2.group(1), m2.group(2))
                r2 = float(m2.group(3).replace("−", "-").replace("–", "-"))
                c_r = _root(m3.group(1), m3.group(2))
                if abs(b_r - c_r) < 1e-9:
                    # f(b) = (b - a) * Q(b) + r1
                    val = (b_r - a_r) * r2 + r1
                    ck = _match_choice_real(val, choices)
                    if choices is None or ck is not None:
                        snap = GeoBoardSnapshot("D189_REMAINDER", "D189 연쇄 나머지 정리 대입", f"f({b_r:g}) = ({b_r:g}-{a_r:g})×({r2:g}) + {r1:g} = {val:g}")
                        return _fmt_clean(val), ck, 0.96, "GEO_D189_REMAINDER", snap.summary_ko, snap

        # Case C (KO 고차 다항식을 이차식 x^2-x 등으로 나눈 나머지 R(k)): 제수의 두 근 x=0, 1에 직접 대입!
        m_hi = re.search(r"다항식\s*x\^?(\d+)\s*([+\-−–])\s*(\d+)\s*을\s*x\^?2\s*([+\-−–])\s*x\s*로\s*나누었을\s*때의?\s*나머지를\s*R\(x\)", q)
        m_rk = re.search(r"R\s*\(\s*(-?\d+)\s*\)", q)
        if m_hi and m_rk:
            deg = int(m_hi.group(1))
            c0 = float(m_hi.group(3)) * (1.0 if m_hi.group(2) == "+" else -1.0)
            r_nonzero = 1.0 if m_hi.group(4) in ("-", "−", "–") else -1.0
            xk = float(m_rk.group(1))
            # R(x) = A*x + B -> at x=0: B = c0; at x=r_nonzero: A*r_nonzero + B = (r_nonzero)^deg + c0
            b_val = c0
            rhs_r = (1.0 if (r_nonzero > 0 or deg % 2 == 0) else -1.0) + c0
            a_val = (rhs_r - b_val) / r_nonzero
            val = a_val * xk + b_val
            ck = _match_choice_real(val, choices)
            if choices is None or ck is not None:
                snap = GeoBoardSnapshot("D189_REMAINDER", "D189 제수 영점 대입 고차 나머지", f"제수 근 x=0,{r_nonzero:g} 대입 -> R(x)={a_val:g}x+{b_val:g} -> R({xk:g})={val:g}")
                return _fmt_clean(val), ck, 0.96, "GEO_D189_REMAINDER", snap.summary_ko, snap
        return None

    def solve_sequence_rollout(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, GeoBoardSnapshot]]:
        """이산 점화식(`a1=2, a_{n+1} = 2*a_n - 1 -> a10`) 및 등비수열(`2, a1..a4, 36`) 자율 틱 롤아웃."""
        # Case A: 점화식 `a1 = v1`, `a_{n+1} = p*a_n + q` -> a_k 직접 틱 실행!
        m_a1 = re.search(r"a_?\{?1\}?\s*=\s*(-?\d+(?:\.\d+)?)", q)
        m_rec = re.search(r"a_?\{?n\+1\}?\s*=\s*(-?\d*(?:\.\d+)?)\s*\*?\s*a_?\{?n\}?\s*([+\-−–]\s*\d+(?:\.\d+)?)?", q.replace(" ", ""))
        m_ask = re.search(r"a_?\{?(\d+)\}?\s*의\s*값", q)
        if m_a1 and m_rec and m_ask:
            a_cur = float(m_a1.group(1))
            coef_s = m_rec.group(1)
            coef = -1.0 if coef_s == "-" else (1.0 if coef_s in ("", "+") else float(coef_s))
            const = float(m_rec.group(2).replace("−", "-").replace("–", "-")) if m_rec.group(2) else 0.0
            target_n = int(m_ask.group(1))
            if 2 <= target_n <= 60:
                pts = [(1.0, a_cur)]
                for n in range(2, target_n + 1):
                    a_cur = coef * a_cur + const
                    pts.append((float(n), a_cur))
                ck = _match_choice_real(a_cur, choices)
                if choices is None or ck is not None:
                    plot = render_ascii_coord_plot([("수열 a_n", pts)], highlights=[(float(target_n), a_cur, f"a{target_n}={a_cur:g}")], title="D176 이산 점화식 롤아웃")
                    snap = GeoBoardSnapshot("D176_SEQ_ROLLOUT", "D176 이산 점화식 자율 롤아웃", f"a1={pts[0][1]:g}부터 {target_n}틱 전개 -> a{target_n} = {a_cur:g}", curves=[("seq", pts)], ascii_plot=plot)
                    return _fmt_clean(a_cur), ck, 0.96, "GEO_D176_SEQ_ROLLOUT", snap.summary_ko, snap

        # Case B: 이차함수 매개변수 최솟값(`y = x^2 - 2kx + k` 최솟값이 `-3` -> k의 합)
        if "최솟값" in q and ("모든 실수" in q or "합은" in q):
            q_flat = normalize_korean_flat_powers(q)
            m_q = re.search(r"y\s*=\s*([A-Za-z0-9\+\-\*\^\s]+?)의\s*최솟값이\s*(-?\d+(?:\.\d+)?)", q_flat)
            if m_q:
                try:
                    expr_n = parse_geo_expr(m_q.group(1).strip())
                    min_tgt = float(m_q.group(2))
                    vs = expr_n.variables() - {"x", "i", "pi", "e"}
                    if len(vs) == 1:
                        pvar = next(iter(vs))
                        # 이차식 f(x) = Ax^2 + Bx + C 의 꼭짓점 값 y_min(k)를 x=0,1,-1 프로브로 구성!
                        # y_min(k) = C - B^2 / (4A) 를 1D 곡선 교점 줌으로 해결!
                        def _min_of_k(kv: float) -> Optional[float]:
                            y0 = expr_n.eval_real({"x": 0.0, pvar: kv})
                            y1 = expr_n.eval_real({"x": 1.0, pvar: kv})
                            ym1 = expr_n.eval_real({"x": -1.0, pvar: kv})
                            if y0 is None or y1 is None or ym1 is None:
                                return None
                            A = 0.5 * (y1 + ym1) - y0
                            B = 0.5 * (y1 - ym1)
                            if A <= 1e-9:
                                return None
                            return y0 - (B * B) / (4.0 * A)

                        # 1D 거친 스캔 + 이분법으로 _min_of_k(k) = min_tgt 근 탐색
                        roots_k: List[float] = []
                        ks = [-30.0 + 60.0 * i / 300.0 for i in range(301)]
                        fs = [(_min_of_k(kv) - min_tgt) if _min_of_k(kv) is not None else None for kv in ks]
                        for i in range(len(ks) - 1):
                            if fs[i] is not None and fs[i + 1] is not None and fs[i] * fs[i + 1] <= 0.0:
                                lo, hi = ks[i], ks[i + 1]
                                flo = fs[i]
                                for _ in range(50):
                                    mid = 0.5 * (lo + hi)
                                    fm = (_min_of_k(mid) or 0.0) - min_tgt
                                    if flo * fm <= 0.0:
                                        hi = mid
                                    else:
                                        lo, flo = mid, fm
                                r_k = 0.5 * (lo + hi)
                                if not any(abs(r_k - e) < 1e-3 for e in roots_k):
                                    roots_k.append(r_k)
                        if roots_k:
                            val = sum(roots_k) if "합" in q else roots_k[0]
                            ck = _match_choice_real(val, choices)
                            if choices is None or ck is not None:
                                snap = GeoBoardSnapshot("D189_PARAM_MIN", "D189 매개변수 꼭짓점 1D 교점 줌", f"최솟값={min_tgt:g} 해 {pvar}={[round(r,4) for r in roots_k]} -> 합={val:g}")
                                return _fmt_clean(val), ck, 0.96, "GEO_D189_PARAM_MIN", snap.summary_ko, snap
                except Exception:
                    pass

        # Case C: 사잇값 정리(IVT) 구간 (a, b) 실근 존재 정수 k 개수 (`f(x)=g(x)` in `(0, 1)`)
        if "구간" in q and "적어도 하나의 실근" in q and "정수" in q and "개수" in q:
            q_flat = normalize_korean_flat_powers(q)
            m_fg = re.search(r"f\(x\)\s*=\s*([^\s,]+)\s*,\s*g\(x\)\s*=\s*([^\s,]+)", q_flat)
            m_iv = re.search(r"구간\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", q_flat)
            if m_fg and m_iv:
                try:
                    nf = parse_geo_expr(m_fg.group(1))
                    ng = parse_geo_expr(m_fg.group(2))
                    a_iv, b_iv = float(m_iv.group(1)), float(m_iv.group(2))
                    pvars = (nf.variables() | ng.variables()) - {"x", "i", "pi", "e"}
                    if len(pvars) == 1:
                        pv = next(iter(pvars))
                        cnt = 0
                        hits_k: List[int] = []
                        for kv in range(-50, 51):
                            ha = (nf.eval_real({"x": a_iv, pv: float(kv)}) or 0.0) - (ng.eval_real({"x": a_iv, pv: float(kv)}) or 0.0)
                            hb = (nf.eval_real({"x": b_iv, pv: float(kv)}) or 0.0) - (ng.eval_real({"x": b_iv, pv: float(kv)}) or 0.0)
                            if ha * hb < -1e-9:
                                cnt += 1
                                hits_k.append(kv)
                        if cnt > 0:
                            ck = _match_choice_real(float(cnt), choices)
                            if choices is None or ck is not None:
                                snap = GeoBoardSnapshot("D189_IVT_SCAN", "D189 사잇값 정리 정수 스캔", f"구간({a_iv:g},{b_iv:g}) 부호반전 정수 {pv}={hits_k} -> {cnt}개")
                                return str(cnt), ck, 0.96, "GEO_D189_IVT_COUNT", snap.summary_ko, snap
                except Exception:
                    pass
        return None


def _solve_small_linear(A: List[List[float]], b: List[float]) -> Optional[List[float]]:
    """소형(n<=4) 가우스 소거 선형 해법 (외부 라이브러리 0%)."""
    n = len(b)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            return None
        M[col], M[piv] = M[piv], M[col]
        div = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= div
        for r in range(n):
            if r != col:
                fac = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= fac * M[col][j]
    return [M[i][n] for i in range(n)]


# ==============================================================================
# 연산자 4 (`D195`): 아르키메데스의 모자 상자 (3D 입체 기하 부피·겉넓이·원뿔·구·원기둥)
# ==============================================================================


class SolidGeometryArchimedesSolver:
    """`D195` 등적/단면 보존 원리 기반 3D 입체(원뿔·원기둥·구) 및 2D 평면 도형 기하 풀이."""

    def __init__(self, board: ContinuousGoBoard) -> None:
        self.board = board

    def solve_solid_geometry(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, GeoBoardSnapshot]]:
        low = q.lower()
        # A) 원뿔(Cone): V = (1/3) * pi * r^2 * h
        if "cone" in low or "원뿔" in q:
            m_vol = re.search(r"volume\s+of\s+\$?(\d+(?:\.\d+)?)\s*(?:\\pi|π|pi)?\$?", low)
            m_h = re.search(r"height\s+(?:of\s+the\s+cone\s+)?is\s+\$?(\d+(?:\.\d+)?)\$?", low)
            m_r = re.search(r"radius\s+(?:of\s+the\s+(?:base|cone)\s+)?is\s+\$?(\d+(?:\.\d+)?)\$?", low)
            has_pi = bool(re.search(r"volume\s+of\s+\$?\d+(?:\.\d+)?\s*(?:\\pi|π|pi)", low))
            if m_vol and m_h and "radius" in low and not m_r:
                v_num = float(m_vol.group(1)) * (math.pi if has_pi else 1.0)
                h_num = float(m_h.group(1))
                # ContinuousGoBoard 1D 줌: (1/3) * pi * r^2 * h = V (r > 0)
                roots, snap = self.board.solve_1d_curve_intersection(
                    parse_geo_expr(f"(1/3)*pi*r^2*({h_num})"),
                    parse_geo_expr(str(v_num)),
                    var="r",
                )
                pos = [r for r in roots if r > 1e-5]
                if len(pos) == 1:
                    val = pos[0]
                    ck = _match_choice_real(val, choices, tol=1e-3)
                    if choices is None or ck is not None:
                        return _fmt_clean(val), ck, 0.96, "GEO_D195_CONE_RADIUS", f"D195 원뿔 부피(1/3·πr²h={v_num:.4g}, h={h_num:g}) 1D 줌 -> r = {val:g}", snap
            if m_r and m_h and "volume" in low and not m_vol:
                r_num, h_num = float(m_r.group(1)), float(m_h.group(1))
                val = (1.0 / 3.0) * math.pi * r_num * r_num * h_num
                ck = _match_choice_real(val, choices, tol=1e-3)
                if choices is None or ck is not None:
                    snap = GeoBoardSnapshot("D195_SOLID_GEO", "D195 원뿔 부피", f"V = (1/3)π({r_num:g})²({h_num:g}) = {val:.4g}")
                    return _fmt_clean(val), ck, 0.96, "GEO_D195_CONE_VOL", snap.summary_ko, snap

        # B) 원기둥(Cylinder): V = pi * r^2 * h
        if "cylinder" in low or "원기둥" in q:
            m_vol = re.search(r"volume\s+(?:of\s+(?:the\s+)?cylinder\s+)?is\s+\$?(\d+(?:\.\d+)?)\s*(?:\\pi|π|pi)?\$?|volume\s+of\s+\$?(\d+(?:\.\d+)?)\s*(?:\\pi|π|pi)?\$?", low)
            m_h = re.search(r"height\s+(?:of\s+(?:the\s+)?cylinder\s+)?is\s+\$?(\d+(?:\.\d+)?)\$?", low)
            m_r = re.search(r"radius\s+(?:of\s+(?:the\s+)?(?:base|cylinder)\s+)?is\s+\$?(\d+(?:\.\d+)?)\$?", low)
            if m_r and m_h and "volume" in low and not m_vol:
                r_num, h_num = float(m_r.group(1)), float(m_h.group(1))
                val = math.pi * r_num * r_num * h_num
                ck = _match_choice_real(val, choices, tol=1e-3)
                if choices is None or ck is not None:
                    snap = GeoBoardSnapshot("D195_SOLID_GEO", "D195 원기둥 부피", f"V = π({r_num:g})²({h_num:g}) = {val:.4g}")
                    return _fmt_clean(val), ck, 0.96, "GEO_D195_CYL_VOL", snap.summary_ko, snap

        # C) 정사각형/직사각형 구역 표본 확대 (`10 meters by 10 meters`, `side lengths of 1 meter`, `mean/average ...`)
        m_field = re.search(r"(\d+(?:\.\d+)?)\s*(?:meters?|m|feet|ft)\s+by\s+(\d+(?:\.\d+)?)\s*(?:meters?|m|feet|ft)", low)
        m_sub = re.search(r"side\s+lengths?\s+of\s+(\d+(?:\.\d+)?)\s*(?:meters?|m|feet|ft)", low)
        if m_field and m_sub and any(k in low for k in ("earthworm", "region", "approximation", "entire field", "total number")):
            big_area = float(m_field.group(1)) * float(m_field.group(2))
            sub_area = float(m_sub.group(1)) ** 2
            if sub_area > 0:
                rows = CoordTableBoard.parse_latex_tabular(q)
                if rows:
                    vals: List[float] = []
                    for r in rows[1:]:
                        if len(r) >= 2:
                            v = CoordTableBoard._extract_cell_number(r[-1])
                            if v is not None:
                                vals.append(v)
                    if vals:
                        avg_sub = sum(vals) / len(vals)
                        est_total = avg_sub * (big_area / sub_area)
                        ck = _match_choice_real(est_total, choices, tol=0.06)
                        if choices is None or ck is not None:
                            snap = GeoBoardSnapshot("D195_AREA_SCALE", "D195 넓이 비례 표본 확대", f"표본 평균 {avg_sub:.3g} × ({big_area:g}/{sub_area:g}) = {est_total:.4g}")
                            return _fmt_clean(est_total), ck, 0.95, "GEO_D195_AREA_SAMPLING", snap.summary_ko, snap
        return None
