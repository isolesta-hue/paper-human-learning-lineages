r"""Step 6C-2: 범용 한·영 자연어 수리→좌표계 파서 (`UniversalMathProseEncoder`, `0% eval()` · `0% sympy` · `0%` 외부 계산기).

한국어(KMMLU 수학 · 수능)와 영어(SAT Math)의 문장제·해석기하·수열·확률통계·공식 역산 문항을
순수 `InfiniteStaffParticle` + `ContinuousGoBoard`(1D/2D 현미경 줌 · 파동 프로브 동치 · 이중벡터 면적)
좌표 연산으로 환원하여 해결한다.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, TYPE_CHECKING

from .geo_particles_and_board import (
    ContinuousGoBoard,
    GeoBoardSnapshot,
    InfiniteStaffParticle,
    normalize_math_text,
    parse_geo_expr,
)

if TYPE_CHECKING:
    from .helix_geo_math_reasoner import GeoMathResult


def _make_result(
    answer_text: str,
    choice_key: Optional[str],
    confidence: float,
    method_tag: str,
    explanation_ko: str,
    board_snapshot: Optional[GeoBoardSnapshot] = None,
    numeric_value: Optional[complex] = None,
) -> "GeoMathResult":
    from .helix_geo_math_reasoner import GeoMathResult

    return GeoMathResult(
        answer_text=answer_text,
        choice_key=choice_key,
        confidence=confidence,
        method_tag=method_tag,
        explanation_ko=explanation_ko,
        board_snapshot=board_snapshot,
        numeric_value=numeric_value,
    )


def _fmt_real(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    # 깔끔한 유리수 분수 표현 확인 (분모 <= 24)
    for den in range(2, 25):
        num = round(val * den)
        if abs(val - num / den) < 1e-6:
            g = math.gcd(abs(int(num)), den)
            return f"{int(num)//g}/{den//g}"
    return f"{val:.6g}"


def _parse_choice_num(choice_text: str) -> Optional[float]:
    from .helix_geo_math_reasoner import _parse_choice_value

    c = _parse_choice_value(choice_text)
    if c is None or abs(c.imag) > 1e-6:
        return None
    return float(c.real)


def _match_unique_real(
    val: float,
    choices: Optional[Sequence[Dict[str, Any]]],
    tol: float = 1e-4,
) -> Optional[Tuple[str, str]]:
    if not choices:
        return None
    hits: List[Tuple[float, str, str]] = []
    for ch in choices:
        ck = str(ch.get("key", ""))
        ct = str(ch.get("text", ""))
        cv = _parse_choice_num(ct)
        if cv is None:
            continue
        err = abs(cv - val)
        scale = max(1.0, abs(val))
        if err <= tol * scale:
            hits.append((err, ck, ct))
    if not hits:
        return None
    hits.sort(key=lambda x: x[0])
    if len(hits) >= 2 and abs(hits[1][0] - hits[0][0]) <= 1e-7:
        return None
    return hits[0][1], hits[0][2]


def _normalize_korean_math_expr(expr: str) -> str:
    """한국어 평문 수학 표기(`x2-4x+1`, `–`, `−`, `×`)를 표준 좌표 기하식으로 정규화한다."""
    s = str(expr or "")
    s = s.replace("–", "-").replace("−", "-").replace("×", "*").replace("÷", "/").replace("·", "*")
    s = normalize_math_text(s)
    # `x2`, `y2`, `x3`, `k2` -> `x^2`, `y^2`, `x^3`, `k^2` (단, 수열 a3/a5는 제외 — 식 컨텍스트에서만 호출)
    s = re.sub(r"(?<![A-Za-z])([xyzkt])([2-9])(?!\d)", r"\1^\2", s)
    return s.strip()


def _find_roots_1d_fn(fn: Any, lo: float = -40.0, hi: float = 40.0, steps: int = 320) -> List[float]:
    """연속 1D 바둑판 현미경 줌(부호 변화 이분법)."""
    roots: List[float] = []
    dx = (hi - lo) / steps
    xs = [lo + i * dx for i in range(steps + 1)]
    fs: List[Optional[float]] = []
    for x in xs:
        try:
            v = float(fn(x))
            fs.append(v if math.isfinite(v) else None)
        except Exception:
            fs.append(None)

    def _add(r: float) -> None:
        if not any(abs(r - prev) < 1e-4 for prev in roots):
            roots.append(r)

    for i in range(steps):
        f0, f1 = fs[i], fs[i + 1]
        if f0 is None or f1 is None:
            continue
        if abs(f0) < 1e-8:
            _add(xs[i])
        elif f0 * f1 < 0.0:
            a, b, fa = xs[i], xs[i + 1], f0
            for _ in range(52):
                m = 0.5 * (a + b)
                fm = float(fn(m))
                if abs(fm) < 1e-10:
                    a = b = m
                    break
                if fa * fm <= 0.0:
                    b = m
                else:
                    a, fa = m, fm
            _add(0.5 * (a + b))
    return sorted(roots)


def _solve_linear_system_gauss(A: List[List[float]], b: List[float]) -> Optional[List[float]]:
    """순수 좌표 가우스 소거법 (`0%` 외부 패키지)."""
    n = len(b)
    if n == 0 or len(A) != n:
        return None
    M = [list(map(float, row)) + [float(rhs)] for row, rhs in zip(A, b)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-10:
            return None
        M[col], M[piv] = M[piv], M[col]
        div = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= div
        for r in range(n):
            if r == col:
                continue
            fac = M[r][col]
            if abs(fac) > 1e-12:
                for j in range(col, n + 1):
                    M[r][j] -= fac * M[col][j]
    return [M[i][n] for i in range(n)]


def _parse_linear_2d_coeffs(eq_str: str) -> Optional[Tuple[float, float, float]]:
    """직선 `ax + by + c = 0`에서 `(a, b, c)`를 `ContinuousGoBoard` 3점 좌표 프로브로 추출한다 (`0% eval()`)."""
    s = _normalize_korean_math_expr(eq_str)
    if "=" in s:
        lhs_s, rhs_s = s.split("=", 1)
        expr_s = f"({lhs_s}) - ({rhs_s})"
    else:
        expr_s = s
    try:
        node = parse_geo_expr(expr_s)
    except Exception:
        return None
    vs = node.variables() - {"pi", "e"}
    if not vs.issubset({"x", "y"}):
        return None
    try:
        f00 = float(node.eval_particle({"x": InfiniteStaffParticle.from_coord(0.0), "y": InfiniteStaffParticle.from_coord(0.0)}).coord.real)
        f10 = float(node.eval_particle({"x": InfiniteStaffParticle.from_coord(1.0), "y": InfiniteStaffParticle.from_coord(0.0)}).coord.real)
        f01 = float(node.eval_particle({"x": InfiniteStaffParticle.from_coord(0.0), "y": InfiniteStaffParticle.from_coord(1.0)}).coord.real)
        f23 = float(node.eval_particle({"x": InfiniteStaffParticle.from_coord(2.0), "y": InfiniteStaffParticle.from_coord(3.0)}).coord.real)
    except Exception:
        return None
    a = f10 - f00
    b = f01 - f00
    c = f00
    # 선형성 검증 (`2a + 3b + c == f(2,3)`)
    if abs((2.0 * a + 3.0 * b + c) - f23) > 1e-5:
        return None
    if math.hypot(a, b) < 1e-9:
        return None
    return a, b, c


class UniversalMathProseEncoder:
    """Step 6C-2: 한·영 수리 문장제 및 해석기하 → 순수 좌표계(`ContinuousGoBoard`) 범용 해석기."""

    def __init__(self, board: Optional[ContinuousGoBoard] = None) -> None:
        self.board = board or ContinuousGoBoard()

    def solve(
        self,
        question_text: str,
        choices: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Optional["GeoMathResult"]:
        q = str(question_text or "").strip()
        if not q:
            return None

        solvers = (
            self._try_point_to_two_lines_equidistant,
            self._try_circle_perp_tangents,
            self._try_circle_point_tangent_axes_area,
            self._try_circle_line_intersection,
            self._try_triangle_bivector_area,
            self._try_shifted_inverse_function,
            self._try_func_compose_and_inverse,
            self._try_aligned_func_eval_or_ratio,
            self._try_aligned_linear_2x2_system,
            self._try_cubic_global_monotonicity,
            self._try_external_point_curve_tangent,
            self._try_geom_seq_middle_product,
            self._try_arithmetic_geometric_sequence,
            self._try_poly_remainder_chain,
            self._try_quadratic_extremum_param,
            self._try_poly_identity_special_points,
            self._try_combinatorics_nonempty_bins,
            self._try_ball_parity_probability,
            self._try_surjective_monotone_func_prob,
            self._try_discrete_trials_mean_variance,
            self._try_normal_dist_cutoff,
            self._try_aligned_func_equilibrium,
            self._try_roman_numeral_inequality_pairs,
            self._try_roman_numeral_linear_claims,
            self._try_formula_inversion_probe,
            self._try_sat_margin_of_error,
            self._try_sat_linear_slope_interpretation,
            self._try_sat_growth_classification,
            self._try_sat_ratio_word_equation,
            self._try_sat_percent_equal_chain,
            self._try_sat_survey_table_probability,
            self._try_two_scenario_distribution_and_table_scale,
        )
        for fn in solvers:
            res = fn(q, choices)
            if res is not None:
                return res
        return None

    # ------------------------------------------------------------------
    # 1) 점과 두 직선 사이의 거리가 같음 (`|a1x+b1y+c1|/sqrt(...) = ...`)
    # ------------------------------------------------------------------
    def _try_point_to_two_lines_equidistant(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not ("거리" in q and "직선" in q and ("같" in q or "동일" in q)):
            return None
        m_pt = re.search(r"점\s*\(\s*([^,()]+)\s*,\s*([^,()]+)\s*\)", q)
        if not m_pt:
            return None
        px_s, py_s = m_pt.group(1).strip(), m_pt.group(2).strip()
        # 두 직선 식 추출
        line_eqs = re.findall(r"[+\-]?\s*[0-9a-zA-Z\s+\-\*\.]+=\s*[+\-]?\s*[0-9a-zA-Z\s+\-\*\.]+", q)
        lines: List[Tuple[float, float, float]] = []
        for leq in line_eqs:
            if "x" in leq and "y" in leq:
                co = _parse_linear_2d_coeffs(leq)
                if co is not None:
                    lines.append(co)
        if len(lines) < 2:
            return None
        (a1, b1, c1), (a2, b2, c2) = lines[0], lines[1]
        n1, n2 = math.hypot(a1, b1), math.hypot(a2, b2)

        # 미지수 변수 찾기 (`k` 등)
        try:
            nx = parse_geo_expr(_normalize_korean_math_expr(px_s))
            ny = parse_geo_expr(_normalize_korean_math_expr(py_s))
        except Exception:
            return None
        unk_vars = (nx.variables() | ny.variables()) - {"pi", "e"}
        if len(unk_vars) != 1:
            return None
        var = next(iter(unk_vars))

        # 두 가지 부호 가지: (a1*x+b1*y+c1)/n1 = ± (a2*x+b2*y+c2)/n2 를 1D ContinuousGoBoard로 직접 근 탐색!
        roots: List[float] = []
        for sgn in (1.0, -1.0):
            def _f(v: float, _sgn: float = sgn) -> float:
                env = {var: InfiniteStaffParticle.from_coord(v)}
                xv = float(nx.eval_particle(env).coord.real)
                yv = float(ny.eval_particle(env).coord.real)
                return (a1 * xv + b1 * yv + c1) / n1 - _sgn * ((a2 * xv + b2 * yv + c2) / n2)

            # 선형 근 정확 추출 (2점 직선 프로브)
            f0 = _f(0.0)
            f1 = _f(1.0)
            slope = f1 - f0
            if abs(slope) > 1e-9:
                r = -f0 / slope
                if abs(_f(r)) < 1e-6 and not any(abs(r - prev) < 1e-5 for prev in roots):
                    roots.append(r)

        if not roots:
            return None
        if "합" in q:
            ans = sum(roots)
            lbl = "합"
        elif "곱" in q:
            ans = math.prod(roots)
            lbl = "곱"
        elif "양수" in q:
            pos = [r for r in roots if r > 1e-7]
            if not pos:
                return None
            ans = pos[0]
            lbl = "양수 해"
        else:
            ans = roots[0]
            lbl = "해"

        ck_match = _match_unique_real(ans, choices)
        if choices and ck_match is None:
            return None
        ans_s = ck_match[1] if ck_match else _fmt_real(ans)
        return _make_result(
            answer_text=ans_s,
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.96,
            method_tag="GEO_POINT_LINE_DIST",
            explanation_ko=f"점과 두 직선 사이 수직거리 등식(|d1|=|d2|) 좌표계 해 {[_fmt_real(r) for r in roots]} → {lbl} = {_fmt_real(ans)}",
            numeric_value=complex(ans, 0.0),
        )

    # ------------------------------------------------------------------
    # 2) 원과 직선의 위치 관계 (서로 다른 두 점 -> d < r, 접함 -> d = r)
    # ------------------------------------------------------------------
    def _try_circle_line_intersection(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not ("원" in q and "직선" in q and ("두 점" in q or "접" in q or "만나" in q)):
            return None
        m_cir = re.search(r"([+\-0-9a-zA-Z\s\^\(\)\*\.]+=\s*[+\-0-9\s\.]+)", q)
        if not m_cir:
            return None
        # 원 방정식과 직선 방정식 분리
        eqs = re.findall(r"[+\-0-9a-zA-Z\s\^\(\)\*\.]+=\s*[+\-0-9a-zA-Z\s\^\(\)\*\.]+", q)
        cir_node = None
        line_str = None
        for eq in eqs:
            en = _normalize_korean_math_expr(eq)
            if "x^2" in en and "y^2" in en:
                lhs, rhs = en.split("=", 1)
                try:
                    cir_node = parse_geo_expr(f"({lhs})-({rhs})")
                except Exception:
                    cir_node = None
            elif "x" in en and "y" in en and "^" not in en:
                line_str = en
        if cir_node is None or line_str is None:
            return None

        # 5점 좌표 프로브로 원의 표준형 A(x^2+y^2) + Dx + Ey + F = 0 계수 추출!
        def _eval_c(xv: float, yv: float) -> float:
            return float(
                cir_node.eval_particle(
                    {"x": InfiniteStaffParticle.from_coord(xv), "y": InfiniteStaffParticle.from_coord(yv)}
                ).coord.real
            )

        F = _eval_c(0.0, 0.0)
        A = (_eval_c(1.0, 0.0) + _eval_c(-1.0, 0.0) - 2.0 * F) / 2.0
        if abs(A) < 1e-9:
            return None
        D = (_eval_c(1.0, 0.0) - _eval_c(-1.0, 0.0)) / 2.0
        E = (_eval_c(0.0, 1.0) - _eval_c(0.0, -1.0)) / 2.0
        h, k_c = -D / (2.0 * A), -E / (2.0 * A)
        r_sq = h * h + k_c * k_c - F / A
        if r_sq <= 0.0:
            return None
        r = math.sqrt(r_sq)

        # 직선 식에서 매개변수(예: k) 추출
        lhs_l, rhs_l = line_str.split("=", 1)
        try:
            lnode = parse_geo_expr(f"({lhs_l})-({rhs_l})")
        except Exception:
            return None
        pvars = lnode.variables() - {"x", "y", "pi", "e"}
        if len(pvars) != 1:
            return None
        pvar = next(iter(pvars))

        def _eval_l(xv: float, yv: float, pv: float) -> float:
            return float(
                lnode.eval_particle(
                    {
                        "x": InfiniteStaffParticle.from_coord(xv),
                        "y": InfiniteStaffParticle.from_coord(yv),
                        pvar: InfiniteStaffParticle.from_coord(pv),
                    }
                ).coord.real
            )

        a = _eval_l(1.0, 0.0, 0.0) - _eval_l(0.0, 0.0, 0.0)
        b = _eval_l(0.0, 1.0, 0.0) - _eval_l(0.0, 0.0, 0.0)
        norm_l = math.hypot(a, b)
        if norm_l < 1e-9:
            return None
        # 중심 (h, k_c)에서 L(h, k_c, p) = c0 + c1 * p
        c0 = _eval_l(h, k_c, 0.0)
        c1 = _eval_l(h, k_c, 1.0) - c0
        if abs(c1) < 1e-9:
            return None
        # |c0 + c1*p| / norm_l < r  <=>  -r*norm_l < c0 + c1*p < r*norm_l
        p1 = (-r * norm_l - c0) / c1
        p2 = (r * norm_l - c0) / c1
        lo, hi = min(p1, p2), max(p1, p2)

        if "정수" in q and "개수" in q and "두 점" in q:
            int_lo = math.floor(lo + 1e-9) + 1
            int_hi = math.ceil(hi - 1e-9) - 1
            ans = float(max(0, int_hi - int_lo + 1))
            desc = f"중심 ({_fmt_real(h)},{_fmt_real(k_c)}), 반지름 {_fmt_real(r)}, 거리<r 범위 ({lo:.2f}, {hi:.2f}) → 정수 {int(ans)}개"
        elif "접" in q:
            if "합" in q:
                ans = lo + hi
            elif "곱" in q:
                ans = lo * hi
            elif "양수" in q:
                ans = hi if hi > 0 else lo
            else:
                ans = hi
            desc = f"원-직선 접선 조건 d=r 해 ({_fmt_real(lo)}, {_fmt_real(hi)})"
        else:
            return None

        ck_match = _match_unique_real(ans, choices)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else _fmt_real(ans),
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.96,
            method_tag="GEO_CIRCLE_LINE",
            explanation_ko=desc,
            numeric_value=complex(ans, 0.0),
        )

    # ------------------------------------------------------------------
    # 3) 좌표평면 삼각형 이중벡터 면적 등식 (`O(0,0), A(3,1), B(1,2), C(5,t)`)
    # ------------------------------------------------------------------
    def _try_triangle_bivector_area(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not ("삼각형" in q and "넓이" in q):
            return None
        # OCR 오타 `B)1,2)` 포함 좌표점 추출
        pts_raw = re.findall(r"\b([A-Z])\s*[\(\)]\s*([^,()]+)\s*,\s*([^,()]+)\s*\)", q)
        if len(pts_raw) < 3:
            return None
        pts: Dict[str, Tuple[Any, Any]] = {}
        unk_vars: set = set()
        for name, xs, ys in pts_raw:
            try:
                nx = parse_geo_expr(_normalize_korean_math_expr(xs))
                ny = parse_geo_expr(_normalize_korean_math_expr(ys))
            except Exception:
                continue
            pts[name] = (nx, ny)
            unk_vars.update((nx.variables() | ny.variables()) - {"pi", "e"})

        tris = re.findall(r"삼각형\s*([A-Z]{3})", q)
        if len(tris) < 2 or len(unk_vars) != 1:
            return None
        t1, t2 = tris[0], tris[1]
        if any(p not in pts for p in t1 + t2):
            return None
        var = next(iter(unk_vars))

        def _area_signed(tri: str, v: float) -> float:
            env = {var: InfiniteStaffParticle.from_coord(v)}
            coords = [
                (float(pts[p][0].eval_particle(env).coord.real), float(pts[p][1].eval_particle(env).coord.real))
                for p in tri
            ]
            (x1, y1), (x2, y2), (x3, y3) = coords
            return 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))

        # |area(t1)| = |area(t2)| (또는 배수 비율)
        ratio = 1.0
        m_mul = re.search(r"(\d+(?:\.\d+)?)\s*배", q)
        if m_mul:
            ratio = float(m_mul.group(1))
        roots: List[float] = []
        for sgn in (1.0, -1.0):
            def _diff(v: float, _s: float = sgn) -> float:
                return _area_signed(t1, v) - _s * ratio * _area_signed(t2, v)
            f0, f1 = _diff(0.0), _diff(1.0)
            sl = f1 - f0
            if abs(sl) > 1e-9:
                r = -f0 / sl
                if abs(_diff(r)) < 1e-6 and not any(abs(r - p) < 1e-5 for p in roots):
                    roots.append(r)

        if "양수" in q:
            roots = [r for r in roots if r > 1e-7]
        if not roots:
            return None
        ans = sum(roots) if "합" in q else roots[0]
        ck_match = _match_unique_real(ans, choices)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else _fmt_real(ans),
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.96,
            method_tag="GEO_BIVECTOR_TRIANGLE",
            explanation_ko=f"이중벡터 삼각형 넓이 등식 |△{t1}|=|△{t2}| 좌표계 해 {var} = {_fmt_real(ans)}",
            numeric_value=complex(ans, 0.0),
        )

    # ------------------------------------------------------------------
    # 4) 합성함수·역함수 사슬 (`f(x)=x+1, g(x)=3x-5`, `(f·(g·f)^-1·f)(0)`)
    # ------------------------------------------------------------------
    def _try_func_compose_and_inverse(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        defs = re.findall(r"\b([fgh])\s*\(\s*x\s*\)\s*=\s*([^,，;.\n가-힣]+)", q)
        if not defs:
            return None
        funcs: Dict[str, Any] = {}
        for fname, rhs in defs:
            try:
                node = parse_geo_expr(_normalize_korean_math_expr(rhs))
                if node.variables().issubset({"x", "pi", "e"}):
                    funcs[fname] = node
            except Exception:
                continue
        if not funcs:
            return None

        def _apply(fname: str, val: float, inv: bool = False) -> Optional[float]:
            node = funcs.get(fname)
            if node is None:
                return None
            if not inv:
                return float(node.eval_particle({"x": InfiniteStaffParticle.from_coord(val)}).coord.real)
            # 1D ContinuousGoBoard 역함수 탐색 (선형/단조 함수 정밀 역산)
            f0 = float(node.eval_particle({"x": InfiniteStaffParticle.from_coord(0.0)}).coord.real)
            f1 = float(node.eval_particle({"x": InfiniteStaffParticle.from_coord(1.0)}).coord.real)
            f2 = float(node.eval_particle({"x": InfiniteStaffParticle.from_coord(2.0)}).coord.real)
            if abs((f2 - f1) - (f1 - f0)) < 1e-6 and abs(f1 - f0) > 1e-9:
                return (val - f0) / (f1 - f0)
            roots = _find_roots_1d_fn(
                lambda x: float(node.eval_particle({"x": InfiniteStaffParticle.from_coord(x)}).coord.real) - val,
                -50.0,
                50.0,
            )
            return roots[0] if roots else None

        # 패턴 A: `(f·(g·f)-1·f)(0)` 또는 `(f∘g^-1)(2)` 형태
        m_comp = re.search(
            r"\(\s*([fgh\s·∘o\*\(\)\^\-1]+)\s*\)\s*\(\s*(-?\d+(?:\.\d+)?)\s*\)",
            q.replace("−", "-").replace("–", "-"),
        )
        if m_comp:
            chain_raw = m_comp.group(1)
            x0 = float(m_comp.group(2))
            # 내부 역괄호 `(g·f)-1` -> `(f^-1 · g^-1)` (합성 역함수 순서 반전 법칙!)
            chain_norm = re.sub(r"\s+", "", chain_raw)
            chain_norm = chain_norm.replace("∘", "·").replace("*", "·")
            # `(a·b)^-1` 또는 `(a·b)-1` 전개
            def _expand_inv_group(m: re.Match) -> str:
                inner = [ch for ch in m.group(1) if ch in "fgh"]
                return "·".join(f"{ch}!" for ch in reversed(inner))

            chain_norm = re.sub(r"\(([fgh·]+)\)\^?-1", _expand_inv_group, chain_norm)
            chain_norm = re.sub(r"([fgh])\^?-1", r"\1!", chain_norm)
            ops = re.findall(r"[fgh]!?", chain_norm)
            if len(ops) >= 2 and all(op[0] in funcs for op in ops):
                cur = x0
                for op in reversed(ops):
                    nxt = _apply(op[0], cur, inv=op.endswith("!"))
                    if nxt is None:
                        cur = None
                        break
                    cur = nxt
                if cur is not None:
                    ck_match = _match_unique_real(cur, choices)
                    if not choices or ck_match is not None:
                        return _make_result(
                            answer_text=ck_match[1] if ck_match else _fmt_real(cur),
                            choice_key=ck_match[0] if ck_match else None,
                            confidence=0.96,
                            method_tag="GEO_FUNC_COMPOSE_INV",
                            explanation_ko=f"합성·역함수 사슬 {ops} ({_fmt_real(x0)}) 좌표계 순차 적용 = {_fmt_real(cur)}",
                            numeric_value=complex(cur, 0.0),
                        )

        # 패턴 B: `f(g(2))` 중첩 호출
        m_nest = re.search(r"\b([fgh])\s*\(\s*([fgh])\s*\(\s*(-?\d+(?:\.\d+)?)\s*\)\s*\)", q)
        if m_nest and m_nest.group(1) in funcs and m_nest.group(2) in funcs:
            inner_v = _apply(m_nest.group(2), float(m_nest.group(3)), inv=False)
            if inner_v is not None:
                out_v = _apply(m_nest.group(1), inner_v, inv=False)
                if out_v is not None:
                    ck_match = _match_unique_real(out_v, choices)
                    if not choices or ck_match is not None:
                        return _make_result(
                            answer_text=ck_match[1] if ck_match else _fmt_real(out_v),
                            choice_key=ck_match[0] if ck_match else None,
                            confidence=0.96,
                            method_tag="GEO_FUNC_COMPOSE_INV",
                            explanation_ko=f"중첩 합성함수 {m_nest.group(0)} = {_fmt_real(out_v)}",
                            numeric_value=complex(out_v, 0.0),
                        )
        return None

    # ------------------------------------------------------------------
    # 5) 등차·등비수열 좌표 격자 (`등차수열`, `a5 - a3 = 12`, 공차/일반항/합)
    # ------------------------------------------------------------------
    def _try_arithmetic_geometric_sequence(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        is_arith = "등차수열" in q or "arithmetic sequence" in q.lower()
        is_geom = "등비수열" in q or "geometric sequence" in q.lower()
        if not (is_arith or is_geom):
            return None
        qs = q.replace("–", "-").replace("−", "-").replace("_", "")

        if is_arith:
            # 1) 직접 차분 식 `a5 - a3 = 12` -> (5-3)*d = 12
            m_diff = re.search(r"\ba(\d+)\s*-\s*a(\d+)\s*=\s*(-?\d+(?:\.\d+)?)", qs)
            if m_diff and ("공차" in q or "common difference" in q.lower()):
                i1, i2, val = int(m_diff.group(1)), int(m_diff.group(2)), float(m_diff.group(3))
                if i1 != i2:
                    d = val / (i1 - i2)
                    ck_match = _match_unique_real(d, choices)
                    if not choices or ck_match is not None:
                        return _make_result(
                            answer_text=ck_match[1] if ck_match else _fmt_real(d),
                            choice_key=ck_match[0] if ck_match else None,
                            confidence=0.97,
                            method_tag="GEO_ARITH_SEQUENCE",
                            explanation_ko=f"등차수열 격자 간격 a_{i1} - a_{i2} = ({i1}-{i2})d = {_fmt_real(val)} → 공차 d = {_fmt_real(d)}",
                            numeric_value=complex(d, 0.0),
                        )
            # 2) 일반 2개 조건 연립 (`a1 + (n-1)d`)
            eq_rows: List[Tuple[float, float, float]] = []  # coeff_a1, coeff_d, rhs
            for m in re.finditer(r"\ba(\d+)\s*=\s*(-?\d+(?:\.\d+)?)", qs):
                idx, val = int(m.group(1)), float(m.group(2))
                eq_rows.append((1.0, float(idx - 1), val))
            for m in re.finditer(r"\ba(\d+)\s*([+\-])\s*a(\d+)\s*=\s*(-?\d+(?:\.\d+)?)", qs):
                i1, op, i2, val = int(m.group(1)), m.group(2), int(m.group(3)), float(m.group(4))
                sgn = 1.0 if op == "+" else -1.0
                eq_rows.append((1.0 + sgn, float(i1 - 1) + sgn * float(i2 - 1), val))
            if len(eq_rows) >= 2:
                sol = _solve_linear_system_gauss(
                    [[eq_rows[0][0], eq_rows[0][1]], [eq_rows[1][0], eq_rows[1][1]]],
                    [eq_rows[0][2], eq_rows[1][2]],
                )
                if sol is not None:
                    a1, d = sol
                    ans = None
                    if "공차" in q:
                        ans = d
                    else:
                        m_ask = re.search(r"a(\d+)\s*(?:의\s*값|은|는|\?)", qs)
                        if m_ask:
                            k_idx = int(m_ask.group(1))
                            ans = a1 + (k_idx - 1) * d
                    if ans is not None:
                        ck_match = _match_unique_real(ans, choices)
                        if not choices or ck_match is not None:
                            return _make_result(
                                answer_text=ck_match[1] if ck_match else _fmt_real(ans),
                                choice_key=ck_match[0] if ck_match else None,
                                confidence=0.96,
                                method_tag="GEO_ARITH_SEQUENCE",
                                explanation_ko=f"등차수열 (a1={_fmt_real(a1)}, d={_fmt_real(d)}) 좌표계 산출 = {_fmt_real(ans)}",
                                numeric_value=complex(ans, 0.0),
                            )
        return None

    # ------------------------------------------------------------------
    # 6) 다항식 나눗셈 연쇄 나머지 정리 (`f(x)=(x-a)Q(x)+r1`, `Q(b)=r2` -> `f(b)`)
    # ------------------------------------------------------------------
    def _try_poly_remainder_chain(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not ("나누" in q and "나머지" in q and "Q(" in q):
            return None
        qs = q.replace("–", "-").replace("−", "-")
        m1 = re.search(r"x\s*([+\-])\s*(\d+(?:\.\d+)?)\s*로\s*나누었?을?\s*때의?\s*몫이?\s*Q\(x\)이고\s*나머지가\s*(-?\d+(?:\.\d+)?)", qs)
        m2 = re.search(r"Q\(x\)를\s*x\s*([+\-])\s*(\d+(?:\.\d+)?)\s*로\s*나눈\s*나머지가\s*(-?\d+(?:\.\d+)?)", qs)
        m3 = re.search(r"f\(x\)를\s*x\s*([+\-])\s*(\d+(?:\.\d+)?)\s*로\s*나눈\s*나머지", qs)
        if not (m1 and m2 and m3):
            return None
        a = float(m1.group(2)) if m1.group(1) == "-" else -float(m1.group(2))
        r1 = float(m1.group(3))
        b = float(m2.group(2)) if m2.group(1) == "-" else -float(m2.group(2))
        r2 = float(m2.group(3))
        c = float(m3.group(2)) if m3.group(1) == "-" else -float(m3.group(2))
        if abs(b - c) > 1e-7:
            return None
        # 항등식 f(x) = (x - a)*Q(x) + r1 에 x = b 대입!
        ans = (b - a) * r2 + r1
        ck_match = _match_unique_real(ans, choices)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else _fmt_real(ans),
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.97,
            method_tag="GEO_POLY_REMAINDER_CHAIN",
            explanation_ko=f"나눗셈 항등식 f({int(b)})=({int(b)}-{int(a)})Q({int(b)})+{_fmt_real(r1)} = {_fmt_real(ans)}",
            numeric_value=complex(ans, 0.0),
        )

    # ------------------------------------------------------------------
    # 7) 이차함수 최솟값/최댓값 매개변수 (`y = x^2 - 2kx + k`, 최솟값이 -3)
    # ------------------------------------------------------------------
    def _try_quadratic_extremum_param(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not ("이차함수" in q and ("최솟값" in q or "최댓값" in q)):
            return None
        qs = q.replace("–", "-").replace("−", "-")
        m_eq = re.search(r"(?:y|f\(x\))\s*=\s*([^가-힣,\n]+)", qs)
        m_val = re.search(r"(?:최솟값|최댓값)이\s*(-?\d+(?:\.\d+)?)", qs)
        if not (m_eq and m_val):
            return None
        target_y = float(m_val.group(1))
        try:
            node = parse_geo_expr(_normalize_korean_math_expr(m_eq.group(1)))
        except Exception:
            return None
        pvars = node.variables() - {"x", "pi", "e"}
        if len(pvars) != 1:
            return None
        pvar = next(iter(pvars))

        def _vertex_y(pv: float) -> Optional[float]:
            def _ev(xv: float) -> float:
                return float(
                    node.eval_particle(
                        {"x": InfiniteStaffParticle.from_coord(xv), pvar: InfiniteStaffParticle.from_coord(pv)}
                    ).coord.real
                )
            f0, f1, fm1 = _ev(0.0), _ev(1.0), _ev(-1.0)
            a = (f1 + fm1 - 2.0 * f0) / 2.0
            b = (f1 - fm1) / 2.0
            c = f0
            if abs(a) < 1e-9:
                return None
            return c - (b * b) / (4.0 * a)

        roots = _find_roots_1d_fn(lambda pv: (_vertex_y(pv) or 1e9) - target_y, -30.0, 30.0)
        if not roots:
            return None
        if "합" in q:
            ans = sum(roots)
        elif "곱" in q:
            ans = math.prod(roots)
        else:
            ans = roots[0]
        ck_match = _match_unique_real(ans, choices)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else _fmt_real(ans),
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.96,
            method_tag="GEO_QUADRATIC_EXTREMUM",
            explanation_ko=f"이차함수 꼭짓점 y_v({pvar})={_fmt_real(target_y)} 좌표계 근 {[_fmt_real(r) for r in roots]} → {_fmt_real(ans)}",
            numeric_value=complex(ans, 0.0),
        )

    # ------------------------------------------------------------------
    # 8) 다항식 항등식 특수점 프로브 (`2x2+ax+4 = x(x-1)+b(x-1)(x-2)+cx(x-2)`)
    # ------------------------------------------------------------------
    def _try_poly_identity_special_points(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if "항등식" not in q:
            return None
        qs = q.replace("–", "-").replace("−", "-")
        m_eq = re.search(r"([0-9a-zA-Z\^\+\-\*\(\)\s]+=[0-9a-zA-Z\^\+\-\*\(\)\s]+)", qs)
        if not m_eq:
            return None
        lhs_s, rhs_s = _normalize_korean_math_expr(m_eq.group(1)).split("=", 1)
        try:
            diff_node = parse_geo_expr(f"({lhs_s}) - ({rhs_s})")
        except Exception:
            return None
        pvars = sorted(diff_node.variables() - {"x", "pi", "e"})
        if not (1 <= len(pvars) <= 4):
            return None

        # 미지 상수 pvars에 대해 선형인 경우 x = 0, 1, 2, -1, 3 특수점 프로브로 연립방정식 구축!
        sample_xs = [0.0, 1.0, 2.0, -1.0, 3.0][: len(pvars)]
        A_mat: List[List[float]] = []
        b_vec: List[float] = []
        zero_env_base = {v: InfiniteStaffParticle.from_coord(0.0) for v in pvars}
        for xv in sample_xs:
            env0 = dict(zero_env_base)
            env0["x"] = InfiniteStaffParticle.from_coord(xv)
            val0 = float(diff_node.eval_particle(env0).coord.real)
            row: List[float] = []
            for pv in pvars:
                env1 = dict(env0)
                env1[pv] = InfiniteStaffParticle.from_coord(1.0)
                val1 = float(diff_node.eval_particle(env1).coord.real)
                row.append(val1 - val0)
            A_mat.append(row)
            b_vec.append(-val0)

        sol = _solve_linear_system_gauss(A_mat, b_vec)
        if sol is None:
            return None
        param_map = dict(zip(pvars, sol))
        # 추가 점 x = 4에서 항등식 잔차 0 검증!
        chk_env = {k: InfiniteStaffParticle.from_coord(v) for k, v in param_map.items()}
        chk_env["x"] = InfiniteStaffParticle.from_coord(4.0)
        if abs(float(diff_node.eval_particle(chk_env).coord.real)) > 1e-4:
            return None

        # 질문이 요구하는 식(`abc`, `a+b+c`, `a+b` 등) 계산
        m_ask = re.search(r"([a-zA-Z0-9\+\-\*\s]+)\s*의\s*값", qs.split("항등식")[1])
        ans: Optional[float] = None
        if m_ask:
            ask_expr = _normalize_korean_math_expr(m_ask.group(1))
            try:
                anode = parse_geo_expr(ask_expr)
                if anode.variables().issubset(set(pvars)):
                    ans = float(anode.eval_particle({k: InfiniteStaffParticle.from_coord(v) for k, v in param_map.items()}).coord.real)
            except Exception:
                ans = None
        if ans is None:
            if "".join(pvars) in qs:
                ans = math.prod(sol)
            elif "+".join(pvars) in qs.replace(" ", ""):
                ans = sum(sol)
        if ans is None:
            return None

        ck_match = _match_unique_real(ans, choices)
        if choices and ck_match is None:
            return None
        p_str = ", ".join(f"{k}={_fmt_real(v)}" for k, v in param_map.items())
        return _make_result(
            answer_text=ck_match[1] if ck_match else _fmt_real(ans),
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.97,
            method_tag="GEO_POLY_IDENTITY_PROBE",
            explanation_ko=f"항등식 특수점 좌표 프로브({p_str}, x=4 잔차 0 검증) → {_fmt_real(ans)}",
            numeric_value=complex(ans, 0.0),
        )

    # ------------------------------------------------------------------
    # 9) 조합론: 같은 종류 묶음 구슬을 서로 다른 두 주머니에 빈 주머니 없도록 넣기
    # ------------------------------------------------------------------
    def _try_combinatorics_nonempty_bins(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not ("두 주머니" in q and "빈 주머니" in q and ("구별되지 않" in q or "같은 색" in q)):
            return None
        counts = [int(x) for x in re.findall(r"(\d+)\s*개", q)]
        if len(counts) < 2:
            return None
        # 각 색 i마다 주머니 A에 0..c_i개 선택 가능 -> 전체 ∏(c_i+1), 양쪽 빈 경우 2가지 제외!
        total = 1
        for c in counts:
            total *= (c + 1)
        ans = float(total - 2)
        ck_match = _match_unique_real(ans, choices)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else _fmt_real(ans),
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.96,
            method_tag="GEO_COMBO_NONEMPTY_2BINS",
            explanation_ko=f"색별 독립 선택 ∏(c_i+1) - 2 = {'×'.join(str(c+1) for c in counts)} - 2 = {int(ans)}",
            numeric_value=complex(ans, 0.0),
        )

    # ------------------------------------------------------------------
    # 10) 독립 시행 주사위 이산확률변수 평균 E(X) & 분산 V(X)
    # ------------------------------------------------------------------
    def _try_discrete_trials_mean_variance(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not ("주사위" in q and "E(X)" in q and "V(X)" in q):
            return None
        m_n = re.search(r"(\d+)\s*번\s*던", q)
        m_le = re.search(r"(\d+)\s*이하의?\s*눈이?\s*나오면\s*(-?\d+(?:\.\d+)?)\s*점", q)
        m_ge = re.search(r"(\d+)\s*이상의?\s*눈이?\s*나오면\s*(-?\d+(?:\.\d+)?)\s*점", q)
        if not (m_n and m_le and m_ge):
            return None
        n_trials = int(m_n.group(1))
        k_le, s1 = int(m_le.group(1)), float(m_le.group(2))
        k_ge, s2 = int(m_ge.group(1)), float(m_ge.group(2))
        if not (1 <= k_le < k_ge <= 6 and k_le + 1 == k_ge):
            return None
        p1 = k_le / 6.0
        p2 = (6 - k_le) / 6.0
        mu1 = p1 * s1 + p2 * s2
        var1 = p1 * (s1 - mu1) ** 2 + p2 * (s2 - mu1) ** 2
        ex = n_trials * mu1
        vx = n_trials * var1

        if choices:
            hits: List[Tuple[str, str]] = []
            for ch in choices:
                ct = str(ch.get("text", ""))
                me = re.search(r"E\(X\)\s*=\s*([0-9/\.\-]+)", ct)
                mv = re.search(r"V\(X\)\s*=\s*([0-9/\.\-]+)", ct)
                if me and mv:
                    ev = _parse_choice_num(me.group(1))
                    vv = _parse_choice_num(mv.group(1))
                    if ev is not None and vv is not None and abs(ev - ex) < 1e-3 and abs(vv - vx) < 1e-3:
                        hits.append((str(ch.get("key", "")), ct))
            if len(hits) == 1:
                return _make_result(
                    answer_text=hits[0][1],
                    choice_key=hits[0][0],
                    confidence=0.97,
                    method_tag="GEO_DISCRETE_EX_VX",
                    explanation_ko=f"독립 {n_trials}회 시행 E(X)={_fmt_real(ex)}, V(X)={_fmt_real(vx)}",
                )
        return None

    # ------------------------------------------------------------------
    # 11) 정규분포 합격 최저점수 Z-점수 컷오프 (`평균 μ, 표준편차 σ, P(0<=Z<=z)=p`)
    # ------------------------------------------------------------------
    def _try_normal_dist_cutoff(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not ("정규분포" in q and "평균" in q and "표준편차" in q):
            return None
        m_rec = re.search(r"(\d+)\s*명을?\s*모집", q)
        m_app = re.search(r"(\d+)\s*명이?\s*응시", q)
        m_mu = re.search(r"평균이?\s*(-?\d+(?:\.\d+)?)", q)
        m_sd = re.search(r"표준편차가?\s*(-?\d+(?:\.\d+)?)", q)
        if not (m_rec and m_app and m_mu and m_sd):
            return None
        rec, app = float(m_rec.group(1)), float(m_app.group(1))
        mu, sd = float(m_mu.group(1)), float(m_sd.group(1))
        if app <= 0 or rec <= 0 or rec >= app:
            return None
        tail = rec / app  # P(Z >= z) = 0.5 - P(0 <= Z <= z)
        target_p = abs(0.5 - tail)
        # 표준정규표 항목 파싱 (`P(0≤ Z ≤1) = 0.34`, ...)
        z_table = re.findall(r"P\(\s*0\s*[≤<=]+\s*Z\s*[≤<=]+\s*(\d+(?:\.\d+)?)\s*\)\s*=\s*(0\.\d+)", q)
        best_z: Optional[float] = None
        for zs, ps in z_table:
            if abs(float(ps) - target_p) < 0.015:
                best_z = float(zs)
                break
        if best_z is None:
            return None
        z_signed = best_z if tail <= 0.5 else -best_z
        ans = mu + z_signed * sd
        ck_match = _match_unique_real(ans, choices)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else f"{_fmt_real(ans)}점",
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.96,
            method_tag="GEO_NORMAL_Z_CUTOFF",
            explanation_ko=f"합격비율 {int(rec)}/{int(app)}={tail:.3f} → Z={z_signed:+.2f} → 최저점 {_fmt_real(mu)}+{z_signed:+.2f}×{_fmt_real(sd)}={_fmt_real(ans)}",
            numeric_value=complex(ans, 0.0),
        )

    # ------------------------------------------------------------------
    # 12) 공식 역산 수치 파동 프로브 (`V = (4/3)\pi r^3` -> `r in terms of V`)
    # ------------------------------------------------------------------
    def _try_formula_inversion_probe(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not choices:
            return None
        m_tar = re.search(
            r"(?:gives|express(?:es)?|represents?)\s+(?:the\s+\w+\s+)?\$?([A-Za-z])\$?\s+in\s+terms\s+of\s+(?:the\s+\w+\s+)?\$?([A-Za-z])\$?",
            q,
            flags=re.I,
        )
        if not m_tar:
            return None
        target_var, given_var = m_tar.group(1), m_tar.group(2)
        m_eq = re.search(rf"\$?{re.escape(given_var)}\s*=\s*([^$,\.\n]+)\$?", q)
        if not m_eq:
            return None
        try:
            fwd_node = parse_geo_expr(normalize_math_text(m_eq.group(1)))
        except Exception:
            return None
        if target_var not in fwd_node.variables():
            return None
        other_vars = sorted(fwd_node.variables() - {target_var, "pi", "e"})

        # 3개 양수 프로브 (t_val -> g_val)로 모든 선지 식을 수치 검증 (`0% eval()`!)
        probes = [1.5, 2.3, 3.7]
        hits: List[Tuple[str, str]] = []
        for ch in choices:
            ck = str(ch.get("key", ""))
            ct = str(ch.get("text", ""))
            rhs_c = re.sub(rf"^\$?\s*{re.escape(target_var)}\s*=\s*", "", ct).strip()
            try:
                c_node = parse_geo_expr(normalize_math_text(rhs_c))
            except Exception:
                continue
            if given_var not in c_node.variables():
                continue
            ok = True
            for idx_p, tv in enumerate(probes):
                env_fwd = {target_var: InfiniteStaffParticle.from_coord(tv)}
                for j, ov in enumerate(other_vars):
                    env_fwd[ov] = InfiniteStaffParticle.from_coord(1.7 + 0.6 * idx_p + 0.3 * j)
                try:
                    gv = fwd_node.eval_particle(env_fwd).coord
                    if abs(gv.imag) > 1e-6 or not math.isfinite(gv.real):
                        ok = False
                        break
                    env_inv = dict(env_fwd)
                    env_inv[given_var] = InfiniteStaffParticle.from_coord(gv.real)
                    env_inv.pop(target_var, None)
                    rec = c_node.eval_particle(env_inv).coord
                    if abs(rec.imag) > 1e-4 or abs(rec.real - tv) > 1e-3 * max(1.0, abs(tv)):
                        ok = False
                        break
                except Exception:
                    ok = False
                    break
            if ok:
                hits.append((ck, ct))

        if len(hits) == 1:
            return _make_result(
                answer_text=hits[0][1],
                choice_key=hits[0][0],
                confidence=0.97,
                method_tag="GEO_FORMULA_INVERT_PROBE",
                explanation_ko=f"3점 수치 파동 역산 프로브({target_var} ↔ {given_var}) 유일 일치",
            )
        return None

    # ------------------------------------------------------------------
    # 13) SAT 오차범위 신뢰구간 해석 (`p%` with margin of error `m%`)
    # ------------------------------------------------------------------
    def _try_sat_margin_of_error(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not choices or "margin of error" not in q.lower():
            return None
        m_p = re.search(r"(\d+(?:\.\d+)?)\s*\\?%", q)
        m_e = re.search(r"margin of error(?:\s+of)?\s*(?:is\s*)?(\d+(?:\.\d+)?)\s*\\?%", q, flags=re.I)
        if not (m_p and m_e):
            return None
        p_val, e_val = float(m_p.group(1)), float(m_e.group(1))
        lo, hi = p_val - e_val, p_val + e_val
        hits: List[Tuple[str, str]] = []
        for ch in choices:
            ct = str(ch.get("text", ""))
            cl = ct.lower()
            nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", ct)]
            has_bounds = any(abs(n - lo) < 0.15 for n in nums) and any(abs(n - hi) < 0.15 for n in nums)
            if has_bounds and ("plausible" in cl or "between" in cl) and "sure" not in cl:
                hits.append((str(ch.get("key", "")), ct))
        if len(hits) == 1:
            return _make_result(
                answer_text=hits[0][1],
                choice_key=hits[0][0],
                confidence=0.95,
                method_tag="GEO_SAT_MARGIN_OF_ERROR",
                explanation_ko=f"표본 비율 {p_val}% ± 오차범위 {e_val}% → 타당 신뢰구간 [{_fmt_real(lo)}%, {_fmt_real(hi)}%]",
            )
        return None

    # ------------------------------------------------------------------
    # 14) SAT 선형식 기울기·절편 물리적 해석 (`H = 1.88L + 32.01`)
    # ------------------------------------------------------------------
    def _try_sat_linear_slope_interpretation(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not choices or not re.search(r"meaning\s+of|best\s+interpretation|increases?\s+by", q, flags=re.I):
            return None
        m_lin = re.search(r"\b([A-Za-z])\s*=\s*(-?\d+(?:\.\d+)?)\s*([A-Za-z])\s*([+\-])\s*(\d+(?:\.\d+)?)", q.replace("$", ""))
        if not m_lin:
            return None
        dep_v, slope_s, ind_v, sign_s, int_s = m_lin.groups()
        slope_v = float(slope_s)
        # 질문이 기울기(`slope_s`)의 의미를 묻는지 확인
        if slope_s not in q.split("?")[-2 if "?" in q else -1] and f"increase of 1" not in q.lower():
            # 기울기 숫자가 질문 후반에 언급될 때만 작동
            if slope_s not in q[len(q) // 2 :]:
                return None

        # 종속변수·독립변수 영어 명사 추출 (예: `height H`, `length L`)
        def _var_noun(v: str) -> str:
            m = re.search(rf"([a-zA-Z]+)\s+\$?{re.escape(v)}\$?(?:,|\s|$)", q)
            return m.group(1).lower() if m else v.lower()

        dep_n = _var_noun(dep_v)
        ind_n = _var_noun(ind_v)
        if dep_n == ind_n or len(dep_n) < 3 or len(ind_n) < 3:
            return None

        hits: List[Tuple[str, str]] = []
        for ch in choices:
            ct = str(ch.get("text", ""))
            cl = ct.lower()
            # 기울기 의미: "increase in <dep_n> ... for each (one|1)-unit increase in <ind_n>"
            if ("increase" in cl or "decrease" in cl) and ("each" in cl or "per" in cl):
                p_dep = cl.find(dep_n)
                p_ind = cl.find(ind_n)
                p_each = cl.find("each") if "each" in cl else cl.find("per")
                if p_dep != -1 and p_ind != -1 and p_each != -1 and p_dep < p_each < p_ind:
                    if int_s not in cl:
                        hits.append((str(ch.get("key", "")), ct))
        if len(hits) == 1:
            return _make_result(
                answer_text=hits[0][1],
                choice_key=hits[0][0],
                confidence=0.94,
                method_tag="GEO_SAT_SLOPE_MEANING",
                explanation_ko=f"선형식 {dep_v}={slope_s}{ind_v}{sign_s}{int_s}의 기울기({slope_v}): {ind_n} 1단위 증가당 {dep_n} 변화율",
            )
        return None

    # ------------------------------------------------------------------
    # 15) SAT 함수 증가/감소 · 선형/지수 분류 (`double each year` -> increasing exponential)
    # ------------------------------------------------------------------
    def _try_sat_growth_classification(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not choices:
            return None
        # 선지들이 linear vs exponential 분류형인지 확인
        c_lows = [str(c.get("text", "")).lower() for c in choices]
        if not (any("linear" in c for c in c_lows) and any("exponential" in c for c in c_lows)):
            return None
        ql = q.lower()
        kind = None
        direction = None
        if any(k in ql for k in ("double", "triple", "half", "halved", "percent", "%")):
            kind = "exponential"
        elif any(k in ql for k in ("same number", "constant amount", "same amount")):
            kind = "linear"
        if any(k in ql for k in ("double", "triple", "increas", "grew", "grow", "more", "add")):
            direction = "increasing"
        elif any(k in ql for k in ("half", "halved", "decreas", "decay", "lose", "less", "fewer")):
            direction = "decreasing"
        if not (kind and direction):
            return None
        hits = [
            (str(c.get("key", "")), str(c.get("text", "")))
            for c, cl in zip(choices, c_lows)
            if kind in cl and direction in cl
        ]
        if len(hits) == 1:
            return _make_result(
                answer_text=hits[0][1],
                choice_key=hits[0][0],
                confidence=0.95,
                method_tag="GEO_SAT_GROWTH_CLASS",
                explanation_ko=f"변화율 구조 판별: {direction} {kind} 함수",
            )
        return None

    # ------------------------------------------------------------------
    # 16) SAT 배수 관계 문장 방정식 (`A is twice B; if 30 ... and x ... -> 2x = 30`)
    # ------------------------------------------------------------------
    def _try_sat_ratio_word_equation(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not choices:
            return None
        ql = q.lower()
        mult_map = {"twice": 2.0, "two times": 2.0, "three times": 3.0, "four times": 4.0, "half": 0.5}
        k_val = None
        for kw, mv in mult_map.items():
            if f"is {kw} the" in ql or f"was {kw} the" in ql:
                k_val = mv
                break
        if k_val is None:
            return None
        # `If 30 ... and x ...` 패턴: 첫 번째 양(A)=30, 두 번째 양(B)=x => A = k * B => k*x = 30
        m_if = re.search(r"if\s+(\d+(?:\.\d+)?)\b[^?]{10,120}\band\s+\$?([a-z])\$?\b", ql)
        if not m_if:
            return None
        a_num, b_var = float(m_if.group(1)), m_if.group(2)
        expected_b = a_num / k_val
        hits: List[Tuple[str, str]] = []
        for ch in choices:
            ct = str(ch.get("text", ""))
            if "=" not in ct:
                continue
            lhs, rhs = normalize_math_text(ct).split("=", 1)
            try:
                node = parse_geo_expr(f"({lhs})-({rhs})")
            except Exception:
                continue
            if node.variables() != {b_var}:
                continue
            res = float(node.eval_particle({b_var: InfiniteStaffParticle.from_coord(expected_b)}).coord.real)
            if abs(res) < 1e-5:
                hits.append((str(ch.get("key", "")), ct))
        if len(hits) == 1:
            return _make_result(
                answer_text=hits[0][1],
                choice_key=hits[0][0],
                confidence=0.95,
                method_tag="GEO_SAT_RATIO_EQ",
                explanation_ko=f"배수 관계 A={_fmt_real(k_val)}B ({_fmt_real(a_num)}={_fmt_real(k_val)}{b_var}) → {b_var}={_fmt_real(expected_b)} 유일 방정식 일치",
            )
        return None

    # ------------------------------------------------------------------
    # 17) SAT 백분율 증감 동일 결과 연립 (`X increased by 20%`, `Y decreased by 10%`, equal)
    # ------------------------------------------------------------------
    def _try_sat_percent_equal_chain(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        ql = q.lower()
        if not ("equal" in ql and "%" in q and ("increased by" in ql or "decreased by" in ql)):
            return None
        changes = re.findall(r"(increased|decreased)\s+by\s+\$?(\d+(?:\.\d+)?)\s*\\?%\$?", ql)
        if len(changes) != 2:
            return None
        f1 = 1.0 + float(changes[0][1]) / 100.0 if changes[0][0] == "increased" else 1.0 - float(changes[0][1]) / 100.0
        f2 = 1.0 + float(changes[1][1]) / 100.0 if changes[1][0] == "increased" else 1.0 - float(changes[1][1]) / 100.0
        # 기준 연도 값이 주어진 경우 (`was 120,000`)
        m_known = re.search(r"was\s+([\d,]+(?:\.\d+)?)", ql)
        if not m_known:
            return None
        known_val = float(m_known.group(1).replace(",", ""))
        # 두 개체 중 첫 번째가 주어졌으면 X*f1 = Y*f2 => Y = X*f1/f2 (반대면 X = Y*f2/f1)
        cand1 = known_val * f1 / f2
        cand2 = known_val * f2 / f1
        # 어느 쪽이 주어졌는지 `was <known>` 직전 텍스트의 X/Y 출현으로 판정
        before_known = q[: m_known.start()][-45:]
        ans = cand1 if ("X" in before_known and "Y" not in before_known[-12:]) else cand2
        ck_match = _match_unique_real(ans, choices, tol=1e-3)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else _fmt_real(ans),
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.95,
            method_tag="GEO_SAT_PERCENT_EQUAL",
            explanation_ko=f"백분율 보존 등식 ({f1:.2f}X = {f2:.2f}Y, 기준={_fmt_real(known_val)}) → {_fmt_real(ans)}",
            numeric_value=complex(ans, 0.0),
        )

    # ------------------------------------------------------------------
    # 18) SAT 설문 표 비율·여사건 확률 합 (`Never 31.3%`, `Rarely 24.3%`, ...)
    # ------------------------------------------------------------------
    def _try_sat_survey_table_probability(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if r"\begin{tabular}" not in q or "%" not in q:
            return None
        # 표 행에서 (라벨, 백분율) 쌍 추출
        pairs = re.findall(r"([A-Za-z][A-Za-z ]{1,25})\s*&\s*\$?\s*(\d+(?:\.\d+)?)\s*\\?%\s*\$?", q)
        if len(pairs) < 2:
            return None
        cat_pct: Dict[str, float] = {lbl.strip().lower(): float(p) for lbl, p in pairs}
        tail = q.split(r"\end{tabular}")[-1].lower()
        mentioned = [k for k in cat_pct if k in tail]
        if not mentioned:
            return None
        if "not" in tail or "neither" in tail or "other than" in tail:
            prob = max(0.0, (100.0 - sum(cat_pct[k] for k in mentioned)) / 100.0)
        else:
            prob = sum(cat_pct[k] for k in mentioned) / 100.0
        ck_match = _match_unique_real(prob, choices, tol=0.02)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else f"{prob:.2f}",
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.94,
            method_tag="GEO_SAT_SURVEY_PROB",
            explanation_ko=f"설문 표 비율 좌표 합산({', '.join(mentioned)}) → 확률 {prob:.3f}",
            numeric_value=complex(prob, 0.0),
        )

    # ==================================================================
    # Step 7.3 (축 B): 보편 수리·기하·미적분·조합·SAT 모델링 순수 좌표계 프리미티브 10종
    # (`0% eval()` · `0% sympy` · `0%` 외부 계산기 · `100%` 보편 교과 원리)
    # ==================================================================

    @staticmethod
    def _match_unique_real_flex(
        val: float,
        choices: Optional[Sequence[Dict[str, Any]]],
        tol: float = 1e-3,
    ) -> Optional[Tuple[str, str]]:
        r"""화폐 기호(`$120`, `\$120`), 쉼표(`1,200`), 단위(`원`, `시간`, `hours`, `mL`)를 허용해 유일 실수 선지를 대조한다."""
        direct = _match_unique_real(val, choices, tol=tol)
        if direct is not None:
            return direct
        if not choices:
            return None
        hits: List[Tuple[float, str, str]] = []
        for ch in choices:
            ck = str(ch.get("key", ""))
            ct = str(ch.get("text", ""))
            cleaned = re.sub(r"\\\$|\$|,|원|시간|분|개|명|cm|mL|ml|hours?|dollars?|percent|%", " ", ct, flags=re.I).strip()
            cv = _parse_choice_num(cleaned)
            if cv is None:
                m_f = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*", cleaned)
                if m_f and float(m_f.group(2)) != 0.0:
                    cv = float(m_f.group(1)) / float(m_f.group(2))
            if cv is None:
                continue
            err = abs(cv - val)
            scale = max(1.0, abs(val))
            if err <= tol * scale:
                hits.append((err, ck, ct))
        if not hits:
            return None
        hits.sort(key=lambda x: x[0])
        if len(hits) >= 2 and abs(hits[1][0] - hits[0][0]) <= 1e-6:
            return None
        return hits[0][1], hits[0][2]

    # ------------------------------------------------------------------
    # 19) `\begin{aligned}` 함수 균형 방정식 (`S(P) = D(P)`)
    # ------------------------------------------------------------------
    def _try_aligned_func_equilibrium(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        ql = q.lower()
        if not any(k in ql for k in ("equal to", "equilibrium", "same", "균형", "같아지는", "같을 때")):
            return None
        # `S(P) = ...` 와 `D(P) = ...` 형태 두 함수 추출 (`\begin{aligned}.& S(P)=... \\.& D(P)=... .\end{aligned}` 지원!)
        q_clean = re.sub(r"\\(?:begin|end)\{aligned\}|\\\\", "\n", q).replace("&", " ")
        fn_defs = re.findall(r"\b([A-Za-z])\s*\(\s*([A-Za-z])\s*\)\s*=\s*([^\n,;]+)", q_clean)
        if len(fn_defs) < 2:
            return None
        (fn1, v1, e1), (fn2, v2, e2) = fn_defs[0], fn_defs[1]
        if v1 != v2 or fn1 == fn2:
            return None
        e1_n = normalize_math_text(re.sub(r"[\.\s\$]+$", "", e1.strip()))
        e2_n = normalize_math_text(re.sub(r"[\.\s\$]+$", "", e2.strip()))
        try:
            n1 = parse_geo_expr(e1_n)
            n2 = parse_geo_expr(e2_n)
        except Exception:
            return None
        if not (n1.variables() <= {v1, "pi", "e"} and n2.variables() <= {v1, "pi", "e"}):
            return None

        def _diff(val: float) -> float:
            env = {v1: InfiniteStaffParticle.from_coord(val)}
            return float(n1.eval_particle(env).coord.real - n2.eval_particle(env).coord.real)

        # 선형 우선 정확 2점 프로브 -> 비선형이면 1D 줌
        f0, f1 = _diff(0.0), _diff(1.0)
        slope = f1 - f0
        roots: List[float] = []
        if abs(slope) > 1e-9:
            r = -f0 / slope
            if abs(_diff(r)) < 1e-5:
                roots = [r]
        if not roots:
            roots = _find_roots_1d_fn(_diff, -500.0, 500.0, steps=500)
        pos_roots = [r for r in roots if r > 0]
        r_star = pos_roots[0] if pos_roots else (roots[0] if roots else None)
        if r_star is None:
            return None

        # 질문이 독립변수(`price`, `P`)를 묻는지 함수값(`quantity`, `S(P)`)을 묻는지 마지막 질문 문장만 판별!
        q_before_qmark = ql.split("?")[0] if "?" in ql else ql
        tail = re.split(r"(?:\$\$|\\end\{aligned\}|\.\s+|\n)", q_before_qmark)[-1].strip()
        asks_val = (("quantity" in tail and "price" not in tail) or (f"{fn1.lower()}(" in tail and "price" not in tail))
        ans = float(n1.eval_particle({v1: InfiniteStaffParticle.from_coord(r_star)}).coord.real) if asks_val else r_star
        ck_match = self._match_unique_real_flex(ans, choices, tol=1e-3)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else _fmt_real(ans),
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.97,
            method_tag="GEO_FUNC_EQUILIBRIUM",
            explanation_ko=f"두 함수 {fn1}({v1})={fn2}({v1}) 좌표 교점 프로브 → {v1}={_fmt_real(r_star)}, 출력={_fmt_real(ans)}",
            numeric_value=complex(ans, 0.0),
        )

    # ------------------------------------------------------------------
    # 20) SAT 로마숫자(I / II / III) 선형 변화율(기울기) 진위 판정 (`C = (5/9)(F - 32)`)
    # ------------------------------------------------------------------
    def _try_roman_numeral_linear_claims(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not choices:
            return None
        c_lows = [str(c.get("text", "")).lower() for c in choices]
        if not any("i only" in cl or "i and ii" in cl for cl in c_lows):
            return None
        # 선형 관계식 추출 (`C = \frac{5}{9}(F - 32)` 등)
        m_eq = re.search(r"\$?\s*([A-Z])\s*=\s*([^\n$.?!]+)\$?", q)
        if not m_eq:
            return None
        dep_v, rhs_raw = m_eq.group(1), m_eq.group(2)
        try:
            rhs_node = parse_geo_expr(normalize_math_text(rhs_raw))
        except Exception:
            return None
        ind_vars = sorted(rhs_node.variables() - {"pi", "e"})
        if len(ind_vars) != 1:
            return None
        ind_v = ind_vars[0]
        # 3점 선형성 검증 + 기울기 m = d(dep_v)/d(ind_v) 측정
        y0 = float(rhs_node.eval_particle({ind_v: InfiniteStaffParticle.from_coord(0.0)}).coord.real)
        y1 = float(rhs_node.eval_particle({ind_v: InfiniteStaffParticle.from_coord(1.0)}).coord.real)
        y2 = float(rhs_node.eval_particle({ind_v: InfiniteStaffParticle.from_coord(2.0)}).coord.real)
        m_slope = y1 - y0
        if abs((y2 - y1) - m_slope) > 1e-5 or abs(m_slope) < 1e-9:
            return None

        # 각 변수의 영어 단위명 추출 (`$F$, measured in degrees Fahrenheit` / `degrees Celsius` 등)
        _generic_v = {"the", "where", "for", "and", "value", "letter", "temperature", "number", "amount", "quantity", "degrees", "measured", "variable"}

        def _var_label(v: str) -> str:
            m_after = re.search(
                rf"\$?{re.escape(v)}\$?\s*,?\s*(?:is|represents?|measured\s+in|in)\s+(?:the\s+)?(?:temperature\s+in\s+)?(?:degrees\s+)?([A-Za-z]{{4,}})",
                q,
                flags=re.I,
            )
            if m_after and m_after.group(1).lower() not in _generic_v:
                return m_after.group(1).lower()
            m_before = re.search(rf"([A-Za-z]{{4,}})\s*,?\s*\$?{re.escape(v)}\$?", q)
            if m_before and m_before.group(1).lower() not in _generic_v:
                return m_before.group(1).lower()
            return v.lower()

        dep_lbl = _var_label(dep_v)
        ind_lbl = _var_label(ind_v)
        if dep_lbl == ind_lbl:
            return None

        # 로마숫자 I., II., III. 문장 추출 (`?I.`, `.I.`, `\nI.` 모두 지원!)
        rom_matches = list(re.finditer(r"(?:^|[\n\s\?\.\)])(I{1,3})\.\s+", q))
        if len(rom_matches) < 2:
            return None
        truth_map: Dict[str, bool] = {}
        for idx, rm in enumerate(rom_matches):
            lbl = rm.group(1)
            start = rm.end()
            end = rom_matches[idx + 1].start() if idx + 1 < len(rom_matches) else len(q)
            body = q[start:end].split("Which of")[0].strip()
            bl = body.lower()
            # 분수 포함 숫자 2개 추출 (`\frac{5}{9}` 또는 `1.8` 또는 `1`)
            nums_raw = re.findall(r"\\d?frac\{(\d+(?:\.\d+)?)\}\{(\d+(?:\.\d+)?)\}|(\d+(?:\.\d+)?)", body)
            nums: List[float] = []
            for n1, n2, n3 in nums_raw:
                if n1 and n2:
                    nums.append(float(n1) / float(n2))
                elif n3:
                    nums.append(float(n3))
            if len(nums) < 2:
                return None
            d1, d2 = nums[0], nums[1]
            p_dep = bl.find(dep_lbl)
            p_ind = bl.find(ind_lbl)
            if p_dep == -1 or p_ind == -1:
                return None
            if p_ind < p_dep:
                # ind 변화 d1 -> dep 변화 d1 * m_slope
                truth_map[lbl] = abs(d1 * m_slope - d2) < 1e-2 * max(1.0, abs(d2))
            else:
                # dep 변화 d1 -> ind 변화 d1 / m_slope
                truth_map[lbl] = abs((d1 / m_slope) - d2) < 1e-2 * max(1.0, abs(d2))

        true_set = {k for k, v in truth_map.items() if v}
        hits: List[Tuple[str, str]] = []
        for ch in choices:
            ct = str(ch.get("text", ""))
            roms_in_ch = set(re.findall(r"\b(III|II|I)\b", ct))
            if not roms_in_ch and ("none" in ct.lower() or "neither" in ct.lower()):
                roms_in_ch = set()
            if roms_in_ch == true_set:
                hits.append((str(ch.get("key", "")), ct))
        if len(hits) == 1:
            return _make_result(
                answer_text=hits[0][1],
                choice_key=hits[0][0],
                confidence=0.97,
                method_tag="GEO_ROMAN_LINEAR_DELTA",
                explanation_ko=f"선형식 기울기 Δ{dep_v}/Δ{ind_v}={_fmt_real(m_slope)} 진위표({truth_map}) → {hits[0][1]}",
            )
        return None

    # ------------------------------------------------------------------
    # 21) 평행이동·상수배 일대일대응 역함수 대입 (`f(x+c) = k*g(x)`, `f^-1(a) = b`)
    # ------------------------------------------------------------------
    def _try_shifted_inverse_function(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not ("역함수" in q or "^{-1}" in q or "^-1" in q or "inverse" in q.lower()):
            return None
        qs = q.replace("–", "-").replace("−", "-").replace("×", "*").replace("·", "*")
        # 함수 관계식 `f(ax+b) = k g(cx+d)` 또는 `g(cx+d) = k f(ax+b)` 탐색
        m_rel = re.search(
            r"(-?\d*(?:\.\d+)?)?\s*([fgh])\s*\(\s*([^()]+)\s*\)\s*=\s*(-?\d+(?:\.\d+)?(?:/\d+)?)?\s*\*?\s*([fgh])\s*\(\s*([^()]+)\s*\)",
            qs,
        )
        if not m_rel:
            return None
        k1_s, fn1, arg1_s, k2_s, fn2, arg2_s = m_rel.groups()
        if fn1 == fn2:
            return None

        def _parse_lin_1d(expr: str) -> Optional[Tuple[float, float]]:
            try:
                nd = parse_geo_expr(_normalize_korean_math_expr(expr))
                if nd.variables() != {"x"}:
                    return None
                v0 = float(nd.eval_particle({"x": InfiniteStaffParticle.from_coord(0.0)}).coord.real)
                v1 = float(nd.eval_particle({"x": InfiniteStaffParticle.from_coord(1.0)}).coord.real)
                v2 = float(nd.eval_particle({"x": InfiniteStaffParticle.from_coord(2.0)}).coord.real)
                a = v1 - v0
                if abs((v2 - v1) - a) > 1e-5 or abs(a) < 1e-9:
                    return None
                return a, v0
            except Exception:
                return None

        lin1 = _parse_lin_1d(arg1_s)
        lin2 = _parse_lin_1d(arg2_s)
        if lin1 is None or lin2 is None:
            return None
        k1 = _parse_choice_num(k1_s) if k1_s and k1_s not in ("+", "-") else (-1.0 if k1_s == "-" else 1.0)
        k2 = _parse_choice_num(k2_s) if k2_s else 1.0
        if k1 is None or k2 is None or abs(k1) < 1e-9 or abs(k2) < 1e-9:
            return None

        # 주어진 역함수 조건 `f^-1(u) = v` 추출 (한국어 `f-1(2)=4` 및 LaTeX `f^{-1}(2)=4` 지원!)
        inv_given = re.findall(r"([fgh])\s*(?:\^\{?-1\}?|-1)\s*\(\s*(-?\d+(?:\.\d+)?(?:/\d+)?)\s*\)\s*=\s*(-?\d+(?:\.\d+)?(?:/\d+)?)", qs)
        inv_ask = re.findall(r"([fgh])\s*(?:\^\{?-1\}?|-1)\s*\(\s*(-?\d+(?:\.\d+)?(?:/\d+)?)\s*\)(?!\s*=)", qs)
        if not (inv_given and inv_ask):
            return None
        g_fn, u_s, v_s = inv_given[0]
        a_fn, w_s = inv_ask[-1]
        u_val, v_val, w_val = _parse_choice_num(u_s), _parse_choice_num(v_s), _parse_choice_num(w_s)
        if u_val is None or v_val is None or w_val is None:
            return None

        # fn1(a1*x + b1) * k1 = fn2(a2*x + b2) * k2
        a1, b1 = lin1
        a2, b2 = lin2
        ans: Optional[float] = None
        if g_fn == fn1 and a_fn == fn2:
            # fn1(v_val) = u_val -> a1*x + b1 = v_val -> x = (v_val - b1)/a1
            x_star = (v_val - b1) / a1
            out_fn2 = (k1 * u_val) / k2
            if abs(out_fn2 - w_val) < 1e-5:
                ans = a2 * x_star + b2
        elif g_fn == fn2 and a_fn == fn1:
            x_star = (v_val - b2) / a2
            out_fn1 = (k2 * u_val) / k1
            if abs(out_fn1 - w_val) < 1e-5:
                ans = a1 * x_star + b1
        if ans is None:
            return None

        ck_match = _match_unique_real(ans, choices)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else _fmt_real(ans),
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.97,
            method_tag="GEO_SHIFTED_INVERSE_FUNC",
            explanation_ko=f"평행이동 역함수 좌표 대입({g_fn}^-1({_fmt_real(u_val)})={_fmt_real(v_val)} → {a_fn}^-1({_fmt_real(w_val)})={_fmt_real(ans)})",
            numeric_value=complex(ans, 0.0),
        )

    # ------------------------------------------------------------------
    # 22) 원 밖의 점 `(0, a)`에서 원에 그은 두 접선이 서로 수직 (`|OP| = R*sqrt(2)`)
    # ------------------------------------------------------------------
    def _try_circle_perp_tangents(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not (("접선" in q and "수직" in q and "원" in q) or ("tangent" in q.lower() and "perpendicular" in q.lower() and "circle" in q.lower())):
            return None
        qs = q.replace("–", "-").replace("−", "-")
        m_pt = re.search(r"(?:점|point)\s*[A-Za-z]?\s*\(\s*([^,()]+)\s*,\s*([^,()]+)\s*\)", qs, flags=re.I)
        if not m_pt:
            return None
        px_s, py_s = m_pt.group(1).strip(), m_pt.group(2).strip()

        # 원의 방정식 `x^2 + y^2 + Dx + Ey + F = R^2` 탐지
        eq_cands = re.findall(r"[0-9a-zA-Z\^\+\-\*\(\)\s\.]+=[0-9a-zA-Z\^\+\-\*\(\)\s\.]+", qs)
        center_r: Optional[Tuple[float, float, float]] = None
        for eq in eq_cands:
            if "x" in eq and "y" in eq:
                lhs, rhs = _normalize_korean_math_expr(eq).split("=", 1)
                try:
                    nd = parse_geo_expr(f"({lhs}) - ({rhs})")
                except Exception:
                    continue
                if nd.variables() - {"pi", "e"} != {"x", "y"}:
                    continue
                # 2D 원 중심·반지름 좌표 프로브: F(x,y) = A*(x^2+y^2) + D*x + E*y + C
                def _ev2(xv: float, yv: float) -> float:
                    return float(nd.eval_particle({"x": InfiniteStaffParticle.from_coord(xv), "y": InfiniteStaffParticle.from_coord(yv)}).coord.real)

                c00 = _ev2(0.0, 0.0)
                ax = 0.5 * (_ev2(1.0, 0.0) + _ev2(-1.0, 0.0) - 2.0 * c00)
                ay = 0.5 * (_ev2(0.0, 1.0) + _ev2(0.0, -1.0) - 2.0 * c00)
                if abs(ax) < 1e-8 or abs(ax - ay) > 1e-5:
                    continue
                d_co = 0.5 * (_ev2(1.0, 0.0) - _ev2(-1.0, 0.0)) / ax
                e_co = 0.5 * (_ev2(0.0, 1.0) - _ev2(0.0, -1.0)) / ax
                c_co = c00 / ax
                h, k = -0.5 * d_co, -0.5 * e_co
                r2 = h * h + k * k - c_co
                if r2 > 1e-8:
                    center_r = (h, k, math.sqrt(r2))
                    break
        if center_r is None:
            return None
        h, k, radius = center_r

        try:
            nx = parse_geo_expr(_normalize_korean_math_expr(px_s))
            ny = parse_geo_expr(_normalize_korean_math_expr(py_s))
        except Exception:
            return None
        pvars = sorted((nx.variables() | ny.variables()) - {"pi", "e"})
        if len(pvars) != 1:
            return None
        var = pvars[0]

        # 준원(Director Circle) 정리: 두 접선이 수직 <=> |OP|^2 = 2 * R^2
        def _dir_eq(v: float) -> float:
            env = {var: InfiniteStaffParticle.from_coord(v)}
            xv = float(nx.eval_particle(env).coord.real)
            yv = float(ny.eval_particle(env).coord.real)
            return (xv - h) ** 2 + (yv - k) ** 2 - 2.0 * (radius ** 2)

        roots = _find_roots_1d_fn(_dir_eq, -60.0, 60.0, steps=400)
        if not roots:
            return None
        if "양수" in qs or "positive" in qs.lower() or f"{var}>0" in qs.replace(" ", ""):
            pos = [r for r in roots if r > 1e-6]
            if not pos:
                return None
            ans = pos[0]
        elif "합" in qs:
            ans = sum(roots)
        elif "곱" in qs:
            ans = math.prod(roots)
        else:
            ans = roots[-1]

        ck_match = _match_unique_real(ans, choices, tol=1e-3)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else _fmt_real(ans),
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.97,
            method_tag="GEO_CIRCLE_PERP_TANGENTS",
            explanation_ko=f"원 중심({_fmt_real(h)},{_fmt_real(k)}), 반지름 R={_fmt_real(radius)} → 수직 접선 준원 조건 |OP|=R√2 → {var}={_fmt_real(ans)}",
            numeric_value=complex(ans, 0.0),
        )

    # ------------------------------------------------------------------
    # 23) 삼차함수 실수 전체 단조증가/단조감소 조건 (`f'(x)` 판별식 D <= 0)
    # ------------------------------------------------------------------
    def _try_cubic_global_monotonicity(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        qs = q.replace("–", "-").replace("−", "-")
        # 단조 조건 확인: `x1 < x2` -> `f(x1) > f(x2)` (감소) 또는 `f(x1) < f(x2)` (증가) 또는 `역함수가 존재`
        is_dec = bool(re.search(r"f\s*\(\s*x_?1\s*\)\s*>\s*f\s*\(\s*x_?2\s*\)", qs)) or "감소" in qs
        is_inc = bool(re.search(r"f\s*\(\s*x_?1\s*\)\s*<\s*f\s*\(\s*x_?2\s*\)", qs)) or "증가" in qs or bool(re.search(r"역함수가\s*존재", qs))
        if not (is_dec or is_inc):
            return None
        m_fx = re.search(r"f\s*\(\s*x\s*\)\s*=\s*([^,\n가-힣]+)", qs)
        if not m_fx:
            return None
        expr_s = _normalize_korean_math_expr(m_fx.group(1).strip().rstrip("."))
        try:
            node = parse_geo_expr(expr_s)
        except Exception:
            return None
        pvars = sorted(node.variables() - {"x", "pi", "e"})
        if len(pvars) != 1 or "x" not in node.variables():
            return None
        pvar = pvars[0]

        # 4점 좌표 보간으로 임의의 매개변수 p에서 삼차 다항식 계수 (c3, c2, c1, c0) 추출!
        def _cubic_coeffs(pv: float) -> Tuple[float, float, float, float]:
            def _ev(xv: float) -> float:
                return float(node.eval_particle({"x": InfiniteStaffParticle.from_coord(xv), pvar: InfiniteStaffParticle.from_coord(pv)}).coord.real)

            y0, y1, ym1, y2 = _ev(0.0), _ev(1.0), _ev(-1.0), _ev(2.0)
            c0 = y0
            c2 = 0.5 * (y1 + ym1 - 2.0 * c0)
            # y2 - c0 - 4*c2 = 8*c3 + 2*c1, y1 - ym1 = 2*c3 + 2*c1 => 6*c3 = (y2 - c0 - 4*c2) - (y1 - ym1)
            c3 = ((y2 - c0 - 4.0 * c2) - (y1 - ym1)) / 6.0
            c1 = 0.5 * (y1 - ym1) - c3
            return c3, c2, c1, c0

        c3_0, _, _, _ = _cubic_coeffs(0.0)
        if abs(c3_0) < 1e-8:
            return None
        # 부호 검증: 감소면 c3 < 0, 증가면 c3 > 0 (역함수 존재는 부호 무관)
        if is_dec and not is_inc and c3_0 > 0:
            return None
        if is_inc and not is_dec and "역함수" not in qs and c3_0 < 0:
            return None

        # f'(x) = 3*c3*x^2 + 2*c2*x + c1 의 판별식 / 4 = c2^2 - 3*c3*c1 <= 0
        def _disc_quarter(pv: float) -> float:
            c3, c2, c1, _ = _cubic_coeffs(pv)
            return c2 * c2 - 3.0 * c3 * c1

        # 정수 후보 스캔 (보편 실수 경계 근과 결합)
        roots = _find_roots_1d_fn(_disc_quarter, -100.0, 100.0, steps=500)
        valid_ints = [k for k in range(-60, 61) if _disc_quarter(float(k)) <= 1e-6]
        if not valid_ints:
            return None
        if "최댓값" in qs or "최대" in qs or "maximum" in qs.lower() or "greatest" in qs.lower():
            ans = float(max(valid_ints)) if "정수" in qs or "자연수" in qs else (max(roots) if roots else float(max(valid_ints)))
        elif "최솟값" in qs or "최소" in qs or "minimum" in qs.lower() or "least" in qs.lower():
            ans = float(min(valid_ints)) if "정수" in qs or "자연수" in qs else (min(roots) if roots else float(min(valid_ints)))
        elif "개수" in qs:
            ans = float(len(valid_ints))
        else:
            return None

        ck_match = _match_unique_real(ans, choices)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else _fmt_real(ans),
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.97,
            method_tag="GEO_CUBIC_MONOTONICITY",
            explanation_ko=f"삼차함수 도함수 판별식 D/4({pvar})=c2²-3c3c1 ≤ 0 좌표 구간 경계 {[round(r,2) for r in roots]} → {_fmt_real(ans)}",
            numeric_value=complex(ans, 0.0),
        )

    # ------------------------------------------------------------------
    # 24) 곡선 밖의 점 `(x0, y0)`에서 다항곡선 `y = f(x)`에 그은 접선 기울기·절편
    # ------------------------------------------------------------------
    def _try_external_point_curve_tangent(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not (("접선" in q and "곡선" in q) or ("tangent" in q.lower() and "curve" in q.lower())):
            return None
        qs = q.replace("–", "-").replace("−", "-")
        m_pt = re.search(r"(?:점|point)\s*[A-Za-z]?\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", qs, flags=re.I)
        m_fx = re.search(r"(?:y|f\s*\(\s*x\s*\))\s*=\s*([0-9a-zA-Z\^\+\-\*\(\)\s\.]+)", qs)
        if not (m_pt and m_fx):
            return None
        x0, y0 = float(m_pt.group(1)), float(m_pt.group(2))
        expr_s = _normalize_korean_math_expr(m_fx.group(1).strip().rstrip("."))
        try:
            node = parse_geo_expr(expr_s)
        except Exception:
            return None
        if node.variables() - {"pi", "e"} != {"x"}:
            return None

        def _f(t: float) -> float:
            return float(node.eval_particle({"x": InfiniteStaffParticle.from_coord(t)}).coord.real)

        def _df(t: float) -> float:
            h = 1e-4
            return (_f(t + h) - _f(t - h)) / (2.0 * h)

        # 접점 t 방정식: f'(t) * (x0 - t) + f(t) - y0 = 0
        roots_t = _find_roots_1d_fn(lambda t: _df(t) * (x0 - t) + _f(t) - y0, -25.0, 25.0, steps=400)
        if not roots_t:
            return None
        # 곡선 위의 점 자체(t == x0)이면서 질문이 "곡선 밖/그은 접선"일 때는 t != x0 우선 (단, 근이 1개면 그대로 사용)
        ext_t = [t for t in roots_t if abs(t - x0) > 1e-3] if abs(_f(x0) - y0) > 1e-4 else roots_t
        use_t = ext_t or roots_t
        if "기울기" in qs or "slope" in qs.lower():
            vals = [_df(t) for t in use_t]
        elif "y절편" in qs or "y-intercept" in qs.lower():
            vals = [_f(t) - t * _df(t) for t in use_t]
        else:
            return None

        if "합" in qs:
            ans = sum(vals)
        elif "곱" in qs:
            ans = math.prod(vals)
        elif len(vals) == 1:
            ans = vals[0]
        else:
            # 선택지 중 유일 일치하는 접선 값 확인
            matched_cands = [v for v in vals if _match_unique_real(v, choices, tol=1e-3) is not None]
            if len(matched_cands) == 1:
                ans = matched_cands[0]
            else:
                return None

        ck_match = _match_unique_real(ans, choices, tol=1e-3)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else _fmt_real(ans),
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.97,
            method_tag="GEO_EXTERNAL_CURVE_TANGENT",
            explanation_ko=f"외부점({_fmt_real(x0)},{_fmt_real(y0)}) 접선 조건 f'(t)(x0-t)+f(t)=y0 → 접점 t={[round(t,2) for t in use_t]} → {_fmt_real(ans)}",
            numeric_value=complex(ans, 0.0),
        )

    # ------------------------------------------------------------------
    # 25) 등비수열 사이 항 곱 & 소인수분해 (`a0, a1, ..., ak, b` -> `(a0*b)^(k/2)`)
    # ------------------------------------------------------------------
    def _try_geom_seq_middle_product(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if "등비수열" not in q:
            return None
        qs = q.replace("–", "-").replace("−", "-").replace("×", "*")
        # 패턴 A: `두 수 2와 12 사이에 k개의 양수` / 패턴 B: `등비수열 2, a1, a2, a3, a4, 36`
        m_bet = re.search(r"(\d+(?:\.\d+)?)\s*(?:와|과)\s*(\d+(?:\.\d+)?)\s*사이에\s*(\d+)\s*개의", qs)
        if m_bet:
            a0, b_end, k_cnt = float(m_bet.group(1)), float(m_bet.group(2)), int(m_bet.group(3))
        else:
            m_seq = re.search(r"등비수열\s*(\d+(?:\.\d+)?)\s*,\s*((?:a_?\d+\s*,\s*)+)\s*(\d+(?:\.\d+)?)", qs)
            if not m_seq:
                return None
            a0, b_end = float(m_seq.group(1)), float(m_seq.group(3))
            k_cnt = len(re.findall(r"a_?\d+", m_seq.group(2)))
        if a0 <= 0 or b_end <= 0 or k_cnt < 1:
            return None
        # 등비수열 대칭곱 원리: a1*a2*...*ak = (a0 * b_end)^(k/2)
        prod_val = (a0 * b_end) ** (k_cnt / 2.0)

        # 소인수분해 지수합 (`2^m * 3^n` 또는 `2m*3n` 일 때 `m+n`) 확인
        m_pf = re.search(r"2\s*\^?\s*([a-z])\s*\*?\s*3\s*\^?\s*([a-z])", qs)
        if m_pf and abs(prod_val - round(prod_val)) < 1e-4:
            rem = int(round(prod_val))
            e2, e3 = 0, 0
            while rem > 0 and rem % 2 == 0:
                rem //= 2
                e2 += 1
            while rem > 0 and rem % 3 == 0:
                rem //= 3
                e3 += 1
            if rem == 1:
                v1, v2 = m_pf.group(1), m_pf.group(2)
                if f"{v1}+{v2}" in qs.replace(" ", ""):
                    ans = float(e2 + e3)
                elif f"{v1}*{v2}" in qs.replace(" ", "") or f"{v1}{v2}" in qs.replace(" ", ""):
                    ans = float(e2 * e3)
                else:
                    ans = float(e2 + e3)
                ck_match = _match_unique_real(ans, choices)
                if not choices or ck_match is not None:
                    return _make_result(
                        answer_text=ck_match[1] if ck_match else _fmt_real(ans),
                        choice_key=ck_match[0] if ck_match else None,
                        confidence=0.97,
                        method_tag="GEO_GEOM_SEQ_MIDDLE_PROD",
                        explanation_ko=f"등비수열 대칭곱 ({_fmt_real(a0)}×{_fmt_real(b_end)})^({k_cnt}/2) = 2^{e2}×3^{e3} → {_fmt_real(ans)}",
                        numeric_value=complex(ans, 0.0),
                    )

        ck_match = _match_unique_real(prod_val, choices, tol=1e-3)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else _fmt_real(prod_val),
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.96,
            method_tag="GEO_GEOM_SEQ_MIDDLE_PROD",
            explanation_ko=f"등비수열 대칭곱 ({_fmt_real(a0)}×{_fmt_real(b_end)})^({k_cnt}/2) = {_fmt_real(prod_val)}",
            numeric_value=complex(prod_val, 0.0),
        )

    # ------------------------------------------------------------------
    # 26) `1..N` 공 꺼내기 홀짝 확률 (모두 짝수이거나 모두 홀수 / 합·곱의 홀짝)
    # ------------------------------------------------------------------
    def _try_ball_parity_probability(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not ("확률" in q and ("짝수" in q or "홀수" in q)):
            return None
        m_n = re.search(r"1\s*부터\s*(\d+)\s*까지", q)
        if not m_n:
            return None
        n_total = int(m_n.group(1))
        m_k = re.search(r"(\d+)\s*개의?\s*공을?\s*(?:임의로\s*)?(?:동시에\s*)?꺼", q)
        k_draw = int(m_k.group(1)) if m_k else 2
        if not (2 <= k_draw <= n_total <= 500):
            return None
        n_even = n_total // 2
        n_odd = n_total - n_even
        denom = math.comb(n_total, k_draw)
        if denom <= 0:
            return None

        if ("모두 짝수" in q and "모두 홀수" in q) or ("합이 짝수" in q and k_draw == 2):
            num = math.comb(n_even, k_draw) + math.comb(n_odd, k_draw)
            desc = "모두 짝수 또는 모두 홀수"
        elif "합이 홀수" in q and k_draw == 2:
            num = n_even * n_odd
            desc = "합이 홀수"
        elif "곱이 짝수" in q:
            num = denom - math.comb(n_odd, k_draw)
            desc = "곱이 짝수(1 - 모두 홀수)"
        elif "곱이 홀수" in q or "모두 홀수" in q:
            num = math.comb(n_odd, k_draw)
            desc = "모두 홀수"
        elif "모두 짝수" in q:
            num = math.comb(n_even, k_draw)
            desc = "모두 짝수"
        else:
            return None

        prob = num / denom
        ck_match = _match_unique_real(prob, choices, tol=1e-4)
        if choices and ck_match is None:
            return None
        g = math.gcd(num, denom)
        return _make_result(
            answer_text=ck_match[1] if ck_match else f"{num//g}/{denom//g}",
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.97,
            method_tag="GEO_BALL_PARITY_PROB",
            explanation_ko=f"1..{n_total} 중 {k_draw}개 추출 {desc} 확률 = {num}/{denom} = {num//g}/{denom//g}",
            numeric_value=complex(prob, 0.0),
        )

    # ------------------------------------------------------------------
    # 27) 유한집합 함수 개수 및 전사·단조함수 조건부 확률 (`치역과 공역이 같` + `f(i)<=f(j)`)
    # ------------------------------------------------------------------
    def _try_surjective_monotone_func_prob(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not ("함수" in q and "{" in q and "}" in q):
            return None
        # 두 유한집합 원소 개수 파싱: `{1, 2, 3, 4, 5}` 형태
        sets_found = re.findall(r"\{\s*([0-9,\s]+)\s*\}", q)
        if len(sets_found) < 2:
            return None
        elems1 = [int(x) for x in re.findall(r"\d+", sets_found[0])]
        elems2 = [int(x) for x in re.findall(r"\d+", sets_found[1])]
        m, n = len(elems1), len(elems2)
        if not (1 <= n <= 12 and 1 <= m <= 12):
            return None

        is_surj = ("치역과 공역이 같" in q) or ("치역이 공역과 같" in q)
        is_nondec = bool(re.search(r"f\s*\([^)]+\)\s*[≤<=]+\s*f\s*\([^)]+\)", q))
        is_strict = bool(re.search(r"f\s*\([^)]+\)\s*<\s*f\s*\([^)]+\)", q)) and not is_nondec
        if not (is_surj or is_nondec or is_strict):
            return None

        # 포함-배제 원리: 전사함수 총수 S(m, n) = sum_{j=0..n} (-1)^j * C(n, j) * (n-j)^m
        surj_total = sum(((-1) ** j) * math.comb(n, j) * ((n - j) ** m) for j in range(n + 1)) if m >= n else 0
        # 단조 비감소 전사함수 수: 중복조합 H(n, m-n) = C(m-1, n-1)
        surj_monotone = math.comb(m - 1, n - 1) if m >= n else 0

        if "확률" in q:
            if is_surj and is_nondec and surj_total > 0:
                num, den = surj_monotone, surj_total
            elif is_nondec and not is_surj:
                num, den = math.comb(n + m - 1, m), n ** m
            elif is_strict and n >= m:
                num, den = math.comb(n, m), n ** m
            elif is_surj and not is_nondec:
                num, den = surj_total, n ** m
            else:
                return None
            val = num / den
            g = math.gcd(num, den)
            desc = f"{num}/{den} = {num//g}/{den//g}"
        else:
            if is_surj and is_nondec:
                val = float(surj_monotone)
                desc = f"C({m-1},{n-1}) = {surj_monotone}"
            elif is_surj:
                val = float(surj_total)
                desc = f"전사함수 포함배제 = {surj_total}"
            elif is_nondec:
                val = float(math.comb(n + m - 1, m))
                desc = f"중복조합 H({n},{m}) = {int(val)}"
            elif is_strict and n >= m:
                val = float(math.comb(n, m))
                desc = f"순증가 C({n},{m}) = {int(val)}"
            else:
                return None

        ck_match = _match_unique_real(val, choices, tol=1e-4)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else _fmt_real(val),
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.97,
            method_tag="GEO_FINITE_FUNC_COMB_PROB",
            explanation_ko=f"유한집합(|X|={m}, |Y|={n}) 함수 조합·포함배제 원리 → {desc}",
            numeric_value=complex(val, 0.0),
        )

    # ------------------------------------------------------------------
    # 28) 잉여·부족 배분 방정식 · 구간 시급 · 다열 표 비례 스케일링 · 선형 y절편 해석
    # ------------------------------------------------------------------
    def _try_two_scenario_distribution_and_table_scale(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        ql = q.lower()

        # (28a) 잉여·부족 2-시나리오 배분 (두 어순 모두 지원: `gives 3 mL to each` & `gives each student 3 mL`)
        if ("left over" in ql or "남고" in q) and ("additional" in ql or "more" in ql or "부족" in q):
            m1 = re.search(r"(?:gives?|distributes?)\s+(\d+(?:\.\d+)?)\b[^.?!]{1,45}?to\s+each[^.?!]{0,80}?(\d+(?:\.\d+)?)\b[^.?!]{0,30}?left\s+over", ql)
            if not m1:
                m1 = re.search(r"(?:gives?|distributes?)\s+each\s+[a-z]+\s+(\d+(?:\.\d+)?)\b[^.?!]{0,80}?(\d+(?:\.\d+)?)\b[^.?!]{0,30}?left\s+over", ql)
            m2 = re.search(r"give\s+(\d+(?:\.\d+)?)\b[^.?!]{1,45}?to\s+each[^.?!]{0,80}?(?:additional|more)\s+(\d+(?:\.\d+)?)", ql)
            if not m2:
                m2 = re.search(r"give\s+each\s+[a-z]+\s+(\d+(?:\.\d+)?)\b[^.?!]{0,80}?(?:additional|more)\s+(\d+(?:\.\d+)?)", ql)
            if m1 and m2:
                c1, r1 = float(m1.group(1)), float(m1.group(2))
                c2, r2 = float(m2.group(1)), float(m2.group(2))
                if abs(c2 - c1) > 1e-9:
                    n_rec = (r1 + r2) / (c2 - c1)
                    if n_rec > 0:
                        total_amt = c1 * n_rec + r1
                        tail = re.split(r"(?:\.\s+|\n)", ql.split("?")[0])[-1] if "?" in ql else ql[-100:]
                        ans = total_amt if ("total" in tail or "solution" in tail or "milliliters" in tail) and "how many students" not in tail else n_rec
                        ck_match = self._match_unique_real_flex(ans, choices, tol=1e-3)
                        if not choices or ck_match is not None:
                            return _make_result(
                                answer_text=ck_match[1] if ck_match else _fmt_real(ans),
                                choice_key=ck_match[0] if ck_match else None,
                                confidence=0.97,
                                method_tag="GEO_SURPLUS_DEFICIT_BALANCE",
                                explanation_ko=f"잉여·부족 보존 등식 {c1}N+{r1}={c2}N-{r2} → N={_fmt_real(n_rec)}, 총량={_fmt_real(total_amt)}",
                                numeric_value=complex(ans, 0.0),
                            )

        # (28b) 구간 시급 선형 모델 (`$\$ 8$ per hour for the first 10 hours ... $\$ 10$ per hour for the rest/each additional`)
        if "per hour" in ql and ("additional hour" in ql or "overtime" in ql or "rest of the week" in ql):
            ql_nodollar = re.sub(r"\\\$|\$", " ", ql)
            m_w = re.search(
                r"\b(\d+(?:\.\d+)?)\s+per\s+hour\s+for\s+the\s+first\s+(\d+(?:\.\d+)?)\s+hours?[^?]{0,140}?\b(\d+(?:\.\d+)?)\s+per\s+hour\s+for\s+(?:each\s+additional|the\s+rest)",
                ql_nodollar,
            )
            if m_w:
                r1, h0, r2 = float(m_w.group(1)), float(m_w.group(2)), float(m_w.group(3))
                # 세후/저축 비율(`saves 90% of his earnings ... at least $270`) 또는 직접 총액 지원!
                m_save = re.search(r"saves?\s+(\d+(?:\.\d+)?)\s*\\?%[^?]{0,120}?(?:at\s+least|save)\s*(\d+(?:,\d{3})*(?:\.\d+)?)", ql_nodollar)
                m_tot = re.search(r"(?:earned|made|paid|total\s+of)\s*(\d+(?:,\d{3})*(?:\.\d+)?)", ql_nodollar)
                tot_pay: Optional[float] = None
                if m_save:
                    pct_s, goal_s = float(m_save.group(1)) / 100.0, float(m_save.group(2).replace(",", ""))
                    if pct_s > 0:
                        tot_pay = goal_s / pct_s
                elif m_tot:
                    tot_pay = float(m_tot.group(1).replace(",", ""))
                if tot_pay is not None and tot_pay >= r1 * h0:
                    extra_h = (tot_pay - r1 * h0) / max(1e-9, r2)
                    tail_w = re.split(r"(?:\.\s+|\n)", ql_nodollar.split("?")[0])[-1] if "?" in ql_nodollar else ql_nodollar[-120:]
                    asks_rest = ("additional" in tail_w or "rest of the week" in tail_w or "at least" in tail_w) and "total" not in tail_w
                    ans = math.ceil(extra_h - 1e-9) if ("least" in tail_w and asks_rest) else (extra_h if asks_rest else (h0 + extra_h))
                    ck_match = self._match_unique_real_flex(ans, choices, tol=1e-3)
                    if not choices or ck_match is not None:
                        return _make_result(
                            answer_text=ck_match[1] if ck_match else _fmt_real(ans),
                            choice_key=ck_match[0] if ck_match else None,
                            confidence=0.96,
                            method_tag="GEO_PIECEWISE_HOURLY_RATE",
                            explanation_ko=f"구간 시급 방정식 {r1}×{h0}+{r2}×Δh={_fmt_real(tot_pay)} → {_fmt_real(ans)}",
                            numeric_value=complex(ans, 0.0),
                        )

        # (28c) 다열 표 선형 비례 스케일링 (`W = m*g` 행성 중력 표 등, `\hline.Mercury` & `\\` 행 경계 정제!)
        if r"\begin{tabular}" in q and any(k in ql for k in ("weight", "gravity", "acceleration", "proportional", "table above")):
            tab_clean = re.sub(r"\\(?:hline|cline\{[^}]*\}|textbf|textit|mathrm)\b", "\n", q).replace(r"\\", "\n")
            tab_pairs_exact: List[Tuple[str, str]] = []
            for ln in tab_clean.splitlines():
                ln_c = ln.strip(" .|}")
                mp = re.search(r"([A-Za-z][A-Za-z ]{1,22})\s*&\s*\$?\s*(\d+(?:\.\d+)?)\s*\$?", ln_c)
                if mp:
                    tab_pairs_exact.append((mp.group(1), mp.group(2)))
            if len(tab_pairs_exact) >= 3:
                row_map = {k.strip().lower(): float(v) for k, v in tab_pairs_exact}
                tail = q.split(r"\end{tabular}")[-1]
                tail_low = tail.lower()
                mentioned = [(tail_low.find(name), name, gval) for name, gval in row_map.items() if name in tail_low]
                mentioned.sort(key=lambda x: x[0])
                m_num = re.search(r"(\d+(?:\.\d+)?)\s*(?:newtons|n\b|pounds|kg|meters|years)", tail_low)
                if len(mentioned) >= 2 and m_num:
                    known_w = float(m_num.group(1))
                    num_pos = m_num.start()
                    base_row = min(mentioned, key=lambda x: abs(x[0] - num_pos))
                    other_rows = [x for x in mentioned if x[1] != base_row[1]]
                    if other_rows and base_row[2] > 1e-9:
                        target_row = other_rows[0]
                        ans = known_w * (target_row[2] / base_row[2])
                        ck_match = self._match_unique_real_flex(ans, choices, tol=0.02)
                        if not choices or ck_match is not None:
                            return _make_result(
                                answer_text=ck_match[1] if ck_match else _fmt_real(ans),
                                choice_key=ck_match[0] if ck_match else None,
                                confidence=0.95,
                                method_tag="GEO_TABLE_LINEAR_PROPORTION",
                                explanation_ko=f"표 비례 스케일링 {known_w} × ({target_row[1]}:{target_row[2]} / {base_row[1]}:{base_row[2]}) = {_fmt_real(ans)}",
                                numeric_value=complex(ans, 0.0),
                            )

        # (28d) SAT 선형식 y-절편 의미 해석 (`y = 0.56x + 27.2`, asking for meaning of `27.2`)
        if choices and any(k in ql for k in ("meaning of", "best interpretation", "represents")):
            m_lin = re.search(r"\b([A-Za-z])\s*=\s*(-?\d+(?:\.\d+)?)\s*([A-Za-z])\s*([+\-])\s*(\d+(?:\.\d+)?)", q.replace("$", ""))
            if m_lin:
                dep_v, slope_s, ind_v, sign_s, int_s = m_lin.groups()
                tail_q = q[len(q) // 2 :]
                if int_s in tail_q and slope_s not in tail_q:
                    hits: List[Tuple[str, str]] = []
                    for ch in choices:
                        ct = str(ch.get("text", ""))
                        cl = ct.lower()
                        # y절편 의미: 초기값/기준연도/x=0일 때의 추정값 ("when x=0", "at 0", "initial", "in 19xx", "estimated ... at/when")
                        has_init = any(k in cl for k in ("when", "at 0", "zero", "initial", "starting", "base", "in 19", "in 20", "at the start", "at sea level"))
                        has_rate = any(k in cl for k in ("each", "per ", "for every", "rate of"))
                        if has_init and not has_rate:
                            hits.append((str(ch.get("key", "")), ct))
                    if len(hits) == 1:
                        return _make_result(
                            answer_text=hits[0][1],
                            choice_key=hits[0][0],
                            confidence=0.93,
                            method_tag="GEO_SAT_INTERCEPT_MEANING",
                            explanation_ko=f"선형식 {dep_v}={slope_s}{ind_v}{sign_s}{int_s}의 상수항({int_s}): 초기 조건({ind_v}=0) 기준값",
                        )

        return None

    # ------------------------------------------------------------------
    # 29) `\begin{aligned}` 2×2 선형 연립방정식 (소수·분수 계수 포함 순수 가우스 소거)
    # ------------------------------------------------------------------
    def _try_aligned_linear_2x2_system(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if r"\begin{aligned}" not in q or "system of equations" not in q.lower():
            return None
        m_blk = re.search(r"\\begin\{aligned\}(.+?)\\end\{aligned\}", q, flags=re.S)
        if not m_blk:
            return None
        lines = [ln.replace("&", " ").strip(" .") for ln in re.split(r"\\\\|\n", m_blk.group(1)) if "=" in ln]
        if len(lines) < 2:
            return None
        c1 = _parse_linear_2d_coeffs(lines[0])
        c2 = _parse_linear_2d_coeffs(lines[1])
        if c1 is None or c2 is None:
            return None
        sol = _solve_linear_system_gauss([[c1[0], c1[1]], [c2[0], c2[1]]], [-c1[2], -c2[2]])
        if sol is None:
            return None
        x_val, y_val = sol
        tail = q[m_blk.end() :].lower()
        if "x-coordinate" in tail or "$x$" in tail or "value of x" in tail:
            ans = x_val
            lbl = "x"
        elif "y-coordinate" in tail or "$y$" in tail or "value of y" in tail:
            ans = y_val
            lbl = "y"
        elif "x + y" in tail or "x+y" in tail.replace(" ", ""):
            ans = x_val + y_val
            lbl = "x+y"
        else:
            return None
        ck_match = self._match_unique_real_flex(ans, choices, tol=1e-3)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else _fmt_real(ans),
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.98,
            method_tag="GEO_ALIGNED_LINEAR_2X2",
            explanation_ko=f"2×2 연립직선 교점 좌표 ({_fmt_real(x_val)}, {_fmt_real(y_val)}) → {lbl}={_fmt_real(ans)}",
            numeric_value=complex(ans, 0.0),
        )

    # ------------------------------------------------------------------
    # 30) `\begin{aligned}` 함수 비율 동치(`f(x)/g(x)`) & 중첩 함수값(`h(x) = 1 - g(x) -> h(0)`)
    # ------------------------------------------------------------------
    def _try_aligned_func_eval_or_ratio(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if r"\begin{aligned}" not in q:
            return None
        m_blk = re.search(r"\\begin\{aligned\}(.+?)\\end\{aligned\}", q, flags=re.S)
        if not m_blk:
            return None
        blk = m_blk.group(1).replace("&", " ")
        defs = re.findall(r"\b([fgh])\s*\(\s*x\s*\)\s*=\s*([^\n\\]+)", blk)
        if len(defs) < 2:
            return None
        (fn1, e1_raw), (fn2, e2_raw) = defs[0], defs[1]
        tail = q[m_blk.end() :]

        # (30a) 중첩 정의 `h(x) = 1 - g(x)` -> `h(x0)` 직접 좌표 평가!
        m_ask_val = re.search(rf"\b{re.escape(fn2)}\s*\(\s*(-?\d+(?:\.\d+)?)\s*\)", tail)
        if m_ask_val and f"{fn1}(x)" in e2_raw.replace(" ", ""):
            x0 = float(m_ask_val.group(1))
            try:
                n1 = parse_geo_expr(normalize_math_text(e1_raw.strip(" .")))
                v1 = float(n1.eval_particle({"x": InfiniteStaffParticle.from_coord(x0)}).coord.real)
                e2_sub = re.sub(rf"\b{re.escape(fn1)}\s*\(\s*x\s*\)", f"({v1})", e2_raw.strip(" ."))
                n2 = parse_geo_expr(normalize_math_text(e2_sub))
                ans = float(n2.eval_particle({"x": InfiniteStaffParticle.from_coord(x0)}).coord.real)
            except Exception:
                return None
            ck_match = _match_unique_real(ans, choices)
            if choices and ck_match is None:
                return None
            return _make_result(
                answer_text=ck_match[1] if ck_match else _fmt_real(ans),
                choice_key=ck_match[0] if ck_match else None,
                confidence=0.98,
                method_tag="GEO_ALIGNED_FUNC_NESTED_EVAL",
                explanation_ko=f"중첩 함수 좌표 대입 {fn1}({_fmt_real(x0)})={_fmt_real(v1)} → {fn2}({_fmt_real(x0)})={_fmt_real(ans)}",
                numeric_value=complex(ans, 0.0),
            )

        # (30b) 유리식 동치 프로브 `f(x)/g(x)` (3개 안전 실수 프로브 점 x=4.13, 5.71, 7.29 대조!)
        if choices and re.search(rf"\\d?frac\{{\s*{re.escape(fn1)}\(x\)\s*\}}\{{\s*{re.escape(fn2)}\(x\)\s*\}}", tail):
            try:
                n1 = parse_geo_expr(normalize_math_text(e1_raw.strip(" .")))
                n2 = parse_geo_expr(normalize_math_text(e2_raw.strip(" .")))
            except Exception:
                return None
            probes = [4.13, 5.71, 7.29]
            targets: List[float] = []
            for xp in probes:
                env = {"x": InfiniteStaffParticle.from_coord(xp)}
                v1 = float(n1.eval_particle(env).coord.real)
                v2 = float(n2.eval_particle(env).coord.real)
                if abs(v2) < 1e-8:
                    return None
                targets.append(v1 / v2)
            hits: List[Tuple[str, str]] = []
            for ch in choices:
                ct = str(ch.get("text", ""))
                try:
                    cn = parse_geo_expr(normalize_math_text(ct))
                except Exception:
                    continue
                ok = True
                for xp, tv in zip(probes, targets):
                    try:
                        cv = float(cn.eval_particle({"x": InfiniteStaffParticle.from_coord(xp)}).coord.real)
                    except Exception:
                        ok = False
                        break
                    if abs(cv - tv) > 1e-3 * max(1.0, abs(tv)):
                        ok = False
                        break
                if ok:
                    hits.append((str(ch.get("key", "")), ct))
            if len(hits) == 1:
                return _make_result(
                    answer_text=hits[0][1],
                    choice_key=hits[0][0],
                    confidence=0.98,
                    method_tag="GEO_ALIGNED_FUNC_RATIO_PROBE",
                    explanation_ko=f"유리함수 {fn1}(x)/{fn2}(x) 3점 좌표 프로브 유일 동치 일치",
                )
        return None

    # ------------------------------------------------------------------
    # 31) 로마숫자(I/II/III) 좌표쌍 `(x, y)` 부등식 만족 판별 (`5x - 3y < 4`)
    # ------------------------------------------------------------------
    def _try_roman_numeral_inequality_pairs(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not choices or "ordered pair" not in q.lower():
            return None
        m_ineq = re.search(r"\$([^$<>≤≥]+?)\s*(<=|>=|≤|≥|<|>|\\le|\\ge)\s*([^$]+?)\$", q)
        if not m_ineq:
            return None
        lhs_s, op_s, rhs_s = m_ineq.groups()
        try:
            diff_node = parse_geo_expr(f"({normalize_math_text(lhs_s)}) - ({normalize_math_text(rhs_s)})")
        except Exception:
            return None
        if not diff_node.variables().issubset({"x", "y", "pi", "e"}):
            return None
        rom_pairs = re.findall(r"(I{1,3})\.\s*\$\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)\s*\$", q)
        if len(rom_pairs) < 2:
            return None
        true_set: Set[str] = set()
        for lbl, xs, ys in rom_pairs:
            dv = float(
                diff_node.eval_particle(
                    {"x": InfiniteStaffParticle.from_coord(float(xs)), "y": InfiniteStaffParticle.from_coord(float(ys))}
                ).coord.real
            )
            if op_s == "<" and dv < -1e-9:
                true_set.add(lbl)
            elif op_s == ">" and dv > 1e-9:
                true_set.add(lbl)
            elif op_s in ("<=", "≤", r"\le") and dv <= 1e-9:
                true_set.add(lbl)
            elif op_s in (">=", "≥", r"\ge") and dv >= -1e-9:
                true_set.add(lbl)
        hits: List[Tuple[str, str]] = []
        for ch in choices:
            ct = str(ch.get("text", ""))
            roms = set(re.findall(r"\b(III|II|I)\b", ct))
            if not roms and ("none" in ct.lower() or "neither" in ct.lower()):
                roms = set()
            if roms == true_set:
                hits.append((str(ch.get("key", "")), ct))
        if len(hits) == 1:
            return _make_result(
                answer_text=hits[0][1],
                choice_key=hits[0][0],
                confidence=0.98,
                method_tag="GEO_ROMAN_INEQ_COORD_PAIRS",
                explanation_ko=f"좌표쌍 부등식 대입 검증({sorted(true_set)}) → {hits[0][1]}",
            )
        return None

    # ------------------------------------------------------------------
    # 32) 원 위의 점 `(x1, y1)`에서의 접선과 x축·y축이 이루는 삼각형 넓이 (`R^4 / (2*|x1*y1|)`)
    # ------------------------------------------------------------------
    def _try_circle_point_tangent_axes_area(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not ("원" in q and "접선" in q and "넓이" in q and ("x축" in q and "y축" in q)):
            return None
        qs = q.replace("–", "-").replace("−", "-")
        m_c = re.search(r"x\^?2\s*\+\s*y\^?2\s*=\s*(\d+(?:\.\d+)?)", qs.replace(" ", ""))
        m_pt = re.search(r"점\s*[A-Za-z]?\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", qs)
        if not (m_c and m_pt):
            return None
        r2 = float(m_c.group(1))
        x1, y1 = float(m_pt.group(1)), float(m_pt.group(2))
        # 원 위의 점 검증 (`x1^2 + y1^2 == r2`)
        if abs((x1 * x1 + y1 * y1) - r2) > 1e-4 or abs(x1 * y1) < 1e-8:
            return None
        # 접선 `x1*x + y1*y = r2` -> x절편 `r2/x1`, y절편 `r2/y1` -> 삼각형 넓이 = 0.5 * |r2/x1| * |r2/y1|
        area = 0.5 * abs(r2 / x1) * abs(r2 / y1)
        ck_match = _match_unique_real(area, choices, tol=1e-3)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else _fmt_real(area),
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.98,
            method_tag="GEO_CIRCLE_TANGENT_AXES_AREA",
            explanation_ko=f"원 위 접점({_fmt_real(x1)},{_fmt_real(y1)}) 접선 절편 ({_fmt_real(r2/x1)}, 0), (0, {_fmt_real(r2/y1)}) → 넓이 {_fmt_real(area)}",
            numeric_value=complex(area, 0.0),
        )
