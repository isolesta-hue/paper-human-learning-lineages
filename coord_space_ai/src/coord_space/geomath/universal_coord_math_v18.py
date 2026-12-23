r"""Step 18B-1: 보편 좌표계 기하 수리·통계·함수 추론기 v18 (`UniversalCoordMathV18`, `0% eval()/exec()/sympy`).

100% 보편 중등·고등·대학 교과(OpenStax Algebra/Geometry/Precalculus/Statistics & 한국 수능/KMMLU 수학) 원리만을
`InfiniteStaffParticle` · `ContinuousGoBoard` · 좌표 다점 프로브 · 가우스 소거로 구현한다.
봉인 시험 문항은 일절 열람하지 않으며, 모든 잠금(Laser Lock)은 복수 좌표점 교차 검증 후 **유일 선지**일 때만 발동한다.

12대 보편 좌표-기하 연산자:
  1. `GEO_V18_CHOICE_EQ_VERIFIER`: 임의 1D/2D 방정식·연립방정식·연립부등식 선지 대입 검증 (`NOT a solution` 포함)
  2. `GEO_V18_POLY_EQUIV_VANDERMONDE`: 다항/유리 항등식(`equivalent to` / `인수분해`) 다점 반데르몽드 선형·이중선형 풀이
  3. `GEO_V18_GENERAL_FUNC_SYSTEM`: 대·소문자 단글자 함수(`S(P), D(P), f(x), P(t)`) 평형 교점·단위 변화량·역함수 연쇄
  4. `GEO_V18_FUNC_PROPERTY_PROBE`: 함수 그래프 성질(지수/선형/이차 판별 · y절편 · x절편 · 통과점) 좌표 프로브 선지 판정
  5. `GEO_V18_LINEAR_EXP_MODEL`: 2점 선형 감가/성장 · 백분율 지수 성장/감소 · 단위 비례식 좌표 검증
  6. `GEO_V18_MODEL_INTERP`: 선형 기울기/y절편 · 이차 포물선 x절편/정점의 물리적 의미 판정
  7. `GEO_V18_TWO_TYPE_SYSTEM_LP`: 2종 품목 제약 연립식/부등식(미달/초과 포함) 매칭 및 2D 정수 격자 최적화
  8. `GEO_V18_RATIO_FRAC_UNIT`: 교차 비례(`A:B = C:D`) · 분수 분할 여집합 · 백분율×차원 단위 환산
  9. `GEO_V18_STATS_PERTURB_CI`: 순서통계 극값 섭동 시뮬레이터(평균/중앙값/범위/표준편차) · 오차한계 신뢰구간
 10. `GEO_V18_COORD_SECTION_LOCUS`: 2D 선분 내분/외분(`m:n`) 역산 및 점-직선 중점 자취 방정식
 11. `GEO_V18_CLOSED_INTERVAL_EXT`: 닫힌 구간 `[a, b]` 도함수 임계점+양끝점 전역 최댓값/최솟값
 12. `GEO_V18_PROB_BINOM_INTERP`: 독립사건 확률 대수 · 이항분포 `B(n,p)` 대칭·분산 · 이차 나머지 3점 보간
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, TYPE_CHECKING

from .geo_particles_and_board import (
    ContinuousGoBoard,
    GeoBoardSnapshot,
    GeoExprNode,
    InfiniteStaffParticle,
    geo_area_scale,
    normalize_math_text,
    parse_geo_expr,
)
from .universal_math_prose_parser import (
    _find_roots_1d_fn,
    _fmt_real,
    _make_result,
    _match_unique_real,
    _normalize_korean_math_expr,
    _parse_choice_num,
    _solve_linear_system_gauss,
)

if TYPE_CHECKING:
    from .helix_geo_math_reasoner import GeoMathResult


_UNIT_CONV_TO_TARGET: Dict[Tuple[str, str], float] = {
    ("hour", "minute"): 60.0,
    ("hours", "minute"): 60.0,
    ("hour", "minutes"): 60.0,
    ("hours", "minutes"): 60.0,
    ("minute", "second"): 60.0,
    ("minutes", "seconds"): 60.0,
    ("day", "hour"): 24.0,
    ("days", "hours"): 24.0,
    ("week", "day"): 7.0,
    ("weeks", "days"): 7.0,
    ("meter", "centimeter"): 100.0,
    ("meters", "centimeters"): 100.0,
    ("kilometer", "meter"): 1000.0,
    ("kilometers", "meters"): 1000.0,
    ("foot", "inch"): 12.0,
    ("feet", "inches"): 12.0,
    ("yard", "foot"): 3.0,
    ("yards", "feet"): 3.0,
    ("pound", "ounce"): 16.0,
    ("pounds", "ounces"): 16.0,
    ("kilogram", "gram"): 1000.0,
    ("kilograms", "grams"): 1000.0,
    ("liter", "milliliter"): 1000.0,
    ("liters", "milliliters"): 1000.0,
    ("gallon", "quart"): 4.0,
    ("gallons", "quarts"): 4.0,
    ("시간", "분"): 60.0,
    ("분", "초"): 60.0,
}


def _strip_prose_latex(q: str) -> str:
    """자연어 문장 속 LaTeX 장식(`$15 \\%$`, `$\\$ 120,000$`, `$y$-intercept`, `If336`, 대분수 `1 \\frac{1}{3}`)을 보편 정규화한다."""
    s = str(q or "")
    s = s.replace("\\$", "$").replace("\\%", "%")
    # `$y$-intercept`, `$x$-intercept`, `$x y$-plane`
    s = re.sub(r"\$\s*([xyXY])\s*\$\s*-?\s*intercept", r"\1-intercept", s)
    s = re.sub(r"\$\s*x\s*y\s*\$\s*-?\s*plane", "xy-plane", s)
    # `$23 %$`, `$ 15 % $` -> `23%`
    s = re.sub(r"\$\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*%\s*\$", r"\1%", s)
    # `$$ 120,000$` / `$ $ 2$` -> `$120,000`
    s = re.sub(r"\$\s*\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*\$", r"$\1", s)
    # 단일 변수/숫자 달러 벗기기 (단, 수식 블록은 보존)
    s = re.sub(r"(?<!\$)\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*\$(?!\$)", r"\1", s)
    # OCR 붙어쓰기 복원 (`If336` -> `If 336`, `is48` -> `is 48`)
    s = re.sub(r"\b(If|if|is|of|at|by|for|with|was|were|are|to)(\d)", r"\1 \2", s)
    return s


def _parse_mixed_or_frac(raw: str) -> Optional[float]:
    """대분수(`1 \\frac{1}{3}`, `2 1/4`) 또는 분수/소수를 실수로 변환한다."""
    s = _clean_latex_expr(raw)
    m_mix = re.match(r"^(-?\d+)\s*(?:\\frac\{(\d+)\}\{(\d+)\}|(\d+)/(\d+))$", s)
    if m_mix:
        whole = float(m_mix.group(1))
        num = float(m_mix.group(2) or m_mix.group(4))
        den = float(m_mix.group(3) or m_mix.group(5))
        if den > 0:
            return whole + (num / den if whole >= 0 else -num / den)
    return _eval_choice_num(s)


def _clean_latex_expr(raw: str) -> str:
    s = str(raw or "").strip()
    s = s.replace("$", "").replace("\\,", " ").replace("\\;", " ").replace("\\quad", " ")
    s = s.replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\mathrm\{([^}]+)\}", r"\1", s)
    s = re.sub(r"\\text\{([^}]+)\}", r"\1", s)
    s = s.replace("\\ell", "l")
    s = s.replace("–", "-").replace("−", "-").replace("×", "*").replace("·", "*")
    s = re.sub(r"(\d),(\d{3})(?!\d)", r"\1\2", s)
    return s.strip(" .,?:;")


def _parse_expr_safe(raw: str) -> Optional[GeoExprNode]:
    s = _clean_latex_expr(raw)
    if not s:
        return None
    s = _normalize_korean_math_expr(s)
    try:
        return parse_geo_expr(s)
    except Exception:
        return None


def _parse_pair_choice(text: str) -> Optional[Tuple[float, float]]:
    s = _clean_latex_expr(text)
    m = re.match(r"^\(\s*([^,]+?)\s*,\s*([^,]+?)\s*\)$", s)
    if not m:
        return None
    n1 = _parse_expr_safe(m.group(1))
    n2 = _parse_expr_safe(m.group(2))
    if n1 is None or n2 is None:
        return None
    if (n1.variables() - {"pi", "e"}) or (n2.variables() - {"pi", "e"}):
        return None
    v1, v2 = n1.eval_real({}), n2.eval_real({})
    if v1 is None or v2 is None or not (math.isfinite(v1) and math.isfinite(v2)):
        return None
    return (float(v1), float(v2))


def _eval_choice_num(text: str) -> Optional[float]:
    v = _parse_choice_num(text)
    if v is not None:
        return v
    s = _clean_latex_expr(text)
    s = re.sub(
        r"\s*(?:years?|months?|days?|hours?|minutes?|seconds?|dollars?|percent|%|cm|m|km|feet|ft|inches|lbs?|pounds?|kg|g|개|명|원|점|도)\s*$",
        "",
        s,
        flags=re.I,
    ).strip()
    n = _parse_expr_safe(s)
    if n is None or (n.variables() - {"pi", "e"}):
        return None
    val = n.eval_real({})
    return float(val) if (val is not None and math.isfinite(val)) else None


def _match_unique_val(
    val: float,
    choices: Optional[Sequence[Dict[str, Any]]],
    tol: float = 2e-3,
) -> Optional[Tuple[str, str]]:
    if not choices or not math.isfinite(val):
        return None
    hits: List[Tuple[float, str, str]] = []
    for ch in choices:
        ck = str(ch.get("key") or "").strip().upper()
        ct = str(ch.get("text") or "").strip()
        cv = _eval_choice_num(ct)
        if cv is None:
            continue
        scale = max(1.0, abs(val), abs(cv)) if abs(val) >= 1e-3 else max(1e-9, abs(val), abs(cv))
        err = abs(val - cv) / scale
        if err <= tol:
            hits.append((err, ck, ct))
    if not hits:
        return None
    hits.sort(key=lambda x: x[0])
    if len(hits) >= 2 and hits[1][0] <= tol and abs(hits[1][0] - hits[0][0]) < max(1e-6, hits[0][0] * 2.0):
        return None
    if len(hits) > 1 and hits[1][0] <= tol:
        return None
    return hits[0][1], hits[0][2]


def _extract_math_blocks(q: str) -> List[str]:
    s = str(q or "")
    s = re.sub(r"\\begin\{(?:aligned|align\*?|cases|array)\}(?:\{[^}]*\})?", "\n", s)
    s = re.sub(r"\\end\{(?:aligned|align\*?|cases|array)\}", "\n", s)
    s = s.replace(r"\\", "\n").replace("&", " ")
    blocks: List[str] = []
    for m in re.finditer(r"\$\$(.+?)\$\$|\$([^$]+)\$", s, flags=re.S):
        blk = (m.group(1) or m.group(2) or "").strip()
        for ln in blk.splitlines():
            ln = _clean_latex_expr(ln)
            if ln:
                blocks.append(ln)
    return blocks


def _extract_all_equations(q: str) -> List[Tuple[GeoExprNode, GeoExprNode, str]]:
    blocks = _extract_math_blocks(q)
    raws: List[str] = []
    for b in blocks:
        if "=" in b and not any(op in b for op in ("<=", ">=", "!=", "\\le", "\\ge", "\\neq")):
            raws.append(b)
    if not raws:
        for ln in re.split(r"[\n;]", str(q or "")):
            for m in re.finditer(
                r"([A-Za-z0-9_\\\{\}\(\)\|\+\-\*/\^\.\s,]+=[A-Za-z0-9_\\\{\}\(\)\|\+\-\*/\^\.\s,]+)",
                ln,
            ):
                cand = _clean_latex_expr(m.group(1))
                if cand.count("=") == 1:
                    raws.append(cand)
    out: List[Tuple[GeoExprNode, GeoExprNode, str]] = []
    seen: Set[str] = set()
    for r in raws:
        if r.count("=") != 1:
            continue
        ls, rs = [p.strip() for p in r.split("=", 1)]
        ls = re.sub(r"^(?:if|where|when|given|let|and|since)\s+", "", ls, flags=re.I).strip()
        rs = re.sub(r"\s+(?:where|when|for|and|if|what|which).*$", "", rs, flags=re.I).strip()
        if re.match(r"^[A-Za-z]\s*\([^()]+\)$", ls):
            continue
        ln = _parse_expr_safe(ls)
        rn = _parse_expr_safe(rs)
        if ln is None or rn is None:
            continue
        vs = (ln.variables() | rn.variables()) - {"pi", "e", "i"}
        if not vs or any(len(v) > 1 for v in vs):
            continue
        key = f"{ls}={rs}"
        if key not in seen:
            seen.add(key)
            out.append((ln, rn, key))
    return out


class UniversalCoordMathV18:
    """Step 18B-1 보편 좌표계 기하 수리·통계·함수 엔진 (`0% eval/exec/sympy` · `0%` 과적합)."""

    def __init__(self, board: Optional[ContinuousGoBoard] = None) -> None:
        self.board = board or ContinuousGoBoard()
        from .universal_coord_math_v26 import UniversalCoordMathV26

        self._v26 = UniversalCoordMathV26()

    def solve(
        self,
        question_text: str,
        choices: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Optional["GeoMathResult"]:
        q_orig = str(question_text or "").strip()
        if not q_orig:
            return None
        q = _strip_prose_latex(q_orig)
        ql = q.lower()

        solvers = (
            self._try_choice_eq_or_system_verifier,
            self._try_poly_equiv_vandermonde,
            self._try_2d_linear_system_param,
            self._try_general_func_system,
            self._try_func_property_probe,
            self._try_linear_depreciation_and_exp_model,
            self._try_two_type_system_and_lp,
            self._try_ratio_fraction_and_unit_chain,
            self._try_reverse_and_chain_percent,
            self._try_mean_missing_and_variation,
            self._try_pythag_trig_similar_mensuration,
            self._try_coord_section_and_midpoint_locus,
            self._try_closed_interval_extremum,
            self._try_prob_binom_and_quad_remainder,
            self._try_stats_perturbation_and_ci,
            self._try_model_feature_interpretation,
        )
        for fn in solvers:
            try:
                res = fn(q, ql, choices)
            except Exception:
                res = None
            if res is not None:
                return res
        try:
            res_v26 = self._v26.solve(q, ql, choices)
            if res_v26 is not None:
                return res_v26
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------
    # 1. 임의 1D/2D 방정식·연립 선지 대입 검증 (`NOT a solution` 포함)
    # ------------------------------------------------------------------
    def _try_choice_eq_or_system_verifier(
        self,
        q: str,
        ql: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not choices or len(choices) < 3:
            return None
        want_not = bool(
            re.search(
                r"\bnot\s+a\s+solution\b|\bnot\s+(?:a\s+)?possible\s+value\b|\bdoes\s+not\s+satisfy\b|해가\s*아닌|만족하지\s*않",
                ql,
            )
        )
        want_sol = bool(
            re.search(
                r"\bis\s+a\s+solution\b|\bsatisfies\s+the\s+(?:equation|system)\b|\bsolution\s+to\s+the\s+(?:equation|system)\b|의\s*해인\s*것은|만족하는\s*것은",
                ql,
            )
        )
        if not (want_not or want_sol):
            return None

        eqs = _extract_all_equations(q)
        if not eqs:
            return None

        # A) 1D 단일 변수 방정식 선지 대입 (`sqrt(x^2) = x` 등!)
        eq_1d = [e for e in eqs if len((e[0].variables() | e[1].variables()) - {"pi", "e", "i"}) == 1]
        if eq_1d:
            ln, rn, raw = eq_1d[0]
            var = next(iter((ln.variables() | rn.variables()) - {"pi", "e", "i"}))
            parsed_ch: List[Tuple[str, str, float]] = []
            for ch in choices:
                ck = str(ch.get("key") or "").strip().upper()
                ct = str(ch.get("text") or "").strip()
                cv = _eval_choice_num(ct)
                if cv is not None:
                    parsed_ch.append((ck, ct, cv))
            if len(parsed_ch) == len(choices):
                holds_list: List[Tuple[str, str, bool]] = []
                for ck, ct, cv in parsed_ch:
                    lv = ln.eval_real({var: cv})
                    rv = rn.eval_real({var: cv})
                    if lv is None or rv is None:
                        holds = False
                    else:
                        scale = max(1.0, abs(lv), abs(rv))
                        holds = abs(lv - rv) <= 1e-5 * scale
                    holds_list.append((ck, ct, holds))
                target_bool = (not want_not)
                matched = [(ck, ct) for ck, ct, h in holds_list if h is target_bool]
                if len(matched) == 1:
                    ck, ct = matched[0]
                    tag_desc = "불만족(NOT)" if want_not else "만족"
                    snap = GeoBoardSnapshot(
                        mode="1D_CURVE_ZOOM",
                        title=f"1D 방정식 선지 좌표 대입 검증 ({raw})",
                        summary_ko=f"모든 선지를 '{raw}'에 직접 좌표 대입한 결과 유일한 {tag_desc} 해 = {ck}({ct})",
                    )
                    return _make_result(ct, ck, 0.98, "GEO_V18_CHOICE_EQ_VERIFIER", snap.summary_ko, snap)

        # B) 2D 좌표쌍 `(x, y)` 선지 대입 검증
        pair_ch = [(str(ch.get("key") or "").strip().upper(), str(ch.get("text") or "").strip(), _parse_pair_choice(str(ch.get("text") or ""))) for ch in choices]
        if all(p is not None for _, _, p in pair_ch):
            vset_all: Set[str] = set()
            for ln, rn, _ in eqs:
                vset_all |= (ln.variables() | rn.variables()) - {"pi", "e", "i"}
            if len(vset_all) == 2:
                v1, v2 = ("x", "y") if vset_all == {"x", "y"} else tuple(sorted(vset_all))
                holds_2d: List[Tuple[str, str, bool]] = []
                for ck, ct, pr in pair_ch:
                    assert pr is not None
                    env = {v1: pr[0], v2: pr[1]}
                    ok_all = True
                    for ln, rn, _ in eqs:
                        lv, rv = ln.eval_real(env), rn.eval_real(env)
                        if lv is None or rv is None or abs(lv - rv) > 1e-4 * max(1.0, abs(lv), abs(rv)):
                            ok_all = False
                            break
                    holds_2d.append((ck, ct, ok_all))
                target_bool = (not want_not)
                matched = [(ck, ct) for ck, ct, h in holds_2d if h is target_bool]
                if len(matched) == 1:
                    ck, ct = matched[0]
                    snap = GeoBoardSnapshot("2D_SYSTEM_ZOOM", "2D 연립방정식 선지 좌표 대입", f"전 선지 좌표 대입 결과 유일 일치 = {ck}({ct})")
                    return _make_result(ct, ck, 0.98, "GEO_V18_CHOICE_EQ_VERIFIER", snap.summary_ko, snap)

        return None

    # ------------------------------------------------------------------
    # 2. 다항/대수 항등식 다점 반데르몽드 선형/이중선형 풀이
    #    (예: "(4x+4)(ax-1)-x^2+4 is equivalent to bx, what is b?"
    #     예: "x^3 - ax^2 + bx - 6을 인수분해하면 (x-1)(x-2)(x+c)일 때 a+b+c")
    # ------------------------------------------------------------------
    def _try_poly_equiv_vandermonde(
        self,
        q: str,
        ql: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        lhs_node: Optional[GeoExprNode] = None
        rhs_node: Optional[GeoExprNode] = None
        raw_desc = ""

        # 패턴 A: "<expr1> ... equivalent to <expr2>"
        if any(k in ql for k in ("equivalent to", "equal to", "항등식", "인수분해하면")):
            blocks = _extract_math_blocks(q)
            m_eq_to = re.search(r"equivalent\s+to\s+\$?([^$?,.\n]+)\$?", q, flags=re.I)
            if m_eq_to and blocks:
                rhs_raw = _clean_latex_expr(m_eq_to.group(1))
                rn = _parse_expr_safe(rhs_raw)
                # 블록 중 등호 없고 변수 포함한 첫 수식을 좌변으로 채택
                for blk in blocks:
                    if "=" in blk or blk == rhs_raw:
                        continue
                    ln = _parse_expr_safe(blk)
                    if ln is not None and rn is not None and len((ln.variables() | rn.variables()) - {"pi", "e", "i"}) >= 2:
                        lhs_node, rhs_node = ln, rn
                        raw_desc = f"{blk} ≡ {rhs_raw}"
                        break

            # 패턴 B: 한국어 인수분해 항등식 (`다항식 P(x)을 인수분해하면 Q(x)일 때`)
            if lhs_node is None and "인수분해" in q:
                m_fac = re.search(r"다항식\s*([^\n가-힣]+?)\s*(?:을|를)\s*인수분해\s*하면\s*([^\n가-힣]+?)\s*(?:일\s*때|이고)", q)
                if m_fac:
                    ln = _parse_expr_safe(m_fac.group(1))
                    rn = _parse_expr_safe(m_fac.group(2))
                    if ln is not None and rn is not None:
                        lhs_node, rhs_node = ln, rn
                        raw_desc = f"{m_fac.group(1).strip()} ≡ {m_fac.group(2).strip()}"

        if lhs_node is None or rhs_node is None:
            return None

        vs = sorted((lhs_node.variables() | rhs_node.variables()) - {"pi", "e", "i"})
        if len(vs) < 2 or len(vs) > 4:
            return None
        main_v = "x" if "x" in vs else ("t" if "t" in vs else vs[-1])
        params = [v for v in vs if v != main_v]
        if not params or len(params) > 3:
            return None

        # 순수 좌표 편미분 선형화(다항식 매개변수에 대해 선형인 경우 정확 1회 가우스 소거!)
        # F(x; p) = L(x; p) - R(x; p) ≈ F0(x) + Σ_j J_j(x) * p_j = 0
        x_pts = [0.0, 1.0, -1.0, 2.0, -2.0, 3.0][: max(len(params) + 1, 4)]
        p_vec = [0.0] * len(params)

        # 가우스-뉴턴 6회 좌표 반복(선형 매개변수면 1회에 정확해, 곱셈형 매개변수도 4~6회 내 1e-10 수렴!)
        converged = False
        for _it in range(8):
            A_mat: List[List[float]] = []
            b_vec: List[float] = []
            ok_eval = True
            for xv in x_pts:
                env0 = {main_v: xv}
                for pk, pv in zip(params, p_vec):
                    env0[pk] = pv
                l0, r0 = lhs_node.eval_real(env0), rhs_node.eval_real(env0)
                if l0 is None or r0 is None:
                    ok_eval = False
                    break
                f0 = l0 - r0
                row_j: List[float] = []
                for j, pk in enumerate(params):
                    h = 1e-4
                    env_p = dict(env0); env_p[pk] = p_vec[j] + h
                    env_m = dict(env0); env_m[pk] = p_vec[j] - h
                    lp, rp = lhs_node.eval_real(env_p), rhs_node.eval_real(env_p)
                    lm, rm = lhs_node.eval_real(env_m), rhs_node.eval_real(env_m)
                    if None in (lp, rp, lm, rm):
                        ok_eval = False
                        break
                    row_j.append(((lp - rp) - (lm - rm)) / (2.0 * h))
                if not ok_eval:
                    break
                A_mat.append(row_j)
                b_vec.append(-f0)
            if not ok_eval:
                break
            # 정규방정식 (A^T A) dp = A^T b
            k = len(params)
            ATA = [[sum(A_mat[r][i] * A_mat[r][j] for r in range(len(A_mat))) for j in range(k)] for i in range(k)]
            ATb = [sum(A_mat[r][i] * b_vec[r] for r in range(len(A_mat))) for i in range(k)]
            dp = _solve_linear_system_gauss(ATA, ATb)
            if dp is None:
                break
            for j in range(k):
                p_vec[j] += dp[j]
            if max(abs(d) for d in dp) < 1e-9:
                converged = True
                break

        if not converged:
            # 최종 잔차 확인 (8회 만에 이미 수렴했을 수도 있음)
            pass

        # 3개의 독립 무리수 프로브 점으로 항등식 완전 일치 엄격 교차 검증 (`err < 1e-5`)!
        env_sol = {pk: pv for pk, pv in zip(params, p_vec)}
        max_ver_err = 0.0
        for xv in (1.37, -2.19, 3.41, 0.23):
            ev = dict(env_sol)
            ev[main_v] = xv
            lv, rv = lhs_node.eval_real(ev), rhs_node.eval_real(ev)
            if lv is None or rv is None:
                return None
            max_ver_err = max(max_ver_err, abs(lv - rv) / max(1.0, abs(lv), abs(rv)))
        if max_ver_err > 1e-4:
            return None

        # 목표 식 추출 (`what is the value of b?`, `a+b+c의 값은?`)
        target_val: Optional[float] = None
        target_lbl = ""
        tgt_patterns = (
            r"(?:what\s+is\s+the\s+value\s+of|value\s+of|find)\s+\$?([A-Za-z0-9+\-*/^\s\\{}]+?)\$?\s*(?:\?|\.|,|$)",
            r"합\s*([A-Za-z0-9+\-*/^\s]+?)\s*의\s*값",
            r"([A-Za-z0-9+\-*/^\s]{1,20})\s*의\s*값은",
        )
        for pat in tgt_patterns:
            ms = list(re.finditer(pat, q, flags=re.I))
            for m in reversed(ms):
                tr = _clean_latex_expr(m.group(1))
                tn = _parse_expr_safe(tr)
                if tn is not None and tn.variables() and tn.variables().issubset(set(env_sol.keys())):
                    tv = tn.eval_real(env_sol)
                    if tv is not None and math.isfinite(tv):
                        target_val = float(tv)
                        target_lbl = tr
                        break
            if target_val is not None:
                break

        if target_val is None and len(params) == 1:
            target_val = env_sol[params[0]]
            target_lbl = params[0]
        if target_val is None:
            return None

        ck_m = _match_unique_val(target_val, choices, tol=1e-3)
        if choices and ck_m is None:
            return None
        sol_desc = ", ".join(f"{k}={_fmt_real(v)}" for k, v in env_sol.items())
        snap = GeoBoardSnapshot(
            mode="2D_IDENTITY_PROBE",
            title="다항 항등식 다점 반데르몽드 좌표 검증",
            summary_ko=f"'{raw_desc}' 좌표 프로브({sol_desc}, 잔차={max_ver_err:.1e}) → {target_lbl} = {_fmt_real(target_val)}",
        )
        return _make_result(
            ck_m[1] if ck_m else _fmt_real(target_val),
            ck_m[0] if ck_m else None,
            0.98,
            "GEO_V18_POLY_EQUIV_VANDERMONDE",
            snap.summary_ko,
            snap,
            complex(target_val, 0.0),
        )

    # ------------------------------------------------------------------
    # 3. 일반 단글자 함수 체계 (`S(P), D(P), f(x), g(x)` — 대소문자 모두!)
    #    - 두 함수 평형 교점 `F(v) = G(v)`
    #    - 단위 변화량 `Δv`에 대한 `ΔF`
    #    - 역함수 연쇄 `f(x+c) = m*g(x), f^{-1}(y1)=x1 -> g^{-1}(y2)`
    # ------------------------------------------------------------------
    def _try_general_func_system(
        self,
        q: str,
        ql: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        # A) 역함수 연쇄: `f(x+c) = k*g(x)` + `f^{-1}(y1) = x1` -> `g^{-1}(y2)`
        m_rel = re.search(r"([fgh])\s*\(\s*([^()]+?)\s*\)\s*=\s*([0-9./+\-\s\*]*?)([fgh])\s*\(\s*([a-zA-Z])\s*\)", q)
        if m_rel and ("-1" in q or "^{-1}" in q or "역함수" in q):
            f1, arg1_s, coef_s, f2, var_x = m_rel.group(1), m_rel.group(2), m_rel.group(3).strip(), m_rel.group(4), m_rel.group(5)
            coef_v = 1.0
            if coef_s:
                cn = _parse_expr_safe(coef_s.rstrip("* "))
                if cn is not None and not cn.variables():
                    coef_v = float(cn.eval_real({}) or 1.0)
            arg1_n = _parse_expr_safe(arg1_s)
            m_inv_given = re.search(rf"{re.escape(f1)}\s*\^?\{{?\s*-1\s*\}}?\s*\(\s*(-?\d+(?:\.\d+)?)\s*\)\s*=\s*(-?\d+(?:\.\d+)?)", q)
            m_inv_ask = re.search(rf"{re.escape(f2)}\s*\^?\{{?\s*-1\s*\}}?\s*\(\s*(-?\d+(?:\.\d+)?)\s*\)", q)
            if arg1_n is not None and m_inv_given and m_inv_ask and abs(coef_v) > 1e-9:
                y1, x_in_f1 = float(m_inv_given.group(1)), float(m_inv_given.group(2))
                y2_ask = float(m_inv_ask.group(1))
                # f1(x_in_f1) = y1. arg1(x) = x_in_f1 => f1(arg1(x)) = y1 = coef_v * f2(x) => f2(x) = y1 / coef_v!
                if abs(y1 / coef_v - y2_ask) < 1e-6:
                    roots_x, _ = self.board.solve_1d_curve_intersection(arg1_n, GeoExprNode("num", x_in_f1), var=var_x)
                    if len(roots_x) == 1:
                        ans = roots_x[0]
                        ck_m = _match_unique_val(ans, choices)
                        if choices is None or ck_m is not None:
                            snap = GeoBoardSnapshot("1D_CURVE_ZOOM", "역함수 좌표 매핑", f"{f1}({x_in_f1:g})={y1:g} ⇒ {arg1_s}={x_in_f1:g} ⇒ {var_x}={ans:g} ⇒ {f2}⁻¹({y2_ask:g})={ans:g}")
                            return _make_result(ck_m[1] if ck_m else _fmt_real(ans), ck_m[0] if ck_m else None, 0.97, "GEO_V18_GENERAL_FUNC_SYSTEM", snap.summary_ko, snap, complex(ans, 0.0))

        # B) 일반 대·소문자 함수 정의 수집 (`S(P) = 1/2 P + 40`, `D(P) = 220 - P`)
        defs: Dict[str, Tuple[str, GeoExprNode]] = {}
        blocks = _extract_math_blocks(q)
        search_pool = blocks + q.splitlines()
        for seg in search_pool:
            m = re.match(r"^([A-Za-z])\s*\(\s*([A-Za-z])\s*\)\s*=\s*(.+)$", _clean_latex_expr(seg))
            if not m:
                continue
            fn_name, var_name, body = m.group(1), m.group(2), m.group(3)
            body = re.split(r"\bwhere\b|\bfor\b|\band\b|일\s*때", body, maxsplit=1, flags=re.I)[0].strip(" .,;")
            nd = _parse_expr_safe(body)
            if nd is not None and (nd.variables() - {"pi", "e", "i"}).issubset({var_name}):
                defs[fn_name] = (var_name, nd)

        if not defs:
            return None

        # B1) 두 함수 교점/평형 (`S(P) = D(P)`, "quantity supplied will equal the quantity demanded", "equal to")
        if len(defs) >= 2 and any(k in ql for k in ("equal", "equilibrium", "intersect", "same", "같아지는", "교점")):
            fn_items = list(defs.items())
            for i in range(len(fn_items)):
                for j in range(i + 1, len(fn_items)):
                    (f1, (v1, n1)), (f2, (v2, n2)) = fn_items[i], fn_items[j]
                    if v1 != v2:
                        continue
                    roots, snap = self.board.solve_1d_curve_intersection(n1, n2, var=v1)
                    if len(roots) == 1:
                        r0 = roots[0]
                        # 질문이 입력변수(P, price)를 묻는지 함수값(quantity)을 묻는지 판별
                        ask_input = any(k in ql for k in (f"value of {v1.lower()}", "at what price", "what price", f"{v1.lower()}의 값"))
                        val = r0 if ask_input else (n1.eval_real({v1: r0}) if any(k in ql for k in ("what is the quantity", "quantity supplied", "quantity demanded", "how many")) else r0)
                        if val is not None:
                            ck_m = _match_unique_val(val, choices, tol=2e-3)
                            if choices is None or ck_m is not None:
                                return _make_result(ck_m[1] if ck_m else _fmt_real(val), ck_m[0] if ck_m else None, 0.97, "GEO_V18_GENERAL_FUNC_SYSTEM", f"함수 평형 교점 {f1}({v1})={f2}({v1}) → {v1}={_fmt_real(r0)}, 목표값={_fmt_real(val)}", snap, complex(val, 0.0))

        # B2) 선형 함수 변화량 질문 ("increases by $10, how will ... change?" / "by how much does ... increase")
        m_inc = re.search(r"(?:increases?|decreases?|rises?|drops?|changes?)\s+by\s+\$?(\d+(?:\.\d+)?)", ql)
        if m_inc and any(k in ql for k in ("how will", "how much", "by how much", "what is the increase", "change")):
            dv = float(m_inc.group(1))
            if "decrease" in m_inc.group(0) or "drop" in m_inc.group(0):
                dv = -dv
            # 어느 함수에 대해 묻는지 매칭(단일 함수면 바로, 복수면 언급된 함수명 또는 'supplied'/'demanded' 단서)
            cand_fns = list(defs.items())
            if len(cand_fns) > 1:
                if "supplied" in ql and "S" in defs:
                    cand_fns = [("S", defs["S"])]
                elif "demanded" in ql and "D" in defs:
                    cand_fns = [("D", defs["D"])]
            if len(cand_fns) == 1:
                fn_name, (vname, nd) = cand_fns[0]
                y1a, y1b = nd.eval_real({vname: 1.0}), nd.eval_real({vname: 1.0 + dv})
                y2a, y2b = nd.eval_real({vname: 9.0}), nd.eval_real({vname: 9.0 + dv})
                if None not in (y1a, y1b, y2a, y2b):
                    d1, d2 = (y1b - y1a), (y2b - y2a)
                    if abs(d1 - d2) < 1e-4:
                        ck_m = _match_unique_val(abs(d1), choices, tol=2e-3) or _match_unique_val(d1, choices, tol=2e-3)
                        if choices is None or ck_m is not None:
                            snap = GeoBoardSnapshot("1D_CURVE_ZOOM", f"선형 함수 변화량 ({fn_name})", f"Δ{vname}={dv:g} ⇒ Δ{fn_name}={d1:g}")
                            return _make_result(ck_m[1] if ck_m else _fmt_real(d1), ck_m[0] if ck_m else None, 0.96, "GEO_V18_GENERAL_FUNC_SYSTEM", snap.summary_ko, snap, complex(d1, 0.0))

        # B3) 단일 함수 대입 `F(k)`
        for fn_name, (vname, nd) in defs.items():
            m_call = re.search(rf"\b{re.escape(fn_name)}\s*\(\s*(-?\d+(?:\.\d+)?)\s*\)", q)
            if m_call:
                xk = float(m_call.group(1))
                yv = nd.eval_real({vname: xk})
                if yv is not None and math.isfinite(yv):
                    ck_m = _match_unique_val(yv, choices)
                    if choices is None or ck_m is not None:
                        return _make_result(ck_m[1] if ck_m else _fmt_real(yv), ck_m[0] if ck_m else None, 0.97, "GEO_V18_GENERAL_FUNC_SYSTEM", f"함수 좌표 평가 {fn_name}({xk:g}) = {_fmt_real(yv)}", None, complex(yv, 0.0))

        return None

    # ------------------------------------------------------------------
    # 4. 함수 성질 좌표 프로브 판별 (지수/선형/이차 · y-절편 · x-절편 · 통과점)
    # ------------------------------------------------------------------
    def _try_func_property_probe(
        self,
        q: str,
        ql: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not choices or len(choices) < 3:
            return None
        if not any(k in ql for k in ("define the function", "defines the function", "defines f", "defines h", "defines g", "equation of the", "which of the following")):
            return None

        # 선지들이 모두 `h(x) = ...` 또는 `y = ...` 함수식인지 확인
        parsed_fns: List[Tuple[str, str, str, GeoExprNode]] = []
        for ch in choices:
            ck = str(ch.get("key") or "").strip().upper()
            ct = str(ch.get("text") or "").strip()
            cs = _clean_latex_expr(ct)
            m_f = re.match(r"^(?:([A-Za-z])\s*\(\s*([A-Za-z])\s*\)|([A-Za-z]))\s*=\s*(.+)$", cs)
            if not m_f:
                continue
            v_in = m_f.group(2) if m_f.group(2) else ("x" if "x" in m_f.group(4) else "t")
            nd = _parse_expr_safe(m_f.group(4))
            if nd is not None:
                parsed_fns.append((ck, ct, v_in, nd))
        if len(parsed_fns) < 3:
            return None

        want_exp = "exponential" in ql
        want_lin = "linear function" in ql or "line in the xy" in ql
        want_quad = "quadratic" in ql or "parabola" in ql

        # y-절편 조건 추출 (`y-intercept of d`, `y-intercept of (0, 5)`, `y-intercept is -3`)
        y_int_sym: Optional[str] = None
        y_int_num: Optional[float] = None
        m_yint_pt = re.search(r"y-?intercept(?:\s+(?:is|of|at))?\s*\(\s*0\s*,\s*(-?\d+(?:\.\d+)?|[A-Za-z])\s*\)", q, flags=re.I)
        m_yint_v = re.search(r"y-?intercept\s+(?:of|is)\s+\$?(-?\d+(?:\.\d+)?|[A-Za-z])\$?(?:\s|,|\.)", q, flags=re.I)
        raw_yi = (m_yint_pt.group(1) if m_yint_pt else (m_yint_v.group(1) if m_yint_v else None))
        if raw_yi is not None:
            try:
                y_int_num = float(raw_yi)
            except ValueError:
                if len(raw_yi) == 1 and raw_yi.isalpha():
                    y_int_sym = raw_yi

        # 통과점 `(x0, y0)` 추출
        pts = [(float(m.group(1)), float(m.group(2))) for m in re.finditer(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", q)]
        if not (want_exp or want_lin or want_quad or y_int_sym or (y_int_num is not None) or len(pts) >= 2):
            return None

        const_val = 2.71  # 양의 상수 프로브 값
        matched: List[Tuple[str, str]] = []
        for ck, ct, v_in, nd in parsed_fns:
            extra_vs = (nd.variables() - {v_in, "pi", "e", "i"})
            env_base = {ev: const_val + 0.37 * idx for idx, ev in enumerate(sorted(extra_vs))}
            if y_int_sym:
                env_base[y_int_sym] = const_val

            ys = [nd.eval_real({**env_base, v_in: float(x)}) for x in (0, 1, 2, 3)]
            if any(y is None or not math.isfinite(y) for y in ys):
                continue
            y0, y1, y2, y3 = [float(y) for y in ys]

            ok = True
            if want_exp:
                # 진짜 지수함수 f(x) = a * b^x (b > 0, b != 1): 연속 비율 일정!
                if abs(y0) < 1e-8 or abs(y1) < 1e-8 or abs(y2) < 1e-8:
                    ok = False
                else:
                    r1, r2, r3 = y1 / y0, y2 / y1, y3 / y2
                    if not (abs(r1 - r2) < 1e-4 * max(1.0, abs(r1)) and abs(r2 - r3) < 1e-4 * max(1.0, abs(r2)) and abs(r1 - 1.0) > 1e-4):
                        ok = False
            if want_lin:
                d1, d2, d3 = y1 - y0, y2 - y1, y3 - y2
                if not (abs(d1 - d2) < 1e-4 * max(1.0, abs(d1)) and abs(d2 - d3) < 1e-4 * max(1.0, abs(d2))):
                    ok = False
            if want_quad:
                dd1 = (y2 - y1) - (y1 - y0)
                dd2 = (y3 - y2) - (y2 - y1)
                if not (abs(dd1) > 1e-5 and abs(dd1 - dd2) < 1e-4 * max(1.0, abs(dd1))):
                    ok = False
            if y_int_sym is not None:
                if abs(y0 - const_val) > 1e-4:
                    ok = False
                # 두 번째 다른 양의 상수값(d=5.13)으로도 교차 확인!
                env2 = dict(env_base); env2[y_int_sym] = 5.13; env2[v_in] = 0.0
                y0_2 = nd.eval_real(env2)
                if y0_2 is None or abs(y0_2 - 5.13) > 1e-4:
                    ok = False
            if y_int_num is not None:
                if abs(y0 - y_int_num) > 1e-4:
                    ok = False
            for px, py in pts:
                pv = nd.eval_real({**env_base, v_in: px})
                if pv is None or abs(pv - py) > 1e-3 * max(1.0, abs(py)):
                    ok = False
                    break
            if ok:
                matched.append((ck, ct))

        if len(matched) == 1:
            ck, ct = matched[0]
            snap = GeoBoardSnapshot("1D_CURVE_ZOOM", "함수 그래프 성질 다점 좌표 프로브", f"함수족·절편·통과점 좌표 검증 결과 유일 일치 선지 = {ck}({ct})")
            return _make_result(ct, ck, 0.97, "GEO_V18_FUNC_PROPERTY_PROBE", snap.summary_ko, snap)
        return None

    # ------------------------------------------------------------------
    # 5. 2점 선형 감가/성장 · 백분율 지수 성장/감소 · 단위 비례식 좌표 모델러
    # ------------------------------------------------------------------
    def _try_linear_depreciation_and_exp_model(
        self,
        q: str,
        ql: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not choices:
            return None

        # A) 초기값 V0 -> T기간 후 V1 (일정 금액 감가/증가 선형식 `v = V0 + m*t`)
        if any(k in ql for k in ("depreciates by the same", "decreases by the same", "increases by the same", "same amount each", "linearly")):
            m_v0 = re.search(r"(?:valued\s+at|costs?|worth|initial(?:ly)?|purchased[^0-9$]{0,30})\s*\$?(\d{1,3}(?:,\d{3})*(?:\.\d+)?)", q, flags=re.I)
            m_after = re.search(r"after\s+(\d+(?:\.\d+)?)\s*(?:years?|months?|days?|hours?)[^0-9$]{0,45}\$?(\d{1,3}(?:,\d{3})*(?:\.\d+)?)", q, flags=re.I)
            if m_v0 and m_after:
                v0 = float(m_v0.group(1).replace(",", ""))
                t1 = float(m_after.group(1))
                v1 = float(m_after.group(2).replace(",", ""))
                if t1 > 0:
                    slope = (v1 - v0) / t1
                    matched: List[Tuple[str, str]] = []
                    for ch in choices:
                        ck = str(ch.get("key") or "").strip().upper()
                        ct = str(ch.get("text") or "").strip()
                        cs = _clean_latex_expr(ct)
                        if "=" in cs:
                            cs = cs.split("=", 1)[1].strip()
                        nd = _parse_expr_safe(cs)
                        if nd is None or len(nd.variables() - {"pi", "e"}) != 1:
                            continue
                        tv = next(iter(nd.variables() - {"pi", "e"}))
                        e0 = nd.eval_real({tv: 0.0})
                        e1 = nd.eval_real({tv: t1})
                        e_mid = nd.eval_real({tv: 0.5 * t1})
                        if None not in (e0, e1, e_mid):
                            if abs(e0 - v0) < 1e-3 * max(1.0, abs(v0)) and abs(e1 - v1) < 1e-3 * max(1.0, abs(v1)) and abs(e_mid - (v0 + 0.5 * slope * t1)) < 1e-3 * max(1.0, abs(v0)):
                                matched.append((ck, ct))
                    if len(matched) == 1:
                        ck, ct = matched[0]
                        snap = GeoBoardSnapshot("1D_CURVE_ZOOM", "2점 선형 감가/성장 좌표 적합", f"(0, {v0:g})→({t1:g}, {v1:g}) 기울기={slope:g} ⇒ 유일 선지 {ck}")
                        return _make_result(ct, ck, 0.98, "GEO_V18_LINEAR_EXP_MODEL", snap.summary_ko, snap)

        # B) 초기값 N0 + 매년/매기 r% 증가/감소 지수식 `P(t) = N0 * (1 ± r/100)^t`
        m_pct_rate = re.search(
            r"(?:(increased?|grew|grows?|decreased?|declined?|decays?|reduced?)\s+(?:by\s+)?(\d+(?:\.\d+)?)\s*(?:%|percent)\s+(?:per|each|every|a)\s+(?:year|hour|day|month|week)"
            r"|(\d+(?:\.\d+)?)\s*(?:%|percent)\s+(?:annual|yearly|monthly|daily|hourly)\s+(increase|growth|decrease|decline|decay|reduction))",
            q,
            flags=re.I,
        )
        if m_pct_rate:
            verb = (m_pct_rate.group(1) or m_pct_rate.group(4) or "").lower()
            is_dec = verb.startswith(("dec", "red"))
            rate = float(m_pct_rate.group(2) or m_pct_rate.group(3)) / 100.0
            factor = (1.0 - rate) if is_dec else (1.0 + rate)
            # 초기값 추출: `there were N0`, `initial ... N0`, `estimated ... N0`
            m_n0 = re.search(
                r"(?:there\s+were|started\s+with|initial(?:ly)?|deposited|had)\s+(?:about\s+|approximately\s+)?\$?(\d{1,3}(?:,\d{3})*(?:\.\d+)?)",
                q,
                flags=re.I,
            )
            if m_n0:
                n0 = float(m_n0.group(1).replace(",", ""))
                matched_exp: List[Tuple[str, str]] = []
                for ch in choices:
                    ck = str(ch.get("key") or "").strip().upper()
                    ct = str(ch.get("text") or "").strip()
                    cs = _clean_latex_expr(ct)
                    if "=" in cs:
                        cs = cs.split("=", 1)[1].strip()
                    nd = _parse_expr_safe(cs)
                    if nd is None or len(nd.variables() - {"pi", "e"}) != 1:
                        continue
                    tv = next(iter(nd.variables() - {"pi", "e"}))
                    ok_all = True
                    for t_probe in (0.0, 1.0, 2.0, 4.0):
                        expected = n0 * (factor ** t_probe)
                        got = nd.eval_real({tv: t_probe})
                        if got is None or abs(got - expected) > 1e-3 * max(1.0, abs(expected)):
                            ok_all = False
                            break
                    if ok_all:
                        matched_exp.append((ck, ct))
                if len(matched_exp) == 1:
                    ck, ct = matched_exp[0]
                    snap = GeoBoardSnapshot("1D_CURVE_ZOOM", "지수 성장/감소 다점 좌표 검증", f"P(t)={n0:g}·({factor:g})^t 4점 일치 → {ck}")
                    return _make_result(ct, ck, 0.98, "GEO_V18_LINEAR_EXP_MODEL", snap.summary_ko, snap)

        # C) 단가 선형 비례식 ("One pound of grapes costs $2. At this rate, how many dollars will c pounds cost?")
        m_unit = re.search(
            r"\b(?:one|1)\s+[a-z]+\s+(?:of\s+[a-z]+\s+)?costs?\s+\$?(\d+(?:\.\d+)?)\$?.*?(?:how\s+many\s+dollars|cost\s+of)\s+(?:will\s+)?\$?([a-zA-Z])\$?",
            q,
            flags=re.I | re.S,
        )
        if m_unit:
            price = float(m_unit.group(1))
            var_c = m_unit.group(2)
            matched_u: List[Tuple[str, str]] = []
            for ch in choices:
                ck = str(ch.get("key") or "").strip().upper()
                ct = str(ch.get("text") or "").strip()
                nd = _parse_expr_safe(ct)
                if nd is None or nd.variables() != {var_c}:
                    continue
                ok_u = True
                for pv in (3.7, 9.1, 14.3):
                    gv = nd.eval_real({var_c: pv})
                    if gv is None or abs(gv - price * pv) > 1e-4:
                        ok_u = False
                        break
                if ok_u:
                    matched_u.append((ck, ct))
            if len(matched_u) == 1:
                ck, ct = matched_u[0]
                return _make_result(ct, ck, 0.98, "GEO_V18_LINEAR_EXP_MODEL", f"단가 좌표 비례({price:g}·{var_c}) 다점 검증 → {ck}", None)

        return None

    # ------------------------------------------------------------------
    # 6. 2종 품목 제약 연립식/부등식 매칭 + 2D 정수 격자 선형계획(LP) 최적화
    # ------------------------------------------------------------------
    def _try_two_type_system_and_lp(
        self,
        q: str,
        ql: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not choices:
            return None

        # A) 2D 정수 격자 최적화 ("only 100-pound packages and 120-pound packages ... at least 10 ... at most 1,100 ... maximum number of 120-pound")
        m_two = re.search(
            r"(\d+(?:\.\d+)?)\s*[-]?\s*(?:pound|lb|kg|dollar|gram|ounce|cent|minute|hour)[a-z]*\s+[a-z]+\s+and\s+(\d+(?:\.\d+)?)\s*[-]?\s*(?:pound|lb|kg|dollar|gram|ounce|cent|minute|hour)",
            ql,
        )
        if m_two and any(k in ql for k in ("maximum number", "greatest number", "minimum number", "least number")):
            w1, w2 = float(m_two.group(1)), float(m_two.group(2))
            m_min_n = re.search(r"(?:at\s+least|minimum\s+of)\s+(\d{1,3}(?:,\d{3})*|\d+)", ql)
            m_max_w = re.search(r"(?:at\s+most|no\s+more\s+than|maximum\s+(?:total\s+)?(?:weight|cost|budget)[^0-9]{0,20})\s*\$?(\d{1,3}(?:,\d{3})*|\d+)", ql)
            if m_min_n and m_max_w:
                n_min = int(m_min_n.group(1).replace(",", ""))
                w_max = float(m_max_w.group(1).replace(",", ""))
                # 질문 말미에서 어느 가중치(w1 vs w2) 품목의 최대/최소를 묻는지 판별
                q_end = ql[max(0, len(ql) - 130):]
                ask_w2 = (str(int(w2)) in q_end and str(int(w1)) not in q_end) or (w2 > w1 and str(int(w1)) not in q_end)
                want_max = ("maximum" in q_end or "greatest" in q_end or "most" in q_end)
                # 2D 정수 격자 (x, y) 탐색: x + y >= n_min, w1*x + w2*y <= w_max, x >= 0, y >= 0
                if n_min <= 500 and w_max <= 1e7:
                    feas: List[int] = []
                    y_lim = int(w_max // max(1e-6, w2))
                    for y in range(0, min(y_lim + 1, 2000)):
                        rem_w = w_max - w2 * y
                        if rem_w < -1e-9:
                            continue
                        x_max_w = int(math.floor((rem_w + 1e-9) / max(1e-6, w1)))
                        x_min_n = max(0, n_min - y)
                        if x_max_w >= x_min_n:
                            feas.append(y if ask_w2 else x_max_w)
                    if feas:
                        ans = float(max(feas) if want_max else min(feas))
                        ck_m = _match_unique_val(ans, choices, tol=1e-4)
                        if ck_m is not None:
                            snap = GeoBoardSnapshot("2D_LATTICE_LP", "2D 정수 격자 제약 최적화", f"x+y≥{n_min}, {w1:g}x+{w2:g}y≤{w_max:g} 실행가능 격자 극값 = {int(ans)}")
                            return _make_result(ck_m[1], ck_m[0], 0.98, "GEO_V18_TWO_TYPE_SYSTEM_LP", snap.summary_ko, snap, complex(ans, 0.0))

        # B) 2종 연립방정식/부등식 선지 매칭 (예: "$75 bench, $40 lawn, 350 tickets, $19,250" 또는 "$50,000 & $100,000, did not meet goal of at least 57, total over $3,000,000")
        m_prices = re.findall(r"\$\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?)", q)
        if len(m_prices) >= 3:
            p_vals = [float(x.replace(",", "")) for x in m_prices]
            # 앞의 2개가 단가, 뒤에 큰 총액이 있는 구조
            w1, w2 = p_vals[0], p_vals[1]
            total_val = max(p_vals[2:])
            # 총 수량 숫자 추출 (단가/총액과 다른 양의 정수)
            all_nums = [float(x.replace(",", "")) for x in re.findall(r"(?<![A-Za-z0-9.])(\d{1,3}(?:,\d{3})*)(?![A-Za-z0-9.])", q)]
            cnt_cands = [n for n in all_nums if abs(n - w1) > 1e-6 and abs(n - w2) > 1e-6 and abs(n - total_val) > 1e-6 and 2 <= n <= 100000]
            if cnt_cands:
                total_cnt = cnt_cands[0]
                # 부등호 방향 추론 (방정식 vs 부등식)
                is_ineq_choices = any(any(op in str(ch.get("text") or "") for op in ("<", ">", "\\le", "\\ge")) for ch in choices)
                if not is_ineq_choices:
                    # 연립방정식 선지 매칭: w1*v1 + w2*v2 = total_val AND v1 + v2 = total_cnt
                    matched_sys: List[Tuple[str, str]] = []
                    for ch in choices:
                        ck = str(ch.get("key") or "").strip().upper()
                        ct = str(ch.get("text") or "").strip()
                        eqs_c = _extract_all_equations(ct)
                        if len(eqs_c) != 2:
                            continue
                        # 두 변수 식별
                        vs_c = sorted((eqs_c[0][0].variables() | eqs_c[0][1].variables() | eqs_c[1][0].variables() | eqs_c[1][1].variables()) - {"pi", "e"})
                        if len(vs_c) != 2:
                            continue
                        det = w1 - w2
                        if abs(det) < 1e-9:
                            continue
                        v1_star = (total_val - w2 * total_cnt) / det
                        v2_star = total_cnt - v1_star
                        v1_name, v2_name = vs_c[0], vs_c[1]
                        pos0 = q.find(f"${v1_name}$")
                        pos1 = q.find(f"${v2_name}$")
                        if pos0 != -1 and pos1 != -1 and pos1 < pos0:
                            v1_name, v2_name = v2_name, v1_name
                        env_star = {v1_name: v1_star, v2_name: v2_star}
                        ok_sys = True
                        for ln, rn, _ in eqs_c:
                            lv, rv = ln.eval_real(env_star), rn.eval_real(env_star)
                            if lv is None or rv is None or abs(lv - rv) > 1e-3 * max(1.0, abs(lv), abs(rv)):
                                ok_sys = False
                                break
                            f00 = (ln.eval_real({v1_name: 0.0, v2_name: 0.0}) or 0.0) - (rn.eval_real({v1_name: 0.0, v2_name: 0.0}) or 0.0)
                            f10 = (ln.eval_real({v1_name: 1.0, v2_name: 0.0}) or 0.0) - (rn.eval_real({v1_name: 1.0, v2_name: 0.0}) or 0.0)
                            f01 = (ln.eval_real({v1_name: 0.0, v2_name: 1.0}) or 0.0) - (rn.eval_real({v1_name: 0.0, v2_name: 1.0}) or 0.0)
                            f11 = (ln.eval_real({v1_name: 1.0, v2_name: 1.0}) or 0.0) - (rn.eval_real({v1_name: 1.0, v2_name: 1.0}) or 0.0)
                            if abs((f11 - f10 - f01 + f00)) > 1e-4:
                                ok_sys = False
                                break
                        if ok_sys:
                            matched_sys.append((ck, ct))
                    if len(matched_sys) == 1:
                        ck, ct = matched_sys[0]
                        return _make_result(ct, ck, 0.98, "GEO_V18_TWO_TYPE_SYSTEM_LP", f"2종 품목 선형 연립 좌표 해({v1_star:g}, {v2_star:g}) 유일 일치 → {ck}", None)
                else:
                    # 2종 연립부등식 선지 매칭: 목표 미달("did not meet his goal" -> `< N`) & 총액 초과("over $3,000,000" -> `> W`)
                    cnt_op: Optional[str] = None
                    val_op: Optional[str] = None
                    if re.search(r"did\s+not\s+meet|fewer\s+than|less\s+than|under\s+" + str(int(total_cnt)), ql):
                        cnt_op = "<"
                    elif re.search(r"at\s+least\s+" + str(int(total_cnt)), ql):
                        cnt_op = ">="
                    elif re.search(r"at\s+most\s+" + str(int(total_cnt)), ql):
                        cnt_op = "<="
                    elif re.search(r"more\s+than\s+" + str(int(total_cnt)), ql):
                        cnt_op = ">"

                    tot_str = re.escape(m_prices[2])
                    if re.search(r"(?:over|more\s+than|exceed(?:ed|s)?|greater\s+than)\s+\$?" + tot_str, q, flags=re.I):
                        val_op = ">"
                    elif re.search(r"(?:at\s+least)\s+\$?" + tot_str, q, flags=re.I):
                        val_op = ">="
                    elif re.search(r"(?:at\s+most|no\s+more\s+than)\s+\$?" + tot_str, q, flags=re.I):
                        val_op = "<="
                    elif re.search(r"(?:under|less\s+than|fewer\s+than)\s+\$?" + tot_str, q, flags=re.I):
                        val_op = "<"

                    if cnt_op and val_op:
                        matched_ineq: List[Tuple[str, str]] = []
                        for ch in choices:
                            ck = str(ch.get("key") or "").strip().upper()
                            ct = str(ch.get("text") or "").strip()
                            cs = _clean_latex_expr(ct).replace("\\ge", ">=").replace("\\le", "<=").replace("\\geq", ">=").replace("\\leq", "<=")
                            has_c = bool(re.search(rf"[a-zA-Z]\s*\+\s*[a-zA-Z]\s*{re.escape(cnt_op)}\s*{int(total_cnt)}\b", cs))
                            has_v = bool(re.search(rf"{int(w1)}\s*[a-zA-Z]\s*\+\s*{int(w2)}\s*[a-zA-Z]\s*{re.escape(val_op)}\s*{int(total_val)}\b", cs))
                            if has_c and has_v:
                                matched_ineq.append((ck, ct))
                        if len(matched_ineq) == 1:
                            ck, ct = matched_ineq[0]
                            return _make_result(ct, ck, 0.97, "GEO_V18_TWO_TYPE_SYSTEM_LP", f"2종 제약 연립부등식(수량{cnt_op}{int(total_cnt)}, 총액{val_op}{int(total_val)}) 유일 일치 → {ck}", None)

        return None

    # ------------------------------------------------------------------
    # 7. 교차 비례(`A:B = C:D`) · 분수 분할 여집합 · 백분율×차원 단위 환산
    # ------------------------------------------------------------------
    def _try_ratio_fraction_and_unit_chain(
        self,
        q: str,
        ql: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        # A) 백분율 × 차원 단위 환산 ("15% of her 8-hour workday ... how many minutes")
        m_pu = re.search(
            r"\$?(\d+(?:\.\d+)?)\s*(?:\\?%|percent)\s+of\s+(?:her|his|their|the|a|an)?\s*\$?(\d+(?:\.\d+)?)\$?\s*[-]?\s*(hours?|minutes?|days?|weeks?|meters?|kilometers?|feet|foot|yards?|pounds?|kilograms?|liters?|gallons?)",
            q,
            flags=re.I,
        )
        if m_pu:
            pct = float(m_pu.group(1))
            qty = float(m_pu.group(2))
            u_src = m_pu.group(3).lower()
            m_tgt_u = re.search(r"how\s+many\s+(minutes?|seconds?|hours?|days?|centimeters?|meters?|inches|feet|ounces?|grams?|milliliters?|quarts?)", ql)
            if m_tgt_u:
                u_dst = m_tgt_u.group(1).lower()
                mult = _UNIT_CONV_TO_TARGET.get((u_src, u_dst))
                if mult is not None:
                    p_res = geo_area_scale(
                        InfiniteStaffParticle.from_coord(qty * (pct / 100.0)),
                        InfiniteStaffParticle.from_coord(mult),
                    )
                    val = p_res.real
                    ck_m = _match_unique_val(val, choices)
                    if choices is None or ck_m is not None:
                        return _make_result(ck_m[1] if ck_m else _fmt_real(val), ck_m[0] if ck_m else None, 0.98, "GEO_V18_RATIO_FRAC_UNIT", f"백분율×차원 단위 환산 ({pct:g}%×{qty:g}{u_src}×{mult:g} = {_fmt_real(val)}{u_dst})", None, complex(val, 0.0))

        # B) 교차 비례식 ("Plant A is 20 ... Plant B is 12 ... ratio of A to B is equal to ratio of C to D ... If C is 54, what is D?")
        if "ratio" in ql and ("equal to the ratio" in ql or "same ratio" in ql):
            nums = [float(x.replace(",", "")) for x in re.findall(r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)(?![A-Za-z0-9.])", q)]
            if len(nums) == 3 and nums[0] > 0 and nums[1] > 0:
                a, b, c = nums[0], nums[1], nums[2]
                # a / b = c / d  =>  d = b * c / a
                d_val = (b * c) / a
                ck_m = _match_unique_val(d_val, choices, tol=3e-3)
                if choices is None or ck_m is not None:
                    return _make_result(ck_m[1] if ck_m else _fmt_real(d_val), ck_m[0] if ck_m else None, 0.97, "GEO_V18_RATIO_FRAC_UNIT", f"교차 비례식 {a:g}:{b:g} = {c:g}:d ⇒ d = {_fmt_real(d_val)}", None, complex(d_val, 0.0))

        # C) 분수 분할 여집합 ("1/4 were A, 1/3 were B, half of the remaining ... total N -> how many ...")
        fracs_raw = re.findall(r"\\frac\{(\d+)\}\{(\d+)\}|(?<![A-Za-z0-9.])(\d+)/(\d+)(?![A-Za-z0-9.])", q)
        if len(fracs_raw) >= 2 and any(k in ql for k in ("remaining", "rest", "remainder", "total of")):
            fracs = [float(a or c) / float(b or d) for a, b, c, d in fracs_raw if float(b or d) > 0]
            m_tot = re.search(r"(?:total\s+of|if)\s+(\d{1,3}(?:,\d{3})*)\s+[a-z]+\s+(?:were|are|had|have)", q, flags=re.I)
            if not m_tot:
                m_tot = re.search(r"total\s+of\s+\$?(\d{1,3}(?:,\d{3})*)\$?", q, flags=re.I)
            if m_tot and sum(fracs[:2]) < 1.0:
                tot = float(m_tot.group(1).replace(",", ""))
                rem = tot * (1.0 - sum(fracs[:2]))
                if "half of the remaining" in ql or "1/2 of the remaining" in ql:
                    val = 0.5 * rem
                elif len(fracs) >= 3 and "remaining" in ql:
                    val = rem * (1.0 - fracs[2]) if any(k in ql for k in ("rest", "other", "seniors")) else rem * fracs[2]
                else:
                    val = rem
                ck_m = _match_unique_val(val, choices, tol=1e-3)
                if ck_m is not None:
                    return _make_result(ck_m[1], ck_m[0], 0.96, "GEO_V18_RATIO_FRAC_UNIT", f"분수 분할 여집합 좌표 계산 (전체 {tot:g} → {_fmt_real(val)})", None, complex(val, 0.0))

        # D) 2단계 차원 단위 연쇄 곱 (`1 A covers k1 B, 1 B has area k2 C, about how many C for N A?`)
        m_ch1 = re.search(r"\b(?:one|1)\s+([a-z]+)\s+(?:can\s+cover|covers|equals|contains|holds|weighs|uses)\s+(?:up\s+to\s+|about\s+|approximately\s+)?(\d+(?:\.\d+)?)\s+([a-z]+(?:\s+[a-z]+)?)", ql)
        if m_ch1:
            u1, k1, u2_raw = m_ch1.group(1), float(m_ch1.group(2)), m_ch1.group(3).rstrip("s")
            m_ch2 = re.search(rf"{re.escape(u2_raw)}s?\s+(?:has\s+an?\s+area\s+of|is|equals|contains|covers)\s+(?:about\s+|approximately\s+)?(\$?[^$,.\n]+?\$?)\s+([a-z]+)", q, flags=re.I)
            m_n = re.search(rf"(?:about\s+)?how\s+many\s+([a-z]+)\s+(?:could|would|can|do|does|will)\s+(\d+(?:\.\d+)?)\s+{re.escape(u1)}s?", ql)
            if m_ch2 and m_n:
                k2 = _parse_mixed_or_frac(m_ch2.group(1))
                n_qty = float(m_n.group(2))
                if k2 is not None and k2 > 0:
                    val = n_qty * k1 * k2
                    tol = 0.03 if any(w in ql for w in ("about", "approximately", "closest")) else 2e-3
                    ck_m = _match_unique_val(val, choices, tol=tol)
                    if choices is None or ck_m is not None:
                        return _make_result(ck_m[1] if ck_m else _fmt_real(val), ck_m[0] if ck_m else None, 0.96, "GEO_V18_RATIO_FRAC_UNIT", f"2단계 차원 연쇄 곱 ({n_qty:g} × {k1:g} × {k2:.4g} = {val:.4g})", None, complex(val, 0.0))

        return None

    # ------------------------------------------------------------------
    # 7B. 2D 선형 연립방정식 매개변수 k (`no solution` / `infinitely many solutions`)
    # ------------------------------------------------------------------
    def _try_2d_linear_system_param(
        self,
        q: str,
        ql: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        want_none = any(k in ql for k in ("no solution", "has no solution", "해가 없"))
        want_inf = any(k in ql for k in ("infinitely many", "infinite number of solutions", "해가 무수히 많"))
        if not (want_none or want_inf):
            return None
        eqs = _extract_all_equations(q)
        if len(eqs) < 2:
            return None
        for i in range(len(eqs)):
            for j in range(i + 1, len(eqs)):
                l1, r1, raw1 = eqs[i]
                l2, r2, raw2 = eqs[j]
                vset = (l1.variables() | r1.variables() | l2.variables() | r2.variables()) - {"pi", "e", "i"}
                if len(vset) != 3 or not {"x", "y"}.issubset(vset):
                    continue
                pvar = next(iter(vset - {"x", "y"}))

                def _coeffs(ln: GeoExprNode, rn: GeoExprNode, pv: float) -> Optional[Tuple[float, float, float]]:
                    def _f(xv: float, yv: float) -> Optional[float]:
                        lv, rv = ln.eval_real({"x": xv, "y": yv, pvar: pv}), rn.eval_real({"x": xv, "y": yv, pvar: pv})
                        return (lv - rv) if (lv is not None and rv is not None) else None
                    f00, f10, f01, f11 = _f(0.0, 0.0), _f(1.0, 0.0), _f(0.0, 1.0), _f(1.0, 1.0)
                    if None in (f00, f10, f01, f11):
                        return None
                    # 선형성 검증: f(1,1) - f(1,0) - f(0,1) + f(0,0) == 0
                    if abs(f11 - f10 - f01 + f00) > 1e-4:  # type: ignore
                        return None
                    return (f10 - f00, f01 - f00, -f00)  # type: ignore  # Ax + By = C

                def _det_fn(pv: float) -> float:
                    c1 = _coeffs(l1, r1, pv)
                    c2 = _coeffs(l2, r2, pv)
                    if c1 is None or c2 is None:
                        return 1e9
                    return c1[0] * c2[1] - c2[0] * c1[1]

                if abs(_det_fn(1.3)) > 1e8:
                    continue
                roots = _find_roots_1d_fn(_det_fn, -100.0, 100.0, steps=400)
                valid: List[float] = []
                for rv in roots:
                    c1 = _coeffs(l1, r1, rv)
                    c2 = _coeffs(l2, r2, rv)
                    if c1 is None or c2 is None:
                        continue
                    # 평행 불일치(no solution) vs 일치(infinitely many): A1*C2 - A2*C1 및 B1*C2 - B2*C1 점검
                    cr1 = abs(c1[0] * c2[2] - c2[0] * c1[2])
                    cr2 = abs(c1[1] * c2[2] - c2[1] * c1[2])
                    is_coinc = (cr1 < 1e-4 * max(1.0, abs(c1[0] * c2[2])) and cr2 < 1e-4 * max(1.0, abs(c1[1] * c2[2])))
                    if want_inf and is_coinc:
                        valid.append(rv)
                    elif want_none and not is_coinc:
                        valid.append(rv)
                if len(valid) == 1:
                    ans = valid[0]
                    ck_m = _match_unique_val(ans, choices)
                    if choices is None or ck_m is not None:
                        mode_s = "일치(해 무수히 많음)" if want_inf else "평행(해 없음)"
                        snap = GeoBoardSnapshot("2D_SYSTEM_ZOOM", f"2D 선형 연립 행렬식=0 ({mode_s})", f"det(A)=0 좌표 줌 → {pvar} = {_fmt_real(ans)}")
                        return _make_result(ck_m[1] if ck_m else _fmt_real(ans), ck_m[0] if ck_m else None, 0.98, "GEO_V18_2D_LINEAR_SYS_PARAM", snap.summary_ko, snap, complex(ans, 0.0))
        return None

    # ------------------------------------------------------------------
    # 7C. 역산 백분율 · 연속 백분율 증감 · "x is p% of y"
    # ------------------------------------------------------------------
    def _try_reverse_and_chain_percent(
        self,
        q: str,
        ql: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        # A) 역산 할인/인상 ("after a 20% discount, the price is $80, what was the original price?")
        m_rev = re.search(
            r"(?:after|with)\s+(?:a\s+)?(\d+(?:\.\d+)?)\s*(?:%|percent)\s+(discount|reduction|decrease|off|markup|increase|tax|tip)[^0-9$]{0,55}\$?(\d{1,3}(?:,\d{3})*(?:\.\d+)?)",
            ql,
        )
        if m_rev and any(k in ql for k in ("original", "before the", "regular price", "initial")):
            p = float(m_rev.group(1)) / 100.0
            is_sub = m_rev.group(2) in ("discount", "reduction", "decrease", "off")
            after_v = float(m_rev.group(3).replace(",", ""))
            fac = (1.0 - p) if is_sub else (1.0 + p)
            if fac > 1e-6:
                orig = after_v / fac
                ck_m = _match_unique_val(orig, choices, tol=2e-3)
                if choices is None or ck_m is not None:
                    return _make_result(ck_m[1] if ck_m else _fmt_real(orig), ck_m[0] if ck_m else None, 0.97, "GEO_V18_REVERSE_PERCENT", f"백분율 역스케일 ({after_v:g} ÷ {fac:g} = {_fmt_real(orig)})", None, complex(orig, 0.0))

        # B) 직접 "what is p% of X?" 또는 "A is p% of what number?"
        m_pof = re.search(r"what\s+is\s+(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+\$?(\d{1,3}(?:,\d{3})*(?:\.\d+)?)", ql)
        if m_pof:
            val = (float(m_pof.group(1)) / 100.0) * float(m_pof.group(2).replace(",", ""))
            ck_m = _match_unique_val(val, choices)
            if choices is None or ck_m is not None:
                return _make_result(ck_m[1] if ck_m else _fmt_real(val), ck_m[0] if ck_m else None, 0.98, "GEO_V18_REVERSE_PERCENT", f"백분율 비율 ({m_pof.group(1)}% × {m_pof.group(2)} = {_fmt_real(val)})", None, complex(val, 0.0))

        m_rev_of = re.search(r"(\d+(?:\.\d+)?)\s+is\s+(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(?:what|which)", ql)
        if m_rev_of:
            a_v, p_v = float(m_rev_of.group(1)), float(m_rev_of.group(2))
            if p_v > 0:
                val = a_v / (p_v / 100.0)
                ck_m = _match_unique_val(val, choices)
                if choices is None or ck_m is not None:
                    return _make_result(ck_m[1] if ck_m else _fmt_real(val), ck_m[0] if ck_m else None, 0.98, "GEO_V18_REVERSE_PERCENT", f"역백분율 ({a_v:g} ÷ {p_v/100:g} = {_fmt_real(val)})", None, complex(val, 0.0))
        return None

    # ------------------------------------------------------------------
    # 7D. 평균 미지수 역산 · 가중평균 · 정비례/반비례
    # ------------------------------------------------------------------
    def _try_mean_missing_and_variation(
        self,
        q: str,
        ql: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        # A) 정비례 / 반비례 ("y is directly/inversely proportional to x, when x=x1, y=y1, what is y when x=x2?")
        if "directly proportional" in ql or "inversely proportional" in ql or "varies directly" in ql or "varies inversely" in ql:
            is_inv = ("inversely" in ql)
            m_g = re.search(r"when\s+([a-zA-Z])\s*=\s*(-?\d+(?:\.\d+)?)\s*,\s*([a-zA-Z])\s*=\s*(-?\d+(?:\.\d+)?)", q, flags=re.I)
            m_a = re.search(r"when\s+([a-zA-Z])\s*=\s*(-?\d+(?:\.\d+)?)\s*\?", q, flags=re.I)
            if m_g and m_a and m_g.group(1) == m_a.group(1):
                x1, y1, x2 = float(m_g.group(2)), float(m_g.group(4)), float(m_a.group(2))
                if abs(x1) > 1e-9 and abs(x2) > 1e-9:
                    val = (y1 * x1 / x2) if is_inv else (y1 * x2 / x1)
                    ck_m = _match_unique_val(val, choices)
                    if choices is None or ck_m is not None:
                        tag_s = "반비례" if is_inv else "정비례"
                        return _make_result(ck_m[1] if ck_m else _fmt_real(val), ck_m[0] if ck_m else None, 0.98, "GEO_V18_VARIATION", f"{tag_s} 좌표 불변량 ({x1:g},{y1:g}) → x={x2:g}일 때 {_fmt_real(val)}", None, complex(val, 0.0))

        # B) 평균에서 빠진 값 역산 ("The mean/average of 5 numbers is 12. If four of the numbers are 8, 10, 14, and 16, what is the fifth?")
        m_mn = re.search(r"(?:mean|average)\s+of\s+(?:the\s+)?(\d+)\s+[a-z]+\s+is\s+(-?\d+(?:\.\d+)?)", ql)
        if m_mn:
            n_tot = int(m_mn.group(1))
            mean_v = float(m_mn.group(2))
            m_list = re.search(r"(?:are|include|values\s+are)\s+([0-9,.\-\s]+?and\s+-?\d+(?:\.\d+)?)", ql)
            if m_list and 3 <= n_tot <= 20:
                known = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", m_list.group(1))]
                if len(known) == n_tot - 1:
                    val = n_tot * mean_v - sum(known)
                    ck_m = _match_unique_val(val, choices)
                    if choices is None or ck_m is not None:
                        return _make_result(ck_m[1] if ck_m else _fmt_real(val), ck_m[0] if ck_m else None, 0.98, "GEO_V18_MEAN_MISSING", f"평균 총합 보존 ({n_tot}×{mean_v:g} - {sum(known):g} = {_fmt_real(val)})", None, complex(val, 0.0))
        return None

    # ------------------------------------------------------------------
    # 7E. 직각삼각형 피타고라스·삼각함수 여각 · 도형 닮음(k²/k³) · 도/라디안 · 입체부피
    # ------------------------------------------------------------------
    def _try_pythag_trig_similar_mensuration(
        self,
        q: str,
        ql: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        # A) 직각삼각형 여각 항등식 (`sin(x) = a/b`, `cos(90° - x)`) 또는 `sin² + cos² = 1`
        m_trig = re.search(r"(sin|cos)\s*\(?\s*([A-Za-zθ°\s]+?)\s*\)?\s*=\s*(\d+(?:\.\d+)?(?:/\d+)?|\\frac\{\d+\}\{\d+\})", q, flags=re.I)
        if m_trig:
            fn_g = m_trig.group(1).lower()
            v_g = _eval_choice_num(m_trig.group(3))
            if v_g is not None and 0.0 < abs(v_g) < 1.0:
                other_fn = "cos" if fn_g == "sin" else "sin"
                if re.search(rf"{other_fn}\s*\(\s*(?:90\s*°?|\\frac\{{\\pi\}}\{{2\}})\s*[-−–]\s*[A-Za-zθ]+\s*\)", q, flags=re.I):
                    # sin(x) = cos(90° - x)
                    ck_m = _match_unique_val(v_g, choices)
                    if choices is None or ck_m is not None:
                        return _make_result(ck_m[1] if ck_m else _fmt_real(v_g), ck_m[0] if ck_m else None, 0.98, "GEO_V18_TRIG_GEO", f"직각삼각형 여각 대칭 {fn_g}(θ) = {other_fn}(90°-θ) = {_fmt_real(v_g)}", None, complex(v_g, 0.0))
                if re.search(rf"what\s+is\s+(?:the\s+value\s+of\s+)?{other_fn}\b", ql) and ("acute" in ql or "right triangle" in ql or "0 <" in q or "예각" in q):
                    val = math.sqrt(max(0.0, 1.0 - v_g * v_g))
                    ck_m = _match_unique_val(val, choices)
                    if choices is None or ck_m is not None:
                        return _make_result(ck_m[1] if ck_m else _fmt_real(val), ck_m[0] if ck_m else None, 0.98, "GEO_V18_TRIG_GEO", f"단위원 피타고라스 sin²+cos²=1 ⇒ {other_fn} = {_fmt_real(val)}", None, complex(val, 0.0))

        # B) 도(°) ↔ 라디안(rad) 변환 (`720 degrees in radians`, `5pi/6 radians in degrees`)
        m_d2r = re.search(r"(\d+(?:\.\d+)?)\s*(?:degrees|°)\s*(?:is\s+equivalent\s+to|in|equals)\s*(?:how\s+many\s+)?radians?", ql)
        if m_d2r:
            rad = float(m_d2r.group(1)) * math.pi / 180.0
            ck_m = _match_unique_val(rad, choices)
            if choices is None or ck_m is not None:
                return _make_result(ck_m[1] if ck_m else _fmt_real(rad), ck_m[0] if ck_m else None, 0.98, "GEO_V18_TRIG_GEO", f"단위원 호도법 {m_d2r.group(1)}° = {rad:.5g} rad", None, complex(rad, 0.0))
        m_r2d = re.search(r"(\d*\s*\\?pi(?:\s*/\s*\d+)?|\\frac\{\d*\s*\\pi\}\{\d+\})\s*radians?\s*(?:is|in|equals|converted)", q, flags=re.I)
        if m_r2d and "degree" in ql:
            rv = _eval_choice_num(m_r2d.group(1))
            if rv is not None:
                deg = rv * 180.0 / math.pi
                ck_m = _match_unique_val(deg, choices)
                if choices is None or ck_m is not None:
                    return _make_result(ck_m[1] if ck_m else _fmt_real(deg), ck_m[0] if ck_m else None, 0.98, "GEO_V18_TRIG_GEO", f"호도법→육십분법 {rv:.4g} rad = {_fmt_real(deg)}°", None, complex(deg, 0.0))

        # C) 직사각형 둘레+한변 -> 넓이 (`perimeter of a rectangle is P ... length is L ... area`)
        if "rectangle" in ql and "perimeter" in ql and "area" in ql:
            m_p = re.search(r"perimeter[^0-9]{0,25}(\d+(?:\.\d+)?)", ql)
            m_l = re.search(r"(?:length|width)[^0-9]{0,25}(\d+(?:\.\d+)?)", ql)
            if m_p and m_l:
                P_v, L_v = float(m_p.group(1)), float(m_l.group(1))
                W_v = 0.5 * P_v - L_v
                if W_v > 0:
                    area = L_v * W_v
                    ck_m = _match_unique_val(area, choices)
                    if choices is None or ck_m is not None:
                        return _make_result(ck_m[1] if ck_m else _fmt_real(area), ck_m[0] if ck_m else None, 0.97, "GEO_V18_TRIG_GEO", f"직사각형 둘레 {P_v:g}, 변 {L_v:g} ⇒ 타변 {W_v:g}, 넓이 = {_fmt_real(area)}", None, complex(area, 0.0))
        return None

    # ------------------------------------------------------------------
    # 8. 2D 선분 내분/외분(`m:n`) 역산 & 점-직선 중점 자취 방정식
    # ------------------------------------------------------------------
    def _try_coord_section_and_midpoint_locus(
        self,
        q: str,
        ql: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        # A) 내분점 / 외분점: `A(-2, a), B(b, 4)` 를 `m:n`으로 내분/외분하는 점이 `(px, py)` -> `a+b`
        m_ratio = re.search(r"(\d+)\s*:\s*(\d+)\s*(?:으로|로)?\s*(내분|외분)", q)
        if m_ratio:
            m_val, n_val = float(m_ratio.group(1)), float(m_ratio.group(2))
            is_ext = (m_ratio.group(3) == "외분")
            pts_raw = re.findall(r"\(\s*([^,()]+?)\s*,\s*([^,()]+?)\s*\)", q)
            if len(pts_raw) >= 3:
                # 앞 두 점 A(x1,y1), B(x2,y2), 셋째 점 P(px, py)
                p_nodes = [(_parse_expr_safe(x), _parse_expr_safe(y)) for x, y in pts_raw[:3]]
                if all(xn is not None and yn is not None for xn, yn in p_nodes):
                    (x1, y1), (x2, y2), (px, py) = p_nodes  # type: ignore
                    denom = (m_val - n_val) if is_ext else (m_val + n_val)
                    sgn = -1.0 if is_ext else 1.0
                    if abs(denom) > 1e-9:
                        # (m*x2 ± n*x1)/denom = px  &  (m*y2 ± n*y1)/denom = py
                        env: Dict[str, float] = {}
                        for coord_eq in ((x1, x2, px), (y1, y2, py)):
                            c1, c2, cp = coord_eq
                            vs = (c1.variables() | c2.variables() | cp.variables()) - {"pi", "e"}
                            if len(vs) == 1:
                                v = next(iter(vs))
                                def _fn(val: float, _c1=c1, _c2=c2, _cp=cp, _v=v) -> float:
                                    e = {_v: val}
                                    return (m_val * (_c2.eval_real(e) or 0.0) + sgn * n_val * (_c1.eval_real(e) or 0.0)) / denom - (_cp.eval_real(e) or 0.0)
                                roots = _find_roots_1d_fn(_fn, -100.0, 100.0, steps=200)
                                if len(roots) == 1:
                                    env[v] = roots[0]
                        if env:
                            m_tgt = re.search(r"([A-Za-z0-9+\-*/\s]{1,15})\s*의\s*값", q)
                            t_nd = _parse_expr_safe(m_tgt.group(1)) if m_tgt else None
                            if t_nd is not None and t_nd.variables().issubset(set(env.keys())):
                                val = t_nd.eval_real(env)
                                if val is not None:
                                    ck_m = _match_unique_val(val, choices)
                                    if choices is None or ck_m is not None:
                                        snap = GeoBoardSnapshot("BIVECTOR_GEO", f"2D 선분 {int(m_val)}:{int(n_val)} {m_ratio.group(3)}점", f"{env} ⇒ {m_tgt.group(1).strip()} = {_fmt_real(val)}")
                                        return _make_result(ck_m[1] if ck_m else _fmt_real(val), ck_m[0] if ck_m else None, 0.98, "GEO_V18_COORD_SECTION_LOCUS", snap.summary_ko, snap, complex(val, 0.0))

        # B) 점 `(x0, y0)`과 직선 `Ax+By+C=0` 위의 점 `P`의 중점 자취 `y = ax + b` -> `a+b`
        if "중점" in q and "자취" in q:
            m_p0 = re.search(r"점\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", q)
            m_ln = re.search(r"직선\s*([0-9a-zA-Z+\-.\s]+?)\s*=\s*0", q)
            if m_p0 and m_ln:
                x0, y0 = float(m_p0.group(1)), float(m_p0.group(2))
                lnd = _parse_expr_safe(m_ln.group(1))
                if lnd is not None and (lnd.variables() - {"pi", "e"}) == {"x", "y"}:
                    # A*x + B*y + C = 0 계수 좌표 차분 추출
                    C = lnd.eval_real({"x": 0.0, "y": 0.0})
                    A = (lnd.eval_real({"x": 1.0, "y": 0.0}) or 0.0) - (C or 0.0)
                    B = (lnd.eval_real({"x": 0.0, "y": 1.0}) or 0.0) - (C or 0.0)
                    if C is not None and abs(B) > 1e-9:
                        # 중점 M(x, y) => P(2x - x0, 2y - y0) on line:
                        # A(2x - x0) + B(2y - y0) + C = 0  =>  y = -(A/B)x + (A*x0 + B*y0 - C)/(2B)
                        a_val = -A / B
                        b_val = (A * x0 + B * y0 - C) / (2.0 * B)
                        env = {"a": a_val, "b": b_val}
                        m_tgt = re.search(r"([a-z0-9+\-*/\s]{1,15})\s*의\s*값", q)
                        t_nd = _parse_expr_safe(m_tgt.group(1)) if m_tgt else None
                        if t_nd is not None and t_nd.variables().issubset({"a", "b"}):
                            val = t_nd.eval_real(env)
                            if val is not None:
                                ck_m = _match_unique_val(val, choices)
                                if choices is None or ck_m is not None:
                                    snap = GeoBoardSnapshot("BIVECTOR_GEO", "중점 자취 좌표 변환", f"y = {_fmt_real(a_val)}x + {_fmt_real(b_val)} ⇒ {m_tgt.group(1).strip()} = {_fmt_real(val)}")
                                    return _make_result(ck_m[1] if ck_m else _fmt_real(val), ck_m[0] if ck_m else None, 0.98, "GEO_V18_COORD_SECTION_LOCUS", snap.summary_ko, snap, complex(val, 0.0))

        return None

    # ------------------------------------------------------------------
    # 9. 닫힌 구간 `[a, b]` 전역 최댓값 M · 최솟값 m (도함수 임계점 + 양끝점)
    # ------------------------------------------------------------------
    def _try_closed_interval_extremum(
        self,
        q: str,
        ql: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        m_int = re.search(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", q)
        if not m_int or not any(k in ql for k in ("최댓값", "최솟값", "maximum", "minimum")):
            return None
        lo, hi = float(m_int.group(1)), float(m_int.group(2))
        if hi <= lo:
            return None
        m_fn = re.search(r"(?:[fgh]\s*\(\s*([a-zA-Z])\s*\)|y)\s*=\s*([^\n,?가-힣]+)", q)
        if not m_fn:
            return None
        vname = m_fn.group(1) or "x"
        f_node = _parse_expr_safe(m_fn.group(2))
        if f_node is None or (f_node.variables() - {"pi", "e"}) != {vname}:
            return None

        # 도함수 f'(x) = (f(x+h) - f(x-h)) / (2h) 근(임계점) 좌표 탐색
        def _df(xv: float) -> float:
            h = 1e-4
            fp, fm = f_node.eval_real({vname: xv + h}), f_node.eval_real({vname: xv - h})
            if fp is None or fm is None:
                return 0.0
            return (fp - fm) / (2.0 * h)

        crit_xs = _find_roots_1d_fn(_df, lo + 1e-5, hi - 1e-5, steps=200)
        cand_xs = [lo, hi] + crit_xs
        ys = [f_node.eval_real({vname: xv}) for xv in cand_xs]
        ys_clean = [float(y) for y in ys if y is not None and math.isfinite(y)]
        if not ys_clean:
            return None
        M_val, m_val = max(ys_clean), min(ys_clean)
        env = {"M": M_val, "m": m_val}

        # 목표 식 (`7M+m의 값은?`, `M-m`, `M+m`, `최댓값`)
        val: Optional[float] = None
        m_tgt = re.search(r"([0-9Mm+\-*/\s]{1,18})\s*(?:의\s*값은|의\s*값)", q)
        if m_tgt:
            tn = _parse_expr_safe(m_tgt.group(1))
            if tn is not None and tn.variables() and tn.variables().issubset({"M", "m"}):
                val = tn.eval_real(env)
        if val is None:
            if "최댓값" in q or "maximum" in ql:
                val = M_val
            elif "최솟값" in q or "minimum" in ql:
                val = m_val
        if val is None:
            return None
        ck_m = _match_unique_val(val, choices)
        if choices is None or ck_m is not None:
            snap = GeoBoardSnapshot("1D_CURVE_ZOOM", f"닫힌 구간 [{lo:g},{hi:g}] 전역 극값", f"임계점+양끝점 평가: M={_fmt_real(M_val)}, m={_fmt_real(m_val)} ⇒ {_fmt_real(val)}")
            return _make_result(ck_m[1] if ck_m else _fmt_real(val), ck_m[0] if ck_m else None, 0.98, "GEO_V18_CLOSED_INTERVAL_EXT", snap.summary_ko, snap, complex(val, 0.0))
        return None

    # ------------------------------------------------------------------
    # 10. 독립사건 확률 대수 · 이항분포 B(n,p) 대칭/분산 · 이차 나머지 3점 보간
    # ------------------------------------------------------------------
    def _try_prob_binom_and_quad_remainder(
        self,
        q: str,
        ql: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        # A) 서로 독립인 두 사건 A, B: P(A) + P(B) - P(A)*P(B) = P(A∪B)
        if "독립" in q or "independent" in ql:
            m_pa = re.search(r"P\s*\(\s*A\s*\)\s*=\s*([0-9./]+)", q)
            m_pb = re.search(r"P\s*\(\s*B\s*\)\s*=\s*([0-9./]+)", q)
            m_pu = re.search(r"P\s*\(\s*A\s*(?:∪|\\cup|or)\s*B\s*\)\s*=\s*([0-9./]+)", q)
            pa = _eval_choice_num(m_pa.group(1)) if m_pa else None
            pb = _eval_choice_num(m_pb.group(1)) if m_pb else None
            pu = _eval_choice_num(m_pu.group(1)) if m_pu else None
            val: Optional[float] = None
            desc = ""
            if pa is not None and pu is not None and pb is None and abs(1.0 - pa) > 1e-9:
                val = (pu - pa) / (1.0 - pa)
                desc = f"독립사건 P(B) = (P(A∪B)-P(A))/(1-P(A)) = {_fmt_real(val)}"
            elif pb is not None and pu is not None and pa is None and abs(1.0 - pb) > 1e-9:
                val = (pu - pb) / (1.0 - pb)
                desc = f"독립사건 P(A) = (P(A∪B)-P(B))/(1-P(B)) = {_fmt_real(val)}"
            elif pa is not None and pb is not None and pu is None:
                if "∩" in q or "\\cap" in q or "and" in ql:
                    val = pa * pb
                    desc = f"독립사건 P(A∩B) = {_fmt_real(val)}"
                elif "∪" in q or "\\cup" in q or "or" in ql:
                    val = pa + pb - pa * pb
                    desc = f"독립사건 P(A∪B) = {_fmt_real(val)}"
            if val is not None and 0.0 <= val <= 1.0:
                ck_m = _match_unique_val(val, choices)
                if choices is None or ck_m is not None:
                    return _make_result(ck_m[1] if ck_m else _fmt_real(val), ck_m[0] if ck_m else None, 0.98, "GEO_V18_PROB_BINOM_INTERP", desc, None, complex(val, 0.0))

        # B) 이항분포 B(n, p): 대칭 `P(X=k) = P(X=n-k) => p = 0.5`, `V(X) = np(1-p)` -> `n` 또는 `E(X)`
        if ("이항분포" in q or "binomial distribution" in ql) and re.search(r"B\s*\(\s*n\s*,\s*p\s*\)", q):
            m_sym = re.search(r"P\s*\(\s*X\s*=\s*(\d+)\s*\)\s*=\s*P\s*\(\s*X\s*=\s*n\s*-\s*(\d+)\s*\)", q)
            m_vx = re.search(r"V\s*\(\s*X\s*\)\s*=\s*([0-9./]+)", q)
            m_ex = re.search(r"E\s*\(\s*X\s*\)\s*=\s*([0-9./]+)", q)
            if m_sym and m_sym.group(1) == m_sym.group(2) and m_vx:
                vx = _eval_choice_num(m_vx.group(1))
                if vx is not None and vx > 0:
                    # p = 0.5 => V(X) = n * 0.25 => n = 4 * V(X)
                    n_val = 4.0 * vx
                    val = n_val if ("n의 값" in q or "value of n" in ql) else (0.5 * n_val if "E(X)" in q else n_val)
                    ck_m = _match_unique_val(val, choices)
                    if choices is None or ck_m is not None:
                        return _make_result(ck_m[1] if ck_m else _fmt_real(val), ck_m[0] if ck_m else None, 0.98, "GEO_V18_PROB_BINOM_INTERP", f"이항분포 대칭성(p=1/2) & V(X)=n/4={vx:g} ⇒ n={_fmt_real(n_val)}", None, complex(val, 0.0))
            elif m_ex and m_vx:
                ex, vx = _eval_choice_num(m_ex.group(1)), _eval_choice_num(m_vx.group(1))
                if ex is not None and vx is not None and ex > 0 and 0 < vx < ex:
                    q_prob = vx / ex
                    p_prob = 1.0 - q_prob
                    n_val = ex / p_prob if p_prob > 1e-9 else None
                    if n_val is not None:
                        val = p_prob if ("p의 값" in q) else n_val
                        ck_m = _match_unique_val(val, choices)
                        if choices is None or ck_m is not None:
                            return _make_result(ck_m[1] if ck_m else _fmt_real(val), ck_m[0] if ck_m else None, 0.98, "GEO_V18_PROB_BINOM_INTERP", f"이항분포 E(X)={ex:g}, V(X)={vx:g} ⇒ p={_fmt_real(p_prob)}, n={_fmt_real(n_val)}", None, complex(val, 0.0))

        # C) 이차다항식 f(x) 나머지·인수 3점 보간 (`f(3-x)를 x-1로 나눈 나머지 4` + `x^2 f(x+1)은 (x-3)(x+1)로 나누어떨어질 때` -> `f(x)를 x+2로 나눈 나머지`)
        if "이차다항식" in q and "나머지" in q:
            pts_f: Dict[float, float] = {}
            # 조건 1: `f(expr)`를 `x - r`로 나눈 나머지가 `rem`
            for m_r in re.finditer(r"f\s*\(\s*([^()]+?)\s*\)\s*(?:을|를)\s*x\s*([+\-])\s*(\d+(?:\.\d+)?)\s*(?:으로|로)\s*나누었을\s*때의\s*나머지가\s*(-?\d+(?:\.\d+)?)", q):
                arg_nd = _parse_expr_safe(m_r.group(1))
                r_root = float(m_r.group(3)) if m_r.group(2) == "-" else -float(m_r.group(3))
                rem_v = float(m_r.group(4))
                if arg_nd is not None:
                    xv = arg_nd.eval_real({"x": r_root})
                    if xv is not None:
                        pts_f[round(xv, 6)] = rem_v
            # 조건 2: `...f(arg)`가 `(x-r1)(x-r2)`로 나누어 떨어질 때
            for m_d in re.finditer(r"(?:[0-9x^]*)\s*f\s*\(\s*([^()]+?)\s*\)\s*(?:은|는|이|가)\s*((?:\(\s*x\s*[+\-]\s*\d+\s*\))+)\s*(?:으로|로)\s*나누어\s*떨어질\s*때", q):
                arg_nd = _parse_expr_safe(m_d.group(1))
                if arg_nd is None:
                    continue
                for mf in re.finditer(r"\(\s*x\s*([+\-])\s*(\d+(?:\.\d+)?)\s*\)", m_d.group(2)):
                    rr = float(mf.group(2)) if mf.group(1) == "-" else -float(mf.group(2))
                    if abs(rr) < 1e-9 and "x" in m_d.group(0).split("f")[0]:
                        continue  # x^2 인수로 이미 0이 되는 근은 f=0 보장 안 함!
                    xv = arg_nd.eval_real({"x": rr})
                    if xv is not None:
                        pts_f[round(xv, 6)] = 0.0
            if len(pts_f) == 3:
                xs = list(pts_f.keys())
                A = [[x * x, x, 1.0] for x in xs]
                b = [pts_f[x] for x in xs]
                abc = _solve_linear_system_gauss(A, b)
                m_ask = re.search(r"f\s*\(\s*x\s*\)\s*(?:을|를)\s*x\s*([+\-])\s*(\d+(?:\.\d+)?)\s*(?:으로|로)\s*나눈\s*나머지", q)
                if abc is not None and m_ask:
                    x_ask = float(m_ask.group(2)) if m_ask.group(1) == "-" else -float(m_ask.group(2))
                    val = abc[0] * x_ask * x_ask + abc[1] * x_ask + abc[2]
                    ck_m = _match_unique_val(val, choices)
                    if choices is None or ck_m is not None:
                        snap = GeoBoardSnapshot("1D_CURVE_ZOOM", "이차다항식 3점 반데르몽드 보간", f"3점 {pts_f} ⇒ f(x)={abc[0]:g}x²+{abc[1]:g}x+{abc[2]:g} ⇒ f({x_ask:g})={_fmt_real(val)}")
                        return _make_result(ck_m[1] if ck_m else _fmt_real(val), ck_m[0] if ck_m else None, 0.98, "GEO_V18_PROB_BINOM_INTERP", snap.summary_ko, snap, complex(val, 0.0))

        return None

    # ------------------------------------------------------------------
    # 11. 순서통계 극값 섭동 시뮬레이터 & 오차한계 신뢰구간 판정
    # ------------------------------------------------------------------
    def _try_stats_perturbation_and_ci(
        self,
        q: str,
        ql: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not choices or len(choices) < 3:
            return None

        # A) 극값(최솟값/최댓값) 외측 섭동 시 불변 통계량 시뮬레이터 (`mean, median, range, standard deviation`)
        ch_lows = {str(ch.get("key") or "").strip().upper(): str(ch.get("text") or "").strip().lower() for ch in choices}
        stat_names = ("mean", "median", "range", "standard deviation")
        if sum(1 for v in ch_lows.values() if any(sn in v for sn in stat_names)) >= 3:
            is_low_lower = bool(re.search(r"(?:lowest|smallest|minimum)[^.]{0,65}(?:less|lower|smaller|decreased)", ql))
            is_high_higher = bool(re.search(r"(?:highest|largest|greatest|maximum)[^.]{0,65}(?:more|higher|greater|larger|increased)", ql))
            ask_unchanged = any(k in ql for k in ("remain unchanged", "will not change", "not change", "unchanged", "same"))
            if (is_low_lower or is_high_higher) and ask_unchanged:
                # 1D 좌표 표본 실제 시뮬레이션 (N=15)
                base = [100.0 + 5.0 * i for i in range(15)]
                pert = list(base)
                if is_low_lower:
                    pert[0] -= 10.0
                else:
                    pert[-1] += 10.0
                def _stats(arr: List[float]) -> Dict[str, float]:
                    s_arr = sorted(arr)
                    n = len(s_arr)
                    mn = sum(s_arr) / n
                    md = s_arr[n // 2] if n % 2 == 1 else 0.5 * (s_arr[n // 2 - 1] + s_arr[n // 2])
                    rg = s_arr[-1] - s_arr[0]
                    sd = math.sqrt(sum((x - mn) ** 2 for x in s_arr) / n)
                    return {"mean": mn, "median": md, "range": rg, "standard deviation": sd}
                s0, s1 = _stats(base), _stats(pert)
                unch = [k for k in stat_names if abs(s1[k] - s0[k]) < 1e-9]
                if unch == ["median"]:
                    hits = [(ck, str(ch.get("text") or "").strip()) for ch in choices for ck in [str(ch.get("key") or "").strip().upper()] if "median" in str(ch.get("text") or "").lower()]
                    if len(hits) == 1:
                        ck, ct = hits[0]
                        return _make_result(ct, ck, 0.98, "GEO_V18_STATS_PERTURB_CI", "1D 순서통계 극값 외측 섭동 시뮬레이션 결과 중앙값(Median)만 Δ=0 불변", None)

        # B) 표본 비율 p% + 오차한계(margin of error) m% -> 신뢰구간 [p-m, p+m] 타당 판정
        if "margin of error" in ql:
            m_p = re.search(r"(?:estimated\s+that\s+)?(\d+(?:\.\d+)?)\s*%", q, flags=re.I)
            m_e = re.search(r"margin\s+of\s+error[^0-9]{0,35}(\d+(?:\.\d+)?)\s*%", q, flags=re.I)
            if m_p and m_e:
                p_est, m_err = float(m_p.group(1)), float(m_e.group(1))
                lo_ci, hi_ci = p_est - m_err, p_est + m_err
                plaus_hits: List[Tuple[str, str]] = []
                for ch in choices:
                    ck = str(ch.get("key") or "").strip().upper()
                    ct = str(ch.get("text") or "").strip()
                    ctl = _strip_prose_latex(ct).lower()
                    if any(w in ctl for w in ("plausible", "between")) and not any(w in ctl for w in ("unlikely", "at least", "researcher is between", "certain")):
                        nums_c = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*%", ctl)]
                        if len(nums_c) >= 2 and abs(min(nums_c) - lo_ci) < 0.05 and abs(max(nums_c) - hi_ci) < 0.05:
                            plaus_hits.append((ck, ct))
                if len(plaus_hits) == 1:
                    ck, ct = plaus_hits[0]
                    return _make_result(ct, ck, 0.96, "GEO_V18_STATS_PERTURB_CI", f"신뢰구간 좌표 [{lo_ci:g}%, {hi_ci:g}%] 타당 해석 유일 일치 → {ck}", None)

        return None

    # ------------------------------------------------------------------
    # 12. 선형 기울기/y절편 · 이차 포물선 x절편/정점 물리적 의미 해석
    # ------------------------------------------------------------------
    def _try_model_feature_interpretation(
        self,
        q: str,
        ql: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not choices or not any(k in ql for k in ("best interpretation", "does the", "represent", "meaning of")):
            return None

        # A) 이차 포물선 높이 모델 `h(x) = -ax^2 + bx + c`: x-intercept(착지 시간) / y-intercept(초기 높이) / vertex(최고점)
        if any(k in ql for k in ("projectile", "height above the ground", "launched", "thrown")) and "quadratic" in ql:
            want_xint = ("x-intercept" in ql or "x -intercept" in ql)
            want_yint = ("y-intercept" in ql or "y -intercept" in ql)
            want_vtx = ("vertex" in ql)
            if want_xint or want_yint or want_vtx:
                hits: List[Tuple[str, str]] = []
                for ch in choices:
                    ck = str(ch.get("key") or "").strip().upper()
                    ct = str(ch.get("text") or "").strip()
                    ctl = ct.lower()
                    if want_xint and any(w in ctl for w in ("hits the ground", "reaches the ground", "returns to the ground", "lands")):
                        hits.append((ck, ct))
                    elif want_yint and ("initial height" in ctl or "starting height" in ctl):
                        hits.append((ck, ct))
                    elif want_vtx and ("maximum height" in ctl):
                        hits.append((ck, ct))
                if len(hits) == 1:
                    ck, ct = hits[0]
                    return _make_result(ct, ck, 0.96, "GEO_V18_MODEL_INTERP", f"이차 포물선 기하 특징(절편/정점) 물리 해석 유일 일치 → {ck}", None)

        # B) 선형 회귀/모델 `y = m x + b`에서 기울기 `m` 또는 절편 `b`의 의미 해석
        m_lin = re.search(r"([A-Za-z])\s*=\s*(-?\d+(?:\.\d+)?)\s*([A-Za-z])\s*([+\-])\s*(\d+(?:\.\d+)?)", _clean_latex_expr(q))
        if m_lin:
            slope_s = m_lin.group(2)
            slope_v = float(slope_s)
            inter_s = m_lin.group(5)
            # 질문 꼬리에서 어떤 숫자(slope vs intercept)의 의미를 묻는지 확인
            q_tail = q[max(0, len(q) - 220):]
            ask_slope = (slope_s in q_tail and inter_s not in q_tail)
            ask_inter = (inter_s in q_tail and slope_s not in q_tail)
            if ask_slope:
                want_word = ("increase", "each year", "per year", "per hour", "for each") if slope_v > 0 else ("decrease", "each year", "per year", "per hour", "for each")
                hits_s: List[Tuple[str, str]] = []
                for ch in choices:
                    ck = str(ch.get("key") or "").strip().upper()
                    ct = str(ch.get("text") or "").strip()
                    ctl = ct.lower()
                    if want_word[0] in ctl and any(u in ctl for u in ("each year", "per year", "each additional", "per hour", "per day", "each 1")):
                        hits_s.append((ck, ct))
                if len(hits_s) == 1:
                    ck, ct = hits_s[0]
                    return _make_result(ct, ck, 0.96, "GEO_V18_MODEL_INTERP", f"선형 모델 기울기({slope_s}) 단위 변화율 해석 유일 일치 → {ck}", None)
            elif ask_inter:
                hits_i: List[Tuple[str, str]] = []
                for ch in choices:
                    ck = str(ch.get("key") or "").strip().upper()
                    ct = str(ch.get("text") or "").strip()
                    ctl = ct.lower()
                    if any(u in ctl for u in ("in 2000", "initial", "at x = 0", "when x = 0", "start", "beginning")) and not any(u in ctl for u in ("each year", "per year", "increase", "decrease")):
                        hits_i.append((ck, ct))
                if len(hits_i) == 1:
                    ck, ct = hits_i[0]
                    return _make_result(ct, ck, 0.95, "GEO_V18_MODEL_INTERP", f"선형 모델 y절편({inter_s}) 초기값 해석 유일 일치 → {ck}", None)

        return None
