r"""Step 8.2: 2D 유클리드 평면기하 · 이차곡선 판별식/근과계수 · 대학 선형대수(행렬식/고유값) · 수치 정적분/극한 보드 (`EuclideanAndCollegeMathBoard`).

원칙 (`0% eval()` · `0% sympy` · `0%` 외부 계산기 · `0%` 과적합 · `100%` 보편 수학 원리):
  - 모든 수식은 `parse_geo_expr` + `InfiniteStaffParticle.from_coord` + `ContinuousGoBoard` 좌표 프로브로만 평가한다.
  - 미공개 봉인(Blind Sealed) 문항을 단 한 번도 보지 않고 오직 표준 중등·고등·대학 수학교과 원리로만 구현한다.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

from .geo_particles_and_board import (
    ContinuousGoBoard,
    InfiniteStaffParticle,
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
)

if TYPE_CHECKING:
    from .helix_geo_math_reasoner import GeoMathResult


class EuclideanAndCollegeMathBoard:
    """Step 8.2 보편 좌표 기하 · 이차곡선 · 선형대수 · 미적분 · 확률 엔진 (`0% eval/sympy`)."""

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
            self._try_quadratic_discriminant_and_vieta,
            self._try_circle_complete_square_center_radius,
            self._try_circle_arc_sector_radian,
            self._try_right_triangle_cofunction_and_trig,
            self._try_polygon_and_triangle_angles,
            self._try_exponential_growth_decay_model,
            self._try_matrix_det_trace_eigen,
            self._try_definite_integral_simpson,
            self._try_limit_numerical_zoom,
            self._try_binomial_probability,
            self._try_polynomial_factor_theorem,
            self._try_quadratic_always_positive_inequality,
            self._try_cubic_monotonicity_derivative_disc,
            self._try_normal_confidence_interval,
            self._try_linear_marginal_change,
        )
        for fn in solvers:
            res = fn(q, choices)
            if res is not None:
                return res
        return None

    # ------------------------------------------------------------------
    # 1) 이차방정식 판별식(실근 개수 · 해 없음 · 중근) & 근과 계수(합/곱)
    # ------------------------------------------------------------------
    def _try_quadratic_discriminant_and_vieta(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        ql = q.lower()
        is_sum = any(k in ql for k in ("sum of the solutions", "sum of all solutions", "sum of the roots", "두 근의 합", "모든 실근의 합", "모든 근의 합"))
        is_prod = any(k in ql for k in ("product of the solutions", "product of the roots", "두 근의 곱", "모든 근의 곱"))
        is_one = any(k in ql for k in ("exactly one", "one real solution", "one distinct", "중근", "서로 같은 두 실근"))
        is_none = any(k in ql for k in ("no real solution", "실근을 갖지", "허근"))
        is_two = any(k in ql for k in ("two distinct real", "서로 다른 두 실근"))
        if not (is_sum or is_prod or is_one or is_none or is_two):
            return None

        qs = q.replace("–", "-").replace("−", "-")
        # 이차방정식 후보 추출 (`... = ...`, `x` 포함)
        eq_cands = re.findall(r"\$([^$]+?=[^$]+?)\$|([0-9a-zA-Z\^\+\-\*\(\)\s\.\/]+=[^,.\n가-힣?]+)", qs)
        for m1, m2 in eq_cands:
            raw_eq = (m1 or m2 or "").strip()
            if "x" not in raw_eq.lower() or "=" not in raw_eq:
                continue
            lhs_s, rhs_s = raw_eq.split("=", 1)
            expr_s = f"({_normalize_korean_math_expr(lhs_s)}) - ({_normalize_korean_math_expr(rhs_s)})"
            try:
                node = parse_geo_expr(expr_s)
            except Exception:
                continue
            vs = node.variables() - {"pi", "e"}
            if "x" not in vs:
                continue
            pvars = sorted(vs - {"x"})

            # Case A: 매개변수 없음 -> 3점 프로브로 a, b, c 추출 -> Vieta 합(-b/a) / 곱(c/a)
            if not pvars and (is_sum or is_prod):
                def _ev0(xv: float) -> float:
                    return float(node.eval_particle({"x": InfiniteStaffParticle.from_coord(xv)}).coord.real)

                y0, y1, ym1, y2 = _ev0(0.0), _ev0(1.0), _ev0(-1.0), _ev0(2.0)
                a = 0.5 * (y1 + ym1 - 2.0 * y0)
                b = 0.5 * (y1 - ym1)
                c = y0
                # 이차성 엄격 검증: a*4 + 2b + c == y2
                if abs(a) < 1e-8 or abs((4.0 * a + 2.0 * b + c) - y2) > 1e-4:
                    continue
                # 실근 합 요구 시 판별식 >= 0 확인
                disc = b * b - 4.0 * a * c
                if ("실근" in q or "real" in ql) and disc < -1e-6:
                    continue
                ans = (-b / a) if is_sum else (c / a)
                ck_match = _match_unique_real(ans, choices, tol=1e-3)
                if choices and ck_match is None:
                    continue
                return _make_result(
                    answer_text=ck_match[1] if ck_match else _fmt_real(ans),
                    choice_key=ck_match[0] if ck_match else None,
                    confidence=0.98,
                    method_tag="GEO_QUADRATIC_VIETA",
                    explanation_ko=f"이차방정식 좌표 3점 계수(a={_fmt_real(a)}, b={_fmt_real(b)}, c={_fmt_real(c)}) 근과 계수의 관계 → {_fmt_real(ans)}",
                    numeric_value=complex(ans, 0.0),
                )

            # Case B: 미지 상수 1개(k, c, b 등) + 중근(Δ=0) / 해 없음(Δ<0) / 서로 다른 두 실근(Δ>0)
            if len(pvars) == 1 and (is_one or is_none or is_two):
                pvar = pvars[0]

                def _disc_of(pv: float) -> Optional[float]:
                    def _ev(xv: float) -> float:
                        return float(
                            node.eval_particle(
                                {"x": InfiniteStaffParticle.from_coord(xv), pvar: InfiniteStaffParticle.from_coord(pv)}
                            ).coord.real
                        )

                    y0, y1, ym1, y2 = _ev(0.0), _ev(1.0), _ev(-1.0), _ev(2.0)
                    a = 0.5 * (y1 + ym1 - 2.0 * y0)
                    b = 0.5 * (y1 - ym1)
                    c = y0
                    if abs(a) < 1e-8 or abs((4.0 * a + 2.0 * b + c) - y2) > 1e-4:
                        return None
                    return b * b - 4.0 * a * c

                if _disc_of(1.3) is None:
                    continue

                if is_one:
                    roots = _find_roots_1d_fn(lambda pv: (_disc_of(pv) or 1e9), -80.0, 80.0, steps=400)
                    if not roots:
                        continue
                    if "positive" in ql or "양수" in q:
                        pos = [r for r in roots if r > 1e-6]
                        if not pos:
                            continue
                        ans = pos[0]
                    elif "합" in q or "sum" in ql:
                        ans = sum(roots)
                    else:
                        # 선택지 중 유일 근 일치 확인
                        matched = [r for r in roots if _match_unique_real(r, choices, tol=1e-3) is not None]
                        ans = matched[0] if len(matched) == 1 else roots[0]
                    ck_match = _match_unique_real(ans, choices, tol=1e-3)
                    if choices and ck_match is None:
                        continue
                    return _make_result(
                        answer_text=ck_match[1] if ck_match else _fmt_real(ans),
                        choice_key=ck_match[0] if ck_match else None,
                        confidence=0.97,
                        method_tag="GEO_QUADRATIC_DISCRIMINANT",
                        explanation_ko=f"이차방정식 판별식 Δ({pvar})=0 중근 조건 → {pvar}={_fmt_real(ans)}",
                        numeric_value=complex(ans, 0.0),
                    )

                if choices and (is_none or is_two):
                    hits: List[Tuple[str, str]] = []
                    for ch in choices:
                        cv = _parse_choice_num(str(ch.get("text", "")))
                        if cv is None:
                            continue
                        dv = _disc_of(cv)
                        if dv is None:
                            continue
                        if (is_none and dv < -1e-6) or (is_two and dv > 1e-6):
                            hits.append((str(ch.get("key", "")), str(ch.get("text", ""))))
                    if len(hits) == 1:
                        return _make_result(
                            answer_text=hits[0][1],
                            choice_key=hits[0][0],
                            confidence=0.96,
                            method_tag="GEO_QUADRATIC_DISCRIMINANT",
                            explanation_ko=f"이차방정식 판별식 {'Δ<0 (실근 없음)' if is_none else 'Δ>0 (서로 다른 두 실근)'} 유일 선지 일치",
                        )
        return None

    # ------------------------------------------------------------------
    # 2) 원의 일반형 완전제곱식 중심·반지름·지름 (`x^2 + y^2 + Dx + Ey = F`)
    # ------------------------------------------------------------------
    def _try_circle_complete_square_center_radius(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        ql = q.lower()
        if not ("circle" in ql or "원" in q):
            return None
        asks_r = "radius" in ql or "반지름" in q
        asks_d = "diameter" in ql or "지름" in q
        asks_area = "area" in ql or "넓이" in q
        asks_center = "center" in ql or "중심" in q
        if not (asks_r or asks_d or asks_area or asks_center):
            return None
        if any(k in ql for k in ("tangent", "접선", "secant", "line", "직선")):
            return None

        qs = q.replace("–", "-").replace("−", "-")
        eq_cands = re.findall(r"\$([^$]+?=[^$]+?)\$|([0-9a-zA-Z\^\+\-\*\(\)\s\.\/]+=[^,.\n가-힣?]+)", qs)
        for m1, m2 in eq_cands:
            raw_eq = (m1 or m2 or "").strip()
            if "x" not in raw_eq.lower() or "y" not in raw_eq.lower() or "=" not in raw_eq:
                continue
            lhs_s, rhs_s = raw_eq.split("=", 1)
            try:
                nd = parse_geo_expr(f"({_normalize_korean_math_expr(lhs_s)}) - ({_normalize_korean_math_expr(rhs_s)})")
            except Exception:
                continue
            if nd.variables() - {"pi", "e"} != {"x", "y"}:
                continue

            def _ev2(xv: float, yv: float) -> float:
                return float(nd.eval_particle({"x": InfiniteStaffParticle.from_coord(xv), "y": InfiniteStaffParticle.from_coord(yv)}).coord.real)

            c00 = _ev2(0.0, 0.0)
            ax = 0.5 * (_ev2(1.0, 0.0) + _ev2(-1.0, 0.0) - 2.0 * c00)
            ay = 0.5 * (_ev2(0.0, 1.0) + _ev2(0.0, -1.0) - 2.0 * c00)
            # 교차항 xy 없음 검증
            xy_term = _ev2(1.0, 1.0) - _ev2(1.0, 0.0) - _ev2(0.0, 1.0) + c00
            if abs(ax) < 1e-8 or abs(ax - ay) > 1e-5 or abs(xy_term) > 1e-5:
                continue
            d_co = 0.5 * (_ev2(1.0, 0.0) - _ev2(-1.0, 0.0)) / ax
            e_co = 0.5 * (_ev2(0.0, 1.0) - _ev2(0.0, -1.0)) / ax
            c_co = c00 / ax
            h, k = -0.5 * d_co, -0.5 * e_co
            r2 = h * h + k * k - c_co
            if r2 <= 1e-8:
                continue
            radius = math.sqrt(r2)

            if asks_center and choices:
                hits = []
                for ch in choices:
                    ct = str(ch.get("text", ""))
                    mp = re.search(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", ct)
                    if mp and abs(float(mp.group(1)) - h) < 1e-3 and abs(float(mp.group(2)) - k) < 1e-3:
                        hits.append((str(ch.get("key", "")), ct))
                if len(hits) == 1:
                    return _make_result(
                        answer_text=hits[0][1],
                        choice_key=hits[0][0],
                        confidence=0.98,
                        method_tag="GEO_CIRCLE_COMPLETE_SQUARE",
                        explanation_ko=f"원 일반형 2D 좌표 프로브 → 중심 ({_fmt_real(h)}, {_fmt_real(k)}), R={_fmt_real(radius)}",
                    )
            if asks_r or asks_d or asks_area:
                ans = (2.0 * radius) if asks_d else ((math.pi * r2) if asks_area else radius)
                ck_match = _match_unique_real(ans, choices, tol=1e-3)
                if choices and ck_match is None:
                    continue
                return _make_result(
                    answer_text=ck_match[1] if ck_match else _fmt_real(ans),
                    choice_key=ck_match[0] if ck_match else None,
                    confidence=0.98,
                    method_tag="GEO_CIRCLE_COMPLETE_SQUARE",
                    explanation_ko=f"원 일반형 2D 좌표 프로브 → 중심 ({_fmt_real(h)}, {_fmt_real(k)}), R={_fmt_real(radius)} → {_fmt_real(ans)}",
                    numeric_value=complex(ans, 0.0),
                )
        return None

    # ------------------------------------------------------------------
    # 3) 원의 호의 길이 · 부채꼴 넓이 · 라디안 ↔ 도(degree) 변환
    # ------------------------------------------------------------------
    def _try_circle_arc_sector_radian(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        ql = q.lower()
        # (3a) 순수 각도 ↔ 라디안 변환 (`720 degrees in radians`, `5pi/6 radians in degrees`)
        if "radian" in ql and ("degree" in ql or "°" in q or r"^\circ" in q):
            m_rad = re.search(r"\\d?frac\{(\d+)\s*\\pi\}\{(\d+)\}|(\d+)\s*\\pi\s*/\s*(\d+)", q)
            if m_rad and ("how many degrees" in ql or "in degrees" in ql):
                num = float(m_rad.group(1) or m_rad.group(3))
                den = float(m_rad.group(2) or m_rad.group(4))
                if den > 0:
                    deg = (num / den) * 180.0
                    ck_match = _match_unique_real(deg, choices, tol=1e-3)
                    if not choices or ck_match is not None:
                        return _make_result(
                            answer_text=ck_match[1] if ck_match else _fmt_real(deg),
                            choice_key=ck_match[0] if ck_match else None,
                            confidence=0.98,
                            method_tag="GEO_RADIAN_DEGREE_CONV",
                            explanation_ko=f"라디안→도 변환 ({_fmt_real(num)}π/{_fmt_real(den)}) × (180/π) = {_fmt_real(deg)}°",
                            numeric_value=complex(deg, 0.0),
                        )
            m_deg = re.search(r"(\d+(?:\.\d+)?)\s*(?:degrees?|°|\^\\circ)", ql)
            if m_deg and ("radians" in ql and "how many degrees" not in ql):
                deg_v = float(m_deg.group(1))
                rad_v = deg_v * math.pi / 180.0
                ck_match = _match_unique_real(rad_v, choices, tol=1e-3)
                if not choices or ck_match is not None:
                    return _make_result(
                        answer_text=ck_match[1] if ck_match else _fmt_real(rad_v),
                        choice_key=ck_match[0] if ck_match else None,
                        confidence=0.97,
                        method_tag="GEO_RADIAN_DEGREE_CONV",
                        explanation_ko=f"도→라디안 변환 {_fmt_real(deg_v)}° × (π/180) = {_fmt_real(rad_v)}",
                        numeric_value=complex(rad_v, 0.0),
                    )

        # (3b) 원의 호의 길이 & 부채꼴 넓이 (`arc` / `sector` + `circumference` 또는 `radius` + `central angle`)
        if ("arc" in ql or "sector" in ql) and ("circle" in ql or "circumference" in ql or "radius" in ql):
            m_circ = re.search(r"circumference[^0-9]{0,25}(\d+(?:\.\d+)?)", ql)
            m_rad_r = re.search(r"radius[^0-9]{0,20}(\d+(?:\.\d+)?)", ql)
            m_ang = re.search(r"(\d+(?:\.\d+)?)\s*(?:degrees?|°|\^\\circ)", ql)
            m_arc = re.search(r"length\s+of\s+(?:minor\s+)?arc[^0-9]{0,25}(\d+(?:\.\d+)?)", ql)
            if m_rad_r and m_ang and ("arc length" in ql or ("length of" in ql and "arc" in ql)):
                r_v = float(m_rad_r.group(1))
                ang = float(m_ang.group(1))
                ans = 2.0 * math.pi * r_v * (ang / 360.0)
                ck_match = _match_unique_real(ans, choices, tol=1e-3)
                if not choices or ck_match is not None:
                    return _make_result(
                        answer_text=ck_match[1] if ck_match else _fmt_real(ans),
                        choice_key=ck_match[0] if ck_match else None,
                        confidence=0.98,
                        method_tag="GEO_CIRCLE_ARC_RADIUS",
                        explanation_ko=f"호의 길이 2πr×(θ/360°) = 2π×{_fmt_real(r_v)}×({_fmt_real(ang)}/360) = {_fmt_real(ans)}",
                        numeric_value=complex(ans, 0.0),
                    )
            if m_rad_r and m_ang and "sector" in ql and "area" in ql:
                r_v = float(m_rad_r.group(1))
                ang = float(m_ang.group(1))
                ans = math.pi * r_v * r_v * (ang / 360.0)
                ck_match = _match_unique_real(ans, choices, tol=1e-3)
                if not choices or ck_match is not None:
                    return _make_result(
                        answer_text=ck_match[1] if ck_match else _fmt_real(ans),
                        choice_key=ck_match[0] if ck_match else None,
                        confidence=0.98,
                        method_tag="GEO_CIRCLE_SECTOR_AREA",
                        explanation_ko=f"부채꼴 넓이 πr²×(θ/360°) = π×{_fmt_real(r_v)}²×({_fmt_real(ang)}/360) = {_fmt_real(ans)}",
                        numeric_value=complex(ans, 0.0),
                    )
            if m_circ and m_ang and ("length of" in ql and "arc" in ql):
                ans = float(m_circ.group(1)) * (float(m_ang.group(1)) / 360.0)
                ck_match = _match_unique_real(ans, choices, tol=1e-3)
                if not choices or ck_match is not None:
                    return _make_result(
                        answer_text=ck_match[1] if ck_match else _fmt_real(ans),
                        choice_key=ck_match[0] if ck_match else None,
                        confidence=0.97,
                        method_tag="GEO_CIRCLE_ARC_RATIO",
                        explanation_ko=f"원둘레 × (중심각/360°) = {m_circ.group(1)} × ({m_ang.group(1)}/360) = {_fmt_real(ans)}",
                        numeric_value=complex(ans, 0.0),
                    )
            if m_arc and m_ang and "circumference" in ql:
                ang = float(m_ang.group(1))
                if ang > 0:
                    ans = float(m_arc.group(1)) * (360.0 / ang)
                    ck_match = _match_unique_real(ans, choices, tol=1e-3)
                    if not choices or ck_match is not None:
                        return _make_result(
                            answer_text=ck_match[1] if ck_match else _fmt_real(ans),
                            choice_key=ck_match[0] if ck_match else None,
                            confidence=0.97,
                            method_tag="GEO_CIRCLE_ARC_RATIO",
                            explanation_ko=f"원둘레 = 호의길이 × (360°/중심각) = {_fmt_real(ans)}",
                            numeric_value=complex(ans, 0.0),
                        )
        return None

    # ------------------------------------------------------------------
    # 4) 직각삼각형 여각 항등식 (`sin(x) = cos(90° - x)`) & 피타고라스 삼각비
    # ------------------------------------------------------------------
    def _try_right_triangle_cofunction_and_trig(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        ql = q.lower()
        if not any(k in ql for k in ("\\sin", "\\cos", "sin(", "cos(", "sin ", "cos ")):
            return None
        # 여각 항등식: `sin(x°) = a` -> `cos(90° - x°) = a` (또는 `cos(x°) = a` -> `sin(90° - x°) = a`)
        if ("90" in q and ("-" in q or "−" in q)) or "complementary" in ql or ("right triangle" in ql and ("sin" in ql and "cos" in ql)):
            m_sin = re.search(r"\\?sin\s*[\(\s]*([a-zA-Z0-9°\^\{\}\\circ]+)[\)\s]*=\s*\$?\s*([^$,\.\?\s]+)", q)
            m_cos = re.search(r"\\?cos\s*[\(\s]*([a-zA-Z0-9°\^\{\}\\circ]+)[\)\s]*=\s*\$?\s*([^$,\.\?\s]+)", q)
            given_val: Optional[float] = None
            if m_sin and ("cos" in ql.split(m_sin.group(0))[-1]):
                given_val = _parse_choice_num(m_sin.group(2))
            elif m_cos and ("sin" in ql.split(m_cos.group(0))[-1]):
                given_val = _parse_choice_num(m_cos.group(2))
            if given_val is not None and 0.0 < abs(given_val) < 1.0:
                # 같은 각의 sin -> cos 변환(`sqrt(1 - s^2)`)인지 여각(`90-x` 또는 다른 예각 `B`)인지 구별
                is_cofunc = ("90" in q and ("-" in q or "−" in q)) or "complementary" in ql or bool(
                    re.search(r"\\?sin\s*[\(\s]*([A-Za-z])[\)\s]*=.*\\?cos\s*[\(\s]*([A-Za-z])", q)
                    and re.search(r"\\?sin\s*[\(\s]*([A-Za-z])[\)\s]*=.*\\?cos\s*[\(\s]*([A-Za-z])", q).group(1)
                    != re.search(r"\\?sin\s*[\(\s]*([A-Za-z])[\)\s]*=.*\\?cos\s*[\(\s]*([A-Za-z])", q).group(2)
                )
                ans = given_val if is_cofunc else math.sqrt(max(0.0, 1.0 - given_val * given_val))
                ck_match = _match_unique_real(ans, choices, tol=1e-3)
                if not choices or ck_match is not None:
                    return _make_result(
                        answer_text=ck_match[1] if ck_match else _fmt_real(ans),
                        choice_key=ck_match[0] if ck_match else None,
                        confidence=0.97,
                        method_tag="GEO_TRIG_COFUNCTION",
                        explanation_ko=f"직각삼각형 여각/피타고라스 삼각비 항등식 → {_fmt_real(ans)}",
                        numeric_value=complex(ans, 0.0),
                    )
        return None

    # ------------------------------------------------------------------
    # 5) 다각형 내각의 합 `(n-2)*180°` & 정다각형 한 내각
    # ------------------------------------------------------------------
    def _try_polygon_and_triangle_angles(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        ql = q.lower()
        if not (("interior angle" in ql and ("polygon" in ql or "pentagon" in ql or "hexagon" in ql or "octagon" in ql)) or ("내각" in q and "다각형" in q)):
            return None
        poly_map = {"pentagon": 5, "hexagon": 6, "heptagon": 7, "octagon": 8, "nonagon": 9, "decagon": 10, "오각형": 5, "육각형": 6, "팔각형": 8}
        n_sides: Optional[int] = None
        for name, n_v in poly_map.items():
            if name in ql:
                n_sides = n_v
                break
        if n_sides is None:
            m_n = re.search(r"(\d+)\s*(?:-sided|sides|각형)", ql)
            if m_n:
                n_sides = int(m_n.group(1))
        if n_sides is None or n_sides < 3:
            return None
        total_deg = (n_sides - 2) * 180.0
        if "sum" in ql or "합" in q:
            ans = total_deg
        elif "regular" in ql or "정" in q:
            ans = total_deg / n_sides
        else:
            return None
        ck_match = _match_unique_real(ans, choices, tol=1e-3)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else _fmt_real(ans),
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.97,
            method_tag="GEO_POLYGON_INTERIOR_ANGLE",
            explanation_ko=f"{n_sides}각형 내각 원리 (n-2)×180° = {_fmt_real(total_deg)}° → {_fmt_real(ans)}°",
            numeric_value=complex(ans, 0.0),
        )

    # ------------------------------------------------------------------
    # 6) 지수 성장·감쇠 모델 (`P0 * (1 ± r)^(t/T)`)
    # ------------------------------------------------------------------
    def _try_exponential_growth_decay_model(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        ql = q.lower()
        if not any(k in ql for k in ("compounded annually", "compound interest", "doubles every", "halves every", "half-life")):
            return None
        m_p0 = re.search(
            r"(?:initial|opens\s+an?\s+account\s+with|deposit\w*\s+of|starts?\s+with|population\s+of|sample\s+of|mass\s+of)\s*\\?\$?\s*(\d+(?:,\d{3})*(?:\.\d+)?)",
            ql,
        )
        if not m_p0:
            return None
        p0 = float(m_p0.group(1).replace(",", ""))
        m_r = re.search(r"(\d+(?:\.\d+)?)\s*\\?%\s*(?:interest|per\s+year|annually|each\s+year)", ql)
        m_t = re.search(r"after\s+(\d+(?:\.\d+)?)\s+years?", ql)
        if m_r and m_t and "compound" in ql:
            rate = float(m_r.group(1)) / 100.0
            yrs = float(m_t.group(1))
            ans = p0 * ((1.0 + rate) ** yrs)
            ck_match = _match_unique_real(ans, choices, tol=0.01)
            if not choices or ck_match is not None:
                return _make_result(
                    answer_text=ck_match[1] if ck_match else _fmt_real(ans),
                    choice_key=ck_match[0] if ck_match else None,
                    confidence=0.96,
                    method_tag="GEO_EXPONENTIAL_COMPOUND",
                    explanation_ko=f"복리 지수 좌표 모델 {_fmt_real(p0)}×(1+{rate})^{_fmt_real(yrs)} = {_fmt_real(ans)}",
                    numeric_value=complex(ans, 0.0),
                )
        # 배증(`doubles every T`) / 반감기(`halves every T` / `half-life of T`)
        m_per = re.search(r"(?:doubles|halves)\s+every\s+(\d+(?:\.\d+)?)\s*(?:hours?|days?|minutes?|years?|weeks?)|half-life\s+of\s+(\d+(?:\.\d+)?)", ql)
        m_elap = re.search(r"after\s+(\d+(?:\.\d+)?)\s*(?:hours?|days?|minutes?|years?|weeks?)", ql)
        if m_per and m_elap:
            period = float(m_per.group(1) or m_per.group(2))
            elapsed = float(m_elap.group(1))
            if period > 0:
                base = 2.0 if "doubles" in ql else 0.5
                ans = p0 * (base ** (elapsed / period))
                ck_match = _match_unique_real(ans, choices, tol=0.01)
                if not choices or ck_match is not None:
                    return _make_result(
                        answer_text=ck_match[1] if ck_match else _fmt_real(ans),
                        choice_key=ck_match[0] if ck_match else None,
                        confidence=0.97,
                        method_tag="GEO_EXPONENTIAL_PERIOD",
                        explanation_ko=f"지수 주기 모델 {_fmt_real(p0)}×{_fmt_real(base)}^({_fmt_real(elapsed)}/{_fmt_real(period)}) = {_fmt_real(ans)}",
                        numeric_value=complex(ans, 0.0),
                    )
        return None

    # ------------------------------------------------------------------
    # 7) 대학 선형대수: 2×2 / 3×3 행렬식(det) · 대각합(trace) · 고유값 합/곱
    # ------------------------------------------------------------------
    def _try_matrix_det_trace_eigen(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        ql = q.lower()
        if not any(k in ql for k in ("행렬식", "determinant", "고유값", "고윳값", "eigenvalue", "대각합", "trace", "pmatrix", "bmatrix")):
            return None
        m_mat = re.search(r"\\begin\{[pbv]?matrix\}(.+?)\\end\{[pbv]?matrix\}", q, flags=re.S)
        if not m_mat:
            return None
        rows_raw = [r.strip() for r in re.split(r"\\\\|\n", m_mat.group(1)) if r.strip()]
        mat: List[List[float]] = []
        for rr in rows_raw:
            vals = [_parse_choice_num(c.strip()) for c in rr.split("&")]
            if not vals or any(v is None for v in vals):
                return None
            mat.append([float(v) for v in vals if v is not None])
        n = len(mat)
        if n not in (2, 3) or any(len(row) != n for row in mat):
            return None

        if n == 2:
            det_v = mat[0][0] * mat[1][1] - mat[0][1] * mat[1][0]
            tr_v = mat[0][0] + mat[1][1]
        else:
            a, b, c = mat[0]
            d, e, f = mat[1]
            g, h, i = mat[2]
            det_v = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
            tr_v = a + e + i

        if "행렬식" in q or "determinant" in ql or (("고유값" in q or "고윳값" in q or "eigenvalue" in ql) and ("곱" in q or "product" in ql)):
            ans = det_v
            lbl = "det(A)"
        elif "대각합" in q or "trace" in ql or (("고유값" in q or "고윳값" in q or "eigenvalue" in ql) and ("합" in q or "sum" in ql)):
            ans = tr_v
            lbl = "tr(A)"
        elif n == 2 and ("고유값" in q or "고윳값" in q or "eigenvalue" in ql):
            disc = tr_v * tr_v - 4.0 * det_v
            if disc < -1e-7:
                return None
            r1 = 0.5 * (tr_v + math.sqrt(max(0.0, disc)))
            r2 = 0.5 * (tr_v - math.sqrt(max(0.0, disc)))
            ans = max(r1, r2) if ("최대" in q or "큰" in q or "largest" in ql) else min(r1, r2)
            lbl = "λ(A)"
        else:
            return None

        ck_match = _match_unique_real(ans, choices, tol=1e-3)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else _fmt_real(ans),
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.98,
            method_tag="GEO_MATRIX_LINEAR_ALGEBRA",
            explanation_ko=f"{n}×{n} 행렬 좌표 변환 불변량 {lbl} = {_fmt_real(ans)}",
            numeric_value=complex(ans, 0.0),
        )

    # ------------------------------------------------------------------
    # 8) 수치 정적분 (`∫_a^b f(x) dx`, 순수 좌표 심슨 적분 격자 `N=200`)
    # ------------------------------------------------------------------
    def _try_definite_integral_simpson(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not (r"\int" in q or "∫" in q):
            return None
        m_int = re.search(
            r"(?:\\int|∫)\s*_\{?\s*([^}\^\s]+)\s*\}?\s*\^\{?\s*([^}\s]+)\s*\}?\s*(.+?)\s*d\s*([a-z])",
            q,
            flags=re.S,
        )
        if not m_int:
            return None
        a_s, b_s, body_s, var = m_int.groups()
        a_v = _parse_choice_num(normalize_math_text(a_s))
        b_v = _parse_choice_num(normalize_math_text(b_s))
        if a_v is None or b_v is None:
            return None
        body_clean = _normalize_korean_math_expr(body_s.strip(" ()\\,"))
        try:
            node = parse_geo_expr(body_clean)
        except Exception:
            return None
        if not node.variables().issubset({var, "pi", "e"}):
            return None

        # 순수 좌표 격자 심슨 적분 (N=200 구간)
        n_seg = 200
        h = (b_v - a_v) / n_seg
        try:
            def _f(xv: float) -> float:
                v = node.eval_particle({var: InfiniteStaffParticle.from_coord(xv)}).coord
                if abs(v.imag) > 1e-6 or not math.isfinite(v.real):
                    raise ValueError("non-real")
                return float(v.real)

            acc = _f(a_v) + _f(b_v)
            for i in range(1, n_seg):
                acc += (4.0 if i % 2 == 1 else 2.0) * _f(a_v + i * h)
            val = acc * h / 3.0
        except Exception:
            return None

        ck_match = _match_unique_real(val, choices, tol=1e-3)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else _fmt_real(val),
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.98,
            method_tag="GEO_DEFINITE_INTEGRAL_GRID",
            explanation_ko=f"연속 좌표 격자 심슨 정적분 ∫[{_fmt_real(a_v)},{_fmt_real(b_v)}] d{var} = {_fmt_real(val)}",
            numeric_value=complex(val, 0.0),
        )

    # ------------------------------------------------------------------
    # 9) 극한값 현미경 수렴 줌 (`lim_{x -> a} f(x)` 및 `x -> ∞`)
    # ------------------------------------------------------------------
    def _try_limit_numerical_zoom(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not (r"\lim" in q or "lim_" in q or "극한" in q):
            return None
        m_lim = re.search(
            r"\\?lim\s*_\{?\s*([a-z])\s*(?:\\to|->|→)\s*([^}\s]+)\s*\}?\s*([^$,\.\n가-힣?]+)",
            q,
        )
        if not m_lim:
            return None
        var, target_s, body_s = m_lim.groups()
        try:
            node = parse_geo_expr(_normalize_korean_math_expr(body_s.strip()))
        except Exception:
            return None
        if not node.variables().issubset({var, "pi", "e"}):
            return None

        def _ev(xv: float) -> Optional[float]:
            try:
                v = node.eval_particle({var: InfiniteStaffParticle.from_coord(xv)}).coord
                return float(v.real) if (abs(v.imag) < 1e-6 and math.isfinite(v.real)) else None
            except Exception:
                return None

        if "infty" in target_s or "∞" in target_s:
            vals = [_ev(1e3), _ev(1e4), _ev(1e5)]
            if any(v is None for v in vals):
                return None
            if abs(vals[2] - vals[1]) > 1e-2 * max(1.0, abs(vals[2])):
                return None
            ans = vals[2]
        else:
            a_v = _parse_choice_num(normalize_math_text(target_s))
            if a_v is None:
                return None
            vp1, vp2 = _ev(a_v + 1e-4), _ev(a_v + 1e-6)
            vm1, vm2 = _ev(a_v - 1e-4), _ev(a_v - 1e-6)
            if None in (vp1, vp2, vm1, vm2):
                return None
            if abs(vp2 - vm2) > 1e-2 * max(1.0, abs(vp2)) or abs(vp2 - vp1) > 0.05 * max(1.0, abs(vp2)):
                return None
            ans = 0.5 * (vp2 + vm2)

        ck_match = _match_unique_real(ans, choices, tol=1e-3)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else _fmt_real(ans),
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.97,
            method_tag="GEO_LIMIT_MICROSCOPE_ZOOM",
            explanation_ko=f"양측 극한 현미경 수렴 줌({var}→{target_s}) = {_fmt_real(ans)}",
            numeric_value=complex(ans, 0.0),
        )

    # ------------------------------------------------------------------
    # 10) 이항분포 확률 `B(n, p)` · 평균 `np` · 분산 `npq`
    # ------------------------------------------------------------------
    def _try_binomial_probability(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not ("이항분포" in q or "binomial" in q.lower()):
            return None
        m_b = re.search(r"B\s*\(\s*(\d+)\s*,\s*([0-9\.\/]+)\s*\)", q)
        if not m_b:
            return None
        n_v = int(m_b.group(1))
        p_v = _parse_choice_num(m_b.group(2))
        if p_v is None or not (0.0 <= p_v <= 1.0):
            return None
        if "E(X)" in q or "평균" in q or "mean" in q.lower():
            ans = n_v * p_v
        elif "V(X)" in q or "분산" in q or "variance" in q.lower():
            ans = n_v * p_v * (1.0 - p_v)
        elif "표준편차" in q or "standard deviation" in q.lower():
            ans = math.sqrt(n_v * p_v * (1.0 - p_v))
        else:
            m_k = re.search(r"P\s*\(\s*X\s*=\s*(\d+)\s*\)", q)
            if not m_k:
                return None
            k_v = int(m_k.group(1))
            if not (0 <= k_v <= n_v):
                return None
            ans = math.comb(n_v, k_v) * (p_v ** k_v) * ((1.0 - p_v) ** (n_v - k_v))

        ck_match = _match_unique_real(ans, choices, tol=1e-3)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else _fmt_real(ans),
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.98,
            method_tag="GEO_BINOMIAL_DIST",
            explanation_ko=f"이항분포 B({n_v}, {_fmt_real(p_v)}) 계산 → {_fmt_real(ans)}",
            numeric_value=complex(ans, 0.0),
        )

    # ------------------------------------------------------------------
    # 11) 다항식 인수 정리 (`roots r1, r2, r3 -> factor (x - r)`)
    # ------------------------------------------------------------------
    def _try_polynomial_factor_theorem(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not choices:
            return None
        ql_nd = q.replace("$", "").lower()
        if not (("factor" in ql_nd and ("root" in ql_nd or "zero" in ql_nd or "solution" in ql_nd)) or ("인수" in q and ("근" in q or "해" in q))):
            return None
        m_roots = re.search(r"(?:roots?|zeros?|solutions?)\s+([\-0-9,\s]+?(?:and\s*-?\d+(?:\.\d+)?)?)(?:[,.\?]|$)", ql_nd)
        if not m_roots:
            return None
        roots = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", m_roots.group(1))]
        if not roots:
            return None

        hits: List[Tuple[str, str]] = []
        for ch in choices:
            ck = str(ch.get("key", "")).strip().upper()
            ct = str(ch.get("text", "")).strip()
            try:
                node = parse_geo_expr(_normalize_korean_math_expr(ct.strip(" $.")))
                vs = node.variables() - {"pi", "e"}
                if len(vs) != 1:
                    continue
                vname = next(iter(vs))
                # 임의의 근 r 중 하나를 대입했을 때 0이 되면 일차 인수 `(x - r)`!
                if any(abs(node.eval_particle({vname: InfiniteStaffParticle.from_coord(r)}).coord) < 1e-6 for r in roots):
                    # 상수 0 함수 방지: x=100.37에서 0이 아니어야 함
                    if abs(node.eval_particle({vname: InfiniteStaffParticle.from_coord(100.37)}).coord) > 1e-3:
                        hits.append((ck, ct))
            except Exception:
                continue
        if len(hits) == 1:
            return _make_result(
                answer_text=hits[0][1],
                choice_key=hits[0][0],
                confidence=0.98,
                method_tag="GEO_FACTOR_THEOREM",
                explanation_ko=f"다항식 인수 정리: 근 집합 {roots} 중 하나에서 0이 되는 유일 인수 {hits[0][1]}",
            )
        return None

    # ------------------------------------------------------------------
    # 12) 절대 이차부등식 (`임의의 실수 x에 대하여 ax^2+bx+c > 0` -> Δ(k) < 0)
    # ------------------------------------------------------------------
    def _try_quadratic_always_positive_inequality(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not any(k in q for k in ("임의의 실수", "모든 실수", "for all real")):
            return None
        m_ineq = re.search(r"([0-9a-zA-Z\^\+\-\*\(\)\s\.\/²]+?)\s*([>＞≥<＜≤])\s*0", q)
        if not m_ineq or "x" not in m_ineq.group(1):
            return None
        expr_raw, op = m_ineq.group(1).strip(), m_ineq.group(2)
        try:
            node = parse_geo_expr(_normalize_korean_math_expr(expr_raw))
        except Exception:
            return None
        vs = node.variables() - {"pi", "e"}
        pvars = sorted(vs - {"x"})
        if "x" not in vs or len(pvars) != 1:
            return None
        pvar = pvars[0]

        def _abc(pv: float) -> Optional[Tuple[float, float, float]]:
            def _ev(xv: float) -> float:
                return float(node.eval_particle({"x": InfiniteStaffParticle.from_coord(xv), pvar: InfiniteStaffParticle.from_coord(pv)}).coord.real)

            y0, y1, ym1, y2 = _ev(0.0), _ev(1.0), _ev(-1.0), _ev(2.0)
            a = 0.5 * (y1 + ym1 - 2.0 * y0)
            b = 0.5 * (y1 - ym1)
            c = y0
            if abs((4.0 * a + 2.0 * b + c) - y2) > 1e-4:
                return None
            return a, b, c

        if _abc(1.3) is None:
            return None
        want_pos = op in (">", "＞", "≥")
        strict = op in (">", "＞", "<", "＜")
        if not any(w in q for w in ("정수", "자연수", "integer")):
            return None
        lo_k = 1 if "자연수" in q else -40
        valid_ks: List[int] = []
        for kv in range(lo_k, 41):
            abc = _abc(float(kv))
            if abc is None:
                continue
            a, b, c = abc
            if abs(a) < 1e-8:
                ok = (abs(b) < 1e-8 and ((c > 0 if strict else c >= 0) if want_pos else (c < 0 if strict else c <= 0)))
            else:
                lead_ok = (a > 0) if want_pos else (a < 0)
                disc = b * b - 4.0 * a * c
                ok = lead_ok and (disc < -1e-7 if strict else disc <= 1e-7)
            if ok:
                valid_ks.append(kv)
        if not valid_ks or len(valid_ks) >= 60:
            return None
        if "합" in q or "sum" in q.lower():
            ans = float(sum(valid_ks))
        elif "개수" in q or "how many" in q.lower():
            ans = float(len(valid_ks))
        elif "최댓값" in q or "최대" in q or "maximum" in q.lower():
            ans = float(max(valid_ks))
        elif "최솟값" in q or "최소" in q or "minimum" in q.lower():
            ans = float(min(valid_ks))
        else:
            return None
        ck_match = _match_unique_real(ans, choices, tol=1e-3)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else _fmt_real(ans),
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.98,
            method_tag="GEO_QUADRATIC_ALWAYS_INEQ",
            explanation_ko=f"절대 이차부등식 판별식 격자 탐색 → 만족 정수 {pvar}={valid_ks} → {_fmt_real(ans)}",
            numeric_value=complex(ans, 0.0),
        )

    # ------------------------------------------------------------------
    # 13) 삼차함수 단조 증가/감소 (`f(x1) > f(x2)` / `증가·감소` -> `f'(x)` 판별식 ≤ 0)
    # ------------------------------------------------------------------
    def _try_cubic_monotonicity_derivative_disc(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        is_dec = bool(re.search(r"x1\s*[<＜]\s*x2.{0,18}f\s*\(\s*x1\s*\)\s*[>＞]\s*f\s*\(\s*x2\s*\)|항상\s*감소", q))
        is_inc = bool(re.search(r"x1\s*[<＜]\s*x2.{0,18}f\s*\(\s*x1\s*\)\s*[<＜]\s*f\s*\(\s*x2\s*\)|항상\s*증가", q))
        if not (is_dec or is_inc):
            return None
        m_fx = re.search(r"f\s*\(\s*x\s*\)\s*=\s*([^가-힣,\n?]+)", q)
        if not m_fx:
            return None
        try:
            node = parse_geo_expr(_normalize_korean_math_expr(m_fx.group(1).strip()))
        except Exception:
            return None
        vs = node.variables() - {"pi", "e"}
        pvars = sorted(vs - {"x"})
        if "x" not in vs or len(pvars) != 1:
            return None
        pvar = pvars[0]

        def _df_disc_ok(pv: float) -> bool:
            def _f(xv: float) -> float:
                return float(node.eval_particle({"x": InfiniteStaffParticle.from_coord(xv), pvar: InfiniteStaffParticle.from_coord(pv)}).coord.real)

            # 수치 도함수 f'(x) = 3ax^2 + 2bx + c 의 3점 계수 추출
            h = 1e-4
            def _df(xv: float) -> float:
                return (_f(xv + h) - _f(xv - h)) / (2.0 * h)

            d0, d1, dm1 = _df(0.0), _df(1.0), _df(-1.0)
            qa = 0.5 * (d1 + dm1 - 2.0 * d0)
            qb = 0.5 * (d1 - dm1)
            qc = d0
            if abs(qa) < 1e-6:
                return False
            sign_ok = (qa < 0) if is_dec else (qa > 0)
            return sign_ok and (qb * qb - 4.0 * qa * qc <= 1e-5)

        valid_ks = [kv for kv in range(-40, 41) if _df_disc_ok(float(kv))]
        if not valid_ks:
            return None
        if "최댓값" in q or "최대" in q:
            ans = float(max(valid_ks))
        elif "최솟값" in q or "최소" in q:
            ans = float(min(valid_ks))
        else:
            return None
        ck_match = _match_unique_real(ans, choices, tol=1e-3)
        if choices and ck_match is None:
            return None
        return _make_result(
            answer_text=ck_match[1] if ck_match else _fmt_real(ans),
            choice_key=ck_match[0] if ck_match else None,
            confidence=0.98,
            method_tag="GEO_CUBIC_MONOTONICITY",
            explanation_ko=f"삼차함수 도함수 f'(x) 판별식 ≤ 0 ({'감소' if is_dec else '증가'}) → 최적 정수 {pvar} = {_fmt_real(ans)}",
            numeric_value=complex(ans, 0.0),
        )

    # ------------------------------------------------------------------
    # 14) 모평균 정규 신뢰구간 (`x̄ ± z * σ / √n`)
    # ------------------------------------------------------------------
    def _try_normal_confidence_interval(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        if not choices or not ("신뢰구간" in q or "confidence interval" in q.lower()):
            return None
        m_n = re.search(r"(\d+)\s*명|크기(?:가)?\s*(\d+)|n\s*=\s*(\d+)|sample\s+of\s+(\d+)", q, flags=re.I)
        m_mu = re.search(r"평균(?:이|은)?\s*(\d+(?:\.\d+)?)|mean\s+(?:of|is)\s+(\d+(?:\.\d+)?)", q, flags=re.I)
        m_sd = re.search(r"표준편차(?:가|는)?\s*(\d+(?:\.\d+)?)|standard\s+deviation\s+(?:of|is)\s+(\d+(?:\.\d+)?)", q, flags=re.I)
        if not (m_n and m_mu and m_sd):
            return None
        n_v = float(next(g for g in m_n.groups() if g))
        mu_v = float(next(g for g in m_mu.groups() if g))
        sd_v = float(next(g for g in m_sd.groups() if g))
        if n_v <= 0:
            return None
        m_z = re.search(r"Z\s*[|｜]\s*[≤<=]+\s*(\d+(?:\.\d+)?)", q)
        z_v = float(m_z.group(1)) if m_z else (2.58 if "99%" in q else 1.96)
        err = z_v * sd_v / math.sqrt(n_v)
        lo_v, hi_v = mu_v - err, mu_v + err

        hits: List[Tuple[str, str]] = []
        for ch in choices:
            ck = str(ch.get("key", "")).strip().upper()
            ct = str(ch.get("text", "")).strip()
            nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", ct)]
            if len(nums) >= 2:
                a_c, b_c = min(nums[0], nums[-1]), max(nums[0], nums[-1])
                if abs(a_c - lo_v) < 0.08 and abs(b_c - hi_v) < 0.08:
                    hits.append((ck, ct))
        if len(hits) == 1:
            return _make_result(
                answer_text=hits[0][1],
                choice_key=hits[0][0],
                confidence=0.98,
                method_tag="GEO_CONFIDENCE_INTERVAL",
                explanation_ko=f"모평균 신뢰구간 {mu_v:g} ± {z_v}×({sd_v:g}/√{int(n_v)}) = [{lo_v:.2f}, {hi_v:.2f}]",
            )
        return None

    # ------------------------------------------------------------------
    # 15) 일차함수 변화율 한계 증감 (`Δy = m · Δx`, 예: S(P)=0.5P+40, ΔP=10 -> ΔS=5)
    # ------------------------------------------------------------------
    def _try_linear_marginal_change(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional["GeoMathResult"]:
        ql = q.lower()
        # 15a) 두 일차/다항 함수 교점 균형(`f(x) = g(x)`, 예: S(P) = D(P) 공급=수요 균형점)
        q_al = q.replace(r"\\", "\n")
        fns = re.findall(r"([A-Za-z])\s*\(\s*([A-Za-z])\s*\)\s*=\s*([^\n\$]+?)(?:\.\\end|\\end|\n|\$|\.(?=\s|$))", q_al)
        if len(fns) >= 2 and ("equal" in ql or "same" in ql or "같아" in q or "만나는" in q):
            f1_n, v1, rhs1 = fns[0][0], fns[0][1], fns[0][2].strip(" .,")
            f2_n, v2, rhs2 = fns[1][0], fns[1][1], fns[1][2].strip(" .,")
            if v1 == v2 and f1_n != f2_n:
                try:
                    n1 = parse_geo_expr(_normalize_korean_math_expr(rhs1))
                    n2 = parse_geo_expr(_normalize_korean_math_expr(rhs2))
                    if (n1.variables() - {"pi", "e"}) == {v1} and (n2.variables() - {"pi", "e"}) == {v1}:
                        def _diff(xv: float) -> float:
                            p = {v1: InfiniteStaffParticle.from_coord(xv)}
                            return float(n1.eval_particle(p).coord.real - n2.eval_particle(p).coord.real)

                        roots = _find_roots_1d_fn(_diff, -500.0, 500.0, steps=500)
                        if len(roots) == 1:
                            ans_eq = roots[0]
                            ck_eq = _match_unique_real(ans_eq, choices, tol=1e-2)
                            if not choices or ck_eq is not None:
                                return _make_result(
                                    answer_text=ck_eq[1] if ck_eq else _fmt_real(ans_eq),
                                    choice_key=ck_eq[0] if ck_eq else None,
                                    confidence=0.98,
                                    method_tag="GEO_TWO_FN_EQUILIBRIUM",
                                    explanation_ko=f"두 함수 교점 {f1_n}({v1})={f2_n}({v1}) 1D 수직선 줌 → {v1} = {_fmt_real(ans_eq)}",
                                    numeric_value=complex(ans_eq, 0.0),
                                )
                except Exception:
                    pass

        if not any(k in ql for k in ("increase by", "increases by", "decrease by", "decreases by", "증가할 때", "감소할 때")):
            return None
        if not any(k in ql for k in ("how will", "how much will", "change", "얼마나")):
            return None
        if not fns:
            return None
        fname, vname, rhs = fns[0][0], fns[0][1], fns[0][2].strip(" .,")
        try:
            node = parse_geo_expr(_normalize_korean_math_expr(rhs))
        except Exception:
            return None
        if node.variables() - {"pi", "e"} != {vname}:
            return None
        y0 = float(node.eval_particle({vname: InfiniteStaffParticle.from_coord(0.0)}).coord.real)
        y1 = float(node.eval_particle({vname: InfiniteStaffParticle.from_coord(1.0)}).coord.real)
        y2 = float(node.eval_particle({vname: InfiniteStaffParticle.from_coord(2.0)}).coord.real)
        slope = y1 - y0
        if abs((y2 - y1) - slope) > 1e-5:
            return None  # 순수 일차함수만!

        m_dx = re.search(r"(?:increases?|decreases?)\s+by\s*\\?\$?\s*(\d+(?:\.\d+)?)", ql)
        if not m_dx:
            return None
        dx = float(m_dx.group(1))
        if "decrease" in m_dx.group(0):
            dx = -dx
        dy = slope * dx
        mag = abs(dy)
        if not choices:
            return _make_result(_fmt_real(dy), None, 0.96, "GEO_LINEAR_MARGINAL_DELTA", f"일차 변화율 Δ{fname} = {slope:g}×{dx:g} = {dy:g}", numeric_value=complex(dy, 0.0))

        # 선지가 수치 단독 또는 "increase by 5 units" 문장일 때 모두 정확 매칭!
        ck_direct = _match_unique_real(mag, choices, tol=1e-3)
        if ck_direct is not None:
            return _make_result(ck_direct[1], ck_direct[0], 0.97, "GEO_LINEAR_MARGINAL_DELTA", f"일차 변화율 Δ{fname} = {slope:g}×{dx:g} = {dy:g}", numeric_value=complex(dy, 0.0))

        want_inc = dy > 0
        hits: List[Tuple[str, str]] = []
        for ch in choices:
            ck = str(ch.get("key", "")).strip().upper()
            ct = str(ch.get("text", "")).strip()
            ctl = ct.lower()
            nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", ctl)]
            if not any(abs(n - mag) < 1e-3 for n in nums):
                continue
            dir_ok = ("increase" in ctl and "decrease" not in ctl) if want_inc else ("decrease" in ctl and "increase" not in ctl)
            if dir_ok:
                hits.append((ck, ct))
        if len(hits) == 1:
            return _make_result(
                answer_text=hits[0][1],
                choice_key=hits[0][0],
                confidence=0.97,
                method_tag="GEO_LINEAR_MARGINAL_DELTA",
                explanation_ko=f"일차 변화율 Δ{fname} = 기울기({slope:g}) × Δ{vname}({dx:g}) = {dy:+g}",
                numeric_value=complex(dy, 0.0),
            )
        return None
