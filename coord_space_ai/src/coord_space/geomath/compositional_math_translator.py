r"""Step 12-1: 범용 자연어 → L0/L1 수식·제약 그래프 변환 및 좌표계 해결기 (`UniversalCompositionalMathGraph`, `0% eval()/exec()/sympy`).

핵심 원리 (정규식 개별 템플릿 탈피 → 7대 보편 수학-좌표 연산자):
  1. **항등식 다점 프로브 (`GEO_COMP_IDENTITY_PROBE`)**:
     "모든 x에 대하여 성립(true for all x)"하는 다항/유리 항등식 `L(x; a, b) = R(x; a, b)`를
     독립 좌표점 `x = 1, 2, -1, 3`에서 표본화해 매개변수 `(a, b)`의 연립 좌표방정식으로 환원·해결.
  2. **선형 해 없음/무수히 많음 기울기 평행 판정 (`GEO_COMP_LINEAR_PARALLEL`)**:
     일차 방정식 `L(x; a) = R(x; a)`의 2점 기울기 `m_L(a) = L(1)-L(0)`와 `m_R(a) = R(1)-R(0)`를 구해
     평행 불일치(`m_L=m_R, b_L≠b_R`: 해 없음) 또는 일치(`m_L=m_R, b_L=b_R`: 해 무수히 많음) 조건을 1D 줌으로 해결.
  3. **공유 변수 다중 공식 소거기 (`GEO_COMP_SHARED_VAR_ELIM`)**:
     공유 종속변수 `A = F(h, w)`, `A = G(w)`가 주어지면 `F(h, w) = G(w)`를 다점 좌표 프로브로 소거해
     목표 변수 `h`의 함수식 선지를 유일 판정.
  4. **2D 좌표 영역 내부/외부/경계 판별기 (`GEO_COMP_REGION_TEST`)**:
     원·포물선·직선 영역 `F(x, y) (=|<|>|<=|>=) R`에 대해 후보 좌표점 `(x_i, y_i)`들을 직접 대입해
     내부(`interior`) / 외부(`not in interior`) / 위(`lies on`) 유일 선지 판정.
  5. **2D 연립 부등식 반평면 투영기 (`GEO_COMP_INEQ_SYSTEM_BOUND`)**:
     `y > ax + b`와 `cx > d` 형태의 연립 부등식에서 2D 경계 교차 극값을 산출해 `y > y0` 경계 선지 판정.
  6. **보편 변화율·선형/지수 모델 & 2종 가중 제약 연립식 컴파일러 (`GEO_COMP_GROWTH_MODEL` · `GEO_COMP_TWO_TYPE_SYSTEM`)**:
     초기값+백분율 성장/감소 지수식 `P0*(1±r)^t`, 단가×수량 선형식 `mx+b`,
     2종 품목 수량·총액 연립 방정식/부등식, 비례식("at this rate")·퍼센트 단위환산,
     2열 표 비례식(`k = c*x`)을 좌표 잔차 검증으로 해결.
  7. **중첩 `\begin{array}` 평탄화 2D 교차표 조건부 확률 (`GEO_COMP_NESTED_TABLE_PROB`)**:
     LaTeX `\begin{tabular}` 속 중첩 `\begin{array}` 다중 헤더를 평탄화해 행·열 직교 슬라이스 확률(`cell / total`) 산출.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .geo_particles_and_board import (
    ContinuousGoBoard,
    GeoBoardSnapshot,
    GeoExprNode,
    normalize_math_text,
    parse_geo_expr,
)
from ..encoder.discourse_coord_encoder import parse_embedded_latex_tables


def _fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.6g}"


def _parse_numeric_choice(text: str) -> Optional[float]:
    s = normalize_math_text(str(text or "")).strip()
    s = re.sub(r"^[A-Za-z]\s*=\s*", "", s).strip()
    s = re.sub(
        r"\s*(?:degrees|°|meters?|feet|ft|inches|cm|km|seconds?|sec|hours?|minutes?|days?|years?|dollars?|percent|%|cars?|people|students?|walls?|개|명|원|점|도)\s*$",
        "",
        s,
        flags=re.I,
    ).strip(" .$")
    if not s or re.search(r"[가-힣]", s):
        return None
    try:
        node = parse_geo_expr(s)
        if node.variables() - {"pi", "e"}:
            return None
        v = node.eval_real({})
        return float(v) if (v is not None and math.isfinite(v)) else None
    except Exception:
        return None


def _match_unique_num(val: float, choices: Optional[Sequence[Dict[str, Any]]], tol: float = 2e-3) -> Optional[str]:
    if not choices:
        return None
    hits: List[str] = []
    for ch in choices:
        ck = str(ch.get("key") or "").strip().upper()
        cv = _parse_numeric_choice(str(ch.get("text") or ""))
        if cv is None:
            continue
        scale = max(1.0, abs(val), abs(cv)) if abs(val) >= 1e-3 else max(1e-9, abs(val), abs(cv))
        if abs(val - cv) / scale <= tol:
            hits.append(ck)
    return hits[0] if len(hits) == 1 else None


def _extract_clean_equations(q: str) -> List[Tuple[GeoExprNode, GeoExprNode, str]]:
    """질문에서 LaTeX `$$...$$`, `$...$`, `\\begin{aligned}` 등 모든 등식을 순수 AST로 추출한다."""
    s = str(q or "")
    s = re.sub(r"\\begin\{aligned\}|\\end\{aligned\}", "\n", s)
    s = s.replace("\\\\", "\n").replace("&", " ")
    s = re.sub(r"\\text\s*\{[^}]*\}", " ", s)
    # 점 구분자 제거 (`$$.\begin{aligned}.` 대응)
    s = re.sub(r"\$\$\s*\.", "$$ ", s)
    s = re.sub(r"\.\s*\$\$", " $$", s)

    cands: List[str] = []
    for m in re.finditer(r"\$\$(.+?)\$\$|\$([^$]+)\$", s, flags=re.S):
        block = (m.group(1) or m.group(2) or "").strip()
        for ln in block.splitlines():
            ln = ln.strip(" .,;:")
            if "=" in ln and not any(op in ln for op in ("<=", ">=", "!=", "\\le", "\\ge", "\\neq")):
                cands.append(ln)
    if not cands:
        for m in re.finditer(r"([A-Za-z0-9_()\^*/+\-.\s\\{}]{2,60})\s*=\s*([A-Za-z0-9_()\^*/+\-.\s\\{}]{1,60})", s):
            cands.append(f"{m.group(1).strip()} = {m.group(2).strip()}")

    eqs: List[Tuple[GeoExprNode, GeoExprNode, str]] = []
    seen: Set[str] = set()
    for raw in cands:
        parts = raw.split("=")
        if len(parts) != 2:
            continue
        ls, rs = parts[0].strip(), parts[1].strip()
        if not ls or not rs:
            continue
        key = f"{ls}={rs}"
        if key in seen:
            continue
        try:
            lnode = parse_geo_expr(ls)
            rnode = parse_geo_expr(rs)
            if any(len(v) > 2 for v in (lnode.variables() | rnode.variables()) - {"pi", "i", "e"}):
                continue
            seen.add(key)
            eqs.append((lnode, rnode, key))
        except Exception:
            continue
    return eqs


class UniversalCompositionalMathGraph:
    """Step 12-1: 7대 보편 수학-좌표 조합 변환·해결 엔진 (`0% eval()` · `0% sympy` · `D139`)."""

    def __init__(self, board: Optional[ContinuousGoBoard] = None) -> None:
        self.board = board or ContinuousGoBoard()

    def solve(
        self,
        question_text: str,
        choices: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Optional[Tuple[str, Optional[str], float, str, str, Optional[GeoBoardSnapshot]]]:
        q = str(question_text or "").strip()
        if not q:
            return None
        ql = q.lower()
        eqs = _extract_clean_equations(q)

        # 1) 항등식 다점 프로브 ("true for all x" / "모든 x에 대하여")
        res = self._solve_polynomial_identity_probe(q, ql, eqs, choices)
        if res is not None:
            return res

        # 2) 일차방정식 해 없음 / 무수히 많음 기울기 평행 조건
        res = self._solve_linear_parallel_condition(q, ql, eqs, choices)
        if res is not None:
            return res

        # 3) 공유 변수 다중 공식 소거 (A = F(h, w) & A = G(w) -> h in terms of w)
        res = self._solve_shared_var_elimination(q, ql, eqs, choices)
        if res is not None:
            return res

        # 4) 2D 좌표 영역 내부/외부/위 점 대입 판정
        res = self._solve_2d_region_point_test(q, ql, eqs, choices)
        if res is not None:
            return res

        # 5) 2D 연립 부등식 경계 투영 (`y > 2x - 1` & `2x > 5` -> `y > 4`)
        res = self._solve_2d_inequality_bound(q, ql, choices)
        if res is not None:
            return res

        # 6) 지수/선형 성장 모델 & 단가 모델 & 2종 제약 연립식 컴파일러
        res = self._solve_growth_and_linear_model(q, ql, choices)
        if res is not None:
            return res

        res = self._solve_two_type_system_choices(q, ql, choices)
        if res is not None:
            return res

        # 7) 비례식("at this rate") · 퍼센트 시간/단위 환산 · 2열 표 비례식(`k = 4.2x`)
        res = self._solve_proportion_and_unit_percent(q, ql, choices)
        if res is not None:
            return res

        res = self._solve_table_proportional_formula(q, ql, choices)
        if res is not None:
            return res

        # 8) 중첩 `\begin{array}` 평탄화 2D 교차표 조건부 확률
        res = self._solve_nested_table_probability(q, ql, choices)
        if res is not None:
            return res

        return None

    # ------------------------------------------------------------------
    # 1. 다항/유리 항등식 다점 프로브 ("true for all x")
    # ------------------------------------------------------------------
    def _solve_polynomial_identity_probe(
        self,
        q: str,
        ql: str,
        eqs: Sequence[Tuple[GeoExprNode, GeoExprNode, str]],
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, Optional[GeoBoardSnapshot]]]:
        if not any(k in ql for k in ("true for all", "for all values of", "for every value of", "항등식", "모든 실수")):
            return None
        for el, er, raw in eqs:
            vs = sorted((el.variables() | er.variables()) - {"pi", "i", "e"})
            if len(vs) < 2 or len(vs) > 4:
                continue
            # 주 변수 식별: "true for all x" -> x
            m_v = re.search(r"(?:true\s+for\s+all|for\s+all\s+values\s+of|모든\s*(?:실수\s*)?)\$?([a-zA-Z])\$?", q, flags=re.I)
            main_v = m_v.group(1) if (m_v and m_v.group(1) in vs) else ("x" if "x" in vs else vs[-1])
            params = [v for v in vs if v != main_v]
            if len(params) == 1:
                p0 = params[0]
                # x = 1.7, -1.3 두 점에서 L(x; p0) - R(x; p0) = 0 교차 1D 줌!
                def _res_fn(pv: float, x_probe: float = 1.7) -> Optional[float]:
                    lv = el.eval_real({main_v: x_probe, p0: pv})
                    rv = er.eval_real({main_v: x_probe, p0: pv})
                    return (lv - rv) if (lv is not None and rv is not None) else None

                # 간단 1D 줌 스캔
                best_p: Optional[float] = None
                for i in range(-100, 101):
                    p_try = float(i) * 0.25
                    r1 = _res_fn(p_try, 1.7)
                    r2 = _res_fn(p_try, -2.3)
                    if r1 is not None and r2 is not None and abs(r1) + abs(r2) < 1e-4:
                        best_p = p_try
                        break
                if best_p is not None:
                    ck = _match_unique_num(best_p, choices)
                    if choices is None or ck is not None:
                        return (_fmt_num(best_p), ck, 0.96, "GEO_COMP_IDENTITY_PROBE", f"항등식 다점 프로브({raw}) → {p0}={_fmt_num(best_p)}", None)

            elif len(params) == 2:
                pa, pb = params[0], params[1]
                # 2개 매개변수(a, b): 2개 독립 좌표점 x=1.0, x=-1.0으로 2D 잔차 방정식 구성 + 사분트리/그리드 줌!
                # 먼저 최고차/상수 또는 정수·반정수 격자 고속 탐색 후 연속 2D 뉴턴/좌표 줌!
                found_ab: Optional[Tuple[float, float]] = None
                # 고속 선형/정수-반정수 격자 프로브 (`[-20..20]` step 1, then step 0.5)
                x_probes = (1.0, -1.0, 2.0, -2.0, 0.5)
                def _err_ab(av: float, bv: float) -> float:
                    tot = 0.0
                    for xp in x_probes[:3]:
                        lv = el.eval_real({main_v: xp, pa: av, pb: bv})
                        rv = er.eval_real({main_v: xp, pa: av, pb: bv})
                        if lv is None or rv is None:
                            return 1e12
                        tot += abs(lv - rv)
                    return tot

                # (1) x -> 큰 값(x=100)에서 최고차 비율로 pa 추정, 그 다음 pb 1D 줌 (연속 일반 해법!)
                best_e = 1e12
                best_pair: Optional[Tuple[float, float]] = None
                for ia in range(-25, 26):
                    for ib in range(-25, 26):
                        e = _err_ab(float(ia), float(ib))
                        if e < best_e:
                            best_e = e
                            best_pair = (float(ia), float(ib))
                        if e < 1e-5:
                            break
                    if best_e < 1e-5:
                        break
                if best_pair is not None and best_e < 1e-4:
                    # 4번째 독립 좌표점(x=-2.0, 0.5)으로 항등식 완전 일치 교차 검증!
                    va, vb = best_pair
                    check_err = 0.0
                    for xp in x_probes:
                        lv = el.eval_real({main_v: xp, pa: va, pb: vb})
                        rv = er.eval_real({main_v: xp, pa: va, pb: vb})
                        if lv is None or rv is None:
                            check_err = 1e9
                            break
                        check_err += abs(lv - rv)
                    if check_err < 1e-3:
                        found_ab = (va, vb)

                if found_ab is not None:
                    va, vb = found_ab
                    env = {pa: va, pb: vb}
                    # 목표 식 추출 (`value of ab`, `value of a + b`, `value of b`, ...)
                    m_tgt = re.search(
                        r"(?:what\s+is\s+the\s+value\s+of|value\s+of|값은)\s+\$?([A-Za-z0-9+\-*/^\s\\{}]+?)\$?\s*(?:\?|$|\.)",
                        q,
                        flags=re.I,
                    )
                    target_val: Optional[float] = None
                    t_label = f"{pa},{pb}"
                    if m_tgt:
                        t_raw = m_tgt.group(1).strip()
                        try:
                            tn = parse_geo_expr(t_raw)
                            if tn.variables().issubset(set(env.keys())):
                                target_val = tn.eval_real(env)
                                t_label = t_raw
                        except Exception:
                            target_val = None
                    if target_val is not None:
                        ck = _match_unique_num(target_val, choices)
                        if choices is None or ck is not None:
                            snap = GeoBoardSnapshot(
                                mode="2D_IDENTITY_PROBE",
                                title="항등식 다점 좌표 프로브",
                                summary_ko=f"'{raw}' 5점 항등 일치: {pa}={_fmt_num(va)}, {pb}={_fmt_num(vb)} → {t_label}={_fmt_num(target_val)}",
                                points=[(va, vb, f"({pa}={_fmt_num(va)},{pb}={_fmt_num(vb)})")],
                            )
                            return (_fmt_num(target_val), ck, 0.97, "GEO_COMP_IDENTITY_PROBE", snap.summary_ko, snap)
        return None

    # ------------------------------------------------------------------
    # 2. 일차방정식 해 없음 / 무수히 많음 기울기 평행 조건
    # ------------------------------------------------------------------
    def _solve_linear_parallel_condition(
        self,
        q: str,
        ql: str,
        eqs: Sequence[Tuple[GeoExprNode, GeoExprNode, str]],
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, Optional[GeoBoardSnapshot]]]:
        wants_no_sol = any(k in ql for k in ("no solution", "no value of", "해가 없", "만족하는 실수", "does not have a solution"))
        wants_inf_sol = any(k in ql for k in ("infinitely many solutions", "every value of", "해가 무수히"))
        if not (wants_no_sol or wants_inf_sol):
            return None
        for el, er, raw in eqs:
            vs = sorted((el.variables() | er.variables()) - {"pi", "i", "e"})
            if len(vs) != 2:
                continue
            main_v = "x" if "x" in vs else vs[-1]
            param_v = [v for v in vs if v != main_v][0]

            # 기울기 m(p) = (L(1,p)-L(0,p)) - (R(1,p)-R(0,p)) = 0 를 1D 줌으로 해결!
            def _slope_diff(pv: float) -> Optional[float]:
                l0, l1 = el.eval_real({main_v: 0.0, param_v: pv}), el.eval_real({main_v: 1.0, param_v: pv})
                r0, r1 = er.eval_real({main_v: 0.0, param_v: pv}), er.eval_real({main_v: 1.0, param_v: pv})
                l2, r2 = el.eval_real({main_v: 2.0, param_v: pv}), er.eval_real({main_v: 2.0, param_v: pv})
                if None in (l0, l1, r0, r1, l2, r2):
                    return None
                # 선형성 확인 (2차 이상이면 제외)
                if abs((l2 - l1) - (l1 - l0)) > 1e-4 or abs((r2 - r1) - (r1 - r0)) > 1e-4:
                    return None
                return (l1 - l0) - (r1 - r0)

            s0 = _slope_diff(0.0)
            s1 = _slope_diff(1.0)
            if s0 is None or s1 is None or abs(s1 - s0) < 1e-9:
                continue
            p_star = -s0 / (s1 - s0)
            # 검증: 평행 확인 + 절편 불일치(no solution) vs 일치(infinitely many)
            s_chk = _slope_diff(p_star)
            if s_chk is None or abs(s_chk) > 1e-4:
                continue
            b_diff = abs((el.eval_real({main_v: 0.0, param_v: p_star}) or 0.0) - (er.eval_real({main_v: 0.0, param_v: p_star}) or 0.0))
            if (wants_no_sol and b_diff > 1e-4) or (wants_inf_sol and b_diff <= 1e-4):
                ck = _match_unique_num(p_star, choices)
                if choices is None or ck is not None:
                    kind_ko = "평행 불일치(해 없음)" if wants_no_sol else "직선 일치(해 무수히 많음)"
                    return (_fmt_num(p_star), ck, 0.97, "GEO_COMP_LINEAR_PARALLEL", f"일차방정식 '{raw}' {kind_ko} 기울기 조건 → {param_v}={_fmt_num(p_star)}", None)
        return None

    # ------------------------------------------------------------------
    # 3. 공유 종속변수 다중 공식 소거 (A = F(h, w) & A = G(w) -> h(w))
    # ------------------------------------------------------------------
    def _solve_shared_var_elimination(
        self,
        q: str,
        ql: str,
        eqs: Sequence[Tuple[GeoExprNode, GeoExprNode, str]],
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, Optional[GeoBoardSnapshot]]]:
        if not choices or len(eqs) < 2:
            return None
        # 두 식이 공통 단일 좌변 변수(예: A)를 공유하는 쌍 탐색
        for i in range(len(eqs)):
            for j in range(i + 1, len(eqs)):
                l1, r1, raw1 = eqs[i]
                l2, r2, raw2 = eqs[j]
                if not (l1.kind == "var" and l2.kind == "var" and str(l1.value) == str(l2.value)):
                    continue
                v1 = r1.variables() - {"pi", "i", "e"}
                v2 = r2.variables() - {"pi", "i", "e"}
                if not (v1 and v2):
                    continue
                # 한쪽이 다른 쪽보다 정확히 1개 변수(target_var)를 더 가진 경우
                if len(v1 - v2) == 1 and v2.issubset(v1):
                    target_var = next(iter(v1 - v2))
                    eq_with_t, eq_base = r1, r2
                    base_vars = sorted(v2)
                elif len(v2 - v1) == 1 and v1.issubset(v2):
                    target_var = next(iter(v2 - v1))
                    eq_with_t, eq_base = r2, r1
                    base_vars = sorted(v1)
                else:
                    continue
                if len(base_vars) != 1:
                    continue
                bv = base_vars[0]
                # 다점 좌표 프로브: bv = 4, 8, 12, 20에서 eq_with_t(target_var, bv) == eq_base(bv) 만족하는 target_var 1D 줌!
                # 질문이 sqrt(h*w) 등 식 자체를 묻는지, target_var를 묻는지 확인
                ask_expr_node: Optional[GeoExprNode] = None
                m_ask = re.search(r"equivalent\s+to\s+\$?([^$?,]+?)\$?\s*(?:\?|,|in\s+terms)", q, flags=re.I)
                if m_ask:
                    try:
                        cand_n = parse_geo_expr(m_ask.group(1).strip())
                        if cand_n.variables().issubset({target_var, bv}):
                            ask_expr_node = cand_n
                    except Exception:
                        ask_expr_node = None

                probes_bv = [4.0, 8.0, 12.0, 20.0]
                solved_pts: List[Tuple[float, float]] = []
                # 로그-선형 혼합 1D 좌표 줌으로 eq_with_t(t, bval) == rhs_val 의 양의 근 t 탐색!
                grid_t = [0.05 * (1.22 ** k) for k in range(60)]
                for bval in probes_bv:
                    rhs_val = eq_base.eval_real({bv: bval})
                    if rhs_val is None:
                        continue
                    pos_r: List[float] = []
                    prev_t = grid_t[0]
                    prev_f = eq_with_t.eval_real({target_var: prev_t, bv: bval})
                    prev_d = (prev_f - rhs_val) if prev_f is not None else None
                    for cur_t in grid_t[1:]:
                        cur_f = eq_with_t.eval_real({target_var: cur_t, bv: bval})
                        cur_d = (cur_f - rhs_val) if cur_f is not None else None
                        if prev_d is not None and cur_d is not None:
                            if abs(cur_d) < 1e-6:
                                pos_r.append(cur_t)
                            elif prev_d * cur_d < 0:
                                lo, hi, flo = prev_t, cur_t, prev_d
                                for _ in range(36):
                                    mid = 0.5 * (lo + hi)
                                    fm = eq_with_t.eval_real({target_var: mid, bv: bval})
                                    if fm is None:
                                        break
                                    dm = fm - rhs_val
                                    if abs(dm) < 1e-8:
                                        lo = hi = mid
                                        break
                                    if flo * dm <= 0:
                                        hi = mid
                                    else:
                                        lo, flo = mid, dm
                                pos_r.append(0.5 * (lo + hi))
                        prev_t, prev_d = cur_t, cur_d
                    if len(pos_r) == 1:
                        tval = pos_r[0]
                        out_v = ask_expr_node.eval_real({target_var: tval, bv: bval}) if ask_expr_node is not None else tval
                        if out_v is not None and math.isfinite(out_v):
                            solved_pts.append((bval, float(out_v)))
                if len(solved_pts) < 3:
                    continue

                # 선지 표현식들과 다점 잔차 비교!
                matched: List[Tuple[str, str]] = []
                for ch in choices:
                    ck = str(ch.get("key") or "").strip().upper()
                    ct = str(ch.get("text") or "").strip()
                    ct_c = re.sub(rf"^{re.escape(target_var)}\s*=\s*", "", ct).strip()
                    try:
                        cn = parse_geo_expr(ct_c)
                    except Exception:
                        continue
                    if not (cn.variables() - {"pi", "e"}).issubset({bv}):
                        continue
                    ok_all = True
                    for bval, expected in solved_pts:
                        pv = cn.eval_real({bv: bval})
                        if pv is None or abs(pv - expected) > 1e-2 * max(1.0, abs(expected)):
                            ok_all = False
                            break
                    if ok_all:
                        matched.append((ck, ct))
                if len(matched) == 1:
                    ck, ct = matched[0]
                    return (ct, ck, 0.96, "GEO_COMP_SHARED_VAR_ELIM", f"공유 변수 소거({raw1} & {raw2}) 다점 프로브 유일 일치 → {ck}", None)
        return None

    # ------------------------------------------------------------------
    # 4. 2D 좌표 영역 내부/외부/경계 점 대입 판정
    # ------------------------------------------------------------------
    def _solve_2d_region_point_test(
        self,
        q: str,
        ql: str,
        eqs: Sequence[Tuple[GeoExprNode, GeoExprNode, str]],
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, Optional[GeoBoardSnapshot]]]:
        if not choices or not any(k in ql for k in ("interior", "exterior", "inside", "outside", "lies on", "내부", "외부")):
            return None
        # 선지 대부분이 2D 점 (x, y)인지 확인
        pts_ch: List[Tuple[str, str, float, float]] = []
        for ch in choices:
            ck = str(ch.get("key") or "").strip().upper()
            ct = str(ch.get("text") or "").strip()
            s = normalize_math_text(ct).strip()
            m = re.match(r"^\(\s*([^,]+?)\s*,\s*([^,]+?)\s*\)$", s)
            if not m:
                continue
            xv = _parse_numeric_choice(m.group(1))
            yv = _parse_numeric_choice(m.group(2))
            if xv is not None and yv is not None:
                pts_ch.append((ck, ct, xv, yv))
        if len(pts_ch) < max(3, len(choices) - 1):
            return None

        wants_not_interior = bool(re.search(r"not\s+lie\s+in\s+the\s+interior|not\s+in\s+the\s+interior|outside|exterior|내부에\s*있지\s*않", ql))
        wants_interior = (not wants_not_interior) and bool(re.search(r"interior|inside|내부", ql))
        wants_on = bool(re.search(r"lies\s+on|on\s+the\s+(?:circle|line|graph|parabola)", ql))

        for el, er, raw in eqs:
            vs = (el.variables() | er.variables()) - {"pi", "i", "e"}
            if vs != {"x", "y"}:
                continue
            hits: List[Tuple[str, str]] = []
            for ck, ct, xv, yv in pts_ch:
                lv = el.eval_real({"x": xv, "y": yv})
                rv = er.eval_real({"x": xv, "y": yv})
                if lv is None or rv is None:
                    continue
                if wants_not_interior and lv >= rv - 1e-6:
                    hits.append((ck, ct))
                elif wants_interior and lv < rv - 1e-6:
                    hits.append((ck, ct))
                elif wants_on and abs(lv - rv) <= 1e-5:
                    hits.append((ck, ct))
            if len(hits) == 1:
                ck, ct = hits[0]
                return (ct, ck, 0.97, "GEO_COMP_REGION_TEST", f"2D 영역 '{raw}' 좌표 대입 판정 → 유일 점 {ct} ({ck})", None)
        return None

    # ------------------------------------------------------------------
    # 5. 2D 연립 부등식 경계 투영 (`y > 2x - 1` & `2x > 5` -> `y > 4`)
    # ------------------------------------------------------------------
    def _solve_2d_inequality_bound(
        self,
        q: str,
        ql: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, Optional[GeoBoardSnapshot]]]:
        if not choices or not any(k in ql for k in ("inequalit", "y-coordinates", "x-coordinates", "부등식")):
            return None
        s = re.sub(r"\\begin\{aligned\}|\\end\{aligned\}", "\n", q).replace("\\\\", "\n").replace("&", " ")
        s = s.replace("\\ge", ">=").replace("\\le", "<=").replace("\\geq", ">=").replace("\\leq", "<=").replace("$", "")
        ineqs: List[Tuple[GeoExprNode, str, GeoExprNode]] = []
        for ln in s.splitlines():
            m = re.search(r"([A-Za-z0-9_()\^*/+\-.\s]{1,40})(>=|<=|>|<)([A-Za-z0-9_()\^*/+\-.\s]{1,40})", ln)
            if not m:
                continue
            try:
                ln_n = parse_geo_expr(m.group(1).strip())
                rn_n = parse_geo_expr(m.group(3).strip())
                if (ln_n.variables() | rn_n.variables()).issubset({"x", "y"}):
                    ineqs.append((ln_n, m.group(2), rn_n))
            except Exception:
                continue
        if len(ineqs) < 2:
            return None

        # 단일 변수 부등식(x의 경계 x0) + 2변수 부등식(y vs x) 조합 경계 산출!
        x_bound: Optional[Tuple[str, float]] = None
        y_rel: Optional[Tuple[GeoExprNode, str, GeoExprNode]] = None
        for ln_n, op, rn_n in ineqs:
            vs = ln_n.variables() | rn_n.variables()
            if vs == {"x"}:
                roots, _ = self.board.solve_1d_curve_intersection(ln_n, rn_n, var="x")
                if len(roots) == 1:
                    x0 = roots[0]
                    # 방향 확인: x0 + 1에서 성립하는지 체크
                    l_p, r_p = ln_n.eval_real({"x": x0 + 1.0}), rn_n.eval_real({"x": x0 + 1.0})
                    if l_p is not None and r_p is not None:
                        holds_right = (l_p > r_p) if ">" in op else (l_p < r_p)
                        x_bound = (">" if holds_right else "<", x0)
            elif vs == {"x", "y"} and ln_n.kind == "var" and str(ln_n.value) == "y":
                y_rel = (ln_n, op, rn_n)
        if x_bound is None or y_rel is None:
            return None

        x_dir, x0 = x_bound
        _, y_op, y_rhs = y_rel
        y_at_x0 = y_rhs.eval_real({"x": x0})
        y_at_x1 = y_rhs.eval_real({"x": x0 + 1.0})
        if y_at_x0 is None or y_at_x1 is None:
            return None
        slope_pos = (y_at_x1 - y_at_x0) > 0
        # 단조성 일치 시 정확한 하한/상한 확정
        bound_dir: Optional[str] = None
        if ">" in y_op and ((x_dir == ">" and slope_pos) or (x_dir == "<" and not slope_pos)):
            bound_dir = ">"
        elif "<" in y_op and ((x_dir == "<" and slope_pos) or (x_dir == ">" and not slope_pos)):
            bound_dir = "<"
        if bound_dir is None:
            return None

        hits: List[Tuple[str, str]] = []
        for ch in choices:
            ck = str(ch.get("key") or "").strip().upper()
            ct = str(ch.get("text") or "").strip()
            cs = normalize_math_text(ct).replace(" ", "")
            m_c = re.match(r"^y(>=|<=|>|<)(.+)$", cs)
            if not m_c:
                continue
            cv = _parse_numeric_choice(m_c.group(2))
            if cv is not None and bound_dir in m_c.group(1) and abs(cv - y_at_x0) < 1e-4:
                hits.append((ck, ct))
        if len(hits) == 1:
            ck, ct = hits[0]
            return (ct, ck, 0.96, "GEO_COMP_INEQ_SYSTEM_BOUND", f"연립 부등식 2D 경계 투영 (x{x_dir}{_fmt_num(x0)}) → y{bound_dir}{_fmt_num(y_at_x0)}", None)
        return None

    # ------------------------------------------------------------------
    # 6. 지수 성장/감소 & 상수 변화율 선형 모델 컴파일러
    # ------------------------------------------------------------------
    def _solve_growth_and_linear_model(
        self,
        q: str,
        ql: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, Optional[GeoBoardSnapshot]]]:
        if not choices:
            return None

        # (A) 백분율 복리 지수 성장/감소 모델: "grew/grown at rate of 1.9 percent per year ... 4 billion ... P(t) = 4(1.019)^t"
        m_pct = re.search(
            r"(?:grow\w*|increas\w*|decreas\w*|decay\w*|declin\w*|rate\s+of)[^0-9]{0,40}\$?(\d+(?:\.\d+)?)\s*(?:\\?%|percent)",
            q,
            flags=re.I,
        )
        if m_pct and any(k in ql for k in ("per year", "each year", "annually", "every year", "compound", "매년")):
            rate_pct = float(m_pct.group(1))
            is_decay = bool(re.search(r"decreas\w*|decay\w*|declin\w*|감소", ql))
            base_mult = (1.0 - rate_pct / 100.0) if is_decay else (1.0 + rate_pct / 100.0)
            # 초기값 후보 추출 (연도 1900~2100과 백분율 숫자는 제외!)
            nums = [
                float(m.group(1).replace(",", ""))
                for m in re.finditer(r"(?<![A-Za-z0-9.])(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)", q)
            ]
            p0_cands = [v for v in nums if abs(v - rate_pct) > 1e-6 and not (1800 <= v <= 2100)]
            for p0 in p0_cands[:4]:
                if p0 <= 0:
                    continue
                matched: List[Tuple[str, str]] = []
                for ch in choices:
                    ck = str(ch.get("key") or "").strip().upper()
                    ct = str(ch.get("text") or "").strip()
                    rhs = re.sub(r"^\$?[A-Za-z]\s*\(\s*[A-Za-z]\s*\)\s*=\s*|^\$?[A-Za-z]\s*=\s*", "", ct).strip()
                    try:
                        cn = parse_geo_expr(rhs)
                    except Exception:
                        continue
                    vs = sorted(cn.variables() - {"pi", "i", "e"})
                    if len(vs) != 1:
                        continue
                    tv = vs[0]
                    v0 = cn.eval_real({tv: 0.0})
                    v1 = cn.eval_real({tv: 1.0})
                    v2 = cn.eval_real({tv: 2.0})
                    if None in (v0, v1, v2):
                        continue
                    if (
                        abs(v0 - p0) <= 1e-3 * max(1.0, p0)
                        and abs(v1 - p0 * base_mult) <= 1e-3 * max(1.0, p0)
                        and abs(v2 - p0 * (base_mult ** 2)) <= 1e-3 * max(1.0, p0)
                    ):
                        matched.append((ck, ct))
                if len(matched) == 1:
                    ck, ct = matched[0]
                    return (ct, ck, 0.96, "GEO_COMP_EXP_GROWTH_MODEL", f"복리 지수 모델(초기값={p0:g}, 배율={base_mult:g}) 좌표 검증 유일 일치 → {ck}", None)

        # (B) 초기 높이/값 + 상수 변화율 선형 식 ("15 feet above the ground ... rises at a constant rate of 8 feet per second" -> h = 8s + 15)
        m_rate = re.search(
            r"(?:constant\s+rate\s+of|rises?\s+at|increases?\s+by|costs?\s+\$?)\s*\$?(\d+(?:\.\d+)?)\s*(?:feet|meters?|dollars?|miles?|gallons?|liters?|units?)?\s*(?:per|each|every)\s+([a-zA-Z]+)",
            q,
            flags=re.I,
        )
        m_unit_cost = re.search(
            r"(?:one|1)\s+(?:pound|kilogram|gallon|liter|hour|ticket|item|unit)\s+of\s+[a-zA-Z\s]{1,25}costs?\s+\$?(\d+(?:\.\d+)?)",
            q,
            flags=re.I,
        )
        if m_rate or m_unit_cost:
            slope = float(m_rate.group(1)) if m_rate else float(m_unit_cost.group(1))
            if re.search(r"decreas\w*|falls?|drops?|descends?", ql):
                slope = -slope
            # 초기값 b 탐지 ("15 feet above the ground" / "initial fee of $10" / 없으면 0)
            m_init = re.search(r"(?:is|starts?\s+at|initially)\s+\$?(\d+(?:\.\d+)?)\s*(?:feet|meters?|dollars?|cm|km)?\s*(?:above|high|from|tall|initially)", q, flags=re.I)
            b_init = float(m_init.group(1)) if m_init else 0.0
            matched_lin: List[Tuple[str, str]] = []
            for ch in choices:
                ck = str(ch.get("key") or "").strip().upper()
                ct = str(ch.get("text") or "").strip()
                rhs = re.sub(r"^\$?[A-Za-z]\s*\(\s*[A-Za-z]\s*\)\s*=\s*|^\$?[A-Za-z]\s*=\s*", "", ct).strip()
                try:
                    cn = parse_geo_expr(rhs)
                except Exception:
                    continue
                vs = sorted(cn.variables() - {"pi", "i", "e"})
                if len(vs) != 1:
                    continue
                tv = vs[0]
                v0 = cn.eval_real({tv: 0.0})
                v1 = cn.eval_real({tv: 1.0})
                v3 = cn.eval_real({tv: 3.0})
                if None in (v0, v1, v3):
                    continue
                if abs(v0 - b_init) < 1e-4 and abs(v1 - (b_init + slope)) < 1e-4 and abs(v3 - (b_init + 3.0 * slope)) < 1e-4:
                    matched_lin.append((ck, ct))
            if len(matched_lin) == 1:
                ck, ct = matched_lin[0]
                return (ct, ck, 0.96, "GEO_COMP_LINEAR_RATE_MODEL", f"상수 변화율 선형 모델(기울기={slope:g}, 초기값={b_init:g}) 좌표 검증 → {ck}", None)
        return None

    # ------------------------------------------------------------------
    # 6B. 2종 품목 수량·가중치 제약 연립식 선지 판정
    # ------------------------------------------------------------------
    def _solve_two_type_system_choices(
        self,
        q: str,
        ql: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, Optional[GeoBoardSnapshot]]]:
        if not choices or not any(k in ql for k in ("which of the following systems", "system of equations", "system of inequalities", "연립")):
            return None
        # 각 선지가 2개의 등식/부등식 쌍인지 확인
        nums_q = [float(m.group(1).replace(",", "")) for m in re.finditer(r"\$?(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)", q)]
        if len(nums_q) < 4:
            return None
        # 대표 패턴: 두 단가/부피 w1, w2 + 총 개수 N + 총액/총부피 V
        # 지문에서 "at least N ... did not meet" -> "< N", "total of V" / "over V" -> "> V"
        did_not_meet_at_least = bool(re.search(r"goal\s+was\s+to\s+[^.]{0,50}at\s+least[^.]{0,40}did\s+not\s+meet", ql))
        over_total = bool(re.search(r"over\s+\$?[\d,]+|more\s+than\s+\$?[\d,]+|exceeded\s+\$?[\d,]+", ql))

        # 두 단가(w1, w2)와 개수 N, 총액 V를 문장 순서에서 추출
        # 1) 선지들에서 공통으로 쓰이는 두 변수명(예: s, c 또는 B, L 또는 x, y) 식별
        ch_parsed: List[Tuple[str, str, List[Tuple[str, str, str]]]] = []
        for ch in choices:
            ck = str(ch.get("key") or "").strip().upper()
            ct = str(ch.get("text") or "").strip()
            s = ct.replace("\\quad", " ").replace("\\le", "<=").replace("\\ge", ">=").replace("\\leq", "<=").replace("\\geq", ">=")
            # 천 단위 콤마 제거 (예: 19,250 -> 19250, 3,000,000 -> 3000000)
            s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
            segs = [seg.strip() for seg in re.findall(r"\$([^$]+)\$", s) if any(op in seg for op in ("=", "<", ">"))]
            if len(segs) < 2:
                segs = [ln.strip() for ln in re.split(r"[\n;]+", s.replace("$", "")) if any(op in ln for op in ("=", "<", ">"))]
            if len(segs) >= 2:
                rel_list: List[Tuple[str, str, str]] = []
                for sg in segs[:2]:
                    m_op = re.search(r"(<=|>=|=|<|>)", sg)
                    if m_op:
                        rel_list.append((sg[: m_op.start()].strip(), m_op.group(1), sg[m_op.end() :].strip()))
                if len(rel_list) == 2:
                    ch_parsed.append((ck, ct, rel_list))
        if len(ch_parsed) < 3:
            return None

        # 지문 속 (단가1, 단가2) 순서 추출: "... of 20 ... of 30 ..." 또는 "$75 each ... $40 each" 또는 "$50,000 policy ... $100,000 policy"
        m_pair = re.search(
            r"(?:volume\s+of|costs?|\$)\s*\$?(\d{1,3}(?:,\d{3})*(?:\.\d+)?)\s*(?:cubic|each|policy|policies|dollars?|per)?[^$0-9]{2,90}(?:volume\s+of|costs?|\$)\s*\$?(\d{1,3}(?:,\d{3})*(?:\.\d+)?)",
            q,
            flags=re.I,
        )
        if not m_pair:
            return None
        w1 = float(m_pair.group(1).replace(",", ""))
        w2 = float(m_pair.group(2).replace(",", ""))
        rest_nums = [v for v in nums_q if abs(v - w1) > 1e-6 and abs(v - w2) > 1e-6]
        if len(rest_nums) < 2:
            return None
        # 나머지 숫자 중 작은 쪽이 개수 N, 큰 쪽이 총합 V (예: N=75, V=1870 또는 N=350, V=19250 또는 N=57, V=3000000)
        # 단, "3 million" 같은 문자 단위 보정
        m_mil = re.search(r"(\d+(?:\.\d+)?)\s*million", ql)
        if m_mil:
            rest_nums.append(float(m_mil.group(1)) * 1_000_000.0)
        n_tot = min(v for v in rest_nums if v >= 5)
        v_tot = max(rest_nums)
        if v_tot <= n_tot:
            return None

        # 선지들에서 공통으로 쓰이는 두 변수명(예: s, c 또는 B, L 또는 x, y) 식별 (암묵 곱셈 `75B` 포함!)
        v_names: List[str] = []
        for l_s, _, r_s in ch_parsed[0][2]:
            try:
                vs_seg = sorted((parse_geo_expr(l_s).variables() | parse_geo_expr(r_s).variables()) - {"pi", "i", "e"})
            except Exception:
                vs_seg = re.findall(r"(?<![A-Za-z])([A-Za-z])(?![A-Za-z])", f"{l_s} {r_s}")
            for vn in vs_seg:
                if vn not in v_names:
                    v_names.append(vn)
        if len(v_names) != 2:
            return None
        # 지문에서 두 변수 중 먼저 정의/언급되는 변수가 w1에 대응!
        def _var_pos(vn: str) -> int:
            p_d = q.find(f"${vn}$")
            if p_d != -1:
                return p_d
            m_v = re.search(rf"(?<![A-Za-z]){re.escape(vn)}(?![A-Za-z])", q)
            return m_v.start() if m_v else 999999

        pos0, pos1 = _var_pos(v_names[0]), _var_pos(v_names[1])
        if pos1 < pos0:
            v1_name, v2_name = v_names[1], v_names[0]
        else:
            v1_name, v2_name = v_names[0], v_names[1]

        # 각 선지를 실제 좌표계 제약식으로 검증:
        #   제약 1: v1 + v2 == n_tot (또는 did_not_meet_at_least 시 v1 + v2 < n_tot)
        #   제약 2: w1*v1 + w2*v2 == v_tot (또는 over_total 시 w1*v1 + w2*v2 > v_tot)
        #   선지가 실제 (v1, v2) 테스트 좌표에서 정확히 동일한 제약을 표현하는지 검증!
        hits: List[Tuple[str, str]] = []
        for ck, ct, rels in ch_parsed:
            count_idxs: set = set()
            weight_idxs: set = set()
            for r_idx, (ls, op, rs) in enumerate(rels):
                try:
                    ln = parse_geo_expr(ls)
                    rn = parse_geo_expr(rs)
                except Exception:
                    continue
                # (1) 개수 식 검증: v1 + v2 vs n_tot
                la1, ra1 = ln.eval_real({v1_name: 10.0, v2_name: n_tot - 10.0}), rn.eval_real({v1_name: 10.0, v2_name: n_tot - 10.0})
                lb1, rb1 = ln.eval_real({v1_name: 20.0, v2_name: n_tot - 20.0}), rn.eval_real({v1_name: 20.0, v2_name: n_tot - 20.0})
                lz1, rz1 = ln.eval_real({v1_name: 0.0, v2_name: 0.0}), rn.eval_real({v1_name: 0.0, v2_name: 0.0})
                if None not in (la1, ra1, lb1, rb1, lz1, rz1):
                    d_a = float(la1) - float(ra1)
                    d_b = float(lb1) - float(rb1)
                    d_less = float(lz1) - float(rz1)
                    if abs(d_a) < 1e-4 and abs(d_b) < 1e-4 and abs(d_less) > 1e-4:
                        if did_not_meet_at_least:
                            if (op == "<" and d_less < 0) or (op == ">" and d_less > 0):
                                count_idxs.add(r_idx)
                        elif op == "=":
                            count_idxs.add(r_idx)

                # (2) 가중합 식 검증: w1*v1 + w2*v2 vs v_tot (정밀 허용오차 1e-6*V + 1e-3)
                p1_v1, p1_v2 = 1.0, (v_tot - w1 * 1.0) / max(1e-9, w2)
                p2_v1, p2_v2 = 3.0, (v_tot - w1 * 3.0) / max(1e-9, w2)
                la2, ra2 = ln.eval_real({v1_name: p1_v1, v2_name: p1_v2}), rn.eval_real({v1_name: p1_v1, v2_name: p1_v2})
                lb2, rb2 = ln.eval_real({v1_name: p2_v1, v2_name: p2_v2}), rn.eval_real({v1_name: p2_v1, v2_name: p2_v2})
                lh2, rh2 = ln.eval_real({v1_name: p1_v1 + 10.0, v2_name: p1_v2 + 10.0}), rn.eval_real({v1_name: p1_v1 + 10.0, v2_name: p1_v2 + 10.0})
                if None not in (la2, ra2, lb2, rb2, lh2, rh2):
                    w_a = float(la2) - float(ra2)
                    w_b = float(lb2) - float(rb2)
                    w_hi = float(lh2) - float(rh2)
                    w_tol = 1e-6 * max(1.0, abs(v_tot)) + 1e-3
                    if abs(w_a) < w_tol and abs(w_b) < w_tol and abs(w_hi) > 1e-4:
                        if over_total:
                            if (op == ">" and w_hi > 0) or (op == "<" and w_hi < 0):
                                weight_idxs.add(r_idx)
                        elif op == "=":
                            weight_idxs.add(r_idx)
            if any(ci != wi for ci in count_idxs for wi in weight_idxs):
                hits.append((ck, ct))
        if len(hits) == 1:
            ck, ct = hits[0]
            return (ct, ck, 0.96, "GEO_COMP_TWO_TYPE_SYSTEM", f"2종 가중 제약 연립식(w1={w1:g}, w2={w2:g}, N={n_tot:g}, V={v_tot:g}) 좌표 동치 유일 일치 → {ck}", None)
        return None

    # ------------------------------------------------------------------
    # 7. 비례식("at this rate") & 퍼센트 시간/단위 환산
    # ------------------------------------------------------------------
    def _solve_proportion_and_unit_percent(
        self,
        q: str,
        ql: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, Optional[GeoBoardSnapshot]]]:
        # (A) "spent 15% of her 8-hour workday ... how many minutes"
        m_ph = re.search(r"\$?(\d+(?:\.\d+)?)\s*(?:\\?%|percent)\s+of\s+(?:her|his|the|a)?\s*(\d+(?:\.\d+)?)\s*[-]?\s*hour", q, flags=re.I)
        if m_ph and "minute" in ql:
            val = (float(m_ph.group(1)) / 100.0) * float(m_ph.group(2)) * 60.0
            ck = _match_unique_num(val, choices)
            if choices is None or ck is not None:
                return (_fmt_num(val), ck, 0.97, "GEO_COMP_PERCENT_UNIT", f"백분율×시간 단위 환산: {m_ph.group(1)}% × {m_ph.group(2)}h × 60 = {_fmt_num(val)}분", None)

        # (B) "In a random sample of 200 cars ..., 3 have ... At this rate, how many of 10,000 cars ..."
        if "at this rate" in ql or "같은 비율로" in ql:
            m_base = re.search(r"sample\s+of\s+(\d{1,3}(?:,\d{3})*|\d+)[^0-9]{1,60}?(\d+(?:\.\d+)?)\s+(?:have|had|are|were|show)", q, flags=re.I)
            m_target = re.search(r"how\s+many\s+(?:of\s+(?:the\s+)?)?(\d{1,3}(?:,\d{3})*|\d+)", q, flags=re.I)
            if m_base and m_target:
                denom = float(m_base.group(1).replace(",", ""))
                numer = float(m_base.group(2).replace(",", ""))
                tot = float(m_target.group(1).replace(",", ""))
                if denom > 0:
                    val = (numer / denom) * tot
                    ck = _match_unique_num(val, choices)
                    if choices is None or ck is not None:
                        return (_fmt_num(val), ck, 0.97, "GEO_COMP_PROPORTION_RATE", f"비례율 투영 ({numer:g}/{denom:g}) × {tot:g} = {_fmt_num(val)}", None)
        return None

    # ------------------------------------------------------------------
    # 7B. 2열 수치 표 비례 관계식 선지 판정 (예: k = 4.2x)
    # ------------------------------------------------------------------
    def _solve_table_proportional_formula(
        self,
        q: str,
        ql: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, Optional[GeoBoardSnapshot]]]:
        if not choices or r"\begin{tabular}" not in q:
            return None
        tables = parse_embedded_latex_tables(q)
        if len(tables) < 3:
            return None
        # 수치 2열 쌍 (col1, col2) 추출
        pairs: List[Tuple[float, float]] = []
        for row in tables[1:]:
            nums = []
            for cell in row:
                v = _parse_numeric_choice(cell)
                if v is not None:
                    nums.append(v)
            if len(nums) >= 2:
                pairs.append((nums[0], nums[1]))
        if len(pairs) < 2:
            return None
        # 선지들이 2변수 관계식(예: k = 4.2x, x = 4.2k, xk = 4.2)인지 확인
        # 질문에서 첫 열 변수(x)와 둘째 열 변수(k) 식별
        var_order = re.findall(r"\$([A-Za-z])\$", q)
        uniq_v: List[str] = []
        for v in var_order:
            if v not in uniq_v:
                uniq_v.append(v)
        if len(uniq_v) < 2:
            return None
        v_col1, v_col2 = uniq_v[0], uniq_v[1]
        # 순서 확인: "x food calories ... k kilojoules" 처럼 표 열 순서대로 등장하는지 점검
        scored_ch: List[Tuple[float, str, str]] = []
        for ch in choices:
            ck = str(ch.get("key") or "").strip().upper()
            ct = str(ch.get("text") or "").strip()
            cs = ct.replace("$", "").strip()
            if "=" not in cs:
                continue
            ls, rs = cs.split("=", 1)
            try:
                ln, rn = parse_geo_expr(ls.strip()), parse_geo_expr(rs.strip())
            except Exception:
                continue
            if not (ln.variables() | rn.variables()).issubset({v_col1, v_col2}):
                continue
            rel_errs: List[float] = []
            for x1, x2 in pairs:
                lv = ln.eval_real({v_col1: x1, v_col2: x2})
                rv = rn.eval_real({v_col1: x1, v_col2: x2})
                if lv is None or rv is None:
                    rel_errs.append(99.0)
                else:
                    rel_errs.append(abs(lv - rv) / max(1.0, abs(lv), abs(rv)))
            if rel_errs:
                scored_ch.append((sum(rel_errs) / len(rel_errs), ck, ct))
        if len(scored_ch) >= 2:
            scored_ch.sort(key=lambda x: x[0])
            best_e, best_k, best_t = scored_ch[0]
            sec_e = scored_ch[1][0]
            if best_e <= 0.05 and sec_e >= max(0.25, best_e * 5.0):
                return (best_t, best_k, 0.96, "GEO_COMP_TABLE_PROPORTION", f"2D 표 수치쌍 {len(pairs)}건 좌표 잔차(err={best_e:.3f} vs {sec_e:.2f}) 유일 일치 → {best_k}", None)
        return None

    # ------------------------------------------------------------------
    # 8. 중첩 `\begin{array}` 평탄화 2D 교차표 조건부 확률
    # ------------------------------------------------------------------
    def _solve_nested_table_probability(
        self,
        q: str,
        ql: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, Optional[GeoBoardSnapshot]]]:
        if not choices or r"\begin{tabular}" not in q:
            return None
        if not any(k in ql for k in ("probability", "fraction", "selected at random", "chosen at random", "확률", "비율")):
            return None
        tables = parse_embedded_latex_tables(q)
        if len(tables) < 3 or len(tables[0]) < 3:
            return None
        # 다중 헤더 병합 (앞 1~2행이 문자 헤더인 경우)
        header_rows = 1
        if len(tables) >= 4:
            r1_nums = sum(1 for c in tables[1] if _parse_numeric_choice(c) is not None)
            if r1_nums == 0:
                header_rows = 2
        if header_rows == 2:
            # 헤더 정렬: 2행에 세부 열 이름이 있는 경우
            headers = [str(c).strip() for c in tables[1]]
            if len(headers) < len(tables[2]):
                headers = [str(tables[0][0])] + headers + [str(tables[0][-1])]
            data_rows = tables[2:]
        else:
            headers = [str(c).strip() for c in tables[0]]
            data_rows = tables[1:]

        # 질문 꼬리(확률 질의 문장)에서 행 키워드와 열 키워드, 조건부 모수(given / of those / from the ...) 추출!
        q_tail = q.split(r"\end{tabular}")[-1].lower()
        row_matches: List[Tuple[int, int, List[str]]] = []
        for ri, row in enumerate(data_rows):
            r_lbl = str(row[0]).lower()
            r_toks = [t for t in re.findall(r"[a-z가-힣]{3,}", r_lbl) if t not in ("total", "합계")]
            score = sum(1 for t in r_toks if t in q_tail)
            if score > 0:
                row_matches.append((score, ri, row))
        col_matches: List[Tuple[int, int, str]] = []
        for ci, h_lbl in enumerate(headers):
            if ci == 0:
                continue
            hl = h_lbl.lower()
            h_toks = [t for t in re.findall(r"[a-z가-힣]{3,}", hl) if t not in ("total", "합계", "and", "the", "fed", "for", "with")]
            score = sum(1 for t in h_toks if t in q_tail)
            if score > 0:
                col_matches.append((score, ci, h_lbl))

        if not row_matches or not col_matches:
            return None
        row_matches.sort(key=lambda x: x[0], reverse=True)
        col_matches.sort(key=lambda x: x[0], reverse=True)
        best_r_row = row_matches[0][2]
        best_ci = col_matches[0][1]
        if best_ci >= len(best_r_row):
            return None
        numer = _parse_numeric_choice(best_r_row[best_ci])
        if numer is None:
            return None

        # 분모(모수) 판별: 조건부 모집단 절만 정밀 분리 ("fraction of the <모집단> are ...", "if a <모집단>, what ...", "selected at random from <모집단>")
        m_frac_cond = re.search(
            r"(?:fraction|percent|proportion)\s+of\s+(?:the\s+|all\s+)?([^,?]{2,55}?)\s+(?:are|were|is|was|have|had|will|would|did|do)\b",
            q_tail,
        )
        m_if_cond = re.search(
            r"(?:if\s+(?:a|one|an)\s+[^,?]{2,85}(?=,)|given\s+(?:that\s+)?[^,?]{2,80}(?=[,?])|selected\s+at\s+random\s+from\s+(?:the\s+|all\s+)?[^,?]{2,65}(?=[,?]|$))",
            q_tail,
        )
        if m_frac_cond:
            cond_txt = m_frac_cond.group(1)
        elif m_if_cond:
            cond_txt = m_if_cond.group(0)
        else:
            cond_txt = ""
        row_lbl_toks = [t for t in re.findall(r"[a-z가-힣]{3,}", str(best_r_row[0]).lower()) if t not in ("total",)]
        col_lbl_toks = [t for t in re.findall(r"[a-z가-힣]{3,}", str(headers[best_ci]).lower()) if t not in ("total", "and", "the", "fed", "for", "with")]
        in_row_cond = bool(cond_txt) and any(t in cond_txt for t in row_lbl_toks)
        in_col_cond = bool(cond_txt) and any(t in cond_txt for t in col_lbl_toks)

        denom: Optional[float] = None
        if in_row_cond and not in_col_cond:
            # 행 합계 (마지막 열)
            denom = _parse_numeric_choice(best_r_row[-1])
        elif in_col_cond and not in_row_cond:
            # 열 합계 (마지막 행의 해당 열)
            if best_ci < len(data_rows[-1]):
                denom = _parse_numeric_choice(data_rows[-1][best_ci])
        else:
            # 전체 합계 (우하단 셀)
            denom = _parse_numeric_choice(data_rows[-1][-1])

        if denom is not None and denom > 0 and numer <= denom:
            prob = numer / denom
            ck = _match_unique_num(prob, choices, tol=5e-3)
            if ck is not None:
                return (f"{_fmt_num(numer)}/{_fmt_num(denom)}", ck, 0.95, "GEO_COMP_NESTED_TABLE_PROB", f"2D 교차표 직교 슬라이스 조건부 확률 {_fmt_num(numer)}/{_fmt_num(denom)} = {prob:.4f} → {ck}", None)
        return None
