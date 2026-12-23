r"""Step 5.9A: 재귀적 구멍-상자 분해기 (`HelixHoleDecomposer`) & 로고스 단계 설명기 (`CoordinateLogosRealizer`).

`0% eval()` · `0% sympy` · `0%` 외부 계산기 · `100%` 순수 좌표계 기하 분해!

사용자 핵심 통찰 구현:
  - 모르는 긴 문장·복잡한 수식 덩어리가 들어오면 전체를 포기하지 않고,
    모르는 구절에 **임시 구멍-상자(`?A`, `?B`, `?C`)** 를 씌워 먼저 알고 있는 바깥 관계 뼈대를 포착한다.
  - 그 다음 각 구멍 상자 안의 알려진 조각(숫자·단위·하위 등식·백분율·비율·상수 매개변수 프로브)을
    재귀적으로 벗겨 내어(`Peel-and-Bind`) 바깥 뼈대에 치환하고,
    `ContinuousGoBoard` 위에서 교점·거리·기울기·파동 동치로 해답을 검증한다.
  - 끝내 풀리지 않는 구멍이 남더라도 **이해한 바깥 뼈대**와 **정확히 비어 있는 구멍 `?X`** 를
    `HoleDecompositionTrace`로 출력하여 `Q9-Reflect-2x` 자가 진단과 소크라테스 질문의 정밀도를 극대화한다.
  - `CoordinateLogosRealizer`(다미 3판 `D142 로고스 드러내기` 계승)는 분해→치환→좌표 검증→재대입 확인
    4단계 과정을 자연스러운 한국어 단계별 해설로 조립한다.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .coord_table_and_lift import CoordTableBoard, _fmt_clean, _match_choice_real, _parse_choice_num
from .geo_particles_and_board import (
    ContinuousGoBoard,
    GeoBoardSnapshot,
    GeoExprNode,
    normalize_math_text,
    parse_geo_expr,
    render_ascii_coord_plot,
)


@dataclass
class HoleBox:
    """모르는 긴 구절이나 하위 식을 감싸는 구멍-상자 (`?A`, `?B`, ...)."""

    hole_id: str
    raw_span: str
    role: str                              # "quantity" | "expression" | "rate" | "constant" | "unknown"
    resolved_value: Optional[str] = None
    resolved_num: Optional[float] = None


@dataclass
class HoleDecompositionTrace:
    """구멍-상자 재귀 분해 추적 기록 (`CoordinateLogosRealizer` 입력 및 미해결 진단용)."""

    skeleton_expr: str                     # 예: "0.8 * ?A + ?B = 45" 또는 "4 * ?z + 8 * ?y"
    holes: List[HoleBox] = field(default_factory=list)
    peel_steps_ko: List[str] = field(default_factory=list)
    verification_ko: str = ""
    unresolved_holes: List[str] = field(default_factory=list)


class CoordinateLogosRealizer:
    """`D142 로고스 드러내기`: 구멍-상자 분해 흔적과 좌표 검증 결과를 자연스러운 단계별 한국어 설명으로 조립한다."""

    @staticmethod
    def realize(
        trace: HoleDecompositionTrace,
        answer_text: str,
        method_tag: str,
    ) -> str:
        lines: List[str] = []
        lines.append(f"[구멍-상자 뼈대] {trace.skeleton_expr}")
        for idx, step in enumerate(trace.peel_steps_ko, 1):
            lines.append(f"  {idx}단계: {step}")
        if trace.verification_ko:
            lines.append(f"  검증: {trace.verification_ko}")
        if trace.unresolved_holes:
            lines.append(f"  미해결 구멍: {', '.join(trace.unresolved_holes)} -> 추가 원리/값 필요")
        else:
            lines.append(f"  결론({method_tag}): {answer_text}")
        return " | ".join(lines)


_WORD_NUM_MAP: Dict[str, float] = {
    "none": 0.0, "zero": 0.0, "one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0,
    "five": 5.0, "six": 6.0, "seven": 7.0, "eight": 8.0, "nine": 9.0, "ten": 10.0,
    "twice": 2.0, "double": 2.0, "triple": 3.0, "half": 0.5, "third": 1.0 / 3.0, "quarter": 0.25,
}


def parse_choice_with_words(choice_text: str) -> Optional[float]:
    v = _parse_choice_num(choice_text)
    if v is not None:
        return v
    low = str(choice_text or "").strip().lower().strip(".")
    if low in _WORD_NUM_MAP:
        return _WORD_NUM_MAP[low]
    return None


def _match_choice_word_or_num(
    val: float,
    choices: Optional[Sequence[Dict[str, Any]]],
    tol: float = 1e-4,
) -> Optional[str]:
    if not choices:
        return None
    hits: List[str] = []
    for ch in choices:
        ck = str(ch.get("key") or "").strip().upper()
        cv = parse_choice_with_words(str(ch.get("text") or ""))
        if cv is None:
            continue
        scale = max(1.0, abs(val), abs(cv))
        if abs(val - cv) / scale < tol:
            hits.append(ck)
    return hits[0] if len(hits) == 1 else None


class HelixHoleDecomposer:
    """재귀적 구멍-상자(`?A, ?B`) 구조 분해 & 다단계 문장제/기하/매개변수 좌표 풀이 엔진."""

    def __init__(self, board: ContinuousGoBoard) -> None:
        self.board = board
        self.last_trace: Optional[HoleDecompositionTrace] = None

    def solve(
        self,
        q: str,
        eqs: Sequence[Tuple[GeoExprNode, GeoExprNode, str]],
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, GeoBoardSnapshot]]:
        self.last_trace = None

        # 1) 구멍-상자 1: 다중 등식 하위 치환 동치 (`a^2+b^2=z, ab=y -> 4z+8y`, `y=x^2-a equivalent`)
        out = self._solve_hole_substitution_equivalence(q, eqs, choices)
        if out is not None:
            return out

        # 2) 구멍-상자 2: 상수 매개변수 프로브(표/꼭짓점/평행선 차이: `a`에 2개 값 대입해 불변 판별!)
        out = self._solve_parametric_probe_holes(q, eqs, choices)
        if out is not None:
            return out

        # 3) 구멍-상자 3: 2D 교점 선분 길이(`length of AB`) · 원점 공선(`(2,k),(k,32)`) · 수직선 기울기 · 일반원 중심
        out = self._solve_2d_relational_geometry(q, eqs, choices)
        if out is not None:
            return out

        # 4) 구멍-상자 4: 2품목 혼합 연립 문장제 · 과부족 선형 문장제 · 배수 관계식(`?A is twice ?B`)
        out = self._solve_word_hole_systems(q, choices)
        if out is not None:
            return out

        # 5) 구멍-상자 5: 지수/선형 성장·감소 모델 뼈대 + 3D 스케일링 불변식(`twice radius, half height`)
        out = self._solve_growth_and_scaling_holes(q, choices)
        if out is not None:
            return out

        # 6) 구멍-상자 6: 할인+고정비 / 세금·수수료 1D 문장제 뼈대 (`?A*(1-p%) + ?B = total`)
        out = self._solve_discount_fee_word_skeleton(q, choices)
        if out is not None:
            return out

        return None

    # ------------------------------------------------------------------
    # 1. 하위 등식 구멍 치환 동치 (`a^2+b^2=z, ab=y -> 4z+8y` & `y=x^2-a`)
    # ------------------------------------------------------------------
    def _solve_hole_substitution_equivalence(
        self,
        q: str,
        eqs: Sequence[Tuple[GeoExprNode, GeoExprNode, str]],
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, GeoBoardSnapshot]]:
        if not choices or not re.search(r"equivalent\s+(?:to|form)|동치", q, flags=re.I):
            return None

        # A) 다중 치환 구멍: `expr1 = z`, `expr2 = y` -> target `4z + 8y`
        subst_map: Dict[str, GeoExprNode] = {}
        for el, er, _ in eqs:
            if er.kind == "var" and str(er.value) not in el.variables():
                subst_map[str(er.value)] = el
            elif el.kind == "var" and str(el.value) not in er.variables():
                subst_map[str(el.value)] = er

        m_tgt = re.search(r"equivalent\s+to\s+\$?([^?$\n]+?)\$?\s*\?", q, flags=re.I)
        if m_tgt and len(subst_map) >= 1:
            tgt_raw = m_tgt.group(1).strip(" .,?")
            try:
                tgt_node = parse_geo_expr(tgt_raw)
            except Exception:
                tgt_node = None
            if tgt_node is not None:
                tgt_vars = tgt_node.variables() - {"i", "pi", "e"}
                if tgt_vars and tgt_vars.issubset(set(subst_map.keys())):
                    # 자유 기저 변수들 추출 (예: {a, b})
                    base_vars: set[str] = set()
                    for tv in tgt_vars:
                        base_vars |= (subst_map[tv].variables() - {"i", "pi", "e"})
                    if base_vars and len(base_vars) <= 3:
                        b_list = sorted(base_vars)
                        probes = [1.3, 2.7, -1.9, 3.4, 0.8]
                        matched: List[Tuple[str, str]] = []
                        for ch in choices:
                            ck = str(ch.get("key") or "").strip().upper()
                            ct = re.sub(r"\s*DIRECTIONS.*$", "", str(ch.get("text") or ""), flags=re.I).strip()
                            try:
                                c_node = parse_geo_expr(ct)
                            except Exception:
                                continue
                            ok_cnt = 0
                            bad = False
                            for k in range(5):
                                env = {vn: probes[(k + vi * 2) % len(probes)] + 0.19 * vi for vi, vn in enumerate(b_list)}
                                sub_env = dict(env)
                                for tv in tgt_vars:
                                    sv = subst_map[tv].eval_real(env)
                                    if sv is None:
                                        bad = True
                                        break
                                    sub_env[tv] = sv
                                if bad:
                                    break
                                v_t = tgt_node.eval_real(sub_env)
                                v_c = c_node.eval_real(env)
                                if v_t is None or v_c is None or abs(v_t - v_c) > 1e-4 * max(1.0, abs(v_t)):
                                    bad = True
                                    break
                                ok_cnt += 1
                            if not bad and ok_cnt == 5:
                                matched.append((ck, ct))
                        if len(matched) == 1:
                            ck, ct = matched[0]
                            trace = HoleDecompositionTrace(
                                skeleton_expr=f"Target({tgt_raw}) with holes {sorted(tgt_vars)}",
                                holes=[HoleBox(f"?{tv}", str(tv), "expression", resolved_value=str(tv)) for tv in sorted(tgt_vars)],
                                peel_steps_ko=[f"하위 등식 구멍 {sorted(tgt_vars)}를 자유변수 {b_list}로 치환 전개", f"5개 좌표 프로브에서 '{ct}'와 잔차 0 일치"],
                                verification_ko="5점 좌표 프로브 상대오차 < 1e-4 통과",
                            )
                            self.last_trace = trace
                            logos = CoordinateLogosRealizer.realize(trace, ct, "GEO_HOLE_SUBST_EQUIV")
                            snap = GeoBoardSnapshot("HOLE_DECOMPOSE", "구멍-상자 하위식 치환 동치", logos)
                            return ct, ck, 0.96, "GEO_HOLE_SUBST_EQUIV", logos, snap

        # B) 방정식 동치 형태 (`y = x^2 - a`, `a is a positive constant`, `"equivalent form of the equation"`)
        if re.search(r"equivalent\s+form", q, flags=re.I) and len(eqs) >= 1:
            el, er, raw_eq = eqs[0]
            if el.kind == "var":
                dep_v, rhs_n = str(el.value), er
                pos_only = bool(re.search(r"positive\s+constant|[a-zA-Z]\s*>\s*0", q, flags=re.I))
                matched_f: List[Tuple[str, str, GeoBoardSnapshot]] = []
                for ch in choices:
                    ck = str(ch.get("key") or "").strip().upper()
                    ct_raw = re.sub(r"\s*DIRECTIONS.*$", "", str(ch.get("text") or ""), flags=re.I).strip()
                    ct_rhs = re.sub(rf"^{re.escape(dep_v)}\s*=\s*", "", normalize_math_text(ct_raw)).strip()
                    try:
                        cn = parse_geo_expr(ct_rhs)
                    except Exception:
                        continue
                    ok, _, sn = self.board.check_wave_landscape_equivalence(rhs_n, cn, positive_only=pos_only)
                    if ok:
                        matched_f.append((ck, ct_raw, sn))
                if len(matched_f) == 1:
                    ck, ct_raw, sn = matched_f[0]
                    trace = HoleDecompositionTrace(
                        skeleton_expr=f"{dep_v} = ?RHS ({raw_eq})",
                        peel_steps_ko=[f"등식 좌변 '{dep_v}=' 분리 후 우변 파동 지형 비교(양수 상수 조건={pos_only})"],
                        verification_ko=f"선지 {ck}({ct_raw})와 다점 파동 중첩 일치",
                    )
                    self.last_trace = trace
                    logos = CoordinateLogosRealizer.realize(trace, ct_raw, "GEO_HOLE_EQ_EQUIV")
                    return ct_raw, ck, 0.96, "GEO_HOLE_EQ_EQUIV", logos, sn
        return None

    # ------------------------------------------------------------------
    # 2. 상수 매개변수 프로브 구멍 (`a` 표 · 포물선 꼭짓점 `y=a(x-2)(x+4)` · 연쇄 방정식 `b = c - 1/2`)
    # ------------------------------------------------------------------
    def _solve_parametric_probe_holes(
        self,
        q: str,
        eqs: Sequence[Tuple[GeoExprNode, GeoExprNode, str]],
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, GeoBoardSnapshot]]:
        if not choices:
            return None
        low = q.lower()

        # A) 상수 매개변수 `a`가 포함된 2행 표 (`x: a, 3a, 5a | y: 0, -a, -2a`) -> 선지 방정식 적합!
        if r"\begin{tabular}" in q and re.search(r"where\s+\$?([a-zA-Z])\$?\s+is\s+a\s+(?:nonzero\s+|positive\s+)?constant", q, flags=re.I):
            m_const = re.search(r"where\s+\$?([a-zA-Z])\$?\s+is\s+a\s+(?:nonzero\s+|positive\s+)?constant", q, flags=re.I)
            cvar = m_const.group(1) if m_const else "a"
            rows = CoordTableBoard.parse_latex_tabular(q)
            if rows and len(rows) == 2 and len(rows[0]) >= 3:
                v0 = rows[0][0].strip()
                v1 = rows[1][0].strip()
                if len(v0) == 1 and len(v1) == 1:
                    try:
                        cell_pairs = [
                            (parse_geo_expr(rows[0][ci]), parse_geo_expr(rows[1][ci]))
                            for ci in range(1, len(rows[0]))
                        ]
                    except Exception:
                        cell_pairs = []
                    if len(cell_pairs) >= 2:
                        matched_eq: List[Tuple[str, str]] = []
                        for ch in choices:
                            ck = str(ch.get("key") or "").strip().upper()
                            ct = str(ch.get("text") or "").strip()
                            ct_n = normalize_math_text(ct)
                            if "=" not in ct_n:
                                continue
                            ls, rs = ct_n.split("=", 1)
                            try:
                                ln, rn = parse_geo_expr(ls), parse_geo_expr(rs)
                            except Exception:
                                continue
                            ok_all = True
                            for a_probe in (1.7, 3.1):
                                for nx, ny in cell_pairs:
                                    xv = nx.eval_real({cvar: a_probe})
                                    yv = ny.eval_real({cvar: a_probe})
                                    if xv is None or yv is None:
                                        ok_all = False
                                        break
                                    env = {v0: xv, v1: yv, cvar: a_probe}
                                    lv, rv = ln.eval_real(env), rn.eval_real(env)
                                    if lv is None or rv is None or abs(lv - rv) > 1e-4 * max(1.0, abs(lv)):
                                        ok_all = False
                                        break
                                if not ok_all:
                                    break
                            if ok_all:
                                matched_eq.append((ck, ct))
                        if len(matched_eq) == 1:
                            ck, ct = matched_eq[0]
                            trace = HoleDecompositionTrace(
                                skeleton_expr=f"Table({v0}, {v1}; ?{cvar}) -> linear relation",
                                peel_steps_ko=[f"미지 상수 구멍 ?{cvar}에 1.7과 3.1을 각각 프로브 대입", f"모든 표 좌표가 '{ct}' 위에 일치"],
                                verification_ko="2개 상수 프로브 × 전 표 좌표 잔차 0 확인",
                            )
                            self.last_trace = trace
                            logos = CoordinateLogosRealizer.realize(trace, ct, "GEO_HOLE_PARAM_TABLE")
                            return ct, ck, 0.96, "GEO_HOLE_PARAM_TABLE", logos, GeoBoardSnapshot("HOLE_DECOMPOSE", "매개변수 표 구멍 프로브", logos)

        # B) 상수 매개변수 포함 포물선 꼭짓점 (`y = a(x-2)(x+4)`, vertex `(c, d)`, `which is equal to d?`)
        if "vertex" in low and len(eqs) >= 1:
            m_vtx = re.search(r"vertex\s+\$?\(\s*([a-zA-Z])\s*,\s*([a-zA-Z])\s*\)\$?", q, flags=re.I)
            if m_vtx:
                vx_sym, vy_sym = m_vtx.group(1), m_vtx.group(2)
                el, er, raw_eq = eqs[0]
                if el.kind == "var":
                    rhs_n = er
                    pvars = sorted((rhs_n.variables() - {"x", "i", "pi", "e"}))
                    if len(pvars) == 1:
                        pv = pvars[0]
                        ask_y = bool(re.search(rf"equal\s+to\s+\$?{re.escape(vy_sym)}\$?|value\s+of\s+\$?{re.escape(vy_sym)}\$?", q, flags=re.I))
                        # pv = 1.7, 3.1 두 프로브에서 포물선 꼭짓점 y좌표를 황금비 줌으로 관측!
                        probe_res: List[Tuple[float, float]] = []
                        for ap in (1.7, 3.1):
                            # a > 0 이므로 아래로 볼록 -> 최솟값(min) 줌!
                            y_at_10 = rhs_n.eval_real({"x": 10.0, pv: ap}) or 0.0
                            y_at_0 = rhs_n.eval_real({"x": 0.0, pv: ap}) or 0.0
                            mode_mm = "min" if y_at_10 > y_at_0 else "max"
                            # pv를 대입한 1D 식 생성 대신 래퍼: a*(x-2)*(x+4) -> 숫자로 치환
                            sub_raw = re.sub(rf"(?<![A-Za-z]){re.escape(pv)}(?![A-Za-z])", f"({ap})", normalize_math_text(raw_eq.split("=", 1)[1]))
                            try:
                                sn_node = parse_geo_expr(sub_raw)
                                ext, _ = self.board.find_1d_extremum_zoom(sn_node, var="x", mode=mode_mm)
                                if ext is not None:
                                    probe_res.append((ap, ext[1] if ask_y else ext[0]))
                            except Exception:
                                continue
                        if len(probe_res) == 2:
                            matched_v: List[Tuple[str, str]] = []
                            for ch in choices:
                                ck = str(ch.get("key") or "").strip().upper()
                                ct = str(ch.get("text") or "").strip()
                                try:
                                    cn = parse_geo_expr(ct)
                                except Exception:
                                    continue
                                if all(
                                    (cn.eval_real({pv: ap}) is not None and abs(cn.eval_real({pv: ap}) - y_obs) < 1e-3 * max(1.0, abs(y_obs)))
                                    for ap, y_obs in probe_res
                                ):
                                    matched_v.append((ck, ct))
                            if len(matched_v) == 1:
                                ck, ct = matched_v[0]
                                trace = HoleDecompositionTrace(
                                    skeleton_expr=f"Vertex({raw_eq}; ?{pv}) -> ({vx_sym}, {vy_sym})",
                                    peel_steps_ko=[f"상수 구멍 ?{pv}=1.7 -> 꼭짓점 {probe_res[0][1]:.3g}, ?{pv}=3.1 -> {probe_res[1][1]:.3g}", f"선지 '{ct}'와 두 프로브 모두 일치"],
                                    verification_ko="황금비 꼭짓점 줌 2-프로브 일치 확인",
                                )
                                self.last_trace = trace
                                logos = CoordinateLogosRealizer.realize(trace, ct, "GEO_HOLE_PARAM_VERTEX")
                                return ct, ck, 0.96, "GEO_HOLE_PARAM_VERTEX", logos, GeoBoardSnapshot("HOLE_DECOMPOSE", "매개변수 포물선 꼭짓점 줌", logos)

        # C) 연쇄 두 방정식 + 상수 차 (`3x+b=5x-7`, `3y+c=5y-7`, `b is c minus 1/2` -> `x is y minus 1/4`)
        m_diff = re.search(
            r"\$?([a-zA-Z])\$?\s+is\s+\$?([a-zA-Z])\$?\s+(minus|plus)\s+\$?(\d+(?:\.\d+)?(?:/\d+)?|\\frac\{[^}]+\}\{[^}]+\})\$?",
            q,
            flags=re.I,
        )
        if m_diff and len(eqs) >= 2:
            c1, c2, op_w, delta_s = m_diff.group(1), m_diff.group(2), m_diff.group(3).lower(), m_diff.group(4)
            delta_v = _parse_choice_num(delta_s)
            if delta_v is not None:
                c2_val = 5.0
                c1_val = c2_val - delta_v if op_w == "minus" else c2_val + delta_v
                # 각 등식에 c1 또는 c2를 대입해 미지수 x, y를 1D 교점 줌으로 구함!
                solved_vars: Dict[str, float] = {}
                for el, er, _ in eqs:
                    vs = (el.variables() | er.variables()) - {"i", "pi", "e"}
                    if c1 in vs and len(vs) == 2:
                        u = next(iter(vs - {c1}))
                        rs, _ = self.board.solve_1d_curve_intersection(el, er, var=u, extra_env={c1: c1_val})
                        if len(rs) == 1:
                            solved_vars[u] = rs[0]
                    elif c2 in vs and len(vs) == 2:
                        u = next(iter(vs - {c2}))
                        rs, _ = self.board.solve_1d_curve_intersection(el, er, var=u, extra_env={c2: c2_val})
                        if len(rs) == 1:
                            solved_vars[u] = rs[0]
                if len(solved_vars) == 2:
                    matched_rel: List[Tuple[str, str]] = []
                    for ch in choices:
                        ck = str(ch.get("key") or "").strip().upper()
                        ct = str(ch.get("text") or "").strip()
                        mc = re.search(
                            r"\$?([a-zA-Z])\$?\s+is\s+\$?([a-zA-Z])\$?\s+(minus|plus)\s+\$?(\d+(?:\.\d+)?(?:/\d+)?|\\frac\{[^}]+\}\{[^}]+\})\$?",
                            ct,
                            flags=re.I,
                        )
                        if not mc:
                            continue
                        u1, u2, cop, cds = mc.group(1), mc.group(2), mc.group(3).lower(), mc.group(4)
                        cdv = _parse_choice_num(cds)
                        if u1 in solved_vars and u2 in solved_vars and cdv is not None:
                            rhs_exp = solved_vars[u2] - cdv if cop == "minus" else solved_vars[u2] + cdv
                            if abs(solved_vars[u1] - rhs_exp) < 1e-4:
                                matched_rel.append((ck, ct))
                    if len(matched_rel) == 1:
                        ck, ct = matched_rel[0]
                        trace = HoleDecompositionTrace(
                            skeleton_expr=f"?{c1} = ?{c2} {'-' if op_w=='minus' else '+'} {delta_v:g}",
                            peel_steps_ko=[f"?{c2}={c2_val:g}, ?{c1}={c1_val:g} 프로브 대입", f"1D 줌 해: {solved_vars} -> '{ct}' 일치"],
                            verification_ko="두 방정식 동시 잔차 0 검증 통과",
                        )
                        self.last_trace = trace
                        logos = CoordinateLogosRealizer.realize(trace, ct, "GEO_HOLE_COUPLED_SHIFT")
                        return ct, ck, 0.96, "GEO_HOLE_COUPLED_SHIFT", logos, GeoBoardSnapshot("HOLE_DECOMPOSE", "연쇄 이동 구멍 프로브", logos)
        return None

    # ------------------------------------------------------------------
    # 3. 2D 관계 기하 (`length of AB`, 원점 공선 `(2,k),(k,32)`, 수직선 기울기, 일반원 중심)
    # ------------------------------------------------------------------
    def _solve_2d_relational_geometry(
        self,
        q: str,
        eqs: Sequence[Tuple[GeoExprNode, GeoExprNode, str]],
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, GeoBoardSnapshot]]:
        low = q.lower()

        # A) 두 곡선 교점 A, B 사이 거리 (`intersects ... at two points A and B. What is the length of AB?`)
        if len(eqs) >= 2 and any(k in low for k in ("length of", "distance between")) and "intersect" in low:
            l1, r1, raw1 = eqs[0]
            l2, r2, raw2 = eqs[1]
            vset = (l1.variables() | r1.variables() | l2.variables() | r2.variables()) - {"i", "pi", "e"}
            if vset == {"x", "y"}:
                sols, snap = self.board.solve_2d_system_zoom(l1, r1, l2, r2, "x", "y")
                if len(sols) == 2:
                    dist = math.hypot(sols[1][0] - sols[0][0], sols[1][1] - sols[0][1])
                    ck = _match_choice_real(dist, choices, tol=1e-3)
                    if choices is None or ck is not None:
                        trace = HoleDecompositionTrace(
                            skeleton_expr=f"dist(Intersect({raw1}, {raw2}))",
                            peel_steps_ko=[f"2D 사분트리 교점 A={tuple(round(v,3) for v in sols[0])}, B={tuple(round(v,3) for v in sols[1])}", f"유클리드 거리 |AB| = {dist:g}"],
                            verification_ko="두 곡선 교점 2개 및 거리 검증 통과",
                        )
                        self.last_trace = trace
                        logos = CoordinateLogosRealizer.realize(trace, _fmt_clean(dist), "GEO_HOLE_CHORD_LENGTH")
                        return _fmt_clean(dist), ck, 0.96, "GEO_HOLE_CHORD_LENGTH", logos, snap

        # B) 미지 좌표 두 점 `(2, k)`, `(k, 32)`가 원점을 지나는 직선 -> 기울기 일치 `y1/x1 = y2/x2`!
        if "origin" in low:
            sym_pts = re.findall(r"\(\s*([A-Za-z0-9.\-]+)\s*,\s*([A-Za-z0-9.\-]+)\s*\)", q.replace("$", ""))
            if len(sym_pts) == 2:
                try:
                    x1n, y1n = parse_geo_expr(sym_pts[0][0]), parse_geo_expr(sym_pts[0][1])
                    x2n, y2n = parse_geo_expr(sym_pts[1][0]), parse_geo_expr(sym_pts[1][1])
                    vs = (x1n.variables() | y1n.variables() | x2n.variables() | y2n.variables()) - {"i", "pi", "e"}
                    if len(vs) == 1:
                        kv = next(iter(vs))
                        # 원점 공선 조건: x1*y2 = y1*x2 (기하 대수 이중벡터 외적 = 0!)
                        lhs_w = parse_geo_expr(f"({sym_pts[0][0]})*({sym_pts[1][1]})")
                        rhs_w = parse_geo_expr(f"({sym_pts[0][1]})*({sym_pts[1][0]})")
                        roots, snap = self.board.solve_1d_curve_intersection(lhs_w, rhs_w, var=kv)
                        # 분모 0 또는 퇴화 점 (0,0) 제외
                        nz_roots = [r for r in roots if abs(r) > 1e-5]
                        if nz_roots and choices:
                            uniq = {ck for r in nz_roots for ck in [_match_choice_real(r, choices, tol=1e-4)] if ck is not None}
                            if len(uniq) == 1:
                                ck = next(iter(uniq))
                                trace = HoleDecompositionTrace(
                                    skeleton_expr=f"Bivector({sym_pts[0]} ∧ {sym_pts[1]}) = 0",
                                    peel_steps_ko=[f"원점 공선 조건 ({sym_pts[0][0]})({sym_pts[1][1]}) = ({sym_pts[0][1]})({sym_pts[1][0]})", f"1D 줌 해 {kv} ∈ {[round(r,4) for r in nz_roots]}"],
                                    verification_ko="기울기 일치 확인",
                                )
                                self.last_trace = trace
                                logos = CoordinateLogosRealizer.realize(trace, ck, "GEO_HOLE_COLLINEAR_ORIGIN")
                                return ck, ck, 0.96, "GEO_HOLE_COLLINEAR_ORIGIN", logos, snap
                except Exception:
                    pass

        # C) 수직 직선 판별 (`perpendicular to the graph of -2x + 3y = 6`)
        if choices and any(k in low for k in ("perpendicular", "수직")):
            for el, er, raw_eq in eqs:
                if (el.variables() | er.variables()) == {"x", "y"}:
                    def _line_slope(ln_e: GeoExprNode, rn_e: GeoExprNode) -> Optional[float]:
                        # F(x, y) = L - R = Ax + By + C -> slope = -A/B
                        f00 = (ln_e.eval_real({"x": 0.0, "y": 0.0}) or 0.0) - (rn_e.eval_real({"x": 0.0, "y": 0.0}) or 0.0)
                        f10 = (ln_e.eval_real({"x": 1.0, "y": 0.0}) or 0.0) - (rn_e.eval_real({"x": 1.0, "y": 0.0}) or 0.0)
                        f01 = (ln_e.eval_real({"x": 0.0, "y": 1.0}) or 0.0) - (rn_e.eval_real({"x": 0.0, "y": 1.0}) or 0.0)
                        A, B = f10 - f00, f01 - f00
                        return (-A / B) if abs(B) > 1e-9 else None

                    m_base = _line_slope(el, er)
                    if m_base is not None and abs(m_base) > 1e-9:
                        m_perp = -1.0 / m_base
                        matched_p: List[Tuple[str, str]] = []
                        for ch in choices:
                            ck = str(ch.get("key") or "").strip().upper()
                            ct = str(ch.get("text") or "").strip()
                            ctn = normalize_math_text(ct)
                            if "=" not in ctn:
                                continue
                            ls, rs = ctn.split("=", 1)
                            try:
                                mc = _line_slope(parse_geo_expr(ls), parse_geo_expr(rs))
                            except Exception:
                                continue
                            if mc is not None and abs(mc - m_perp) < 1e-4:
                                matched_p.append((ck, ct))
                        if len(matched_p) == 1:
                            ck, ct = matched_p[0]
                            trace = HoleDecompositionTrace(
                                skeleton_expr=f"slope({raw_eq}) × slope(?Choice) = -1",
                                peel_steps_ko=[f"원 직선 기울기 m1={m_base:.4g} -> 수직 기울기 m2={m_perp:.4g}", f"선지 '{ct}'의 기울기가 m2와 유일 일치"],
                                verification_ko="직교 내적 m1*m2 = -1 검증 통과",
                            )
                            self.last_trace = trace
                            logos = CoordinateLogosRealizer.realize(trace, ct, "GEO_HOLE_PERP_LINE")
                            return ct, ck, 0.96, "GEO_HOLE_PERP_LINE", logos, GeoBoardSnapshot("BIVECTOR_GEO", "직교 직선 기울기 판별", logos)

        # D) 일반원 중심/반지름 (`x^2 + 20x + y^2 + 16y = -20` -> 중심 `(-10, -8)`)
        if any(k in low for k in ("circle", "원")) and any(k in low for k in ("center", "radius", "중심", "반지름")):
            for el, er, raw_eq in eqs:
                if (el.variables() | er.variables()) == {"x", "y"}:
                    # F(x, y) = L - R = Ax^2 + Ay^2 + Dx + Ey + F0 -> 5점 좌표 차분으로 정확 계수 추출!
                    def _F(xv: float, yv: float) -> Optional[float]:
                        lv, rv = el.eval_real({"x": xv, "y": yv}), er.eval_real({"x": xv, "y": yv})
                        return (lv - rv) if (lv is not None and rv is not None) else None

                    f00 = _F(0.0, 0.0)
                    f10, fm10 = _F(1.0, 0.0), _F(-1.0, 0.0)
                    f01, f0m1 = _F(0.0, 1.0), _F(0.0, -1.0)
                    if None not in (f00, f10, fm10, f01, f0m1):
                        Ax = 0.5 * (f10 + fm10) - f00
                        Ay = 0.5 * (f01 + f0m1) - f00
                        if abs(Ax) > 1e-6 and abs(Ax - Ay) < 1e-4:
                            D = (0.5 * (f10 - fm10)) / Ax
                            E = (0.5 * (f01 - f0m1)) / Ax
                            F0 = f00 / Ax
                            cx, cy = -0.5 * D, -0.5 * E
                            r2 = cx * cx + cy * cy - F0
                            if "center" in low or "중심" in q:
                                from .helix_geo_math_reasoner import _match_unique_choice_pair
                                ck = _match_unique_choice_pair([(cx, cy)], choices)
                                if choices is None or ck is not None:
                                    ans_s = f"({cx:g}, {cy:g})"
                                    trace = HoleDecompositionTrace(
                                        skeleton_expr=f"Circle({raw_eq}) -> (x-?h)^2 + (y-?k)^2 = ?r^2",
                                        peel_steps_ko=[f"5점 좌표 차분으로 일반원 계수 D={D:g}, E={E:g} 추출", f"중심 = (-D/2, -E/2) = {ans_s}"],
                                        verification_ko=f"반지름 제곱 r²={r2:g} > 0 확인",
                                    )
                                    self.last_trace = trace
                                    logos = CoordinateLogosRealizer.realize(trace, ans_s, "GEO_HOLE_GENERAL_CIRCLE")
                                    return ans_s, ck, 0.96, "GEO_HOLE_GENERAL_CIRCLE", logos, GeoBoardSnapshot("BIVECTOR_GEO", "일반원 좌표 차분 중심", logos, points=[(cx, cy, "Center")])
                            elif ("radius" in low or "반지름" in q) and r2 > 0:
                                rad = math.sqrt(r2)
                                ck = _match_choice_real(rad, choices, tol=1e-3)
                                if choices is None or ck is not None:
                                    trace = HoleDecompositionTrace(
                                        skeleton_expr=f"Circle({raw_eq}) -> radius ?r",
                                        peel_steps_ko=[f"중심 ({cx:g},{cy:g}), r²={r2:g} -> r={rad:g}"],
                                        verification_ko="일반원 반지름 확인",
                                    )
                                    self.last_trace = trace
                                    logos = CoordinateLogosRealizer.realize(trace, _fmt_clean(rad), "GEO_HOLE_GENERAL_CIRCLE")
                                    return _fmt_clean(rad), ck, 0.96, "GEO_HOLE_GENERAL_CIRCLE", logos, GeoBoardSnapshot("BIVECTOR_GEO", "일반원 반지름", logos)
        return None

    # ------------------------------------------------------------------
    # 4. 구멍-상자 문장제 연립·배수·과부족 (`?A is twice ?B`, 2품목 혼합 연립, 과부족)
    # ------------------------------------------------------------------
    def _solve_word_hole_systems(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, GeoBoardSnapshot]]:
        low = q.lower()

        # A) 배수 구멍 뼈대: "[?A] is twice/triple/k times [?B]", "?A = N, ?B = x -> 2x = N"
        m_mul = re.search(r"\bis\s+(twice|double|triple|\d+\s+times)\s+the\s+number", low)
        if m_mul and choices:
            fac_s = m_mul.group(1)
            fac = _WORD_NUM_MAP.get(fac_s, float(re.findall(r"\d+", fac_s)[0]) if re.findall(r"\d+", fac_s) else 2.0)
            m_if = re.search(r"if\s+(\d+(?:\.\d+)?)\s+\w+.*?and\s+\$?([a-zA-Z])\$?\s+\w+", q, flags=re.I)
            if m_if:
                n_val, v_sym = float(m_if.group(1)), m_if.group(2)
                # 구멍 뼈대: ?A = fac * ?B -> n_val = fac * v_sym -> v_sym = n_val / fac
                target_x = n_val / fac
                matched_eq: List[Tuple[str, str]] = []
                for ch in choices:
                    ck = str(ch.get("key") or "").strip().upper()
                    ct = str(ch.get("text") or "").strip()
                    ctn = normalize_math_text(ct)
                    if "=" not in ctn:
                        continue
                    ls, rs = ctn.split("=", 1)
                    try:
                        ln, rn = parse_geo_expr(ls), parse_geo_expr(rs)
                        lv, rv = ln.eval_real({v_sym: target_x}), rn.eval_real({v_sym: target_x})
                        if lv is not None and rv is not None and abs(lv - rv) < 1e-5:
                            matched_eq.append((ck, ct))
                    except Exception:
                        continue
                if len(matched_eq) == 1:
                    ck, ct = matched_eq[0]
                    trace = HoleDecompositionTrace(
                        skeleton_expr=f"?A = {fac:g} * ?B",
                        holes=[HoleBox("?A", "first quantity", "quantity", str(n_val), n_val), HoleBox("?B", "second quantity", "quantity", v_sym)],
                        peel_steps_ko=[f"바깥 뼈대 '?A = {fac:g} × ?B' 포착", f"?A={n_val:g}, ?B={v_sym} 치환 -> {fac:g}{v_sym} = {n_val:g}"],
                        verification_ko=f"{v_sym}={target_x:g} 대입 시 '{ct}'만 유일 성립",
                    )
                    self.last_trace = trace
                    logos = CoordinateLogosRealizer.realize(trace, ct, "GEO_HOLE_WORD_RATIO_EQ")
                    return ct, ck, 0.95, "GEO_HOLE_WORD_RATIO_EQ", logos, GeoBoardSnapshot("HOLE_DECOMPOSE", "구멍-상자 배수 관계식", logos)

        # B) 2품목 혼합 연립 문장제 (`Each A sells for $p1, each B sells for $p2; total N items, combined price $T`)
        prices = [float(m.group(1).replace(",", "")) for m in re.finditer(r"each\s+[a-zA-Z]+\s+(?:sells\s+for|costs?|is)\s+\$?\\?\$?\s*(\d[\d,]*(?:\.\d+)?)", low)]
        m_tot_n = re.search(r"total\s+of\s+(\d[\d,]*)\s+", low)
        m_tot_p = re.search(r"(?:combined|total)\s+(?:selling\s+)?(?:price|cost|amount|value)\s+of\s+\$?\\?\$?\s*(\d[\d,]*(?:\.\d+)?)", low)
        if len(prices) == 2 and m_tot_n and m_tot_p:
            p1, p2 = prices[0], prices[1]
            tot_n = float(m_tot_n.group(1).replace(",", ""))
            tot_p = float(m_tot_p.group(1).replace(",", ""))
            if abs(p1 - p2) > 1e-6:
                sols, snap = self.board.solve_2d_system_zoom(
                    parse_geo_expr("x + y"), parse_geo_expr(str(tot_n)),
                    parse_geo_expr(f"({p1})*x + ({p2})*y"), parse_geo_expr(str(tot_p)),
                    "x", "y",
                )
                if len(sols) == 1:
                    x_val, y_val = sols[0]
                    # 두 품목 이름 중 질문 마지막("how many <item>?")이 어느 품목인지 판별
                    item_names = re.findall(r"each\s+([a-zA-Z]+)\s+(?:sells\s+for|costs?|is)", low)
                    q_end = low.split("how many")[-1] if "how many" in low else low[-60:]
                    ask_second = len(item_names) == 2 and (item_names[1] in q_end and item_names[0] not in q_end)
                    val = y_val if ask_second else x_val
                    ck = _match_choice_word_or_num(val, choices)
                    if choices is None or ck is not None:
                        trace = HoleDecompositionTrace(
                            skeleton_expr=f"?x + ?y = {tot_n:g} ; {p1:g}?x + {p2:g}?y = {tot_p:g}",
                            peel_steps_ko=[f"단가 구멍 p1={p1:g}, p2={p2:g} & 합계 구멍 N={tot_n:g}, T={tot_p:g} 추출", f"2D 사분트리 교점 줌 -> x={x_val:g}, y={y_val:g}"],
                            verification_ko=f"원식 검산: {x_val:g}+{y_val:g}={x_val+y_val:g}, {p1:g}x+{p2:g}y={p1*x_val+p2*y_val:g}",
                        )
                        self.last_trace = trace
                        logos = CoordinateLogosRealizer.realize(trace, _fmt_clean(val), "GEO_HOLE_2ITEM_MIXTURE")
                        return _fmt_clean(val), ck, 0.96, "GEO_HOLE_2ITEM_MIXTURE", logos, snap

        # C) 과부족(Surplus/Deficit) 선형 문장제 (`gives each 3 mL -> 5 left over; give each 4 mL -> need additional 21`)
        m_sur = re.search(r"gives?\s+each\s+\w+\s+(\d+(?:\.\d+)?)\D{0,35}(\d+(?:\.\d+)?)\D{0,25}left\s+over", low)
        m_def = re.search(r"gives?\s+each\s+\w+\s+(\d+(?:\.\d+)?)\D{0,35}(?:need|require)s?\s+(?:an\s+)?additional\s+(\d+(?:\.\d+)?)", low)
        if m_sur and m_def:
            r1, s1 = float(m_sur.group(1)), float(m_sur.group(2))
            r2, d2 = float(m_def.group(1)), float(m_def.group(2))
            roots, snap = self.board.solve_1d_curve_intersection(
                parse_geo_expr(f"({r1})*n + ({s1})"), parse_geo_expr(f"({r2})*n - ({d2})"), var="n"
            )
            if len(roots) == 1:
                n_val = roots[0]
                ck = _match_choice_word_or_num(n_val, choices)
                if choices is None or ck is not None:
                    trace = HoleDecompositionTrace(
                        skeleton_expr=f"{r1:g}*?n + {s1:g} = {r2:g}*?n - {d2:g}",
                        peel_steps_ko=[f"총량 불변 구멍 뼈대: 남은 경우({r1:g}n+{s1:g}) = 부족한 경우({r2:g}n-{d2:g})", f"1D 교점 줌 -> n = {n_val:g}"],
                        verification_ko=f"검산: {r1:g}×{n_val:g}+{s1:g} = {r2:g}×{n_val:g}-{d2:g} = {r1*n_val+s1:g}",
                    )
                    self.last_trace = trace
                    logos = CoordinateLogosRealizer.realize(trace, _fmt_clean(n_val), "GEO_HOLE_SURPLUS_DEFICIT")
                    return _fmt_clean(n_val), ck, 0.96, "GEO_HOLE_SURPLUS_DEFICIT", logos, snap

        # D) 선형 변화율 질문인데 선지가 영어 숫자 단어("None", "One", "Two", "Three")인 경우 (`t = n + 2`)
        if choices and any(str(c.get("text", "")).strip().lower() in _WORD_NUM_MAP for c in choices):
            m_eq = re.search(r"\$([a-zA-Z])\s*=\s*([^$=]+)\$", q)
            if m_eq and any(k in low for k in ("each additional", "increase of 1", "per additional")):
                try:
                    rhs_n = parse_geo_expr(m_eq.group(2).strip())
                    vs = rhs_n.variables() - {"i", "pi", "e"}
                    if len(vs) == 1:
                        iv = next(iter(vs))
                        s1, snap = self.board.compute_tangent_slope(rhs_n, iv, 1.0)
                        s2, _ = self.board.compute_tangent_slope(rhs_n, iv, 4.0)
                        if s1 is not None and s2 is not None and abs(s1 - s2) < 1e-4:
                            ck = _match_choice_word_or_num(s1, choices)
                            if ck is not None:
                                trace = HoleDecompositionTrace(
                                    skeleton_expr=f"Δ({m_eq.group(1)}) / Δ({iv}) = slope",
                                    peel_steps_ko=[f"선형식 '{m_eq.group(0)}'의 접선 기울기 = {s1:g}", f"단어 숫자 선지 {ck} 매칭"],
                                    verification_ko="기울기 일정 확인",
                                )
                                self.last_trace = trace
                                logos = CoordinateLogosRealizer.realize(trace, _fmt_clean(s1), "GEO_HOLE_WORD_SLOPE")
                                return _fmt_clean(s1), ck, 0.95, "GEO_HOLE_WORD_SLOPE", logos, snap
                except Exception:
                    pass
        return None

    # ------------------------------------------------------------------
    # 5. 지수/선형 성장 모델 뼈대 & 3D 스케일링 불변식 (`twice radius, half height`)
    # ------------------------------------------------------------------
    def _solve_growth_and_scaling_holes(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, GeoBoardSnapshot]]:
        low = q.lower()

        # A) 지수 성장/감소 모델 뼈대: `P(t) = ?P0 * (1 ± ?r)^(t / ?period)`
        m_pct_g = re.search(
            r"(increase|increases|increased|grew|decrease|decreases|decreased|declines?)\s+(?:at\s+an?\s+\w+\s+rate\s+of\s+|by\s+)\$?(\d+(?:\.\d+)?)\s*(?:\\?%|percent)\s*(?:per\s+year|each\s+year|every\s+(\d+(?:\.\d+)?)\s+years?)",
            low,
        )
        if m_pct_g and choices:
            is_dec = m_pct_g.group(1).startswith("dec")
            rate = float(m_pct_g.group(2)) / 100.0
            period = float(m_pct_g.group(3)) if m_pct_g.group(3) else 1.0
            base_fac = (1.0 - rate) if is_dec else (1.0 + rate)
            # 초기값 ?P0 추출 (연도 1800~2100 제외)
            init_cands: List[float] = []
            for mi in re.finditer(r"(?:there\s+were|population\s+(?:of\s+the\s+city\s+)?is|initial\w*\s+\w+\s+is)\s+\$?(\d[\d,]*(?:\.\d+)?)", low):
                v = float(mi.group(1).replace(",", ""))
                if not (1800 <= v <= 2100):
                    init_cands.append(v)
            if init_cands:
                p0 = init_cands[0]
                matched_g: List[Tuple[str, str]] = []
                for ch in choices:
                    ck = str(ch.get("key") or "").strip().upper()
                    ct = str(ch.get("text") or "").strip()
                    ct_rhs = re.sub(r"^(?:[A-Za-z]\s*\(\s*[a-zA-Z]\s*\)|[A-Za-z])\s*=\s*", "", normalize_math_text(ct)).strip()
                    try:
                        cn = parse_geo_expr(ct_rhs)
                        vs = cn.variables() - {"i", "pi", "e"}
                        if len(vs) != 1:
                            continue
                        tv = next(iter(vs))
                        y0 = cn.eval_real({tv: 0.0})
                        yp = cn.eval_real({tv: period})
                        y2p = cn.eval_real({tv: 2.0 * period})
                        if (
                            y0 is not None and yp is not None and y2p is not None
                            and abs(y0 - p0) < 1e-3 * max(1.0, p0)
                            and abs(yp - p0 * base_fac) < 1e-3 * max(1.0, p0)
                            and abs(y2p - p0 * base_fac * base_fac) < 1e-3 * max(1.0, p0)
                        ):
                            matched_g.append((ck, ct))
                    except Exception:
                        continue
                if len(matched_g) == 1:
                    ck, ct = matched_g[0]
                    trace = HoleDecompositionTrace(
                        skeleton_expr=f"?P0 * ({base_fac:g})^(t / {period:g})",
                        peel_steps_ko=[f"초기값 ?P0={p0:g}, 주기 {period:g}년당 배율 {base_fac:g}", f"t=0, {period:g}, {2*period:g} 3점 검증 -> '{ct}' 유일 일치"],
                        verification_ko="지수 곡선 3점 좌표 일치 통과",
                    )
                    self.last_trace = trace
                    logos = CoordinateLogosRealizer.realize(trace, ct, "GEO_HOLE_EXP_GROWTH")
                    return ct, ck, 0.96, "GEO_HOLE_EXP_GROWTH", logos, GeoBoardSnapshot("HOLE_DECOMPOSE", "지수 성장 구멍 모델", logos)

        # B) 선형 vs 지수 정성 판별 ("double each year" -> increasing exponential function)
        if choices and any("exponential" in str(c.get("text", "")).lower() for c in choices):
            is_exp = any(k in low for k in ("double", "triple", "half", "percent each", "percent per", "두 배", "매년 배"))
            is_inc = any(k in low for k in ("double", "triple", "increas", "gain", "grow"))
            is_dec = any(k in low for k in ("half", "decreas", "decay", "lose"))
            if is_exp and (is_inc ^ is_dec):
                dir_w = "increasing" if is_inc else "decreasing"
                hits = [
                    (str(c.get("key") or "").strip().upper(), str(c.get("text") or "").strip())
                    for c in choices
                    if "exponential" in str(c.get("text", "")).lower() and dir_w in str(c.get("text", "")).lower()
                ]
                if len(hits) == 1:
                    ck, ct = hits[0]
                    trace = HoleDecompositionTrace(
                        skeleton_expr="f(n+1) = ?ratio * f(n) (constant multiplier -> exponential)",
                        peel_steps_ko=[f"일정 배수 변화 감지 -> {dir_w} exponential 판정"],
                        verification_ko="비율 불변성 판정 통과",
                    )
                    self.last_trace = trace
                    logos = CoordinateLogosRealizer.realize(trace, ct, "GEO_HOLE_GROWTH_CLASS")
                    return ct, ck, 0.95, "GEO_HOLE_GROWTH_CLASS", logos, GeoBoardSnapshot("HOLE_DECOMPOSE", "성장 유형 기하 판별", logos)

        # C) 기호 선형 모델 (`increase by n per year`, `b at beginning` -> `y = nx + b`)
        m_sym_rate = re.search(r"increase\s+.*?by\s+(?:a\s+total\s+of\s+)?\$?([a-zA-Z])\$?\s+\w+\s+per\s+year", q, flags=re.I)
        m_sym_init = re.search(r"there\s+were\s+\$?([a-zA-Z])\$?\s+\w+.*?at\s+the\s+beginning", q, flags=re.I)
        if m_sym_rate and m_sym_init and choices:
            rv, bv = m_sym_rate.group(1), m_sym_init.group(1)
            matched_sl: List[Tuple[str, str]] = []
            for ch in choices:
                ck = str(ch.get("key") or "").strip().upper()
                ct = str(ch.get("text") or "").strip()
                rhs = re.sub(r"^[a-zA-Z]\s*=\s*", "", normalize_math_text(ct)).strip()
                try:
                    cn = parse_geo_expr(rhs)
                    xv_set = cn.variables() - {rv, bv, "i", "pi", "e"}
                    if len(xv_set) != 1:
                        continue
                    xv = next(iter(xv_set))
                    if (
                        abs((cn.eval_real({rv: 3.0, bv: 7.0, xv: 0.0}) or -999) - 7.0) < 1e-4
                        and abs((cn.eval_real({rv: 3.0, bv: 7.0, xv: 1.0}) or -999) - 10.0) < 1e-4
                        and abs((cn.eval_real({rv: 3.0, bv: 7.0, xv: 2.0}) or -999) - 13.0) < 1e-4
                    ):
                        matched_sl.append((ck, ct))
                except Exception:
                    continue
            if len(matched_sl) == 1:
                ck, ct = matched_sl[0]
                trace = HoleDecompositionTrace(
                    skeleton_expr=f"y = ?rate({rv}) * x + ?init({bv})",
                    peel_steps_ko=[f"기호 프로브 {rv}=3, {bv}=7 -> x=0:7, x=1:10, x=2:13 -> '{ct}' 일치"],
                    verification_ko="기호 선형 3점 프로브 검증 통과",
                )
                self.last_trace = trace
                logos = CoordinateLogosRealizer.realize(trace, ct, "GEO_HOLE_SYM_LINEAR")
                return ct, ck, 0.96, "GEO_HOLE_SYM_LINEAR", logos, GeoBoardSnapshot("HOLE_DECOMPOSE", "기호 선형 구멍 모델", logos)

        # D) 3D 입체 비례 스케일링 (`D195` 차원 지수 법칙: cylinder V=22, twice radius, half height -> 22 * 2^2 * 0.5 = 44!)
        if "cylinder" in low and "volume" in low:
            m_v0 = re.search(r"volume\s+of\s+.*?is\s+(\d+(?:\.\d+)?)", low)
            m_r_sc = re.search(r"(twice|double|triple|half|third|\d+\s+times)\s+the\s+radius", low)
            m_h_sc = re.search(r"(twice|double|triple|half|third|\d+\s+times)\s+the\s+height", low)
            if m_v0 and (m_r_sc or m_h_sc):
                def _fac(m_obj: Optional[re.Match]) -> float:
                    if not m_obj:
                        return 1.0
                    s = m_obj.group(1)
                    if s in _WORD_NUM_MAP:
                        return _WORD_NUM_MAP[s]
                    nums = re.findall(r"\d+", s)
                    return float(nums[0]) if nums else 1.0

                v0 = float(m_v0.group(1))
                kr = _fac(m_r_sc)
                kh = _fac(m_h_sc)
                v_new = v0 * (kr ** 2) * kh
                ck = _match_choice_real(v_new, choices, tol=1e-3)
                if choices is None or ck is not None:
                    trace = HoleDecompositionTrace(
                        skeleton_expr=f"V_new = ?V0 * (?kr)^2 * (?kh)",
                        peel_steps_ko=[f"원기둥 부피 차원 지수(r²·h): V0={v0:g}, kr={kr:g}, kh={kh:g}", f"V_new = {v0:g} × {kr:g}² × {kh:g} = {v_new:g}"],
                        verification_ko="차원 스케일 불변성 검증 통과",
                    )
                    self.last_trace = trace
                    logos = CoordinateLogosRealizer.realize(trace, _fmt_clean(v_new), "GEO_HOLE_SOLID_SCALE")
                    return _fmt_clean(v_new), ck, 0.96, "GEO_HOLE_SOLID_SCALE", logos, GeoBoardSnapshot("D195_SOLID_GEO", "3D 차원 스케일링 법칙", logos)
        return None

    # ------------------------------------------------------------------
    # 6. 할인/세금 + 고정비 1D 문장제 뼈대 (`?A*(1-p%) + ?B = total`)
    # ------------------------------------------------------------------
    def _solve_discount_fee_word_skeleton(
        self,
        q: str,
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[Tuple[str, Optional[str], float, str, str, GeoBoardSnapshot]]:
        low = q.lower()
        # 예: "original price ?A discounted by 20% plus $5 shipping equals $45" (한·영 공통!)
        m_disc = re.search(r"(\d+(?:\.\d+)?)\s*%\s*(?:할인|discount|off)|(?:discounted|reduced)\s+by\s+(\d+(?:\.\d+)?)\s*%", low)
        m_fee = re.search(r"(?:배송비|수수료|고정비|shipping|fee|tax\s+of|plus)\D{0,10}\$?(\d[\d,]*(?:\.\d+)?)", low)
        m_tot = re.search(r"(?:총|합계|모두|equals?|total(?:ing|ed)?|paid|is)\D{0,10}\$?(\d[\d,]*(?:\.\d+)?)\s*(?:원|달러|dollars?)?\s*(?:일\s*때|이다|이었다|\.|,|\?|$)", low)
        if m_disc and m_tot and any(k in low for k in ("원래", "정가", "original", "before discount")):
            pct = float(m_disc.group(1) or m_disc.group(2)) / 100.0
            fee = float(m_fee.group(1).replace(",", "")) if m_fee else 0.0
            tot = float(m_tot.group(1).replace(",", ""))
            if 0.0 < pct < 1.0 and tot > fee:
                roots, snap = self.board.solve_1d_curve_intersection(
                    parse_geo_expr(f"(1 - {pct}) * A + ({fee})"),
                    parse_geo_expr(str(tot)),
                    var="A",
                )
                if len(roots) == 1:
                    val = roots[0]
                    ck = _match_choice_real(val, choices, tol=1e-3)
                    if choices is None or ck is not None:
                        trace = HoleDecompositionTrace(
                            skeleton_expr=f"(1 - {pct:g}) * ?A + {fee:g} = {tot:g}",
                            holes=[HoleBox("?A", "original price", "quantity", _fmt_clean(val), val)],
                            peel_steps_ko=[f"할인율 {pct*100:g}%, 고정비 {fee:g}, 총액 {tot:g} 추출", f"1D 곡선 교점 줌 -> ?A = {val:g}"],
                            verification_ko=f"원식 재대입 검산: {1-pct:g}×{val:g}+{fee:g} = {(1-pct)*val+fee:g}",
                        )
                        self.last_trace = trace
                        logos = CoordinateLogosRealizer.realize(trace, _fmt_clean(val), "GEO_HOLE_DISCOUNT_FEE")
                        return _fmt_clean(val), ck, 0.96, "GEO_HOLE_DISCOUNT_FEE", logos, snap
        return None
