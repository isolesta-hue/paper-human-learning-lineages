r"""Step 5.7A: 순수 좌표계 기하 수학 추론기 (`HelixGeoMathReasoner`, `0%` 외부 계산기 · `eval()` 0%).

자연어(한·영) 수능·KMMLU·SAT 수학 문항을 `InfiniteStaffParticle`(무한 오선지 로그-위상 입자)과
`ContinuousGoBoard`(연속 확대 바둑판 · 2D 사분트리 교점 줌 · 파동 지형 중첩 · 접선 기울기 · 격자 면적 ·
기하 대수 이중벡터)에 직접 투영하여 해답과 시각화 스냅샷(`GeoBoardSnapshot`)을 도출한다.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .coord_table_and_lift import (
    CoordTableBoard,
    FeynmanSpecialProbeSolver,
    SolidGeometryArchimedesSolver,
    ThetaLiftWordSolver,
)
from .geo_particles_and_board import (
    ContinuousGoBoard,
    GeoBoardSnapshot,
    GeoExprNode,
    InfiniteStaffParticle,
    normalize_math_text,
    parse_geo_expr,
)
from .compositional_math_translator import UniversalCompositionalMathGraph
from .euclidean_and_college_math_board import EuclideanAndCollegeMathBoard
from .hole_decomposer import HelixHoleDecomposer
from .universal_coord_math_v18 import UniversalCoordMathV18
from .universal_math_prose_parser import UniversalMathProseEncoder


@dataclass
class GeoMathResult:
    """순수 좌표계 기하 수학 추론 결과."""

    answer_text: str
    choice_key: Optional[str]
    confidence: float
    method_tag: str
    explanation_ko: str
    board_snapshot: Optional[GeoBoardSnapshot] = None
    numeric_value: Optional[complex] = None


def _fmt_num(val: complex) -> str:
    c = complex(val)
    if abs(c.imag) < 1e-7:
        r = c.real
        if abs(r - round(r)) < 1e-6:
            return str(int(round(r)))
        return f"{r:.6g}"
    rr = int(round(c.real)) if abs(c.real - round(c.real)) < 1e-6 else round(c.real, 4)
    ri = int(round(c.imag)) if abs(c.imag - round(c.imag)) < 1e-6 else round(c.imag, 4)
    if abs(c.real) < 1e-7:
        return f"{ri}i"
    sign = "+" if c.imag >= 0 else "-"
    return f"{rr}{sign}{abs(ri)}i"


def _parse_choice_value(choice_text: str) -> Optional[complex]:
    """선지 텍스트(예: `5`, `-3/4`, `\\frac{1}{2}`, `$\\quad 2,000$`, `1.3×10-14`, `3 + 2i`, `x = 4`)를 순수 기하 입자로 파싱한다."""
    s = str(choice_text or "").strip()
    if not s:
        return None
    # 과학 표기 우선 (`1.3×10-14`, `1.0×10-5`, `2.36x10^-14`)
    s_sci = s.replace("$", "").replace("×", "x").replace("−", "-").replace("–", "-").replace(",", "").strip()
    m_sci = re.match(
        r"^(-?\d+(?:\.\d+)?)\s*[x\*]\s*10\s*\^?\s*\{?\s*([+\-]?\d+)\s*\}?\s*(?:[A-Za-z%/°℃]*)$",
        s_sci,
        flags=re.I,
    )
    if m_sci:
        return complex(float(m_sci.group(1)) * math.pow(10.0, int(m_sci.group(2))), 0.0)

    s_clean = normalize_math_text(s)
    # 앞쪽 변수 대입 `x = 5` 또는 단위/문장 꼬리 제거 시도
    s_clean = re.sub(r"^[A-Za-z]\s*=\s*", "", s_clean).strip()
    s_clean = re.sub(r"\s*(?:degrees|°|meters?|cm|km|seconds?|sec|hours?|minutes?|dollars?|percent|%|mol/L|mol|mL|L|g|kg|M|m|개|명|원|점|도|cm2|m2|℃|°C)\s*$", "", s_clean, flags=re.I)
    s_clean = s_clean.strip(" .$")
    if not s_clean or re.search(r"[가-힣]", s_clean):
        return None
    try:
        node = parse_geo_expr(s_clean)
        if node.variables() - {"i", "pi", "e"}:
            return None
        p = node.eval_particle({})
        if math.isfinite(p.coord.real) and math.isfinite(p.coord.imag):
            return p.coord
    except Exception:
        return None
    return None


def _parse_choice_set(choice_text: str) -> Optional[List[float]]:
    """다중 해 선지(`0 and 4`, `-4 and 4`, `{0, 4}`, `0 또는 4`, `0, 4`)를 실수 리스트로 파싱한다."""
    s = normalize_math_text(str(choice_text or "")).strip(" (){}$")
    if not s:
        return None
    parts = re.split(r"\s*(?:\band\b|\bor\b|또는|및|와|과|,)\s*", s, flags=re.I)
    if len(parts) < 2:
        return None
    vals: List[float] = []
    for p in parts:
        v = _parse_choice_value(p)
        if v is None or abs(v.imag) > 1e-7:
            return None
        vals.append(float(v.real))
    return sorted(vals)


def _match_unique_choice_set(
    roots: Sequence[float],
    choices: Optional[Sequence[Dict[str, Any]]],
    tol: float = 1e-3,
) -> Optional[str]:
    if not choices or len(roots) < 2:
        return None
    target = sorted(float(r) for r in roots)
    hits: List[str] = []
    for ch in choices:
        ck = str(ch.get("key") or "").strip().upper()
        cset = _parse_choice_set(str(ch.get("text") or ""))
        if cset is None or len(cset) != len(target):
            continue
        if all(abs(a - b) <= tol * max(1.0, abs(a), abs(b)) for a, b in zip(target, cset)):
            hits.append(ck)
    return hits[0] if len(hits) == 1 else None


def _parse_choice_pair(choice_text: str) -> Optional[Tuple[float, float]]:
    """선지가 2D 좌표 `(x, y)` 형태인지 파싱한다."""
    s = normalize_math_text(str(choice_text or "")).strip()
    m = re.match(r"^\(\s*([^,]+?)\s*,\s*([^,]+?)\s*\)$", s)
    if not m:
        return None
    v1 = _parse_choice_value(m.group(1))
    v2 = _parse_choice_value(m.group(2))
    if v1 is not None and v2 is not None and abs(v1.imag) < 1e-7 and abs(v2.imag) < 1e-7:
        return (v1.real, v2.real)
    return None


def _match_unique_choice_value(
    val: complex,
    choices: Optional[Sequence[Dict[str, Any]]],
    tol: float = 1e-4,
) -> Optional[str]:
    if not choices:
        return None
    hits: List[str] = []
    for ch in choices:
        ck = str(ch.get("key") or "").strip().upper()
        cv = _parse_choice_value(str(ch.get("text") or ""))
        if cv is None:
            continue
        scale = max(1e-30, abs(val), abs(cv)) if abs(val) < 1e-4 else max(1.0, abs(val), abs(cv))
        if abs(val - cv) / scale < tol:
            hits.append(ck)
    return hits[0] if len(hits) == 1 else None


def _match_unique_choice_pair(
    pts: Sequence[Tuple[float, float]],
    choices: Optional[Sequence[Dict[str, Any]]],
    tol: float = 1e-3,
) -> Optional[str]:
    if not choices or not pts:
        return None
    hits: List[str] = []
    for ch in choices:
        ck = str(ch.get("key") or "").strip().upper()
        pr = _parse_choice_pair(str(ch.get("text") or ""))
        if pr is None:
            continue
        for sx, sy in pts:
            if math.hypot(sx - pr[0], sy - pr[1]) < tol * max(1.0, math.hypot(sx, sy)):
                hits.append(ck)
                break
    return hits[0] if len(hits) == 1 else None


def _extract_equations(text: str) -> List[Tuple[GeoExprNode, GeoExprNode, str]]:
    """질문 문장에서 유효한 등식 `LHS = RHS`들을 추출해 순수 기하 수식 쌍으로 파싱한다."""
    s = str(text or "")
    # LaTeX cases / aligned / 줄바꿈 분할 및 정렬 기호 `&` 제거!
    s = re.sub(r"\\begin\{(?:cases|aligned|align\*?|array)\}(?:\{[^}]*\})?", "\n", s)
    s = re.sub(r"\\end\{(?:cases|aligned|align\*?|array)\}", "\n", s)
    s = s.replace(r"\\", "\n").replace("&", " ")

    raw_eqs: List[str] = []
    # 1) $...$ 달러 수식 블록 내부 우선 추출
    for m in re.finditer(r"\$([^$]+)\$", s):
        seg = m.group(1).strip()
        if "=" in seg and not any(op in seg for op in ("<=", ">=", "!=", "\\neq", "\\le", "\\ge")):
            raw_eqs.append(seg)

    # 2) 줄 단위 / `and`, `,`, `;` 구분 등식 추출
    for line in re.split(r"[\n;]|(?:\s+and\s+)", s):
        ln = line.strip()
        if "=" not in ln:
            continue
        # 한국어/영어 안내 문구 제거 후 등식 코어 추출
        for m_eq in re.finditer(
            r"([A-Za-z0-9_\\\{\}\(\)\[\]\|\+\-\*/\^\.\s,×÷√²³]+?=[A-Za-z0-9_\\\{\}\(\)\[\]\|\+\-\*/\^\.\s,×÷√²³]+)",
            ln,
        ):
            cand = m_eq.group(1).strip(" .,?:;")
            if cand.count("=") == 1:
                raw_eqs.append(cand)

    # 3) 자연어 방정식 표현 (`is |n-1|+1 equal to 0`, `16+4x is 10 more than 14`, `is 5 less than 20`)
    for m_w in re.finditer(
        r"\$([^$=<>]+)\$\s+is\s+(-?\d+(?:\.\d+)?)\s+(more|greater|less|fewer)\s+than\s+(-?\d+(?:\.\d+)?)",
        s,
        flags=re.I,
    ):
        op_s = "+" if m_w.group(3).lower() in ("more", "greater") else "-"
        raw_eqs.append(f"{m_w.group(1).strip()} = ({m_w.group(4)}) {op_s} ({m_w.group(2)})")
    for m_eqw in re.finditer(
        r"(?:is|when)\s+\$([^$=<>]+)\$\s+(?:is\s+)?equal\s+to\s+\$?(-?\d+(?:\.\d+)?)\$?",
        s,
        flags=re.I,
    ):
        raw_eqs.append(f"{m_eqw.group(1).strip()} = {m_eqw.group(2)}")

    parsed: List[Tuple[GeoExprNode, GeoExprNode, str]] = []
    seen: set[str] = set()
    for eq in raw_eqs:
        if eq.count("=") != 1:
            continue
        l_str, r_str = eq.split("=", 1)
        # 앞쪽 영어 단어("If", "where", "equation", "function", "is") 제거
        l_str = re.sub(r"^(?:if|where|given|that|for|when|let|the|equation|system|since|and)\s+", "", l_str.strip(), flags=re.I)
        r_str = re.sub(r"\s+(?:and|where|for|when|then|what|is|in|if|has|have|above|shown).*$", "", r_str.strip(), flags=re.I)
        l_str = l_str.strip(" .,?:;$")
        r_str = r_str.strip(" .,?:;$")
        if not l_str or not r_str:
            continue
        # 함수 정의 `f(x) = ...` 및 함수 호출 조건 `g(4) = 8` 은 별도 함수 핸들러에서 처리하므로 제외!
        if re.match(r"^[fghpqrFGH]\s*\([^()]+\)$", l_str):
            continue
        # 허수 단위 정의 `i = sqrt(-1)` 제외
        if l_str.lower() == "i" and ("sqrt" in r_str.lower() or "-1" in r_str):
            continue
        norm_key = f"{normalize_math_text(l_str)}={normalize_math_text(r_str)}"
        if norm_key in seen:
            continue
        try:
            lnode = parse_geo_expr(l_str)
            rnode = parse_geo_expr(r_str)
            all_v = (lnode.variables() | rnode.variables()) - {"i", "pi", "e"}
            # 단어 오탐 방지 (변수 이름이 모두 1글자여야 진짜 대수 방정식!)
            if any(len(v) > 1 for v in all_v):
                continue
            if len(all_v) == 0:
                continue
            seen.add(norm_key)
            parsed.append((lnode, rnode, f"{l_str} = {r_str}"))
        except Exception:
            continue
    return parsed


def _extract_target_expr(question_text: str, allowed_vars: set[str]) -> Optional[Tuple[GeoExprNode, str]]:
    """질문 말미의 목표 식(`what is the value of <EXPR>?`, `<EXPR>의 값은?`)을 추출한다."""
    q = str(question_text or "")
    patterns = [
        r"(?:what\s+is\s+the\s+value\s+of|what\s+is|find\s+the\s+value\s+of|find|value\s+of)\s+([^?.!]+?)(?:\?|\.|,|$)",
        r"([^?.!\n]+?)\s*(?:의\s*값은|의\s*값을\s*구하|은\s*얼마|는\s*얼마)",
    ]
    for pat in patterns:
        matches = list(re.finditer(pat, q, flags=re.I))
        for m in reversed(matches):
            raw = m.group(1).strip(" .,?:;$")
            raw = re.sub(r"^(?:the\s+expression|the\s+quantity|the\s+number)\s+", "", raw, flags=re.I)
            if not raw or "=" in raw or len(raw) > 45:
                continue
            try:
                node = parse_geo_expr(raw)
                vs = node.variables() - {"i", "pi", "e"}
                if vs and vs.issubset(allowed_vars):
                    return node, raw
            except Exception:
                continue
    return None


class HelixGeoMathReasoner:
    """외부 계산기 0% · 순수 좌표계 기하 수학 추론기 (`ContinuousGoBoard` + `InfiniteStaffParticle`)."""

    def __init__(self) -> None:
        self.board = ContinuousGoBoard()
        self.feynman = FeynmanSpecialProbeSolver(self.board)
        self.solid_geo = SolidGeometryArchimedesSolver(self.board)
        self.hole_decomposer = HelixHoleDecomposer(self.board)
        self.euclidean_college = EuclideanAndCollegeMathBoard(self.board)
        self.prose_encoder = UniversalMathProseEncoder(self.board)
        self.comp_math_graph = UniversalCompositionalMathGraph(self.board)
        self.coord_math_v18 = UniversalCoordMathV18(self.board)

    @staticmethod
    def _wrap_tuple(
        out: Optional[Tuple[str, Optional[str], float, str, str, GeoBoardSnapshot]]
    ) -> Optional[GeoMathResult]:
        if out is None:
            return None
        ans, ck, conf, tag, expl, snap = out
        return GeoMathResult(
            answer_text=ans,
            choice_key=ck,
            confidence=conf,
            method_tag=tag,
            explanation_ko=expl,
            board_snapshot=snap,
        )

    def solve(
        self,
        question_text: str,
        choices: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Optional[GeoMathResult]:
        q = str(question_text or "").strip()
        if not q:
            return None

        # 0) Step 5.7+ 다미 3판 계승 연산자: D152 2D 표 좌표계 · D189 파인만 항등식/나머지/수열 · D176 단위/선형/백분율 · D195 입체기하
        if r"\begin{tabular}" in q:
            res = self._wrap_tuple(self.solid_geo.solve_solid_geometry(q, choices))
            if res is not None:
                return res
            res = self._wrap_tuple(CoordTableBoard.solve_table_question(q, choices))
            if res is not None:
                return res

        res = self._wrap_tuple(self.feynman.solve_polynomial_identity(q, choices))
        if res is not None:
            return res

        res = self._wrap_tuple(self.feynman.solve_remainder_theorem(q, choices))
        if res is not None:
            return res

        res = self._wrap_tuple(self.feynman.solve_sequence_rollout(q, choices))
        if res is not None:
            return res

        res = self._wrap_tuple(ThetaLiftWordSolver.solve_unit_conversion_chain(q, choices))
        if res is not None:
            return res

        res = self._wrap_tuple(self.solid_geo.solve_solid_geometry(q, choices))
        if res is not None:
            return res

        res = self._wrap_tuple(ThetaLiftWordSolver.solve_percent_equal_lift(q, choices))
        if res is not None:
            return res

        # 1) 대수·복소 동치 판정 ("equivalent to", "동치", "간단히")
        res = self._try_equivalence(q, choices)
        if res is not None:
            return res

        # 2) 공식 변형 ("in terms of")
        res = self._try_in_terms_of(q, choices)
        if res is not None:
            return res

        # 3) 미분(접선 기울기) & 정적분(곡선 아래 격자 면적)
        res = self._try_calculus_geo(q, choices)
        if res is not None:
            return res

        # 4) 함수 평가 / 합성 / 역산 (f(x) = ...)
        res = self._try_function_geo(q, choices)
        if res is not None:
            return res

        # 4.5) D178 초기값+변화율 선형 문장제 함수 적합
        res = self._wrap_tuple(ThetaLiftWordSolver.solve_linear_word_model(q, choices))
        if res is not None:
            return res

        # 5) 2D 좌표 기하 (두 점 기울기·거리·중점·직선식·삼각형 이중벡터 면적·원·등거리)
        res = self._try_2d_coordinate_geometry(q, choices)
        if res is not None:
            return res

        # 5.5) 1D 부등식 수직선 영역 판별 (3x - 5 >= 4x - 3 등)
        res = self._try_1d_inequality(q, choices)
        if res is not None:
            return res

        # 5.8) 1D 수식 모델 해석 (일차 변화율·포물선 착지/최댓값 정점·등차수열 공차)
        eqs = _extract_equations(q)
        res = self._try_1d_model_analysis(q, eqs, choices)
        if res is not None:
            return res

        # 5.9) Step 5.9A 재귀적 구멍-상자 분해기 (`?A, ?B` 하위 치환·매개변수 프로브·2D 교점 거리/직교/일반원·문장제 연립·성장/스케일링!)
        res = self._wrap_tuple(self.hole_decomposer.solve(q, eqs, choices))
        if res is not None:
            return res

        # 6) 2D 연립방정식 (선형 + 비선형 사분트리 교점 줌!)
        res = self._try_2d_system(q, eqs, choices)
        if res is not None:
            return res

        # 7) 2변수 불변 제약 곡선 (예: if a/b = 2, what is 4b/a?)
        res = self._try_2var_invariant(q, eqs, choices)
        if res is not None:
            return res

        # 8) 1D 곡선 교점 현미경 줌 (선형·이차·무리·분수·절댓값·지수 방정식!)
        res = self._try_1d_equation(q, eqs, choices)
        if res is not None:
            return res

        # 9) 순수 기하 수치·복소 직접 평가 (무한 오선지 입자 연산)
        res = self._try_direct_particle_eval(q, choices)
        if res is not None:
            return res

        # 9.5) Step 8.2 보편 2D 유클리드 기하 · 이차곡선 판별식/근과계수 · 행렬식/고유값 · 심슨 정적분 · 극한 · 이항분포 보드
        res = self.euclidean_college.solve(q, choices)
        if res is not None:
            return res

        # 10) Step 6C-2 범용 한·영 자연어 수리→좌표계 파서
        res = self.prose_encoder.solve(q, choices)
        if res is not None:
            return res

        # 11) Step 12-1 범용 자연어 → L0/L1 수식·제약 그래프 변환기 (항등식 다점 프로브 · 선형 평행 · 공유변수 소거 · 2D 영역 · 부등식 투영 · 성장/2종 연립 · 중첩표 확률)
        res = self._wrap_tuple(self.comp_math_graph.solve(q, choices))
        if res is not None:
            return res

        # 12) Step 18B-1 보편 좌표계 기하 수리·통계·함수 추론기 v18 (0% eval/sympy · 12대 보편 연산자)
        res = self.coord_math_v18.solve(q, choices)
        if res is not None:
            return res

        return None

    # ------------------------------------------------------------------
    # 1. 파동 지형 중첩 동치 ("equivalent to" / 복소식 간소화)
    # ------------------------------------------------------------------
    def _try_equivalence(
        self, q: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional[GeoMathResult]:
        if not choices:
            return None
        # 방정식 해를 묻는 문장("for what value of n is ... equal to 0?")은 동치 판정이 아닌 방정식임!
        if re.search(r"(?:for\s+what\s+value|what\s+value\s+of|what\s+is\s+the\s+value\s+of|equal\s+to\s+-?\d)", q, flags=re.I):
            return None
        if not re.search(r"(?:equivalent\s+to|which\s+of\s+the\s+following\s+is\s+equal|same\s+as|동치|간단히\s*하면|전개하면)", q, flags=re.I):
            return None
        # 후보 수식: 질문 속 `$...$` 또는 `equivalent to <expr>` 추출
        cand_exprs: List[str] = []
        m_eq = re.search(r"(?:equivalent\s+to|equal\s+to)\s+(?:the\s+expression\s+)?([^\n?]+)", q, flags=re.I)
        if m_eq:
            cand_exprs.append(m_eq.group(1).strip(" .,?:;"))
        for m_d in re.finditer(r"\$([^$=]+)\$", q):
            cand_exprs.append(m_d.group(1).strip())
        # 줄 단위로 수식 단독 행 탐색
        for ln in q.splitlines():
            ls = ln.strip()
            if ls and "=" not in ls and len(ls) <= 70 and re.search(r"[+\-*/^]|\\frac", ls) and not re.search(r"[가-힣]{3,}", ls):
                cand_exprs.append(ls)

        for raw_e in cand_exprs:
            # 단순 단일 숫자 상수('0', '5')는 동치 판정 대상에서 제외!
            if not re.search(r"[+\-*/^]|\\frac|\\sqrt", raw_e):
                continue
            try:
                node_q = parse_geo_expr(raw_e)
            except Exception:
                continue
            q_vars = node_q.variables() - {"i", "pi", "e"}
            if any(len(v) > 1 for v in q_vars):
                continue
            if not q_vars and "i" not in node_q.variables():
                continue

            pos_only = bool(re.search(r"[a-zA-Z]\s*>\s*0|positive|양수", q, flags=re.I))
            matched: List[Tuple[str, str, GeoBoardSnapshot]] = []
            for ch in choices:
                ck = str(ch.get("key") or "").strip().upper()
                ct = str(ch.get("text") or "").strip()
                try:
                    node_c = parse_geo_expr(ct)
                except Exception:
                    continue
                if any(len(v) > 1 for v in (node_c.variables() - {"i", "pi", "e"})):
                    continue
                ok, _err, snap = self.board.check_wave_landscape_equivalence(node_q, node_c, positive_only=pos_only)
                if ok:
                    matched.append((ck, ct, snap))
            if len(matched) == 1:
                ck, ct, snap = matched[0]
                return GeoMathResult(
                    answer_text=ct,
                    choice_key=ck,
                    confidence=0.95,
                    method_tag="GEO_BOARD_WAVE_EQUIVALENCE",
                    explanation_ko=f"파동 지형 다점 중첩 판정 결과 '{raw_e}'와 선지 {ck}('{ct}')의 좌표 지형이 완전 일치함.",
                    board_snapshot=snap,
                )
        return None

    # ------------------------------------------------------------------
    # 2. 공식 변형 ("in terms of")
    # ------------------------------------------------------------------
    def _try_in_terms_of(
        self, q: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional[GeoMathResult]:
        if not choices or not re.search(r"in\s+terms\s+of", q, flags=re.I):
            return None
        eqs = _extract_equations(q)
        if not eqs:
            return None

        target_var: Optional[str] = None
        m_t = re.search(r"(?:gives|expresses|solves\s+for|value\s+of)\s+\$?([A-Za-z])\$?\s+in\s+terms\s+of", q, flags=re.I)
        if m_t:
            target_var = m_t.group(1)
        else:
            # 자연어 변수명 매핑: "where r is the radius ... gives the radius ... in terms of"
            m_desc = re.search(r"(?:gives|expresses|solves\s+for)\s+(?:the\s+)?([a-zA-Z]+)(?:\s+of\s+the\s+[a-zA-Z]+)?\s+in\s+terms\s+of", q, flags=re.I)
            if m_desc:
                noun = m_desc.group(1).lower()
                m_bind = re.search(rf"where\s+\$?([A-Za-z])\$?\s+is\s+(?:the\s+)?{re.escape(noun)}\b", q, flags=re.I)
                if m_bind:
                    target_var = m_bind.group(1)
        # 여전히 미확정이면, 등식 변수 중 선지에 등장하지 않는 변수(풀어낼 대상!) 자동 식별
        if target_var is None:
            choice_vars: set[str] = set()
            for ch in choices:
                try:
                    choice_vars |= (parse_geo_expr(str(ch.get("text") or "")).variables() - {"i", "pi", "e"})
                except Exception:
                    continue
            for l, r, _ in eqs:
                eq_vars = (l.variables() | r.variables()) - {"i", "pi", "e"}
                missing = sorted(eq_vars - choice_vars)
                if len(missing) == 1 and choice_vars.issubset(eq_vars):
                    target_var = missing[0]
                    break
        if target_var is None:
            return None
        # 등식 LHS = RHS 중 target_var를 포함하는 식 선택
        base_eq = next(((l, r, raw) for l, r, raw in eqs if target_var in (l.variables() | r.variables())), None)
        if base_eq is None:
            return None
        el, er, eq_raw = base_eq
        # LHS가 단일 변수이면 대입 생성이 매우 쉬움!
        if el.kind == "var" and str(el.value) != target_var:
            dep_var = str(el.value)
            rhs_node = er
        elif er.kind == "var" and str(er.value) != target_var:
            dep_var = str(er.value)
            rhs_node = el
        else:
            return None

        free_vars = sorted((rhs_node.variables() - {"i", "pi", "e"}))
        if target_var not in free_vars:
            return None

        probes = [1.7, 2.3, 3.1, 4.7, 5.9]
        matched: List[Tuple[str, str]] = []
        for ch in choices:
            ck = str(ch.get("key") or "").strip().upper()
            ct = str(ch.get("text") or "").strip()
            ct_expr = re.sub(rf"^{re.escape(target_var)}\s*=\s*", "", ct).strip()
            try:
                c_node = parse_geo_expr(ct_expr)
            except Exception:
                continue
            ok_cnt = 0
            bad = False
            for k in range(5):
                env: Dict[str, float] = {}
                for vi, vn in enumerate(free_vars):
                    env[vn] = probes[(k + vi * 2) % len(probes)] + 0.23 * vi
                dv = rhs_node.eval_real(env)
                if dv is None:
                    continue
                env_back = dict(env)
                env_back[dep_var] = dv
                pred = c_node.eval_real(env_back)
                if pred is None:
                    bad = True
                    break
                if abs(pred - env[target_var]) > 1e-4 * max(1.0, abs(env[target_var])):
                    bad = True
                    break
                ok_cnt += 1
            if (not bad) and ok_cnt >= 4:
                matched.append((ck, ct))

        if len(matched) == 1:
            ck, ct = matched[0]
            snap = GeoBoardSnapshot(
                mode="WAVE_EQUIVALENCE",
                title=f"공식 역투영 좌표 검증 ({target_var})",
                summary_ko=f"원식 '{eq_raw}'의 5개 좌표 프로브를 역투영했을 때 선지 {ck}('{ct}')만 {target_var}를 완전 복원함.",
            )
            return GeoMathResult(
                answer_text=ct,
                choice_key=ck,
                confidence=0.95,
                method_tag="GEO_BOARD_IN_TERMS_OF",
                explanation_ko=snap.summary_ko,
                board_snapshot=snap,
            )
        return None

    # ------------------------------------------------------------------
    # 3. 미분(접선 기울기) & 정적분(격자 면적)
    # ------------------------------------------------------------------
    def _try_calculus_geo(
        self, q: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional[GeoMathResult]:
        # A) 정적분: \int_{a}^{b} f(x) dx  또는  구간 [a, b] 넓이/적분
        m_int = re.search(
            r"(?:\\int|∫)\s*_\{?(-?\d+(?:\.\d+)?)\}?\s*\^\{?(-?\d+(?:\.\d+)?)\}?\s*(.+?)\s*d([a-zA-Z])",
            q,
        )
        if m_int:
            a, b = float(m_int.group(1)), float(m_int.group(2))
            body, var = m_int.group(3).strip(), m_int.group(4)
            try:
                node = parse_geo_expr(body)
                area, snap = self.board.compute_grid_area(node, var, a, b)
                if area is not None:
                    ck = _match_unique_choice_value(area, choices)
                    if choices is None or ck is not None:
                        return GeoMathResult(
                            answer_text=_fmt_num(area),
                            choice_key=ck,
                            confidence=0.95,
                            method_tag="GEO_BOARD_GRID_INTEGRAL",
                            explanation_ko=snap.summary_ko,
                            board_snapshot=snap,
                            numeric_value=area,
                        )
            except Exception:
                pass

        # B) 미분 / 접선(의) 기울기: f(x) = ..., f'(x0) 또는 x = x0에서의 미분계수/접선 기울기
        if re.search(r"(?:미분계수|미분|도함수|접선의?\s*기울기|derivative|slope\s+of\s+the\s+tangent|[fgh]'\s*\()", q, flags=re.I):
            m_fn = re.search(r"([fgh])\s*\(\s*([a-zA-Z])\s*\)\s*=\s*([^\n,?]+)", q)
            m_x0 = re.search(r"(?:[fgh]'\s*\(\s*(-?\d+(?:\.\d+)?)\s*\)|x\s*=\s*(-?\d+(?:\.\d+)?))", q)
            if m_fn and m_x0:
                var = m_fn.group(2)
                body = re.split(r"(?:일\s*때|에서|이고|이며|,|when|at|and)", m_fn.group(3), maxsplit=1)[0].strip(" .$")
                x0 = float(m_x0.group(1) if m_x0.group(1) is not None else m_x0.group(2))
                try:
                    node = parse_geo_expr(body)
                    slope, snap = self.board.compute_tangent_slope(node, var, x0)
                    if slope is not None:
                        ck = _match_unique_choice_value(slope, choices)
                        if choices is None or ck is not None:
                            return GeoMathResult(
                                answer_text=_fmt_num(slope),
                                choice_key=ck,
                                confidence=0.95,
                                method_tag="GEO_BOARD_TANGENT_SLOPE",
                                explanation_ko=snap.summary_ko,
                                board_snapshot=snap,
                                numeric_value=slope,
                            )
                except Exception:
                    pass
        return None

    # ------------------------------------------------------------------
    # 4. 함수 평가 · 합성 · 역산 (f(x)=..., f(3)=?, f(g(2))=?, f(a)=10)
    # ------------------------------------------------------------------
    def _try_function_geo(
        self, q: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional[GeoMathResult]:
        defs: Dict[str, Tuple[str, GeoExprNode]] = {}
        for m in re.finditer(r"([fghpqr])\s*\(\s*([a-zA-Z])\s*\)\s*=\s*([^\n,?]+)", q):
            fname, vname = m.group(1), m.group(2)
            body = re.split(
                r"\$\$|\$|(?:\s+and\s+[fghpqr]\()|\bwhere\b|\bfor\s+(?:all|the)\b|\bif\s+|일\s*때|이고|이며|,\s*(?:what|find|and|then)",
                m.group(3),
                maxsplit=1,
                flags=re.I,
            )[0].strip(" .$;")
            try:
                node = parse_geo_expr(body)
                if len((node.variables() - {vname, "i", "pi", "e"})) <= 1:
                    defs[fname] = (vname, node)
            except Exception:
                continue
        if not defs:
            return None

        # A) 합성 함수 f(g(k))
        m_comp = re.search(r"([fghpqr])\s*\(\s*([fghpqr])\s*\(\s*(-?\d+(?:\.\d+)?)\s*\)\s*\)", q)
        if m_comp and m_comp.group(1) in defs and m_comp.group(2) in defs:
            f1, f2, x0 = m_comp.group(1), m_comp.group(2), float(m_comp.group(3))
            v2, n2 = defs[f2]
            v1, n1 = defs[f1]
            if not (n2.variables() - {v2, "i", "pi", "e"}) and not (n1.variables() - {v1, "i", "pi", "e"}):
                mid = n2.eval_real({v2: x0})
                if mid is not None:
                    val = n1.eval_real({v1: mid})
                    if val is not None:
                        ck = _match_unique_choice_value(val, choices)
                        if choices is None or ck is not None:
                            snap = GeoBoardSnapshot(
                                mode="1D_CURVE_ZOOM",
                                title=f"합성 함수 좌표 매핑 {f1}({f2}({x0:g}))",
                                summary_ko=f"{x0:g} -> {f2}({x0:g})={mid:g} -> {f1}({mid:g})={val:g}",
                                points=[(x0, mid, f"{f2}"), (mid, val, f"{f1}")],
                            )
                            return GeoMathResult(_fmt_num(val), ck, 0.96, "GEO_BOARD_FUNC_COMPOSITE", snap.summary_ko, snap, val)

        # B) 미지 매개변수 포함 함수: f(x) = x^2 + c, f(2) = 7 -> what is f(4)?
        for fname, (vname, node) in defs.items():
            extra_vars = sorted(node.variables() - {vname, "i", "pi", "e"})
            if len(extra_vars) == 1:
                pvar = extra_vars[0]
                m_cond = re.search(rf"{re.escape(fname)}\s*\(\s*(-?\d+(?:\.\d+)?)\s*\)\s*=\s*(-?\d+(?:\.\d+)?)", q)
                if m_cond:
                    xc, yc = float(m_cond.group(1)), float(m_cond.group(2))
                    p_roots, snap_p = self.board.solve_1d_curve_intersection(
                        node, GeoExprNode("num", yc), var=pvar, extra_env={vname: xc}
                    )
                    if len(p_roots) == 1:
                        pval = p_roots[0]
                        # 질문이 f(k)를 묻는지, pvar 자체를 묻는지 확인
                        calls = [
                            float(m.group(1))
                            for m in re.finditer(rf"{re.escape(fname)}\s*\(\s*(-?\d+(?:\.\d+)?)\s*\)", q)
                            if abs(float(m.group(1)) - xc) > 1e-9
                        ]
                        if calls:
                            val = node.eval_real({vname: calls[-1], pvar: pval})
                            if val is not None:
                                ck = _match_unique_choice_value(val, choices)
                                if choices is None or ck is not None:
                                    return GeoMathResult(_fmt_num(val), ck, 0.95, "GEO_BOARD_FUNC_PARAM", f"곡선 줌으로 {pvar}={pval:g} 결정 후 {fname}({calls[-1]:g})={val:g}", snap_p, val)
                        else:
                            ck = _match_unique_choice_value(pval, choices)
                            if choices is None or ck is not None:
                                return GeoMathResult(_fmt_num(pval), ck, 0.95, "GEO_BOARD_FUNC_PARAM", f"곡선 교점 줌으로 매개변수 {pvar}={pval:g} 도출", snap_p, pval)

            elif len(extra_vars) == 0:
                # C0) 복수 함수 호출 결합식 (예: "What is h(5) - h(3)?", "f(2) + f(4)")
                m_fexpr = re.search(
                    r"(?:what\s+is(?:\s+the\s+value\s+of)?|find(?:\s+the\s+value\s+of)?)\s+\$?([^?$\n]*?"
                    + rf"{re.escape(fname)}\s*\(\s*-?\d+(?:\.\d+)?\s*\)\s*[+\-*/]\s*[^?$\n]*"
                    + r")\$?",
                    q,
                    flags=re.I,
                )
                if m_fexpr:
                    raw_fe = m_fexpr.group(1).strip(" .,?")
                    def _sub_call(mc: re.Match) -> str:
                        fn_c, arg_c = mc.group(1), float(mc.group(2))
                        if fn_c in defs:
                            vn_c, nd_c = defs[fn_c]
                            ev_c = nd_c.eval_real({vn_c: arg_c})
                            if ev_c is not None:
                                return f"({ev_c})"
                        return mc.group(0)
                    replaced = re.sub(r"([fghpqr])\s*\(\s*(-?\d+(?:\.\d+)?)\s*\)", _sub_call, raw_fe)
                    try:
                        fe_node = parse_geo_expr(replaced)
                        if not (fe_node.variables() - {"i", "pi", "e"}):
                            val = fe_node.eval_real({})
                            if val is not None:
                                ck = _match_unique_choice_value(val, choices)
                                if choices is None or ck is not None:
                                    snap = GeoBoardSnapshot("1D_CURVE_ZOOM", f"다중 함수값 좌표 연산 ({raw_fe})", f"{raw_fe} = {replaced} = {val:g}")
                                    return GeoMathResult(_fmt_num(val), ck, 0.96, "GEO_BOARD_FUNC_EXPR", snap.summary_ko, snap, val)
                    except Exception:
                        pass

                # C) 단순 함수값 f(k) 또는 역산 f(a) = y0
                m_inv = re.search(rf"{re.escape(fname)}\s*\(\s*([a-zA-Z])\s*\)\s*=\s*(-?\d+(?:\.\d+)?)", q)
                if m_inv and m_inv.group(1) != vname:
                    y0 = float(m_inv.group(2))
                    roots, snap = self.board.solve_1d_curve_intersection(node, GeoExprNode("num", y0), var=vname)
                    if roots:
                        chosen_r = roots[0] if len(roots) == 1 else next((r for r in roots if _match_unique_choice_value(r, choices) is not None), None)
                        if chosen_r is not None:
                            ck = _match_unique_choice_value(chosen_r, choices)
                            if choices is None or ck is not None:
                                return GeoMathResult(_fmt_num(chosen_r), ck, 0.95, "GEO_BOARD_FUNC_INVERSE", snap.summary_ko, snap, chosen_r)

                calls = re.findall(rf"{re.escape(fname)}\s*\(\s*(-?\d+(?:\.\d+)?)\s*\)", q)
                if calls:
                    xk = float(calls[-1])
                    val = node.eval_real({vname: xk})
                    if val is not None:
                        ck = _match_unique_choice_value(val, choices)
                        if choices is None or ck is not None:
                            snap = GeoBoardSnapshot("1D_CURVE_ZOOM", f"함수 좌표 평가 {fname}({xk:g})", f"{fname}({xk:g}) = {val:g}", points=[(xk, val, f"{val:g}")])
                            return GeoMathResult(_fmt_num(val), ck, 0.95, "GEO_BOARD_FUNC_EVAL", snap.summary_ko, snap, val)
        return None

    # ------------------------------------------------------------------
    # 5. 2D 좌표 기하 (두 점 기울기·거리·중점·삼각형 이중벡터 면적·원 반지름)
    # ------------------------------------------------------------------
    def _try_2d_coordinate_geometry(
        self, q: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional[GeoMathResult]:
        pts: List[Tuple[float, float]] = []
        for m in re.finditer(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", q):
            pts.append((float(m.group(1)), float(m.group(2))))

        low = q.lower()
        # A) 삼각형/다각형 넓이 (기하 대수 2D 이중벡터 외적!)
        if len(pts) >= 3 and any(k in low for k in ("area of triangle", "area of the triangle", "삼각형의 넓이", "삼각형 넓이")):
            area = self.board.bivector_polygon_area(pts[:3])
            ck = _match_unique_choice_value(area, choices)
            if choices is None or ck is not None:
                snap = GeoBoardSnapshot(
                    mode="BIVECTOR_GEO",
                    title="기하 대수 2D 이중벡터 삼각형 넓이",
                    summary_ko=f"세 점 {pts[:3]}의 이중벡터 외적 넓이 = {area:g}",
                    points=[(x, y, f"P{i+1}") for i, (x, y) in enumerate(pts[:3])],
                )
                return GeoMathResult(_fmt_num(area), ck, 0.96, "GEO_BOARD_BIVECTOR_AREA", snap.summary_ko, snap, area)

        # B) 두 점 기울기 / 거리 / 중점 / 직선 방정식
        if len(pts) == 2:
            p1, p2 = pts[0], pts[1]
            if any(k in low for k in ("distance between", "length of", "두 점 사이의 거리", "선분의 길이")):
                dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                ck = _match_unique_choice_value(dist, choices)
                if choices is None or ck is not None:
                    snap = GeoBoardSnapshot("BIVECTOR_GEO", "2D 유클리드 거리", f"{p1}~{p2} 거리 = {dist:g}", points=[(p1[0], p1[1], "A"), (p2[0], p2[1], "B")])
                    return GeoMathResult(_fmt_num(dist), ck, 0.96, "GEO_BOARD_DISTANCE", snap.summary_ko, snap, dist)

            if any(k in low for k in ("midpoint", "중점")):
                mid = (0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]))
                ck = _match_unique_choice_pair([mid], choices)
                if choices is None or ck is not None:
                    snap = GeoBoardSnapshot("BIVECTOR_GEO", "2D 중점 좌표", f"{p1}~{p2} 중점 = {mid}", points=[(mid[0], mid[1], "M")])
                    return GeoMathResult(f"({mid[0]:g}, {mid[1]:g})", ck, 0.96, "GEO_BOARD_MIDPOINT", snap.summary_ko, snap)

            if any(k in low for k in ("slope of", "기울기")) and not any(k in low for k in ("perpendicular", "수직")):
                ln = self.board.line_from_two_points(p1, p2)
                if ln is not None:
                    slope = ln[0]
                    ck = _match_unique_choice_value(slope, choices)
                    if choices is None or ck is not None:
                        snap = GeoBoardSnapshot("BIVECTOR_GEO", "2D 직선 기울기", f"{p1}~{p2} 기울기 Δy/Δx = {slope:g}", points=[(p1[0], p1[1], "A"), (p2[0], p2[1], "B")])
                        return GeoMathResult(_fmt_num(slope), ck, 0.95, "GEO_BOARD_SLOPE", snap.summary_ko, snap, slope)

            if choices and any(k in low for k in ("equation of the line", "equation of line", "linear function", "직선의 방정식")):
                ln = self.board.line_from_two_points(p1, p2)
                if ln is not None:
                    m_sl, b_int = ln
                    matched: List[Tuple[str, str]] = []
                    for ch in choices:
                        ck = str(ch.get("key") or "").strip().upper()
                        ct = str(ch.get("text") or "").strip()
                        rhs = re.sub(r"^(?:y|f\s*\(\s*x\s*\))\s*=\s*", "", ct, flags=re.I).strip()
                        try:
                            cn = parse_geo_expr(rhs)
                            y1, y2 = cn.eval_real({"x": p1[0]}), cn.eval_real({"x": p2[0]})
                            if y1 is not None and y2 is not None and abs(y1 - p1[1]) < 1e-4 and abs(y2 - p2[1]) < 1e-4:
                                matched.append((ck, ct))
                        except Exception:
                            continue
                    if len(matched) == 1:
                        ck, ct = matched[0]
                        snap = GeoBoardSnapshot("BIVECTOR_GEO", "두 점 직선 적합", f"{p1}, {p2} -> y = {m_sl:g}x + {b_int:g}")
                        return GeoMathResult(ct, ck, 0.95, "GEO_BOARD_LINE_FIT", snap.summary_ko, snap)

        # C) 원의 방정식: (x - h)^2 + (y - k)^2 = R2 -> 반지름 / 중심
        m_cir = re.search(
            r"\(\s*x\s*([+\-])\s*(\d+(?:\.\d+)?)\s*\)\s*\^2\s*\+\s*\(\s*y\s*([+\-])\s*(\d+(?:\.\d+)?)\s*\)\s*\^2\s*=\s*(\d+(?:\.\d+)?)",
            normalize_math_text(q),
        )
        if m_cir:
            h = -float(m_cir.group(2)) if m_cir.group(1) == "+" else float(m_cir.group(2))
            k = -float(m_cir.group(4)) if m_cir.group(3) == "+" else float(m_cir.group(4))
            r2 = float(m_cir.group(5))
            rad = math.sqrt(max(0.0, r2))
            if any(w in low for w in ("radius", "반지름")):
                ck = _match_unique_choice_value(rad, choices)
                if choices is None or ck is not None:
                    snap = GeoBoardSnapshot("BIVECTOR_GEO", "원의 기하 반지름", f"중심 ({h:g},{k:g}), 반지름 r = {rad:g}", points=[(h, k, "Center")])
                    return GeoMathResult(_fmt_num(rad), ck, 0.96, "GEO_BOARD_CIRCLE_RADIUS", snap.summary_ko, snap, rad)
            if any(w in low for w in ("diameter", "지름")):
                diam = 2.0 * rad
                ck = _match_unique_choice_value(diam, choices)
                if choices is None or ck is not None:
                    snap = GeoBoardSnapshot("BIVECTOR_GEO", "원의 기하 지름", f"지름 2r = {diam:g}", points=[(h, k, "Center")])
                    return GeoMathResult(_fmt_num(diam), ck, 0.96, "GEO_BOARD_CIRCLE_DIAMETER", snap.summary_ko, snap, diam)
            if any(w in low for w in ("center", "중심")):
                ck = _match_unique_choice_pair([(h, k)], choices)
                if choices is None or ck is not None:
                    snap = GeoBoardSnapshot("BIVECTOR_GEO", "원의 중심 좌표", f"중심 = ({h:g}, {k:g})", points=[(h, k, "Center")])
                    return GeoMathResult(f"({h:g}, {k:g})", ck, 0.96, "GEO_BOARD_CIRCLE_CENTER", snap.summary_ko, snap)

        # D) 원점 또는 특정 점을 지나고 기울기가 m인 직선 위의 점 탐색
        if choices and any(k in low for k in ("passes through the origin", "through the origin", "원점을 지나")):
            m_sl = re.search(r"(?:slope\s+of|기울기가?)\s*\$?(-?\d+(?:\.\d+)?(?:/\d+)?|\\frac\{[^}]+\}\{[^}]+\})\$?", q, flags=re.I)
            if m_sl:
                mv = _parse_choice_value(m_sl.group(1))
                if mv is not None and abs(mv.imag) < 1e-7:
                    slope = float(mv.real)
                    matched_pts: List[Tuple[str, str, Tuple[float, float]]] = []
                    for ch in choices:
                        ck = str(ch.get("key") or "").strip().upper()
                        ct = str(ch.get("text") or "").strip()
                        pr = _parse_choice_pair(ct)
                        if pr is not None and abs(pr[1] - slope * pr[0]) < 1e-5 * max(1.0, abs(pr[1])):
                            matched_pts.append((ck, ct, pr))
                    if len(matched_pts) == 1:
                        ck, ct, pr = matched_pts[0]
                        snap = GeoBoardSnapshot("BIVECTOR_GEO", "원점 직선 위 좌표 판별", f"y = {slope:g}x 위 점 {pr} 일치", points=[(0.0, 0.0, "O"), (pr[0], pr[1], "P")])
                        return GeoMathResult(ct, ck, 0.96, "GEO_BOARD_POINT_ON_LINE", snap.summary_ko, snap)

        # E) 점 (k, y0)에서 두 직선 Ax+By+C=0에 이르는 수직 거리가 같도록 하는 미지수 k 탐색
        m_ptv = re.search(r"점\s*\(\s*([a-zA-Z])\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", q)
        if m_ptv and any(k in q for k in ("거리가 같", "이르는 거리")):
            pvar, py0 = m_ptv.group(1), float(m_ptv.group(2))
            lines = re.findall(r"([+\-]?\d*x\s*[+\-]\s*\d*y\s*[+\-]\s*\d+)\s*=\s*0", q.replace(" ", ""))
            if len(lines) == 2:
                try:
                    n1 = parse_geo_expr(lines[0])
                    n2 = parse_geo_expr(lines[1])
                    # 법선 크기 ||(A,B)||를 좌표계 차분으로 측정
                    a1 = (n1.eval_real({"x": 1.0, "y": 0.0}) or 0.0) - (n1.eval_real({"x": 0.0, "y": 0.0}) or 0.0)
                    b1 = (n1.eval_real({"x": 0.0, "y": 1.0}) or 0.0) - (n1.eval_real({"x": 0.0, "y": 0.0}) or 0.0)
                    a2 = (n2.eval_real({"x": 1.0, "y": 0.0}) or 0.0) - (n2.eval_real({"x": 0.0, "y": 0.0}) or 0.0)
                    b2 = (n2.eval_real({"x": 0.0, "y": 1.0}) or 0.0) - (n2.eval_real({"x": 0.0, "y": 0.0}) or 0.0)
                    d1_norm, d2_norm = math.hypot(a1, b1), math.hypot(a2, b2)
                    if d1_norm > 1e-9 and d2_norm > 1e-9:
                        c1 = n1.eval_real({"x": 0.0, "y": 0.0}) or 0.0
                        c2 = n2.eval_real({"x": 0.0, "y": 0.0}) or 0.0
                        lhs_e = parse_geo_expr(f"abs(({a1})*{pvar} + ({b1*py0 + c1})) / ({d1_norm})")
                        rhs_e = parse_geo_expr(f"abs(({a2})*{pvar} + ({b2*py0 + c2})) / ({d2_norm})")
                        roots, snap = self.board.solve_1d_curve_intersection(lhs_e, rhs_e, var=pvar)
                        if roots:
                            val = sum(roots) if ("합" in q) else roots[0]
                            ck = _match_unique_choice_value(val, choices)
                            if choices is None or ck is not None:
                                return GeoMathResult(_fmt_num(val), ck, 0.96, "GEO_BOARD_EQUIDISTANT_LINES", f"두 직선 수직거리 교점 {roots} -> {val:g}", snap, val)
                except Exception:
                    pass

        # F) 원 일반형 x^2+y^2+Dx+Ey+F=0 과 직선 Ax+By+k=0 의 서로 다른 두 교점 정수 k 개수
        m_gc = re.search(r"x\^?2\s*\+\s*y\^?2\s*([+\-]\s*\d*x)?\s*([+\-]\s*\d*y)?\s*([+\-]\s*\d+)?\s*=\s*0", q.replace(" ", ""))
        m_gl = re.search(r"([+\-]?\d+)x\s*([+\-]\s*\d+)y\s*\+\s*([a-zA-Z])\s*=\s*0", q.replace(" ", ""))
        if m_gc and m_gl and ("서로 다른 두 점" in q) and ("정수" in q and "개수" in q):
            try:
                def _coef(tok: Optional[str], var: str) -> float:
                    if not tok:
                        return 0.0
                    t = tok.replace(var, "").strip()
                    if t in ("", "+"):
                        return 1.0
                    if t == "-":
                        return -1.0
                    return float(t)
                D = _coef(m_gc.group(1), "x")
                E = _coef(m_gc.group(2), "y")
                F = float(m_gc.group(3)) if m_gc.group(3) else 0.0
                cx, cy = -D / 2.0, -E / 2.0
                r2 = cx * cx + cy * cy - F
                if r2 > 0:
                    rad = math.sqrt(r2)
                    A, B = float(m_gl.group(1)), float(m_gl.group(2))
                    norm = math.hypot(A, B)
                    # |A*cx + B*cy + k| < rad * norm  =>  center_k - span < k < center_k + span
                    base = -(A * cx + B * cy)
                    span = rad * norm
                    lo = math.floor(base - span) + 1
                    hi = math.ceil(base + span) - 1
                    cnt = max(0, hi - lo + 1)
                    ck = _match_unique_choice_value(cnt, choices)
                    if choices is None or ck is not None:
                        snap = GeoBoardSnapshot("BIVECTOR_GEO", "원-직선 두 교점 기하 범위", f"중심({cx:g},{cy:g}) r={rad:g}, {base-span:.3g} < k < {base+span:.3g} -> 정수 {cnt}개", points=[(cx, cy, "Center")])
                        return GeoMathResult(str(cnt), ck, 0.96, "GEO_BOARD_CIRCLE_SECANT", snap.summary_ko, snap, float(cnt))
            except Exception:
                pass

        return None

    # ------------------------------------------------------------------
    # 5.5. 1D 부등식 수직선 영역 판별 (3x - 5 >= 4x - 3 등)
    # ------------------------------------------------------------------
    def _try_1d_inequality(
        self, q: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional[GeoMathResult]:
        if not choices:
            return None
        s_norm = q.replace(r"\geq", ">=").replace(r"\ge", ">=").replace(r"\leq", "<=").replace(r"\le", "<=").replace("≥", ">=").replace("≤", "<=")
        m_ineq = re.search(r"\$([^$]+?)(>=|<=|>|<)([^$]+?)\$", s_norm)
        if not m_ineq:
            m_ineq = re.search(r"([A-Za-z0-9\(\)\+\-\*/\^\.\s]+?)(>=|<=|>|<)([A-Za-z0-9\(\)\+\-\*/\^\.\s]+?)(?:[?.,\n]|$)", s_norm)
        if not m_ineq:
            return None
        l_raw, op, r_raw = m_ineq.group(1).strip(), m_ineq.group(2), m_ineq.group(3).strip()
        try:
            ln = parse_geo_expr(l_raw)
            rn = parse_geo_expr(r_raw)
        except Exception:
            return None
        vs = (ln.variables() | rn.variables()) - {"i", "pi", "e"}
        if len(vs) != 1 or any(len(v) > 1 for v in vs):
            return None
        var = next(iter(vs))
        want_not = bool(re.search(r"\bNOT\b|아닌\s*것|만족하지\s*않", q))

        matched: List[Tuple[str, str]] = []
        for ch in choices:
            ck = str(ch.get("key") or "").strip().upper()
            ct = str(ch.get("text") or "").strip()
            cv = _parse_choice_value(ct)
            if cv is None or abs(cv.imag) > 1e-7:
                continue
            lv = ln.eval_real({var: cv.real})
            rv = rn.eval_real({var: cv.real})
            if lv is None or rv is None:
                continue
            holds = (
                (lv >= rv - 1e-9) if op == ">=" else
                (lv <= rv + 1e-9) if op == "<=" else
                (lv > rv + 1e-9) if op == ">" else
                (lv < rv - 1e-9)
            )
            if (not holds) if want_not else holds:
                matched.append((ck, ct))

        if len(matched) == 1:
            ck, ct = matched[0]
            mode_txt = "영역 밖(NOT)" if want_not else "영역 안"
            snap = GeoBoardSnapshot("1D_INEQUALITY", f"1D 수직선 부등식 영역 ({l_raw} {op} {r_raw})", f"수직선 위 선지 좌표 검증 결과 유일한 {mode_txt} 점 = {ck}({ct})")
            return GeoMathResult(ct, ck, 0.96, "GEO_BOARD_1D_INEQUALITY", snap.summary_ko, snap)
        return None

    # ------------------------------------------------------------------
    # 5.8. 1D 수식 모델 해석 (일차 변화율 · 포물선 착지/최댓값 정점 · 등차수열 공차)
    # ------------------------------------------------------------------
    def _try_1d_model_analysis(
        self,
        q: str,
        eqs: Sequence[Tuple[GeoExprNode, GeoExprNode, str]],
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[GeoMathResult]:
        low = q.lower()

        # A) 등차수열 직선 기울기(공차): a5 - a3 = 12 -> d = 12 / (5 - 3) = 6
        if "등차수열" in q or "arithmetic sequence" in low:
            m_diff = re.search(r"a_?\{?(\d+)\}?\s*[-−–]\s*a_?\{?(\d+)\}?\s*=\s*(-?\d+(?:\.\d+)?)", q)
            if m_diff and any(k in q for k in ("공차", "common difference")):
                i1, i2, dv = int(m_diff.group(1)), int(m_diff.group(2)), float(m_diff.group(3))
                if i1 != i2:
                    d_val = dv / (i1 - i2)
                    ck = _match_unique_choice_value(d_val, choices)
                    if choices is None or ck is not None:
                        snap = GeoBoardSnapshot("1D_CURVE_ZOOM", "등차수열 직선 공차 기울기", f"(a{i1}-a{i2})/({i1}-{i2}) = {d_val:g}")
                        return GeoMathResult(_fmt_num(d_val), ck, 0.96, "GEO_BOARD_ARITH_SLOPE", snap.summary_ko, snap, d_val)

        # B) 2변수 함수 모델 y = f(x)의 변화율(기울기) / 착지(양의 영점) / 최대·최소 정점
        for el, er, raw in eqs:
            if el.kind == "var" and len((er.variables() - {"i", "pi", "e"})) == 1:
                dep, rhs = str(el.value), er
            elif er.kind == "var" and len((el.variables() - {"i", "pi", "e"})) == 1:
                dep, rhs = str(er.value), el
            else:
                continue
            indep = next(iter(rhs.variables() - {"i", "pi", "e"}))
            if dep == indep:
                continue

            # B1) 단위 1 증가당 변화량 (기울기 = 일정 접선 기울기 확인!)
            if any(k in low for k in ("increase of 1", "increases by 1", "each additional", "per year", "per hour", "estimated increase", "1 증가할 때")):
                s1, snap1 = self.board.compute_tangent_slope(rhs, indep, 1.0)
                s2, _ = self.board.compute_tangent_slope(rhs, indep, 5.0)
                if s1 is not None and s2 is not None and abs(s1 - s2) < 1e-4:
                    ck = _match_unique_choice_value(s1, choices)
                    if choices is None or ck is not None:
                        return GeoMathResult(_fmt_num(s1), ck, 0.95, "GEO_BOARD_MODEL_SLOPE", f"선형 모델 '{raw}'의 단위 변화율(접선 기울기) = {s1:g}", snap1, s1)

            # B2) 지면 착지 / 0 도달 시간 (예: h = -4.9t^2 + 25t, hit the ground -> t > 0 영점!)
            if any(k in low for k in ("hit the ground", "hits the ground", "reach the ground", "reaches the ground", "지면", "땅에 떨어")):
                roots, snap = self.board.solve_1d_curve_intersection(rhs, GeoExprNode("num", 0.0), var=indep)
                pos_roots = [r for r in roots if r > 1e-4]
                if len(pos_roots) == 1:
                    r0 = pos_roots[0]
                    # "approximately" 문항의 경우 선지 중 최근접값(오차 5% 이내) 허용
                    tol = 0.04 if ("approximately" in low or "약" in q) else 1e-3
                    ck = _match_unique_choice_value(r0, choices, tol=tol)
                    if choices is None or ck is not None:
                        return GeoMathResult(_fmt_num(r0), ck, 0.95, "GEO_BOARD_MODEL_ZERO", f"궤적 곡선 '{raw}'의 지면 교점 {indep} = {r0:.4g}", snap, r0)

            # B3) 최대 높이 / 최댓값 / 최솟값 정점 현미경 줌
            want_max = any(k in low for k in ("maximum height", "maximum value", "greatest value", "최댓값", "최대 높이"))
            want_min = any(k in low for k in ("minimum value", "least value", "최솟값", "최소 높이"))
            if want_max or want_min:
                ext, snap = self.board.find_1d_extremum_zoom(rhs, var=indep, mode="max" if want_max else "min")
                if ext is not None:
                    x_star, y_star = ext
                    ask_x = any(k in low for k in ("after how many", "at what value of", "when does", "몇 초 후", f"value of {indep}"))
                    val = x_star if ask_x else y_star
                    tol = 0.03 if ("approximately" in low or "약" in q) else 1e-3
                    ck = _match_unique_choice_value(val, choices, tol=tol)
                    if choices is None or ck is not None:
                        return GeoMathResult(_fmt_num(val), ck, 0.95, "GEO_BOARD_1D_EXTREMUM", f"1D 곡선 정점 줌 ({raw}) -> ({x_star:g}, {y_star:g})", snap, val)
        return None

    # ------------------------------------------------------------------
    # 6. 2D 연립방정식 사분트리 줌 (선형 + 비선형)
    # ------------------------------------------------------------------
    def _try_2d_system(
        self,
        q: str,
        eqs: Sequence[Tuple[GeoExprNode, GeoExprNode, str]],
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[GeoMathResult]:
        if len(eqs) < 2:
            return None
        # 공통 2변수를 가진 등식 쌍 탐색
        for i in range(len(eqs)):
            for j in range(i + 1, len(eqs)):
                l1, r1, raw1 = eqs[i]
                l2, r2, raw2 = eqs[j]
                vset = (l1.variables() | r1.variables() | l2.variables() | r2.variables()) - {"i", "pi", "e"}
                if len(vset) != 2:
                    continue
                v1, v2 = sorted(vset)
                # (x, y) 순서 우선
                if vset == {"x", "y"}:
                    v1, v2 = "x", "y"
                sols, snap = self.board.solve_2d_system_zoom(l1, r1, l2, r2, v1, v2)
                if not sols:
                    continue

                # 1) 선지가 좌표쌍 `(x, y)` 형태인 경우
                ck_pair = _match_unique_choice_pair(sols, choices)
                if ck_pair is not None:
                    return GeoMathResult(f"({sols[0][0]:g}, {sols[0][1]:g})", ck_pair, 0.96, "GEO_BOARD_2D_SYSTEM", snap.summary_ko, snap)

                # 2) 목표 식 (`x+y`, `2x-y`, `x`, `y`, `xy`) 평가
                tgt = _extract_target_expr(q, vset)
                if tgt is not None:
                    tnode, traw = tgt
                    vals = [tnode.eval_real({v1: sx, v2: sy}) for sx, sy in sols]
                    vals = [v for v in vals if v is not None]
                    if vals:
                        # 제약조건 (`x > 0`, `y > 0`) 필터링
                        if re.search(rf"\b{v1}\s*>\s*0\b", q):
                            f_sols = [(sx, sy) for sx, sy in sols if sx > 1e-6]
                            if f_sols:
                                vals = [tnode.eval_real({v1: sx, v2: sy}) for sx, sy in f_sols if tnode.eval_real({v1: sx, v2: sy}) is not None]
                        if len(vals) == 1:
                            val = vals[0]
                            ck = _match_unique_choice_value(val, choices)
                            if choices is None or ck is not None:
                                return GeoMathResult(_fmt_num(val), ck, 0.96, "GEO_BOARD_2D_SYSTEM", f"2D 사분트리 교점 줌 ({raw1}; {raw2}) -> {traw} = {val:g}", snap, val)
                        elif choices:
                            # 다중 해 중 선지에 유일하게 존재하는 값 (예: "one possible value of x")
                            uniq_hits = {ck for v in vals for ck in [_match_unique_choice_value(v, choices)] if ck is not None}
                            if len(uniq_hits) == 1:
                                ck = next(iter(uniq_hits))
                                return GeoMathResult(ck, ck, 0.94, "GEO_BOARD_2D_SYSTEM", f"2D 비선형 교점 줌 -> 유일 선지 {ck} 일치", snap)
        return None

    # ------------------------------------------------------------------
    # 7. 2변수 불변 제약 곡선 (예: if a/b = 2, what is 4b/a?)
    # ------------------------------------------------------------------
    def _try_2var_invariant(
        self,
        q: str,
        eqs: Sequence[Tuple[GeoExprNode, GeoExprNode, str]],
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[GeoMathResult]:
        if len(eqs) != 1:
            return None
        el, er, raw = eqs[0]
        vset = (el.variables() | er.variables()) - {"i", "pi", "e"}
        if len(vset) != 2:
            return None
        tgt = _extract_target_expr(q, vset)
        if tgt is None:
            return None
        tnode, traw = tgt
        val, snap = self.board.solve_invariant_on_constraint(el, er, tnode)
        if val is not None:
            ck = _match_unique_choice_value(val, choices)
            if choices is None or ck is not None:
                return GeoMathResult(_fmt_num(val), ck, 0.95, "GEO_BOARD_2VAR_INVARIANT", f"제약 곡선 '{raw}' 위 불변량 {traw} = {val:g}", snap, val)
        return None

    # ------------------------------------------------------------------
    # 8. 1D 곡선 교점 현미경 줌 (방정식: L(x) = R(x))
    # ------------------------------------------------------------------
    def _try_1d_equation(
        self,
        q: str,
        eqs: Sequence[Tuple[GeoExprNode, GeoExprNode, str]],
        choices: Optional[Sequence[Dict[str, Any]]],
    ) -> Optional[GeoMathResult]:
        eq_1d = [e for e in eqs if len((e[0].variables() | e[1].variables()) - {"i", "pi", "e"}) == 1]
        if not eq_1d:
            return None
        el, er, raw = eq_1d[0]
        var = next(iter((el.variables() | er.variables()) - {"i", "pi", "e"}))
        roots, snap = self.board.solve_1d_curve_intersection(el, er, var=var)
        if not roots:
            # 1D 곡선 두 지형이 전혀 교차하지 않음 -> 선지에 "no such value" / "no solution" / "해가 없다" 존재 시 채택!
            if choices:
                min_gap = float("inf")
                for xi in range(-40, 41):
                    lv = el.eval_real({var: float(xi) * 0.5})
                    rv = er.eval_real({var: float(xi) * 0.5})
                    if lv is not None and rv is not None:
                        min_gap = min(min_gap, abs(lv - rv))
                if min_gap > 0.15 and math.isfinite(min_gap):
                    no_sol_hits = [
                        (str(ch.get("key") or "").strip().upper(), str(ch.get("text") or "").strip())
                        for ch in choices
                        if re.search(r"no\s+such\s+value|no\s+(?:real\s+)?solution|none\s+of|해가\s*없", str(ch.get("text") or ""), flags=re.I)
                    ]
                    if len(no_sol_hits) == 1:
                        ck, ct = no_sol_hits[0]
                        return GeoMathResult(ct, ck, 0.95, "GEO_BOARD_1D_NO_ROOT", f"곡선 '{raw}'의 최소 간격={min_gap:.3g} > 0으로 교점 없음(해 없음)", snap)
            return None

        low = q.lower()
        # 제약 필터 (x > k, x < k, positive, negative)
        m_gt = re.search(rf"\b{re.escape(var)}\s*>\s*(-?\d+(?:\.\d+)?)", q)
        m_lt = re.search(rf"\b{re.escape(var)}\s*<\s*(-?\d+(?:\.\d+)?)", q)
        filt = list(roots)
        if m_gt:
            filt = [r for r in filt if r > float(m_gt.group(1)) + 1e-6]
        if m_lt:
            filt = [r for r in filt if r < float(m_lt.group(1)) - 1e-6]
        if any(k in low for k in ("positive solution", "positive value", "양수", "양의 실근")) and not m_lt:
            pos = [r for r in filt if r > 1e-6]
            if pos:
                filt = pos
        if any(k in low for k in ("negative solution", "negative value", "음수", "음의 실근")) and not m_gt:
            neg = [r for r in filt if r < -1e-6]
            if neg:
                filt = neg
        if not filt:
            filt = roots

        # 합 / 곱 / 최댓값 / 최솟값 질문 처리
        if any(k in low for k in ("sum of the solutions", "sum of all solutions", "sum of all values", "모든 근의 합", "두 근의 합")):
            val = sum(filt)
            ck = _match_unique_choice_value(val, choices)
            if choices is None or ck is not None:
                return GeoMathResult(_fmt_num(val), ck, 0.96, "GEO_BOARD_1D_ROOT_SUM", f"곡선 교점 {filt}의 합 = {val:g}", snap, val)
        if any(k in low for k in ("product of the solutions", "product of all", "두 근의 곱", "모든 근의 곱")):
            prod = 1.0
            for r in filt:
                prod *= r
            ck = _match_unique_choice_value(prod, choices)
            if choices is None or ck is not None:
                return GeoMathResult(_fmt_num(prod), ck, 0.96, "GEO_BOARD_1D_ROOT_PROD", f"곡선 교점 {filt}의 곱 = {prod:g}", snap, prod)

        # 목표 식 (`what is 3x + 2?`) 우선 평가
        tgt = _extract_target_expr(q, {var})
        if tgt is not None:
            tnode, traw = tgt
            vals = [tnode.eval_real({var: r}) for r in filt if tnode.eval_real({var: r}) is not None]
        else:
            # 단순 점 지정(`x = 3에서의 ...`)을 방정식 해로 오인해 동어반복 출력하는 버그 차단!
            if (el.kind == "var" and er.kind == "num") or (er.kind == "var" and el.kind == "num"):
                return None
            traw = var
            vals = filt

        if len(vals) == 1:
            val = vals[0]
            ck = _match_unique_choice_value(val, choices)
            if choices is None or ck is not None:
                return GeoMathResult(_fmt_num(val), ck, 0.96, "GEO_BOARD_1D_ZOOM", f"1D 곡선 교점 줌 ({raw}) -> {traw} = {val:g}", snap, val)
        elif vals and choices:
            # 다중 해 집합 선지(`0 and 4`) 최우선 매칭!
            ck_set = _match_unique_choice_set(vals, choices)
            if ck_set is not None:
                return GeoMathResult(f"{[round(v, 4) for v in vals]}", ck_set, 0.96, "GEO_BOARD_1D_ROOT_SET", f"1D 곡선 교점 전체 집합 {[round(v, 4) for v in vals]} 일치", snap)
            # "all possible values" / "모든 근"을 물었는데 다중 해 선지가 없으면 단일 해 오답 방지 위해 정직 기권!
            if any(k in low for k in ("all the possible", "all possible", "all values", "모든 실수", "모든 근")):
                return None
            uniq_hits = {ck for v in vals for ck in [_match_unique_choice_value(v, choices)] if ck is not None}
            if len(uniq_hits) == 1:
                ck = next(iter(uniq_hits))
                return GeoMathResult(ck, ck, 0.94, "GEO_BOARD_1D_ZOOM", f"1D 곡선 교점 {[round(r,4) for r in filt]} -> 유일 선지 {ck} 일치", snap)
        return None

    # ------------------------------------------------------------------
    # 9. 순수 기하 수치·복소 입자 직접 평가 (예: (3+2i)(1-i), 2^5 + 3*4)
    # ------------------------------------------------------------------
    def _try_direct_particle_eval(
        self, q: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional[GeoMathResult]:
        cands: List[str] = [m.group(1).strip() for m in re.finditer(r"\$([^$=]+)\$", q)]
        if not cands and len(q) <= 60 and not re.search(r"[가-힣]{3,}", q) and "=" not in q:
            cands.append(q.rstrip("?=. "))
        for raw in cands:
            if not re.search(r"[+\-*/^]|\\frac|\\sqrt", raw):
                continue
            try:
                node = parse_geo_expr(raw)
                if node.variables() - {"i", "pi", "e"}:
                    continue
                p = node.eval_particle({})
                if math.isfinite(p.coord.real) and math.isfinite(p.coord.imag):
                    ck = _match_unique_choice_value(p.coord, choices)
                    if choices is None or ck is not None:
                        snap = GeoBoardSnapshot(
                            mode="1D_CURVE_ZOOM",
                            title="무한 오선지 로그-위상 입자 연산",
                            summary_ko=f"'{raw}' -> 좌표 {_fmt_num(p.coord)} (로그 옥타브={p.log_octave:.2f}, 회전자 각도={math.degrees(math.atan2(p.rotor_phase.imag, p.rotor_phase.real)):.1f}°)",
                            points=[(p.coord.real, p.coord.imag, _fmt_num(p.coord))],
                        )
                        return GeoMathResult(_fmt_num(p.coord), ck, 0.95, "GEO_STAFF_PARTICLE_EVAL", snap.summary_ko, snap, p.coord)
            except Exception:
                continue
        return None
