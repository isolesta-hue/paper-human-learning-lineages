r"""Step 5.7A: 무한 오선지 로그-위상 입자(`InfiniteStaffParticle`) & 연속 확대 바둑판(`ContinuousGoBoard`).

사용자 4대 비유 + 수학(기하 대수·대칭 이동)·과학(차원 해석·장 이론)·AI 공학(Log-Phase 표현·Coarse-to-Fine Zoom)의 순수 통합 구현:
  - **외부 계산기 `eval()` / `sympy` 0%**: 모든 사칙·거듭제곱·복소 연산이
    ① 수직선 점 이동 (`geo_translate`),
    ② 무한 오선지 로그-옥타브 이동 + 기하 대수 회전자 각도 합 (`geo_area_scale`),
    ③ 드무아브르 나선 스케일링 (`geo_power_rotor`),
    ④ 단위원 좌표 투영 (`geo_unit_circle`),
    ⑤ 원점 유클리드 거리 (`geo_abs_distance`) 라는 5대 순수 기하 프리미티브 위에서 실행된다.
  - **방정식·연립방정식·동치·미적분**:
    - 1D 방정식: 두 곡선 $L(x), R(x)$의 간격 에너지 $E(x)=|L(x)-R(x)|$를 12단계 `10×` 현미경 줌인으로 탐색.
    - 2D 연립(선형+비선형): 2D 좌표판 에너지 지형 $E(x,y)=|F_1|+|F_2|$의 사분트리(Quadtree) 확대 줌으로 교점 포착.
    - 대수/복소 동치: 두 식이 좌표계 위에 그리는 파동 지형을 다점·복소 프로브로 중첩 비교.
    - 미분/적분: 곡선 확대 접선 기울기 & 곡선 아래 격자 넓이 누적.
    - 2D 기하: 기하 대수 이중벡터(Bivector) 외적 면적, 거리, 중점, 원, 직선 수직/평행.
"""

from __future__ import annotations

import cmath
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple


# ======================================================================
# 1. 무한 오선지 로그-위상 입자 (비유 2 + 비유 3 + 기하 대수 회전자 + 차원 해석)
# ======================================================================


@dataclass(frozen=True)
class InfiniteStaffParticle:
    """무한 연속 좌표계 위의 숫자·복소수·물리량 입자.

    - `coord`: 2D 복소 좌표 (실수축 x, 허수축 y)
    - `log_octave`: 상·하한이 없는 무한 오선지 위의 옥타브 높이 `log2(|coord|)` (`-inf` for 0)
    - `rotor_phase`: 기하 대수 2D 회전자 `coord / |coord|` (`+1=0°`, `i=90°`, `-1=180°`, `-i=270°`)
    - `units`: 물리 차원 지수 벡터 (예: 속도 `{"m": 1, "s": -1}`)
    """

    coord: complex
    log_octave: float
    rotor_phase: complex
    units: Tuple[Tuple[str, int], ...] = ()

    @classmethod
    def from_coord(cls, val: complex, units: Optional[Dict[str, int]] = None) -> "InfiniteStaffParticle":
        c = complex(val)
        if abs(c.imag) < 1e-12:
            c = complex(c.real, 0.0)
        mag = abs(c)
        if mag < 1e-300:
            log_oct = float("-inf")
            rotor = complex(1.0, 0.0)
            c = complex(0.0, 0.0)
        else:
            log_oct = math.log2(mag)
            rotor = c / mag
        u_clean = tuple(sorted((k, int(v)) for k, v in (units or {}).items() if int(v) != 0))
        return cls(coord=c, log_octave=log_oct, rotor_phase=rotor, units=u_clean)

    @classmethod
    def from_staff(cls, log_octave: float, rotor_phase: complex, units: Optional[Dict[str, int]] = None) -> "InfiniteStaffParticle":
        if not math.isfinite(log_octave) or log_octave < -900.0:
            return cls.from_coord(0.0, units)
        if log_octave > 900.0:
            raise OverflowError("InfiniteStaff octave overflow (> 2^900)")
        mag = math.pow(2.0, log_octave)
        rm = abs(rotor_phase)
        rp = (rotor_phase / rm) if rm > 1e-15 else complex(1.0, 0.0)
        return cls.from_coord(mag * rp, units)

    @property
    def is_real(self) -> bool:
        return abs(self.coord.imag) < 1e-9

    @property
    def real(self) -> float:
        return float(self.coord.real)

    def unit_dict(self) -> Dict[str, int]:
        return dict(self.units)


def _merge_units(u1: Dict[str, int], u2: Dict[str, int], sign: int = 1) -> Dict[str, int]:
    out = dict(u1)
    for k, v in u2.items():
        nv = out.get(k, 0) + sign * v
        if nv == 0:
            out.pop(k, None)
        else:
            out[k] = nv
    return out


def geo_translate(a: InfiniteStaffParticle, b: InfiniteStaffParticle, subtract: bool = False) -> InfiniteStaffParticle:
    """기하 프리미티브 1: 좌표계 점의 평행 이동 (`+` / `-`)."""
    if a.units and b.units and a.units != b.units:
        raise ValueError(f"물리 단위 불일치(덧셈/뺄셈 불가): {dict(a.units)} vs {dict(b.units)}")
    units = dict(a.units or b.units)
    dx = -b.coord.real if subtract else b.coord.real
    dy = -b.coord.imag if subtract else b.coord.imag
    return InfiniteStaffParticle.from_coord(complex(a.coord.real + dx, a.coord.imag + dy), units)


def geo_area_scale(a: InfiniteStaffParticle, b: InfiniteStaffParticle, divide: bool = False) -> InfiniteStaffParticle:
    """기하 프리미티브 2: 2D 직사각형 면적 팽창/분할 = 무한 오선지 로그-옥타브 이동 + 회전자 각도 합성 (`×` / `÷`)."""
    if divide:
        if abs(b.coord) < 1e-15:
            raise ZeroDivisionError("좌표 면적 분할 오류: 밑변 길이 0")
        if abs(a.coord) < 1e-300:
            return InfiniteStaffParticle.from_coord(0.0, _merge_units(a.unit_dict(), b.unit_dict(), sign=-1))
        new_oct = a.log_octave - b.log_octave
        new_rotor = a.rotor_phase * b.rotor_phase.conjugate()
        return InfiniteStaffParticle.from_staff(new_oct, new_rotor, _merge_units(a.unit_dict(), b.unit_dict(), sign=-1))

    if abs(a.coord) < 1e-300 or abs(b.coord) < 1e-300:
        return InfiniteStaffParticle.from_coord(0.0, _merge_units(a.unit_dict(), b.unit_dict(), sign=1))
    new_oct = a.log_octave + b.log_octave
    new_rotor = a.rotor_phase * b.rotor_phase
    return InfiniteStaffParticle.from_staff(new_oct, new_rotor, _merge_units(a.unit_dict(), b.unit_dict(), sign=1))


def geo_power_rotor(a: InfiniteStaffParticle, exponent: InfiniteStaffParticle) -> InfiniteStaffParticle:
    """기하 프리미티브 3: 드무아브르 기하 나선 변환 (옥타브 배율 + 회전자 위상 배수)."""
    if not exponent.is_real:
        # 복소 지수: exp(exponent * ln(a))
        if abs(a.coord) < 1e-300:
            return InfiniteStaffParticle.from_coord(0.0)
        return InfiniteStaffParticle.from_coord(cmath.exp(exponent.coord * cmath.log(a.coord)))
    n = exponent.real
    if abs(n) < 1e-15:
        return InfiniteStaffParticle.from_coord(1.0)
    if abs(a.coord) < 1e-300:
        if n < 0:
            raise ZeroDivisionError("0의 음수 거듭제곱 불가")
        return InfiniteStaffParticle.from_coord(0.0)
    # 음수 실수의 홀수 분모 실수 근 처리 (예: (-8)^(1/3) = -2)
    if a.is_real and a.real < 0 and abs(n - round(n)) > 1e-9:
        inv_n = 1.0 / n
        if abs(inv_n - round(inv_n)) < 1e-6 and int(round(inv_n)) % 2 == 1:
            return InfiniteStaffParticle.from_staff(a.log_octave * n, complex(-1.0, 0.0))
    theta = cmath.phase(a.rotor_phase)
    new_oct = a.log_octave * n
    new_rotor = cmath.rect(1.0, theta * n)
    new_units = {k: int(round(v * n)) for k, v in a.unit_dict().items()} if abs(n - round(n)) < 1e-9 else {}
    return InfiniteStaffParticle.from_staff(new_oct, new_rotor, new_units)


def geo_abs_distance(a: InfiniteStaffParticle) -> InfiniteStaffParticle:
    """기하 프리미티브 4: 원점으로부터의 유클리드 좌표 거리 `|a|`."""
    return InfiniteStaffParticle.from_coord(abs(a.coord), a.unit_dict())


def geo_unit_circle(angle: InfiniteStaffParticle, fn: str) -> InfiniteStaffParticle:
    """기하 프리미티브 5: 단위원 회전 투영 (`sin`, `cos`, `tan`) 및 로그-오선지 좌표 판독 (`log`, `ln`, `exp`)."""
    x = angle.real if angle.is_real else angle.coord
    if fn == "sin":
        return InfiniteStaffParticle.from_coord(cmath.sin(x))
    if fn == "cos":
        return InfiniteStaffParticle.from_coord(cmath.cos(x))
    if fn == "tan":
        c = cmath.cos(x)
        if abs(c) < 1e-12:
            raise ZeroDivisionError("tan 수직 점근선")
        return InfiniteStaffParticle.from_coord(cmath.sin(x) / c)
    if fn == "sqrt":
        return geo_power_rotor(angle, InfiniteStaffParticle.from_coord(0.5))
    if fn == "ln":
        if angle.is_real and angle.real <= 0:
            raise ValueError("실수 로그 정의역 오류")
        return InfiniteStaffParticle.from_coord(cmath.log(angle.coord))
    if fn == "log":
        if angle.is_real and angle.real <= 0:
            raise ValueError("상용로그 정의역 오류")
        return InfiniteStaffParticle.from_coord(cmath.log10(angle.coord))
    if fn == "exp":
        if angle.is_real and angle.real > 600:
            raise OverflowError("exp overflow")
        return InfiniteStaffParticle.from_coord(cmath.exp(angle.coord))
    if fn == "abs":
        return geo_abs_distance(angle)
    raise ValueError(f"미지원 기하 함수: {fn}")


# ======================================================================
# 2. 순수 재귀 하향 기하 수식 파서 (`eval()` 0% -> `GeoExprNode` 트리)
# ======================================================================


@dataclass
class GeoExprNode:
    """기하 프리미티브 연산 노드 (외부 계산기 0%)."""

    kind: str  # "num" | "var" | "unary" | "bin" | "func"
    value: Any = None
    left: Optional["GeoExprNode"] = None
    right: Optional["GeoExprNode"] = None

    def variables(self) -> Set[str]:
        out: Set[str] = set()
        if self.kind == "var":
            out.add(str(self.value))
        if self.left is not None:
            out.update(self.left.variables())
        if self.right is not None:
            out.update(self.right.variables())
        return out

    def eval_particle(self, env: Optional[Dict[str, Any]] = None) -> InfiniteStaffParticle:
        env = env or {}
        if self.kind == "num":
            return InfiniteStaffParticle.from_coord(self.value)
        if self.kind == "var":
            name = str(self.value)
            if name in env:
                v = env[name]
                return v if isinstance(v, InfiniteStaffParticle) else InfiniteStaffParticle.from_coord(v)
            if name == "i":
                return InfiniteStaffParticle.from_coord(1j)
            if name == "pi":
                return InfiniteStaffParticle.from_coord(math.pi)
            if name == "e":
                return InfiniteStaffParticle.from_coord(math.e)
            raise KeyError(f"미할당 좌표 변수: {name}")
        if self.kind == "unary":
            assert self.left is not None
            lv = self.left.eval_particle(env)
            if self.value == "-":
                return geo_area_scale(InfiniteStaffParticle.from_coord(-1.0), lv)
            return lv
        if self.kind == "func":
            assert self.left is not None
            lv = self.left.eval_particle(env)
            return geo_unit_circle(lv, str(self.value))
        if self.kind == "bin":
            assert self.left is not None and self.right is not None
            lv = self.left.eval_particle(env)
            rv = self.right.eval_particle(env)
            op = str(self.value)
            if op == "+":
                return geo_translate(lv, rv, subtract=False)
            if op == "-":
                return geo_translate(lv, rv, subtract=True)
            if op == "*":
                return geo_area_scale(lv, rv, divide=False)
            if op == "/":
                return geo_area_scale(lv, rv, divide=True)
            if op == "^":
                return geo_power_rotor(lv, rv)
        raise ValueError(f"알 수 없는 기하 노드: {self.kind}/{self.value}")

    def eval_real(self, env: Optional[Dict[str, Any]] = None) -> Optional[float]:
        try:
            p = self.eval_particle(env)
            if p.is_real and math.isfinite(p.real):
                return p.real
            return None
        except Exception:
            return None


_SUPERSCRIPT_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")


def _replace_latex_frac_and_sqrt(s: str) -> str:
    """중첩된 `\\frac{A}{B}`, `\\sqrt{A}`, `\\sqrt[n]{A}`를 표준 괄호 기하식으로 정규화한다."""
    # \frac{a}{b} -> ((a)/(b)) 반복 전개 (중첩 지원!)
    for _ in range(8):
        idx = s.find(r"\frac")
        if idx < 0:
            break
        j = idx + 5
        while j < len(s) and s[j].isspace():
            j += 1
        if j >= len(s) or s[j] != "{":
            # \frac12 축약형 지원
            if j + 1 < len(s):
                s = s[:idx] + f"(({s[j]})/({s[j+1]}))" + s[j + 2 :]
                continue
            break
        # 첫 번째 중괄호 {num}
        depth, k = 0, j
        while k < len(s):
            if s[k] == "{":
                depth += 1
            elif s[k] == "}":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        num = s[j + 1 : k]
        m = k + 1
        while m < len(s) and s[m].isspace():
            m += 1
        if m >= len(s) or s[m] != "{":
            break
        depth, p = 0, m
        while p < len(s):
            if s[p] == "{":
                depth += 1
            elif s[p] == "}":
                depth -= 1
                if depth == 0:
                    break
            p += 1
        den = s[m + 1 : p]
        s = s[:idx] + f"(({num})/({den}))" + s[p + 1 :]

    # \sqrt[n]{x} -> ((x)^(1/(n))), \sqrt{x} -> sqrt(x)
    for _ in range(8):
        idx = s.find(r"\sqrt")
        if idx < 0:
            break
        j = idx + 5
        while j < len(s) and s[j].isspace():
            j += 1
        root_deg = None
        if j < len(s) and s[j] == "[":
            rb = s.find("]", j)
            if rb > j:
                root_deg = s[j + 1 : rb].strip()
                j = rb + 1
                while j < len(s) and s[j].isspace():
                    j += 1
        if j < len(s) and s[j] == "{":
            depth, k = 0, j
            while k < len(s):
                if s[k] == "{":
                    depth += 1
                elif s[k] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                k += 1
            inner = s[j + 1 : k]
            rep = f"(({inner})^(1/({root_deg})))" if root_deg else f"sqrt({inner})"
            s = s[:idx] + rep + s[k + 1 :]
        else:
            break
    return s


def normalize_math_text(raw: str) -> str:
    """LaTeX·유니코드·암시적 곱셈이 섞인 수식을 순수 기하 파서 입력으로 정규화한다."""
    s = str(raw or "").strip()
    s = s.replace("$", "").replace(r"\(", "(").replace(r"\)", ")").replace(r"\[", "").replace(r"\]", "")
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = re.sub(r"\\(?:quad|qquad|displaystyle|textstyle|big|Big|bigg|Bigg)\b", " ", s)
    s = re.sub(r"\\[,;:! ]", " ", s)
    s = re.sub(r"\\(?:text|mathrm|mathbf)\s*\{([^}]*)\}", r" \1 ", s)
    s = s.replace(r"\left", "").replace(r"\right", "").replace(r"\cdot", "*").replace(r"\times", "*")
    s = s.replace(r"\div", "/").replace("×", "*").replace("÷", "/").replace("−", "-").replace("–", "-").replace("—", "-")
    s = s.replace(r"\pi", "pi").replace("π", "pi").replace("√", "sqrt")
    s = re.sub(r"\\(sin|cos|tan|log|ln|exp)\b", r"\1", s)
    s = _replace_latex_frac_and_sqrt(s)
    # 윗첨자 x² -> x^(2)
    s = re.sub(r"([⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+)", lambda m: "^(" + m.group(1).translate(_SUPERSCRIPT_MAP) + ")", s)
    # {a} -> (a) (지수 2^{x+1} 등 지원)
    s = s.replace("{", "(").replace("}", ")").replace("[", "(").replace("]", ")")
    # 절댓값 |expr| -> abs(expr) (단순 단일 쌍)
    for _ in range(4):
        m_abs = re.search(r"\|([^|]+)\|", s)
        if not m_abs:
            break
        s = s[: m_abs.start()] + f"abs({m_abs.group(1)})" + s[m_abs.end() :]
    # 쉼표 숫자 1,000 -> 1000
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    return s.strip()


_TOK_RE = re.compile(r"\s*(?:(\d+(?:\.\d+)?)|([A-Za-z_][A-Za-z0-9_]*)|(\*\*|[+\-*/^()]))")
_KNOWN_FUNCS: Set[str] = {"sin", "cos", "tan", "sqrt", "log", "ln", "exp", "abs"}
_PROSE_2LETTER_WORDS: Set[str] = {
    "is", "to", "of", "in", "on", "at", "by", "or", "an", "as", "if",
    "no", "so", "do", "be", "he", "we", "me", "up", "it", "my", "us", "am",
}


def _tokenize_geo_expr(expr: str) -> List[Tuple[str, str]]:
    s = normalize_math_text(expr)
    pos = 0
    raw_toks: List[Tuple[str, str]] = []
    while pos < len(s):
        if s[pos].isspace():
            pos += 1
            continue
        m = _TOK_RE.match(s, pos)
        if not m:
            raise ValueError(f"기하 수식 파싱 불가 문자: '{s[pos:pos+10]}'")
        pos = m.end()
        if m.group(1) is not None:
            raw_toks.append(("NUM", m.group(1)))
        elif m.group(2) is not None:
            ident = m.group(2)
            low = ident.lower()
            if low in _KNOWN_FUNCS:
                raw_toks.append(("FUNC", low))
            elif low == "pi":
                raw_toks.append(("VAR", "pi"))
            elif len(ident) == 2 and ident.isalpha() and low not in _PROSE_2LETTER_WORDS:
                # 2글자 대수 곱셈(`xy`, `ab`, `ax`, `kx`)만 암시적 곱으로 분해 (영어 문장 단어 오탐 차단!)
                raw_toks.append(("VAR", ident[0]))
                raw_toks.append(("VAR", ident[1]))
            else:
                raw_toks.append(("VAR", ident))
        else:
            op = "^" if m.group(3) == "**" else m.group(3)
            raw_toks.append(("OP", op))

    # 암시적 곱셈 삽입: `2 x`, `x (x+1)`, `) (`, `) x`, `x y`, `2 sqrt(x)`
    out: List[Tuple[str, str]] = []
    for tok in raw_toks:
        if out:
            pk, pv = out[-1]
            ck, cv = tok
            left_atom = pk in ("NUM", "VAR") or (pk == "OP" and pv == ")")
            right_atom = ck in ("NUM", "VAR", "FUNC") or (ck == "OP" and cv == "(")
            if left_atom and right_atom:
                out.append(("OP", "*"))
        out.append(tok)
    return out


class _GeoExprParser:
    def __init__(self, tokens: List[Tuple[str, str]]) -> None:
        self.toks = tokens
        self.i = 0

    def peek(self) -> Optional[Tuple[str, str]]:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def consume(self) -> Tuple[str, str]:
        t = self.toks[self.i]
        self.i += 1
        return t

    def parse(self) -> GeoExprNode:
        node = self.parse_add()
        if self.i < len(self.toks):
            raise ValueError(f"잔여 토큰: {self.toks[self.i:]}")
        return node

    def parse_add(self) -> GeoExprNode:
        node = self.parse_mul()
        while True:
            t = self.peek()
            if t and t[0] == "OP" and t[1] in ("+", "-"):
                op = self.consume()[1]
                node = GeoExprNode("bin", op, node, self.parse_mul())
            else:
                break
        return node

    def parse_mul(self) -> GeoExprNode:
        node = self.parse_unary()
        while True:
            t = self.peek()
            if t and t[0] == "OP" and t[1] in ("*", "/"):
                op = self.consume()[1]
                node = GeoExprNode("bin", op, node, self.parse_unary())
            else:
                break
        return node

    def parse_unary(self) -> GeoExprNode:
        t = self.peek()
        if t and t[0] == "OP" and t[1] in ("+", "-"):
            op = self.consume()[1]
            return GeoExprNode("unary", op, self.parse_unary())
        return self.parse_pow()

    def parse_pow(self) -> GeoExprNode:
        base = self.parse_atom()
        t = self.peek()
        if t and t[0] == "OP" and t[1] == "^":
            self.consume()
            # 우결합 지수 (`2^3^2`, `x^-2`)
            exp_node = self.parse_unary()
            return GeoExprNode("bin", "^", base, exp_node)
        return base

    def parse_atom(self) -> GeoExprNode:
        t = self.peek()
        if t is None:
            raise ValueError("예기치 않은 수식 끝")
        k, v = self.consume()
        if k == "NUM":
            return GeoExprNode("num", float(v))
        if k == "VAR":
            return GeoExprNode("var", v)
        if k == "FUNC":
            nxt = self.peek()
            if nxt and nxt[0] == "OP" and nxt[1] == "(":
                self.consume()
                arg = self.parse_add()
                end = self.peek()
                if not end or end != ("OP", ")"):
                    raise ValueError("함수 닫는 괄호 누락")
                self.consume()
                return GeoExprNode("func", v, arg)
            # `sqrt 2` 축약 지원
            return GeoExprNode("func", v, self.parse_unary())
        if k == "OP" and v == "(":
            inner = self.parse_add()
            end = self.peek()
            if not end or end != ("OP", ")"):
                raise ValueError("닫는 괄호 누락")
            self.consume()
            return inner
        raise ValueError(f"구문 오류 토큰: {(k, v)}")


def parse_geo_expr(expr: str) -> GeoExprNode:
    """수식 문자열을 `eval()` 0% 순수 기하 연산 트리(`GeoExprNode`)로 변환한다."""
    toks = _tokenize_geo_expr(expr)
    if not toks:
        raise ValueError("빈 수식")
    return _GeoExprParser(toks).parse()


# ======================================================================
# 3. 시각화용 좌표판 스냅샷 (`GeoBoardSnapshot`) & 연속 확대 바둑판 (`ContinuousGoBoard`)
# ======================================================================


@dataclass
class GeoBoardSnapshot:
    """다미가 머릿속 연속 좌표판 위에서 수행한 기하 사고의 시각화 스냅샷 (좌측 3D 아스키 디오라마 직결!)."""

    mode: str  # "1D_CURVE_ZOOM" | "2D_SYSTEM_ZOOM" | "WAVE_EQUIVALENCE" | "TANGENT_SLOPE" | "GRID_AREA" | "BIVECTOR_GEO" | "SCIENCE_WORLD"
    title: str
    summary_ko: str
    points: List[Tuple[float, float, str]] = field(default_factory=list)
    curves: List[Tuple[str, List[Tuple[float, float]]]] = field(default_factory=list)
    ascii_plot: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "title": self.title,
            "summary_ko": self.summary_ko,
            "points": [(round(x, 4), round(y, 4), lbl) for x, y, lbl in self.points[:20]],
            "curves_count": len(self.curves),
            "ascii_plot": self.ascii_plot,
        }


def render_ascii_coord_plot(
    curves: Sequence[Tuple[str, Sequence[Tuple[float, float]]]],
    highlights: Sequence[Tuple[float, float, str]] = (),
    width: int = 52,
    height: int = 16,
    title: str = "연속 확대 바둑판 (GeoBoard)",
) -> str:
    """좌표판 위 곡선과 교차점·접점·궤적을 초경량 아스키 그래프로 즉시 렌더링한다."""
    all_x: List[float] = [x for _, pts in curves for x, _ in pts if math.isfinite(x)] + [x for x, _, _ in highlights if math.isfinite(x)]
    all_y: List[float] = [y for _, pts in curves for _, y in pts if math.isfinite(y)] + [y for _, y, _ in highlights if math.isfinite(y)]
    if not all_x or not all_y:
        return f"[{title}] (빈 좌표판)"

    xmin, xmax = min(all_x), max(all_x)
    ymin, ymax = min(all_y), max(all_y)
    if xmax - xmin < 1e-6:
        xmin -= 5.0
        xmax += 5.0
    if ymax - ymin < 1e-6:
        ymin -= 5.0
        ymax += 5.0
    # 여백 10%
    dx, dy = (xmax - xmin) * 0.1, (ymax - ymin) * 0.1
    xmin -= dx
    xmax += dx
    ymin -= dy
    ymax += dy

    grid = [[" " for _ in range(width)] for _ in range(height)]

    def to_col(x: float) -> int:
        return max(0, min(width - 1, int(round((x - xmin) / (xmax - xmin) * (width - 1)))))

    def to_row(y: float) -> int:
        return max(0, min(height - 1, int(round((ymax - y) / (ymax - ymin) * (height - 1)))))

    # x=0, y=0 좌표축
    if xmin <= 0.0 <= xmax:
        cx = to_col(0.0)
        for r in range(height):
            grid[r][cx] = "│"
    if ymin <= 0.0 <= ymax:
        ry = to_row(0.0)
        for c in range(width):
            grid[ry][c] = "┼" if grid[ry][c] == "│" else "─"

    symbols = ("·", "+", "o", "~")
    for ci, (_cname, pts) in enumerate(curves):
        sym = symbols[ci % len(symbols)]
        for x, y in pts:
            if math.isfinite(x) and math.isfinite(y):
                grid[to_row(y)][to_col(x)] = sym

    for x, y, _lbl in highlights:
        if math.isfinite(x) and math.isfinite(y):
            grid[to_row(y)][to_col(x)] = "★"

    header = f"┌─ {title} (x:[{xmin:.1f},{xmax:.1f}] y:[{ymin:.1f},{ymax:.1f}])"
    lines = [header]
    for row in grid:
        lines.append("│" + "".join(row))
    if highlights:
        hl_txt = ", ".join(f"★{lbl}=({x:.3g},{y:.3g})" for x, y, lbl in highlights[:4])
        lines.append(f"└─ {hl_txt}")
    else:
        lines.append("└" + "─" * width)
    return "\n".join(lines)


class ContinuousGoBoard:
    """비유 1(연속 확대 바둑판) + 5대 기하 프리미티브 통합 실행기 (`0%` 외부 계산기)."""

    # ------------------------------------------------------------------
    # 1) 1D 곡선 교점 현미경 줌 (방정식: L(x) = R(x))
    # ------------------------------------------------------------------
    def solve_1d_curve_intersection(
        self,
        lhs: GeoExprNode,
        rhs: GeoExprNode,
        var: str = "x",
        extra_env: Optional[Dict[str, float]] = None,
    ) -> Tuple[List[float], GeoBoardSnapshot]:
        base_env = dict(extra_env or {})

        def diff(x: float) -> Optional[float]:
            env = dict(base_env)
            env[var] = x
            lv = lhs.eval_real(env)
            rv = rhs.eval_real(env)
            if lv is None or rv is None:
                return None
            return lv - rv

        roots: List[float] = []

        def _add_root(x_cand: float) -> None:
            d_val = diff(x_cand)
            if d_val is None or abs(d_val) > 1e-5:
                return
            # 정수·간단 유리수 스냅 정밀화
            if abs(x_cand - round(x_cand)) < 1e-6:
                r_int = float(round(x_cand))
                di = diff(r_int)
                if di is not None and abs(di) < 1e-6:
                    x_cand = r_int
            if not any(abs(x_cand - r) < 1e-4 for r in roots):
                roots.append(x_cand)

        def _zoom_bracket(a: float, b: float, fa: float, fb: float) -> Optional[float]:
            lo, hi = a, b
            flo, fhi = fa, fb
            for _ in range(52):
                mid = 0.5 * (lo + hi)
                fm = diff(mid)
                if fm is None:
                    return None
                if abs(fm) < 1e-11 or abs(hi - lo) < 1e-11:
                    return mid
                if (flo > 0 and fm > 0) or (flo < 0 and fm < 0):
                    lo, flo = mid, fm
                else:
                    hi, fhi = mid, fm
            return 0.5 * (lo + hi)

        def _zoom_valley(a: float, b: float) -> Optional[float]:
            """중근(접점, 부호 반전 없음 — 예: (x-3)^2 = 0)을 황금분할 10× 현미경 줌으로 포착!"""
            gr = (math.sqrt(5.0) - 1.0) / 2.0
            lo, hi = a, b
            for _ in range(48):
                c = hi - gr * (hi - lo)
                d = lo + gr * (hi - lo)
                fc = diff(c)
                fd = diff(d)
                if fc is None or fd is None:
                    return None
                if abs(fc) < abs(fd):
                    hi = d
                else:
                    lo = c
                if abs(hi - lo) < 1e-10:
                    break
            mid = 0.5 * (lo + hi)
            fm = diff(mid)
            return mid if (fm is not None and abs(fm) < 1e-5) else None

        # 다중 스케일 좌표창 스캔 (미세 창 -> 중형 창 -> 광역 창)
        windows = [(-12.0, 12.0, 240), (-120.0, 120.0, 240), (-1200.0, 1200.0, 240)]
        for x0, x1, steps in windows:
            step = (x1 - x0) / steps
            xs = [x0 + i * step for i in range(steps + 1)]
            fs = [diff(x) for x in xs]
            for i in range(len(xs)):
                fi = fs[i]
                if fi is not None and abs(fi) < 1e-7:
                    _add_root(xs[i])
                if i + 1 < len(xs) and fi is not None and fs[i + 1] is not None:
                    fj = fs[i + 1]
                    if fi * fj < 0.0:
                        r = _zoom_bracket(xs[i], xs[i + 1], fi, fj)
                        if r is not None:
                            _add_root(r)
                if 0 < i < len(xs) - 1 and fs[i - 1] is not None and fi is not None and fs[i + 1] is not None:
                    if abs(fi) <= abs(fs[i - 1]) and abs(fi) <= abs(fs[i + 1]) and abs(fi) < 2.0:
                        r = _zoom_valley(xs[i - 1], xs[i + 1])
                        if r is not None:
                            _add_root(r)
            if roots and x1 >= 120.0:
                break

        roots.sort()

        # 시각화용 곡선 스냅샷 생성
        cx = roots[0] if roots else 0.0
        span = max(6.0, (max(roots) - min(roots)) * 0.8 + 4.0) if roots else 10.0
        p_xs = [cx - span + (2.0 * span) * i / 48.0 for i in range(49)]
        l_pts, r_pts = [], []
        for xv in p_xs:
            env = dict(base_env)
            env[var] = xv
            lv, rv = lhs.eval_real(env), rhs.eval_real(env)
            if lv is not None and abs(lv) < 1e4:
                l_pts.append((xv, lv))
            if rv is not None and abs(rv) < 1e4:
                r_pts.append((xv, rv))
        hls = []
        for r in roots[:4]:
            env = dict(base_env)
            env[var] = r
            yv = lhs.eval_real(env)
            if yv is not None:
                hls.append((r, yv, f"{var}={r:.4g}"))
        plot = render_ascii_coord_plot([("L(x)", l_pts), ("R(x)", r_pts)], highlights=hls, title=f"1D 곡선 교점 줌 ({var})")
        snap = GeoBoardSnapshot(
            mode="1D_CURVE_ZOOM",
            title=f"1D 곡선 교점 현미경 줌 ({var})",
            summary_ko=f"좌표판 위 두 곡선 L({var})과 R({var})의 교차점 {len(roots)}개 포착: {[round(r, 6) for r in roots]}",
            points=hls,
            curves=[("L", l_pts), ("R", r_pts)],
            ascii_plot=plot,
        )
        return roots, snap

    # ------------------------------------------------------------------
    # 2) 2D 연립방정식 사분트리(Quadtree) 확대 줌 (선형 + 비선형 모두 순수 좌표계로 해결!)
    # ------------------------------------------------------------------
    def solve_2d_system_zoom(
        self,
        f1_l: GeoExprNode,
        f1_r: GeoExprNode,
        f2_l: GeoExprNode,
        f2_r: GeoExprNode,
        v1: str = "x",
        v2: str = "y",
    ) -> Tuple[List[Tuple[float, float]], GeoBoardSnapshot]:
        def residual(x: float, y: float) -> Optional[Tuple[float, float, float]]:
            env = {v1: x, v2: y}
            a1, b1 = f1_l.eval_real(env), f1_r.eval_real(env)
            a2, b2 = f2_l.eval_real(env), f2_r.eval_real(env)
            if a1 is None or b1 is None or a2 is None or b2 is None:
                return None
            r1 = a1 - b1
            r2 = a2 - b2
            return r1, r2, math.hypot(r1, r2)

        def _zoom_2d_valley(cx: float, cy: float, half: float) -> Optional[Tuple[float, float]]:
            """2D 좌표판 사분트리 격자 축소 + 국소 야코비안 접평면 교점 수렴 (선형·비선형 범용!)."""
            x, y, h = cx, cy, half
            # 1단계: 7×7 좌표판 다단계 축소 줌
            for _ in range(7):
                best = None
                for ix in range(-3, 4):
                    for iy in range(-3, 4):
                        nx, ny = x + ix * (h / 3.0), y + iy * (h / 3.0)
                        res = residual(nx, ny)
                        if res is None:
                            continue
                        if best is None or res[2] < best[0]:
                            best = (res[2], nx, ny)
                if best is None:
                    return None
                _, x, y = best
                h *= 0.42
                if best[0] < 1e-9:
                    return (x, y)

            # 2단계: 국소 접평면 기하 수렴 (곡면 접평면 두 개의 교점으로 수렴!)
            for _ in range(18):
                r0 = residual(x, y)
                if r0 is None:
                    return None
                if r0[2] < 1e-9:
                    return (x, y)
                eps = max(1e-6, abs(x) * 1e-6, abs(y) * 1e-6)
                rx = residual(x + eps, y)
                ry = residual(x, y + eps)
                if rx is None or ry is None:
                    return None
                j11 = (rx[0] - r0[0]) / eps
                j21 = (rx[1] - r0[1]) / eps
                j12 = (ry[0] - r0[0]) / eps
                j22 = (ry[1] - r0[1]) / eps
                # 2D 이중벡터 면적(행렬식)으로 접평면 교차 변위 계산
                area = j11 * j22 - j12 * j21
                if abs(area) < 1e-12:
                    break
                dx = -(j22 * r0[0] - j12 * r0[1]) / area
                dy = -(-j21 * r0[0] + j11 * r0[1]) / area
                # 발산 방지 감쇠 스텝
                scale = 1.0
                for _ls in range(6):
                    cand = residual(x + scale * dx, y + scale * dy)
                    if cand is not None and cand[2] < r0[2]:
                        x += scale * dx
                        y += scale * dy
                        break
                    scale *= 0.5
                else:
                    break
            rf = residual(x, y)
            if rf is not None and rf[2] < 1e-5:
                return (x, y)
            return None

        solutions: List[Tuple[float, float]] = []

        def _register(pt: Tuple[float, float]) -> None:
            px, py = pt
            if abs(px - round(px)) < 1e-5 and abs(py - round(py)) < 1e-5:
                r_int = residual(float(round(px)), float(round(py)))
                if r_int is not None and r_int[2] < 1e-6:
                    px, py = float(round(px)), float(round(py))
            if not any(math.hypot(px - sx, py - sy) < 1e-3 for sx, sy in solutions):
                solutions.append((px, py))

        # 다중 스케일 2D 바둑판에서 에너지 저점 시드 상위 4곳 확대 줌
        for span in (15.0, 120.0, 600.0):
            seeds: List[Tuple[float, float, float]] = []
            n_grid = 15
            step = (2.0 * span) / (n_grid - 1)
            for ix in range(n_grid):
                xv = -span + ix * step
                for iy in range(n_grid):
                    yv = -span + iy * step
                    res = residual(xv, yv)
                    if res is not None and math.isfinite(res[2]):
                        seeds.append((res[2], xv, yv))
            seeds.sort(key=lambda t: t[0])
            for _e, sx, sy in seeds[:6]:
                sol = _zoom_2d_valley(sx, sy, step)
                if sol is not None:
                    _register(sol)
            if solutions:
                break

        hls = [(x, y, f"({x:.3g},{y:.3g})") for x, y in solutions[:4]]
        plot = render_ascii_coord_plot([], highlights=hls, title=f"2D 연립 좌표판 교점 ({v1},{v2})")
        snap = GeoBoardSnapshot(
            mode="2D_SYSTEM_ZOOM",
            title=f"2D 좌표판 사분트리 교점 줌 ({v1}, {v2})",
            summary_ko=f"2D 에너지 지형 |F1|+|F2|=0 교차점 {len(solutions)}개 포착: {[(round(x,4), round(y,4)) for x,y in solutions]}",
            points=hls,
            ascii_plot=plot,
        )
        return solutions, snap

    # ------------------------------------------------------------------
    # 3) 파동 지형 중첩 동치 판정 (대수·복소 항등식 + 공식 변형 + 불변 제약)
    # ------------------------------------------------------------------
    def check_wave_landscape_equivalence(
        self,
        expr_a: GeoExprNode,
        expr_b: GeoExprNode,
        vars_list: Optional[Sequence[str]] = None,
        positive_only: bool = False,
    ) -> Tuple[bool, float, GeoBoardSnapshot]:
        all_vars = sorted(
            (set(vars_list) if vars_list is not None else (expr_a.variables() | expr_b.variables())) - {"i", "pi", "e"}
        )
        # 7개 비대칭 실수/복소 프로브 좌표에서 두 지형의 잔차 에너지 비교 (`x > 0` 조건 시 양수 영역만 프로브!)
        probe_vals = [0.61, 1.37, 2.41, 3.73, 5.13, 6.47, 8.19] if positive_only else [1.37, -2.19, 3.73, 0.61, 5.13, -0.83, 2.41]
        valid = 0
        max_err = 0.0
        a_pts: List[Tuple[float, float]] = []
        b_pts: List[Tuple[float, float]] = []

        for k in range(len(probe_vals)):
            env: Dict[str, float] = {}
            for vi, vn in enumerate(all_vars):
                env[vn] = probe_vals[(k + vi * 2) % len(probe_vals)] + 0.17 * vi
            try:
                pa = expr_a.eval_particle(env)
                pb = expr_b.eval_particle(env)
            except Exception:
                continue
            scale = max(1.0, abs(pa.coord), abs(pb.coord))
            err = abs(pa.coord - pb.coord) / scale
            max_err = max(max_err, err)
            valid += 1
            if pa.is_real and pb.is_real:
                x0 = env[all_vars[0]] if all_vars else float(k)
                a_pts.append((x0, pa.real))
                b_pts.append((x0, pb.real))

        is_equiv = (valid >= 4) and (max_err < 1e-5)
        plot = render_ascii_coord_plot([("A", a_pts), ("B", b_pts)], title="파동 지형 중첩 동치 판정")
        snap = GeoBoardSnapshot(
            mode="WAVE_EQUIVALENCE",
            title="파동 지형 중첩 대수·복소 동치 판정",
            summary_ko=f"{valid}점 좌표 지형 중첩 결과: {'완전 일치(동치!)' if is_equiv else '불일치'} (최대 상대 잔차={max_err:.2e})",
            curves=[("A", a_pts), ("B", b_pts)],
            ascii_plot=plot,
        )
        return is_equiv, max_err, snap

    def solve_invariant_on_constraint(
        self,
        c_lhs: GeoExprNode,
        c_rhs: GeoExprNode,
        target: GeoExprNode,
    ) -> Tuple[Optional[float], GeoBoardSnapshot]:
        """2변수 제약 곡선 L(u,v)=R(u,v) 위 여러 점을 걸어 다니며 목표 식이 불변 상수인지 확인한다."""
        vars_c = sorted((c_lhs.variables() | c_rhs.variables() | target.variables()) - {"i", "pi", "e"})
        if len(vars_c) != 2:
            return None, GeoBoardSnapshot("WAVE_EQUIVALENCE", "불변 제약 탐색", "2변수 제약 아님")
        u_var, v_var = vars_c[0], vars_c[1]
        vals: List[float] = []
        pts: List[Tuple[float, float, str]] = []
        for u_probe in (1.7, 2.9, -1.3, 4.3, 6.1):
            v_roots, _ = self.solve_1d_curve_intersection(c_lhs, c_rhs, var=v_var, extra_env={u_var: u_probe})
            for vr in v_roots[:1]:
                tv = target.eval_real({u_var: u_probe, v_var: vr})
                if tv is not None and math.isfinite(tv):
                    vals.append(tv)
                    pts.append((u_probe, vr, f"T={tv:.3g}"))
        if len(vals) >= 3 and (max(vals) - min(vals)) < 1e-4 * max(1.0, abs(vals[0])):
            med = sorted(vals)[len(vals) // 2]
            snap = GeoBoardSnapshot(
                mode="WAVE_EQUIVALENCE",
                title=f"제약 곡선 불변량 탐사 ({u_var},{v_var})",
                summary_ko=f"제약 곡선 위 {len(vals)}개 좌표에서 목표 식이 불변 상수 {med:.6g}로 수렴!",
                points=pts,
                ascii_plot=render_ascii_coord_plot([], highlights=pts, title="제약 곡선 불변량"),
            )
            return med, snap
        return None, GeoBoardSnapshot("WAVE_EQUIVALENCE", "불변 제약 탐색", "불변 상수 미수렴")

    # ------------------------------------------------------------------
    # 4) 접선 기울기(미분) & 곡선 아래 격자 면적(적분)
    # ------------------------------------------------------------------
    def compute_tangent_slope(
        self,
        expr: GeoExprNode,
        var: str,
        x0: float,
    ) -> Tuple[Optional[float], GeoBoardSnapshot]:
        """곡선 위 점 x0를 2단계 확대 줌하여 접선 기울기(리처드슨 보정 포함)를 직접 읽는다."""
        h1 = 1e-4
        h2 = 5e-5
        y_p1, y_m1 = expr.eval_real({var: x0 + h1}), expr.eval_real({var: x0 - h1})
        y_p2, y_m2 = expr.eval_real({var: x0 + h2}), expr.eval_real({var: x0 - h2})
        y0 = expr.eval_real({var: x0})
        if None in (y_p1, y_m1, y_p2, y_m2, y0):
            return None, GeoBoardSnapshot("TANGENT_SLOPE", "접선 기울기", "정의역 외")
        s1 = (y_p1 - y_m1) / (2.0 * h1)
        s2 = (y_p2 - y_m2) / (2.0 * h2)
        slope = (4.0 * s2 - s1) / 3.0
        if abs(slope - round(slope)) < 1e-5:
            slope = float(round(slope))

        xs = [x0 - 3.0 + 6.0 * i / 40.0 for i in range(41)]
        c_pts = [(x, expr.eval_real({var: x})) for x in xs]
        c_pts = [(x, y) for x, y in c_pts if y is not None and abs(y) < 1e4]
        t_pts = [(x, y0 + slope * (x - x0)) for x in xs if abs(y0 + slope * (x - x0)) < 1e4]
        plot = render_ascii_coord_plot([("f(x)", c_pts), ("접선", t_pts)], highlights=[(x0, y0, f"기울기={slope:.4g}")], title=f"접선 기울기 ({var}={x0})")
        snap = GeoBoardSnapshot(
            mode="TANGENT_SLOPE",
            title=f"좌표 곡선 접선 기울기 ({var}={x0})",
            summary_ko=f"x={x0}에서의 확대 접선 기울기 Δy/Δx = {slope:.6g}",
            points=[(x0, y0, f"slope={slope:.4g}")],
            curves=[("f", c_pts), ("tangent", t_pts)],
            ascii_plot=plot,
        )
        return slope, snap

    def compute_grid_area(
        self,
        expr: GeoExprNode,
        var: str,
        a: float,
        b: float,
        n_strips: int = 200,
    ) -> Tuple[Optional[float], GeoBoardSnapshot]:
        """구간 [a, b] 위 곡선 아래 격자 띠 넓이를 기하적으로 누적 합산(심슨 격자 적분)한다."""
        if n_strips % 2 == 1:
            n_strips += 1
        h = (b - a) / n_strips
        acc = 0.0
        pts: List[Tuple[float, float]] = []
        for i in range(n_strips + 1):
            x = a + i * h
            y = expr.eval_real({var: x})
            if y is None:
                return None, GeoBoardSnapshot("GRID_AREA", "곡선 아래 면적", "불연속/정의역 외")
            w = 1.0 if (i == 0 or i == n_strips) else (4.0 if i % 2 == 1 else 2.0)
            acc += w * y
            if i % max(1, n_strips // 40) == 0:
                pts.append((x, y))
        area = acc * (h / 3.0)
        if abs(area - round(area)) < 1e-5:
            area = float(round(area))
        plot = render_ascii_coord_plot([("f(x)", pts)], highlights=[(a, pts[0][1], "a"), (b, pts[-1][1], "b")], title=f"격자 누적 면적 [{a},{b}]")
        snap = GeoBoardSnapshot(
            mode="GRID_AREA",
            title=f"곡선 아래 격자 넓이 누적 [{a}, {b}]",
            summary_ko=f"구간 [{a}, {b}]을 {n_strips}개 좌표 띠로 분할 누적한 넓이 = {area:.6g}",
            curves=[("f", pts)],
            ascii_plot=plot,
        )
        return area, snap

    def find_1d_extremum_zoom(
        self,
        expr: GeoExprNode,
        var: str = "x",
        mode: str = "max",
        x_min: float = -40.0,
        x_max: float = 40.0,
    ) -> Tuple[Optional[Tuple[float, float]], GeoBoardSnapshot]:
        """1D 곡선 위 국소/전역 정점(최댓값·최솟값·포물선 꼭짓점)을 황금비 현미경 줌으로 탐색한다."""
        n_scan = 200
        xs = [x_min + (x_max - x_min) * i / n_scan for i in range(n_scan + 1)]
        ys = [expr.eval_real({var: x}) for x in xs]
        sign = 1.0 if mode == "max" else -1.0

        best_idx: Optional[int] = None
        best_val = -1e300
        # 내부 국소 극값 우선 탐색 (경계 발산 방지!)
        for i in range(1, n_scan):
            y0, y1, y2 = ys[i - 1], ys[i], ys[i + 1]
            if y0 is None or y1 is None or y2 is None:
                continue
            if sign * y1 >= sign * y0 and sign * y1 >= sign * y2 and (sign * y1 > sign * y0 or sign * y1 > sign * y2):
                if sign * y1 > best_val:
                    best_val = sign * y1
                    best_idx = i
        if best_idx is None:
            return None, GeoBoardSnapshot("1D_EXTREMUM_ZOOM", f"1D 극값 탐색 ({var})", "구간 내 국소 극값 없음")

        a, b = xs[max(0, best_idx - 1)], xs[min(n_scan, best_idx + 1)]
        phi = (math.sqrt(5.0) - 1.0) / 2.0
        for _ in range(55):
            c = b - phi * (b - a)
            d = a + phi * (b - a)
            yc = expr.eval_real({var: c})
            yd = expr.eval_real({var: d})
            if yc is None or yd is None:
                break
            if sign * yc > sign * yd:
                b = d
            else:
                a = c
        x_star = 0.5 * (a + b)
        y_star = expr.eval_real({var: x_star})
        if y_star is None:
            return None, GeoBoardSnapshot("1D_EXTREMUM_ZOOM", f"1D 극값 탐색 ({var})", "평가 불가")
        if abs(x_star - round(x_star)) < 1e-5:
            x_star = float(round(x_star))
        if abs(y_star - round(y_star)) < 1e-5:
            y_star = float(round(y_star))

        span = max(4.0, abs(x_star) * 1.5)
        px = [x_star - span + 2.0 * span * i / 48.0 for i in range(49)]
        pts = [(x, expr.eval_real({var: x})) for x in px]
        pts = [(x, y) for x, y in pts if y is not None and abs(y) < 1e5]
        tag = "최댓값" if mode == "max" else "최솟값"
        plot = render_ascii_coord_plot(
            [("곡선", pts)],
            highlights=[(x_star, y_star, f"{tag}=({x_star:g},{y_star:g})")],
            title=f"1D 정점 줌 ({var})",
        )
        snap = GeoBoardSnapshot(
            mode="1D_EXTREMUM_ZOOM",
            title=f"1D 곡선 {tag} 정점 현미경 줌 ({var})",
            summary_ko=f"{var}={x_star:g}에서 곡선 {tag} {y_star:g} 관측",
            points=[(x_star, y_star, tag)],
            curves=[("curve", pts)],
            ascii_plot=plot,
        )
        return (x_star, y_star), snap

    # ------------------------------------------------------------------
    # 5) 2D 기하 대수 (이중벡터 외적 면적 · 거리 · 중점 · 직선 · 원)
    # ------------------------------------------------------------------
    @staticmethod
    def bivector_polygon_area(points: Sequence[Tuple[float, float]]) -> float:
        """기하 대수 2D 이중벡터 외적(Bivector Wedge)으로 다각형 넓이를 계산한다."""
        n = len(points)
        if n < 3:
            return 0.0
        wedge_sum = 0.0
        for i in range(n):
            x1, y1 = points[i]
            x2, y2 = points[(i + 1) % n]
            wedge_sum += (x1 * y2 - y1 * x2)
        return 0.5 * abs(wedge_sum)

    @staticmethod
    def line_from_two_points(p1: Tuple[float, float], p2: Tuple[float, float]) -> Optional[Tuple[float, float]]:
        dx = p2[0] - p1[0]
        if abs(dx) < 1e-12:
            return None
        m = (p2[1] - p1[1]) / dx
        b = p1[1] - m * p1[0]
        return (m, b)
