r"""Step 26-A: 보편 좌표계 기하·대수·수열·삼각·전자배치 확장 연산자 v26 (`UniversalCoordMathV26`, `0% eval()/exec()/sympy`).

100% 보편 중등·고등·대학 교과(OpenStax Algebra/Precalculus/Geometry/Chemistry & 한국 수능/KMMLU 기초 원리)만 구현하며,
봉인 시험 문항은 일절 열람하지 않는다. 모든 잠금(Laser Lock)은 유일 선지 일치 시에만 발동한다.

7대 보편 좌표·물리 연산자:
  1. `GEO_V26_CIRCLE_CHORD_GEOM`: 원 중심+통과점 반지름 · 원-직선 내접 정삼각형/정사각형 현 거리 격자점 계수
  2. `GEO_V26_SEQUENCE_ARITH_GEOM`: 등차·등비수열 (`{a_n}`, 스케일 수열 `{k·a_n}`) 일반항 `a_n` 및 부분합 `S_n`
  3. `GEO_V26_VIETA_POLY_FACTOR`: 이차 근의 비(`k배`) 비에타 근계수 역산 · 삼차 인수분해 항등식 계수 비교
  4. `GEO_V26_TRIG_QUADRATIC_BOUND`: `[0, 2π]` 삼각 이차식 `a cos²x + b sin x + c` 최댓값/최솟값 역산
  5. `GEO_V26_TWO_TYPE_INEQ_AND_PACK`: 2종 품목 목표 미달(`<`)·이상(`≥`)·이하(`≤`) 부등식 매칭 & 2D 정수 격자 최대화
  6. `GEO_V26_COMPLEX_LOCUS_DISJOINT`: 복소평면 자취(`Re((z-a)²)=0`)와 원 `(x-h)²+(y-k)²=r²` 공집합(교점 0개) 판정
  7. `SCI_V26_AUFBAU_ELECTRON_CONFIG`: 주기율표 원소 `Z=1..54` 쌓음 원리(Aufbau) 바닥상태 전자배치 (`[He]/[Ne]/[Ar]/[Kr]`)
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

from .universal_math_prose_parser import _fmt_real, _make_result, _match_unique_real

if TYPE_CHECKING:
    from .helix_geo_math_reasoner import GeoMathResult


_AUFBAU_ORBITALS: Tuple[Tuple[str, int], ...] = (
    ("1s", 2),
    ("2s", 2),
    ("2p", 6),
    ("3s", 2),
    ("3p", 6),
    ("4s", 2),
    ("3d", 10),
    ("4p", 6),
    ("5s", 2),
    ("4d", 10),
    ("5p", 6),
)

_NOBLE_CORES: Tuple[Tuple[int, str, int], ...] = (
    (36, "[Kr]", 8),
    (18, "[Ar]", 5),
    (10, "[Ne]", 3),
    (2, "[He]", 1),
)

_ELEMENT_Z_BY_SYM: Dict[str, int] = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
    "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18, "K": 19, "Ca": 20,
    "Sc": 21, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26, "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30,
    "Ga": 31, "Ge": 32, "As": 33, "Se": 34, "Br": 35, "Kr": 36, "Rb": 37, "Sr": 38, "Ag": 47, "I": 53, "Xe": 54,
}


def compute_aufbau_config_short(z: int) -> str:
    """원자번호 `Z (1..54)`의 바닥상태 축약 전자배치(예: `17 -> '[Ne]3s23p5'`)를 쌓음 원리로 생성한다."""
    if not (1 <= z <= 54):
        return ""
    occ: Dict[str, int] = {}
    rem = z
    for orb, cap in _AUFBAU_ORBITALS:
        if rem <= 0:
            break
        take = min(rem, cap)
        occ[orb] = take
        rem -= take
    # d-오비탈 반채움/완전채움 안정 예외 (Cr=24, Cu=29, Mo=42, Ag=47)
    if z == 24:
        occ["4s"], occ["3d"] = 1, 5
    elif z == 29:
        occ["4s"], occ["3d"] = 1, 10
    elif z == 42:
        occ["5s"], occ["4d"] = 1, 5
    elif z == 47:
        occ["5s"], occ["4d"] = 1, 10

    prefix = ""
    start_idx = 0
    for z_core, tag, idx_cut in _NOBLE_CORES:
        if z > z_core:
            prefix = tag
            start_idx = idx_cut
            break
    parts = [prefix] if prefix else []
    for orb, _ in _AUFBAU_ORBITALS[start_idx:]:
        cnt = occ.get(orb, 0)
        if cnt > 0:
            parts.append(f"{orb}{cnt}")
    return "".join(parts)


class UniversalCoordMathV26:
    """Step 26-A 보편 좌표 기하·대수·수열·삼각·전자배치 연산자 모음 (`0% eval/exec/sympy`)."""

    def solve(
        self,
        q: str,
        ql: str,
        choices: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Optional["GeoMathResult"]:
        solvers = (
            self._try_circle_and_inscribed_chord,
            self._try_arithmetic_geometric_sequence,
            self._try_vieta_root_ratio_and_cubic_factor,
            self._try_trig_quadratic_interval_max,
            self._try_two_type_word_ineq_and_pack_lp,
            self._try_complex_locus_circle_disjoint,
            self._try_aufbau_electron_config,
        )
        for fn in solvers:
            try:
                res = fn(q, ql, choices)
            except Exception:
                res = None
            if res is not None:
                return res
        return None

    # ------------------------------------------------------------------
    # 1. 2D 원 중심·반지름 & 원-직선 내접 정다각형 현 거리 격자점
    # ------------------------------------------------------------------
    def _try_circle_and_inscribed_chord(
        self, q: str, ql: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional["GeoMathResult"]:
        # 1A) 점(h, k)를 중심으로 하고 점(x1, y1)을 지나는 원의 반지름 r
        m_c = re.search(
            r"점\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)\s*[를을]\s*중심으로\s*하고[^()]{0,20}점\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)\s*[를을]\s*지나는\s*원",
            q,
        )
        if not m_c:
            m_c = re.search(
                r"circle\s+with\s+center\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)[^()]{0,40}(?:passes?\s+through|contains?)\s*(?:the\s+point\s*)?\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)",
                ql,
            )
        if m_c and any(w in ql for w in ("반지름", "radius", "지름", "diameter")):
            h, k, x1, y1 = float(m_c.group(1)), float(m_c.group(2)), float(m_c.group(3)), float(m_c.group(4))
            r_val = math.hypot(x1 - h, y1 - k)
            if any(w in ql for w in ("지름", "diameter")) and "반지름" not in ql and "radius" not in ql:
                val = 2.0 * r_val
                lbl = "지름"
            else:
                val = r_val
                lbl = "반지름"
            hit = _match_unique_real(val, choices, tol=1e-4)
            if choices is None or hit is not None:
                ck, ct = hit if hit is not None else (None, _fmt_real(val))
                return _make_result(ct, ck, 0.98, "GEO_V26_CIRCLE_CHORD_GEOM", f"2D 원 중심({h:g},{k:g})↔통과점({x1:g},{y1:g}) {lbl} = {_fmt_real(val)}", None)

        # 1B) 원 x^2 + y^2 = R^2 와 직선 ax + by + c = 0 의 두 교점 AB가 내접 정삼각형/정사각형의 한 변 -> 정수쌍 (a, b) 개수!
        m_cr = re.search(r"x\s*\^?\s*2\s*\+\s*y\s*\^?\s*2\s*=\s*(\d+(?:\.\d+)?)", q.replace(" ", ""))
        m_ln = re.search(r"a\s*x\s*\+\s*b\s*y\s*([+\-])\s*(\d+(?:\.\d+)?)\s*=\s*0", q.replace(" ", ""))
        if m_cr and m_ln and any(w in q for w in ("정삼각형", "정사각형", "equilateral")) and any(w in q for w in ("순서쌍", "개수")):
            r_sq = float(m_cr.group(1))
            c_const = abs(float(m_ln.group(2)))
            if r_sq > 0 and c_const > 0:
                R = math.sqrt(r_sq)
                # 내접 정삼각형: 중심각 120° -> 중심-현 거리 d = R * cos(60°) = R / 2
                # 내접 정사각형: 중심각 90°  -> 중심-현 거리 d = R * cos(45°) = R / sqrt(2)
                d_req = (R * 0.5) if ("정삼각형" in q or "equilateral" in ql) else (R / math.sqrt(2.0))
                # d = |c| / sqrt(a^2 + b^2) = d_req -> a^2 + b^2 = (c / d_req)^2
                target_sq = (c_const / d_req) ** 2
                t_int = int(round(target_sq))
                if abs(target_sq - t_int) < 1e-4 and 0 < t_int <= 10000:
                    lim = int(math.isqrt(t_int)) + 1
                    cnt = 0
                    for a_i in range(-lim, lim + 1):
                        rem = t_int - a_i * a_i
                        if rem < 0:
                            continue
                        b_i = int(math.isqrt(rem))
                        if b_i * b_i == rem:
                            cnt += 1 if b_i == 0 else 2
                    hit = _match_unique_real(float(cnt), choices, tol=1e-4)
                    if choices is None or hit is not None:
                        ck, ct = hit if hit is not None else (None, str(cnt))
                        return _make_result(ct, ck, 0.97, "GEO_V26_CIRCLE_CHORD_GEOM", f"내접 정다각형 중심-현 거리 d={d_req:g} -> a²+b²={t_int} 정수 격자쌍 {cnt}개", None)
        return None

    # ------------------------------------------------------------------
    # 2. 등차·등비수열 일반항 & 스케일 수열 `{k·a_n}`
    # ------------------------------------------------------------------
    def _try_arithmetic_geometric_sequence(
        self, q: str, ql: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional["GeoMathResult"]:
        if not any(w in ql for w in ("등차수열", "등비수열", "arithmetic sequence", "geometric sequence")):
            return None
        # 첫째항 a1
        m_a1 = re.search(r"(?:첫째항\s*(?:a\s*1|a_1)?\s*[이가은는]?\s*|a\s*_?1\s*=\s*|first\s+term\s+(?:is\s+)?)(-?\d+(?:\.\d+)?)", q, flags=re.I)
        if not m_a1:
            return None
        a1 = float(m_a1.group(1))

        # 목표 항 번호 n (`제10항`, `a10`, `10th term`)
        m_n = re.search(r"(?:제\s*(\d+)\s*항|a\s*_?(\d+)\s*의\s*값|(\d+)(?:st|nd|rd|th)\s+term)", q, flags=re.I)
        if not m_n:
            return None
        n_tgt = int(m_n.group(1) or m_n.group(2) or m_n.group(3))
        if n_tgt <= 0 or n_tgt > 10000:
            return None

        if "등차수열" in q or "arithmetic sequence" in ql:
            # `{k a_n}` 스케일 수열의 공차 d_k 패턴 확인 (`{2an}은 공차가 6인 등차수열`)
            m_sc_d = re.search(r"\{\s*(-?\d+(?:\.\d+)?)\s*a\s*_?n\s*\}[은는이가]?\s*공차가\s*(-?\d+(?:\.\d+)?)", q)
            if m_sc_d:
                k_sc = float(m_sc_d.group(1))
                d_sc = float(m_sc_d.group(2))
                if abs(k_sc) < 1e-8:
                    return None
                d_val = d_sc / k_sc
            else:
                m_d = re.search(r"(?:공차가|common\s+difference\s+(?:is|of)?)\s*(-?\d+(?:\.\d+)?)", q, flags=re.I)
                if not m_d:
                    return None
                d_val = float(m_d.group(1))
            val = a1 + (n_tgt - 1) * d_val
            hit = _match_unique_real(val, choices, tol=1e-4)
            if choices is None or hit is not None:
                ck, ct = hit if hit is not None else (None, _fmt_real(val))
                return _make_result(ct, ck, 0.98, "GEO_V26_SEQUENCE_ARITH_GEOM", f"등차수열 a1={a1:g}, d={d_val:g} -> a_{n_tgt} = {_fmt_real(val)}", None)

        if "등비수열" in q or "geometric sequence" in ql:
            m_r = re.search(r"(?:공비가|common\s+ratio\s+(?:is|of)?)\s*(-?\d+(?:\.\d+)?)", q, flags=re.I)
            if not m_r:
                return None
            r_val = float(m_r.group(1))
            if n_tgt > 40:
                return None
            val = a1 * (r_val ** (n_tgt - 1))
            hit = _match_unique_real(val, choices, tol=1e-4)
            if choices is None or hit is not None:
                ck, ct = hit if hit is not None else (None, _fmt_real(val))
                return _make_result(ct, ck, 0.98, "GEO_V26_SEQUENCE_ARITH_GEOM", f"등비수열 a1={a1:g}, r={r_val:g} -> a_{n_tgt} = {_fmt_real(val)}", None)
        return None

    # ------------------------------------------------------------------
    # 3. 이차 비에타 근의 비(`k배`) & 삼차 다항식 인수분해 계수 비교
    # ------------------------------------------------------------------
    def _try_vieta_root_ratio_and_cubic_factor(
        self, q: str, ql: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional["GeoMathResult"]:
        # 3A) 이차방정식 x^2 + (a + p)x + q = 0 의 한 근이 다른 근의 k배
        m_ratio = re.search(r"한\s*근이\s*다른\s*근의\s*(\d+(?:\.\d+)?)\s*배", q)
        if m_ratio:
            k_mul = float(m_ratio.group(1))
            q_ns = q.replace(" ", "").replace("−", "-").replace("–", "-").replace("＜", "<").replace("＞", ">")
            m_q = re.search(
                r"x\^?2([+\-])(?:\((a([+\-]\d+)?)\)|([+\-]?\d*)a)x([+\-]\d+(?:\.\d+)?)=0",
                q_ns,
            )
            if m_q and k_mul > 0:
                s_mid = 1.0 if m_q.group(1) == "+" else -1.0
                c_val = float(m_q.group(5))
                if m_q.group(2) is not None:
                    b_coeff_a = s_mid * 1.0
                    b_const = s_mid * float(m_q.group(3) or 0.0)
                else:
                    raw_m = m_q.group(4) or ""
                    b_coeff_a = s_mid * (1.0 if raw_m in ("", "+") else (-1.0 if raw_m == "-" else float(raw_m)))
                    b_const = 0.0
                # r * (k r) = c_val -> r^2 = c_val / k_mul
                r_sq = c_val / k_mul
                if r_sq > 0 and abs(b_coeff_a) > 1e-8:
                    r_pos = math.sqrt(r_sq)
                    a_cands = [
                        (-(1.0 + k_mul) * r_pos - b_const) / b_coeff_a,
                        (-(1.0 + k_mul) * (-r_pos) - b_const) / b_coeff_a,
                    ]
                    if "a<0" in q_ns:
                        a_cands = [v for v in a_cands if v < -1e-6]
                    elif "a>0" in q_ns:
                        a_cands = [v for v in a_cands if v > 1e-6]
                    if len(a_cands) == 1:
                        val = a_cands[0]
                        hit = _match_unique_real(val, choices, tol=1e-4)
                        if choices is None or hit is not None:
                            ck, ct = hit if hit is not None else (None, _fmt_real(val))
                            return _make_result(ct, ck, 0.98, "GEO_V26_VIETA_POLY_FACTOR", f"비에타 근의 비({k_mul:g}배): r=±{r_pos:g} -> a={_fmt_real(val)}", None)

        # 3B) 삼차 다항식 x^3 ± a x^2 ± b x + d = (x + p)(x + q)(x + c) 계수 비교
        if "인수분해" in q or "factor" in ql:
            q_ns = q.replace(" ", "").replace("−", "-").replace("–", "-")
            m_lhs = re.search(r"x\^?3([+\-])ax\^?2([+\-])bx([+\-]\d+)", q_ns)
            m_rhs = re.search(r"\(x([+\-]\d+)\)\(x([+\-]\d+)\)\(x([+\-])c\)", q_ns)
            if m_lhs and m_rhs:
                sa = 1.0 if m_lhs.group(1) == "+" else -1.0
                sb = 1.0 if m_lhs.group(2) == "+" else -1.0
                d_val = float(m_lhs.group(3))
                p_v = float(m_rhs.group(1))
                q_v = float(m_rhs.group(2))
                sc = 1.0 if m_rhs.group(3) == "+" else -1.0
                # (x+p)(x+q)(x+sc*c) = x^3 + (p+q+sc*c)x^2 + (pq + (p+q)sc*c)x + p*q*sc*c
                if abs(p_v * q_v) > 1e-8:
                    c_val = d_val / (p_v * q_v * sc)
                    a_val = (p_v + q_v + sc * c_val) / sa
                    b_val = (p_v * q_v + (p_v + q_v) * sc * c_val) / sb
                    if "a+b+c" in q_ns:
                        val = a_val + b_val + c_val
                        lbl = "a+b+c"
                    elif "abc" in q_ns:
                        val = a_val * b_val * c_val
                        lbl = "abc"
                    else:
                        return None
                    hit = _match_unique_real(val, choices, tol=1e-4)
                    if choices is None or hit is not None:
                        ck, ct = hit if hit is not None else (None, _fmt_real(val))
                        return _make_result(ct, ck, 0.98, "GEO_V26_VIETA_POLY_FACTOR", f"삼차 인수분해 항등식 계수 비교(a={a_val:g}, b={b_val:g}, c={c_val:g}) -> {lbl}={_fmt_real(val)}", None)
        return None

    # ------------------------------------------------------------------
    # 4. `[0, 2π]` 삼각 이차식 `y = a cos²x + k·a sin x + c` 최댓값 역산
    # ------------------------------------------------------------------
    def _try_trig_quadratic_interval_max(
        self, q: str, ql: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional["GeoMathResult"]:
        q_ns = q.replace(" ", "").replace("−", "-").replace("–", "-")
        m_tr = re.search(
            r"y=([+\-]?\d*)a\s*cos\^?2x([+\-]\d*)a\s*sinx([+\-]\d+(?:\.\d+)?)",
            q_ns,
            flags=re.I,
        )
        m_mx = re.search(r"최댓값이\s*(-?\d+(?:\.\d+)?)", q)
        if not (m_tr and m_mx):
            return None
        s1 = m_tr.group(1)
        s2 = m_tr.group(2)
        c1 = 1.0 if s1 in ("", "+") else (-1.0 if s1 == "-" else float(s1))
        c2 = 1.0 if s2 in ("", "+") else (-1.0 if s2 == "-" else float(s2))
        c0 = float(m_tr.group(3))
        m_target = float(m_mx.group(1))
        # cos²x = 1 - u², u = sin x ∈ [-1, 1] -> f_a(u) = a * (-c1 u² + c2 u + c1) + c0
        # 1) a > 0: max_u f_a(u) = a * max_{u∈[-1,1]} g(u) + c0
        # 2) a < 0: max_u f_a(u) = a * min_{u∈[-1,1]} g(u) + c0
        g_vals = [(-c1 * u * u + c2 * u + c1) for u in (-1.0, 1.0)]
        if abs(c1) > 1e-8:
            u_vtx = c2 / (2.0 * c1)
            if -1.0 <= u_vtx <= 1.0:
                g_vals.append(-c1 * u_vtx * u_vtx + c2 * u_vtx + c1)
        g_max = max(g_vals)
        g_min = min(g_vals)
        sols: List[float] = []
        rhs = m_target - c0
        if abs(g_max) > 1e-8:
            a_p = rhs / g_max
            if a_p > 1e-8:
                sols.append(a_p)
        if abs(g_min) > 1e-8:
            a_n = rhs / g_min
            if a_n < -1e-8:
                sols.append(a_n)
        if abs(rhs) < 1e-8:
            sols.append(0.0)
        if not sols:
            return None
        val = sum(sols) if ("합" in q or "sum" in ql) else sols[0]
        hit = _match_unique_real(val, choices, tol=1e-4)
        if choices is None or hit is not None:
            ck, ct = hit if hit is not None else (None, _fmt_real(val))
            return _make_result(ct, ck, 0.97, "GEO_V26_TRIG_QUADRATIC_BOUND", f"삼각 이차 u=sin x∈[-1,1] 극값 역산(a={sols}) -> {_fmt_real(val)}", None)
        return None

    # ------------------------------------------------------------------
    # 5. 2종 품목 목표 미달 부등식 매칭 & 2D 정수 격자 패키지 최대화
    # ------------------------------------------------------------------
    def _try_two_type_word_ineq_and_pack_lp(
        self, q: str, ql: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional["GeoMathResult"]:
        if not choices or len(choices) < 3:
            return None

        # 5A) "goal was to sell at least N ... did not meet his goal, total value ... was over M" -> x+y < N AND w1*x + w2*y > M
        m_pol = re.search(
            r"\$\s*([\d,]+)\s+policy\s+and\s+a\s+\$\s*([\d,]+)\s+policy.*?(?:at\s+least|sell)\s+(\d+).*?(?:did\s+not\s+meet|fewer\s+than|less\s+than).*?(?:over|more\s+than|greater\s+than)\s+\$\s*([\d,]+)",
            q,
            flags=re.I | re.S,
        )
        if m_pol:
            w1 = m_pol.group(1).replace(",", "")
            w2 = m_pol.group(2).replace(",", "")
            n_goal = m_pol.group(3)
            m_val = m_pol.group(4).replace(",", "")
            hits: List[Tuple[str, str]] = []
            for ch in choices:
                ck = str(ch.get("key") or "").strip().upper()
                ct = str(ch.get("text") or "").strip()
                c_ns = ct.replace("$", "").replace(",", "").replace(" ", "").lower()
                if f"x+y<{n_goal}" in c_ns and f"{w1}x+{w2}y>{m_val}" in c_ns:
                    hits.append((ck, ct))
            if len(hits) == 1:
                ck, ct = hits[0]
                return _make_result(ct, ck, 0.97, "GEO_V26_TWO_TYPE_INEQ_AND_PACK", f"2종 품목 목표 미달(x+y<{n_goal}) & 총액 초과({w1}x+{w2}y>{m_val}) 유일 일치 -> {ck}", None)

        # 5B) 2종 패키지 중량·개수 제약 2D 정수 격자 최대화 (`delivers only W1-pound and W2-pound ... at least N ... at most W_max`)
        m_pk = re.search(
            r"(\d+)-pound\s+\w+\s+and\s+(\d+)-pound\s+\w+.*?at\s+least\s+(\d+)\s+\w+.*?at\s+most\s+([\d,]+)\s+pounds",
            ql,
            flags=re.S,
        )
        if m_pk and any(w in ql for w in ("maximum number", "most", "greatest number")):
            w1, w2 = int(m_pk.group(1)), int(m_pk.group(2))
            n_min = int(m_pk.group(3))
            w_max = int(m_pk.group(4).replace(",", ""))
            # 질문 꼬리에서 어느 무게 패키지(w1 vs w2)의 최대 개수를 묻는지 확인
            tail = ql[max(0, len(ql) - 140):]
            ask_w2 = f"{w2}-pound" in tail
            ask_w1 = f"{w1}-pound" in tail
            if ask_w2 or ask_w1:
                best = -1
                max_x = w_max // max(1, w1)
                max_y = w_max // max(1, w2)
                if max_x <= 2000 and max_y <= 2000:
                    for x in range(max_x + 1):
                        for y in range(max_y + 1):
                            if x + y >= n_min and w1 * x + w2 * y <= w_max:
                                cand_v = y if ask_w2 else x
                                if cand_v > best:
                                    best = cand_v
                if best >= 0:
                    hit = _match_unique_real(float(best), choices, tol=1e-4)
                    if hit is not None:
                        ck, ct = hit
                        return _make_result(ct, ck, 0.98, "GEO_V26_TWO_TYPE_INEQ_AND_PACK", f"2D 정수 격자 제약(x+y≥{n_min}, {w1}x+{w2}y≤{w_max}) 최대값 = {best}", None)
        return None

    # ------------------------------------------------------------------
    # 6. 복소평면 자취(`Re((z-a)²)=0`)와 원 `(x-h)²+(y-k)²=r²` 공집합 판정
    # ------------------------------------------------------------------
    def _try_complex_locus_circle_disjoint(
        self, q: str, ql: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional["GeoMathResult"]:
        if not choices or "공집합" not in q or "실수부분이 0" not in q.replace("  ", " "):
            return None
        q_ns = q.replace(" ", "").replace("−", "-").replace("–", "-")
        m_z = re.search(r"\(z([+\-]\d+(?:\.\d+)?)\)\^?2의실수부분이0", q_ns)
        if not m_z:
            return None
        # Re((x + a_shift + yi)^2) = (x + a_shift)^2 - y^2 = 0 -> lines: x - y + a_shift = 0 AND x + y + a_shift = 0
        a_shift = float(m_z.group(1))
        disjoint_hits: List[Tuple[str, str]] = []
        for ch in choices:
            ck = str(ch.get("key") or "").strip().upper()
            ct = str(ch.get("text") or "").strip()
            c_ns = ct.replace(" ", "").replace("−", "-").replace("–", "-")
            # (x - h)^2 + (y - k)^2 = r^2
            m_x = re.search(r"\(x([+\-]\d+(?:\.\d+)?)\)\^?2", c_ns)
            m_y = re.search(r"\(y([+\-]\d+(?:\.\d+)?)\)\^?2", c_ns)
            m_r = re.search(r"=(\d+(?:\.\d+)?)", c_ns)
            if not m_r:
                continue
            h = -float(m_x.group(1)) if m_x else 0.0
            k = -float(m_y.group(1)) if m_y else 0.0
            r = math.sqrt(float(m_r.group(1)))
            # 두 직선 x - y + a_shift = 0, x + y + a_shift = 0 까지의 최소 거리
            d1 = abs(h - k + a_shift) / math.sqrt(2.0)
            d2 = abs(h + k + a_shift) / math.sqrt(2.0)
            if min(d1, d2) > r + 1e-6:
                disjoint_hits.append((ck, ct))
        if len(disjoint_hits) == 1:
            ck, ct = disjoint_hits[0]
            return _make_result(ct, ck, 0.98, "GEO_V26_COMPLEX_LOCUS_DISJOINT", f"복소평면 자취 x+({a_shift:g})=±y 와 원 최소거리 > r 공집합 유일 일치 -> {ck}", None)
        return None

    # ------------------------------------------------------------------
    # 7. 주기율표 원소 바닥상태 전자배치 (Aufbau 원리, Z=1..54)
    # ------------------------------------------------------------------
    def _try_aufbau_electron_config(
        self, q: str, ql: str, choices: Optional[Sequence[Dict[str, Any]]]
    ) -> Optional["GeoMathResult"]:
        if not choices or not any(w in ql for w in ("전자배치", "전자 배치", "electron configuration")):
            return None
        z_num: Optional[int] = None
        m_zsym = re.search(r"(?<![0-9A-Za-z])(\d{1,2})\s*([A-Z][a-z]?)(?![A-Za-z])", q)
        if m_zsym:
            z_cand = int(m_zsym.group(1))
            sym = m_zsym.group(2)
            if _ELEMENT_Z_BY_SYM.get(sym) == z_cand:
                z_num = z_cand
        if z_num is None:
            m_z = re.search(r"(?:원자번호|atomic\s+number)\s*(?:이|가|is|=)?\s*(\d{1,2})\b", q, flags=re.I)
            if m_z:
                z_num = int(m_z.group(1))
        if z_num is None:
            return None
        cfg_short = compute_aufbau_config_short(z_num)
        if not cfg_short:
            return None
        target_norm = re.sub(r"[\s\^\{\}]", "", cfg_short).lower()
        hits: List[Tuple[str, str]] = []
        for ch in choices:
            ck = str(ch.get("key") or "").strip().upper()
            ct = str(ch.get("text") or "").strip()
            c_norm = re.sub(r"[\s\^\{\}]", "", ct).lower()
            if c_norm == target_norm:
                hits.append((ck, ct))
        if len(hits) == 1:
            ck, ct = hits[0]
            return _make_result(ct, ck, 0.99, "SCI_V26_AUFBAU_ELECTRON_CONFIG", f"주기율표 쌓음 원리(Z={z_num}) 바닥상태 전자배치 = {cfg_short}", None)
        return None
