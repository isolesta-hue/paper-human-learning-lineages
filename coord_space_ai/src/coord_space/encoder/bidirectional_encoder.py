r"""Stage 4C-1: 양방향 범용 독해·좌표-아스키 인코더 (`HelixBidirectionalEncoder`, `0% Attention · 0% Softmax · $0 GPU`).

사용자 핵심 아키텍처 발상(2026-12-14) 구현:
  "입력 데이터를 좌표계에 점으로 배치하고 동시에 **양방향**으로 다룬다:
   - **방향 1 (하향 미세 분석 경로, Micro Analytic Stream)**:
     원문 문단·수치 데이터를 문장 분할 → 지시어/접속사 문맥 해소 → **8대 보편 인지 원자**
     (`definition · property · cause · part_of · comparison · condition_if · exception_except · equation_rule`)
     및 수치·다항 수식 규칙(`y = ax + b`, `y = ax^2 + bx + c`, 이상치 잔차)으로 정밀 분해한다.
   - **방향 2 (상향 거시 형태 경로, Macro Gestalt ASCII/3D Stream)**:
     분해된 점·관계·좌표 데이터를 실제 유클리드 `20×20×20 CoordinateSpace`에 입체 배치한 뒤,
     3면도 아스키 아트(`XY` 정면 / `ZY` 측면 / `XZ` 상면)와 `2D FFT` 거시 파동 지문으로 재구성하여
     **전체 형태(연쇄 인과 축 · 원칙-예외 Z축 분기 · 대소 비교 서열 축 · 허브 계층 · 포물선/주기파/이상치)**를
     한눈에 패턴 인식한다."

설계 원칙:
  1. `0% Attention · 0% Softmax` 순수 NumPy/표준 라이브러리 (`4GB RAM` 저사양 PC 밀리초 구동).
  2. `D139` 두 편 원리 엄수: 시험 지문 분석은 격리 작업판(`SELF_SIM::passage`)에서만 실행해 `.helixmem` 오염 `0%` 보장;
     교과서 정식 학습(`ingest_into_agent`) 시에만 검증된 사실·조건·예외를 `0-BP`로 영구 각인한다.
  3. 기존 `HelixUnifiedAgent`, `CoordinateSpace`, Stage 3B-6 `render_space_plane_to_ascii`, `Q9-Branch`와 100% 직결!
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, TYPE_CHECKING

import numpy as np

from ..space import CoordinateSpace


def _render_plane_ascii(space: CoordinateSpace, plane: str = "XY", glyph: str = "#") -> str:
    """`CoordinateSpace (20×20×20)`의 지정 평면(`XY`/`ZY`/`XZ`)을 순수 아스키 격자로 렌더링한다 (순환 의존 0!)."""
    n = int(space.bounds[0])
    grid = [["." for _ in range(n)] for _ in range(n)]
    for p in space.particles.values():
        x = int(max(0, min(n - 1, round(p.pos[0]))))
        y = int(max(0, min(n - 1, round(p.pos[1]))))
        z = int(max(0, min(n - 1, round(p.pos[2]))))
        ch = "!" if p.charge < 0.0 else glyph
        if plane == "XY":
            grid[n - 1 - y][x] = ch
        elif plane == "ZY":
            grid[n - 1 - y][z] = ch
        else:  # XZ
            grid[n - 1 - z][x] = ch
    return "\n".join("".join(row) for row in grid)

if TYPE_CHECKING:
    from ..agent.living_runtime import HelixLivingRuntime
    from ..agent.unified_agent import HelixUnifiedAgent

UNIVERSAL_ATOM_TYPES: Tuple[str, ...] = (
    "definition",
    "property",
    "cause",
    "part_of",
    "comparison",
    "condition_if",
    "exception_except",
    "equation_rule",
)

# 지시어·접속사 (앞 문장 핵심 개체에 자동 연결!)
_KO_ANAPHORA_PREFIXES: Tuple[str, ...] = (
    "이것은", "이것이", "이는", "그것은", "그것이", "그는", "그들은",
    "이 법칙은", "이 원리는", "이 현상은", "이 과정은", "이 개념은", "이 물질은",
    "이 때문에", "이로 인해", "그 결과", "따라서", "그러므로",
)
_EN_ANAPHORA_PREFIXES: Tuple[str, ...] = (
    "it ", "this ", "this law ", "this principle ", "this process ",
    "therefore,", "consequently,", "as a result,", "thus,",
)
_CONTRAST_MARKERS: Tuple[str, ...] = (
    "단,", "단 ", "예외적으로", "예외로", "하지만", "그러나", "반면", "반면에",
    "그렇지 않", "이와 달리", "except", "however", "whereas", "in contrast", "unlike",
)
_NEG_VERB_MARKERS: Tuple[str, ...] = (
    "않는다", "않았다", "않음", "아니다", "아니라", "없다", "없음", "불가능", "못한다", "감소하지 않",
    "does not", "do not", "cannot", "never", "is not", "are not",
)


def _clean_entity(raw: str) -> str:
    """한국어·영어 개체명에서 앞뒤 군더더기와 끝 조사를 깔끔하게 정규화한다."""
    s = re.sub(r"[\"'`()\[\]{}‘’“”]", "", str(raw or "")).strip(" .,;:!?")
    # 앞쪽 접속부사 제거
    for lead in ("또한 ", "그리고 ", "특히 ", "일반적으로 ", "보통 ", "예를 들어 ", "만약 ", "단 ", "그러나 ", "하지만 ", "반면 ", "반면에 ", "따라서 "):
        if s.startswith(lead):
            s = s[len(lead):].strip()
    if len(s) >= 3 and re.search(r"[가-힣]$", s):
        for suf in ("에서는", "으로는", "에게는", "이라는", "라는", "이란", "란", "에서", "으로", "에게", "보다", "까지", "부터", "은", "는", "이", "가", "을", "를", "의", "도"):
            if s.endswith(suf) and len(s) - len(suf) >= 2:
                s = s[: -len(suf)].strip()
                break
    # 너무 긴 수식 절은 마지막 핵심 명사구(최대 2어절)로 정돈
    toks = s.split()
    if len(toks) > 3:
        s = " ".join(toks[-2:])
    return s.strip()


def _extract_terms(text: str) -> List[str]:
    raw = re.findall(r"[가-힣]{2,}|[A-Za-z][A-Za-z0-9_'-]{2,}|-?\d+(?:\.\d+)?", str(text or ""))
    stop = {
        "있다", "한다", "된다", "이다", "것이다", "경우", "때문", "통해", "대한", "관한", "가장", "다음",
        "옳은", "옳지", "않은", "설명", "보기", "모두", "고른", "것은", "무엇", "어느", "the", "and",
        "that", "this", "with", "from", "into", "when", "where", "which", "what", "are", "was", "were",
    }
    out: List[str] = []
    seen: Set[str] = set()
    for tok in raw:
        t = tok
        if re.fullmatch(r"[가-힣]+", t) and len(t) >= 3:
            for suf in ("에서는", "으로는", "에서", "으로", "보다", "에게", "은", "는", "이", "가", "을", "를", "의", "에", "로", "와", "과", "도"):
                if t.endswith(suf) and len(t) - len(suf) >= 2:
                    t = t[: -len(suf)]
                    break
        tl = t.lower()
        if tl not in stop and tl not in seen:
            seen.add(tl)
            out.append(t)
    return out


# ----------------------------------------------------------------------
# 1. 양방향 인코더 출력 데이터 모델
# ----------------------------------------------------------------------


@dataclass
class CognitiveAtom:
    """방향 1(하향 미세 분석)이 원문에서 추출한 8대 보편 인지 원자 1건."""

    atom_type: str              # UNIVERSAL_ATOM_TYPES 중 하나
    scope: str                  # "현실", "EN", "IF::<cond>", "EXCEPT::<exc>", ...
    subject: str
    relation: str
    object_val: str
    polarity: int = 1           # +1 긍정 / -1 부정·예외
    comparator: str = ""        # ">", "<", "=", "∝", ...
    source_sent_idx: int = 0
    resolved_anaphora: bool = False
    raw_clause: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "atom_type": self.atom_type,
            "scope": self.scope,
            "subject": self.subject,
            "relation": self.relation,
            "object_val": self.object_val,
            "polarity": int(self.polarity),
            "comparator": self.comparator,
            "source_sent_idx": int(self.source_sent_idx),
            "resolved_anaphora": bool(self.resolved_anaphora),
        }


@dataclass
class MacroGestaltProfile:
    """방향 2(상향 거시 형태)가 3D 좌표계·3면도 아스키·2D FFT에서 인식한 전체 패턴 요약."""

    topology_kind: str
    num_nodes: int
    num_edges: int
    active_z_planes: List[int]
    has_causal_spine: bool
    has_exception_split: bool
    has_comparison_axis: bool
    hub_entity: Optional[str]
    comparison_order: List[str]
    curve_gestalt: Optional[str]
    outlier_indices: List[int]
    ascii_xy: str
    ascii_zy: str
    ascii_xz: str
    fft_dominant_freq: float
    fft_wave_energy: float
    korean_gestalt_summary: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "topology_kind": self.topology_kind,
            "num_nodes": int(self.num_nodes),
            "num_edges": int(self.num_edges),
            "active_z_planes": list(self.active_z_planes),
            "has_causal_spine": bool(self.has_causal_spine),
            "has_exception_split": bool(self.has_exception_split),
            "has_comparison_axis": bool(self.has_comparison_axis),
            "hub_entity": self.hub_entity,
            "comparison_order": list(self.comparison_order),
            "curve_gestalt": self.curve_gestalt,
            "outlier_indices": list(self.outlier_indices),
            "fft_dominant_freq": round(float(self.fft_dominant_freq), 4),
            "fft_wave_energy": round(float(self.fft_wave_energy), 4),
            "korean_gestalt_summary": self.korean_gestalt_summary,
            "ascii_xy": self.ascii_xy,
            "ascii_zy": self.ascii_zy,
            "ascii_xz": self.ascii_xz,
        }


@dataclass
class DualStreamEncoding:
    """양방향(방향 1 하향 분석 + 방향 2 상향 거시 아스키/3D 형태) 통합 인코딩 산출물."""

    raw_text: str
    sentences: List[str]
    context_entities: List[str]
    micro_atoms: List[CognitiveAtom]
    micro_formulas: List[Dict[str, Any]]
    coord_space: CoordinateSpace
    coord_edges: List[Tuple[int, int]]
    coord_labels: List[Tuple[str, Tuple[int, int, int]]]
    entity_coords: Dict[str, Tuple[float, float, float]]
    macro_gestalt: MacroGestaltProfile
    fft_wave_signature: np.ndarray = field(repr=False)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "num_sentences": len(self.sentences),
            "context_entities": list(self.context_entities),
            "num_micro_atoms": len(self.micro_atoms),
            "micro_atom_types": sorted({a.atom_type for a in self.micro_atoms}),
            "micro_atoms": [a.to_dict() for a in self.micro_atoms],
            "micro_formulas": list(self.micro_formulas),
            "macro_gestalt": self.macro_gestalt.to_dict(),
        }


# ----------------------------------------------------------------------
# 2. 양방향 범용 인코더 본체 (`HelixBidirectionalEncoder`)
# ----------------------------------------------------------------------


class HelixBidirectionalEncoder:
    """텍스트·수치 좌표 입력을 방향 1(하향 분해·수식)과 방향 2(상향 3D·아스키 거시 형태)로 동시 인코딩한다."""

    def __init__(self, grid_size: int = 20, wave_dim: int = 256) -> None:
        self.grid_size = int(grid_size)
        self.wave_dim = int(wave_dim)

    # ------------------------------------------------------------------
    # 문장 분할 & 절(Clause) 분리
    # ------------------------------------------------------------------
    @staticmethod
    def split_sentences(text: str) -> List[str]:
        s = re.sub(r"\s+", " ", str(text or "").strip())
        if not s:
            return []
        # 한국어 종결어미/마침표/줄바꿈 기준 분할 (소수점 3.14는 유지!)
        parts = re.split(r"(?<=[.!?])\s+(?=[가-힣A-Za-z0-9(\"'‘“])|(?<=다\.)\s*|(?<=요\.)\s*", s)
        out: List[str] = []
        for p in parts:
            p2 = p.strip()
            if len(p2) >= 3:
                out.append(p2)
        return out

    # ------------------------------------------------------------------
    # 방향 1 (하향 미세 분석 경로): 문맥 지시어 해소 + 8대 보편 인지 원자 추출
    # ------------------------------------------------------------------
    def _extract_clause_atoms(
        self,
        clause: str,
        default_scope: str,
        sent_idx: int,
        active_subject: Optional[str],
        is_exception_clause: bool = False,
    ) -> Tuple[List[CognitiveAtom], Optional[str]]:
        c = clause.strip(" .,;:")
        if len(c) < 3:
            return [], active_subject

        atoms: List[CognitiveAtom] = []
        resolved_anaph = False
        low = c.lower()

        # 지시어·접속사 시작 탐지 -> 직전 문맥 주어(active_subject)로 자동 치환!
        replaced_clause = c
        if active_subject:
            for pref in _KO_ANAPHORA_PREFIXES:
                if c.startswith(pref):
                    if pref in ("이 때문에", "이로 인해", "그 결과", "따라서", "그러므로"):
                        rest = c[len(pref):].strip(" ,")
                        if rest:
                            atoms.append(
                                CognitiveAtom(
                                    atom_type="cause",
                                    scope=default_scope,
                                    subject=active_subject,
                                    relation="cause",
                                    object_val=rest[:140],
                                    polarity=-1 if any(nm in rest for nm in _NEG_VERB_MARKERS) else 1,
                                    source_sent_idx=sent_idx,
                                    resolved_anaphora=True,
                                    raw_clause=c,
                                )
                            )
                            return atoms, active_subject
                    else:
                        replaced_clause = f"{active_subject}은 {c[len(pref):].strip()}"
                        resolved_anaph = True
                    break
            if not resolved_anaph:
                for ep in _EN_ANAPHORA_PREFIXES:
                    if low.startswith(ep):
                        if ep.strip().rstrip(",") in ("therefore", "consequently", "as a result", "thus"):
                            rest = c[len(ep):].strip(" ,")
                            if rest:
                                atoms.append(
                                    CognitiveAtom(
                                        atom_type="cause",
                                        scope=default_scope,
                                        subject=active_subject,
                                        relation="cause",
                                        object_val=rest[:140],
                                        polarity=-1 if any(nm in rest.lower() for nm in _NEG_VERB_MARKERS) else 1,
                                        source_sent_idx=sent_idx,
                                        resolved_anaphora=True,
                                        raw_clause=c,
                                    )
                                )
                                return atoms, active_subject
                        else:
                            replaced_clause = f"{active_subject} {c[len(ep):].strip()}"
                            resolved_anaph = True
                        break

        work = replaced_clause
        work_low = work.lower()
        pol = -1 if any(nm in work_low for nm in _NEG_VERB_MARKERS) else 1
        base_scope = default_scope

        # 1) 수식·공식 규칙 (`equation_rule`): "V = I * R", "F = ma", "y = 2x + 3" 등
        m_eq = re.search(r"\b([A-Za-z][A-Za-z0-9_]{0,6})\s*=\s*([A-Za-z0-9_+\-*/^().\s]{2,28})", work)
        if m_eq:
            lhs = m_eq.group(1).strip()
            rhs = m_eq.group(2).strip(" .,")
            m_lead_sub = re.match(r"^([가-힣A-Za-z][가-힣A-Za-z0-9_]{1,22})(?:은|는|이란|란|\s+is|\s+are)\b", work)
            subj_eq = _clean_entity(m_lead_sub.group(1)) if m_lead_sub else (active_subject or lhs)
            atoms.append(
                CognitiveAtom(
                    atom_type="equation_rule",
                    scope=base_scope,
                    subject=subj_eq,
                    relation="equation_rule",
                    object_val=f"{lhs} = {rhs}",
                    polarity=1,
                    comparator="=",
                    source_sent_idx=sent_idx,
                    resolved_anaphora=resolved_anaph,
                    raw_clause=c,
                )
            )

        # 2) 비교·대소 서열 (`comparison`): 1음절 원소/개념(납, 철, 금, 물 등) 포함!
        m_cmp_ko = re.search(
            r"([가-힣A-Za-z0-9_\s]{1,20}?)(?:은|는|이|가)\s+([가-힣A-Za-z0-9_\s]{1,20}?)보다\s+(.+)",
            work,
        )
        if m_cmp_ko:
            sa = _clean_entity(m_cmp_ko.group(1))
            sb = _clean_entity(m_cmp_ko.group(2))
            pred = m_cmp_ko.group(3).strip()
            is_less = any(k in pred for k in ("작", "낮", "느리", "적", "약", "짧", "가볍", "늦"))
            comp = "<" if (is_less and pol == 1) or ((not is_less) and pol == -1) else ">"
            if sa and sb and sa != sb:
                atoms.append(
                    CognitiveAtom(
                        atom_type="comparison",
                        scope=base_scope,
                        subject=sa,
                        relation="comparison",
                        object_val=f"{sb} ({pred[:50]})",
                        polarity=pol,
                        comparator=comp,
                        source_sent_idx=sent_idx,
                        resolved_anaphora=resolved_anaph,
                        raw_clause=c,
                    )
                )
                return atoms, sa

        m_cmp_en = re.search(
            r"\b([A-Za-z][A-Za-z0-9_\s]{1,22}?)\s+(?:is|are)\s+(greater|larger|higher|faster|stronger|more|smaller|lower|slower|weaker|less)\s+than\s+([A-Za-z][A-Za-z0-9_\s]{1,22})",
            work,
            re.I,
        )
        if m_cmp_en:
            sa = _clean_entity(m_cmp_en.group(1))
            adj = m_cmp_en.group(2).lower()
            sb = _clean_entity(m_cmp_en.group(3))
            comp = "<" if adj in ("smaller", "lower", "slower", "weaker", "less") else ">"
            atoms.append(
                CognitiveAtom(
                    atom_type="comparison",
                    scope=base_scope,
                    subject=sa,
                    relation="comparison",
                    object_val=f"{sb} ({adj})",
                    polarity=pol,
                    comparator=comp,
                    source_sent_idx=sent_idx,
                    resolved_anaphora=resolved_anaph,
                    raw_clause=c,
                )
            )
            return atoms, sa

        # 3) 예외 절 (`exception_except`): 한국어("단, 0~4도 물은 예외적으로...") & 영어("However, rubber does not...")
        if is_exception_clause or any(m in work_low for m in ("예외적으로", "예외로", "예외다", "예외이다", "except", "however", "whereas", "unlike")):
            m_ex = re.search(r"([가-힣A-Za-z0-9_\-~℃°\s]{1,26}?)(?:은|는|이|가)\s+(.+)", work)
            if m_ex:
                subj = _clean_entity(m_ex.group(1)) or (active_subject or "예외대상")
                val = m_ex.group(2).strip()[:140]
                sc_ex = f"EXCEPT::{subj}"
                atoms.append(
                    CognitiveAtom(
                        atom_type="exception_except",
                        scope=sc_ex,
                        subject=subj,
                        relation="exception_except",
                        object_val=val,
                        polarity=pol,
                        source_sent_idx=sent_idx,
                        resolved_anaphora=resolved_anaph,
                        raw_clause=c,
                    )
                )
                return atoms, subj
            m_ex_en = re.search(
                r"(?:however|except|whereas|unlike|but)?[,\s]*([A-Za-z][A-Za-z0-9_\s-]{1,28}?)\s+"
                r"((?:does|do|is|are|can|will|may)\s+not\s+.+|cannot\s+.+|never\s+.+|(?:is|are|has|have|shows?|exhibits?|follows?)\s+.+)",
                work,
                re.I,
            )
            if m_ex_en:
                subj = _clean_entity(m_ex_en.group(1)) or (active_subject or "exception_entity")
                val = m_ex_en.group(2).strip(" .")[:140]
                atoms.append(
                    CognitiveAtom(
                        atom_type="exception_except",
                        scope=f"EXCEPT::{subj}",
                        subject=subj,
                        relation="exception_except",
                        object_val=val,
                        polarity=pol,
                        source_sent_idx=sent_idx,
                        resolved_anaphora=resolved_anaph,
                        raw_clause=c,
                    )
                )
                return atoms, subj

        # 4) 조건 절 (`condition_if`): "온도가 높아지면 부피가 커진다", "만약 ~면 ~한다", "if X, Y"
        m_if_ko = re.search(r"(?:만약\s+)?(.{2,35}?)(?:하면|되면|높아지면|낮아지면|증가하면|감소하면|있으면|없으면|일\s*때|인\s*경우)\s*,?\s*(.+)", work)
        if m_if_ko:
            cond_txt = m_if_ko.group(1).strip()
            cons_txt = m_if_ko.group(2).strip()
            cond_ent = _clean_entity(cond_txt)
            # 결과 절에서 주체 추출
            m_sub = re.search(r"([가-힣A-Za-z0-9_]{2,14})(?:은|는|이|가)\s+(.+)", cons_txt)
            subj = _clean_entity(m_sub.group(1)) if m_sub else (active_subject or cond_ent)
            val = m_sub.group(2).strip()[:140] if m_sub else cons_txt[:140]
            atoms.append(
                CognitiveAtom(
                    atom_type="condition_if",
                    scope=f"IF::{cond_ent[:24]}",
                    subject=subj,
                    relation="condition_if",
                    object_val=val,
                    polarity=pol,
                    source_sent_idx=sent_idx,
                    resolved_anaphora=resolved_anaph,
                    raw_clause=c,
                )
            )
            # 인과 연결도 동시에 기록해 다중 홉 체인 형성!
            atoms.append(
                CognitiveAtom(
                    atom_type="cause",
                    scope=base_scope,
                    subject=cond_ent,
                    relation="cause",
                    object_val=cons_txt[:140],
                    polarity=pol,
                    source_sent_idx=sent_idx,
                    resolved_anaphora=resolved_anaph,
                    raw_clause=c,
                )
            )
            return atoms, subj

        m_if_en = re.search(r"\bif\s+([^,]{3,50}),\s*(?:then\s+)?(.+)", work, re.I)
        if m_if_en:
            cond_ent = _clean_entity(m_if_en.group(1))
            cons_txt = m_if_en.group(2).strip()
            atoms.append(
                CognitiveAtom(
                    atom_type="condition_if",
                    scope=f"IF::{cond_ent[:24]}",
                    subject=active_subject or cond_ent,
                    relation="condition_if",
                    object_val=cons_txt[:140],
                    polarity=pol,
                    source_sent_idx=sent_idx,
                    resolved_anaphora=resolved_anaph,
                    raw_clause=c,
                )
            )
            return atoms, active_subject or cond_ent

        # 5) 포함·계층 (`part_of`): "A는 B에 속한다 / B는 A로 구성된다"
        m_part_ko = re.search(r"([가-힣A-Za-z0-9_\s]{2,20}?)(?:은|는|이|가)\s+([가-힣A-Za-z0-9_\s]{2,22}?)(?:에\s*속|의\s*일부|의\s*종류|의\s*하위)", work)
        if m_part_ko:
            child = _clean_entity(m_part_ko.group(1))
            parent = _clean_entity(m_part_ko.group(2))
            if child and parent:
                atoms.append(
                    CognitiveAtom(
                        atom_type="part_of",
                        scope=base_scope,
                        subject=child,
                        relation="part_of",
                        object_val=parent,
                        polarity=pol,
                        source_sent_idx=sent_idx,
                        resolved_anaphora=resolved_anaph,
                        raw_clause=c,
                    )
                )
                return atoms, child

        m_comp_ko = re.search(r"([가-힣A-Za-z0-9_\s]{2,20}?)(?:은|는|이|가)\s+(.{2,60}?)(?:으로\s*구성|로\s*구성|으로\s*이루어|로\s*이루어)", work)
        if m_comp_ko:
            parent = _clean_entity(m_comp_ko.group(1))
            parts_raw = re.split(r"(?:,|와|과|및)\s*", m_comp_ko.group(2))
            for pr in parts_raw[:4]:
                ch = _clean_entity(pr)
                if ch and ch != parent:
                    atoms.append(
                        CognitiveAtom(
                            atom_type="part_of",
                            scope=base_scope,
                            subject=ch,
                            relation="part_of",
                            object_val=parent,
                            polarity=pol,
                            source_sent_idx=sent_idx,
                            resolved_anaphora=resolved_anaph,
                            raw_clause=c,
                        )
                    )
            if atoms:
                return atoms, parent

        # 6) 명시적 인과 (`cause`): "A은/는 B를 유발한다 / 일으킨다 / 발생시킨다 / causes"
        m_cause_ko = re.search(r"([가-힣A-Za-z0-9_\s]{2,24}?)(?:은|는|이|가)\s+(.{2,80}?)(?:유발|일으킨|발생시|초래|이끈다|만들어\s*낸다)", work)
        if m_cause_ko:
            subj = _clean_entity(m_cause_ko.group(1))
            eff = _clean_entity(m_cause_ko.group(2)) or m_cause_ko.group(2).strip()[:120]
            if subj and eff:
                atoms.append(
                    CognitiveAtom(
                        atom_type="cause",
                        scope=base_scope,
                        subject=subj,
                        relation="cause",
                        object_val=eff,
                        polarity=pol,
                        source_sent_idx=sent_idx,
                        resolved_anaphora=resolved_anaph,
                        raw_clause=c,
                    )
                )
                return atoms, subj

        m_cause_en = re.search(r"\b([A-Za-z][A-Za-z0-9_\s]{2,28}?)\s+(?:causes?|leads?\s+to|results?\s+in|produces?)\s+(.+)", work, re.I)
        if m_cause_en:
            subj = _clean_entity(m_cause_en.group(1))
            eff = m_cause_en.group(2).strip(" .")[:140]
            atoms.append(
                CognitiveAtom(
                    atom_type="cause",
                    scope=base_scope,
                    subject=subj,
                    relation="cause",
                    object_val=eff,
                    polarity=pol,
                    source_sent_idx=sent_idx,
                    resolved_anaphora=resolved_anaph,
                    raw_clause=c,
                )
            )
            return atoms, subj

        # 7) 정의 (`definition`) 및 일반 성질 (`property`): 한국어·영어 범용 주어-서술어 압축!
        m_def_ko = re.search(
            r"([가-힣A-Za-z0-9_\s]{2,22}?)(?:이란|란|은|는)\s+(.{4,160}?)(?:이다|이다\.|말한다|의미한다|뜻한다|법칙이다|현상이다|과정이다|원리이다|정리이다|개념이다|장치이다)$",
            work,
        )
        if m_def_ko:
            subj = _clean_entity(m_def_ko.group(1))
            val = m_def_ko.group(2).strip(" .")
            if subj and len(val) >= 3:
                atoms.append(
                    CognitiveAtom(
                        atom_type="definition",
                        scope=base_scope,
                        subject=subj,
                        relation="definition",
                        object_val=val[:160],
                        polarity=pol,
                        source_sent_idx=sent_idx,
                        resolved_anaphora=resolved_anaph,
                        raw_clause=c,
                    )
                )
                return atoms, subj

        m_def_en = re.search(r"\b([A-Za-z][A-Za-z0-9_\s]{1,28}?)\s+(?:is\s+defined\s+as|refers\s+to|means|is\s+(?:a|an|the))\s+(.+)", work, re.I)
        if m_def_en:
            subj = _clean_entity(m_def_en.group(1))
            val = m_def_en.group(2).strip(" .")
            if subj and len(val) >= 4:
                atoms.append(
                    CognitiveAtom(
                        atom_type="definition",
                        scope=base_scope,
                        subject=subj,
                        relation="en_gloss" if base_scope == "EN" else "definition",
                        object_val=val[:160],
                        polarity=pol,
                        source_sent_idx=sent_idx,
                        resolved_anaphora=resolved_anaph,
                        raw_clause=c,
                    )
                )
                return atoms, subj

        # 8) 일반 서술 성질 (`property`): 한국어 & 영어 보편 주어-서술어 압축!
        m_prop_ko = re.search(r"([가-힣A-Za-z0-9_\s]{1,22}?)(?:은|는|이|가)\s+(.{4,160})", work)
        if m_prop_ko:
            subj = _clean_entity(m_prop_ko.group(1))
            val = m_prop_ko.group(2).strip(" .")
            if subj and len(val) >= 4:
                atoms.append(
                    CognitiveAtom(
                        atom_type="property",
                        scope=base_scope,
                        subject=subj,
                        relation="property",
                        object_val=val[:160],
                        polarity=pol,
                        source_sent_idx=sent_idx,
                        resolved_anaphora=resolved_anaph,
                        raw_clause=c,
                    )
                )
                return atoms, subj

        m_prop_en = re.search(r"\b([A-Za-z][A-Za-z0-9_\s-]{1,26}?)\s+(?:are|is|have|has|can|conduct|contain|form|produce)\s+(.{4,160})", work, re.I)
        if m_prop_en:
            subj = _clean_entity(m_prop_en.group(1))
            val = m_prop_en.group(2).strip(" .")
            if subj and len(val) >= 4:
                atoms.append(
                    CognitiveAtom(
                        atom_type="property",
                        scope=base_scope,
                        subject=subj,
                        relation="property",
                        object_val=val[:160],
                        polarity=pol,
                        source_sent_idx=sent_idx,
                        resolved_anaphora=resolved_anaph,
                        raw_clause=c,
                    )
                )
                return atoms, subj

        return atoms, active_subject

    # ------------------------------------------------------------------
    # 방향 1 (수치/그래프 하위 분해): 좌표 점군에서 다항 수식 규칙 + 이상치 자동 탐사!
    # ------------------------------------------------------------------
    @staticmethod
    def fit_numeric_rules_from_points(points: Sequence[Tuple[float, float]]) -> Tuple[List[Dict[str, Any]], List[int]]:
        """좌표 점군 `[(x, y), ...]`에서 선형(`y=ax+b`), 이차(`y=ax^2+bx+c`), 주기파 규칙과 이상치를 자동 추출한다."""
        if len(points) < 3:
            return [], []
        xs = np.array([float(p[0]) for p in points], dtype=np.float64)
        ys = np.array([float(p[1]) for p in points], dtype=np.float64)
        y_span = float(np.ptp(ys)) + 1e-9

        # 1) 강건(Robust) 선형 및 이차 회귀: 1개 이상치가 전체 피팅을 망치지 않도록 Leave-One-Out 최적 적합도 탐색!
        def _best_poly(deg: int) -> Tuple[np.ndarray, np.ndarray, float, List[int]]:
            n = len(xs)
            best_inlier_err = float("inf")
            best_coef = np.zeros(deg + 1, dtype=np.float64)
            best_res = np.zeros(n, dtype=np.float64)
            best_out: List[int] = []

            # 전체 적합 + 단일 점 제외 적합 후보 비교 (이상치 1개 강건 탐지!)
            cand_masks = [np.ones(n, dtype=bool)]
            if n >= deg + 3:
                for drop_i in range(n):
                    m = np.ones(n, dtype=bool)
                    m[drop_i] = False
                    cand_masks.append(m)

            for mask in cand_masks:
                coef = np.polyfit(xs[mask], ys[mask], deg=deg)
                pred = np.polyval(coef, xs)
                res = np.abs(ys - pred)
                in_err = float(np.mean(res[mask])) / y_span
                if in_err < best_inlier_err:
                    best_inlier_err = in_err
                    best_coef = coef
                    best_res = res
                    thresh = max(0.18 * y_span, 4.0 * float(np.median(res[mask]) + 1e-6))
                    best_out = [int(i) for i in range(n) if res[i] > thresh]
            return best_coef, best_res, best_inlier_err, best_out

        lin_c, _, lin_err, lin_out = _best_poly(1)
        quad_c, _, quad_err, quad_out = _best_poly(2) if len(points) >= 4 else (np.zeros(3), np.zeros(len(points)), 1.0, [])

        formulas: List[Dict[str, Any]] = []
        outliers: List[int] = []

        if lin_err <= 0.035:
            a, b = float(lin_c[0]), float(lin_c[1])
            formulas.append({
                "kind": "linear",
                "formula": f"y = {a:.3g}x + {b:.3g}",
                "params": {"a": round(a, 4), "b": round(b, 4)},
                "inlier_nmae": round(lin_err, 5),
                "outliers": lin_out,
            })
            outliers = lin_out
        elif quad_err <= 0.035 and abs(float(quad_c[0])) > 1e-4:
            a, b, c = float(quad_c[0]), float(quad_c[1]), float(quad_c[2])
            vtx_x = -b / (2.0 * a)
            vtx_y = a * vtx_x * vtx_x + b * vtx_x + c
            formulas.append({
                "kind": "quadratic",
                "formula": f"y = {a:.3g}x^2 + {b:.3g}x + {c:.3g}",
                "params": {"a": round(a, 4), "b": round(b, 4), "c": round(c, 4), "vertex": [round(vtx_x, 3), round(vtx_y, 3)]},
                "inlier_nmae": round(quad_err, 5),
                "outliers": quad_out,
            })
            outliers = quad_out
        else:
            # 1D FFT 주기파 탐사 (사인/코사인 파동 규칙!)
            yc = ys - np.mean(ys)
            spec = np.abs(np.fft.rfft(yc))
            if spec.size >= 3:
                dom_k = int(np.argmax(spec[1:]) + 1)
                dom_ratio = float(spec[dom_k] ** 2 / (np.sum(spec[1:] ** 2) + 1e-9))
                if dom_ratio >= 0.55:
                    amp = float(2.0 * spec[dom_k] / len(ys))
                    formulas.append({
                        "kind": "periodic_wave",
                        "formula": f"y ≈ {float(np.mean(ys)):.3g} + {amp:.3g}·sin(2π·{dom_k}·t/N + φ)",
                        "params": {"mean": round(float(np.mean(ys)), 3), "amp": round(amp, 3), "harmonic_k": dom_k, "spectral_purity": round(dom_ratio, 4)},
                        "inlier_nmae": round(1.0 - dom_ratio, 5),
                        "outliers": [],
                    })

        return formulas, outliers

    # ------------------------------------------------------------------
    # 방향 2 (상향 거시 형태 경로): 20×20×20 CoordinateSpace 배치 + 3면도 아스키 + 2D FFT 게슈탈트 인식!
    # ------------------------------------------------------------------
    def _compute_2d_fft_gestalt(self, grid_xy: np.ndarray, grid_xz: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """렌더링된 2D 좌표 평면(`XY`, `XZ`)에서 `0% Attention` 2D FFT 거시 파동 지문과 주 주파수를 추출한다."""
        f_xy = np.fft.fft2(grid_xy.astype(np.float32))
        f_xz = np.fft.fft2(grid_xz.astype(np.float32))
        mag_xy = np.abs(f_xy)
        mag_xy[0, 0] = 0.0  # DC 성분 제외
        energy = float(np.sqrt(np.sum(mag_xy ** 2)))
        if energy > 1e-6:
            peak_flat = int(np.argmax(mag_xy))
            py, px = divmod(peak_flat, mag_xy.shape[1])
            fy = min(py, mag_xy.shape[0] - py)
            fx = min(px, mag_xy.shape[1] - px)
            dom_freq = math.hypot(fx, fy) / float(self.grid_size)
        else:
            dom_freq = 0.0

        # 256차원 복소 거시 지문 파동 벡터로 정규화 압축
        flat = np.concatenate([f_xy.ravel(), f_xz.ravel()]).astype(np.complex64)
        if flat.size >= self.wave_dim:
            sig = flat[: self.wave_dim].copy()
        else:
            sig = np.pad(flat, (0, self.wave_dim - flat.size)).astype(np.complex64)
        norm = float(np.sqrt(np.sum(np.abs(sig) ** 2))) + 1e-8
        return (sig / norm).astype(np.complex64), float(dom_freq), float(energy)

    def _space_to_occupancy(self, space: CoordinateSpace, plane: str) -> np.ndarray:
        grid = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        for p in space.particles.values():
            x = int(max(0, min(self.grid_size - 1, round(p.pos[0]))))
            y = int(max(0, min(self.grid_size - 1, round(p.pos[1]))))
            z = int(max(0, min(self.grid_size - 1, round(p.pos[2]))))
            if plane == "XY":
                grid[y, x] = 1.0
            elif plane == "XZ":
                grid[z, x] = 1.0
            else:
                grid[y, z] = 1.0
        return grid

    def _compute_comparison_order(self, atoms: Sequence[CognitiveAtom]) -> List[str]:
        """`comparison` 원자(`>`, `<`)에서 위상 정렬로 전체 대소 서열(`A > B > C`)을 자동 복원한다."""
        greater_edges: Dict[str, Set[str]] = {}
        nodes: Set[str] = set()
        for a in atoms:
            if a.atom_type != "comparison":
                continue
            other = _clean_entity(a.object_val.split("(")[0])
            if not a.subject or not other or a.subject == other:
                continue
            nodes.add(a.subject)
            nodes.add(other)
            if a.comparator == ">":
                greater_edges.setdefault(a.subject, set()).add(other)
            elif a.comparator == "<":
                greater_edges.setdefault(other, set()).add(a.subject)

        if not nodes:
            return []
        # Kahn 위상 정렬 (가장 큰 개체 -> 가장 작은 개체 순)
        in_deg: Dict[str, int] = {n: 0 for n in nodes}
        for u, vs in greater_edges.items():
            for v in vs:
                in_deg[v] = in_deg.get(v, 0) + 1
        order: List[str] = []
        queue = sorted([n for n, d in in_deg.items() if d == 0])
        while queue:
            cur = queue.pop(0)
            order.append(cur)
            for nxt in sorted(greater_edges.get(cur, set())):
                in_deg[nxt] -= 1
                if in_deg[nxt] == 0:
                    queue.append(nxt)
        # 잔여 노드(사이클 등) 안전 추가
        for n in sorted(nodes):
            if n not in order:
                order.append(n)
        return order

    def encode_text(
        self,
        text: str,
        default_scope: str = "현실",
    ) -> DualStreamEncoding:
        """장문·단문 교과서/지문을 양방향(방향 1 미세 원자 + 방향 2 3D/아스키 거시 형태)으로 동시 인코딩한다."""
        sentences = self.split_sentences(text)
        micro_atoms: List[CognitiveAtom] = []
        context_entities: List[str] = []
        active_subj: Optional[str] = None

        for s_idx, sent in enumerate(sentences):
            # 한 문장 안에 대조/예외 연결어("하지만 / 그러나 / 반면 / 단, / except / however")가 있으면
            # 앞절(원칙)과 뒷절(예외/대조)을 분리해 둘 다 정확히 포착!
            split_m = re.split(
                r"(?:,\s*|\s+)(단,|단\s+|그러나\s+|하지만\s+|반면에\s+|반면\s+|however,?\s+|whereas\s+|except\s+)",
                sent,
                maxsplit=1,
                flags=re.I,
            )
            clauses: List[Tuple[str, bool]] = []
            if len(split_m) == 3:
                clauses.append((split_m[0].strip(), False))
                clauses.append((f"{split_m[1].strip()} {split_m[2].strip()}".strip(), True))
            else:
                # 문장 자체가 대조/예외로 시작하는지 확인
                starts_exc = any(sent.lower().startswith(mk) for mk in _CONTRAST_MARKERS)
                clauses.append((sent, starts_exc))

            for cl, is_exc in clauses:
                cl_atoms, new_subj = self._extract_clause_atoms(
                    cl,
                    default_scope=default_scope,
                    sent_idx=s_idx,
                    active_subject=active_subj,
                    is_exception_clause=is_exc,
                )
                micro_atoms.extend(cl_atoms)
                if new_subj:
                    active_subj = new_subj
                    if new_subj not in context_entities:
                        context_entities.append(new_subj)

        # ---- 공유 3D 유클리드 좌표계(`20×20×20 CoordinateSpace`) 배치 ----
        space = CoordinateSpace(bounds=(self.grid_size, self.grid_size, self.grid_size))
        edges: List[Tuple[int, int]] = []
        labels: List[Tuple[str, Tuple[int, int, int]]] = []
        ent_to_pid: Dict[str, int] = {}
        ent_coords: Dict[str, Tuple[float, float, float]] = {}

        cmp_order = self._compute_comparison_order(micro_atoms)
        degree_cnt: Dict[str, int] = {}
        for a in micro_atoms:
            degree_cnt[a.subject] = degree_cnt.get(a.subject, 0) + 1

        # 노드 배치 좌표 계산:
        #   X = 비교 서열(크면 오른쪽) 또는 개념 인덱스
        #   Y = 인과·문장 전개 순서(시간/인과 흐름)
        #   Z = 카메라 평면 (10=현실, 16=IF 조건, 4=EXCEPT 예외/대조)
        def _z_for_atom(a: CognitiveAtom) -> float:
            if a.atom_type == "exception_except" or a.scope.startswith("EXCEPT::"):
                return 4.0
            if a.atom_type == "condition_if" or a.scope.startswith("IF::"):
                return 16.0
            return 10.0

        seen_nodes: List[Tuple[str, float, float, float]] = []
        node_idx = 0
        for a in micro_atoms:
            z_val = _z_for_atom(a)
            if a.subject not in ent_to_pid:
                if a.subject in cmp_order and len(cmp_order) >= 2:
                    # 대소 서열: 가장 큰 개체가 오른쪽(X=17), 작은 개체가 왼쪽(X=3)!
                    rank = cmp_order.index(a.subject)
                    x_val = 17.0 - (14.0 * rank / max(1, len(cmp_order) - 1))
                else:
                    x_val = 3.0 + ((node_idx * 3.7) % 14.0)
                y_val = 3.0 + min(14.0, a.source_sent_idx * 3.0 + (node_idx % 3) * 0.8)
                p = space.add_particle(a.subject[:6], (x_val, y_val, z_val), charge=float(a.polarity))
                p.metadata["group"] = 5 if z_val < 7.0 else (3 if z_val > 13.0 else 2)
                ent_to_pid[a.subject] = p.pid
                ent_coords[a.subject] = (x_val, y_val, z_val)
                labels.append((a.subject[:8], (int(round(x_val)), int(round(y_val)), int(round(z_val)))))
                seen_nodes.append((a.subject, x_val, y_val, z_val))
                node_idx += 1

            # 목적어가 다른 개체(비교/포함/인과)이면 종점 입자도 배치하고 간선 연결!
            obj_clean = _clean_entity(a.object_val.split("(")[0])
            if a.atom_type in ("comparison", "part_of", "cause", "exception_except") and obj_clean and obj_clean != a.subject:
                if obj_clean not in ent_to_pid:
                    if obj_clean in cmp_order and len(cmp_order) >= 2:
                        rank = cmp_order.index(obj_clean)
                        ox = 17.0 - (14.0 * rank / max(1, len(cmp_order) - 1))
                    else:
                        ox = min(18.0, ent_coords[a.subject][0] + 2.5)
                    oy = min(18.0, ent_coords[a.subject][1] + (3.0 if a.atom_type == "cause" else 1.5))
                    p2 = space.add_particle(obj_clean[:6], (ox, oy, z_val), charge=float(a.polarity))
                    p2.metadata["group"] = 5 if z_val < 7.0 else (3 if z_val > 13.0 else 1)
                    ent_to_pid[obj_clean] = p2.pid
                    ent_coords[obj_clean] = (ox, oy, z_val)
                    labels.append((obj_clean[:8], (int(round(ox)), int(round(oy)), int(round(z_val)))))
                edges.append((ent_to_pid[a.subject], ent_to_pid[obj_clean]))

        # ---- 방향 2 (상향 거시 형태 경로): 3면도 아스키 렌더링 + 2D FFT + 거시 토폴로지 판별! ----
        ascii_xy = _render_plane_ascii(space, plane="XY", glyph="#")
        ascii_zy = _render_plane_ascii(space, plane="ZY", glyph="#")
        ascii_xz = _render_plane_ascii(space, plane="XZ", glyph="#")
        grid_xy = self._space_to_occupancy(space, "XY")
        grid_xz = self._space_to_occupancy(space, "XZ")
        fft_sig, dom_freq, fft_energy = self._compute_2d_fft_gestalt(grid_xy, grid_xz)

        z_planes = sorted({int(round(p.pos[2])) for p in space.particles.values()})
        has_exc_split = (4 in z_planes) and (10 in z_planes or 16 in z_planes)
        has_causal = sum(1 for a in micro_atoms if a.atom_type == "cause") >= 2
        has_cmp = len(cmp_order) >= 2
        hub_ent = max(degree_cnt.items(), key=lambda kv: kv[1])[0] if degree_cnt else None

        if has_exc_split:
            topo = "BIFURCATED_CONTRAST_EXCEPTION"
            g_sum = f"3면도(ZY/XZ) Z축 분기 감지: 일반 원칙(Z=10/16)과 예외·대조 평면(Z=4)이 이중 분리된 구조(핵심 허브: {hub_ent})."
        elif has_cmp:
            topo = "COMPARISON_LADDER"
            g_sum = f"X축 단조 서열 사다리 형성: {' > '.join(cmp_order)} 순으로 좌표 정렬됨."
        elif has_causal:
            topo = "LINEAR_CAUSAL_CHAIN"
            g_sum = f"XY 정면도 Y축 연쇄 인과 척추 형성(총 {len(edges)}개 인과 결합선, 중심: {hub_ent})."
        elif hub_ent and degree_cnt.get(hub_ent, 0) >= 2:
            topo = "RADIAL_TAXONOMY_HUB"
            g_sum = f"중심 개념 '{hub_ent}'를 축으로 방사형 정의·속성·포함 성좌 형성({len(space.particles)}개 점)."
        else:
            topo = "SINGLE_CONCEPT"
            g_sum = f"단일/소규모 개념 점 배치({len(space.particles)}개 점)."

        macro = MacroGestaltProfile(
            topology_kind=topo,
            num_nodes=len(space.particles),
            num_edges=len(edges),
            active_z_planes=z_planes,
            has_causal_spine=has_causal,
            has_exception_split=has_exc_split,
            has_comparison_axis=has_cmp,
            hub_entity=hub_ent,
            comparison_order=cmp_order,
            curve_gestalt=None,
            outlier_indices=[],
            ascii_xy=ascii_xy,
            ascii_zy=ascii_zy,
            ascii_xz=ascii_xz,
            fft_dominant_freq=dom_freq,
            fft_wave_energy=fft_energy,
            korean_gestalt_summary=g_sum,
        )

        micro_formulas = [
            {"kind": "text_equation", "formula": a.object_val, "subject": a.subject}
            for a in micro_atoms
            if a.atom_type == "equation_rule"
        ]

        return DualStreamEncoding(
            raw_text=text,
            sentences=sentences,
            context_entities=context_entities,
            micro_atoms=micro_atoms,
            micro_formulas=micro_formulas,
            coord_space=space,
            coord_edges=edges,
            coord_labels=labels,
            entity_coords=ent_coords,
            macro_gestalt=macro,
            fft_wave_signature=fft_sig,
        )

    # ------------------------------------------------------------------
    # 수치·좌표 그래프 양방향 인코딩 (사용자 예시 그대로: 방향 1 수식 추출 ↔ 방향 2 3D/아스키 곡선·이상치 인식!)
    # ------------------------------------------------------------------
    def encode_numeric_graph(
        self,
        points: Sequence[Tuple[float, float]],
        graph_name: str = "관측그래프",
        z_series: Optional[Sequence[float]] = None,
    ) -> DualStreamEncoding:
        """좌표 점군을 방향 1(다항/주기 수식 규칙 추출)과 방향 2(3D/아스키 입체 곡선 형태·이상치 인식)로 동시 해석한다."""
        formulas, outliers = self.fit_numeric_rules_from_points(points)

        xs = np.array([float(p[0]) for p in points], dtype=np.float64)
        ys = np.array([float(p[1]) for p in points], dtype=np.float64)
        zs = np.array([float(z) for z in z_series], dtype=np.float64) if z_series else np.full(len(points), 10.0)

        def _norm_coord(arr: np.ndarray, lo: float = 2.0, hi: float = 17.0) -> np.ndarray:
            span = float(np.ptp(arr))
            if span < 1e-9:
                return np.full_like(arr, 10.0)
            return lo + (arr - float(np.min(arr))) * (hi - lo) / span

        nx = _norm_coord(xs)
        ny = _norm_coord(ys)
        nz = _norm_coord(zs) if z_series else np.full_like(xs, 10.0)

        space = CoordinateSpace(bounds=(self.grid_size, self.grid_size, self.grid_size))
        edges: List[Tuple[int, int]] = []
        labels: List[Tuple[str, Tuple[int, int, int]]] = []
        ent_coords: Dict[str, Tuple[float, float, float]] = {}

        for i in range(len(points)):
            tag = "!" if i in outliers else "P"
            p = space.add_particle(f"{tag}{i}", (float(nx[i]), float(ny[i]), float(nz[i])), charge=-1.0 if i in outliers else 1.0)
            p.metadata["group"] = 5 if i in outliers else 2
            ent_coords[f"P{i}"] = (float(nx[i]), float(ny[i]), float(nz[i]))
            if i in outliers or i in (0, len(points) // 2, len(points) - 1):
                labels.append((f"{'OUT' if i in outliers else 'P'}{i}", (int(round(nx[i])), int(round(ny[i])), int(round(nz[i])))))
            if i > 0:
                edges.append((i - 1, i))

        # 방향 2: 실제 3면도 아스키 렌더링 + 2D FFT + 곡선 거시 형태 분류!
        ascii_xy = _render_plane_ascii(space, plane="XY", glyph="*")
        ascii_zy = _render_plane_ascii(space, plane="ZY", glyph="*")
        ascii_xz = _render_plane_ascii(space, plane="XZ", glyph="*")
        grid_xy = self._space_to_occupancy(space, "XY")
        grid_xz = self._space_to_occupancy(space, "XZ")
        fft_sig, dom_freq, fft_energy = self._compute_2d_fft_gestalt(grid_xy, grid_xz)

        # 아스키/좌표 전체 곡선 형태 판정 (수식 피팅 + 거시 곡률/이상치 교차 통합!)
        f_kind = formulas[0]["kind"] if formulas else "unknown"
        if f_kind == "linear":
            slope = formulas[0]["params"]["a"]
            c_gest = "MONOTONE_UP_LINEAR" if slope > 0 else ("MONOTONE_DOWN_LINEAR" if slope < 0 else "FLAT_CONSTANT")
            topo = "GEOMETRIC_CLUSTER_ANOMALY" if outliers else "GEOMETRIC_CURVE_LINEAR"
        elif f_kind == "quadratic":
            a_coef = formulas[0]["params"]["a"]
            c_gest = "PARABOLA_CONCAVE_UP_U" if a_coef > 0 else "PARABOLA_CONCAVE_DOWN_ARCH"
            topo = "GEOMETRIC_CLUSTER_ANOMALY" if outliers else "GEOMETRIC_CURVE_PARABOLA"
        elif f_kind == "periodic_wave":
            c_gest = "PERIODIC_OSCILLATION_WAVE"
            topo = "GEOMETRIC_CURVE_WAVE"
        else:
            c_gest = "COMPLEX_SCATTER_SHAPE"
            topo = "GEOMETRIC_CLUSTER_ANOMALY" if outliers else "SINGLE_CONCEPT"

        formula_str = formulas[0]["formula"] if formulas else "미정형 산점 패턴"
        out_note = f" + 이상치 {len(outliers)}점(인덱스 {outliers}) 돌출 감지" if outliers else ""
        g_sum = f"방향 1 수식 [{formula_str}] ↔ 방향 2 3D/아스키 거시 형태 [{c_gest}]{out_note}."

        micro_atoms: List[CognitiveAtom] = [
            CognitiveAtom(
                atom_type="equation_rule",
                scope="현실",
                subject=graph_name,
                relation="equation_rule",
                object_val=formula_str,
                polarity=1,
                comparator="=",
            ),
            CognitiveAtom(
                atom_type="property",
                scope="현실",
                subject=graph_name,
                relation="property",
                object_val=f"거시형태={c_gest}{out_note}",
                polarity=1,
            ),
        ]
        if outliers:
            micro_atoms.append(
                CognitiveAtom(
                    atom_type="exception_except",
                    scope=f"EXCEPT::{graph_name}",
                    subject=graph_name,
                    relation="exception_except",
                    object_val=f"이상치 좌표 {[points[i] for i in outliers]}",
                    polarity=-1,
                )
            )

        macro = MacroGestaltProfile(
            topology_kind=topo,
            num_nodes=len(space.particles),
            num_edges=len(edges),
            active_z_planes=sorted({int(round(z)) for z in nz}),
            has_causal_spine=False,
            has_exception_split=bool(outliers),
            has_comparison_axis=(f_kind == "linear"),
            hub_entity=graph_name,
            comparison_order=[],
            curve_gestalt=c_gest,
            outlier_indices=outliers,
            ascii_xy=ascii_xy,
            ascii_zy=ascii_zy,
            ascii_xz=ascii_xz,
            fft_dominant_freq=dom_freq,
            fft_wave_energy=fft_energy,
            korean_gestalt_summary=g_sum,
        )

        return DualStreamEncoding(
            raw_text=f"{graph_name}: {len(points)} points",
            sentences=[g_sum],
            context_entities=[graph_name],
            micro_atoms=micro_atoms,
            micro_formulas=formulas,
            coord_space=space,
            coord_edges=edges,
            coord_labels=labels,
            entity_coords=ent_coords,
            macro_gestalt=macro,
            fft_wave_signature=fft_sig,
        )

    # ------------------------------------------------------------------
    # 다미 `.helixmem` 자동 0-BP 학습 적재 (`ingest_text_into_runtime`)
    # ------------------------------------------------------------------
    def ingest_text_into_runtime(
        self,
        runtime: "HelixLivingRuntime",
        text: str,
        default_scope: str = "현실",
        trust_level: str = "verified",
        provenance: str = "textbook_bidirectional_encoder",
    ) -> Dict[str, Any]:
        """원문 교과서 문단을 양방향 인코딩한 뒤 검증된 8대 보편 원자를 `.helixmem`에 `0-BP`로 자동 각인한다."""
        enc = self.encode_text(text, default_scope=default_scope)
        committed = 0
        quarantined = 0
        for atom in enc.micro_atoms:
            res = runtime.observe(
                op="fact",
                scope=atom.scope,
                ent_a=atom.subject,
                ent_b_or_loc=atom.object_val,
                source_side="external",
                relation=atom.relation,
                salience=1.15,
                trust_level=trust_level,
                provenance=provenance,
            )
            if res.get("quarantined"):
                quarantined += 1
            else:
                committed += 1

        # 비교 서열(A > B > C)이 있으면 전이적 비교 결론도 좌표계에서 자동 도출해 함께 각인!
        order = enc.macro_gestalt.comparison_order
        if len(order) >= 3:
            summary_rel = f"{' > '.join(order)}"
            res = runtime.observe(
                op="fact",
                scope=default_scope,
                ent_a=f"{order[0]}_서열비교",
                ent_b_or_loc=summary_rel,
                source_side="external",
                relation="comparison",
                salience=1.2,
                trust_level=trust_level,
                provenance=f"{provenance}::macro_ladder",
            )
            if not res.get("quarantined"):
                committed += 1

        return {
            "encoding": enc,
            "atoms_extracted": len(enc.micro_atoms),
            "committed_0bp": committed,
            "quarantined": quarantined,
            "macro_topology": enc.macro_gestalt.topology_kind,
            "korean_gestalt_summary": enc.macro_gestalt.korean_gestalt_summary,
        }

    # ------------------------------------------------------------------
    # 장문 지문 + `<보기>` / 객관식 양방향 독해 판별 (`evaluate_passage_mcq`, `D139` 무오염!)
    # ------------------------------------------------------------------
    def evaluate_passage_mcq(
        self,
        passage_text: str,
        question_text: str,
        choices: Sequence[Dict[str, Any]],
        agent: Optional["HelixUnifiedAgent"] = None,
        rejected_choice_keys: Optional[Set[str]] = None,
    ) -> Dict[str, Any]:
        """지문을 `D139` 격리 상태에서 양방향 인코딩하고(기억 0% 오염!), 미세 원자 + 거시 형태로 선지를 정밀 검증한다."""
        enc = self.encode_text(passage_text, default_scope="현실")
        rej = set(rejected_choice_keys or set())
        q_low = str(question_text or "").lower()
        is_neg = any(m in q_low for m in ("옳지 않은", "적절하지 않은", "틀린", "아닌 것", "거리가 먼", "not true", "except", "incorrect"))

        alive = [ch for ch in choices if str(ch.get("key", "")) not in rej]
        if not alive:
            return {"status": "ASK_EXTERNAL", "choice_key": None, "confidence": 0.0, "encoding": enc, "reason": "잔여 선지 없음"}

        # 방향 1 미세 원자 + 방향 2 거시 서열/예외/구조 통합 채점
        cmp_order = enc.macro_gestalt.comparison_order
        atom_blobs: List[Tuple[CognitiveAtom, Set[str]]] = [
            (a, set(t.lower() for t in _extract_terms(f"{a.subject} {a.object_val} {a.scope}")))
            for a in enc.micro_atoms
        ]
        full_pass_terms = set(t.lower() for t in _extract_terms(passage_text))

        # 필요 시 장기기억에서 지문 핵심 개념 보강 (읽기 전용!)
        if agent is not None:
            for ent in enc.context_entities[:6]:
                if ent in agent.known_entities:
                    for rel_try in ("definition", "property", "cause", "moral"):
                        p = agent._sonar_ping_with_entropy("현실", ent, relation=rel_try)
                        if p["status"] == "ANSWER" and p["best_val"]:
                            full_pass_terms.update(t.lower() for t in _extract_terms(str(p["best_val"])))
                            break

        scored: List[Tuple[float, str, str, str]] = []  # (truth_score, key, text, detail)
        for ch in alive:
            ck = str(ch.get("key", ""))
            ct = str(ch.get("text", ""))
            c_low = ct.lower()
            c_terms = set(t.lower() for t in _extract_terms(ct))
            c_pol = -1 if any(nm in c_low for nm in _NEG_VERB_MARKERS) else 1

            # 1) 방향 2 전이적 비교 서열 좌표 검증 ("A는 C보다 크다/작다" -> X좌표 직접 비교!)
            cmp_bonus = 0.0
            cmp_note = ""
            m_c = re.search(r"([가-힣A-Za-z0-9_]{2,16}?)(?:은|는|이|가)\s+([가-힣A-Za-z0-9_]{2,16}?)보다\s+(.+)", ct)
            if m_c and len(cmp_order) >= 2:
                ea, eb = _clean_entity(m_c.group(1)), _clean_entity(m_c.group(2))
                pred_c = m_c.group(3)
                if ea in cmp_order and eb in cmp_order:
                    ra, rb = cmp_order.index(ea), cmp_order.index(eb)  # 작을수록 큼!
                    claims_less = any(k in pred_c for k in ("작", "낮", "느리", "적", "약", "짧", "가볍"))
                    actually_greater = (ra < rb)
                    claim_true = (not claims_less and actually_greater) or (claims_less and not actually_greater)
                    if c_pol == -1:
                        claim_true = not claim_true
                    cmp_bonus = 0.85 if claim_true else -0.85
                    cmp_note = f"좌표서열({'참' if claim_true else '거짓'}:{ea} vs {eb})"

            # 2) 방향 1 미세 원자 극성(긍정/부정·예외) 정밀 대조!
            best_atom_score = 0.0
            best_atom_note = ""
            for a, a_terms in atom_blobs:
                if not a_terms or not c_terms:
                    continue
                overlap = len(a_terms & c_terms) / max(1, min(len(a_terms), len(c_terms)))
                subj_hit = (a.subject.lower() in c_low)
                if overlap >= 0.35 or (subj_hit and overlap >= 0.25):
                    # 극성 일치하면 지지(+), 정반대 극성이면 모순(-)
                    same_pol = (a.polarity == c_pol)
                    # "항상/모든/예외 없이" 절대화 주장인데 방향 2가 Z축 예외 분기를 감지했으면 반박(-)!
                    overgeneralizes = any(w in c_low for w in ("항상", "모든", "예외 없이", "언제나", "always", "without exception"))
                    if overgeneralizes and enc.macro_gestalt.has_exception_split:
                        sc_a = -0.75
                        note = "예외분기(Z=4)와 모순되는 절대화 주장"
                    else:
                        sc_a = (overlap * (1.15 if subj_hit else 0.9)) * (1.0 if same_pol else -0.95)
                        note = f"원자[{a.atom_type}:{a.subject}]({'일치' if same_pol else '극성모순'},ov={overlap:.2f})"
                    if abs(sc_a) > abs(best_atom_score):
                        best_atom_score = sc_a
                        best_atom_note = note

            # 3) 방향 2 거시 형태 매칭 & 예외 분기 모순 반박 (글의 전체 전개/구조 + 절대화 반박!)
            gest_bonus = 0.0
            overgeneralizes = any(
                w in c_low for w in ("항상", "모든", "예외 없이", "언제나", "always", "without exception", "all materials")
            )
            asks_macro = any(k in q_low for k in ("구조", "전개", "패턴", "형태", "structure", "organization"))
            g_w = 0.52 if asks_macro else 0.35
            if enc.macro_gestalt.has_exception_split:
                if overgeneralizes and len(full_pass_terms & c_terms) >= 1:
                    gest_bonus -= 0.80
                    best_atom_note = best_atom_note or "방향2 거시 예외분기(Z=4)와 모순되는 절대화 주장"
                elif any(k in c_low for k in ("예외", "대조", "반면", "차이", "contrast", "contrasting", "exception")):
                    gest_bonus += g_w
            if enc.macro_gestalt.has_causal_spine and any(k in c_low for k in ("인과", "연쇄", "결과", "원인", "과정", "causal", "chain")):
                gest_bonus += g_w

            # 4) 지문 어휘 기본 겹침 (단, 단순 어휘 겹침만으로 환각 찍기 방지 위해 가중치 절제!)
            lex_ov = len(full_pass_terms & c_terms) / max(1, len(c_terms)) if c_terms else 0.0
            total_truth = cmp_bonus + best_atom_score + gest_bonus + 0.28 * lex_ov
            scored.append((total_truth, ck, ct, cmp_note or best_atom_note or f"lex={lex_ov:.2f}"))

        if is_neg:
            # 옳지 않은 것 -> truth_score가 가장 낮은(모순/미지지) 선지 선택!
            scored.sort(key=lambda x: x[0])
            win_sc, win_k, win_t, win_note = scored[0]
            runner_sc = scored[1][0] if len(scored) >= 2 else 0.0
            margin = runner_sc - win_sc
            # 최소 1개 선지가 확실히 참(runner >= 0.30)이거나 1위가 명백히 모순(win_sc <= -0.25)이어야 답함!
            if margin < 0.14 or (win_sc > -0.20 and runner_sc < 0.32):
                return {"status": "ASK_EXTERNAL", "choice_key": None, "confidence": 0.0, "encoding": enc, "reason": f"부정형 지문 판별 마진 부족(margin={margin:.2f})", "scored": scored}
            conf = min(0.95, 0.58 + margin * 0.45)
        else:
            scored.sort(key=lambda x: x[0], reverse=True)
            win_sc, win_k, win_t, win_note = scored[0]
            runner_sc = scored[1][0] if len(scored) >= 2 else 0.0
            margin = win_sc - runner_sc
            if win_sc < 0.38 or margin < 0.12:
                return {"status": "ASK_EXTERNAL", "choice_key": None, "confidence": 0.0, "encoding": enc, "reason": f"긍정형 지문 근거/마진 부족(top={win_sc:.2f}, margin={margin:.2f})", "scored": scored}
            conf = min(0.96, 0.55 + win_sc * 0.28 + margin * 0.40)

        return {
            "status": "ANSWER",
            "choice_key": win_k,
            "answer": win_t,
            "confidence": round(float(conf), 4),
            "detail": win_note,
            "encoding": enc,
            "scored": [(round(s, 3), k, d) for s, k, _, d in scored],
        }
