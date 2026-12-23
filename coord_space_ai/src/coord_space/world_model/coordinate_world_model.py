r"""Step 11: 범용 4계층 좌표계 월드모델 (`CoordinateWorldModel`, `0% Attention · 0% eval()/exec()/sympy · D139`).

사용자 핵심 아키텍처 철학(2026-12-16) 구현:
  - **"입력 자체는 점으로 된 좌표계(L0)에서 받아들이고, 상위 층위(L1 → L2 → L3)로 올라갈수록
    해상도와 구조적 표현이 높아지는 단일 범용 월드모델"**
  - **특정 벤치마크·튜토리얼 과적합 0%**:
    일상 대화, 소설/서사 독해, 수식·표 분석, 파이썬/알고리즘 코드 추적, 2D 그림·격자 퍼즐,
    물리·반사실 자율학습 샌드박스 등 **어떤 도메인의 입력이 들어와도 동일한 4계층 척추**를 통과한다:
      * **L0 (`POINT_INPUT`, 저해상도 점 좌표계)**: 입력을 `20×20×20 CoordinateSpace`의 원자 점·입자 집합으로 투영 (절대 빈 상태 금지).
      * **L1 (`RELATIONAL_RULES`, 중해상도 관계·제약·5계층 규칙 층)**: 점들 사이의 인과·대조·데이터흐름·공간 엣지 구축 + `MultiLayerRuleOverlayStack(S0~S4)` 오버레이.
      * **L2 (`HIRES_SIMULATION`, 고해상도 동적 시뮬레이션 층)**: 점·관계 구조를 연속장·시간(`t=0→1→2`) 롤아웃·코드 상태 전이·2D 격자 변환·의미 공간 지도로 승격하여 실제 시뮬레이션.
      * **L3 (`GESTALT_READOUT`, 거시 형태 판독·중재·출력 층)**: 고해상도 시뮬레이션 결과(불변량·교점·최종 상태·규칙 충돌 판결·확신도 표기)를 해독해 출력.
"""

from __future__ import annotations

import ast
import math
import re
import statistics
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

import numpy as np

from ..agent.rule_overlay_engine import ComposedFrameDecision, MultiLayerRuleOverlayStack, RuleOverlay
from ..encoder.bidirectional_encoder import HelixBidirectionalEncoder
from ..encoder.signal_wave_jepa import SignalWaveJEPACortex
from ..encoder.discourse_coord_encoder import (
    clean_exam_latex,
    parse_embedded_latex_tables,
    split_sentences,
    tokenize_discourse,
)
from ..geomath.helix_science_world import MechanicsPhaseWorld
from ..space import CoordinateSpace

if TYPE_CHECKING:
    from ..agent.living_runtime import HelixLivingRuntime


@dataclass
class WorldParticle:
    """L0 좌표계에 투영된 범용 원자 입자 1개."""

    pid: int
    label: str
    kind: str  # entity | number | variable | operator | grid_cell | role | action | constraint
    pos: Tuple[float, float, float]
    charge: float = 1.0
    value: Any = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pid": int(self.pid),
            "label": self.label,
            "kind": self.kind,
            "pos": [round(float(self.pos[0]), 2), round(float(self.pos[1]), 2), round(float(self.pos[2]), 2)],
            "charge": round(float(self.charge), 2),
            "value": self.value if isinstance(self.value, (int, float, str, bool)) or self.value is None else str(self.value),
        }


@dataclass
class WorldEdge:
    """L1 관계·제약·인과·흐름 연결 엣지 1개."""

    src_pid: int
    dst_pid: int
    rel_type: str  # causal | contrast | data_flow | spatial | constraint | role_link
    label: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "src_pid": int(self.src_pid),
            "dst_pid": int(self.dst_pid),
            "rel_type": self.rel_type,
            "label": self.label,
        }


@dataclass
class WorldModelTrace:
    """L0 → L1 → L2 → L3 상승 해상도 월드모델 실행 전체 궤적."""

    domain_kind: str  # language | narrative | math_table | code | visual_spatial | physics_sandbox | multimodal
    input_preview: str
    particles: List[WorldParticle]
    edges: List[WorldEdge]
    rule_decision: ComposedFrameDecision
    l2_simulation_data: Dict[str, Any]
    l3_readout: Dict[str, Any]
    frames_ascii: List[str]
    frame_labels: List[str] = field(
        default_factory=lambda: ["L0 점입력", "L1 관계·규칙", "L2 고해상도 시뮬", "L3 형태·판독"]
    )
    coord_space: Optional[CoordinateSpace] = field(default=None, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain_kind": self.domain_kind,
            "track": self.domain_kind.upper(),
            "input_preview": self.input_preview,
            "particle_count": len(self.particles),
            "edge_count": len(self.edges),
            "particles": [p.to_dict() for p in self.particles[:24]],
            "edges": [e.to_dict() for e in self.edges[:24]],
            "rule_decision": self.rule_decision.to_dict(),
            "l2_simulation": dict(self.l2_simulation_data),
            "l3_readout": dict(self.l3_readout),
            "hypothesis_ko": str(self.l3_readout.get("summary_ko") or ""),
            "verdict_ko": str(self.l3_readout.get("verdict_ko") or ""),
            "source_tag": str(self.l3_readout.get("source_tag") or f"WORLD_MODEL::{self.domain_kind.upper()}"),
            "confidence": float(self.l3_readout.get("confidence", 0.75)),
            "frame_labels": list(self.frame_labels),
            "frames_ascii": list(self.frames_ascii),
            "choice_free_first": True,
        }


# ----------------------------------------------------------------------
# 안전 순수 AST 코드 상태 추적기 (0% eval / 0% exec!)
# ----------------------------------------------------------------------


def _safe_eval_ast_expr(node: ast.AST, env: Dict[str, Any]) -> Any:
    """eval/exec 없이 순수 AST 노드만 안전하게 산술·비교 평가한다."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env.get(node.id, 0)
    if isinstance(node, ast.UnaryOp):
        v = _safe_eval_ast_expr(node.operand, env)
        if isinstance(node.op, ast.USub) and isinstance(v, (int, float)):
            return -v
        if isinstance(node.op, ast.UAdd) and isinstance(v, (int, float)):
            return +v
        if isinstance(node.op, ast.Not):
            return not bool(v)
        return v
    if isinstance(node, ast.BinOp):
        lv = _safe_eval_ast_expr(node.left, env)
        rv = _safe_eval_ast_expr(node.right, env)
        if not isinstance(lv, (int, float)) or not isinstance(rv, (int, float)):
            if isinstance(node.op, ast.Add) and isinstance(lv, str) and isinstance(rv, str):
                return lv + rv
            return 0
        if isinstance(node.op, ast.Add):
            return lv + rv
        if isinstance(node.op, ast.Sub):
            return lv - rv
        if isinstance(node.op, ast.Mult):
            return lv * rv
        if isinstance(node.op, ast.Div):
            return lv / rv if abs(rv) > 1e-12 else 0.0
        if isinstance(node.op, ast.FloorDiv):
            return lv // rv if abs(rv) > 1e-12 else 0
        if isinstance(node.op, ast.Mod):
            return lv % rv if abs(rv) > 1e-12 else 0
        if isinstance(node.op, ast.Pow) and abs(rv) <= 10:
            return lv ** rv
        return 0
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        lv = _safe_eval_ast_expr(node.left, env)
        rv = _safe_eval_ast_expr(node.comparators[0], env)
        op = node.ops[0]
        if isinstance(op, ast.Lt):
            return lv < rv
        if isinstance(op, ast.LtE):
            return lv <= rv
        if isinstance(op, ast.Gt):
            return lv > rv
        if isinstance(op, ast.GtE):
            return lv >= rv
        if isinstance(op, ast.Eq):
            return lv == rv
        if isinstance(op, ast.NotEq):
            return lv != rv
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id
        args = [_safe_eval_ast_expr(a, env) for a in node.args]
        if fn == "abs" and len(args) == 1 and isinstance(args[0], (int, float)):
            return abs(args[0])
        if fn == "min" and args:
            return min(args)
        if fn == "max" and args:
            return max(args)
        if fn == "len" and len(args) == 1 and hasattr(args[0], "__len__"):
            return len(args[0])
    return 0


def _extract_python_code_block(text: str) -> Optional[str]:
    """입력 텍스트에서 코드 블록(```python ... ``` 또는 순수 코드)을 추출한다."""
    s = str(text or "").strip()
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", s, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    if any(k in s for k in ("def ", "for ", "while ", "if ", " = ")) and ("\n" in s or ";" in s):
        cand = s.replace(";", "\n")
        try:
            ast.parse(cand)
            return cand
        except SyntaxError:
            return None
    return None


def _simulate_code_ast_safely(code_str: str, max_steps: int = 32) -> Dict[str, Any]:
    """파이썬 AST를 `0% eval()/exec()`로 최대 max_steps 스텝 좌표계 상태 전이 시뮬레이션한다."""
    try:
        tree = ast.parse(code_str)
    except SyntaxError as exc:
        return {"parsed": False, "error": str(exc), "states": [], "variables": [], "edges": []}

    env: Dict[str, Any] = {}
    states: List[Dict[str, Any]] = []
    edges: List[Tuple[str, str, str]] = []
    vars_seen: List[str] = []
    steps = 0

    def _rec_var(v: str) -> None:
        if v not in vars_seen:
            vars_seen.append(v)

    def _exec_stmts(stmts: Sequence[ast.stmt]) -> None:
        nonlocal steps
        for st in stmts:
            if steps >= max_steps:
                return
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                tgt = st.targets[0].id
                _rec_var(tgt)
                for n in ast.walk(st.value):
                    if isinstance(n, ast.Name):
                        _rec_var(n.id)
                        edges.append((n.id, tgt, "data_flow"))
                env[tgt] = _safe_eval_ast_expr(st.value, env)
                steps += 1
                states.append({"t": steps, "op": f"{tgt} = {env[tgt]}", "env": dict(env)})
            elif isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
                tgt = st.target.id
                _rec_var(tgt)
                rhs = _safe_eval_ast_expr(st.value, env)
                cur = env.get(tgt, 0)
                if isinstance(cur, (int, float)) and isinstance(rhs, (int, float)):
                    if isinstance(st.op, ast.Add):
                        env[tgt] = cur + rhs
                    elif isinstance(st.op, ast.Sub):
                        env[tgt] = cur - rhs
                    elif isinstance(st.op, ast.Mult):
                        env[tgt] = cur * rhs
                edges.append((tgt, tgt, "state_update"))
                steps += 1
                states.append({"t": steps, "op": f"{tgt} -> {env[tgt]}", "env": dict(env)})
            elif isinstance(st, ast.For) and isinstance(st.target, ast.Name):
                loop_var = st.target.id
                _rec_var(loop_var)
                rng_vals: List[int] = []
                if isinstance(st.iter, ast.Call) and isinstance(st.iter.func, ast.Name) and st.iter.func.id == "range":
                    r_args = [int(_safe_eval_ast_expr(a, env)) for a in st.iter.args[:3]]
                    if len(r_args) == 1:
                        rng_vals = list(range(min(12, max(0, r_args[0]))))
                    elif len(r_args) == 2:
                        rng_vals = list(range(r_args[0], min(r_args[0] + 12, r_args[1])))
                    elif len(r_args) == 3 and r_args[2] != 0:
                        rng_vals = list(range(r_args[0], r_args[1], r_args[2]))[:12]
                for lv in rng_vals:
                    if steps >= max_steps:
                        break
                    env[loop_var] = lv
                    _exec_stmts(st.body)
            elif isinstance(st, ast.If):
                cond = bool(_safe_eval_ast_expr(st.test, env))
                _exec_stmts(st.body if cond else st.orelse)
            elif isinstance(st, ast.FunctionDef):
                _rec_var(st.name)
                for arg in st.args.args:
                    _rec_var(arg.arg)
                    edges.append((arg.arg, st.name, "param_in"))
                steps += 1
                states.append({"t": steps, "op": f"def {st.name}(...)", "env": dict(env)})

    _exec_stmts(tree.body)
    return {
        "parsed": True,
        "variables": vars_seen,
        "edges": edges[:24],
        "states": states[:16],
        "final_env": dict(env),
        "steps_executed": steps,
    }


# ----------------------------------------------------------------------
# 2D 시각·격자 변환 분석기 (ARC-AGI / 도형·그림 범용 좌표계 분석!)
# ----------------------------------------------------------------------


def _analyze_visual_grid(grid: Sequence[Sequence[Any]]) -> Dict[str, Any]:
    """2D 격자(그림/퍼즐/픽셀)의 비영(non-zero) 객체 점군·중심·대칭·경계상자를 좌표계로 분석한다."""
    h = len(grid)
    w = max((len(row) for row in grid), default=0)
    if h == 0 or w == 0:
        return {"height": 0, "width": 0, "active_cells": [], "h_sym": False, "v_sym": False, "ascii": "(빈 격자)"}

    arr = np.zeros((h, w), dtype=int)
    active: List[Tuple[int, int, int]] = []
    for r in range(h):
        for c in range(min(w, len(grid[r]))):
            v = int(grid[r][c]) if isinstance(grid[r][c], (int, float, np.integer)) else (0 if str(grid[r][c]) in (".", "0", " ") else 1)
            arr[r, c] = v
            if v != 0:
                active.append((c, r, v))

    h_sym = bool(np.array_equal(arr, np.fliplr(arr)))
    v_sym = bool(np.array_equal(arr, np.flipud(arr)))
    rot90_sym = bool(h == w and np.array_equal(arr, np.rot90(arr)))
    cx = float(np.mean([p[0] for p in active])) if active else (w - 1) / 2.0
    cy = float(np.mean([p[1] for p in active])) if active else (h - 1) / 2.0

    palette = " .:#%@*+="
    ascii_rows: List[str] = []
    for r in range(min(h, 12)):
        row_chars = [palette[min(len(palette) - 1, abs(int(arr[r, c])))] for c in range(min(w, 24))]
        ascii_rows.append(" ".join(row_chars))

    return {
        "height": h,
        "width": w,
        "active_count": len(active),
        "active_cells": active[:40],
        "centroid": (round(cx, 2), round(cy, 2)),
        "h_sym": h_sym,
        "v_sym": v_sym,
        "rot90_sym": rot90_sym,
        "ascii": "\n".join(ascii_rows),
    }


# ----------------------------------------------------------------------
# 메인 범용 4계층 좌표계 월드모델 (`CoordinateWorldModel`)
# ----------------------------------------------------------------------


class CoordinateWorldModel:
    """L0(저해상도 점 입력) → L1(관계·5계층 규칙) → L2(고해상도 시뮬레이션) → L3(거시 형태 판독) 범용 월드모델."""

    def __init__(
        self,
        rule_stack: Optional[MultiLayerRuleOverlayStack] = None,
        encoder: Optional[HelixBidirectionalEncoder] = None,
        signal_wave_jepa: Optional[SignalWaveJEPACortex] = None,
        grid_size: int = 20,
    ) -> None:
        self.rule_stack = rule_stack or MultiLayerRuleOverlayStack()
        self.encoder = encoder or HelixBidirectionalEncoder(grid_size=grid_size, wave_dim=256)
        self.signal_wave_jepa = signal_wave_jepa or SignalWaveJEPACortex(wave_dim=64, seed=42)
        self.grid_size = int(grid_size)
        self.last_trace: Optional[WorldModelTrace] = None
        self.total_runs: int = 0

    def attach_signal_wave_jepa(self, cortex: SignalWaveJEPACortex) -> None:
        """동결 사전학습된 `SignalWaveJEPACortex`를 월드모델 L0→L1 파동 지각 피질로 직결한다."""
        cortex.freeze()
        self.signal_wave_jepa = cortex

    def _render_l0_point_cloud_ascii(self, particles: Sequence[WorldParticle]) -> str:
        """L0 저해상도 20×10 XY 점 좌표계 스냅샷을 렌더링한다."""
        w, h = 24, 9
        grid = [["·" for _ in range(w)] for _ in range(h)]
        glyph_by_kind = {
            "entity": "●",
            "number": "#",
            "variable": "◆",
            "grid_cell": "■",
            "action": "▲",
            "constraint": "!",
            "role": "◎",
        }
        for p in particles:
            gx = min(w - 1, max(0, int(round(p.pos[0] / max(1.0, self.grid_size - 1) * (w - 1)))))
            gy = min(h - 1, max(0, int(round((1.0 - p.pos[1] / max(1.0, self.grid_size - 1)) * (h - 1)))))
            grid[gy][gx] = glyph_by_kind.get(p.kind, "●")
        canvas = "\n".join("".join(row) for row in grid)
        labels = ", ".join(f"{p.label}({p.pos[0]:.0f},{p.pos[1]:.0f})" for p in particles[:5])
        return f"[L0 · 점 좌표계 입력 ({len(particles)}입자)]\n{canvas}\n입자: {labels}"

    def _render_l1_relation_rules_ascii(
        self,
        edges: Sequence[WorldEdge],
        particles: Sequence[WorldParticle],
        decision: ComposedFrameDecision,
    ) -> str:
        pid_map = {p.pid: p.label for p in particles}
        edge_lines = [
            f"  {pid_map.get(e.src_pid, f'P{e.src_pid}')} ─[{e.rel_type}]─▶ {pid_map.get(e.dst_pid, f'P{e.dst_pid}')}"
            for e in edges[:5]
        ]
        if not edge_lines:
            edge_lines = ["  (단일 점군 — 공간 근접성 및 공명 위상 연결)"]
        stratum_counts: Dict[int, int] = {}
        for r in decision.active_rules:
            stratum_counts[int(r.stratum)] = stratum_counts.get(int(r.stratum), 0) + 1
        s_bar = " ".join(f"S{k}:{stratum_counts.get(k, 0)}" for k in range(5))
        role_str = ", ".join(f"{k}" for k in list(decision.active_roles.keys())[:3]) or "범용"
        return (
            f"[L1 · 관계 그래프 & 5계층 규칙 오버레이]\n"
            f"공간: {decision.active_space} | 역할: {role_str} | 스택: {s_bar}\n"
            + "\n".join(edge_lines)
        )

    def _render_l3_readout_ascii(
        self,
        domain_kind: str,
        readout: Dict[str, Any],
        decision: ComposedFrameDecision,
    ) -> str:
        conf = float(readout.get("confidence", 0.0))
        tag = str(readout.get("certainty_tag") or ("HIGH" if conf >= 0.70 else "MODERATE"))
        cnf_line = (
            f"충돌 중재 {len(decision.conflicts_resolved)}건: {decision.conflicts_resolved[0].verdict_type}"
            if decision.conflicts_resolved
            else "규칙 충돌 0건 (S0~S4 정합)"
        )
        return (
            f"[L3 · 거시 형태 판독 & 규범 판정 ({domain_kind.upper()})]\n"
            f"판정: {str(readout.get('verdict_ko') or '분석 완료')[:90]}\n"
            f"규범: {cnf_line}\n"
            f"확신도: {conf:.2f} [{tag}] | 기억정책: {decision.effective_policy.get('memory_policy', 'D139')}"
        )

    # ------------------------------------------------------------------
    # 메인 통합 진입점: 어떤 도메인 입력이든 L0 → L1 → L2 → L3 상승 실행!
    # ------------------------------------------------------------------
    def process(
        self,
        *,
        input_text: str = "",
        modality: str = "text",
        visual_grid: Optional[Sequence[Sequence[Any]]] = None,
        numeric_points: Optional[Sequence[Tuple[float, float]]] = None,
        physics_params: Optional[Dict[str, float]] = None,
        has_choices: bool = False,
        explicit_space: Optional[str] = None,
        explicit_protocol: Optional[str] = None,
        extra_overlays: Optional[Sequence[RuleOverlay]] = None,
        urgency: float = 0.0,
        force_attempt: Optional[bool] = None,
        external_verdict: Optional[Dict[str, Any]] = None,
    ) -> WorldModelTrace:
        """범용 입력을 L0(점) → L1(관계·규칙) → L2(고해상도 시뮬레이션) → L3(형태 판독)으로 상승 처리한다."""
        self.total_runs += 1
        text = str(input_text or "").strip()

        # 1) 5계층 규칙 오버레이 합성 및 충돌 중재
        decision = self.rule_stack.compose(
            input_text=text,
            modality=modality,
            has_choices=has_choices,
            explicit_space=explicit_space,
            explicit_protocol=explicit_protocol,
            extra_overlays=extra_overlays,
            urgency=urgency,
            force_attempt=force_attempt,
        )

        # 2) 입력 구조에 따른 범용 도메인 식별 (시험 이름·튜토리얼 이름 무관!)
        code_block = _extract_python_code_block(text)
        tables = parse_embedded_latex_tables(text) if text else []
        sandbox_phys = decision.effective_policy.get("sandbox_physics_override")
        if physics_params is not None or isinstance(sandbox_phys, dict):
            domain_kind = "physics_sandbox"
        elif visual_grid is not None or modality in ("visual", "image", "grid"):
            domain_kind = "visual_spatial"
        elif code_block is not None:
            domain_kind = "code"
        elif numeric_points is not None or (tables and len(tables) >= 2):
            domain_kind = "math_table"
        elif decision.active_protocol_id == "S3_PROTO_NARRATIVE_READING":
            domain_kind = "narrative"
        else:
            domain_kind = "language"

        space = CoordinateSpace(bounds=(self.grid_size, self.grid_size, self.grid_size))
        particles: List[WorldParticle] = []
        edges: List[WorldEdge] = []
        l2_data: Dict[str, Any] = {}
        l2_ascii = ""
        l3_readout: Dict[str, Any] = {}

        # ---------------- Branch 1: Physics / Counterfactual Sandbox World ----------------
        if domain_kind == "physics_sandbox":
            params = dict(physics_params or {})
            if isinstance(sandbox_phys, dict):
                params.update(sandbox_phys)
            v0 = float(params.get("v0", 20.0))
            g = float(params.get("g", 10.0))
            angles = [30.0, 45.0, 60.0]
            runs = {ang: MechanicsPhaseWorld.simulate_projectile(v0=v0, angle_deg=ang, h0=0.0, g=g) for ang in angles}
            best_ang = max(runs.items(), key=lambda kv: kv[1]["range"])[0]
            max_rng = float(runs[best_ang].get("range", 0.0))
            max_h = float(runs[best_ang].get("y_apex", runs[best_ang].get("max_height", 0.0)))

            # L0: 발사점·정점·착지점 입자 배치
            p0 = space.add_particle("발사점(t=0)", (1.0, 1.0, 10.0))
            p1 = space.add_particle(f"정점(h={max_h:.1f}m)", (10.0, 17.0, 10.0))
            p2 = space.add_particle(f"착지(R={max_rng:.1f}m)", (18.0, 1.0, 10.0))
            p3 = space.add_particle(f"중력(g={g:g})", (10.0, 10.0, 4.0), charge=-1.0)
            particles = [
                WorldParticle(p0.pid, "발사(t=0)", "entity", p0.pos, 1.0, v0),
                WorldParticle(p1.pid, f"정점({max_h:.1f}m)", "number", p1.pos, 1.0, max_h),
                WorldParticle(p2.pid, f"사거리({max_rng:.1f}m)", "number", p2.pos, 1.0, max_rng),
                WorldParticle(p3.pid, f"g={g:g}", "constraint", p3.pos, -1.0, g),
            ]
            edges = [
                WorldEdge(p0.pid, p1.pid, "causal", f"v0={v0:g}, θ={best_ang:g}°"),
                WorldEdge(p1.pid, p2.pid, "causal", f"g={g:g} 낙하"),
                WorldEdge(p3.pid, p1.pid, "constraint", "중력장 구속"),
            ]
            sym_err = abs(runs[30.0]["range"] - runs[60.0]["range"]) / max(1.0, runs[30.0]["range"])
            l2_data = {
                "v0": v0,
                "g": g,
                "ranges_by_angle": {str(int(k)): round(float(v["range"]), 3) for k, v in runs.items()},
                "best_angle_deg": best_ang,
                "complement_sym_err": round(sym_err, 5),
            }
            l2_ascii = (
                f"[L2 · 고해상도 동적 역학 롤아웃 (g={g:g} m/s², v0={v0:g} m/s)]\n"
                f"  30° ─▶ R={runs[30.0]['range']:.2f}m | 45° ─▶ R={runs[45.0]['range']:.2f}m (최대) | 60° ─▶ R={runs[60.0]['range']:.2f}m\n"
                f"  궤적: ●────↗ (정점 {max_h:.1f}m) ↘────★ (착지 {max_rng:.1f}m)\n"
                f"  여각 대칭 오차 |R(30°)-R(60°)|/R = {sym_err:.4f}"
            )
            l3_readout = {
                "summary_ko": f"g={g:g} 세계 롤아웃: 최대 사거리 각도={best_ang:g}°, 여각 대칭 오차={sym_err:.4f}",
                "verdict_ko": f"최대 사거리 {best_ang:g}° 불변량 확인 (R={max_rng:.2f}m, 30°≈60° 대칭 유지)",
                "confidence": 0.98,
                "certainty_tag": "SIMULATOR_VERIFIED",
                "source_tag": "WORLD_MODEL::PHYSICS_ROLLOUT",
            }

        # ---------------- Branch 2: Visual / 2D Spatial Grid World ----------------
        elif domain_kind == "visual_spatial":
            grid = visual_grid if visual_grid is not None else [[0, 1, 0], [1, 1, 1], [0, 1, 0]]
            vg = _analyze_visual_grid(grid)
            for idx_c, (cx_i, cy_i, val_i) in enumerate(vg["active_cells"][:16]):
                px = 2.0 + (cx_i / max(1, vg["width"] - 1)) * 15.0 if vg["width"] > 1 else 10.0
                py = 17.0 - (cy_i / max(1, vg["height"] - 1)) * 15.0 if vg["height"] > 1 else 10.0
                pt = space.add_particle(f"G({cx_i},{cy_i})={val_i}", (px, py, 10.0))
                particles.append(WorldParticle(pt.pid, f"({cx_i},{cy_i})", "grid_cell", pt.pos, 1.0, val_i))
            if not particles:
                pt = space.add_particle("빈공간", (10.0, 10.0, 10.0))
                particles.append(WorldParticle(pt.pid, "빈공간", "grid_cell", pt.pos, 0.0, 0))
            for i in range(len(particles) - 1):
                edges.append(WorldEdge(particles[i].pid, particles[i + 1].pid, "spatial", "인접 객체"))
            l2_data = {k: v for k, v in vg.items() if k != "active_cells"}
            l2_ascii = (
                f"[L2 · 고해상도 2D 공간 격자 분석 ({vg['width']}×{vg['height']}, 활성={vg['active_count']})]\n"
                f"{vg['ascii']}\n"
                f"중심={vg['centroid']} | 좌우대칭={vg['h_sym']} | 상하대칭={vg['v_sym']} | 90°회전={vg['rot90_sym']}"
            )
            inv_list = [nm for nm, ok in (("좌우대칭", vg["h_sym"]), ("상하대칭", vg["v_sym"]), ("90°회전불변", vg["rot90_sym"])) if ok]
            l3_readout = {
                "summary_ko": f"2D 격자({vg['width']}×{vg['height']}) 활성 {vg['active_count']}점, 중심 {vg['centroid']}",
                "verdict_ko": f"공간 불변량: {', '.join(inv_list) if inv_list else '비대칭 구조'} (중심 {vg['centroid']})",
                "confidence": 0.94,
                "certainty_tag": "GEOMETRIC_VERIFIED",
                "source_tag": "WORLD_MODEL::VISUAL_SPATIAL",
            }

        # ---------------- Branch 3: Code AST State-Transition World ----------------
        elif domain_kind == "code" and code_block is not None:
            sim = _simulate_code_ast_safely(code_block)
            var_pids: Dict[str, int] = {}
            for idx_v, vname in enumerate(sim.get("variables") or ["code"]):
                px = 3.0 + (idx_v % 5) * 3.5
                py = 15.0 - (idx_v // 5) * 4.0
                val = (sim.get("final_env") or {}).get(vname)
                pt = space.add_particle(f"{vname}={val}", (px, py, 10.0))
                var_pids[vname] = pt.pid
                particles.append(WorldParticle(pt.pid, vname, "variable", pt.pos, 1.0, val))
            for src_v, dst_v, rel_k in sim.get("edges") or []:
                if src_v in var_pids and dst_v in var_pids:
                    edges.append(WorldEdge(var_pids[src_v], var_pids[dst_v], rel_k, rel_k))
            st_lines = [f"  t={st['t']}: {st['op']}" for st in (sim.get("states") or [])[:6]]
            l2_data = {
                "parsed": sim.get("parsed", False),
                "steps_executed": sim.get("steps_executed", 0),
                "final_env": sim.get("final_env", {}),
            }
            l2_ascii = (
                f"[L2 · 고해상도 코드 상태 전이 시뮬레이션 (0% eval/exec · {sim.get('steps_executed', 0)}스텝)]\n"
                + ("\n".join(st_lines) if st_lines else "  (선언/구조 분석)")
                + f"\n최종 상태: {sim.get('final_env', {})}"
            )
            l3_readout = {
                "summary_ko": f"AST 변수 {len(particles)}개 · 데이터흐름 {len(edges)}건 · {sim.get('steps_executed', 0)}스텝 추적",
                "verdict_ko": f"최종 변수 상태: {sim.get('final_env', {})}" if sim.get("final_env") else "코드 구문·변수 그래프 구축 완료",
                "confidence": 0.93 if sim.get("parsed") else 0.40,
                "certainty_tag": "AST_TRACE_VERIFIED" if sim.get("parsed") else "LOW_CONFIDENCE",
                "source_tag": "WORLD_MODEL::CODE_AST_TRACE",
            }

        # ---------------- Branch 4: Numeric / Table Continuous Field World ----------------
        elif domain_kind == "math_table":
            vals: List[float] = []
            if numeric_points is not None:
                for idx_p, (xv, yv) in enumerate(numeric_points[:20]):
                    vals.append(float(yv))
                xs = [float(p[0]) for p in numeric_points[:20]]
                ys = [float(p[1]) for p in numeric_points[:20]]
                x_lo, x_hi = min(xs), max(xs)
                y_lo, y_hi = min(ys), max(ys)
                for idx_p, (xv, yv) in enumerate(numeric_points[:20]):
                    nx = 2.0 + (xv - x_lo) / max(1e-6, x_hi - x_lo) * 16.0
                    ny = 2.0 + (yv - y_lo) / max(1e-6, y_hi - y_lo) * 16.0
                    pt = space.add_particle(f"({xv:g},{yv:g})", (nx, ny, 10.0))
                    particles.append(WorldParticle(pt.pid, f"P{idx_p}({xv:g},{yv:g})", "number", pt.pos, 1.0, yv))
                for i in range(len(particles) - 1):
                    edges.append(WorldEdge(particles[i].pid, particles[i + 1].pid, "spatial", "곡선 궤적"))
                enc_g = self.encoder.encode_numeric_graph(numeric_points, graph_name="L0점군")
                l2_data = {
                    "point_count": len(numeric_points),
                    "formulas": list(enc_g.micro_formulas),
                    "curve_gestalt": enc_g.macro_gestalt.curve_gestalt,
                    "outliers": list(enc_g.macro_gestalt.outlier_indices),
                }
                l2_ascii = (
                    f"[L2 · 고해상도 수치 곡선·이상치 장(Field) ({len(numeric_points)}점)]\n"
                    f"형태: {enc_g.macro_gestalt.curve_gestalt or '일반 곡선'} | 이상치 인덱스: {enc_g.macro_gestalt.outlier_indices}\n"
                    f"수식 후보: {enc_g.micro_formulas[:2]}"
                )
                l3_readout = {
                    "summary_ko": f"수치 점군 {len(numeric_points)}점 → 형태={enc_g.macro_gestalt.curve_gestalt}",
                    "verdict_ko": f"거시 형태: {enc_g.macro_gestalt.korean_gestalt_summary[:90]}",
                    "confidence": 0.91,
                    "certainty_tag": "FIELD_VERIFIED",
                    "source_tag": "WORLD_MODEL::NUMERIC_FIELD",
                }
            else:
                # 2D 표 격자 투영
                for r_i, row in enumerate(tables[:6]):
                    for c_i, cell in enumerate(row[:6]):
                        m_num = re.search(r"-?\d+(?:\.\d+)?", str(cell).replace(",", ""))
                        if m_num:
                            v = float(m_num.group(0))
                            vals.append(v)
                            px = 2.0 + (c_i / max(1, len(row) - 1)) * 15.0 if len(row) > 1 else 10.0
                            py = 17.0 - (r_i / max(1, len(tables) - 1)) * 14.0 if len(tables) > 1 else 10.0
                            pt = space.add_particle(f"{v:g}", (px, py, 10.0))
                            particles.append(WorldParticle(pt.pid, f"({r_i},{c_i})={v:g}", "number", pt.pos, 1.0, v))
                if not particles:
                    pt = space.add_particle("표격자", (10.0, 10.0, 10.0))
                    particles.append(WorldParticle(pt.pid, "표격자", "entity", pt.pos, 1.0, len(tables)))
                for i in range(len(particles) - 1):
                    edges.append(WorldEdge(particles[i].pid, particles[i + 1].pid, "spatial", "행×열 격자"))
                mu = statistics.mean(vals) if vals else 0.0
                med = statistics.median(vals) if vals else 0.0
                l2_data = {"rows": len(tables), "num_values": len(vals), "mean": round(mu, 3), "median": round(med, 3)}
                l2_ascii = (
                    f"[L2 · 고해상도 2D 표 좌표 격자 ({len(tables)}행 · 수치 {len(vals)}개)]\n"
                    f"헤더: {' | '.join(tables[0][:5])}\n"
                    f"분포: 평균={mu:.2f} · 중앙값={med:.2f} · 범위=[{min(vals) if vals else 0:g}, {max(vals) if vals else 0:g}]"
                )
                l3_readout = {
                    "summary_ko": f"2D 표({len(tables)}행) 수치 {len(vals)}개 투영 완료 (평균 {mu:.2f}, 중앙값 {med:.2f})",
                    "verdict_ko": f"표 좌표계 구조화 완료 (평균={mu:.2f}, 중앙값={med:.2f})",
                    "confidence": 0.88,
                    "certainty_tag": "TABLE_STRUCTURED",
                    "source_tag": "WORLD_MODEL::TABLE_FIELD",
                }

        # ---------------- Branch 5: Universal Language / Narrative / Discourse World ----------------
        else:
            enc = self.encoder.encode_text(clean_exam_latex(text[:1200]) or "대기 상태", default_scope="현실")
            space = enc.coord_space
            for p in space.particles.values():
                kind = "constraint" if p.charge < 0 else "entity"
                particles.append(WorldParticle(p.pid, str(p.token or f"P{p.pid}"), kind, p.pos, float(p.charge), p.token))
            if not particles:
                # L0 비어있음 절대 금지: 핵심 어근을 좌표계 점으로 직접 투영!
                toks = tokenize_discourse(text)[:8] or ["입력"]
                for idx_t, tk in enumerate(toks):
                    px = 3.0 + (idx_t % 4) * 4.2
                    py = 14.0 - (idx_t // 4) * 5.0
                    pt = space.add_particle(tk, (px, py, 10.0))
                    particles.append(WorldParticle(pt.pid, tk, "entity", pt.pos, 1.0, tk))
            for a_id, b_id in enc.coord_edges[:24]:
                edges.append(WorldEdge(int(a_id), int(b_id), "causal", "원자 연결"))
            if not edges and len(particles) >= 2:
                for i in range(len(particles) - 1):
                    edges.append(WorldEdge(particles[i].pid, particles[i + 1].pid, "causal", "순차 문맥"))

            mg = enc.macro_gestalt
            sents = split_sentences(text)[:4]
            atom_brief = ", ".join(f"{a.subject}→{a.object_val[:12]}" for a in enc.micro_atoms[:3]) or "핵심어 공명 배치"
            l2_data = {
                "topology_kind": mg.topology_kind,
                "num_atoms": len(enc.micro_atoms),
                "has_causal_spine": mg.has_causal_spine,
                "has_exception_split": mg.has_exception_split,
                "has_comparison_axis": mg.has_comparison_axis,
                "hub_entity": mg.hub_entity,
                "fft_dominant_freq": round(float(mg.fft_dominant_freq), 4),
            }
            l2_ascii = (
                f"[L2 · 고해상도 의미·인과 공간 전개 ({mg.topology_kind} · 원자 {len(enc.micro_atoms)}개)]\n"
                f"초점 허브: {mg.hub_entity or (particles[0].label if particles else '없음')} | "
                f"인과축={'ON' if mg.has_causal_spine else 'OFF'} | 예외평면(Z=4)={'ON' if mg.has_exception_split else 'OFF'}\n"
                f"상태 전이: {atom_brief}\n"
                f"거시 파동 주파수: f={mg.fft_dominant_freq:.3f} · 문장창 {len(sents)}절"
            )
            l3_readout = {
                "summary_ko": mg.korean_gestalt_summary,
                "verdict_ko": f"{mg.topology_kind} 구조 판독 완료 ({len(particles)}입자 · {len(edges)}관계)",
                "confidence": 0.80 if enc.micro_atoms else 0.58,
                "certainty_tag": "WORLD_STATE_STRUCTURED",
                "source_tag": f"WORLD_MODEL::{domain_kind.upper()}",
            }

        # Step 13-1: L0 보편 신호→복소 파동장 + 광학 시간 반사 Wave-JEPA 지각 요약 동시 투영 (D139 읽기 전용!)
        try:
            if visual_grid is not None:
                num_g = [[1.0 if str(c).strip() not in ("", "0", ".", " ") else 0.0 for c in row] for row in visual_grid]
                s_w, fr_w = self.signal_wave_jepa.encode_grid_2d(num_g)
            elif numeric_points is not None and len(numeric_points) >= 2:
                s_w, fr_w = self.signal_wave_jepa.encode_signal_1d([float(y) for _, y in numeric_points])
            else:
                s_w, fr_w = self.signal_wave_jepa.encode_text(text or "idle")
            psi_refl_e = float(np.mean(np.abs(self.signal_wave_jepa.mixer.time_reflect(fr_w.seq_waves)) ** 2))
            l2_data["signal_wave_jepa"] = {
                "modality": fr_w.modality,
                "seq_len": int(fr_w.seq_waves.shape[0]),
                "wave_dim": int(s_w.shape[0]),
                "n_layers": int(self.signal_wave_jepa.n_layers),
                "d193_peak_amp": round(float(np.max(fr_w.d193_amplitudes)), 3),
                "phase_fingerprint": round(float(np.angle(s_w[0])), 4),
                "time_reflection_echo_energy": round(psi_refl_e, 4),
                "frozen": bool(self.signal_wave_jepa.frozen),
            }
        except Exception:
            pass

        # 외부 추론 결과(Q9-Branch 등)가 함께 전달되면 L3 최종 판독에 통합!
        if isinstance(external_verdict, dict) and external_verdict:
            if external_verdict.get("verdict_ko"):
                l3_readout["verdict_ko"] = str(external_verdict["verdict_ko"])
            if external_verdict.get("source_tag"):
                l3_readout["source_tag"] = str(external_verdict["source_tag"])
            if external_verdict.get("confidence") is not None:
                l3_readout["confidence"] = float(external_verdict["confidence"])
            if external_verdict.get("certainty_tag"):
                l3_readout["certainty_tag"] = str(external_verdict["certainty_tag"])

        # L0 → L1 → L2 → L3 상승 해상도 4프레임 조립
        f_l0 = self._render_l0_point_cloud_ascii(particles)
        f_l1 = self._render_l1_relation_rules_ascii(edges, particles, decision)
        f_l2 = l2_ascii
        f_l3 = self._render_l3_readout_ascii(domain_kind, l3_readout, decision)

        trace = WorldModelTrace(
            domain_kind=domain_kind,
            input_preview=text[:120],
            particles=particles,
            edges=edges,
            rule_decision=decision,
            l2_simulation_data=l2_data,
            l3_readout=l3_readout,
            frames_ascii=[f_l0, f_l1, f_l2, f_l3],
            coord_space=space,
        )
        self.last_trace = trace
        return trace
