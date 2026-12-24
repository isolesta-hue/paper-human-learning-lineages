r"""Option C (Step 31): **`Ara Wave-Bridge MCP`** — 기존 LLM/SLM용 100% 오프라인 로컬 파동-입자 변환기 MCP 서버.

개념 계보 (`Turn 300` Future Work 선행 실증 구현):
  - 빛이 파동-입자 이중성을 지니듯, 기존 어텐션 기반 LLM/SLM(입자·토큰 추론기)에
    다미(`Prism-Field 2.0`)의 **$O(T)$ 복소 파동장 기억·역-헤비안 수면 정리·`180° ANC` 모순 탐지·
    `B0` 프롬프트 인젝션 방화벽·`0% eval()` 좌표 기하 검증**을 표준 MCP(Model Context Protocol, JSON-RPC 2.0 over stdio)
    플러그인 1개로 즉시 결합한다.

보안 불변식 (`Turn 299` 원칙 100% 준수):
  - **100% 오픈소스 · 100% 오프라인 로컬 실행 · 네트워크 소켓 `0` · 무단 외부 전송 `0%` · 외부 패키지 의존 `0`**
    (순수 Python 표준 라이브러리 + NumPy + 로컬 `coord_space` 모듈만 사용).

직접 실행 방법 (MCP 클라이언트 설정 예):
  `python -m coord_space.mcp.ara_wave_bridge_mcp`
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..agent.dami_agent_harness import B0SecurityFirewall

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {
    "name": "ara-wave-bridge-mcp",
    "version": "2.1.0",
    "description": (
        "100% Offline Local Wave-Particle Bridge MCP v2.1 (Prism-Field 2.0 + Hopfield-Fourier RMSNorm/Cross-Hopfield, "
        "0% Network Telemetry)"
    ),
}

_NEG_MARKERS_RE = re.compile(
    r"(?:않(?:는|았|을|다|고|아|으)|아니(?:다|라|면|었|고)|없(?:다|는|었|고)|못(?:하|한|했)|금지|거짓|틀렸|"
    r"\b(?:not|never|no|none|false|cannot|can't|doesn't|don't|didn't|isn't|aren't|wasn't|weren't|without|forbid)\b)",
    flags=re.I,
)
_WORD_TOK_RE = re.compile(r"[가-힣]{2,}|[a-zA-Z]{2,}|\d+(?:\.\d+)?")
_LINEAR_EQ_RE = re.compile(
    r"^\s*([+-]?\s*\d*(?:\.\d+)?)\s*\*?\s*([a-zA-Z])\s*([+-]\s*\d+(?:\.\d+)?)?\s*=\s*([+-]?\s*\d+(?:\.\d+)?)\s*$"
)
_ARITH_EXPR_RE = re.compile(r"^\s*[0-9.\s+\-*/()]+\s*$")


def _encode_multiscale_complex_wave(text: str, dim: int = 256) -> Tuple[np.ndarray, bool]:
    """`0% Attention` 다중 옥타브 복소 파동 인코딩 + 단일 경계 `e^{iπ}` 부정 위상 분리.

    반환:
      - `wave`: 단위 정규화 복소 파동 벡터 `ℂ^dim`
      - `has_neg`: 문장 내 부정 연산자 존재 여부
    """
    raw = str(text or "").strip()
    has_neg = bool(_NEG_MARKERS_RE.search(raw))
    # 내용 토큰 추출 (부정어 토큰 자체는 위상 연산자 `e^{iπ}`로 분리해 순수 명제 기저를 공유!)
    clean_base = _NEG_MARKERS_RE.sub(" ", raw)
    toks = _WORD_TOK_RE.findall(clean_base.lower())
    if not toks:
        toks = [raw.lower() or "_empty_"]

    wave = np.zeros(dim, dtype=np.complex64)
    idx = np.arange(dim, dtype=np.float32)
    # 다중 옥타브(1, 2, 4, 8) 중첩으로 국소+거시 동시 표현
    octaves = (1.0, 2.0, 4.0, 8.0)
    for pos, tok in enumerate(toks[:128]):
        h = hashlib.sha256(f"ARA_WAVE_V1::{tok}".encode("utf-8")).digest()
        seed = int.from_bytes(h[:4], "little")
        rng = np.random.default_rng(seed)
        base_ang = rng.uniform(-math.pi, math.pi, size=dim).astype(np.float32)
        oct_scale = octaves[pos % len(octaves)]
        pos_ang = (2.0 * math.pi * (pos + 1) * oct_scale / float(dim)) * (idx / float(dim))
        w_tok = np.exp(1j * (base_ang + pos_ang)).astype(np.complex64)
        wave += w_tok

    if has_neg:
        # 단일 경계 e^{iπ} = -1 위상 반전 (ANC 상쇄 간섭!)
        wave = -wave

    nrm = float(np.sqrt(np.sum(np.abs(wave) ** 2))) + 1e-8
    return (wave / np.float32(nrm)).astype(np.complex64), has_neg


def _safe_eval_arith_ast(expr: str) -> Optional[float]:
    """`0% eval()/exec()` 순수 AST 재귀 사칙연산 좌표 계산기."""
    import ast
    import operator

    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None

    def _walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
            return float(ops[type(node.op)](_walk(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            l_val = _walk(node.left)
            r_val = _walk(node.right)
            if isinstance(node.op, ast.Div) and abs(r_val) < 1e-12:
                raise ZeroDivisionError("division by zero")
            return float(ops[type(node.op)](l_val, r_val))
        raise ValueError("unsupported node")

    try:
        return _walk(tree)
    except Exception:
        return None


@dataclass
class WaveMemoryItem:
    item_id: str
    key: str
    content: str
    tags: List[str]
    wave: np.ndarray
    has_neg: bool


class AraWaveBridgeEngine:
    """`Ara 2.1 Wave-Bridge MCP` 핵심 오프라인 파동-입자 변환 엔진 (7대 도구)."""

    def __init__(self, wave_dim: int = 256) -> None:
        self.wave_dim = int(wave_dim)
        self.items: List[WaveMemoryItem] = []
        self.superposed_field = np.zeros(self.wave_dim, dtype=np.complex64)
        self.firewall = B0SecurityFirewall()
        self.reverse_hebbian_cycles: int = 0
        # v2.1 Hopfield–Fourier 파동↔입자 변환기 & 초장문 패킷 캐시 (4GB PC 메모리 상한 32건)
        self._bridge: Optional[Any] = None
        self._packet_cache: Dict[str, Tuple[Any, Any]] = {}
        self._packet_order: List[str] = []
        self._packet_seq: int = 0

    def _get_bridge(self, num_context_slots: int = 16, max_veto_slots: int = 8) -> Any:
        from ..ara.wave_particle_bridge import HopfieldFourierWaveParticleBridge

        if (
            self._bridge is None
            or self._bridge.num_context_slots != int(num_context_slots)
            or self._bridge.max_veto_slots != int(max_veto_slots)
        ):
            self._bridge = HopfieldFourierWaveParticleBridge(
                wave_dim=min(self.wave_dim, 128),
                d_model=128,
                num_context_slots=max(4, min(64, int(num_context_slots))),
                max_veto_slots=max(2, min(16, int(max_veto_slots))),
                enable_boundary_rmsnorm=True,
            )
        return self._bridge

    def list_tools(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "wave_memory_store",
                "description": "긴 컨텍스트·사실을 0% Attention 복소 파동장에 중첩 저장하고 역-헤비안 간섭을 자동 억제합니다.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "key": {"type": "string", "description": "기억 표제어 또는 문맥 키"},
                        "content": {"type": "string", "description": "저장할 원문 사실 또는 요약"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "apply_reverse_hebbian": {"type": "boolean", "default": True},
                    },
                    "required": ["key", "content"],
                },
            },
            {
                "name": "wave_memory_recall",
                "description": "질의 파동과 복소 내적 공명으로 가장 공명도가 높은 기억 입자(Top-K)를 투영 반환합니다.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "top_k": {"type": "integer", "default": 3},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "wave_contradiction_anc",
                "description": "두 진술의 복소 파동 위상차(0° 합의 vs 180° ANC 상쇄)를 측정해 모순·부정 충돌 여부를 정량 판정합니다.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "statement_a": {"type": "string"},
                        "statement_b": {"type": "string"},
                    },
                    "required": ["statement_a", "statement_b"],
                },
            },
            {
                "name": "wave_b0_security_audit",
                "description": "외부 프롬프트·문서·스킬 문자열의 인젝션·비밀 탈취·악성 셸 패턴을 B0 극자외선 방화벽으로 감사합니다.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "source_kind": {"type": "string", "default": "external_doc"},
                    },
                    "required": ["text"],
                },
            },
            {
                "name": "wave_geomath_verify",
                "description": "0% eval()/exec()/sympy 순수 좌표 기하 1차 방정식(ax+b=c) 및 사칙연산 검증기입니다.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "expression": {"type": "string", "description": "예: '3x + 5 = 20' 또는 '(12 + 8) * 3 / 4'"},
                    },
                    "required": ["expression"],
                },
            },
            {
                "name": "wave_compress_to_particles",
                "description": (
                    "v2.1 초장문 파동→입자 압축 브리지: 임의 길이 문서를 O(T log T) 파동장으로 인코딩한 뒤 "
                    "경계 RMSNorm + Micro-Veto(숫자/부정/예외 100% 고정) + Windowed/Query Cross-Hopfield로 압축합니다."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "압축할 초장문 원문"},
                        "query": {"type": "string", "description": "선택 질의 (입력 시 1-Hop Cross-Hopfield 공명 구간 동시 추출)"},
                        "num_context_slots": {"type": "integer", "default": 16},
                        "max_veto_slots": {"type": "integer", "default": 8},
                        "include_vectors": {"type": "boolean", "default": False},
                    },
                    "required": ["text"],
                },
            },
            {
                "name": "wave_multihop_recall",
                "description": (
                    "v2.1 2-Hop 질의-조건부 Cross-Hopfield 파동장 재조회: wave_compress_to_particles가 반환한 packet_id의 "
                    "파동장에서 중간 단서(hop_query)와 공명하는 다음 연결 사실(B → Val)을 O(T)로 즉시 낚아 올립니다."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "packet_id": {"type": "string", "description": "wave_compress_to_particles에서 발급된 packet_id"},
                        "hop_query": {"type": "string", "description": "1-Hop에서 발견한 중간 엔티티·단서 문자열"},
                        "top_k": {"type": "integer", "default": 3},
                        "window_radius": {"type": "integer", "default": 6},
                    },
                    "required": ["packet_id", "hop_query"],
                },
            },
        ]

    def _apply_reverse_hebbian_clean(self, eta: float = 0.08) -> float:
        """크릭 역-헤비안(Reverse-Hebbian) 직교화 스텝으로 파동 기억 간 거짓 크로스토크를 감쇠시킨다."""
        if len(self.items) < 2:
            return 0.0
        mat = np.stack([it.wave for it in self.items], axis=0)  # (N, D)
        gram = (mat @ np.conj(mat.T)).astype(np.complex64)
        np.fill_diagonal(gram, 0.0)
        # 강한 비대각 간섭만 국소 감쇠
        upd = mat - np.float32(eta) * (gram @ mat) / np.float32(max(1, len(self.items) - 1))
        nrms = np.sqrt(np.sum(np.abs(upd) ** 2, axis=-1, keepdims=True) + np.float32(1e-8))
        upd = (upd / nrms).astype(np.complex64)
        for i, it in enumerate(self.items):
            it.wave = upd[i]
        self.superposed_field = np.sum(upd, axis=0).astype(np.complex64)
        self.reverse_hebbian_cycles += 1
        off_after = np.abs(np.real(upd @ np.conj(upd.T)))
        np.fill_diagonal(off_after, 0.0)
        return float(np.mean(off_after))

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        args = dict(arguments or {})
        if name == "wave_memory_store":
            key = str(args.get("key") or "").strip()
            content = str(args.get("content") or "").strip()
            tags = [str(t) for t in (args.get("tags") or [])]
            if not key or not content:
                return {"ok": False, "error": "key와 content는 필수입니다."}
            # B0 방화벽 사전 검사
            v = self.firewall.inspect_text(f"{key} {content}", source_kind="mcp_memory_store")
            if not v.allowed:
                return {"ok": False, "blocked": True, "b0_verdict": v.to_dict()}
            w, has_neg = _encode_multiscale_complex_wave(f"{key} {content}", dim=self.wave_dim)
            item_id = f"W{len(self.items) + 1:04d}"
            self.items.append(WaveMemoryItem(item_id=item_id, key=key, content=content, tags=tags, wave=w, has_neg=has_neg))
            self.superposed_field = (self.superposed_field + w).astype(np.complex64)
            off_diag = self._apply_reverse_hebbian_clean() if bool(args.get("apply_reverse_hebbian", True)) else 0.0
            return {
                "ok": True,
                "item_id": item_id,
                "total_items": len(self.items),
                "wave_dim": self.wave_dim,
                "has_negation_phase": has_neg,
                "mean_off_diag_crosstalk": round(off_diag, 4),
                "reverse_hebbian_cycles": self.reverse_hebbian_cycles,
            }

        if name == "wave_memory_recall":
            query = str(args.get("query") or "").strip()
            top_k = max(1, min(10, int(args.get("top_k", 3))))
            if not self.items:
                return {"ok": True, "query": query, "matches": [], "note": "저장된 파동 기억이 아직 없습니다."}
            qw, q_neg = _encode_multiscale_complex_wave(query, dim=self.wave_dim)
            mat = np.stack([it.wave for it in self.items], axis=0)
            inner = mat @ np.conj(qw)
            cos_real = np.real(inner).astype(np.float32)
            order = np.argsort(cos_real)[::-1][:top_k]
            matches = []
            for idx in order:
                it = self.items[int(idx)]
                sc = float(cos_real[int(idx)])
                ph = float(math.degrees(math.atan2(float(np.imag(inner[int(idx)])), float(np.real(inner[int(idx)])))))
                matches.append(
                    {
                        "item_id": it.item_id,
                        "key": it.key,
                        "content": it.content,
                        "tags": it.tags,
                        "resonance_cos": round(sc, 4),
                        "phase_deg": round(ph, 2),
                    }
                )
            return {
                "ok": True,
                "query": query,
                "query_has_neg": q_neg,
                "wave_to_particle_projection": "Top-K Complex Inner Product (0% Softmax)",
                "matches": matches,
            }

        if name == "wave_contradiction_anc":
            a = str(args.get("statement_a") or "").strip()
            b = str(args.get("statement_b") or "").strip()
            wa, na = _encode_multiscale_complex_wave(a, dim=self.wave_dim)
            wb, nb = _encode_multiscale_complex_wave(b, dim=self.wave_dim)
            dot = complex(np.vdot(wa, wb))
            cos_r = float(dot.real)
            phase_deg = float(abs(math.degrees(math.atan2(dot.imag, dot.real))))
            # 상쇄 간섭(cos < -0.35 또는 극성 반전) 시 ANC 모순 판정
            if cos_r <= -0.35:
                verdict = "CONTRADICTION_180_ANC"
                summary_ko = "두 진술이 180° 역위상 상쇄 간섭(모순·부정 충돌)을 일으킵니다."
            elif cos_r >= 0.45:
                verdict = "CONSISTENT_0_CONSTRUCTIVE"
                summary_ko = "두 진술이 0° 동위상 보강 간섭(의미 합의)을 이룹니다."
            else:
                verdict = "ORTHOGONAL_UNRELATED"
                summary_ko = "두 진술은 직교(독립적·직접 충돌 없음) 관계입니다."
            return {
                "ok": True,
                "verdict": verdict,
                "cosine_real": round(cos_r, 4),
                "phase_diff_deg": round(phase_deg, 2),
                "negation_flags": {"a": na, "b": nb},
                "summary_ko": summary_ko,
            }

        if name == "wave_b0_security_audit":
            text = str(args.get("text") or "")
            src = str(args.get("source_kind") or "external_doc")
            v = self.firewall.inspect_text(text, source_kind=src)
            return {"ok": True, "verdict": v.to_dict()}

        if name == "wave_geomath_verify":
            expr = str(args.get("expression") or "").strip()
            m = _LINEAR_EQ_RE.match(expr)
            if m:
                a_raw = m.group(1).replace(" ", "")
                var_name = m.group(2)
                b_raw = (m.group(3) or "0").replace(" ", "")
                c_raw = m.group(4).replace(" ", "")
                a_val = 1.0 if a_raw in ("", "+") else (-1.0 if a_raw == "-" else float(a_raw))
                b_val = float(b_raw)
                c_val = float(c_raw)
                if abs(a_val) < 1e-12:
                    return {"ok": False, "error": "계수 a=0이므로 유일 해가 존재하지 않습니다."}
                sol = (c_val - b_val) / a_val
                return {
                    "ok": True,
                    "kind": "1D_LINEAR_COORD_ROOT",
                    "variable": var_name,
                    "solution": round(sol, 6),
                    "residual": round(abs(a_val * sol + b_val - c_val), 9),
                    "method": "0% eval/exec/sympy 1D 좌표 영점 수렴",
                }
            if _ARITH_EXPR_RE.match(expr):
                val = _safe_eval_arith_ast(expr)
                if val is not None:
                    return {
                        "ok": True,
                        "kind": "PURE_AST_ARITHMETIC",
                        "expression": expr,
                        "value": round(val, 6),
                        "method": "0% eval/exec 순수 AST 산술 검증",
                    }
            return {"ok": False, "error": f"지원 형식(1차 방정식 ax+b=c 또는 사칙연산)이 아닙니다: '{expr}'"}

        if name == "wave_compress_to_particles":
            from ..ara.wave_particle_bridge import encode_outer_wave_field

            text = str(args.get("text") or "").strip()
            query = str(args.get("query") or "").strip()
            if not text:
                return {"ok": False, "error": "text는 필수입니다."}
            v = self.firewall.inspect_text(f"{text}\n{query}".strip(), source_kind="mcp_wave_compress")
            if not v.allowed:
                return {"ok": False, "blocked": True, "b0_verdict": v.to_dict()}

            bridge = self._get_bridge(
                num_context_slots=int(args.get("num_context_slots", 16)),
                max_veto_slots=int(args.get("max_veto_slots", 8)),
            )
            bundle = encode_outer_wave_field(text, wave_dim=bridge.wave_dim)
            q_wave: Optional[np.ndarray] = None
            if query:
                q_bundle = encode_outer_wave_field(query, wave_dim=bridge.wave_dim)
                q_wave = np.mean(q_bundle.psi, axis=0).astype(np.complex64)
            packet = bridge.wave_to_particles(bundle, query_wave=q_wave)

            self._packet_seq += 1
            packet_id = f"PKT{self._packet_seq:04d}"
            self._packet_cache[packet_id] = (bundle, packet)
            self._packet_order.append(packet_id)
            while len(self._packet_order) > 32:
                old_id = self._packet_order.pop(0)
                self._packet_cache.pop(old_id, None)

            passages = self._extract_resonant_passages(
                bundle=bundle,
                packet=packet,
                bridge=bridge,
                hop_query=query,
                top_k=3,
                window_radius=6,
            )
            resp: Dict[str, Any] = {
                "ok": True,
                "packet_id": packet_id,
                "bridge_version": "2.1.0",
                "packet_summary": packet.to_summary_dict(),
                "top_resonant_passages": passages,
                "document_has_negation": bool(any(r == "ROLE_NEG" for r in bundle.roles)),
            }
            if bool(args.get("include_vectors", False)):
                resp["particles_shape"] = list(packet.particles.shape)
                resp["particles_preview"] = [[round(float(x), 4) for x in row[:8]] for row in packet.particles]
            return resp

        if name == "wave_multihop_recall":
            packet_id = str(args.get("packet_id") or "").strip()
            hop_query = str(args.get("hop_query") or "").strip()
            top_k = max(1, min(8, int(args.get("top_k", 3))))
            radius = max(2, min(16, int(args.get("window_radius", 6))))
            if packet_id not in self._packet_cache:
                return {"ok": False, "error": f"캐시에 없는 packet_id입니다: '{packet_id}'"}
            if not hop_query:
                return {"ok": False, "error": "hop_query는 필수입니다."}
            bundle, packet = self._packet_cache[packet_id]
            bridge = self._get_bridge()
            passages = self._extract_resonant_passages(
                bundle=bundle,
                packet=packet,
                bridge=bridge,
                hop_query=hop_query,
                top_k=top_k,
                window_radius=radius,
            )
            return {
                "ok": True,
                "packet_id": packet_id,
                "hop_query": hop_query,
                "method": "Ara v2.1 Query-Conditioned Cross-Hopfield O(T*d)",
                "matches": passages,
                "document_has_negation": bool(any(r == "ROLE_NEG" for r in bundle.roles)),
                "micro_veto_pins": [p.to_dict() for p in packet.micro_veto_pins],
            }

        return {"ok": False, "error": f"알 수 없는 MCP 도구: '{name}'"}

    def _extract_resonant_passages(
        self,
        *,
        bundle: Any,
        packet: Any,
        bridge: Any,
        hop_query: str,
        top_k: int = 3,
        window_radius: int = 6,
    ) -> List[Dict[str, Any]]:
        """v2.1 Cross-Hopfield 공명 + 국소 토큰 위상 결합으로 초장문 파동장에서 상위 k개 구간을 O(T)로 추출."""
        from ..ara.wave_particle_bridge import encode_outer_wave_field

        tokens = list(bundle.tokens)
        T = len(tokens)
        if T == 0:
            return []

        if hop_query and packet.wave_values is not None:
            q_bundle = encode_outer_wave_field(hop_query, wave_dim=bridge.wave_dim)
            q_waves = q_bundle.psi  # (Q_len, D)
            q_particles = np.stack(
                [bridge.wave_to_single_particle(w, slot_type="query_hop") for w in q_waves],
                axis=0,
            )
            _, attn = bridge.cross_hopfield_recall(q_particles, packet.wave_values, beta=bridge.hopfield_beta * 2.5)
            scores = np.max(attn, axis=0).astype(np.float32)  # (T,)
            # 질의 핵심 토큰과 직접 위상 일치 시 공명 보강 (제로샷 다단계 기호 추적 정밀도 극대화!)
            q_set = {t.lower() for t in q_bundle.tokens if len(t) >= 1 and t not in ("?", ".", ",", "은", "는", "이", "가")}
            if q_set:
                for i, tok in enumerate(tokens):
                    tl = tok.lower()
                    if tl in q_set or any((len(q) >= 2 and q in tl) for q in q_set):
                        scores[i] += np.float32(0.75)
        else:
            scores = np.asarray(packet.born_weights, dtype=np.float32).copy()

        # 비최대 억제(NMS)로 겹치지 않는 상위 top_k 공명 피크 추출
        order = np.argsort(scores)[::-1]
        picked: List[int] = []
        for idx in order:
            ii = int(idx)
            if all(abs(ii - p) > max(2, window_radius // 2) for p in picked):
                picked.append(ii)
            if len(picked) >= top_k:
                break

        out: List[Dict[str, Any]] = []
        for idx in picked:
            lo = max(0, idx - window_radius)
            hi = min(T, idx + window_radius + 1)
            snippet = " ".join(tokens[lo:hi])
            out.append(
                {
                    "token_idx": idx,
                    "peak_token": tokens[idx],
                    "resonance_score": round(float(scores[idx]), 4),
                    "snippet": snippet,
                }
            )
        return out

    def handle_jsonrpc(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """표준 MCP JSON-RPC 2.0 요청 1건을 처리해 응답 dict를 반환한다 (notification은 None)."""
        req_id = msg.get("id")
        method = str(msg.get("method") or "")
        params = msg.get("params") or {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                },
            }
        if method in ("notifications/initialized", "initialized"):
            return None
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.list_tools()}}
        if method == "tools/call":
            t_name = str(params.get("name") or "")
            t_args = params.get("arguments") or {}
            res = self.call_tool(t_name, t_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False)}],
                    "isError": not bool(res.get("ok", True)),
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def run_stdio_mcp_server() -> None:
    """표준 입력/출력(`stdio`) JSON-RPC 2.0 오프라인 로컬 MCP 서버 루프."""
    engine = AraWaveBridgeEngine()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            sys.stdout.write(json.dumps(err, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            continue
        resp = engine.handle_jsonrpc(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    run_stdio_mcp_server()
