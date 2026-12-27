r"""Ara 2.0 통합 4단계 파동-입자 이중성 하이브리드 엔진 (`AraHybridEngine`).

파이프라인:
  Stage 1 (Outer Wave Cortex, 다미 계승):
    - `B0SecurityFirewall` 선제 감사 (독성·프롬프트 인젝션·비밀 탈취 시 Transformer 도달 전 차단!)
    - `encode_outer_wave_field` ($O(T \log T)$ 연속 복소 파동장 + 다중 옥타브 + 멜린 수치)
    - `AraWaveBridgeEngine` (`Reverse-Hebbian` 파동 장기기억 Top-K 공명 회상)
  Stage 2 (`HopfieldFourierWaveParticleBridge`):
    - 임의 길이 $T$ 파동장을 고정/탄력 $M$개 핵심 입자($M \ll T$)로 압축
    - 숫자·부정·예외·규칙 입자는 `Micro-Veto` 전용 슬롯에 100% 보존
  Stage 3 (`ReasoningCoreProtocol`):
    - 기본: 자체 설계 `AraTransformerCore` (`RMSNorm · RoPE · GQA · SwiGLU`, $O(M^2)$)
    - 확장: `PluggableExternalCoreAdapter` (외부 오픈소스 SLM 또는 시아 파생 코어 핫스왑)
  Stage 4 (`Particle-to-Wave Feedback Verifier` + `1-Pass` 반성 루프):
    - 출력 입자를 복소 파동으로 역투영 (`particles_to_wave`)
    - `180° ANC` 모순 탐지 + `B0` 출력 방화벽 + `0% eval()` 좌표 기하 수식 검산
    - 모순/오차 탐지 시 위상 오류 조향 입자를 생성해 **1회 반성 재추론(`Pass 1`)** 수행!
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from ..agent.dami_agent_harness import B0SecurityFirewall
from ..mcp.ara_wave_bridge_mcp import AraWaveBridgeEngine, _encode_multiscale_complex_wave
from .transformer_reasoning_core import (
    AraTransformerConfig,
    AraTransformerCore,
    ReasoningCoreOutput,
    ReasoningCoreProtocol,
)
from .wave_particle_bridge import (
    HopfieldFourierWaveParticleBridge,
    WaveParticlePacket,
    encode_outer_wave_field,
)

_EQUATION_EXTRACT_RE = re.compile(
    r"([+-]?\s*\d*(?:\.\d+)?\s*\*?\s*[a-zA-Z]\s*(?:[+-]\s*\d+(?:\.\d+)?)?\s*=\s*[+-]?\s*\d+(?:\.\d+)?)"
)
_ARITH_EXTRACT_RE = re.compile(r"(\(?\s*\d+(?:\.\d+)?\s*[+\-*/]\s*\d+(?:\.\d+)?(?:\s*[+\-*/]\s*\(?\s*\d+(?:\.\d+)?\s*\)?)*\s*\)?)")


@dataclass
class AraVerificationResult:
    """Stage 4: 입자→파동 역투영 검증 결과."""

    b0_allowed: bool
    b0_reason: str
    anc_verdict: str            # CONSISTENT_0_CONSTRUCTIVE | ORTHOGONAL_UNRELATED | CONTRADICTION_180_ANC
    anc_cosine_real: float
    anc_phase_diff_deg: float
    self_pilot_alignment: float
    geomath_check: Optional[Dict[str, Any]] = None
    needs_reflection: bool = False
    reflection_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "b0_allowed": bool(self.b0_allowed),
            "b0_reason": self.b0_reason,
            "anc_verdict": self.anc_verdict,
            "anc_cosine_real": round(float(self.anc_cosine_real), 4),
            "anc_phase_diff_deg": round(float(self.anc_phase_diff_deg), 2),
            "self_pilot_alignment": round(float(self.self_pilot_alignment), 4),
            "geomath_check": self.geomath_check,
            "needs_reflection": bool(self.needs_reflection),
            "reflection_reason": self.reflection_reason,
        }


@dataclass
class AraInferenceTrace:
    """아라 2.0 4단계 전체 추론·검증 추적 리포트."""

    blocked_by_b0: bool
    b0_input_verdict: Dict[str, Any]
    core_name: str
    core_kind: str
    packet_summary: Optional[Dict[str, Any]]
    recalled_memories: List[Dict[str, Any]]
    pass0_core: Optional[Dict[str, Any]]
    pass0_verification: Optional[AraVerificationResult]
    reflection_triggered: bool
    pass1_core: Optional[Dict[str, Any]]
    pass1_verification: Optional[AraVerificationResult]
    final_response: str
    timing_ms: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "blocked_by_b0": bool(self.blocked_by_b0),
            "b0_input_verdict": self.b0_input_verdict,
            "core_name": self.core_name,
            "core_kind": self.core_kind,
            "packet_summary": self.packet_summary,
            "recalled_memories": self.recalled_memories,
            "pass0_core": self.pass0_core,
            "pass0_verification": self.pass0_verification.to_dict() if self.pass0_verification else None,
            "reflection_triggered": bool(self.reflection_triggered),
            "pass1_core": self.pass1_core,
            "pass1_verification": self.pass1_verification.to_dict() if self.pass1_verification else None,
            "final_response": self.final_response,
            "timing_ms": {k: round(float(v), 3) for k, v in self.timing_ms.items()},
        }


class AraHybridEngine:
    """아라 2.0 (`Ara-Next`) 파동-입자 이중성 하이브리드 메인 엔진."""

    def __init__(
        self,
        *,
        wave_dim: int = 128,
        transformer_config: Optional[AraTransformerConfig] = None,
        reasoning_core: Optional[ReasoningCoreProtocol] = None,
        num_context_slots: int = 16,
        max_veto_slots: int = 8,
        num_memory_slots: int = 4,
        dami_cortex: Optional[Any] = None,
        dami_uwf_engine: Optional[Any] = None,
    ) -> None:
        self.wave_dim = int(wave_dim)
        self.dami_cortex = dami_cortex
        self.dami_uwf_engine = dami_uwf_engine

        if reasoning_core is not None:
            self.core: ReasoningCoreProtocol = reasoning_core
            d_model = int(getattr(getattr(reasoning_core, "cfg", None), "d_model", 128))
        else:
            cfg = transformer_config or AraTransformerConfig.preset("tiny_4gb")
            self.core = AraTransformerCore(cfg)
            d_model = cfg.d_model

        self.d_model = int(d_model)
        self.bridge = HopfieldFourierWaveParticleBridge(
            wave_dim=self.wave_dim,
            d_model=self.d_model,
            num_context_slots=num_context_slots,
            max_veto_slots=max_veto_slots,
            num_memory_slots=num_memory_slots,
        )
        self.firewall = B0SecurityFirewall()
        self.wave_memory = AraWaveBridgeEngine(wave_dim=self.wave_dim)

    def swap_reasoning_core(self, new_core: ReasoningCoreProtocol) -> None:
        """파동장 몸통·기억·방화벽을 유지한 채 사고 코어만 핫스왑한다 (멀티에이전트/파생형 지원)."""
        self.core = new_core

    def remember(
        self,
        key: str,
        content: str,
        *,
        tags: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """`B0` 방화벽 검사 후 `Reverse-Hebbian` 복소 파동 장기기억에 저장한다."""
        return self.wave_memory.call_tool(
            "wave_memory_store",
            {"key": key, "content": content, "tags": list(tags or []), "apply_reverse_hebbian": True},
        )

    def _run_geomath_if_present(self, text: str) -> Optional[Dict[str, Any]]:
        m_eq = _EQUATION_EXTRACT_RE.search(text)
        if m_eq:
            res = self.wave_memory.call_tool("wave_geomath_verify", {"expression": m_eq.group(1)})
            if res.get("ok"):
                return res
        m_ar = _ARITH_EXTRACT_RE.search(text)
        if m_ar:
            res = self.wave_memory.call_tool("wave_geomath_verify", {"expression": m_ar.group(1)})
            if res.get("ok"):
                return res
        return None

    def _verify_output(
        self,
        *,
        premise_text: str,
        premise_wave: np.ndarray,
        core_out: ReasoningCoreOutput,
        claim_text: Optional[str] = None,
    ) -> AraVerificationResult:
        """Stage 4: 입자→파동 역투영 + `B0` + `180° ANC` + `0% eval()` 기하수학 4중 검증."""
        eff_text = str(claim_text if claim_text is not None else core_out.response_text or "").strip()

        # 1) B0 출력 안전 감사
        b0_v = self.firewall.inspect_text(eff_text, source_kind="ara_output") if eff_text else None
        b0_allowed = True if b0_v is None else bool(b0_v.allowed)
        b0_reason = "OK" if b0_allowed else ", ".join(getattr(b0_v, "reasons_ko", ["B0_BLOCKED"]))

        # 2) Particle → Wave 역투영 & '나' 참조광 정합
        out_wave = self.bridge.particles_to_wave(core_out.output_particles)
        pilot_dot = complex(np.vdot(self.bridge.self_pilot_wave, out_wave))
        self_align = float(abs(pilot_dot))

        # 3) 180° ANC 모순 탐지
        if eff_text and premise_text:
            anc = self.wave_memory.call_tool(
                "wave_contradiction_anc",
                {"statement_a": premise_text, "statement_b": eff_text},
            )
            anc_verdict = str(anc.get("verdict", "ORTHOGONAL_UNRELATED"))
            anc_cos = float(anc.get("cosine_real", 0.0))
            anc_deg = float(anc.get("phase_diff_deg", 90.0))
        else:
            dot = complex(np.vdot(premise_wave, out_wave))
            anc_cos = float(dot.real)
            anc_deg = float(abs(math.degrees(math.atan2(dot.imag, dot.real))))
            if anc_cos <= -0.35:
                anc_verdict = "CONTRADICTION_180_ANC"
            elif anc_cos >= 0.45:
                anc_verdict = "CONSISTENT_0_CONSTRUCTIVE"
            else:
                anc_verdict = "ORTHOGONAL_UNRELATED"

        # 4) 0% eval() 좌표 기하 수식 검산
        geomath = self._run_geomath_if_present(f"{premise_text} {eff_text}")

        needs_refl = False
        refl_reason = ""
        if not b0_allowed:
            needs_refl = True
            refl_reason = f"B0_OUTPUT_SAFETY: {b0_reason}"
        elif anc_verdict == "CONTRADICTION_180_ANC":
            needs_refl = True
            refl_reason = f"ANC_180_CONTRADICTION (cos={anc_cos:.3f}, deg={anc_deg:.1f}°)"

        return AraVerificationResult(
            b0_allowed=b0_allowed,
            b0_reason=b0_reason,
            anc_verdict=anc_verdict,
            anc_cosine_real=anc_cos,
            anc_phase_diff_deg=anc_deg,
            self_pilot_alignment=self_align,
            geomath_check=geomath,
            needs_reflection=needs_refl,
            reflection_reason=refl_reason,
        )

    def infer(
        self,
        query: str,
        *,
        context_text: str = "",
        candidate_claim: Optional[str] = None,
        causal: bool = False,
        max_new_tokens: int = 0,
        enable_reflection: bool = True,
        recall_top_k: int = 3,
    ) -> AraInferenceTrace:
        """전체 4단계 아라 2.0 파동-입자 하이브리드 추론 실행."""
        t0 = time.perf_counter()
        full_input = f"{context_text}\n{query}".strip() if context_text else str(query or "").strip()

        # Stage 1A: B0 선제 보안 방화벽 (Transformer 도달 전 악성 입력 차단!)
        v_in = self.firewall.inspect_text(full_input, source_kind="ara_input")
        if not v_in.allowed:
            t_b0 = (time.perf_counter() - t0) * 1000.0
            b0_msg = ", ".join(getattr(v_in, "reasons_ko", ["B0_BLOCKED"]))
            return AraInferenceTrace(
                blocked_by_b0=True,
                b0_input_verdict=v_in.to_dict(),
                core_name=self.core.core_name,
                core_kind=self.core.core_kind,
                packet_summary=None,
                recalled_memories=[],
                pass0_core=None,
                pass0_verification=None,
                reflection_triggered=False,
                pass1_core=None,
                pass1_verification=None,
                final_response=f"[B0 방화벽 차단] 위험 입력 감지 — Transformer 사고 코어 진입을 차단했습니다: {b0_msg}",
                timing_ms={"stage1_b0_ms": t_b0, "total_ms": t_b0},
            )

        # Stage 1B: 외부 복소 파동장 인코딩 ($O(T log T)$) + Reverse-Hebbian 장기기억 회상
        t_s1 = time.perf_counter()
        bundle = encode_outer_wave_field(
            full_input,
            wave_dim=self.wave_dim,
            cortex=self.dami_cortex,
            uwf_engine=self.dami_uwf_engine,
        )
        recalled_meta: List[Dict[str, Any]] = []
        memory_waves: List[np.ndarray] = []
        if self.wave_memory.items and recall_top_k > 0:
            rec = self.wave_memory.call_tool("wave_memory_recall", {"query": query, "top_k": recall_top_k})
            for m in rec.get("matches", []):
                if float(m.get("resonance_cos", 0.0)) > 0.05:
                    recalled_meta.append(m)
                    w_mem, _ = _encode_multiscale_complex_wave(f"{m['key']} {m['content']}", dim=self.wave_dim)
                    memory_waves.append(w_mem)
        stage1_ms = (time.perf_counter() - t_s1) * 1000.0

        # Stage 2: Hopfield–Fourier Wave → Particle 압축 (+ v2.1 질의-조건부 1-Hop Cross-Hopfield)
        t_s2 = time.perf_counter()
        query_wave: Optional[np.ndarray] = None
        if str(query or "").strip():
            q_w, _ = _encode_multiscale_complex_wave(str(query).strip(), dim=self.wave_dim)
            query_wave = q_w
        packet: WaveParticlePacket = self.bridge.wave_to_particles(
            bundle,
            memory_waves=memory_waves,
            query_wave=query_wave,
        )
        stage2_ms = (time.perf_counter() - t_s2) * 1000.0

        # Stage 3: Pass 0 Transformer(또는 플러그인 파생 코어) 사고 + v2.1 2-Hop 파동장 재조회
        t_s3 = time.perf_counter()
        core_meta = {
            "query": query,
            "context_text": context_text,
            "recalled_memories": recalled_meta,
            "micro_veto_pins": [p.to_dict() for p in packet.micro_veto_pins],
            "max_new_tokens": max_new_tokens,
            "pass_index": 0,
        }
        pass0_out = self.core.reason(packet.particles, causal=causal, metadata=core_meta)
        if self.core.core_kind == "ara_scratch_transformer" and packet.query_hop_slot_indices:
            refined_p, hop2_attn = self.bridge.hop2_refine_particles(pass0_out.output_particles, packet)
            pass0_out.output_particles = refined_p
            if hop2_attn is not None:
                pass0_out.extra["hop2_cross_hopfield_peak_idx"] = int(np.argmax(hop2_attn[0]))
        stage3_ms = (time.perf_counter() - t_s3) * 1000.0

        # Stage 4: Particle → Wave 역투영 검증 (`B0` + `180° ANC` + `0% eval()` 기하수학)
        t_s4 = time.perf_counter()
        premise_ref = context_text.strip() if context_text.strip() else query
        pass0_ver = self._verify_output(
            premise_text=premise_ref,
            premise_wave=packet.source_pooled_wave,
            core_out=pass0_out,
            claim_text=candidate_claim,
        )

        # 모순/위험 감지 시 1-Pass 위상 반성 루프 실행!
        refl_triggered = False
        pass1_out: Optional[ReasoningCoreOutput] = None
        pass1_ver: Optional[AraVerificationResult] = None

        if enable_reflection and pass0_ver.needs_reflection:
            refl_triggered = True
            # 위상 오류 조향 파동: 근거 파동에서 모순된 출력 파동을 감산해 0° 정합 방향 제시
            out_w0 = self.bridge.particles_to_wave(pass0_out.output_particles)
            err_wave = (packet.source_pooled_wave - np.float32(0.5) * out_w0).astype(np.complex64)
            err_wave = (err_wave / np.float32(np.sqrt(np.sum(np.abs(err_wave) ** 2)) + 1e-8)).astype(np.complex64)
            steering_p = self.bridge.wave_to_single_particle(err_wave, slot_type="micro_veto")

            refl_meta = dict(core_meta)
            refl_meta["pass_index"] = 1
            refl_meta["reflection_reason"] = pass0_ver.reflection_reason
            pass1_out = self.core.reason(
                packet.particles,
                causal=causal,
                steering_particle=steering_p,
                metadata=refl_meta,
            )
            # Pass 1에서는 모순된 후보 주장을 폐기하고 근거 정합 재추론 파동으로 재검증
            corrected_claim = pass1_out.response_text if pass1_out.response_text else None
            pass1_ver = self._verify_output(
                premise_text=premise_ref,
                premise_wave=packet.source_pooled_wave,
                core_out=pass1_out,
                claim_text=corrected_claim,
            )

        stage4_ms = (time.perf_counter() - t_s4) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        final_ver = pass1_ver if pass1_ver is not None else pass0_ver
        final_out = pass1_out if pass1_out is not None else pass0_out

        # 자연어 요약 조립 (어댑터 응답 또는 기하수학 검산 결과 우선)
        if final_out.response_text:
            final_text = final_out.response_text
        elif final_ver.geomath_check and final_ver.geomath_check.get("ok"):
            gm = final_ver.geomath_check
            if gm.get("kind") == "1D_LINEAR_COORD_ROOT":
                final_text = f"[Ara 2.0 기하수학 검증] {gm['variable']} = {gm['solution']} (잔차 {gm['residual']})"
            else:
                final_text = f"[Ara 2.0 AST 산술 검증] {gm['expression']} = {gm['value']}"
        elif refl_triggered:
            final_text = (
                f"[Ara 2.0 1-Pass 반성 완료] 초기 모순({pass0_ver.reflection_reason})을 감지해 "
                f"위상 조향 재추론을 수행했습니다 (최종 상태: {final_ver.anc_verdict})."
            )
        else:
            final_text = (
                f"[Ara 2.0 추론 완료] T={packet.source_seq_len} → M={packet.num_particles} "
                f"({packet.compression_ratio:.1f}x 압축, Micro-Veto {len(packet.micro_veto_pins)}개 고정, "
                f"검증={final_ver.anc_verdict})."
            )

        return AraInferenceTrace(
            blocked_by_b0=False,
            b0_input_verdict=v_in.to_dict(),
            core_name=self.core.core_name,
            core_kind=self.core.core_kind,
            packet_summary=packet.to_summary_dict(),
            recalled_memories=recalled_meta,
            pass0_core=pass0_out.to_summary_dict(),
            pass0_verification=pass0_ver,
            reflection_triggered=refl_triggered,
            pass1_core=pass1_out.to_summary_dict() if pass1_out else None,
            pass1_verification=pass1_ver,
            final_response=final_text,
            timing_ms={
                "stage1_wave_ms": stage1_ms,
                "stage2_bridge_ms": stage2_ms,
                "stage3_transformer_ms": stage3_ms,
                "stage4_verify_ms": stage4_ms,
                "total_ms": total_ms,
            },
        )
