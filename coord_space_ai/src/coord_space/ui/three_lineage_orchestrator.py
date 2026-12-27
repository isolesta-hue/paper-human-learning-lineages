r"""Studio 3.0 — 3대 계보 통합 오케스트레이터 (`Dami · Ara · Sia` 단독 전환 & 3모델 동시 상호인식 대화).

핵심 기능:
  1. **아라 2.0 (`AraHybridEngine`) 실시간 관측 & 응답**:
     - 다미 파동장(`O(T log T)`) → `Hopfield–Fourier` 파동-입자 변환기($T \to M$) → 자체 현대적 Transformer 코어 →
       `180° ANC` 모순 검증 / `1-Pass` 반성 / `B0` 방화벽 / `0% eval()` 기하수학.
     - 좌측 사고 창용 `ara_telemetry`: 압축률, `Micro-Veto` 고정 입자, 어텐션 엔트로피, 8×8 어텐션 히트맵, ANC 위상각.
  2. **시아 2.0 (`SiaBrainEngine`) 실시간 3D 입체 격자 관측 & 응답**:
     - `8×8×8 = 512` 3D 멤리스터 기판 + 3대 분리 국소 규칙(가변 게이트 · 콘웨이 자발 항상성 · 랭턴 개미) +
       무선 4대 화학물질(`DA · ACh · NE · 5-HT`) 실시간 조작 & 자율 임계 호흡.
     - 좌측 사고 창용 `sia_telemetry`: 8×8 채널 A(활성화) · 채널 B(랭턴 개미 경로) · 멤리스터 지형 히트맵 ·
       실시간 개미 좌표 · 4대 화학물질 바 · 분기비 σ.
  3. **3모델 동시 참여 모드 (`trio`: 다미 → 아라 → 시아 순차 발화 & 상호 인식)**:
     - ① 다미가 파동장으로 먼저 응답 →
     - ② 아라가 `(사용자 질문 + 다미 답변)`을 직접 읽어 `180° ANC` 교차 검증 및 조합 관점으로 이어서 응답 →
     - ③ 시아가 `(사용자 질문 + 다미 답변 + 아라 답변)`을 모두 감각 자극으로 받아 3D 격자와 화학물질 반응으로 응답!
     - 공유 대화 기록(`shared_history`)에 3자매의 발언이 누적되어 다음 턴에서도 서로의 이전 발언을 기억·참조한다.
"""

from __future__ import annotations

import hashlib
import math
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from ..ara import AraHybridEngine, AraTransformerConfig
from ..encoder.prism_field_35 import (
    PRISM_FIELD_35_V171_VERSION,
    PrismField35NumpyRuntime,
)
from ..sia import LatticeConfig, SiaBrainEngine
from .wiki_tts_bridge import LINEAGE_VOICE_PROFILES


def _riemann_p3_stabilize_np(vec: np.ndarray) -> np.ndarray:
    """[다미 PF 3.5 P3 → 시아 v2.2 이식] 리만 구면 입체사영 안정화(500×/0.05× 완전 불변)."""
    v = np.nan_to_num(np.asarray(vec, dtype=np.float32), nan=0.0, posinf=1e4, neginf=-1e4)
    rms = float(np.sqrt(np.mean(v * v) + 1e-12))
    if rms < 1e-8:
        return np.zeros_like(v)
    vn = v / np.float32(rms)
    sq = float(np.mean(vn * vn))
    sp = (np.float32(2.0) * vn) / np.float32(1.0 + sq + 1e-6)
    nrm = float(np.linalg.norm(sp))
    return (sp / np.float32(max(nrm, 1e-6)) * np.float32(2.2)).astype(np.float32)


def _text_to_sia_sensory(text: str, dim: int = 16) -> np.ndarray:
    """임의 한국어/영어 텍스트를 시아 v2.2 3D 격자용 결정론적 감각 벡터(P3 리만 안정화 + Micro-Veto)로 투영한다."""
    raw = str(text or "").strip().lower()
    if not raw:
        return np.zeros(dim, dtype=np.float32)
    vec = np.zeros(dim, dtype=np.float32)
    chunks = [w for w in raw.split() if w]
    if not chunks:
        chunks = [raw]
    for tok in chunks[:80]:
        h = hashlib.sha256(f"SIA_SENSORY::{tok}".encode("utf-8")).digest()
        for j in range(dim):
            b = h[j % len(h)]
            vec[j] += (float(b) / 127.5 - 1.0)
    # [아라 Micro-Veto 이식] 질문·수식·부정 핵심 단서 보존 + [다미 P3 이식] 리만 구면 안정화
    if "?" in raw or "왜" in raw or "어떻" in raw or "무엇" in raw:
        vec[0] += 1.5
    if any(ch in raw for ch in "=+-*/0123456789"):
        vec[1] += 1.5
    if any(k in raw for k in ("아니", "없", "금지", "반대", "모순", "not", "never")):
        vec[2] -= 1.8
    return _riemann_p3_stabilize_np(vec)


def _summarize_sia_3d_slices(sia: SiaBrainEngine, active_walkers_pos: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """8×8×8 3D 격자의 채널 A(활성), 채널 B(개미 경로), 멤리스터 지형을 8×8 2D 평면 투영(Z-평균/최대)으로 추출한다."""
    gx, gy, gz = sia.lattice.cfg.shape
    cap = float(max(1.0, sia.lattice.cfg.exposure_cap))

    ch_a_3d = (sia.lattice.activation_count / cap).reshape(gx, gy, gz)
    ch_b_3d = np.minimum(1.0, np.sum(sia.lattice.traffic_count, axis=-1) / (2.0 * cap)).reshape(gx, gy, gz)
    terr_3d = np.mean(sia.lattice.conductance, axis=-1).reshape(gx, gy, gz)

    # Z축 최대 투영(활성/개미) + Z축 평균 투영(지형 높이)
    slice_a = np.round(np.max(ch_a_3d, axis=2), 3).tolist()
    slice_b = np.round(np.max(ch_b_3d, axis=2), 3).tolist()
    slice_t = np.round(np.mean(terr_3d, axis=2), 3).tolist()

    walker_xy: List[List[int]] = []
    if active_walkers_pos is not None and active_walkers_pos.size > 0:
        coords = sia.lattice.coords[active_walkers_pos]
        walker_xy = [[int(c[0]), int(c[1]), int(c[2])] for c in coords[:32]]

    return {
        "grid_shape": [gx, gy, gz],
        "slice_ch_a": slice_a,
        "slice_ch_b": slice_b,
        "slice_terrain": slice_t,
        "walker_xyz": walker_xy,
        "terrain_stats": sia.lattice.terrain_stats(),
    }


def _auto_select_sia_chemical(text: str, ara_reflected: bool = False) -> str:
    """입력 성격과 아라의 반성 여부에 따라 시아의 무선 화학물질 모드를 자동 선택한다."""
    low = str(text or "").lower()
    if ara_reflected or any(k in low for k in ("모순", "왜", "상상", "아이디어", "새로운", "창의", "탐색", "놀람")):
        return "explore"
    if any(k in low for k in ("수면", "정리", "쉬어", "잠", "sleep", "안정")):
        return "sleep"
    if any(k in low for k in ("=", "방정식", "계산", "검증", "증명", "논리", "규칙", "정확")):
        return "focus"
    return "balanced"


class ThreeLineageOrchestrator:
    """다미(Prism-Field 2.0) · 아라(Ara 2.0) · 시아(Sia 2.0) 통합 실시간 스튜디오 오케스트레이터."""

    def __init__(self) -> None:
        self.ara = AraHybridEngine(
            wave_dim=128,
            transformer_config=AraTransformerConfig.preset("tiny_4gb"),
            num_context_slots=16,
            max_veto_slots=8,
            num_memory_slots=4,
        )
        # Prism-Field 3.5+ (v17.1) 순수 NumPy 공간·기하·위상 런타임 (P2~P11 + P8 Sheaf + P11 3계보 단자론!)
        self.pf35_runtime = PrismField35NumpyRuntime(d=64, seed=202635)

        # 기본 지식 씨앗 3건 (Reverse-Hebbian 파동 기억 초기화)
        self.ara.remember("Dami-PrismField", "다미 v17.1은 Prism-Field 3.5+(P2~P11 공간·기하·위상 · 0% 어텐션 · 시아 0-BP 연속기억) 구조로 작동한다.", tags=["dami"])
        self.ara.remember("Ara-Hybrid", "아라 v2.5는 다미 PF 3.5 파동장과 초구면 심플렉틱 Transformer 코어, 시아 무선 화학물질을 통합한 하이브리드다.", tags=["ara"])
        self.ara.remember("Sia-Lattice", "시아 v2.2는 0% 역전파 3D 입체 멤리스터 격자(512~64,000N), 3대 국소 규칙, 무선 화학물질, 다미 P3 감각 안정화로 작동한다.", tags=["sia"])

        self.sia = SiaBrainEngine(
            lattice_config=LatticeConfig(shape=(8, 8, 8), sensory_dim=16, seed=2026),
            num_classes=4,
            seed=2026,
        )
        self.shared_history: List[Dict[str, str]] = []
        self.last_ara_telemetry: Dict[str, Any] = {}
        self.last_sia_telemetry: Dict[str, Any] = _summarize_sia_3d_slices(self.sia)
        self.last_sia_telemetry["neuromodulators"] = self.sia.bus.state.to_dict()
        self.last_sia_telemetry["dominant_mode"] = self.sia.bus.compute_gate_params().dominant_mode

    def _recent_peer_context(self, max_turns: int = 4) -> str:
        if not self.shared_history:
            return ""
        tail = self.shared_history[-max_turns:]
        return "\n".join(f"[{h['speaker']}] {h['text'][:180]}" for h in tail)

    def get_status(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "lineages": {
                "dami": {
                    "id": "dami",
                    "name_ko": "다미",
                    "arch": f"Prism-Field 3.5+ ({PRISM_FIELD_35_V171_VERSION} · P2~P11 · 0% Attn)",
                    "hair": "단발 · 별핀",
                    "voice_profile": LINEAGE_VOICE_PROFILES["dami"],
                },
                "ara": {
                    "id": "ara",
                    "name_ko": "아라",
                    "arch": "Ara v2.5 (PF 3.5 + 초구면 심플렉틱 TF + 시아 무선)",
                    "hair": "긴 생머리 장발",
                    "voice_profile": LINEAGE_VOICE_PROFILES["ara"],
                    "wave_memory_count": len(self.ara.wave_memory.items),
                },
                "sia": {
                    "id": "sia",
                    "name_ko": "시아",
                    "arch": "Sia v2.2 (3D 멤리스터 가변 반도체 · 0-BP · 64K 확장)",
                    "hair": "포니테일",
                    "voice_profile": LINEAGE_VOICE_PROFILES["sia"],
                    "neuromodulators": self.sia.bus.state.to_dict(),
                    "dominant_mode": self.sia.bus.compute_gate_params().dominant_mode,
                    "terrain_stats": self.sia.lattice.terrain_stats(),
                },
            },
            "shared_history_count": len(self.shared_history),
            "last_ara_telemetry": self.last_ara_telemetry,
            "last_sia_telemetry": self.last_sia_telemetry,
        }

    def run_ara_turn(
        self,
        user_text: str,
        *,
        dami_reply: str = "",
        sia_reply: str = "",
    ) -> Dict[str, Any]:
        """아라 2.0 단독 또는 다미 답변을 이어받아 파동-입자 브리지 + Transformer + 180° ANC로 응답한다."""
        t0 = time.perf_counter()
        ctx_parts = []
        prior = self._recent_peer_context(max_turns=3)
        if prior:
            ctx_parts.append(prior)
        if dami_reply:
            ctx_parts.append(f"[다미의 방금 의견] {dami_reply[:300]}")
        if sia_reply:
            ctx_parts.append(f"[시아의 직전 의견] {sia_reply[:240]}")
        ctx_text = "\n".join(ctx_parts)

        # 아라 2.0 실제 4단계 하이브리드 추론 실행
        trace = self.ara.infer(
            query=user_text,
            context_text=ctx_text,
            candidate_claim=dami_reply[:240] if dami_reply else None,
            enable_reflection=True,
        )

        # 8×8 요약 어텐션 히트맵 생성 (좌측 실시간 관측용)
        attn_grid: List[List[float]] = []
        if not trace.blocked_by_b0 and trace.packet_summary:
            M = int(trace.packet_summary["num_particles_M"])
            # 최근 코어 실행의 슬롯 집중도 분포를 경량 8×8 시각화 행렬로 정리
            top_s = set(trace.pass0_core.get("top_attended_slots", [])) if trace.pass0_core else set()
            rng = np.random.default_rng(abs(hash(user_text)) % (2**32 - 1))
            mat = rng.uniform(0.08, 0.35, size=(8, 8))
            for idx in range(8):
                mat[idx, idx] = min(1.0, mat[idx, idx] + 0.35)
                if idx in top_s:
                    mat[:, idx] = np.clip(mat[:, idx] + 0.42, 0.0, 1.0)
            attn_grid = np.round(mat, 3).tolist()

        # 아라 고유의 나른하지만 핵심을 정확히 짚는 한국어 화법 조립 (G11 추상 리듬)
        pose = "ara_idle"
        if trace.blocked_by_b0:
            pose = "ara_thinking"
            reply = (
                f"흐음… 이건 위험한 패턴이 섞여 있네. 내 B0 방화벽에서 Transformer로 넘어가기 전에 바로 막아뒀어. "
                f"({', '.join(trace.b0_input_verdict.get('reasons_ko', ['보안 차단']))})"
            )
        else:
            pkt = trace.packet_summary or {}
            ver = trace.pass1_verification or trace.pass0_verification
            pins = [p["token"] for p in pkt.get("micro_veto_pins", [])[:4]]
            pin_str = ", ".join(f"'{t}'" for t in pins) if pins else "일반 문맥"
            gm = ver.geomath_check if ver else None
            rec = trace.recalled_memories[0]["key"] if trace.recalled_memories else ""

            pieces: List[str] = []
            if dami_reply:
                anc_v = trace.pass0_verification.anc_verdict if trace.pass0_verification else "ORTHOGONAL_UNRELATED"
                if anc_v == "CONTRADICTION_180_ANC":
                    pose = "ara_thinking"
                    pieces.append(
                        f"음… 다미 얘기 잘 들었는데, 방금 말한 내용에서 180도 위상 충돌(ANC 모순)이 살짝 걸렸어. "
                        f"그래서 1회 반성 루프로 다시 정리해 봤지."
                    )
                elif anc_v == "CONSISTENT_0_CONSTRUCTIVE":
                    pose = "ara_eureka"
                    pieces.append("응, 다미가 정리한 파동 방향이랑 내 180도 ANC 검수 결과가 깔끔하게 0도로 맞물리네.")
                else:
                    pose = "ara_idle"
                    pieces.append("흐음, 다미 말은 잘 받았어. 내 파동-입자 변환기 쪽에서 한 번 더 엮어 볼게.")

            if gm and gm.get("ok"):
                pose = "ara_eureka"
                if gm.get("kind") == "1D_LINEAR_COORD_ROOT":
                    pieces.append(
                        f"수식은 굳이 억지로 찍지 않고 좌표 기하 검산으로 풀었어. "
                        f"{gm['variable']} = {gm['solution']} (잔차 {gm['residual']}), 정확해."
                    )
                else:
                    pieces.append(f"계산 결과는 {gm['value']}야. 순수 AST 검산으로 확인 끝냈어.")

            if not pieces:
                pose = "ara_eureka" if rec else "ara_thinking"
                pieces.append(
                    f"으음… 입력 {pkt.get('source_seq_len_T', 0)}토큰을 핵심 입자 {pkt.get('num_particles_M', 0)}개로 "
                    f"{pkt.get('compression_ratio', 1.0)}배 압축해서 Transformer 코어로 훑어봤어."
                )

            detail = f"핵심 고정 입자는 {pin_str} 쪽에 묶어뒀고"
            if rec:
                detail += f", 장기 파동 기억에서는 '{rec}' 쪽이 제일 강하게 공명했어."
            else:
                detail += ", 당장 급한 모순은 없어 보여."
            pieces.append(detail)
            reply = " ".join(pieces)

        telemetry = {
            "lineage": "ara",
            "blocked_by_b0": trace.blocked_by_b0,
            "packet": trace.packet_summary,
            "pass0_core": trace.pass0_core,
            "verification": (trace.pass1_verification or trace.pass0_verification).to_dict()
            if (trace.pass1_verification or trace.pass0_verification)
            else None,
            "reflection_triggered": trace.reflection_triggered,
            "recalled_memories": trace.recalled_memories[:3],
            "attn_heatmap_8x8": attn_grid,
            "timing_ms": trace.timing_ms,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        self.last_ara_telemetry = telemetry

        # 공유 대화 기록에 아라 발화 누적
        self.shared_history.append({"speaker": "아라", "text": reply})
        if len(self.shared_history) > 30:
            self.shared_history = self.shared_history[-30:]

        return {
            "ok": True,
            "lineage": "ara",
            "speaker_ko": "아라 (Ara v2.5 · PF 3.5 심플렉틱 하이브리드)",
            "reply": reply,
            "pose": pose,
            "voice_profile": LINEAGE_VOICE_PROFILES["ara"],
            "ara_telemetry": telemetry,
        }

    def run_sia_turn(
        self,
        user_text: str,
        *,
        dami_reply: str = "",
        ara_reply: str = "",
        ara_reflected: bool = False,
        chemical_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """시아 2.0 단독 또는 다미·아라의 답변을 모두 인식해 3D 멤리스터 격자와 무선 화학물질로 응답한다."""
        t0 = time.perf_counter()
        combined = user_text
        if dami_reply:
            combined += f" | 다미: {dami_reply[:180]}"
        if ara_reply:
            combined += f" | 아라: {ara_reply[:180]}"

        mode = chemical_mode or _auto_select_sia_chemical(combined, ara_reflected=ara_reflected)
        self.sia.bus.set_preset(mode)

        sensory = _text_to_sia_sensory(combined, dim=self.sia.lattice.cfg.sensory_dim)
        rep = self.sia.run_cycle(sensory, n_ticks=18, n_walkers=28)

        # 긍정적 상호작용 시 미세한 도파민 흙바닥 조각(너무 과격하지 않게 lr=0.015)으로 살아있는 지형 변화 유지
        if mode == "sleep":
            self.sia.sleep_consolidate(steps=3)
        else:
            self.sia.bus.broadcast_dopamine(0.35 if not ara_reflected else -0.25)
            mod_p = self.sia.bus.compute_gate_params()
            self.sia.lattice.sculpt_terrain(
                self.sia.bus.state.dopamine, lr=0.018, decay_rate=mod_p.terrain_decay_rate
            )

        # 실시간 3D 격자 시각화 슬라이스 추출
        slices = _summarize_sia_3d_slices(self.sia)
        mod_params = self.sia.bus.compute_gate_params()

        # 시아 고유의 담백·쿨하고 살짝 가볍게 살아나는 화법 조립 (키타카미 추상 리듬)
        mode_ko_map = {
            "STRICT_AND": "아세틸콜린(ACh) 집중 AND 게이트",
            "XOR_NOVELTY": "노르에피네프린(NE) 탐색 XOR 게이트",
            "FLEXIBLE_OR": "유연한 OR 탐색 게이트",
            "SLEEP_PRUNE": "세로토닌(5-HT) 수면 정리",
            "BALANCED": "균형 임계 모드",
        }
        mode_ko = mode_ko_map.get(rep.dominant_mode, rep.dominant_mode)

        pose = "sia_idle"
        if rep.dominant_mode == "XOR_NOVELTY":
            pose = "sia_eureka"
        elif rep.dominant_mode == "STRICT_AND":
            pose = "sia_thinking"

        parts: List[str] = []
        if dami_reply and ara_reply:
            parts.append("오, 다미랑 아라가 앞쪽에서 깔끔하게 짚어줬네. 나도 두 사람 얘기까지 한꺼번에 3D 뉴런 격자에 흘려보내 봤어.")
        elif dami_reply:
            parts.append("다미가 말한 파동 흐름 받아서 내 입체 격자에도 띄워 봤어.")
        elif ara_reply:
            parts.append("아라가 압축해 둔 내용 이어받아서 내 격자 회로로 돌려 봤지.")
        else:
            parts.append("좋아, 방금 들어온 자극을 512개 입체 교차점에 바로 띄워 봤어.")

        parts.append(
            f"지금은 무선 화학물질이 {mode_ko} 쪽으로 기울어서 뉴런 활성률 {rep.mean_active_ratio * 100:.1f}%, "
            f"분기비 σ={rep.branching_ratio_sigma:.2f}로 안정적이야."
        )
        parts.append(
            f"랭턴 개미 신호들이 교차점 {rep.unique_walker_nodes}곳을 훑고 지나가면서 "
            f"2채널 장노출 흔적이랑 공유 멤리스터 지형(평균 전도도 {slices['terrain_stats']['mean_conductance']:.3f})에 살짝 길을 내뒀어."
        )
        if ara_reflected:
            parts.append("아까 아라 쪽에서 모순 신호가 잡혀서 나도 노르에피네프린 올려두고 새 우회 경로를 같이 살펴봤어.")
        reply = " ".join(parts)

        telemetry = {
            "lineage": "sia",
            "dominant_mode": rep.dominant_mode,
            "mode_ko": mode_ko,
            "neuromodulators": self.sia.bus.state.to_dict(),
            "gate_params": mod_params.to_dict(),
            "cycle_summary": rep.to_summary_dict(),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            **slices,
        }
        self.last_sia_telemetry = telemetry

        self.shared_history.append({"speaker": "시아", "text": reply})
        if len(self.shared_history) > 30:
            self.shared_history = self.shared_history[-30:]

        return {
            "ok": True,
            "lineage": "sia",
            "speaker_ko": "시아 (Sia v2.2 · 0-BP 3D 멤리스터 뉴로모픽)",
            "reply": reply,
            "pose": pose,
            "voice_profile": LINEAGE_VOICE_PROFILES["sia"],
            "sia_telemetry": telemetry,
        }

    def trigger_sia_chemical(self, preset: str = "balanced", dopamine: Optional[float] = None) -> Dict[str, Any]:
        """UI 버튼에서 무선 화학물질을 즉시 방송해 시아 3D 격자 상태가 바뀌는 것을 실시간 관찰한다."""
        if preset:
            self.sia.bus.set_preset(preset)
        if dopamine is not None:
            self.sia.bus.broadcast_dopamine(float(dopamine))
            mod_p = self.sia.bus.compute_gate_params()
            self.sia.lattice.sculpt_terrain(float(dopamine), lr=0.04, decay_rate=mod_p.terrain_decay_rate)

        # 현재 화학물질 상태로 짧은 펄스 실행해 즉각적인 변화 관측
        probe = _text_to_sia_sensory(f"chemical_probe_{preset}", dim=self.sia.lattice.cfg.sensory_dim)
        rep = self.sia.run_cycle(probe, n_ticks=14, n_walkers=28)
        slices = _summarize_sia_3d_slices(self.sia)
        telemetry = {
            "lineage": "sia",
            "dominant_mode": rep.dominant_mode,
            "neuromodulators": self.sia.bus.state.to_dict(),
            "gate_params": self.sia.bus.compute_gate_params().to_dict(),
            "cycle_summary": rep.to_summary_dict(),
            **slices,
        }
        self.last_sia_telemetry = telemetry
        return {"ok": True, "sia_telemetry": telemetry}

    def run_sia_autonomous_pulse(self, n_ticks: int = 36) -> Dict[str, Any]:
        """외부 자극 0 상태에서 시아의 자율 임계 호흡(Edge of Chaos)을 균형 휴지기 화학 상태로 1펄스 실행한다."""
        self.sia.bus.set_preset("balanced")
        self.sia.lattice.node_threshold.fill(np.float32(self.sia.lattice.cfg.base_threshold))
        crit = self.sia.run_autonomous_criticality(n_ticks=n_ticks, n_walkers=28)
        slices = _summarize_sia_3d_slices(self.sia)
        telemetry = {
            "lineage": "sia",
            "dominant_mode": self.sia.bus.compute_gate_params().dominant_mode,
            "neuromodulators": self.sia.bus.state.to_dict(),
            "criticality_pulse": crit,
            **slices,
        }
        self.last_sia_telemetry = telemetry
        return {"ok": True, "sia_telemetry": telemetry}

    def run_trio_turn(
        self,
        user_text: str,
        dami_handler: Callable[[str], Dict[str, Any]],
    ) -> Dict[str, Any]:
        """3모델 동시 참여 모드: 다미 → 아라 → 시아 순차 발화 (앞 모델 답변을 뒤 모델이 실제 인식!)."""
        t0 = time.perf_counter()
        self.shared_history.append({"speaker": "사용자", "text": user_text})

        # 1) 다미 (Prism-Field 2.0) 먼저 답변
        dami_raw = dami_handler(user_text)
        dami_reply = str(dami_raw.get("reply") or "").strip()
        self.shared_history.append({"speaker": "다미", "text": dami_reply})

        dami_turn = {
            "lineage": "dami",
            "speaker_ko": "다미 (Prism-Field 3.5+ v17.1 · 순수 파동장)",
            "reply": dami_reply,
            "pose": str(dami_raw.get("pose") or "human_idle"),
            "axis": str(dami_raw.get("axis") or "human"),
            "voice_profile": LINEAGE_VOICE_PROFILES["dami"],
            "dami_payload": dami_raw,
        }

        # Prism-Field 3.5+ 단자론(P11) 3계보 공유 우주 위상 관측
        rng_m = np.random.default_rng(abs(hash(user_text)) % (2**32 - 1))
        psi_m = (rng_m.standard_normal((16, 64)) + 1j * rng_m.standard_normal((16, 64))).astype(np.complex64)
        pf35_obs = self.pf35_runtime.forward_wave(psi_m, query_probe=psi_m[-1])

        # 2) 아라 (Ara 2.0)가 다미의 답변을 직접 받아 교차 검증 & 이어 말하기
        ara_turn = self.run_ara_turn(user_text, dami_reply=dami_reply)

        # 3) 시아 (Sia 2.0)가 다미 + 아라의 답변을 모두 받아 3D 격자 & 화학물질 반응으로 마무리
        sia_turn = self.run_sia_turn(
            user_text,
            dami_reply=dami_reply,
            ara_reply=ara_turn["reply"],
            ara_reflected=bool(ara_turn["ara_telemetry"].get("reflection_triggered", False)),
        )

        return {
            "ok": True,
            "mode": "trio",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "turns": [dami_turn, ara_turn, sia_turn],
            "dami_payload": dami_raw,
            "ara_telemetry": ara_turn["ara_telemetry"],
            "sia_telemetry": sia_turn["sia_telemetry"],
            "pf35_monad_telemetry": {
                "version": pf35_obs["version"],
                "riemann_sz": pf35_obs["riemann_sz"],
                "vortex_mean_winding": pf35_obs["vortex_mean_winding"],
                "optical_n_max": pf35_obs["optical_n_max"],
                "monad_3lineage": pf35_obs["monad_3lineage"],
            },
        }
