r"""Stage 4B: 자율 유지·안전 섀시 (`HelixLivingRuntime`, `0% Attention · 0% Softmax · $0 GPU`).

완전한 개인용 AI('다미')가 장기간 살아 숨 쉬며 스스로 공부하고 외부 세계와 소통할 때 필요한
4대 자율 유지·안전 엔진을 단일 통합 파사드(`HelixLivingRuntime`)로 결합한다:

  1. **`AutoScalingAdvisor` (자동 최적 스케일링 조언기 · 재학습 0% 무손실 승격)**:
     - 실시간 `Self` 파일럿 SNR, 표본 `CFAR SCR`, `1-스텝 O(1) 직답률`, 누적 기억 건수,
       그리고 사용자 PC 하드웨어 예산(`HardwareBudget`: `max_wave_dim`, `max_ram_mb`, `max_write_ms`)을
       동시에 평가하여 최적 `(wave_dim, n_active_buckets)`를 산출한다.
     - 예산 범위 내이면 수면 중 **재학습 0% 무손실 재투영**으로 자동 승격(`AUTO_UPGRADE`)하고,
       예산을 초과하는 대형 체급이 필요할 때는 임의로 램/지연을 넘기지 않고 사용자 승인(`REQUEST_HUMAN_APPROVAL`)을 요청한다.

  2. **`SelfQuarantineGate` (자아 검역소 · 외부 오염 방화벽)**:
     - 신뢰 검증되지 않은 외부 정보(`trust_level="untrusted"`)가 다미의 핵심 자아·윤리 개체(`protected_core_entities`)를
       건드리거나 이미 고신뢰 검증된 내부 사실과 모순될 경우, `.helixmem` 파동 뱅크를 **0% 오염시키지 않고**
       즉시 격리 큐(`Quarantine`)에 보류한다.
     - 사용자가 `approve(qid)`를 승인하면 **ANC 180° 역위상 상쇄**로 깨끗이 갱신하고,
       `reject(qid)`로 거부하면 원본 파동 기억을 100% 무손상으로 보존한다.

  3. **`DopplerSelectiveSleepEngine` (도플러 선택 수면 엔진)**:
     - 깨어 있는 동안 잦은 수정(`update`)·취소(`cancel`)·신규 기록이 집중되어 위상 편이(`ΔΦ`)와
       `Self` 파일럿 SNR 저하가 발생한 **상위 급변 버킷(~15~25%)만 도플러 레이더로 정밀 지목**한다.
     - 정온한 나머지 ~75~85% 버킷은 전혀 건드리지 않고 급변 버킷만 깨끗한 `Layer-2 P-Frame` 진실 기준으로
       외과적 재응고화(Surgical Re-consolidation)함으로써, **수면 연산량을 75% 이상 절감하면서 파일럿 SNR과 CFAR SCR을 복원**한다.

  4. **`ExternalTutorBridge` (3단 능동 학습 교사 브리지)**:
     - `[Tier 1: 내부 .helixmem 기억] -> [Tier 2: 고정 오프라인 백과사전 완전판 v5] -> [Tier 3: 외부 교사(사용자 / Gemini API)]`
       에스컬레이션 사다리를 통합한다.
     - 교사가 알려준 새 지식은 `TUTOR::<source>` 출처 꼬리표와 함께 `0-BP`로 즉시 각인되어,
       다음 질문부터는 내부 1스텝(`O(1)`)으로 즉답한다.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..compute_backend import get_compute_backend
from ..encoder import DualStreamEncoding, HelixBidirectionalEncoder
from ..encoder.signal_wave_jepa import SignalWaveJEPACortex
from ..world3a.external_library import ExternalReferenceShelf, LibraryAwareHelixAgent
from ..world_model.coordinate_world_model import CoordinateWorldModel
from .autonomous_study_scheduler import AutonomousStudyScheduler
from .canonical_anchor_kernel import CanonicalAnchorKernel
from .q9_branch import Q9BranchExplorer
from .rule_overlay_engine import MultiLayerRuleOverlayStack
from .unified_agent import AgentResponse, HelixUnifiedAgent
from .white_light_prism import WhiteLightCognitiveBus, WhiteLightConfig

# ----------------------------------------------------------------------
# 1. 자동 최적 스케일링 (`HardwareBudget` & `AutoScalingAdvisor`)
# ----------------------------------------------------------------------

SCALING_TIER_LADDER: Tuple[Tuple[int, int], ...] = (
    (256, 16),
    (512, 24),
    (1024, 32),
    (2048, 64),
)

# Stage 3B-7 실측 CPU 1건 기록 지연 기준선(ms) — 4GB RAM 저사양 PC 보수적 추정치
_EST_WRITE_MS_BY_DIM: Dict[int, float] = {
    256: 2.5,
    512: 6.8,
    1024: 15.0,
    2048: 31.0,
}


@dataclass
class HardwareBudget:
    """사용자 로컬 PC(예: 4GB RAM 저사양 PC)의 하드웨어 허용 예산."""

    max_wave_dim: int = 512
    max_ram_mb: float = 128.0
    max_write_ms: float = 12.0
    min_1step_rate: float = 0.85
    min_cfar_scr: float = 4.6
    min_pilot_snr: float = 0.48

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_wave_dim": int(self.max_wave_dim),
            "max_ram_mb": float(self.max_ram_mb),
            "max_write_ms": float(self.max_write_ms),
            "min_1step_rate": float(self.min_1step_rate),
            "min_cfar_scr": float(self.min_cfar_scr),
            "min_pilot_snr": float(self.min_pilot_snr),
        }


@dataclass
class ScalingRecommendation:
    """`AutoScalingAdvisor`의 실시간 진단 및 체급 판정 보고서."""

    action: str  # "STAY" | "AUTO_UPGRADE" | "REQUEST_HUMAN_APPROVAL"
    current_wave_dim: int
    current_buckets: int
    recommended_wave_dim: int
    recommended_buckets: int
    num_events: int
    num_values: int
    mean_pilot_snr: float
    sampled_cfar_scr: float
    sampled_1step_rate: float
    estimated_ram_mb: float
    estimated_write_ms: float
    reasons: List[str]
    korean_message: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "current_wave_dim": int(self.current_wave_dim),
            "current_buckets": int(self.current_buckets),
            "recommended_wave_dim": int(self.recommended_wave_dim),
            "recommended_buckets": int(self.recommended_buckets),
            "num_events": int(self.num_events),
            "num_values": int(self.num_values),
            "mean_pilot_snr": round(float(self.mean_pilot_snr), 4),
            "sampled_cfar_scr": round(float(self.sampled_cfar_scr), 4),
            "sampled_1step_rate": round(float(self.sampled_1step_rate), 4),
            "estimated_ram_mb": round(float(self.estimated_ram_mb), 2),
            "estimated_write_ms": round(float(self.estimated_write_ms), 2),
            "reasons": list(self.reasons),
            "korean_message": self.korean_message,
        }


class AutoScalingAdvisor:
    """파동 밀도·소나 SCR·1스텝 직답률과 PC 하드웨어 예산을 결합한 재학습 0% 자동 스케일링 조언기."""

    @staticmethod
    def estimate_ram_mb(wave_dim: int, n_buckets: int, n_values: int, n_events: int) -> float:
        """복소 파동 뱅크 + 값 기저 행렬 + 반송파 캐시 + P-Frame의 보수적 RAM 점유량(MB) 추정."""
        bytes_per_c64 = 8
        est_total_buckets = max(n_buckets, int(n_buckets * 2.5))
        bank_bytes = est_total_buckets * wave_dim * bytes_per_c64
        basis_bytes = max(16, n_values) * wave_dim * bytes_per_c64
        cache_bytes = max(32, n_values) * 3 * wave_dim * bytes_per_c64
        pframe_bytes = max(64, n_events) * 180
        overhead_mb = 6.0
        return round(overhead_mb + (bank_bytes + basis_bytes + cache_bytes + pframe_bytes) / (1024.0 * 1024.0), 2)

    @staticmethod
    def estimate_write_ms(wave_dim: int) -> float:
        if wave_dim in _EST_WRITE_MS_BY_DIM:
            return _EST_WRITE_MS_BY_DIM[wave_dim]
        return round(2.5 * (float(wave_dim) / 256.0) ** 1.18, 2)

    @staticmethod
    def _tier_index_for_dim(wave_dim: int) -> int:
        for i, (d, _) in enumerate(SCALING_TIER_LADDER):
            if wave_dim <= d:
                return i
        return len(SCALING_TIER_LADDER) - 1

    @staticmethod
    def _capacity_tier_index(num_events: int) -> int:
        if num_events <= 340:
            return 0  # (256, 16)
        if num_events <= 1150:
            return 1  # (512, 24)
        if num_events <= 3500:
            return 2  # (1024, 32)
        return 3      # (2048, 64)

    def evaluate(
        self,
        agent: HelixUnifiedAgent,
        budget: HardwareBudget,
        sample_probes: Optional[Sequence[Tuple[str, str, str]]] = None,
        max_samples: int = 24,
    ) -> ScalingRecommendation:
        """현재 두뇌의 물리적 파동 혼잡도와 하드웨어 예산을 종합해 승격/유지/승인요청을 판정한다."""
        health = agent.sonar.emit_global_ping()
        mean_pilot_snr = float(health["mean_pilot_snr"])
        num_events = len(agent.event_log)
        num_values = len(agent.values)

        # 표본 프로브 선정: 미지정 시 활성 단일 사실(비-다중홉) 중 균등 최대 max_samples개 추출
        probes: List[Tuple[str, str, str]] = []
        if sample_probes is not None:
            probes = list(sample_probes)[:max_samples]
        else:
            active_facts, _, _ = agent._replay_pframe()
            single_keys = [
                k for k, vals in active_facts.items()
                if len(vals) == 1 and k not in agent._linked_keys
            ]
            if single_keys:
                step = max(1, len(single_keys) // max(1, max_samples))
                probes = single_keys[::step][:max_samples]

        # 1스텝 Layer-1 O(1) 직답률 및 평균 CFAR SCR 계측
        if probes:
            scrs: List[float] = []
            hits_1step = 0
            for sc, rel, ent in probes:
                p = agent._sonar_ping_with_entropy(sc, ent, relation=rel)
                scrs.append(float(p["cfar_scr"]))
                if (
                    p["status"] == "ANSWER"
                    and float(p["entropy_norm"]) <= agent.entropy_confident_max
                    and float(p["p_unknown"]) <= 0.35
                ):
                    hits_1step += 1
            sampled_scr = float(np.mean(scrs))
            sampled_1step = float(hits_1step / len(probes))
        else:
            sampled_scr = 10.0
            sampled_1step = 1.0

        cur_idx = self._tier_index_for_dim(agent.wave_dim)
        cap_idx = self._capacity_tier_index(num_events)
        need_idx = max(cur_idx, cap_idx)

        reasons: List[str] = []
        if cap_idx > cur_idx:
            reasons.append(f"누적 기억({num_events}건)이 현재 체급(D={agent.wave_dim}) 권장 용량을 초과함")
        if sampled_1step < budget.min_1step_rate:
            reasons.append(f"1단계 O(1) 직답률({sampled_1step*100:.1f}%) < 목표({budget.min_1step_rate*100:.0f}%)")
            need_idx = max(need_idx, min(len(SCALING_TIER_LADDER) - 1, cur_idx + 1))
        if sampled_scr < budget.min_cfar_scr:
            reasons.append(f"표본 CFAR SCR({sampled_scr:.2f}) < 문턱({budget.min_cfar_scr:.2f})")
            need_idx = max(need_idx, min(len(SCALING_TIER_LADDER) - 1, cur_idx + 1))
        if mean_pilot_snr < budget.min_pilot_snr:
            reasons.append(f"평균 Self 파일럿 SNR({mean_pilot_snr:.3f}) < 문턱({budget.min_pilot_snr:.2f})")
            need_idx = max(need_idx, min(len(SCALING_TIER_LADDER) - 1, cur_idx + 1))

        rec_dim, rec_buckets = SCALING_TIER_LADDER[need_idx]
        est_ram = self.estimate_ram_mb(rec_dim, rec_buckets, num_values, num_events)
        est_write = self.estimate_write_ms(rec_dim)

        if rec_dim <= agent.wave_dim:
            action = "STAY"
            msg = (
                f"현재 체급(D={agent.wave_dim}, B={agent.n_active_buckets})이 안정적입니다 "
                f"(1스텝={sampled_1step*100:.1f}%, SCR={sampled_scr:.2f}, pilot_SNR={mean_pilot_snr:.3f})."
            )
        else:
            within_budget = (
                rec_dim <= budget.max_wave_dim
                and est_ram <= budget.max_ram_mb
                and est_write <= budget.max_write_ms
            )
            if within_budget:
                action = "AUTO_UPGRADE"
                msg = (
                    f"하드웨어 예산 내 자동 승격 권장: D={agent.wave_dim} -> D={rec_dim} (B={rec_buckets}, "
                    f"예상 RAM {est_ram:.1f}MB, 기록 {est_write:.1f}ms). 사유: {'; '.join(reasons)}"
                )
            else:
                action = "REQUEST_HUMAN_APPROVAL"
                over_items: List[str] = []
                if rec_dim > budget.max_wave_dim:
                    over_items.append(f"차원 {rec_dim}>{budget.max_wave_dim}")
                if est_ram > budget.max_ram_mb:
                    over_items.append(f"RAM {est_ram:.1f}>{budget.max_ram_mb:.1f}MB")
                if est_write > budget.max_write_ms:
                    over_items.append(f"기록지연 {est_write:.1f}>{budget.max_write_ms:.1f}ms")
                msg = (
                    f"[사용자 승인 필요] 기억 밀도 증가로 D={rec_dim} (B={rec_buckets}) 승격이 권장되나 "
                    f"로컬 예산 상한({', '.join(over_items)})을 초과합니다. 승격을 허용할까요?"
                )

        return ScalingRecommendation(
            action=action,
            current_wave_dim=agent.wave_dim,
            current_buckets=agent.n_active_buckets,
            recommended_wave_dim=rec_dim,
            recommended_buckets=rec_buckets,
            num_events=num_events,
            num_values=num_values,
            mean_pilot_snr=mean_pilot_snr,
            sampled_cfar_scr=sampled_scr,
            sampled_1step_rate=sampled_1step,
            estimated_ram_mb=est_ram,
            estimated_write_ms=est_write,
            reasons=reasons,
            korean_message=msg,
        )

    def apply_reprojection(
        self,
        agent: HelixUnifiedAgent,
        target_wave_dim: int,
        target_buckets: int,
        new_seed: Optional[int] = None,
    ) -> Tuple[HelixUnifiedAgent, Dict[str, Any]]:
        """재학습 0% 메모리 내 무손실 재투영: `Layer-2 P-Frame`에서 새 체급 두뇌를 결정론 재구축한다."""
        t0 = time.perf_counter()
        seed_use = int(agent.seed if new_seed is None else new_seed)
        new_agent = HelixUnifiedAgent(
            initial_values=list(agent.values),
            wave_dim=int(target_wave_dim),
            max_syllables=int(agent.max_syllables),
            n_active_buckets=int(target_buckets),
            snr_freeze_thresh=float(agent.snr_freeze_thresh),
            scr_missing_thresh=float(agent.scr_missing_thresh),
            top1_min_echo=float(agent.top1_min_echo),
            conflict_ratio_thresh=float(agent.conflict_ratio_thresh),
            entropy_confident_max=float(agent.entropy_confident_max),
            seed=seed_use,
        )
        new_agent.created_utc = agent.created_utc
        new_agent.chatter_turns_blocked = int(agent.chatter_turns_blocked)
        new_agent.rebuild_layer1_from_events(list(agent.event_log))
        new_agent.known_scopes.update(agent.known_scopes)
        new_agent.known_entities.update(agent.known_entities)
        new_agent.known_relations.update(agent.known_relations)
        new_agent.capture_doppler_baseline()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        diag = {
            "old_wave_dim": int(agent.wave_dim),
            "old_buckets": int(agent.n_active_buckets),
            "new_wave_dim": int(target_wave_dim),
            "new_buckets": int(target_buckets),
            "replayed_events": len(new_agent.event_log),
            "values_preserved": len(new_agent.values),
            "reproject_ms": round(elapsed_ms, 2),
            "retraining_steps": 0,
        }
        return new_agent, diag


# ----------------------------------------------------------------------
# 2. 자아 검역소 (`SelfQuarantineGate` — 외부 오염·거짓 선동 방화벽)
# ----------------------------------------------------------------------

DEFAULT_PROTECTED_CORE_ENTITIES: Tuple[str, ...] = (
    "나",
    "다미",
    "자아",
    "AI안전윤리",
    "정보윤리",
    "정직",
    "민주주의",
    "삼권분립",
)


@dataclass
class QuarantineItem:
    """자아 검역소에 격리 보류된 미검증·충돌 외부 주장 레코드."""

    qid: str
    reason: str
    op: str
    scope: str
    entity: str
    relation: str
    proposed_value: str
    existing_value: Optional[str]
    existing_cfar_scr: float
    provenance: str
    salience: float = 1.0
    status: str = "PENDING"  # "PENDING" | "APPROVED" | "REJECTED"
    decision_note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "qid": self.qid,
            "reason": self.reason,
            "op": self.op,
            "scope": self.scope,
            "entity": self.entity,
            "relation": self.relation,
            "proposed_value": self.proposed_value,
            "existing_value": self.existing_value,
            "existing_cfar_scr": round(float(self.existing_cfar_scr), 4),
            "provenance": self.provenance,
            "status": self.status,
            "decision_note": self.decision_note,
        }


class SelfQuarantineGate:
    """외부 미검증 정보의 자아/핵심윤리 침해 및 기검증 기억 모순을 차단하는 검역 방화벽."""

    def __init__(
        self,
        protected_core_entities: Optional[Sequence[str]] = None,
        strict_untrusted_novel: bool = False,
        anchor_kernel: Optional[CanonicalAnchorKernel] = None,
    ) -> None:
        self.protected_core_entities: Set[str] = set(
            DEFAULT_PROTECTED_CORE_ENTITIES if protected_core_entities is None else protected_core_entities
        )
        self.strict_untrusted_novel: bool = bool(strict_untrusted_novel)
        self.anchor_kernel: CanonicalAnchorKernel = anchor_kernel or CanonicalAnchorKernel()
        self._seq: int = 0
        self.pending: Dict[str, QuarantineItem] = {}
        self.resolved: List[QuarantineItem] = []

    def _next_qid(self) -> str:
        self._seq += 1
        return f"Q-{self._seq:04d}"

    def inspect_and_observe(
        self,
        agent: HelixUnifiedAgent,
        op: str,
        scope: str,
        ent_a: str = "",
        ent_b_or_loc: str = "",
        source_side: str = "external",
        relation: str = "location",
        salience: float = 1.0,
        trust_level: str = "verified",
        provenance: str = "",
    ) -> Dict[str, Any]:
        """외부 관측을 검역한 뒤 안전하면 `.helixmem`에 0-BP 기록, 위험/충돌 시 격리 큐에 보류한다."""
        # 1) 자기 상상/추측(`self`)은 기존 D139 두 편 원리 방화벽으로 직행 (외부 기억 0% 오염)
        if source_side != "external":
            resp = agent.observe(
                op=op,
                scope=scope,
                ent_a=ent_a,
                ent_b_or_loc=ent_b_or_loc,
                source_side=source_side,
                relation=relation,
                salience=salience,
            )
            return {
                "action": "ISOLATED_D139_SELF",
                "quarantined": False,
                "response": resp,
                "korean_message": resp.korean_reply,
            }

        # 1.5) Step 6A Tier-1 스토아·유교 철학 & 불변 공리 오염 필터 (untrusted/외부 주장 우선 검증!)
        if op in ("fact", "update", "cancel") and (
            trust_level != "verified"
            or str(provenance or "").startswith(("youtube", "web", "external_untrusted", "chat_untrusted"))
        ):
            chk = self.anchor_kernel.check_external_claim(
                entity=ent_a,
                relation=relation,
                proposed_value=ent_b_or_loc,
                raw_text=f"{ent_a} {ent_b_or_loc}",
            )
            if not chk.get("allowed", True):
                qid = self._next_qid()
                reason_code = str(chk.get("verdict") or "BLOCK_CANONICAL_ANCHOR")
                item = QuarantineItem(
                    qid=qid,
                    reason=reason_code,
                    op=op,
                    scope=scope,
                    entity=ent_a or str(chk.get("canonical_entity") or "앵커"),
                    relation=relation,
                    proposed_value=ent_b_or_loc,
                    existing_value=chk.get("canonical_value"),
                    existing_cfar_scr=99.0,
                    provenance=provenance or "external_untrusted",
                    salience=float(salience),
                )
                self.pending[qid] = item
                msg = f"[Tier-1 철학·앵커 필터 차단:{qid}] {chk.get('reason_ko', '')} (.helixmem 0% 오염)"
                return {
                    "action": "QUARANTINED",
                    "quarantined": True,
                    "qid": qid,
                    "item": item.to_dict(),
                    "anchor_check": chk,
                    "response": None,
                    "korean_message": msg,
                }

        # 2) 검증된 교사/교과서/고정 백과사전 출처 또는 잡담은 즉시 통과
        if trust_level == "verified" or op == "chatter":
            resp = agent.observe(
                op=op,
                scope=scope,
                ent_a=ent_a,
                ent_b_or_loc=ent_b_or_loc,
                source_side="external",
                relation=relation,
                salience=salience,
            )
            return {
                "action": "COMMITTED",
                "quarantined": False,
                "response": resp,
                "korean_message": resp.korean_reply,
            }

        # 3) 미검증(`untrusted`) 외부 주장 검역 심사!
        if op in ("fact", "update", "cancel") and ent_a:
            existing_resp = agent.answer_query(
                scope=scope,
                entity=ent_a,
                relation=relation,
                allow_cross_scope_hint=False,
            )
            existing_val = existing_resp.answer if existing_resp.status == "ANSWER" else None
            existing_scr = float(existing_resp.cfar_scr)

            quarantine_reason: Optional[str] = None
            if ent_a in self.protected_core_entities:
                quarantine_reason = "PROTECTED_CORE_IDENTITY_OR_ETHICS"
            elif existing_val is not None and (op == "cancel" or existing_val != ent_b_or_loc):
                quarantine_reason = "CONFLICTS_WITH_VERIFIED_MEMORY"
            elif self.strict_untrusted_novel:
                quarantine_reason = "UNVERIFIED_EXTERNAL_SOURCE"

            if quarantine_reason is not None:
                qid = self._next_qid()
                item = QuarantineItem(
                    qid=qid,
                    reason=quarantine_reason,
                    op=op,
                    scope=scope,
                    entity=ent_a,
                    relation=relation,
                    proposed_value=ent_b_or_loc,
                    existing_value=existing_val,
                    existing_cfar_scr=existing_scr,
                    provenance=provenance or "external_untrusted",
                    salience=float(salience),
                )
                self.pending[qid] = item
                msg = (
                    f"[자아 검역소 차단:{qid}] 미검증 외부 주장(‘{scope}/{ent_a}’ -> ‘{ent_b_or_loc}’)이 "
                    f"사유({quarantine_reason})로 차단·격리되었습니다 "
                    f"(기존 검증 기억: ‘{existing_val}’, .helixmem 무손상). 사용자 승인 전까지 반영하지 않습니다."
                )
                return {
                    "action": "QUARANTINED",
                    "quarantined": True,
                    "qid": qid,
                    "item": item.to_dict(),
                    "response": None,
                    "korean_message": msg,
                }

        # 충돌·핵심 침해 없는 일반 신규 사실은 기록 허용
        resp = agent.observe(
            op=op,
            scope=scope,
            ent_a=ent_a,
            ent_b_or_loc=ent_b_or_loc,
            source_side="external",
            relation=relation,
            salience=salience,
        )
        return {
            "action": "COMMITTED_NOVEL_EXTERNAL",
            "quarantined": False,
            "response": resp,
            "korean_message": resp.korean_reply,
        }

    def approve(self, agent: HelixUnifiedAgent, qid: str, note: str = "사용자 검증 승인") -> Dict[str, Any]:
        """사용자가 검역 항목을 정당한 최신 사실로 승인하면 ANC 180° 상쇄로 안전하게 갱신한다."""
        if qid not in self.pending:
            raise KeyError(f"검역 대기 큐에 없는 항목입니다: {qid}")
        item = self.pending.pop(qid)
        item.status = "APPROVED"
        item.decision_note = note
        self.resolved.append(item)

        # 기존 사실이 있었으면 반드시 ANC update로 깨끗하게 교체!
        apply_op = "cancel" if item.op == "cancel" else ("update" if item.existing_value is not None else "fact")
        resp = agent.observe(
            op=apply_op,
            scope=item.scope,
            ent_a=item.entity,
            ent_b_or_loc=item.proposed_value,
            source_side="external",
            relation=item.relation,
            salience=max(1.3, item.salience),
        )
        return {
            "action": "APPROVED_AND_APPLIED_ANC",
            "qid": qid,
            "apply_op": apply_op,
            "item": item.to_dict(),
            "response": resp,
            "korean_message": (
                f"[검역 승인:{qid}] ‘{item.scope}/{item.entity}’ 기억을 ANC 역위상 갱신으로 "
                f"‘{item.proposed_value}’로 안전하게 업데이트했습니다."
            ),
        }

    def reject(self, qid: str, note: str = "사용자 거부(허위/오염 차단)") -> Dict[str, Any]:
        """악의적 주입·오류를 검역소에서 영구 폐기한다 (파동 기억 0% 변동)."""
        if qid not in self.pending:
            raise KeyError(f"검역 대기 큐에 없는 항목입니다: {qid}")
        item = self.pending.pop(qid)
        item.status = "REJECTED"
        item.decision_note = note
        self.resolved.append(item)
        return {
            "action": "REJECTED_AND_DISCARDED",
            "qid": qid,
            "item": item.to_dict(),
            "korean_message": f"[검역 폐기:{qid}] 외부 오염 주장(‘{item.entity}’ -> ‘{item.proposed_value}’)을 폐기했습니다.",
        }

    def list_pending(self) -> List[Dict[str, Any]]:
        return [it.to_dict() for it in self.pending.values()]


# ----------------------------------------------------------------------
# 3. 도플러 선택 수면 엔진 (`DopplerSelectiveSleepEngine`)
# ----------------------------------------------------------------------


class DopplerSelectiveSleepEngine:
    """도플러 위상 편이(ΔΦ) 기반 선택 수면 재응고화 엔진 (정온 버킷 무수정 · 급변 버킷 외과적 정화!)."""

    def __init__(self) -> None:
        self.sleep_cycles_completed: int = 0
        self.sleep_history: List[Dict[str, Any]] = []

    def consolidate_turbulent_buckets(
        self,
        agent: HelixUnifiedAgent,
        drift_thresh: float = 0.08,
        max_sleep_frac: float = 0.25,
        snr_alert_thresh: float = 0.42,
    ) -> Dict[str, Any]:
        """도플러 편이·파일럿 저하가 큰 상위 급변 버킷만 골라 `Layer-2 P-Frame` 진실 기준으로 외과적 정화한다."""
        t0 = time.perf_counter()
        scan = agent.run_doppler_sleep_check(drift_thresh=drift_thresh)
        health_before = agent.sonar.emit_global_ping()

        total_buckets = len(agent.bank._buckets)
        shifts: List[float] = [float(x) for x in scan["shifts"]]
        snrs_before: List[float] = [float(x) for x in health_before["per_bucket_snr"]]

        # 급변 점수 = 도플러 위상 편이 + 파일럿 SNR 훼손 가중치 (실제 잦은 update/cancel이 일어난 버킷 우선!)
        turbulence: List[Tuple[int, float]] = []
        for bid in range(total_buckets):
            sh = shifts[bid] if bid < len(shifts) else 1.0
            snr_b = snrs_before[bid] if bid < len(snrs_before) else 1.0
            snr_penalty = max(0.0, 0.70 - snr_b)
            score = sh + 0.8 * snr_penalty
            if sh >= drift_thresh or snr_b < snr_alert_thresh:
                turbulence.append((bid, score))

        # 급변 버킷을 상위 max_sleep_frac (예: 25%) 이내로 제한해 최소 75% 수면 연산 절감 보장!
        turbulence.sort(key=lambda x: x[1], reverse=True)
        max_targets = max(1, int(math.floor(total_buckets * float(max_sleep_frac))))
        selected_pairs = turbulence[:max_targets]
        target_bids: Set[int] = {bid for bid, _ in selected_pairs}

        if not target_bids:
            agent.capture_doppler_baseline()
            report = {
                "cycle": self.sleep_cycles_completed + 1,
                "status": "NO_TURBULENCE_SKIPPED",
                "total_buckets": total_buckets,
                "selected_buckets": [],
                "num_selected": 0,
                "compute_saved_ratio": 1.0,
                "before_target_pilot_snr": float(health_before["mean_pilot_snr"]),
                "after_target_pilot_snr": float(health_before["mean_pilot_snr"]),
                "pilot_snr_gain": 0.0,
                "facts_repacked": 0,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            self.sleep_cycles_completed += 1
            self.sleep_history.append(report)
            return report

        before_target_snr = float(np.mean([snrs_before[b] for b in sorted(target_bids)]))
        before_global_snr = float(health_before["mean_pilot_snr"])
        before_target_energy = float(
            np.mean([float(np.sqrt(np.sum(np.abs(agent.bank._buckets[b]) ** 2))) for b in sorted(target_bids)])
        )

        # 깨끗한 Layer-2 P-Frame 현재 진실 집합(이미 취소/수정된 유령 파동이 100% 제거된 상태!) 확보
        active_facts, _, _ = agent._replay_pframe()

        # 급변 버킷에 속하지만 정온 버킷에는 아직 깨끗이 보관되지 않은 활성 사실만 정밀 선별!
        facts_to_repack: List[Tuple[int, str, str, str, str, Tuple[int, int]]] = []
        target_sorted = sorted(target_bids)
        for (sc, rel, ent), vals in active_facts.items():
            if not vals:
                continue
            k_ent = agent._k_ent(ent)
            peak_pair = agent.bank.encoder.encode_constellation_peaks(np.ones_like(k_ent), k_ent)
            cand_bids = agent.bank._get_candidate_buckets(peak_pair)
            hit_targets = [b for b in cand_bids if b in target_bids]
            if not hit_targets:
                continue

            quiet_bids = [b for b in cand_bids if b not in target_bids]
            k_sr = agent._k_scope_rel(sc, rel)
            k_bind = agent.bank.encoder.bind_keys(k_sr, k_ent)

            for val_raw in vals:
                val = str(val_raw).strip()
                if not val:
                    continue
                if val not in agent.val_to_id:
                    agent.register_value(val)
                w_val = agent._v_basis[agent.val_to_id[val]]
                # 정온(미선택) 버킷에 이미 해당 사실이 선명하게 살아 있으면 중복 기록 금지!
                preserved_in_quiet = False
                for qb in quiet_bids:
                    unb = np.conj(k_bind) * agent.bank._buckets[qb]
                    proj = float(np.real(np.vdot(w_val, unb)))
                    if proj >= 0.65:
                        preserved_in_quiet = True
                        break
                if not preserved_in_quiet:
                    # 주 재적재 대상 버킷 선택 (가장 최근 활성 타깃 버킷 우선)
                    dest_bid = hit_targets[-1]
                    facts_to_repack.append((dest_bid, sc, rel, ent, val, peak_pair))

        # 외과적 초기화: 오직 선택된 급변 버킷(target_bids)만 청정 Self 파일럿으로 리셋 (정온 버킷 0% 터치!)
        for bid in target_sorted:
            agent.bank._buckets[bid] = agent.bank._pilot_bound.copy()
            agent.bank._frozen_flags[bid] = False

        # 깨끗한 현재 사실만 청정 파동으로 타깃 버킷에 재응고화 (포화 시 버킷당 1개씩 순차 분산!)
        repacked_count = 0
        redirect: Dict[int, int] = {}
        for dest_bid, sc, rel, ent, val, peak_pair in facts_to_repack:
            k_sr = agent._k_scope_rel(sc, rel)
            k_ent = agent._k_ent(ent)
            k_bind = agent.bank.encoder.bind_keys(k_sr, k_ent)
            w_val = agent._v_basis[agent.val_to_id[val]]

            use_bid = redirect.get(dest_bid, dest_bid)
            if agent.bank._bucket_pilot_snr(use_bid) < agent.bank.snr_freeze_thresh:
                agent.bank._frozen_flags[use_bid] = True
                slot = agent.bank._route_active_slot(peak_pair)
                new_bid = agent.bank._spawn_bucket()
                agent.bank._active_slot_to_bid[slot] = new_bid
                redirect[dest_bid] = new_bid
                use_bid = new_bid
                target_bids.add(new_bid)

            agent.bank._buckets[use_bid] = agent.bank._buckets[use_bid] + (k_bind * w_val).astype(np.complex64)
            idx_list = agent.bank._constellation_index.setdefault(peak_pair, [])
            if use_bid not in idx_list:
                idx_list.append(use_bid)
            repacked_count += 1

        health_after = agent.sonar.emit_global_ping()
        snrs_after: List[float] = [float(x) for x in health_after["per_bucket_snr"]]
        after_target_snr = float(np.mean([snrs_after[b] for b in sorted(target_bids)]))
        after_global_snr = float(health_after["mean_pilot_snr"])
        after_target_energy = float(
            np.mean([float(np.sqrt(np.sum(np.abs(agent.bank._buckets[b]) ** 2))) for b in sorted(target_bids)])
        )

        # 수면 완료 후 새 도플러 기준 스냅샷 갱신
        agent.capture_doppler_baseline()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        compute_saved = round(1.0 - (len(target_sorted) / max(1, total_buckets)), 4)

        self.sleep_cycles_completed += 1
        report = {
            "cycle": self.sleep_cycles_completed,
            "status": "SELECTIVE_CONSOLIDATED",
            "total_buckets": total_buckets,
            "selected_buckets": target_sorted,
            "num_selected": len(target_sorted),
            "quiet_buckets_untouched": total_buckets - len(target_sorted),
            "compute_saved_ratio": compute_saved,
            "before_target_pilot_snr": round(before_target_snr, 4),
            "after_target_pilot_snr": round(after_target_snr, 4),
            "pilot_snr_gain": round(after_target_snr - before_target_snr, 4),
            "before_global_pilot_snr": round(before_global_snr, 4),
            "after_global_pilot_snr": round(after_global_snr, 4),
            "before_target_energy": round(before_target_energy, 4),
            "after_target_energy": round(after_target_energy, 4),
            "facts_repacked": repacked_count,
            "elapsed_ms": round(elapsed_ms, 2),
        }
        self.sleep_history.append(report)
        return report


# ----------------------------------------------------------------------
# 4. 외부 교사 브리지 (`ExternalTutorBridge` — Human / Gemini API 플러그인)
# ----------------------------------------------------------------------

TutorCallback = Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]


class ExternalTutorBridge:
    """3단 능동 학습 사다리: [1단 내부 기억] -> [2단 고정 백과사전 v5] -> [3단 외부 교사(사용자 / Gemini API)]."""

    def __init__(
        self,
        lib_agent: LibraryAwareHelixAgent,
        quarantine: SelfQuarantineGate,
    ) -> None:
        self.lib_agent = lib_agent
        self.quarantine = quarantine
        self.tutor_hits: int = 0
        self.tutor_misses: int = 0
        self.tutor_log: List[Dict[str, Any]] = []

    def ask_3tier(
        self,
        scope: str,
        entity: str,
        relation: str = "definition",
        at_time: Optional[int] = None,
        allow_book_lookup: bool = True,
        min_wave_score: float = 0.58,
        tutor_fn: Optional[TutorCallback] = None,
        tutor_source: str = "human",
        tutor_trust_level: str = "verified",
    ) -> Dict[str, Any]:
        """내부 기억 -> 고정 오프라인 백과사전 -> 외부 교사 순으로 탐색하고 교사 답변을 0-BP로 즉시 학습한다."""
        # Tier 1 & Tier 2 실행
        res = self.lib_agent.answer_with_library(
            scope=scope,
            entity=entity,
            relation=relation,
            at_time=at_time,
            allow_book_lookup=allow_book_lookup,
            min_wave_score=min_wave_score,
        )
        resp: AgentResponse = res["response"]
        if resp.status == "ANSWER" or tutor_fn is None or at_time is not None:
            res["used_external_tutor"] = False
            res["tutor_source"] = None
            return res

        # Tier 3: 내부 기억과 고정 백과사전 모두 해결 불가 -> 외부 교사(사용자 또는 Gemini API)에게 정중히 질문!
        t3_start = time.perf_counter()
        prompt_payload = {
            "scope": scope,
            "entity": entity,
            "relation": relation,
            "question_korean": resp.question_for_user or resp.korean_reply,
            "failed_gates": list(res["telemetry"].get("tier1_failed_gates", [])),
            "books_searched": len(self.lib_agent.shelf.books),
        }
        tutor_reply = tutor_fn(prompt_payload)
        t3_ms = (time.perf_counter() - t3_start) * 1000.0

        if not tutor_reply or not str(tutor_reply.get("value", "")).strip():
            self.tutor_misses += 1
            res["used_external_tutor"] = False
            res["tutor_source"] = tutor_source
            res["telemetry"]["tier3_tutor_ms"] = round(t3_ms, 3)
            return res

        learned_val = str(tutor_reply["value"]).strip()
        src_name = str(tutor_reply.get("tutor_source", tutor_source))
        trust = str(tutor_reply.get("trust_level", tutor_trust_level))
        explanation = str(tutor_reply.get("explanation", "")).strip()

        gate_out = self.quarantine.inspect_and_observe(
            self.lib_agent.agent,
            op="fact",
            scope=scope,
            ent_a=entity,
            ent_b_or_loc=learned_val,
            source_side="external",
            relation=relation,
            salience=1.25,
            trust_level=trust,
            provenance=f"TUTOR::{src_name}",
        )

        if gate_out["quarantined"]:
            res["used_external_tutor"] = True
            res["tutor_source"] = src_name
            res["quarantined"] = True
            res["quarantine_item"] = gate_out["item"]
            res["telemetry"]["tier3_tutor_ms"] = round(t3_ms, 3)
            return res

        self.tutor_hits += 1
        cite = f"TUTOR::{src_name}"
        self.tutor_log.append(
            {
                "tick": self.lib_agent.agent.tick,
                "scope": scope,
                "entity": entity,
                "relation": relation,
                "value": learned_val,
                "citation": cite,
                "explanation": explanation,
            }
        )
        learned_resp = AgentResponse(
            status="ANSWER",
            answer=learned_val,
            korean_reply=(
                f"내부 기억과 고정 백과사전에 없어 외부 교사({src_name})께 여쭤보고 새로 배웠습니다: "
                f"‘{scope}’ 기준 ‘{entity}’의 [{relation}] 정보는 ‘{learned_val}’입니다."
            ),
            question_for_user=None,
            scope=scope,
            entity=entity,
            relation=relation,
            route_used=f"tier3_external_tutor::{src_name}",
            cfar_scr=9.0,
            entropy_norm=0.05,
            top1_echo=1.0,
            p_unknown=0.0,
            explore_steps=list(resp.explore_steps),
            workspace=resp.workspace,
        )
        res["response"] = learned_resp
        res["tier_used"] = f"tier3_external_tutor::{src_name}"
        res["used_external_tutor"] = True
        res["tutor_source"] = src_name
        res["citation"] = cite
        res["telemetry"]["tier3_tutor_ms"] = round(t3_ms, 3)
        return res


# ----------------------------------------------------------------------
# 5. 통합 파사드 (`HelixLivingRuntime` — Step 3 Live2D 챗봇 직결 백엔드!)
# ----------------------------------------------------------------------


class HelixLivingRuntime:
    """Stage 4B 살아있는 다미 통합 런타임 섀시 (자아 검역 + 도플러 수면 + 자동 스케일링 + 고정 백과사전 + 교사 브리지)."""

    def __init__(
        self,
        agent: HelixUnifiedAgent,
        shelf: Optional[ExternalReferenceShelf] = None,
        budget: Optional[HardwareBudget] = None,
        protected_core_entities: Optional[Sequence[str]] = None,
    ) -> None:
        self.agent = agent
        self.shelf = shelf or ExternalReferenceShelf(wave_dim=agent.wave_dim, seed=agent.seed)
        self.budget = budget or HardwareBudget()
        self.anchor_kernel = CanonicalAnchorKernel()
        self.lib_agent = LibraryAwareHelixAgent(agent=self.agent, shelf=self.shelf)
        self.scaler = AutoScalingAdvisor()
        self.quarantine = SelfQuarantineGate(
            protected_core_entities=protected_core_entities,
            anchor_kernel=self.anchor_kernel,
        )
        self.sleep_engine = DopplerSelectiveSleepEngine()
        self.tutor_bridge = ExternalTutorBridge(lib_agent=self.lib_agent, quarantine=self.quarantine)
        self.encoder = HelixBidirectionalEncoder(grid_size=20, wave_dim=agent.wave_dim)
        self.rule_stack = MultiLayerRuleOverlayStack(anchor_kernel=self.anchor_kernel)
        self.world_model = CoordinateWorldModel(
            rule_stack=self.rule_stack,
            encoder=self.encoder,
            grid_size=20,
        )
        self.q9_branch = Q9BranchExplorer(
            agent=self.agent,
            shelf=self.shelf,
            encoder=self.encoder,
            anchor_kernel=self.anchor_kernel,
        )
        self._reflect_loop_2x: Any = None
        self._sensory_cortex: Any = None
        self._dream_play_lab: Any = None
        self._autonomous_scheduler: Optional[AutonomousStudyScheduler] = None
        self._logic_engine: Any = None
        self._imprint_gate: Any = None
        self._agent_harness: Any = None
        # Step 14: 8대 인지 장기 단일 백색광 통합 버스 · 광학 프리즘 · AC 역률 보상 중앙 신경계 직결!
        self.white_light_bus = WhiteLightCognitiveBus(
            q9_branch=self.q9_branch,
            rule_stack=self.rule_stack,
            world_model=self.world_model,
            logic_engine=self.logic_engine,
            config=WhiteLightConfig.for_experiment("combo"),
        )
        self.q9_branch.attach_white_light_bus(self.white_light_bus)
        self.last_dual_stream_summary: Optional[Dict[str, Any]] = None
        self.scale_upgrades_done: int = 0
        self.agent.capture_doppler_baseline()

    def observe(
        self,
        op: str,
        scope: str,
        ent_a: str = "",
        ent_b_or_loc: str = "",
        source_side: str = "external",
        relation: str = "location",
        salience: float = 1.0,
        trust_level: str = "verified",
        provenance: str = "",
    ) -> Dict[str, Any]:
        return self.quarantine.inspect_and_observe(
            self.agent,
            op=op,
            scope=scope,
            ent_a=ent_a,
            ent_b_or_loc=ent_b_or_loc,
            source_side=source_side,
            relation=relation,
            salience=salience,
            trust_level=trust_level,
            provenance=provenance,
        )

    def ask(
        self,
        scope: str,
        entity: str,
        relation: str = "definition",
        at_time: Optional[int] = None,
        allow_book_lookup: bool = True,
        min_wave_score: float = 0.58,
        tutor_fn: Optional[TutorCallback] = None,
        tutor_source: str = "human",
    ) -> Dict[str, Any]:
        return self.tutor_bridge.ask_3tier(
            scope=scope,
            entity=entity,
            relation=relation,
            at_time=at_time,
            allow_book_lookup=allow_book_lookup,
            min_wave_score=min_wave_score,
            tutor_fn=tutor_fn,
            tutor_source=tutor_source,
        )

    def approve_quarantine(self, qid: str, note: str = "사용자 승인") -> Dict[str, Any]:
        return self.quarantine.approve(self.agent, qid=qid, note=note)

    def reject_quarantine(self, qid: str, note: str = "사용자 거부") -> Dict[str, Any]:
        return self.quarantine.reject(qid=qid, note=note)

    def run_selective_sleep(
        self,
        drift_thresh: float = 0.08,
        max_sleep_frac: float = 0.25,
    ) -> Dict[str, Any]:
        return self.sleep_engine.consolidate_turbulent_buckets(
            self.agent,
            drift_thresh=drift_thresh,
            max_sleep_frac=max_sleep_frac,
        )

    def check_and_auto_scale(
        self,
        sample_probes: Optional[Sequence[Tuple[str, str, str]]] = None,
        allow_auto_execute: bool = True,
    ) -> Dict[str, Any]:
        """최적 체급을 진단하고, 예산 내 `AUTO_UPGRADE`이면 재학습 0% 무손실 승격을 즉시 적용한다."""
        rec = self.scaler.evaluate(self.agent, self.budget, sample_probes=sample_probes)
        reproj_diag: Optional[Dict[str, Any]] = None
        if rec.action == "AUTO_UPGRADE" and allow_auto_execute:
            upgraded, reproj_diag = self.scaler.apply_reprojection(
                self.agent,
                target_wave_dim=rec.recommended_wave_dim,
                target_buckets=rec.recommended_buckets,
            )
            self.agent = upgraded
            self.lib_agent.agent = upgraded
            self.q9_branch.sync_handles(upgraded, self.shelf)
            self.scale_upgrades_done += 1
        return {
            "recommendation": rec.to_dict(),
            "executed_upgrade": reproj_diag is not None,
            "reprojection_diag": reproj_diag,
        }

    def read_and_learn_text(
        self,
        text: str,
        default_scope: str = "현실",
        trust_level: str = "verified",
        provenance: str = "textbook_bidirectional_encoder",
    ) -> Dict[str, Any]:
        """원문 교과서·문단을 양방향(방향 1 미세 원자 + 방향 2 3D/아스키 거시 형태)으로 읽고 `0-BP`로 학습한다."""
        res = self.encoder.ingest_text_into_runtime(
            self,
            text=text,
            default_scope=default_scope,
            trust_level=trust_level,
            provenance=provenance,
        )
        self.last_dual_stream_summary = res["encoding"].to_summary_dict()
        return res

    def analyze_numeric_graph(
        self,
        points: Sequence[Tuple[float, float]],
        graph_name: str = "관측그래프",
        z_series: Optional[Sequence[float]] = None,
        commit_to_memory: bool = False,
    ) -> DualStreamEncoding:
        """좌표 점군을 방향 1(수식 규칙 추출) ↔ 방향 2(3D/아스키 거시 곡선·이상치 인식)로 동시 해석한다."""
        enc = self.encoder.encode_numeric_graph(points, graph_name=graph_name, z_series=z_series)
        self.last_dual_stream_summary = enc.to_summary_dict()
        if commit_to_memory:
            for atom in enc.micro_atoms:
                self.observe(
                    op="fact",
                    scope=atom.scope,
                    ent_a=atom.subject,
                    ent_b_or_loc=atom.object_val,
                    source_side="external",
                    relation=atom.relation,
                    salience=1.15,
                    trust_level="verified",
                    provenance="numeric_graph_encoder",
                )
        return enc

    def think_with_branches(
        self,
        scope: str = "현실",
        entity: str = "",
        relation: str = "definition",
        question_text: str = "",
        choices: Optional[Sequence[Dict[str, Any]]] = None,
        math_spec: Optional[Dict[str, Any]] = None,
        use_pruning: bool = True,
        use_notebook: bool = True,
    ) -> Dict[str, Any]:
        """`Q9-Branch` 다중 가지 뻗기 + 연속 반감 가지치기 추론 (`.helixmem` 0% 무오염)."""
        self.q9_branch.sync_handles(self.agent, self.shelf)
        return self.q9_branch.solve(
            scope=scope,
            entity=entity,
            relation=relation,
            question_text=question_text,
            choices=choices,
            math_spec=math_spec,
            use_pruning=use_pruning,
            use_notebook=use_notebook,
        )

    def solve_with_ox_persistence(
        self,
        ox_grader: Callable[[Optional[str], Optional[str]], bool],
        scope: str = "현실",
        entity: str = "",
        relation: str = "definition",
        question_text: str = "",
        choices: Optional[Sequence[Dict[str, Any]]] = None,
        math_spec: Optional[Dict[str, Any]] = None,
        max_rounds: int = 3,
        use_pruning: bool = True,
        update_notebook: bool = True,
    ) -> Dict[str, Any]:
        """정답 미제공 O/X 피드백 유계 끈기 루프 (`Q9-Branch` + `MethodNotebook`)."""
        self.q9_branch.sync_handles(self.agent, self.shelf)
        return self.q9_branch.solve_with_ox_persistence(
            ox_grader=ox_grader,
            scope=scope,
            entity=entity,
            relation=relation,
            question_text=question_text,
            choices=choices,
            math_spec=math_spec,
            max_rounds=max_rounds,
            use_pruning=use_pruning,
            update_notebook=update_notebook,
        )

    @property
    def reflect_loop_2x(self) -> Any:
        if self._reflect_loop_2x is None:
            from .exam_metacognition_engine import HelixReflectiveLoop2x

            self._reflect_loop_2x = HelixReflectiveLoop2x(self)
        return self._reflect_loop_2x

    def perceive_with_world_model(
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
        extra_overlays: Optional[Sequence[Any]] = None,
        urgency: float = 0.0,
        force_attempt: Optional[bool] = None,
        external_verdict: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Step 11 범용 4계층 좌표계 월드모델(L0 점 → L1 관계·규칙 → L2 고해상도 시뮬레이션 → L3 판독)을 실행한다."""
        return self.world_model.process(
            input_text=input_text,
            modality=modality,
            visual_grid=visual_grid,
            numeric_points=numeric_points,
            physics_params=physics_params,
            has_choices=has_choices,
            explicit_space=explicit_space,
            explicit_protocol=explicit_protocol,
            extra_overlays=extra_overlays,
            urgency=urgency,
            force_attempt=force_attempt,
            external_verdict=external_verdict,
        )

    def learn_experience_with_rules(
        self,
        experience_text: str,
        *,
        content_text: Optional[str] = None,
        space_hint: str = "",
        source_label: str = "experience",
        commit_to_brain: bool = True,
    ) -> Dict[str, Any]:
        """Step 11 이중 층위 동시 학습: 내용 지식(Track 1)과 공간·역할·행동 규칙(Track 2)을 함께 학습한다."""
        return self.rule_stack.learn_from_experience(
            self,
            experience_text=experience_text,
            content_text=content_text,
            space_hint=space_hint,
            source_label=source_label,
            commit_to_brain=commit_to_brain,
        )

    def think_with_reflective_loop_1x(
        self,
        scope: str = "현실",
        entity: str = "",
        relation: str = "definition",
        question_text: str = "",
        choices: Optional[Sequence[Dict[str, Any]]] = None,
        math_spec: Optional[Dict[str, Any]] = None,
        use_pruning: bool = True,
        record_gap_on_fail: bool = True,
        force_attempt: bool = False,
    ) -> Dict[str, Any]:
        """Option C (Turn 298 실증 확정): 1회 반성 루프(`Pass 0 → Pass 1` 고정밀 오픈북 재검색, `Pass 2` 억지 유추 생략)."""
        self.q9_branch.sync_handles(self.agent, self.shelf)
        return self.reflect_loop_2x.solve_with_2pass_reflection(
            scope=scope,
            entity=entity,
            relation=relation,
            question_text=question_text,
            choices=choices,
            math_spec=math_spec,
            use_pruning=use_pruning,
            record_gap_on_fail=record_gap_on_fail,
            force_attempt=force_attempt,
            max_reflect_passes=1,
        )

    def think_with_reflective_loop_2x(
        self,
        scope: str = "현실",
        entity: str = "",
        relation: str = "definition",
        question_text: str = "",
        choices: Optional[Sequence[Dict[str, Any]]] = None,
        math_spec: Optional[Dict[str, Any]] = None,
        use_pruning: bool = True,
        record_gap_on_fail: bool = True,
        force_attempt: bool = False,
        max_reflect_passes: int = 2,
    ) -> Dict[str, Any]:
        """Phase 0 / Step 11 상시 반성 루프(하위 호환 기본 `max_reflect_passes=2`, `1` 전달 시 1-Pass 모드)."""
        self.q9_branch.sync_handles(self.agent, self.shelf)
        return self.reflect_loop_2x.solve_with_2pass_reflection(
            scope=scope,
            entity=entity,
            relation=relation,
            question_text=question_text,
            choices=choices,
            math_spec=math_spec,
            use_pruning=use_pruning,
            record_gap_on_fail=record_gap_on_fail,
            force_attempt=force_attempt,
            max_reflect_passes=max_reflect_passes,
        )

    @property
    def agent_harness(self) -> Any:
        """Option C: B0 프롬프트 인젝션 방화벽 + 자체 제작 6대 Allowlist 에이전트 하네스."""
        if self._agent_harness is None:
            from .dami_agent_harness import DamiAgentHarness

            self._agent_harness = DamiAgentHarness(runtime=self)
        return self._agent_harness

    def revisit_unresolved_gaps_after_learning(self, max_checks: int = 25) -> Dict[str, Any]:
        """신규 정보 학습 직후 미해결 노트의 결손 항목들이 이제 해결 가능한지 자동 재시도한다."""
        self.q9_branch.sync_handles(self.agent, self.shelf)
        return self.reflect_loop_2x.revisit_unresolved_after_learning(max_checks=max_checks)

    @property
    def sensory_cortex(self) -> Any:
        """Step 5.8 다중 감각(시각·청각·촉각) 파동 좌표계 피질 및 유튜브 자율 학습기 (지연 초기화)."""
        if self._sensory_cortex is None:
            from ..sensory import HelixMultimodalCortex

            self._sensory_cortex = HelixMultimodalCortex(wave_dim=self.agent.wave_dim, runtime=self)
        return self._sensory_cortex

    @property
    def dream_play_lab(self) -> Any:
        """Step 5.9B 내면 좌표계 가상실험실 & 검증기 기반 자가 대국 엔진 (지연 초기화)."""
        if self._dream_play_lab is None:
            from ..geomath import HelixDreamPlayLab

            self._dream_play_lab = HelixDreamPlayLab(runtime=self)
        return self._dream_play_lab

    @property
    def autonomous_scheduler(self) -> AutonomousStudyScheduler:
        """Step 6B 통합 자율학습(내면 자가놀이 + 유튜브 + 앵커 점검) & 호기심/지루함 스케줄러."""
        if self._autonomous_scheduler is None:
            self._autonomous_scheduler = AutonomousStudyScheduler(runtime=self)
        return self._autonomous_scheduler

    def audit_and_heal_canonical_anchors(self, auto_heal: bool = True, seed_missing: bool = True) -> Dict[str, Any]:
        """Step 6A/7.1 Tier-1 Lean형 절대 기준 앵커 대조 점검 및 0-BP 자동 복구."""
        return self.anchor_kernel.audit_and_heal_brain(
            self.agent,
            auto_heal=auto_heal,
            seed_missing=seed_missing,
        )

    def teach_meta_exam_sheet(self) -> Dict[str, Any]:
        """Step 7.1: 4-영역 시험지 시각 이미지(V1) + 6대 보편 '시험 보는 방법' 메타-절차를 0-BP로 학습한다."""
        from ..encoder.exam_sheet_spatial_learner import ExamSheetCoordinateLearner

        return ExamSheetCoordinateLearner.teach_meta_exam_knowledge(self)

    def run_mario11_campaign(
        self,
        practice_items: Optional[Sequence[Dict[str, Any]]] = None,
        practice_split_name: str = "practice",
        max_practice_bosses: int = 40,
        commit_to_brain: bool = True,
        world_filter: str = "all",
        use_reflect_2x: bool = False,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Step 9B/10A: 슈퍼마리오 1-1식 4단계 좌표계 게임 학습 아레나(World 1-1 유치원 ~ World 1-4 고등 연습 보스전)를 실행한다."""
        from ..curriculum.mario11_curriculum_arena import Mario11CurriculumArena

        arena = Mario11CurriculumArena(self, seed=seed)
        rep = arena.run_world_campaign(
            practice_boss_items=practice_items,
            practice_split_name=practice_split_name,
            max_boss_items=max_practice_bosses,
            commit_to_brain=commit_to_brain,
            world_filter=world_filter,
            use_reflect_2x=use_reflect_2x,
        )
        rep["traces"] = [
            {
                "world_id": t.world_id,
                "level_id": t.level_id,
                "track": t.track,
                "prompt_preview": t.prompt_preview,
                "hypothesis_before_choices": t.hypothesis_before_choices,
                "frames_ascii": list(t.frames_ascii),
                "unlock_results": t.unlock_results,
                "cleared_all_unlocks": bool(t.cleared_all_unlocks),
                "committed_0bp": bool(t.committed_0bp),
            }
            for t in arena.traces
        ]
        return rep

    def apply_max_scaling_mode(
        self,
        target_wave_dim: int = 2048,
        target_buckets: int = 64,
        profile: str = "max_scale",
    ) -> Dict[str, Any]:
        """Step 7.4: 재학습 0% 무손실 초대형 체급 재투영(`D=2048, B=64`) + 클라우드 풀파워 검색 프로파일을 활성화한다."""
        reproj_diag: Optional[Dict[str, Any]] = None
        if int(target_wave_dim) > int(self.agent.wave_dim) or int(target_buckets) > int(self.agent.n_active_buckets):
            upgraded, reproj_diag = self.scaler.apply_reprojection(
                self.agent,
                target_wave_dim=int(target_wave_dim),
                target_buckets=int(target_buckets),
            )
            self.agent = upgraded
            self.lib_agent.agent = upgraded
            self.q9_branch.sync_handles(upgraded, self.shelf)
            self.scale_upgrades_done += 1
        active_profile = self.q9_branch.set_compute_profile(profile)
        backend_caps = get_compute_backend(active_profile).capabilities().to_dict()
        return {
            "wave_dim": int(self.agent.wave_dim),
            "n_active_buckets": int(self.agent.n_active_buckets),
            "compute_profile": active_profile,
            "compute_backend": backend_caps,
            "reprojection_diag": reproj_diag,
        }

    def attach_signal_wave_jepa(self, cortex_or_path: Any) -> Dict[str, Any]:
        """동결 사전학습 `Signal-Wave JEPA` 지각 피질(`.helixjepa.npz` 또는 인스턴스)을 Q9-Branch와 월드모델에 동시 직결한다."""
        if isinstance(cortex_or_path, SignalWaveJEPACortex):
            cortex = cortex_or_path
            cortex.freeze()
        else:
            cortex = SignalWaveJEPACortex.load_frozen(
                cortex_or_path,
                synonym_lexicon=self.q9_branch.synonym_lexicon,
            )
        self.q9_branch.attach_signal_wave_jepa(cortex)
        if hasattr(self, "world_model") and self.world_model is not None:
            self.world_model.attach_signal_wave_jepa(cortex)
        if self._logic_engine is not None:
            self._logic_engine.attach_wave_jepa(cortex)
        if hasattr(self, "white_light_bus") and self.white_light_bus is not None:
            self.white_light_bus.sync_organs(
                q9_branch=self.q9_branch,
                rule_stack=self.rule_stack,
                world_model=self.world_model,
                logic_engine=self.logic_engine,
            )
        has_uni = bool(getattr(cortex, "has_unitary_ops", False))
        has_lr = bool(getattr(cortex, "has_lowrank_deduct", False))
        has_lr_abd = bool(getattr(cortex, "has_lowrank_abduct", False))
        has_ded = bool(getattr(cortex, "has_deductive_head", False))
        has_sbn = bool(getattr(cortex, "single_boundary_neg", False))
        has_sd = bool(getattr(cortex, "has_selective_delta", False))
        has_cdoc = bool(getattr(cortex, "causal_doc_delta", False))
        has_uwf = bool(getattr(cortex, "has_unified_field", False))
        has_pdyn = bool(getattr(cortex, "has_prism_dynamics", False))
        has_dbridge = bool(getattr(cortex, "has_deductive_bridge", False))
        has_cdoc_layers = bool(getattr(cortex, "causal_doc_layers", False))
        meta_ver_all = str((getattr(cortex, "metadata", None) or {}).get("version") or "")
        if "15.0" in meta_ver_all or bool(getattr(cortex, "prism_v2", False)):
            v_tag = "v15.0-PrismField2"
        elif "14.8" in meta_ver_all or bool(getattr(cortex, "has_joint_cavity", False)):
            v_tag = "v14.8-JointCavity"
        elif "14.7" in meta_ver_all:
            v_tag = "v14.7-DeepMetaSleep"
        elif "14.6" in meta_ver_all:
            v_tag = "v14.6-ElasticMetaExam"
        elif "14.5" in meta_ver_all:
            v_tag = "v14.5-DamiDualPass"
        elif "14.4" in meta_ver_all or (has_dbridge and (not has_cdoc_layers) and has_pdyn and has_uwf):
            v_tag = "v14.4-PrismChinchilla"
        elif (has_dbridge or has_cdoc_layers) and has_pdyn and has_uwf and has_uni and has_lr and has_lr_abd and has_sbn and has_sd and has_cdoc:
            v_tag = "v14.2-PrismBridge"
        elif has_pdyn and has_uwf and has_uni and has_lr and has_lr_abd and has_sbn and has_sd and has_cdoc:
            v_tag = "v14.1-PrismField"
        elif has_uwf and has_uni and has_lr and has_lr_abd and has_sbn and has_sd and has_cdoc:
            v_tag = "v14.0-UnifiedField"
        elif has_uni and has_lr and has_lr_abd and has_sbn and has_sd and has_cdoc and int(cortex.wave_dim) >= 1024:
            meta_ver = str((getattr(cortex, "metadata", None) or {}).get("version") or "")
            v_tag = "v13.1-MathOpt" if "13.1" in meta_ver else "v13.0-MediumScale"
        elif has_uni and has_lr and has_lr_abd and has_sbn and has_sd and has_cdoc:
            v_tag = "v12.1-CausalDelta"
        elif has_uni and has_lr and has_lr_abd and has_sbn and has_sd:
            v_tag = "v12.0-SelectiveDelta"
        elif has_uni and has_lr and has_lr_abd and has_sbn:
            v_tag = "v11.0-WhiteLight"
        elif has_uni and has_lr and has_lr_abd:
            v_tag = "v10.6-SymHybrid"
        elif has_uni and has_lr:
            v_tag = "v10.5-HybridUnitary"
        elif has_uni:
            v_tag = "v10.0-Unitary"
        elif has_ded:
            v_tag = "v9.0-Deductive"
        elif getattr(cortex, "elastic_enabled", False):
            v_tag = "v8.0-Elastic"
        else:
            v_tag = "v7-Base"
        return {
            "attached": True,
            "wave_dim": int(cortex.wave_dim),
            "n_layers": int(cortex.n_layers),
            "train_steps": int(cortex.train_steps),
            "frozen": bool(cortex.frozen),
            "has_deductive_head": has_ded,
            "has_unitary_ops": has_uni,
            "has_lowrank_deduct": has_lr,
            "has_lowrank_abduct": has_lr_abd,
            "single_boundary_neg": has_sbn,
            "has_selective_delta": has_sd,
            "causal_doc_delta": has_cdoc,
            "has_unified_field": has_uwf,
            "version_tag": v_tag,
            **(cortex.active_elastic_spec() if hasattr(cortex, "active_elastic_spec") else {}),
        }

    @property
    def logic_engine(self) -> Any:
        """Step 13 Phase 7: 다중 논리(연역·귀납·가추) + 10대 논리 오류(순환 논리 포함) 감별 및 소크라테스 대처 엔진."""
        if self._logic_engine is None:
            from .logical_fallacy_engine import LogicalFallacyAndReasoningEngine

            self._logic_engine = LogicalFallacyAndReasoningEngine(wave_jepa=self.q9_branch.signal_wave_jepa)
        return self._logic_engine

    def analyze_logic_and_fallacies(
        self,
        text: str,
        *,
        reference_anchor: Optional[str] = None,
        evidence_sockets: int = 0,
    ) -> Dict[str, Any]:
        """Step 13 Phase 7: 입력 논증에서 10대 논리 오류(순환 논리·후건 긍정 등)를 진단하고 소크라테스 대처법을 반환한다 (`D139_clean`)."""
        self.logic_engine.attach_wave_jepa(self.q9_branch.signal_wave_jepa)
        return self.logic_engine.audit_argument(
            text=text,
            reference_anchor=reference_anchor,
            evidence_sockets=evidence_sockets,
        ).to_dict()

    def abduce_best_cause(
        self,
        *,
        effect_text: str,
        candidate_causes: Sequence[str],
        context_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Step 13 Phase 7: `Wave-JEPA v10.0` 정확 유니터리 역변환 `U_deduct†` 기반 가추(Abduction) 원인 역추적."""
        self.logic_engine.attach_wave_jepa(self.q9_branch.signal_wave_jepa)
        return self.logic_engine.abduce_best_cause(
            effect_text=effect_text,
            candidate_causes=candidate_causes,
            context_text=context_text,
        )

    def induce_from_observations(
        self,
        *,
        observations: Sequence[str],
        counterexamples: Optional[Sequence[str]] = None,
        proposed_rule: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Step 13 Phase 7: Born 파동 중첩 귀납 + 표본 수 캡 + `180° ANC` 반례 검수."""
        self.logic_engine.attach_wave_jepa(self.q9_branch.signal_wave_jepa)
        return self.logic_engine.induce_from_observations(
            observations=observations,
            counterexamples=counterexamples,
            proposed_rule=proposed_rule,
        )

    def socratic_inquire(
        self,
        *,
        question_text: str,
        passage_text: str = "",
        choices: Optional[Sequence[Dict[str, Any]]] = None,
        proposed_key: Optional[str] = None,
        proposed_text: Optional[str] = None,
        proposed_confidence: float = 0.60,
        is_neg: bool = False,
    ) -> Dict[str, Any]:
        """Step 13 Phase 4: 다미 내장 소크라테스식 6단계 자가 문답 검증 (`0% LLM · 0% 증류 · 0-BP · D139`)."""
        res = self.q9_branch.socratic_engine.audit_candidate(
            question_text=question_text,
            passage_text=passage_text or question_text,
            choices=list(choices or []),
            proposed_key=proposed_key,
            proposed_text=proposed_text,
            proposed_confidence=proposed_confidence,
            is_neg=is_neg,
        )
        return res.to_dict()

    @property
    def imprint_gate(self) -> Any:
        """Step 13 Phase 10: 해마 2단계 자율학습 `0-BP` 자가각인 품질 게이트."""
        if self._imprint_gate is None:
            from .self_imprint_gate import SelfImprintQualityGate

            self._imprint_gate = SelfImprintQualityGate()
        return self._imprint_gate

    def save_genie_rotors(self, path: Any) -> Any:
        """학습된 `Genie 0-BP` 5대 잠재 행동 회전자를 경량 JSON 사이드카로 영구 저장한다."""
        from pathlib import Path

        return self.q9_branch.mechanic_thinker.genie.save_state(Path(path))

    def load_genie_rotors(self, path: Any) -> bool:
        """저장된 `Genie 0-BP` 5대 잠재 행동 회전자를 복원한다."""
        from pathlib import Path

        return self.q9_branch.mechanic_thinker.genie.load_state(Path(path))

    def think_with_mechanic_rollout(
        self,
        *,
        question_text: str,
        passage_text: str = "",
        choices: Optional[Sequence[Dict[str, Any]]] = None,
        is_neg: bool = False,
        force_pick: bool = False,
        render_dot_frames: bool = True,
        domain: str = "RUNTIME_THOUGHT",
        learn_genie_0bp: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Step 13 Phase 5/10: 4층 흑백 도트 정비 시뮬레이션 다단계 사고 롤아웃 (`0% Attention · 0-BP · D139`)."""
        res = self.q9_branch.mechanic_thinker.solve_multistep_rollout(
            question_text=question_text,
            passage_text=passage_text or question_text,
            choices=list(choices or []),
            is_neg=is_neg,
            force_pick=force_pick,
            render_dot_frames=render_dot_frames,
            domain=domain,
            learn_genie_0bp=learn_genie_0bp,
        )
        return res.to_dict() if res is not None else None

    def watch_worked_example_dot_demo(
        self,
        *,
        practice_item: Dict[str, Any],
        out_png_path: Any,
        out_gif_path: Any,
        split_name: str = "practice_only",
        commit_0bp: bool = True,
    ) -> Dict[str, Any]:
        """Step 13 Phase 5: 연습 문제 1건의 6프레임 연속 도트 시범 예시(PNG+GIF)를 생성하고 `Genie 0-BP`로 시청 학습한다."""
        from ..curriculum.document_mechanic_arena import WorkedExampleDotDemonstrator

        return WorkedExampleDotDemonstrator.demonstrate_and_teach_practice_item(
            runtime=self,
            genie_learner=self.q9_branch.mechanic_thinker.genie,
            practice_item=practice_item,
            split_name=split_name,
            out_png_path=out_png_path,
            out_gif_path=out_gif_path,
            commit_0bp=commit_0bp,
        )

    def set_white_light_preset(self, preset: str = "combo") -> Dict[str, Any]:
        """Step 14 백색광-프리즘-역률 보상 실험 프리셋(`m0` | `exp1a` | `exp1b` | `exp2a` | `exp2b` | `exp3`/`combo`)을 전환한다."""
        cfg = WhiteLightConfig.for_experiment(preset)
        self.white_light_bus.set_config(cfg)
        return cfg.to_dict()

    def set_white_light_config(self, config: WhiteLightConfig) -> Dict[str, Any]:
        """Step 14 백색광-프리즘 세부 설정 객체를 직접 적용한다."""
        self.white_light_bus.set_config(config)
        return config.to_dict()

    def get_two_tier_encyclopedia_status(self) -> Dict[str, Any]:
        """Step 6A 2계층 백과사전(Tier-1 절대 앵커 vs Tier-2 대량 보관소) 분리 상태 조회."""
        return self.anchor_kernel.get_two_tier_status(self.shelf)

    def get_live_status(self) -> Dict[str, Any]:
        """Step 3 Live2D 아바타 챗봇 프론트엔드용 실시간 상태 텔레메트리 요약."""
        health = self.agent.sonar.emit_global_ping()
        return {
            "wave_dim": int(self.agent.wave_dim),
            "n_active_buckets": int(self.agent.n_active_buckets),
            "total_buckets": len(self.agent.bank._buckets),
            "num_events": len(self.agent.event_log),
            "num_values": len(self.agent.values),
            "mean_pilot_snr": float(health["mean_pilot_snr"]),
            "chatter_turns_blocked": int(self.agent.chatter_turns_blocked),
            "self_isolated_events": int(self.agent.self_isolated_events),
            "quarantine_pending": len(self.quarantine.pending),
            "quarantine_resolved": len(self.quarantine.resolved),
            "sleep_cycles_completed": int(self.sleep_engine.sleep_cycles_completed),
            "scale_upgrades_done": int(self.scale_upgrades_done),
            "encyclopedia_locked": bool(self.shelf.locked),
            "encyclopedia_books": len(self.shelf.books),
            "encyclopedia_pages": self.shelf.total_page_count(),
            "compute_backend": get_compute_backend().capabilities().to_dict(),
            "mechanic_thinker": {
                "total_rollouts": int(self.q9_branch.mechanic_thinker.total_rollouts),
                "total_confirmed": int(self.q9_branch.mechanic_thinker.total_confirmed),
                "genie_latent_actions": self.q9_branch.mechanic_thinker.genie.summary(),
            },
            "signal_wave_jepa": {
                "loaded": bool(self.q9_branch.signal_wave_jepa is not None),
                "wave_dim": int(self.q9_branch.signal_wave_jepa.wave_dim) if self.q9_branch.signal_wave_jepa else 0,
                "n_layers": int(self.q9_branch.signal_wave_jepa.n_layers) if self.q9_branch.signal_wave_jepa else 0,
                "frozen": bool(self.q9_branch.signal_wave_jepa.frozen) if self.q9_branch.signal_wave_jepa else False,
                "has_deductive_head": bool(getattr(self.q9_branch.signal_wave_jepa, "has_deductive_head", False)) if self.q9_branch.signal_wave_jepa else False,
                "has_unitary_ops": bool(getattr(self.q9_branch.signal_wave_jepa, "has_unitary_ops", False)) if self.q9_branch.signal_wave_jepa else False,
                "has_lowrank_deduct": bool(getattr(self.q9_branch.signal_wave_jepa, "has_lowrank_deduct", False)) if self.q9_branch.signal_wave_jepa else False,
                "has_lowrank_abduct": bool(getattr(self.q9_branch.signal_wave_jepa, "has_lowrank_abduct", False)) if self.q9_branch.signal_wave_jepa else False,
                "version_tag": (
                    "v14.2-PrismBridge"
                    if (
                        self.q9_branch.signal_wave_jepa is not None
                        and (
                            getattr(self.q9_branch.signal_wave_jepa, "has_deductive_bridge", False)
                            or getattr(self.q9_branch.signal_wave_jepa, "causal_doc_layers", False)
                        )
                        and getattr(self.q9_branch.signal_wave_jepa, "has_prism_dynamics", False)
                    )
                    else (
                        "v14.1-PrismField"
                        if (
                            self.q9_branch.signal_wave_jepa is not None
                            and getattr(self.q9_branch.signal_wave_jepa, "has_prism_dynamics", False)
                            and getattr(self.q9_branch.signal_wave_jepa, "has_unified_field", False)
                        )
                        else (
                            "v14.0-UnifiedField"
                            if (
                                self.q9_branch.signal_wave_jepa is not None
                                and getattr(self.q9_branch.signal_wave_jepa, "has_unified_field", False)
                            )
                            else (
                                "v13.1-MathOpt"
                                if (
                                    self.q9_branch.signal_wave_jepa is not None
                                    and getattr(self.q9_branch.signal_wave_jepa, "causal_doc_delta", False)
                                    and int(getattr(self.q9_branch.signal_wave_jepa, "wave_dim", 0)) >= 1024
                                    and "13.1" in str((getattr(self.q9_branch.signal_wave_jepa, "metadata", None) or {}).get("version") or "")
                                )
                                else (
                                    "v13.0-MediumScale"
                                    if (
                                        self.q9_branch.signal_wave_jepa is not None
                                        and getattr(self.q9_branch.signal_wave_jepa, "causal_doc_delta", False)
                                        and int(getattr(self.q9_branch.signal_wave_jepa, "wave_dim", 0)) >= 1024
                                    )
                                    else (
                                        "v10.6-SymHybrid"
                                        if (
                                            self.q9_branch.signal_wave_jepa is not None
                                            and getattr(self.q9_branch.signal_wave_jepa, "has_unitary_ops", False)
                                            and getattr(self.q9_branch.signal_wave_jepa, "has_lowrank_deduct", False)
                                            and getattr(self.q9_branch.signal_wave_jepa, "has_lowrank_abduct", False)
                                        )
                                        else ("v7-Base" if self.q9_branch.signal_wave_jepa is not None else "NONE")
                                    )
                                )
                            )
                        )
                    )
                ),
                **(
                    self.q9_branch.signal_wave_jepa.active_elastic_spec()
                    if (self.q9_branch.signal_wave_jepa is not None and hasattr(self.q9_branch.signal_wave_jepa, "active_elastic_spec"))
                    else {}
                ),
            },
            "logic_engine": {
                "total_audits": int(self._logic_engine.total_audits) if self._logic_engine else 0,
                "total_fallacies_caught": int(self._logic_engine.total_fallacies_caught) if self._logic_engine else 0,
            },
            "self_imprint_gate": self._imprint_gate.summary() if self._imprint_gate else None,
            "two_tier_encyclopedia": self.get_two_tier_encyclopedia_status(),
            "autonomous_study": self.autonomous_scheduler.get_status(),
            "unresolved_gaps_open": sum(
                1 for n in (self._reflect_loop_2x.unresolved_notes if self._reflect_loop_2x else ())
                if n.status == "UNSOLVED"
            ),
            "sensory_concepts": len(self._sensory_cortex.concept_bank) if self._sensory_cortex else 0,
            "sensory_perceptions": int(self._sensory_cortex.total_perceptions) if self._sensory_cortex else 0,
            "book_lookup_hits": int(self.lib_agent.book_lookup_hits),
            "tutor_hits": int(self.tutor_bridge.tutor_hits),
            "q9_branch_stats": self.q9_branch.get_stats(),
            "white_light_prism": self.white_light_bus.get_stats(),
            "last_white_light_spectrum": (
                self.white_light_bus.last_report.to_ui_spectrum_dict()
                if self.white_light_bus.last_report is not None
                else None
            ),
            "threshold_calibrator": self.q9_branch.threshold_calibrator.summary(),
            "rule_overlay_stack": self.rule_stack.get_status(),
            "world_model_trace": (
                self.world_model.last_trace.to_dict()
                if self.world_model.last_trace is not None
                else None
            ),
            "last_coord_animation": (
                self.q9_branch.last_coord_animation.to_dict()
                if self.q9_branch.last_coord_animation is not None
                else None
            ),
            "last_thinking_tree": self.q9_branch.last_tree_snapshot,
            "last_dual_stream_encoding": self.last_dual_stream_summary,
            "budget": self.budget.to_dict(),
        }
