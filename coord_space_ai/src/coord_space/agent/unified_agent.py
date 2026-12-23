r"""Stage 1: `HelixUnifiedAgent` — 10대 `ACTIVE_CORE` DNA 통합 차대(Chassis) + Q3-2 / Q8 / Q9 제어 루프.

Helix v6.0의 검증된 10대 핵심 DNA 엔진 위에 완성 모델의 차대(Chassis)를 조립한다:
  1. **영속 2계층 파동 기억 (`G1-Wave + AcousticWave v5.6 + HybridChronobreak`)**:
     - Layer 1(`I-Frame`): MP3 SMR 마스킹(잡담 0비트 차단) + ANC 180° 역위상 수정/취소 +
       CDMA 직교 범위/개체 바인딩 + `Self` 불변 파일럿 자동 동결 + Shazam `route_key=k_ent` $O(1)$ 조회 +
       해마 시간세포 `e^{iωt}` + 돌비 μ-법칙 컴팬딩.
     - Layer 2(`P-Frame`): 아키텍처 독립 이벤트 로그 + 범위 격리 `Prim` 확장 섬(1~20+홉) + 오일러 검증.
     - `.helixmem` (`schema_version = "helix-mem-6.0"`) 콜드 스타트 영구 저장/로드 & `v7.0` 무손실 재투영!
  2. **Q3-2 본 규칙(Born-Rule) 파동 강도 섀넌 엔트로피 $H_{\text{norm}}(p)$ + 원점 `'나'` 박쥐 소나 CFAR SCR**:
     - `0% Attention · 0% Softmax` 원칙을 지켜 파동 에너지 제곱($|\psi|^2$) 기반의 확률 심플렉스와
       배경 바닥 미지 확률($p_{\text{unk}}$)로 섀넌 엔트로피를 산출하고, CFAR SCR과 결합해 환각을 원천 차단한다.
  3. **Q8 내부 작업기억 UI (`InternalWorkspaceUI`)**:
     - 추론 전 입력을 `[scope, source_side, active_entities, extracted_ops, time_anchor, early_z_foreground/culled]`
       구조화 작업판에 정리해 탐색 공간과 방해 잡담을 사전에 정돈한다.
  4. **Q9 자가 탐색 → 수렴 정지 / 능동 외부 질문 제어 루프**:
     - `I-Frame` $O(1)$ 직답 → (미해결 시) 시간세포 크로노브레이크 / `Prim` 확장 섬 다중 홉 / `P-Frame` 모순 감사 /
       타 범위 카메라 교차 스캔을 단계적으로 자가 탐색하고, 수렴·정체 시 환각 추측 대신 구체적 한국어 역질문(`ASK_EXTERNAL`)을 생성한다.
  5. **D139 두 편 원리 (자기 출력 오염 방화벽)**:
     - `source_side="self"` 추론/상상 출력은 절대 외부 사실 범위(`현실` 등)를 덮어쓰지 않고
       격리 범위 `SELF_SIM::<scope>`에만 기록된다.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from ..dna_vault.acoustic_wave_memory import AcousticWaveEpisodicBank, _unit_phase_from_seed
from ..dna_vault.bat_sonar_radar import AcousticBatSonarRadar
from ..dna_vault.hybrid_constellation_memory import DolbyCompander, TemporalPhaseWaveletBank
from ..dna_vault.shader_pipeline_ops import SkinningUVMemoryProjector
from .helix_mem_store import (
    ACTIVE_CORE_DNA_IDS,
    HELIX_MEM_SCHEMA_VERSION,
    HelixEventRecord,
    HelixMemoryFile,
    _utc_now_iso,
)


_KNOWN_SCOPE_PREFIXES: Tuple[Tuple[str, str], ...] = (
    ("화자 의도", "화자_의도"),
    ("화자_의도", "화자_의도"),
    ("동양 교훈", "동양_교훈"),
    ("서양 교훈", "서양_교훈"),
    ("동화", "동화"),
    ("상상", "상상"),
    ("현실", "현실"),
    ("가정", "상상"),
    ("꿈", "상상"),
)

_FILLER_TOKENS: Set[str] = {
    "오늘", "어제", "내일", "정말", "진짜", "참", "매우", "아주", "그냥", "혹시",
    "그런데", "그리고", "하지만", "음", "어", "저기", "있잖아", "날씨가", "날씨",
    "좋네요", "좋다", "반갑습니다", "안녕하세요", "참고로", "사실", "현재", "지금",
}


def _strip_korean_josa(token: str) -> str:
    """한국어 개체/장소 명사 끝의 조사를 안전하게 제거한다."""
    t = token.strip(" .,?!\"'()[]")
    if len(t) <= 1:
        return t
    # 2~3글자 복합 조사 우선 제거
    for suf in ("에서는", "으로는", "에게는", "한테서", "에서", "으로", "에게", "한테", "까지", "부터", "하고", "이랑", "라는", "은요", "는요"):
        if t.endswith(suf) and len(t) - len(suf) >= 2:
            return t[: -len(suf)]
    # 1글자 조사 제거
    for suf in ("은", "는", "이", "가", "을", "를", "에", "로", "와", "과", "의", "도", "만"):
        if t.endswith(suf) and len(t) - len(suf) >= 2:
            return t[: -len(suf)]
    return t


@dataclass
class InternalWorkspaceUI:
    """Q8 내부 작업기억 UI (모델이 추론·기억 전 정보를 정돈하는 구조화 작업판)."""

    raw_input: str
    mode: str                                   # "observe" | "query"
    scope: str = "현실"
    source_side: str = "external"               # "external" | "self"
    relation: str = "location"
    active_entities: List[str] = field(default_factory=list)
    extracted_ops: List[Dict[str, str]] = field(default_factory=list)
    time_anchor: Optional[int] = None
    open_questions: List[str] = field(default_factory=list)
    early_z_foreground_tokens: List[str] = field(default_factory=list)
    early_z_culled_tokens: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_input": self.raw_input,
            "mode": self.mode,
            "scope": self.scope,
            "source_side": self.source_side,
            "relation": self.relation,
            "active_entities": list(self.active_entities),
            "extracted_ops": list(self.extracted_ops),
            "time_anchor": self.time_anchor,
            "open_questions": list(self.open_questions),
            "early_z_foreground_tokens": list(self.early_z_foreground_tokens),
            "early_z_culled_tokens": list(self.early_z_culled_tokens),
        }

    def render_panel(self) -> str:
        ops_str = ", ".join(f"{o.get('op')}({o.get('ent_a')}->{o.get('val', '')})" for o in self.extracted_ops) or "none"
        return (
            f"[WorkspaceUI | mode={self.mode} | scope={self.scope} | side={self.source_side} | "
            f"t={self.time_anchor} | ents={self.active_entities} | ops={ops_str} | "
            f"fg={len(self.early_z_foreground_tokens)} / culled={len(self.early_z_culled_tokens)}]"
        )


@dataclass
class ExplorationStep:
    """Q9 자가 탐색 제어 루프의 단일 스텝 진단 기록."""

    step_idx: int
    action: str
    status: str
    candidate: Optional[str]
    cfar_scr: float
    entropy_norm: float
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_idx": int(self.step_idx),
            "action": self.action,
            "status": self.status,
            "candidate": self.candidate,
            "cfar_scr": round(float(self.cfar_scr), 4),
            "entropy_norm": round(float(self.entropy_norm), 4),
            "detail": self.detail,
        }


@dataclass
class AgentResponse:
    """`HelixUnifiedAgent`의 표준 통합 응답 객체."""

    status: str                                 # "ANSWER", "ASK_EXTERNAL", "OBSERVED", "MASKED_CHATTER", "ISOLATED_SELF_IMAGINATION"
    answer: Optional[str]
    korean_reply: str
    question_for_user: Optional[str]
    scope: str
    entity: str
    relation: str
    route_used: str
    cfar_scr: float
    entropy_norm: float
    top1_echo: float
    p_unknown: float
    explore_steps: List[ExplorationStep]
    workspace: InternalWorkspaceUI
    conflict_candidates: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "answer": self.answer,
            "korean_reply": self.korean_reply,
            "question_for_user": self.question_for_user,
            "scope": self.scope,
            "entity": self.entity,
            "relation": self.relation,
            "route_used": self.route_used,
            "cfar_scr": round(float(self.cfar_scr), 4),
            "entropy_norm": round(float(self.entropy_norm), 4),
            "top1_echo": round(float(self.top1_echo), 4),
            "p_unknown": round(float(self.p_unknown), 4),
            "conflict_candidates": list(self.conflict_candidates),
            "explore_steps": [s.to_dict() for s in self.explore_steps],
            "workspace": self.workspace.to_dict(),
        }


class HelixUnifiedAgent:
    """Helix v6.0 통합 차대(Chassis) 에이전트 — 순수 NumPy $0 로컬 실행 + 선택적 PyTorch 전문가 플러그인."""

    def __init__(
        self,
        initial_values: Optional[Sequence[str]] = None,
        wave_dim: int = 256,
        max_syllables: int = 6,
        n_active_buckets: int = 16,
        snr_freeze_thresh: float = 0.45,
        scr_missing_thresh: float = 2.6,
        top1_min_echo: float = 0.42,
        conflict_ratio_thresh: float = 0.72,
        entropy_confident_max: float = 0.50,
        seed: int = 42,
    ) -> None:
        self.wave_dim = int(wave_dim)
        self.max_syllables = int(max_syllables)
        self.n_active_buckets = int(n_active_buckets)
        self.snr_freeze_thresh = float(snr_freeze_thresh)
        self.scr_missing_thresh = float(scr_missing_thresh)
        self.top1_min_echo = float(top1_min_echo)
        self.conflict_ratio_thresh = float(conflict_ratio_thresh)
        self.entropy_confident_max = float(entropy_confident_max)
        self.seed = int(seed)
        self.created_utc = _utc_now_iso()

        # 핵심 DNA #3/#9/#10: 음향 파동 기억고 + 박쥐 소나 레이더 + 시간세포 + 돌비 컴팬더 + 셰이더 UV 투영기
        self.bank = AcousticWaveEpisodicBank(
            wave_dim=self.wave_dim,
            n_active_buckets=self.n_active_buckets,
            snr_freeze_thresh=self.snr_freeze_thresh,
            seed=self.seed,
        )
        self.sonar = AcousticBatSonarRadar(
            self.bank,
            scr_missing_thresh=self.scr_missing_thresh,
            top1_min_echo=self.top1_min_echo,
            conflict_ratio_thresh=self.conflict_ratio_thresh,
        )
        self.compander = DolbyCompander(mu=15.0)
        self.time_bank = TemporalPhaseWaveletBank(wave_dim=self.wave_dim, seed=self.seed)
        self.shader_projector = SkinningUVMemoryProjector(wave_dim=self.wave_dim, seed=self.seed)

        # 개방형 값 어휘(Value Vocabulary) + CFAR 클러터 기준 무음 프로브 6개(어휘가 0~2개여도 NaN 원천 차단!)
        # 4GB 저사양 PC 최적화: 동적 2배 확장 버퍼(_v_basis_buf)로 O(V^2) np.concatenate 메모리 스래싱 원천 제거!
        self.values: List[str] = []
        self.val_to_id: Dict[str, int] = {}
        self._v_basis_buf = np.zeros((max(16, len(initial_values) if initial_values else 16), self.wave_dim), dtype=np.complex64)
        self._v_basis = self._v_basis_buf[:0]
        self._cfar_ref_basis = np.stack(
            [self.bank.encoder.encode_value_wave(f"__HELIX_CFAR_REF_{i}__") for i in range(6)],
            axis=0,
        ).astype(np.complex64)
        self._full_basis_cache: Optional[np.ndarray] = None

        if initial_values:
            self.register_values_batch(initial_values)

        # 반송파 캐시 (임의 길이 범위/관계/개체 무충돌 보장!)
        self._scope_cache: Dict[str, np.ndarray] = {}
        self._rel_cache: Dict[str, np.ndarray] = {}
        self._ent_cache: Dict[str, np.ndarray] = {}

        # Layer 2 (P-Frame) 영구 이벤트 로그 & 고속 보조 인덱스
        self.event_log: List[HelixEventRecord] = []
        self.known_scopes: Set[str] = {"현실"}
        self.known_entities: Set[str] = set()
        self.known_relations: Set[str] = {"location"}
        self._linked_keys: Set[Tuple[str, str, str]] = set()  # (scope, relation, entity)

        self.tick: int = 0
        self.chatter_turns_blocked: int = 0
        self.self_isolated_events: int = 0
        self._doppler_baseline: Optional[List[np.ndarray]] = None

        # 선택적 GPU 신경망 전문가 슬롯 (v6.0 체크포인트 플러그인 연결용)
        self.neural_experts: Dict[str, Any] = {
            "pre_router": None,
            "shader_g2": None,
            "prim_cfar": None,
            "vision_g2": None,
        }

    # ------------------------------------------------------------------
    # 반송파 & 개방형 어휘 관리
    # ------------------------------------------------------------------
    def _ensure_v_basis_capacity(self, needed: int) -> None:
        cur_cap = int(self._v_basis_buf.shape[0])
        if needed <= cur_cap:
            return
        new_cap = max(needed, max(16, cur_cap * 2))
        new_buf = np.zeros((new_cap, self.wave_dim), dtype=np.complex64)
        n_cur = len(self.values)
        if n_cur > 0:
            new_buf[:n_cur] = self._v_basis_buf[:n_cur]
        self._v_basis_buf = new_buf

    def register_values_batch(self, value_names: Sequence[str]) -> int:
        """다수의 초기/복원 어휘를 단일 선형 패스 O(V)로 초고속 일괄 등록한다."""
        new_vals: List[str] = []
        for raw in value_names:
            val = str(raw).strip()
            if val and val not in self.val_to_id:
                self.val_to_id[val] = len(self.values) + len(new_vals)
                new_vals.append(val)
        if not new_vals:
            return 0
        start = len(self.values)
        end = start + len(new_vals)
        self._ensure_v_basis_capacity(end)
        enc = self.bank.encoder.encode_value_wave
        for i, val in enumerate(new_vals):
            self._v_basis_buf[start + i] = enc(val)
        self.values.extend(new_vals)
        self._v_basis = self._v_basis_buf[:end]
        self._full_basis_cache = None
        return len(new_vals)

    def register_value(self, value_name: str) -> int:
        """새로운 개념/장소/속성 값을 0-BP로 32-하모닉 희소 화음에 등록한다 (개방형 어휘 · 분할상환 O(1)!)."""
        val = str(value_name).strip()
        if not val:
            raise ValueError("빈 값은 어휘에 등록할 수 없습니다.")
        if val in self.val_to_id:
            return self.val_to_id[val]
        idx = len(self.values)
        self._ensure_v_basis_capacity(idx + 1)
        self.values.append(val)
        self.val_to_id[val] = idx
        self._v_basis_buf[idx] = self.bank.encoder.encode_value_wave(val)
        self._v_basis = self._v_basis_buf[: idx + 1]
        self._full_basis_cache = None
        return idx

    def _get_full_basis(self) -> np.ndarray:
        if self._full_basis_cache is None:
            if self._v_basis.shape[0] == 0:
                self._full_basis_cache = self._cfar_ref_basis
            else:
                self._full_basis_cache = np.concatenate([self._v_basis, self._cfar_ref_basis], axis=0)
        return self._full_basis_cache

    def _k_scope(self, scope: str) -> np.ndarray:
        if scope not in self._scope_cache:
            # 셰이더 카메라 관점 행렬(CAM_VIEW::*)과 100% 동일한 SHA-256 단위 위상 회전 (6글자 절삭 충돌 0%!)
            self._scope_cache[scope] = _unit_phase_from_seed(f"CAM_VIEW::{scope}", self.wave_dim)
        return self._scope_cache[scope]

    def _k_rel(self, relation: str) -> np.ndarray:
        if relation not in self._rel_cache:
            if relation == "location":
                self._rel_cache[relation] = np.ones(self.wave_dim, dtype=np.complex64)
            else:
                self._rel_cache[relation] = _unit_phase_from_seed(f"REL_SLOT::{relation}", self.wave_dim)
        return self._rel_cache[relation]

    def _k_scope_rel(self, scope: str, relation: str) -> np.ndarray:
        return (self._k_scope(scope) * self._k_rel(relation)).astype(np.complex64)

    def _k_ent(self, entity: str) -> np.ndarray:
        if entity not in self._ent_cache:
            base = self.bank.encoder.encode_word_unit_key(entity)
            if len(entity) > self.max_syllables:
                tail = _unit_phase_from_seed(f"ENT_TAIL::{entity[self.max_syllables:]}", self.wave_dim)
                base = (base * tail).astype(np.complex64)
            self._ent_cache[entity] = base
        return self._ent_cache[entity]

    # ------------------------------------------------------------------
    # 선택적 GPU 신경 전문가 플러그인 & 차대 자가 진단
    # ------------------------------------------------------------------
    def attach_neural_experts(
        self,
        pre_router: Any = None,
        shader_g2: Any = None,
        prim_cfar: Any = None,
        vision_g2: Any = None,
    ) -> Dict[str, bool]:
        if pre_router is not None:
            self.neural_experts["pre_router"] = pre_router
        if shader_g2 is not None:
            self.neural_experts["shader_g2"] = shader_g2
        if prim_cfar is not None:
            self.neural_experts["prim_cfar"] = prim_cfar
        if vision_g2 is not None:
            self.neural_experts["vision_g2"] = vision_g2
        return {k: (v is not None) for k, v in self.neural_experts.items()}

    def describe_chassis(self) -> Dict[str, Any]:
        """현재 차대에 결합된 10대 `ACTIVE_CORE` DNA, 메모리 통계, 소나 건강도를 요약 반환."""
        return {
            "schema_version": HELIX_MEM_SCHEMA_VERSION,
            "active_core_dnas": list(ACTIVE_CORE_DNA_IDS),
            "carrier_spec": {
                "wave_dim": self.wave_dim,
                "max_syllables": self.max_syllables,
                "seed": self.seed,
                "n_active_buckets": self.n_active_buckets,
            },
            "attached_neural_experts": {k: (v is not None) for k, v in self.neural_experts.items()},
            "vocab_counts": {
                "values": len(self.values),
                "scopes": len(self.known_scopes),
                "entities": len(self.known_entities),
                "relations": len(self.known_relations),
            },
            "tick": self.tick,
            "pframe_events": len(self.event_log),
            "chatter_turns_blocked": self.chatter_turns_blocked,
            "self_isolated_events": self.self_isolated_events,
            "memory_stats": self.bank.memory_stats(),
            "sonar_health": self.sonar.emit_global_ping(),
        }

    # ------------------------------------------------------------------
    # Q3-2 본 규칙(Born-Rule) 파동 강도 섀넌 엔트로피 + CFAR 박쥐 소나
    # ------------------------------------------------------------------
    def _sonar_ping_with_entropy(
        self,
        scope: str,
        entity: str,
        relation: str = "location",
    ) -> Dict[str, Any]:
        """원점 `'나'` 박쥐 소나 핑 -> CFAR SCR + 본 규칙(0% Softmax) 섀넌 엔트로피 동시 계산."""
        if len(self.values) == 0:
            return {
                "status": "ABSTAIN_MISSING",
                "best_val": None,
                "second_val": None,
                "top1_echo": 0.0,
                "top2_echo": 0.0,
                "margin": 0.0,
                "cfar_scr": 0.0,
                "clutter_mean": 0.0,
                "entropy_norm": 1.0,
                "p_unknown": 1.0,
                "scores": np.zeros(0, dtype=np.float32),
            }

        k_sr = self._k_scope_rel(scope, relation)
        k_ent = self._k_ent(entity)
        full_basis = self._get_full_basis()
        all_scores, _ = self.bank.query_scores(k_sr, k_ent, full_basis, route_key=k_ent)

        n_real = len(self.values)
        real_scores = all_scores[:n_real]
        ref_scores = all_scores[n_real:]

        order = np.argsort(real_scores)
        best_i = int(order[-1])
        top1 = float(real_scores[best_i])
        second_i = int(order[-2]) if n_real >= 2 else -1
        top2 = float(real_scores[second_i]) if second_i >= 0 else 0.0
        margin = top1 - top2

        # CFAR 참조 셀: 상위 2개(목표 + 모순 후보)를 제외한 어휘 빈 + 무음 기준 프로브 6개
        if n_real > 2:
            ref_cells = np.concatenate([real_scores[order[:-2]], ref_scores])
        else:
            ref_cells = ref_scores
        clutter_mean = float(np.mean(ref_cells))
        raw_std = float(np.std(ref_cells))
        clutter_std = raw_std + 0.08
        cfar_scr = (top1 - clutter_mean) / clutter_std

        # Q3-2 부드러운 CFAR 니(Knee) 스퀠치 + 본 규칙(Born-Rule |ψ|^2, 0% Softmax!) + 섀넌 연쇄 법칙 엔트로피!
        # 개방형 어휘 K가 10,000개로 늘어나도 배경 잡음 빈이 엔트로피를 오염시키지 않도록
        # 2-시그마 CFAR 잡음 문턱 아래는 0, 문턱~문턱+0.10 구간은 선형 램프로 부드럽게 통과시킨다.
        mu_pos = max(0.0, clutter_mean)
        cfar_gate = mu_pos + max(0.20, 2.0 * raw_std)
        ramp = np.clip((real_scores - cfar_gate) / 0.10, 0.0, 1.0).astype(np.float64)
        sig_amp = np.maximum(real_scores - mu_pos, 0.0).astype(np.float64)
        energies = ramp * (sig_amp ** 2)
        e_floor = float(max(0.22, 1.5 * raw_std) ** 2)
        total_e = float(np.sum(energies)) + e_floor
        probs_real = energies / total_e
        p_unknown = float(e_floor / total_e)

        # 섀넌 연쇄 법칙: 미지 질량(p_unknown)은 M개 미지 후보에 균등 분산된 불확실성(p_unk * log2(M))으로 환산!
        branch_m = float(max(2, min(n_real, 8)))
        log_m = math.log2(branch_m)
        p_all = np.append(probs_real, p_unknown)
        nz = p_all[p_all > 1e-12]
        h_coarse = float(-np.sum(nz * np.log2(nz)))
        h_total_bits = h_coarse + p_unknown * log_m
        entropy_norm = float(min(1.0, h_total_bits / max(1e-6, log_m)))

        best_val = self.values[best_i]
        second_val = self.values[second_i] if second_i >= 0 else None

        if (
            second_i >= 0
            and top1 >= self.top1_min_echo
            and top2 >= self.top1_min_echo
            and (top2 / max(1e-6, top1)) >= self.conflict_ratio_thresh
        ):
            status = "ABSTAIN_CONFLICT"
        elif top1 < self.top1_min_echo or cfar_scr < self.scr_missing_thresh:
            status = "ABSTAIN_MISSING"
        else:
            status = "ANSWER"

        return {
            "status": status,
            "best_val": best_val if status != "ABSTAIN_MISSING" else None,
            "second_val": second_val,
            "top1_echo": top1,
            "top2_echo": top2,
            "margin": margin,
            "cfar_scr": cfar_scr,
            "clutter_mean": clutter_mean,
            "entropy_norm": entropy_norm,
            "p_unknown": p_unknown,
            "scores": real_scores,
        }

    # ------------------------------------------------------------------
    # 기억 기록 (0-BP) + D139 두 편 원리 방화벽 + ANC/MP3/시간세포
    # ------------------------------------------------------------------
    def _apply_event(self, ev: HelixEventRecord, record_in_log: bool = True) -> str:
        """단일 이벤트를 Layer 1(파동 뱅크 + 시간세포) 및 Layer 2(P-Frame)에 결정론적으로 반영한다."""
        self.tick = max(self.tick, int(ev.t))

        # D139 두 편 원리: 자기 출력("self")은 외부 사실 범위('현실' 등)를 절대 오염시키지 못한다!
        if ev.source_side != "external":
            self.self_isolated_events += 1
            iso_scope = ev.scope if ev.scope.startswith("SELF_SIM::") else f"SELF_SIM::{ev.scope}"
            iso_ev = HelixEventRecord(
                t=ev.t,
                op=ev.op,
                scope=iso_scope,
                ent_a=ev.ent_a,
                ent_b_or_loc=ev.ent_b_or_loc,
                source_side="self",
                relation=ev.relation,
                salience=ev.salience,
            )
            if record_in_log:
                self.event_log.append(iso_ev)
            return "ISOLATED_SELF_IMAGINATION"

        self.known_scopes.add(ev.scope)
        self.known_relations.add(ev.relation)
        if ev.ent_a:
            self.known_entities.add(ev.ent_a)

        if record_in_log:
            self.event_log.append(ev)

        op = ev.op
        if op in ("link", "unlink"):
            if ev.ent_b_or_loc:
                self.known_entities.add(ev.ent_b_or_loc)
            if op == "link":
                self._linked_keys.add((ev.scope, ev.relation, ev.ent_a))
                self._linked_keys.add((ev.scope, ev.relation, ev.ent_b_or_loc))
            return "OBSERVED"

        if op == "dest":
            if ev.ent_b_or_loc:
                self.register_value(ev.ent_b_or_loc)
            self._linked_keys.add((ev.scope, ev.relation, ev.ent_a))
            return "OBSERVED"

        k_sr = self._k_scope_rel(ev.scope, ev.relation)
        k_ent = self._k_ent(ev.ent_a)

        if op == "cancel":
            if self._v_basis.shape[0] > 0:
                self.bank.anc_cancel(k_sr, k_ent, value_basis=self._v_basis, route_key=k_ent)
            return "OBSERVED"

        if op == "swap":
            ent_b = ev.ent_b_or_loc
            if not ent_b:
                return "OBSERVED"
            self.known_entities.add(ent_b)
            # 스키닝 뼈대 자리 교환: 두 개체의 현재 파동을 읽어 ANC로 소거 후 맞교환 기록!
            pa = self._sonar_ping_with_entropy(ev.scope, ev.ent_a, ev.relation)
            pb = self._sonar_ping_with_entropy(ev.scope, ent_b, ev.relation)
            val_a, val_b = pa["best_val"], pb["best_val"]
            if val_a is None or val_b is None:
                # Layer 1에 없으면 P-Frame에서 보강
                st_map, _, _ = self._replay_pframe(up_to_t=ev.t - 1)
                if val_a is None and st_map.get((ev.scope, ev.relation, ev.ent_a)):
                    val_a = st_map[(ev.scope, ev.relation, ev.ent_a)][-1]
                if val_b is None and st_map.get((ev.scope, ev.relation, ent_b)):
                    val_b = st_map[(ev.scope, ev.relation, ent_b)][-1]
            k_ent_b = self._k_ent(ent_b)
            if self._v_basis.shape[0] > 0:
                self.bank.anc_cancel(k_sr, k_ent, value_basis=self._v_basis, route_key=k_ent)
                self.bank.anc_cancel(k_sr, k_ent_b, value_basis=self._v_basis, route_key=k_ent_b)
            if val_b is not None:
                idx_b = self.register_value(val_b)
                wb = self._v_basis[idx_b]
                self.bank.write_fact(k_sr, k_ent, wb, salience=max(1.2, ev.salience), force_keep=True, compress_mp3=True, route_key=k_ent)
                self.time_bank.write_event(ev.t, k_sr, k_ent, wb, compress_bits=4, compander=self.compander)
            if val_a is not None:
                idx_a = self.register_value(val_a)
                wa = self._v_basis[idx_a]
                self.bank.write_fact(k_sr, k_ent_b, wa, salience=max(1.2, ev.salience), force_keep=True, compress_mp3=True, route_key=k_ent_b)
                self.time_bank.write_event(ev.t, k_sr, k_ent_b, wa, compress_bits=4, compander=self.compander)
            return "OBSERVED"

        if op in ("fact", "update"):
            val_idx = self.register_value(ev.ent_b_or_loc)
            w = self._v_basis[val_idx]
            if op == "update":
                # ANC 180° 역위상 상쇄로 옛 사실 소거 후 새 사실 기록 (route_key=k_ent 일관 유지!)
                self.bank.anc_cancel(k_sr, k_ent, value_basis=self._v_basis, route_key=k_ent)
                self.bank.write_fact(
                    k_sr,
                    k_ent,
                    w,
                    salience=max(1.3, ev.salience),
                    force_keep=True,
                    compress_mp3=True,
                    route_key=k_ent,
                )
            else:
                # fact: 동일 값이 이미 강하게 각인되어 있으면 중복 진폭 폭주 방지 (O(1) 단일 타깃 파동 대조!)
                cur_scores, _ = self.bank.query_scores(k_sr, k_ent, w.reshape(1, -1), route_key=k_ent)
                if float(cur_scores[0]) < 0.72:
                    self.bank.write_fact(
                        k_sr,
                        k_ent,
                        w,
                        salience=ev.salience,
                        force_keep=True,
                        compress_mp3=True,
                        route_key=k_ent,
                    )
            self.time_bank.write_event(ev.t, k_sr, k_ent, w, compress_bits=4, compander=self.compander)
            return "OBSERVED"

        return "OBSERVED"

    def observe(
        self,
        op: str,
        scope: str,
        ent_a: str = "",
        ent_b_or_loc: str = "",
        source_side: str = "external",
        relation: str = "location",
        salience: float = 1.0,
    ) -> AgentResponse:
        """구조화 사건 1건을 0-BP로 관측·기억 (잡담은 MP3 SMR 마스킹으로 0비트 차단)."""
        self.tick += 1
        ws = InternalWorkspaceUI(
            raw_input=f"{op}({scope}, {ent_a}, {ent_b_or_loc})",
            mode="observe",
            scope=scope,
            source_side=source_side,
            relation=relation,
            active_entities=[e for e in (ent_a, ent_b_or_loc if op in ("link", "unlink", "swap") else "") if e],
            extracted_ops=[{"op": op, "ent_a": ent_a, "val": ent_b_or_loc}],
        )

        if op == "chatter":
            # MP3 심리음향 마스킹 게이트에 평탄 잡음 전달 -> 배경 잡담 0비트 차단 & 비트 저수지 적립!
            flat_noise = np.ones(self.wave_dim, dtype=np.complex64) / math.sqrt(float(self.wave_dim))
            pkt = self.bank.codec.encode_packet(flat_noise, salience=0.05, force_keep=False)
            if pkt is None:
                self.chatter_turns_blocked += 1
            return AgentResponse(
                status="MASKED_CHATTER",
                answer=None,
                korean_reply="배경 잡담으로 판정해 장기기억 승격을 차단했습니다 (0 bits).",
                question_for_user=None,
                scope=scope,
                entity=ent_a,
                relation=relation,
                route_used="mp3_smr_mask",
                cfar_scr=0.0,
                entropy_norm=0.0,
                top1_echo=0.0,
                p_unknown=0.0,
                explore_steps=[],
                workspace=ws,
            )

        ev = HelixEventRecord(
            t=self.tick,
            op=op,
            scope=scope,
            ent_a=ent_a,
            ent_b_or_loc=ent_b_or_loc,
            source_side=source_side,
            relation=relation,
            salience=salience,
        )
        res_status = self._apply_event(ev, record_in_log=True)
        if res_status == "ISOLATED_SELF_IMAGINATION":
            reply = f"자기 추측(self) 출력이므로 ‘{scope}’ 외부 기억을 보호하고 ‘SELF_SIM::{scope}’에 격리했습니다."
            route = "d139_self_firewall"
        else:
            reply = f"‘{scope}’ 범위의 [{op}] 사건(‘{ent_a}’ -> ‘{ent_b_or_loc}’)을 0-BP 파동 기억에 반영했습니다 (t={self.tick})."
            route = "acoustic_wave_0bp_write"

        return AgentResponse(
            status=res_status,
            answer=ent_b_or_loc or None,
            korean_reply=reply,
            question_for_user=None,
            scope=scope,
            entity=ent_a,
            relation=relation,
            route_used=route,
            cfar_scr=0.0,
            entropy_norm=0.0,
            top1_echo=0.0,
            p_unknown=0.0,
            explore_steps=[],
            workspace=ws,
        )

    # ------------------------------------------------------------------
    # Layer 2 (P-Frame) 결정론 리플레이 + 범위 격리 Prim 확장 섬 + 오일러 검증
    # ------------------------------------------------------------------
    def _replay_pframe(
        self,
        up_to_t: Optional[int] = None,
    ) -> Tuple[
        Dict[Tuple[str, str, str], List[str]],
        Dict[Tuple[str, str, str], str],
        Dict[Tuple[str, str, str], Set[str]],
    ]:
        """외부(`source_side == 'external'`) 이벤트만 결정론 재생 -> (사실 목록, 종착점, 범위 격리 인접 그래프)."""
        active_facts: Dict[Tuple[str, str, str], List[str]] = {}
        dest_map: Dict[Tuple[str, str, str], str] = {}
        adj: Dict[Tuple[str, str, str], Set[str]] = {}

        for ev in self.event_log:
            if up_to_t is not None and ev.t > up_to_t:
                break
            if ev.source_side != "external":
                continue

            key = (ev.scope, ev.relation, ev.ent_a)
            if ev.op == "fact":
                vals = active_facts.setdefault(key, [])
                if ev.ent_b_or_loc not in vals:
                    vals.append(ev.ent_b_or_loc)
            elif ev.op == "update":
                active_facts[key] = [ev.ent_b_or_loc]
            elif ev.op == "cancel":
                active_facts.pop(key, None)
            elif ev.op == "dest":
                dest_map[key] = ev.ent_b_or_loc
            elif ev.op == "link":
                key_b = (ev.scope, ev.relation, ev.ent_b_or_loc)
                adj.setdefault(key, set()).add(ev.ent_b_or_loc)
                adj.setdefault(key_b, set()).add(ev.ent_a)
            elif ev.op == "unlink":
                key_b = (ev.scope, ev.relation, ev.ent_b_or_loc)
                adj.setdefault(key, set()).discard(ev.ent_b_or_loc)
                adj.setdefault(key_b, set()).discard(ev.ent_a)
            elif ev.op == "swap":
                key_b = (ev.scope, ev.relation, ev.ent_b_or_loc)
                fa = active_facts.get(key)
                fb = active_facts.get(key_b)
                if fa is None:
                    active_facts.pop(key_b, None)
                else:
                    active_facts[key_b] = list(fa)
                if fb is None:
                    active_facts.pop(key, None)
                else:
                    active_facts[key] = list(fb)
                da = dest_map.get(key)
                db = dest_map.get(key_b)
                if da is not None or db is not None:
                    if da is None:
                        dest_map.pop(key_b, None)
                    else:
                        dest_map[key_b] = da
                    if db is None:
                        dest_map.pop(key, None)
                    else:
                        dest_map[key] = db

        return active_facts, dest_map, adj

    def _prim_expand_island(
        self,
        scope: str,
        entity: str,
        relation: str = "location",
        up_to_t: Optional[int] = None,
    ) -> Tuple[Optional[str], Dict[str, Any]]:
        """범위 격리 Prim 확장 섬(사이클 차단, 임의 1~20+홉) + 오일러 홀수점 차수 검사."""
        active_facts, dest_map, adj = self._replay_pframe(up_to_t=up_to_t)

        visited: Set[str] = {entity}
        frontier: List[str] = [entity]
        hops = 0
        while frontier:
            nxt: List[str] = []
            for u in frontier:
                for v in sorted(adj.get((scope, relation, u), set())):
                    if v not in visited:
                        visited.add(v)
                        nxt.append(v)
            if nxt:
                hops += 1
            frontier = nxt

        degrees = [len([v for v in adj.get((scope, relation, u), set()) if v in visited]) for u in visited]
        odd_vertices = sum(1 for d in degrees if d % 2 == 1)

        # 1) 섬 안에 종착점(dest)이 있으면 추이 이동 우선 적용
        dest_hits: List[str] = []
        for u in sorted(visited):
            d_val = dest_map.get((scope, relation, u))
            if d_val is not None and d_val not in dest_hits:
                dest_hits.append(d_val)

        if len(dest_hits) == 1:
            return dest_hits[0], {
                "island_size": len(visited),
                "hops_expanded": hops,
                "odd_vertices": odd_vertices,
                "euler_path_valid": bool(odd_vertices in (0, 2) and len(visited) > 1),
                "conflict_values": [],
                "source": "prim_dest",
            }
        if len(dest_hits) > 1:
            return None, {
                "island_size": len(visited),
                "hops_expanded": hops,
                "odd_vertices": odd_vertices,
                "euler_path_valid": False,
                "conflict_values": dest_hits,
                "source": "prim_dest_conflict",
            }

        # 2) 직접 상태표 조회 (충돌 감지도 포함!)
        facts = active_facts.get((scope, relation, entity), [])
        if len(facts) == 1:
            return facts[0], {
                "island_size": len(visited),
                "hops_expanded": hops,
                "odd_vertices": odd_vertices,
                "euler_path_valid": bool(odd_vertices in (0, 2) and len(visited) > 1),
                "conflict_values": [],
                "source": "pframe_direct",
            }
        if len(facts) > 1:
            return None, {
                "island_size": len(visited),
                "hops_expanded": hops,
                "odd_vertices": odd_vertices,
                "euler_path_valid": False,
                "conflict_values": list(facts),
                "source": "pframe_conflict",
            }

        return None, {
            "island_size": len(visited),
            "hops_expanded": hops,
            "odd_vertices": odd_vertices,
            "euler_path_valid": False,
            "conflict_values": [],
            "source": "missing",
        }

    # ------------------------------------------------------------------
    # Q9 자가 탐색 -> 수렴 정지 / 능동 외부 질문 제어 루프
    # ------------------------------------------------------------------
    def answer_query(
        self,
        scope: str,
        entity: str,
        relation: str = "location",
        at_time: Optional[int] = None,
        max_explore_steps: int = 4,
        allow_cross_scope_hint: bool = True,
        workspace: Optional[InternalWorkspaceUI] = None,
    ) -> AgentResponse:
        """Q3-2 엔트로피 + Q9 자가 탐색 루프 기반 통합 질의 응답 (환각 차단 & 능동 역질문)."""
        ws = workspace or InternalWorkspaceUI(
            raw_input=f"query({scope}, {entity}, rel={relation}, t={at_time})",
            mode="query",
            scope=scope,
            source_side="external",
            relation=relation,
            active_entities=[entity],
            time_anchor=at_time,
            open_questions=[f"{scope}에서 {entity}의 {relation} 값은?"],
        )

        steps: List[ExplorationStep] = []
        step_no = 0
        last_scr = 0.0
        last_ent = 1.0
        last_top1 = 0.0
        last_punk = 1.0

        # --------------------------------------------------------------
        # 분기 A: 과거 시점 t 크로노브레이크 질의 (`at_time is not None`)
        # --------------------------------------------------------------
        if at_time is not None:
            step_no += 1
            if self._v_basis.shape[0] > 0:
                k_sr = self._k_scope_rel(scope, relation)
                k_ent = self._k_ent(entity)
                sc_t, top1_t = self.time_bank.query_at_time(at_time, k_sr, k_ent, self._v_basis)
                ord_t = np.argsort(sc_t)
                best_t = int(ord_t[-1])
                mar_t = float(sc_t[best_t] - sc_t[ord_t[-2]]) if len(ord_t) >= 2 else float(top1_t)
                cand_t = self.values[best_t] if top1_t >= 0.48 and mar_t >= 0.22 else None
                steps.append(
                    ExplorationStep(
                        step_idx=step_no,
                        action="chronobreak_time_wave",
                        status="ANSWER" if cand_t else "UNCERTAIN",
                        candidate=cand_t,
                        cfar_scr=round(top1_t / 0.12, 3),
                        entropy_norm=0.12 if cand_t else 0.78,
                        detail=f"시간세포 e^(iωt) t={at_time} 공명={top1_t:.3f}, 마진={mar_t:.3f}",
                    )
                )
                if cand_t is not None:
                    return AgentResponse(
                        status="ANSWER",
                        answer=cand_t,
                        korean_reply=f"시점 {at_time} 기준, ‘{scope}’ 범위에서 ‘{entity}’은(는) ‘{cand_t}’에 있었습니다.",
                        question_for_user=None,
                        scope=scope,
                        entity=entity,
                        relation=relation,
                        route_used="chronobreak_time_wave",
                        cfar_scr=float(top1_t / 0.12),
                        entropy_norm=0.12,
                        top1_echo=float(top1_t),
                        p_unknown=0.05,
                        explore_steps=steps,
                        workspace=ws,
                    )

            # 시간세포에 정확 틱 기록이 없거나 구간 중간 시점이면 P-Frame 결정론 크로노브레이크!
            step_no += 1
            val_p, meta_p = self._prim_expand_island(scope, entity, relation=relation, up_to_t=at_time)
            steps.append(
                ExplorationStep(
                    step_idx=step_no,
                    action="pframe_chronobreak_replay",
                    status="ANSWER" if val_p else "ABSTAIN_MISSING",
                    candidate=val_p,
                    cfar_scr=10.0 if val_p else 0.0,
                    entropy_norm=0.0 if val_p else 1.0,
                    detail=f"P-Frame 시점 t<={at_time} 결정론 리플레이 ({meta_p['source']})",
                )
            )
            if val_p is not None:
                return AgentResponse(
                    status="ANSWER",
                    answer=val_p,
                    korean_reply=f"시점 {at_time} 기준, ‘{scope}’ 범위에서 ‘{entity}’은(는) ‘{val_p}’에 있었습니다.",
                    question_for_user=None,
                    scope=scope,
                    entity=entity,
                    relation=relation,
                    route_used="pframe_chronobreak_replay",
                    cfar_scr=10.0,
                    entropy_norm=0.0,
                    top1_echo=1.0,
                    p_unknown=0.0,
                    explore_steps=steps,
                    workspace=ws,
                )

            q_msg = f"시점 {at_time}의 ‘{scope}’ 범위에서 ‘{entity}’에 대한 확인된 기록이 없습니다. 당시 상태를 알려주시겠어요?"
            return AgentResponse(
                status="ASK_EXTERNAL",
                answer=None,
                korean_reply=q_msg,
                question_for_user=q_msg,
                scope=scope,
                entity=entity,
                relation=relation,
                route_used="abstain_chronobreak_missing",
                cfar_scr=0.0,
                entropy_norm=1.0,
                top1_echo=0.0,
                p_unknown=1.0,
                explore_steps=steps,
                workspace=ws,
            )

        # --------------------------------------------------------------
        # 분기 B: 현재 시점 질의 — Q9 단계별 자가 탐색 루프
        # Step 1: Layer 1 (I-Frame) 원점 '나' 박쥐 소나 + Q3-2 섀넌 엔트로피 ($O(1)$!)
        # --------------------------------------------------------------
        step_no += 1
        ping = self._sonar_ping_with_entropy(scope, entity, relation=relation)
        last_scr = float(ping["cfar_scr"])
        last_ent = float(ping["entropy_norm"])
        last_top1 = float(ping["top1_echo"])
        last_punk = float(ping["p_unknown"])
        has_active_links = (scope, relation, entity) in self._linked_keys

        steps.append(
            ExplorationStep(
                step_idx=step_no,
                action="sonar_iframe_ping",
                status=ping["status"],
                candidate=ping["best_val"],
                cfar_scr=last_scr,
                entropy_norm=last_ent,
                detail=(
                    f"top1={last_top1:.3f}, SCR={last_scr:.2f}, H_norm={last_ent:.3f}, "
                    f"p_unk={last_punk:.3f}, has_links={has_active_links}"
                ),
            )
        )

        # 고신뢰 단일 사실이고 연결된 미확장 다중 홉 체인이 없으면 1스텝 만에 O(1) 즉시 해결!
        if (
            ping["status"] == "ANSWER"
            and last_ent <= self.entropy_confident_max
            and last_punk <= 0.35
            and not has_active_links
        ):
            ans = str(ping["best_val"])
            return AgentResponse(
                status="ANSWER",
                answer=ans,
                korean_reply=f"‘{scope}’ 범위에서 ‘{entity}’은(는) ‘{ans}’에 있습니다.",
                question_for_user=None,
                scope=scope,
                entity=entity,
                relation=relation,
                route_used="sonar_iframe_o1",
                cfar_scr=last_scr,
                entropy_norm=last_ent,
                top1_echo=last_top1,
                p_unknown=last_punk,
                explore_steps=steps,
                workspace=ws,
            )

        # Step 2: 모순 충돌 감사 (`ABSTAIN_CONFLICT`) 또는 `Prim` 다중 홉/자가치유 탐색!
        if step_no < max_explore_steps:
            step_no += 1
            val_p, meta_p = self._prim_expand_island(scope, entity, relation=relation, up_to_t=None)
            action_name = "pframe_conflict_audit" if ping["status"] == "ABSTAIN_CONFLICT" else "prim_expanding_island"
            conflict_vals = list(meta_p.get("conflict_values", []))

            if conflict_vals:
                steps.append(
                    ExplorationStep(
                        step_idx=step_no,
                        action=action_name,
                        status="ABSTAIN_CONFLICT",
                        candidate=None,
                        cfar_scr=last_scr,
                        entropy_norm=last_ent,
                        detail=f"미해결 모순 사실 확인: {conflict_vals}",
                    )
                )
                joined = "’와(과) ‘".join(conflict_vals)
                q_msg = f"‘{scope}’ 범위에서 ‘{entity}’의 기억이 ‘{joined}’(으)로 서로 충돌합니다. 어느 쪽이 최신 사실인가요?"
                return AgentResponse(
                    status="ASK_EXTERNAL",
                    answer=None,
                    korean_reply=q_msg,
                    question_for_user=q_msg,
                    scope=scope,
                    entity=entity,
                    relation=relation,
                    route_used="abstain_conflict_ask",
                    cfar_scr=last_scr,
                    entropy_norm=last_ent,
                    top1_echo=last_top1,
                    p_unknown=last_punk,
                    explore_steps=steps,
                    workspace=ws,
                    conflict_candidates=conflict_vals,
                )

            if val_p is not None:
                hops = int(meta_p.get("hops_expanded", 0))
                src = str(meta_p.get("source", "prim_dest"))
                steps.append(
                    ExplorationStep(
                        step_idx=step_no,
                        action=action_name,
                        status="ANSWER",
                        candidate=val_p,
                        cfar_scr=max(last_scr, 8.0),
                        entropy_norm=0.0,
                        detail=f"자가 탐색 성공 ({src}, island={meta_p['island_size']}, hops={hops}, euler={meta_p['euler_path_valid']})",
                    )
                )
                if hops > 0 and src == "prim_dest":
                    reply = f"‘{scope}’ 범위에서 {hops}단계 연결 추적 결과, ‘{entity}’은(는) ‘{val_p}’에 있습니다."
                    route = f"prim_expanding_island_{hops}hop"
                elif ping["status"] == "ABSTAIN_CONFLICT":
                    reply = f"파동 충돌을 P-Frame 최신 기록으로 검증한 결과, ‘{scope}’ 범위에서 ‘{entity}’은(는) ‘{val_p}’에 있습니다."
                    route = "pframe_conflict_resolved"
                else:
                    reply = f"‘{scope}’ 범위에서 ‘{entity}’은(는) ‘{val_p}’에 있습니다."
                    route = "pframe_self_heal"
                return AgentResponse(
                    status="ANSWER",
                    answer=val_p,
                    korean_reply=reply,
                    question_for_user=None,
                    scope=scope,
                    entity=entity,
                    relation=relation,
                    route_used=route,
                    cfar_scr=max(last_scr, 8.0),
                    entropy_norm=0.0,
                    top1_echo=max(last_top1, 1.0),
                    p_unknown=0.0,
                    explore_steps=steps,
                    workspace=ws,
                )

            steps.append(
                ExplorationStep(
                    step_idx=step_no,
                    action=action_name,
                    status="STALLED",
                    candidate=None,
                    cfar_scr=last_scr,
                    entropy_norm=last_ent,
                    detail=f"확장 섬 크기={meta_p['island_size']}, 홉={meta_p['hops_expanded']}, 일치 사실 없음",
                )
            )

        # Step 3: 타 범위 카메라(Vertex View Matrix) 교차 스캔 (답을 누설·혼합하지 않고 힌트만 확인!)
        other_scopes_found: List[str] = []
        if allow_cross_scope_hint and step_no < max_explore_steps:
            step_no += 1
            for alt_sc in sorted(self.known_scopes):
                if alt_sc == scope or alt_sc.startswith("SELF_SIM::"):
                    continue
                alt_ping = self._sonar_ping_with_entropy(alt_sc, entity, relation=relation)
                if alt_ping["status"] == "ANSWER":
                    other_scopes_found.append(alt_sc)
            steps.append(
                ExplorationStep(
                    step_idx=step_no,
                    action="cross_scope_camera_scan",
                    status="HINT_ONLY" if other_scopes_found else "CONVERGENCE_STOP",
                    candidate=None,
                    cfar_scr=last_scr,
                    entropy_norm=last_ent,
                    detail=(
                        f"타 범위 카메라에서 기록 감지(격리 유지): {other_scopes_found}"
                        if other_scopes_found
                        else "전 범위 내부 탐색 수렴 정지(신규 근거 0건)"
                    ),
                )
            )

        # Q9 수렴 정지 -> 환각 차단 + 구체적 한국어 외부 질문 생성!
        if other_scopes_found:
            alt_str = ", ".join(f"‘{s}’" for s in other_scopes_found)
            q_msg = (
                f"‘{scope}’ 범위에서는 ‘{entity}’에 대한 확인된 기억이 없습니다"
                f"(참고: {alt_str} 범위에는 기록이 있으나 범위를 혼합하지 않았습니다). "
                f"‘{scope}’ 기준의 사실을 알려주시겠어요?"
            )
        else:
            q_msg = f"‘{scope}’ 범위에서 ‘{entity}’에 대한 확인된 기억이 없습니다. 관련 사실을 알려주시겠어요?"

        return AgentResponse(
            status="ASK_EXTERNAL",
            answer=None,
            korean_reply=q_msg,
            question_for_user=q_msg,
            scope=scope,
            entity=entity,
            relation=relation,
            route_used="abstain_missing_ask",
            cfar_scr=last_scr,
            entropy_norm=last_ent,
            top1_echo=last_top1,
            p_unknown=last_punk,
            explore_steps=steps,
            workspace=ws,
        )

    # ------------------------------------------------------------------
    # Q8 내부 작업기억 UI 한국어 어포던스 인터페이스 (`tell_korean` / `ask_korean`)
    # ------------------------------------------------------------------
    def _extract_scope_and_time(self, text: str) -> Tuple[str, Optional[int], str]:
        cleaned = text.strip()
        scope = "현실"
        time_anchor: Optional[int] = None

        # [동화] 형태 태그 확인
        m_tag = re.match(r"^\[([^\]]+)\]\s*(.*)$", cleaned)
        if m_tag:
            scope = m_tag.group(1).strip()
            cleaned = m_tag.group(2).strip()
        else:
            for prefix, canon in _KNOWN_SCOPE_PREFIXES:
                for pat in (rf"^{re.escape(prefix)}\s*에서\s+", rf"^{re.escape(prefix)}\s*속\s+"):
                    if re.match(pat, cleaned):
                        scope = canon
                        cleaned = re.sub(pat, "", cleaned, count=1).strip()
                        break

        # 시점 t 크로노브레이크 태그 확인
        m_time = re.search(r"(?:시점\s*|t\s*=\s*)(\d+)(?:에서|에|기준으로|기준)?", cleaned)
        if m_time:
            time_anchor = int(m_time.group(1))
            cleaned = (cleaned[: m_time.start()] + " " + cleaned[m_time.end() :]).strip()

        return scope, time_anchor, cleaned

    def parse_korean_to_workspace(
        self,
        text: str,
        mode: str = "observe",
        source_side: str = "external",
    ) -> InternalWorkspaceUI:
        """자연어 한국어 입력을 추론 전 Q8 구조화 작업판(`InternalWorkspaceUI`)으로 정돈한다."""
        scope, time_anchor, body = self._extract_scope_and_time(text)
        raw_tokens = [tok.strip(" .,?!\"'") for tok in body.split() if tok.strip(" .,?!\"'")]
        fg_tokens: List[str] = []
        culled_tokens: List[str] = []
        for tok in raw_tokens:
            if tok in _FILLER_TOKENS:
                culled_tokens.append(tok)
            else:
                fg_tokens.append(tok)

        ws = InternalWorkspaceUI(
            raw_input=text,
            mode=mode,
            scope=scope,
            source_side=source_side,
            relation="location",
            time_anchor=time_anchor,
            early_z_foreground_tokens=fg_tokens,
            early_z_culled_tokens=culled_tokens,
        )

        if mode == "query":
            m_q = re.search(r"([가-힣A-Za-z0-9_]+?)(?:은|는|이|가)\s*(?:어디|무엇|어느)", body)
            ent = _strip_korean_josa(m_q.group(1)) if m_q else (_strip_korean_josa(fg_tokens[0]) if fg_tokens else "")
            if ent:
                ws.active_entities.append(ent)
            ws.open_questions.append(body)
            return ws

        # 1) 자리 교환(Swap)
        m_swap = re.search(
            r"([가-힣A-Za-z0-9_]+?)(?:와|과|하고)\s+([가-힣A-Za-z0-9_]+?)(?:은|는|이|가)?\s*(?:서로\s*)?(?:자리를\s*바꿨|자리를\s*교환|맞바꿨|교환했)",
            body,
        )
        if m_swap:
            ea, eb = _strip_korean_josa(m_swap.group(1)), _strip_korean_josa(m_swap.group(2))
            ws.active_entities = [ea, eb]
            ws.extracted_ops.append({"op": "swap", "ent_a": ea, "val": eb})
            return ws

        # 2) 취소(Cancel)
        m_cancel = re.search(
            r"([가-힣A-Za-z0-9_]+?)(?:의|은|는|이|가)\s*(?:기록을\s*|[가-힣A-Za-z0-9_]+?(?:에|에서)\s+)?(?:취소|삭제|지워|잊어|없다|있지\s*않)",
            body,
        )
        if m_cancel or ("취소" in body and fg_tokens):
            ea = _strip_korean_josa(m_cancel.group(1)) if m_cancel else _strip_korean_josa(fg_tokens[0])
            ws.active_entities = [ea]
            ws.extracted_ops.append({"op": "cancel", "ent_a": ea, "val": ""})
            return ws

        # 3) 연결(Link: 따라갔다 / 함께 간다)
        m_link = re.search(
            r"([가-힣A-Za-z0-9_]+?)(?:은|는|이|가)\s+([가-힣A-Za-z0-9_]+?)(?:을|를|와|과)\s*(?:따라갔|함께\s*간|같이\s*갔|동행)",
            body,
        )
        if m_link:
            ea, eb = _strip_korean_josa(m_link.group(1)), _strip_korean_josa(m_link.group(2))
            ws.active_entities = [ea, eb]
            ws.extracted_ops.append({"op": "link", "ent_a": ea, "val": eb})
            return ws

        # 4) 종착 목적지(Dest)
        m_dest = re.search(
            r"([가-힣A-Za-z0-9_]+?)(?:은|는|이|가)\s+([가-힣A-Za-z0-9_]+?)(?:으로|로|에)\s*(?:도착했|향했)",
            body,
        )
        if m_dest:
            ea, loc = _strip_korean_josa(m_dest.group(1)), _strip_korean_josa(m_dest.group(2))
            ws.active_entities = [ea]
            ws.extracted_ops.append({"op": "dest", "ent_a": ea, "val": loc})
            return ws

        # 5) 수정/이동(Update)
        m_upd = re.search(
            r"([가-힣A-Za-z0-9_]+?)(?:은|는|이|가)\s+(?:사실\s+)?([가-힣A-Za-z0-9_]+?)(?:으로|로|에)\s*(?:옮겼|이동했|갔|변경했|바뀌었)",
            body,
        )
        if m_upd:
            ea, loc = _strip_korean_josa(m_upd.group(1)), _strip_korean_josa(m_upd.group(2))
            ws.active_entities = [ea]
            ws.extracted_ops.append({"op": "update", "ent_a": ea, "val": loc})
            return ws

        # 6) 일반 사실(Fact)
        m_fact = re.search(
            r"([가-힣A-Za-z0-9_]+?)(?:은|는|이|가)\s+(?:사실\s+)?([가-힣A-Za-z0-9_]+?)(?:에|에서)\s*(?:있다|있어|있습니다|보관|놓여|숨겼|머문다|산다)",
            body,
        )
        if m_fact:
            ea, loc = _strip_korean_josa(m_fact.group(1)), _strip_korean_josa(m_fact.group(2))
            ws.active_entities = [ea]
            op_kind = "update" if "사실 " in body else "fact"
            ws.extracted_ops.append({"op": op_kind, "ent_a": ea, "val": loc})
            return ws

        # 7) 그 외 일상 잡담 -> MP3 SMR 0비트 마스킹 대상
        ws.extracted_ops.append({"op": "chatter", "ent_a": "", "val": ""})
        return ws

    def tell_korean(self, utterance: str, source_side: str = "external", salience: float = 1.0) -> AgentResponse:
        """한국어 서술문을 Q8 작업판으로 정돈한 뒤 0-BP 파동 기억에 반영한다."""
        ws = self.parse_korean_to_workspace(utterance, mode="observe", source_side=source_side)
        op_info = ws.extracted_ops[0] if ws.extracted_ops else {"op": "chatter", "ent_a": "", "val": ""}
        resp = self.observe(
            op=op_info["op"],
            scope=ws.scope,
            ent_a=op_info.get("ent_a", ""),
            ent_b_or_loc=op_info.get("val", ""),
            source_side=source_side,
            relation=ws.relation,
            salience=salience,
        )
        resp.workspace = ws
        return resp

    def ask_korean(self, question: str, max_explore_steps: int = 4) -> AgentResponse:
        """한국어 질문을 Q8 작업판으로 정돈한 뒤 Q9 자가 탐색 제어 루프로 응답한다."""
        ws = self.parse_korean_to_workspace(question, mode="query", source_side="external")
        ent = ws.active_entities[0] if ws.active_entities else ""
        return self.answer_query(
            scope=ws.scope,
            entity=ent,
            relation=ws.relation,
            at_time=ws.time_anchor,
            max_explore_steps=max_explore_steps,
            workspace=ws,
        )

    # ------------------------------------------------------------------
    # 도플러 선택 수면 레이더 & 자가 치유 / 영구 저장(`.helixmem`)
    # ------------------------------------------------------------------
    def capture_doppler_baseline(self) -> int:
        """도플러 편이 수면 감지용 기준 파동 스냅샷을 캡처한다."""
        self._doppler_baseline = self.sonar.snapshot_echo_field()
        return len(self._doppler_baseline)

    def run_doppler_sleep_check(self, drift_thresh: float = 0.12) -> Dict[str, Any]:
        """기준 스냅샷 대비 위상 변화(ΔΦ)가 큰 급변 버킷만 선별해 T2-D 선택 수면 대상을 반환한다."""
        if self._doppler_baseline is None:
            self.capture_doppler_baseline()
        assert self._doppler_baseline is not None
        return self.sonar.doppler_sleep_scan(self._doppler_baseline, drift_thresh=drift_thresh)

    def trace_backward_cause_via_time_reflection(
        self,
        scope: str,
        target_effect: str,
        *,
        relation: str = "location",
        max_hops: int = 6,
    ) -> Dict[str, Any]:
        """광학 시간 반사(`5rDm9etscUM`) 원리의 ACTIVE_CORE 확장 — 결과 파동 켤레 역전파로 원인 발원지 자가 초점 역추적!

        물리 원리:
          - 정방향 탐색(`원인 → 결과`)과 반대로, 관측된 결과 상태(`target_effect`)에서
            **시간 반사 켤레 파동(`conj(ψ_target)`)** 을 `P-Frame` 인과/연결 사슬과 `I-Frame` 파동장에 역발사하여
            최초 원인 발원지(`root_cause`)와 역추적 경로(`reversed_chain`)를 복원한다 (`0-BP`, `D139` 무변이!).
        """
        active_facts, dest_map, _ = self._replay_pframe()
        target_s = str(target_effect or "").strip()
        if not target_s:
            return {"found": False, "target_effect": target_s, "root_cause": None, "reversed_chain": [], "focus_energy": 0.0}

        # 방향성 보존 역방향 인접표 구축: (결과/목적지 -> 원인/출발 개체, unlink/cancel 존중!)
        directed_links: Dict[Tuple[str, str], Set[str]] = {}
        for ev in self.event_log:
            if ev.source_side != "external" or ev.scope != scope:
                continue
            if ev.op == "link" and ev.ent_a and ev.ent_b_or_loc:
                directed_links.setdefault((ev.relation, ev.ent_b_or_loc), set()).add(ev.ent_a)
            elif ev.op == "unlink" and ev.ent_a and ev.ent_b_or_loc:
                directed_links.get((ev.relation, ev.ent_b_or_loc), set()).discard(ev.ent_a)

        rev_adj: Dict[str, List[Tuple[str, str]]] = {}
        for (rel, dst), srcs in directed_links.items():
            for src in sorted(srcs):
                rev_adj.setdefault(dst, []).append((src, f"link:{rel}"))
        for (sc, rel, ent), dst in dest_map.items():
            if sc == scope and dst:
                rev_adj.setdefault(dst, []).append((ent, f"dest:{rel}"))
        for (sc, rel, ent), vals in active_facts.items():
            if sc != scope or sc.startswith("SELF_SIM::"):
                continue
            for v in vals:
                rev_adj.setdefault(v, []).append((ent, f"fact:{rel}"))

        # 결과 노드에서 시간 반사(켤레 파동 위상 정렬) 역전파 자가초점 추적
        visited: Set[str] = {target_s}
        chain: List[Dict[str, Any]] = [{"hop": 0, "node": target_s, "edge": "TARGET_BOUNDARY"}]
        cur = target_s
        focus_energy = 1.0
        for hop in range(1, max(1, int(max_hops)) + 1):
            preds = rev_adj.get(cur) or []
            if not preds:
                break
            # 복소 켤레 파동 위상 공명 정렬로 가장 뚜렷한 직전 원인(자가 초점) 선정
            cur_wave = self._k_ent(cur)
            best_pred = None
            best_edge = ""
            best_score = -1.0
            for cand_node, edge_lbl in preds:
                if cand_node in visited:
                    continue
                cand_wave = self._k_ent(cand_node)
                # 시간 반사 위상 켤레 교차 상관(`|⟨conj(ψ_cur), ψ_cand⟩| + 관계 가중치`)
                coh = float(abs(np.vdot(np.conj(cur_wave), cand_wave)))
                rel_bonus = 0.50 if edge_lbl.endswith(f":{relation}") else 0.25
                sc_val = coh + rel_bonus
                if sc_val > best_score:
                    best_score = sc_val
                    best_pred = cand_node
                    best_edge = edge_lbl
            if best_pred is None:
                break
            visited.add(best_pred)
            focus_energy *= 0.92
            chain.append({"hop": hop, "node": best_pred, "edge": best_edge, "focus_energy": round(focus_energy, 4)})
            cur = best_pred

        return {
            "found": len(chain) > 1,
            "scope": scope,
            "target_effect": target_s,
            "root_cause": cur if len(chain) > 1 else None,
            "hops_back": len(chain) - 1,
            "reversed_chain": chain,
            "focus_energy": round(focus_energy, 4),
        }

    def _rebuild_aux_indices_from_events(self) -> None:
        self._linked_keys.clear()
        for ev in self.event_log:
            if ev.source_side != "external":
                continue
            self.known_scopes.add(ev.scope)
            self.known_relations.add(ev.relation)
            if ev.ent_a:
                self.known_entities.add(ev.ent_a)
            if ev.op in ("link", "dest"):
                self._linked_keys.add((ev.scope, ev.relation, ev.ent_a))
                if ev.op == "link" and ev.ent_b_or_loc:
                    self.known_entities.add(ev.ent_b_or_loc)
                    self._linked_keys.add((ev.scope, ev.relation, ev.ent_b_or_loc))

    def _any_bucket_pilot_corrupted(self, min_pilot_snr: float = 0.12) -> bool:
        """Self 불변 파일럿 SNR이 심각하게 붕괴된 버킷이 있는지 자가 진단한다."""
        for bid in range(len(self.bank._buckets)):
            if self.bank._bucket_pilot_snr(bid) < min_pilot_snr:
                return True
        return False

    def rebuild_layer1_from_events(self, events: Sequence[HelixEventRecord]) -> None:
        """Layer 2(P-Frame)로부터 Layer 1(I-Frame) 전체를 결정론적 완전 재구축 (자가 치유 & v7.0 이식 공용!)."""
        self.bank = AcousticWaveEpisodicBank(
            wave_dim=self.wave_dim,
            n_active_buckets=self.n_active_buckets,
            snr_freeze_thresh=self.snr_freeze_thresh,
            seed=self.seed,
        )
        self.sonar = AcousticBatSonarRadar(
            self.bank,
            scr_missing_thresh=self.scr_missing_thresh,
            top1_min_echo=self.top1_min_echo,
            conflict_ratio_thresh=self.conflict_ratio_thresh,
        )
        self.time_bank = TemporalPhaseWaveletBank(wave_dim=self.wave_dim, seed=self.seed)
        self._scope_cache.clear()
        self._rel_cache.clear()
        self._ent_cache.clear()
        self.event_log = []
        self._linked_keys.clear()
        self.tick = 0
        self.self_isolated_events = 0

        for ev in events:
            self._apply_event(ev, record_in_log=True)

    def save_memory(self, path: Union[str, Path]) -> Dict[str, Any]:
        """현재 장기기억(Layer 1 + Layer 2 + SHA-256)을 `.helixmem` 파일로 영구 저장."""
        return HelixMemoryFile.save(self, path)

    @classmethod
    def load_memory(
        cls,
        path: Union[str, Path],
        verify_integrity: bool = True,
        allow_layer1_heal: bool = True,
    ) -> Tuple["HelixUnifiedAgent", Dict[str, Any]]:
        """`.helixmem` 파일에서 콜드-스타트 복원 (Layer 1 손상 시 Layer 2 자동 치유)."""
        return HelixMemoryFile.restore_into_agent(
            cls,
            path,
            verify_integrity=verify_integrity,
            allow_layer1_heal=allow_layer1_heal,
        )

    @classmethod
    def reproject_memory_file(
        cls,
        path: Union[str, Path],
        new_wave_dim: int,
        new_seed: int,
        n_active_buckets: int = 16,
    ) -> Tuple["HelixUnifiedAgent", Dict[str, Any]]:
        """`helix-mem-6.0` 파일을 미래 차원/시드 엔진(`v7.0+`)으로 100% 무손실 재투영."""
        return HelixMemoryFile.reproject_to_new_carrier(
            cls,
            path,
            new_wave_dim=new_wave_dim,
            new_seed=new_seed,
            n_active_buckets=n_active_buckets,
        )
