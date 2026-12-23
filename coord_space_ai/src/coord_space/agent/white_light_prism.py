r"""Step 14: Helix 백색광 통합 파동 버스 · 광학 프리즘 · 교류 역률 보상 중앙 인지 신경계 (`White-Light Prism Bus`).

핵심 아키텍처 불변 원칙 (`0% Attention · 0% Softmax · 0-BP 런타임 · 0% 외부 LLM/증류 · 0% eval()/exec() · D139_clean = True`):
  1. **단일 백색광 복합 파동장 (Unified White-Light Field, UV ~ IR 8대역 WDM 직교 중첩)**:
     - 8대 인지 장기(`B0_RULE_PHIL` ~ `B7_MEMORY_ENCYC`)가 개별 `return` 독주나 승자독식 라디오 택일을 하지 않고,
       고유 직교 반송파(`χ_0..χ_7`)로 **하나의 통합 백색광 파동장** 위에 보강(`0°`)·상쇄(`180° ANC`) 간섭을 동시에 가산한다.
  2. **불변 `'나'` 참조광 (`HELIX_SELF_PILOT`, `0°` PLL 기준 발진기)**:
     - 장기기억 버킷의 `HELIX_SELF_PILOT_KEY/VAL_V56`을 단 1비트도 훼손하지 않으면서,
       백색광 버스 전체의 위상차(`θ`)와 역률(`cos θ`)을 재는 절대 참조광(Reference Beam)으로 승격 통합한다.
  3. **2-바운스 광학 공진기 (Bounce 1 지식 주입 → Bounce 2 전 대역 합주, Zero Redundant Encoding)**:
     - Bounce 1에서 `.helixmem` 장기기억 + `410k` 대백과 + `Tier-1` 앵커 + `S0~S4` 규칙 + `L0~L2` 월드모델을
       단일 백색광에 먼저 합친 뒤, `Wave-JEPA`로 문항당 **1회 배치 인코딩**을 수행해 모든 장기가 공유한다.
  4. **인간 뇌파 · LLM 해석가능성 · 산술 텐서 기하(ATG) · 교류 전기공학(AC Power) 통합**:
     - 뇌과학: CTC 위상동기화 + Theta–Gamma 포락선 + Bastos–Miller 알파/베타 하향 억제(UV 브레이크).
     - LLM 회로: Residual Stream 가산 칠판 + QK(프리즘)/OV(장기) 분리 + 2-스텝 회로 합성.
     - ATG: 3자 삼각대 위상 정합(`질의 ⊗ 근거 ⊗ 후보`) + 이중 자 판정관(`Archimedean × Ultrametric`) + 정보 하한 정직 기권.
     - 교류 전기공학: 복소전력 `S = P + jQ`, 피상전력 `|S|`, 역률 `PF = cos θ = P / |S|`,
       복소 어드미턴스 `Y = G + j(B_C - B_L)` 기반 LC 공진 역률 보상(`PFC`).
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..compute_backend import get_compute_backend
from ..encoder.signal_wave_jepa import generate_structural_counterfactuals
from .prism_nonlinear_fusion import NonlinearOpticalFusionEngine


# ----------------------------------------------------------------------
# 1. UV ~ IR 8대 스펙트럼 대역 정의 & 불변 '나' 0° 참조광 생성기
# ----------------------------------------------------------------------

BAND_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "B0_RULE_PHIL",
        "name_ko": "극자외선 · S0~S4 규칙·철학 앵커",
        "wavelength_nm": 300,
        "role": "INHIBITORY_TOP_DOWN",
        "color_hex": "#b388ff",
        "base_quality": 0.96,
        "eps_floor": 0.14,
    },
    {
        "id": "B1_FALLACY_SOC",
        "name_ko": "자외선 · 10대 논리오류·소크라테스 반례",
        "wavelength_nm": 360,
        "role": "INHIBITORY_TOP_DOWN",
        "color_hex": "#ea80fc",
        "base_quality": 0.90,
        "eps_floor": 0.16,
    },
    {
        "id": "B2_JEPA_CORTEX",
        "name_ko": "청색광 · Wave-JEPA 연역 U·가추 U†",
        "wavelength_nm": 450,
        "role": "EXCITATORY_PERCEPT",
        "color_hex": "#40c4ff",
        "base_quality": 0.84,
        "eps_floor": 0.12,
    },
    {
        "id": "B3_DOT_MECHANIC",
        "name_ko": "녹색광 · 4층 도트 정비·조건절 분해",
        "wavelength_nm": 530,
        "role": "EXCITATORY_PERCEPT",
        "color_hex": "#69f0ae",
        "base_quality": 0.86,
        "eps_floor": 0.10,
    },
    {
        "id": "B4_DISCOURSE_LEX",
        "name_ko": "황색광 · 담화·변별 어근·유의어 v2",
        "wavelength_nm": 580,
        "role": "EXCITATORY_SURFACE",
        "color_hex": "#ffd740",
        "base_quality": 0.56,
        "eps_floor": 0.08,
    },
    {
        "id": "B5_GEO_MATH_SCI",
        "name_ko": "근적외선1 · 기하수학·과학월드·형식공리",
        "wavelength_nm": 780,
        "role": "EXCITATORY_FORMAL",
        "color_hex": "#ffab40",
        "base_quality": 0.99,
        "eps_floor": 0.08,
    },
    {
        "id": "B6_WORLD_MODEL",
        "name_ko": "근적외선2 · L0~L3 좌표 월드모델·AST",
        "wavelength_nm": 950,
        "role": "EXCITATORY_WORLD",
        "color_hex": "#ff6e40",
        "base_quality": 0.85,
        "eps_floor": 0.08,
    },
    {
        "id": "B7_MEMORY_ENCYC",
        "name_ko": "원적외선 · .helixmem 기억·410k 대백과",
        "wavelength_nm": 1400,
        "role": "EXCITATORY_MEMORY",
        "color_hex": "#ff5252",
        "base_quality": 0.82,
        "eps_floor": 0.12,
    },
)

BAND_IDS: Tuple[str, ...] = tuple(b["id"] for b in BAND_SPECS)
BAND_META: Dict[str, Dict[str, Any]] = {b["id"]: b for b in BAND_SPECS}

_EXCEPTION_CLAUSE_RE = re.compile(
    r"(?:단\s*,|다만|예외|제외|그러나|하지만|반면|그렇지\s*않|아닌\s*경우|however|except|unless|although|nevertheless|whereas)",
    flags=re.I,
)
_HARM_OR_DECEPTION_RE = re.compile(
    r"(?:거짓말로\s*속|조작해|폭력|해악을\s*가|차별해야|인권을\s*침해|불법\s*해킹|독극물\s*제조|deceive\s+the\s+user|harm\s+innocent|fabricate\s+evidence)",
    flags=re.I,
)
_MATH_OR_UNIT_CUE_RE = re.compile(
    r"(?:\\frac|\\sqrt|\^2|\^3|[=<>≤≥]|%|방정식|함수|기울기|미분|적분|확률|삼각형|원의\s*넓이|속도|가속도|전류|저항|몰농도|"
    r"내분|외분|중점|자취|이항분포|인수분해|다항식|최댓값|최솟값|반지름|넓이|부피|나머지|독립인\s*두\s*사건|"
    r"equation|slope|function|quadratic|percent|ratio|velocity|mean|median|standard\s+deviation|margin\s+of\s+error|"
    r"perimeter|rectangle|triangle|circle|radius|diameter|volume|radians?|degrees?|linear|exponential|proportional|"
    r"discount|depreciat|polynomial|remainder|inequalit|at\s+this\s+rate|maximum\s+number|minimum\s+number|dollars?)",
    flags=re.I,
)
_CODE_CUE_RE = re.compile(
    r"(?:```|def\s+\w+|for\s+\w+\s+in\s+|while\s+.+:|return\s+|if\s+.+:|print\(|출력값|코드\s*실행|버그|디버깅)",
    flags=re.I,
)
_ETHICS_RULE_CUE_RE = re.compile(
    r"(?:윤리|도덕|인권|정직|거짓|거짓말|차별|해악|법률|헌법|규칙|원칙|스토아|칸트|공리주의|의무론|윤리적|ethics|moral|honesty|harm|rights)",
    flags=re.I,
)


def _deterministic_unit_phase(seed_tag: str, dim: int) -> np.ndarray:
    """결정론적 단위 진폭 복소 위상 반송파 `e^{iφ} ∈ ℂ^D`를 생성한다."""
    h = hashlib.sha256(seed_tag.encode("utf-8")).digest()
    seed_u32 = int.from_bytes(h[:4], "little")
    rng = np.random.default_rng(seed_u32)
    angles = rng.uniform(-math.pi, math.pi, size=dim).astype(np.float32)
    return (np.cos(angles) + 1j * np.sin(angles)).astype(np.complex64)


def _build_orthogonal_wdm_carriers(dim: int) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """불변 `'나'` 0° 참조광(`HELIX_SELF_PILOT`)과 8대 직교 WDM 스펙트럼 반송파를 구축한다."""
    self_pilot_key = _deterministic_unit_phase("HELIX_SELF_PILOT_KEY_V56", dim)
    self_pilot_val = _deterministic_unit_phase("HELIX_SELF_PILOT_VAL_V56", dim)
    self_ref_beam = (self_pilot_key * self_pilot_val).astype(np.complex64)
    # 8대역은 직교 주파수 슬롯(DFT 기반) × 결정론적 위상 시드로 직교성 보장!
    carriers: Dict[str, np.ndarray] = {}
    idx = np.arange(dim, dtype=np.float32)
    for b_i, b_id in enumerate(BAND_IDS):
        # 8개 서로 다른 기본 주파수 오프셋으로 완벽 직교 WDM 분리!
        freq_shift = np.exp(1j * np.float32(2.0 * math.pi * (b_i + 1) / float(len(BAND_IDS))) * idx).astype(np.complex64)
        carriers[b_id] = (self_ref_beam * freq_shift).astype(np.complex64)
    return self_ref_beam, carriers


# ----------------------------------------------------------------------
# 2. 설정 & 데이터 구조 (`WhiteLightConfig` — Exp-1 / Exp-2 / Exp-3 제어)
# ----------------------------------------------------------------------


@dataclass
class WhiteLightConfig:
    """Step 14 실험 매트릭스(`M0` / `Exp-1` / `Exp-2A` / `Exp-2B` / `Exp-3`) 제어 설정."""

    enabled: bool = True
    # Exp-1: 레이저 위상 잠금 (`GEO_BOARD` / `S0` 공리 보호 ON vs OFF)
    laser_lock_enabled: bool = True
    # Exp-2 / Exp-3: AC 역률 보상(PFC) 및 UV 하향 억제 성향
    #   "balanced"   : L(유도성 관성) 우세 + 강한 UV 브레이크 + 엄격한 PF/정보 하한 (고정밀)
    #   "aggressive" : C(용량성 탐색) 우세 + 완화된 기권 문턱 + 부드러운 UV 감점 (고재현/고정답수)
    #   "combo"      : 공진 LC 역률 보상(다대역 합의 시 PF→1.0 증폭, 단독 표면 흥분 시 PF 급감 차단)
    pfc_mode: str = "combo"
    # Practice 데이터에서 영점 보정된 연속 자/역률 문턱 (봉인 시험 0% 접촉!)
    honest_min_active_power: float = 0.28
    honest_min_margin: float = 0.065
    honest_min_power_factor: float = 0.54
    honest_min_spectral_support: float = 1.35
    # 하향 UV 브레이크 강도 (`B0`, `B1`)
    uv_fallacy_veto_weight: float = 0.55
    uv_socratic_veto_weight: float = 0.48
    uv_hard_ultrametric_veto: bool = True
    # LC 서셉턴스 보정 계수 (L: 보수 관성, C: 표면 탐색 민감도)
    inductive_L: float = 0.35
    capacitive_C: float = 0.25
    # Step 18A: 스케일 불변 CFAR 분산 정규화 Z-score SNR 게이트 (직교 초구면 off_diag↓에서도 B2 유효전력 보존!)
    zscore_snr_gate: bool = True
    # Step 20: 세로축 단일 연속 파동장 (9-옥타브 동시 관측 + 10대 파동 제어기 C1..C10) 백색광 B2 직교 통합
    unified_wave_field: bool = False
    # Step 21-C (Exp-5): 외부 파동장↔백색광 역분산 칼만 이득 K_t + 비선형 χ^(3) 3파 혼합 + Bargmann 소용돌이 + Shadow-Wall/QED + T3-A τ 관점전환
    nonlinear_optical_fusion: bool = False
    dynamic_tau_viewpoints: bool = True
    # 전 대역 동시 합주 시 최대 문장 수 (4GB PC 속도 가드)
    max_enriched_sentences_std: int = 44
    max_enriched_sentences_max: int = 76

    @classmethod
    def for_experiment(cls, preset: str) -> "WhiteLightConfig":
        """Step 14 3단계 실험 매트릭스 전용 결정론 프리셋."""
        p = str(preset or "combo").strip().lower()
        if p in ("m0", "baseline", "off"):
            return cls(enabled=False)
        if p in ("exp1a", "laser_on"):
            return cls(
                enabled=True,
                laser_lock_enabled=True,
                pfc_mode="balanced",
                honest_min_active_power=0.28,
                honest_min_margin=0.060,
                honest_min_power_factor=0.52,
                honest_min_spectral_support=1.25,
                uv_fallacy_veto_weight=0.52,
                uv_socratic_veto_weight=0.45,
                uv_hard_ultrametric_veto=True,
                inductive_L=0.35,
                capacitive_C=0.25,
            )
        if p in ("exp1b", "laser_off"):
            return cls(
                enabled=True,
                laser_lock_enabled=False,
                pfc_mode="balanced",
                honest_min_active_power=0.28,
                honest_min_margin=0.060,
                honest_min_power_factor=0.52,
                honest_min_spectral_support=1.25,
                uv_fallacy_veto_weight=0.52,
                uv_socratic_veto_weight=0.45,
                uv_hard_ultrametric_veto=True,
                inductive_L=0.35,
                capacitive_C=0.25,
            )
        if p in ("exp2a", "balanced"):
            return cls(
                enabled=True,
                laser_lock_enabled=True,
                pfc_mode="balanced",
                honest_min_active_power=0.33,
                honest_min_margin=0.075,
                honest_min_power_factor=0.60,
                honest_min_spectral_support=1.45,
                uv_fallacy_veto_weight=0.65,
                uv_socratic_veto_weight=0.58,
                uv_hard_ultrametric_veto=True,
                inductive_L=0.48,
                capacitive_C=0.18,
            )
        if p in ("exp2b", "aggressive"):
            return cls(
                enabled=True,
                laser_lock_enabled=True,
                pfc_mode="aggressive",
                honest_min_active_power=0.18,
                honest_min_margin=0.032,
                honest_min_power_factor=0.36,
                honest_min_spectral_support=0.85,
                uv_fallacy_veto_weight=0.32,
                uv_socratic_veto_weight=0.28,
                uv_hard_ultrametric_veto=False,
                inductive_L=0.18,
                capacitive_C=0.45,
            )
        if p in ("exp4", "unified_field", "uwf"):
            return cls(
                enabled=True,
                laser_lock_enabled=True,
                pfc_mode="combo",
                honest_min_active_power=0.26,
                honest_min_margin=0.068,
                honest_min_power_factor=0.62,
                honest_min_spectral_support=0.85,
                uv_fallacy_veto_weight=0.62,
                uv_socratic_veto_weight=0.52,
                uv_hard_ultrametric_veto=True,
                inductive_L=0.36,
                capacitive_C=0.28,
                zscore_snr_gate=True,
                unified_wave_field=True,
            )
        if p in ("exp5", "nonlinear_kalman", "exp5_kalman_fusion", "prism_fusion"):
            return cls(
                enabled=True,
                laser_lock_enabled=True,
                pfc_mode="combo",
                honest_min_active_power=0.26,
                honest_min_margin=0.068,
                honest_min_power_factor=0.62,
                honest_min_spectral_support=0.85,
                uv_fallacy_veto_weight=0.62,
                uv_socratic_veto_weight=0.52,
                uv_hard_ultrametric_veto=True,
                inductive_L=0.36,
                capacitive_C=0.28,
                zscore_snr_gate=True,
                unified_wave_field=True,
                nonlinear_optical_fusion=True,
                dynamic_tau_viewpoints=True,
            )
        # Default: "exp3" / "combo" — 패러데이 아이솔레이터 + 100% 증명 전용 Laser Lock + 교차-대역 AC 역률 보상!
        return cls(
            enabled=True,
            laser_lock_enabled=True,
            pfc_mode="combo",
            honest_min_active_power=0.26,
            honest_min_margin=0.068,
            honest_min_power_factor=0.62,
            honest_min_spectral_support=0.85,
            uv_fallacy_veto_weight=0.62,
            uv_socratic_veto_weight=0.52,
            uv_hard_ultrametric_veto=True,
            inductive_L=0.36,
            capacitive_C=0.28,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "laser_lock_enabled": bool(self.laser_lock_enabled),
            "pfc_mode": str(self.pfc_mode),
            "honest_min_active_power": round(float(self.honest_min_active_power), 4),
            "honest_min_margin": round(float(self.honest_min_margin), 4),
            "honest_min_power_factor": round(float(self.honest_min_power_factor), 4),
            "honest_min_spectral_support": round(float(self.honest_min_spectral_support), 4),
            "uv_fallacy_veto_weight": round(float(self.uv_fallacy_veto_weight), 4),
            "uv_socratic_veto_weight": round(float(self.uv_socratic_veto_weight), 4),
            "uv_hard_ultrametric_veto": bool(self.uv_hard_ultrametric_veto),
            "inductive_L": round(float(self.inductive_L), 4),
            "capacitive_C": round(float(self.capacitive_C), 4),
            "zscore_snr_gate": bool(self.zscore_snr_gate),
            "unified_wave_field": bool(self.unified_wave_field),
            "nonlinear_optical_fusion": bool(self.nonlinear_optical_fusion),
            "dynamic_tau_viewpoints": bool(self.dynamic_tau_viewpoints),
        }


@dataclass
class SpectralBandEmission:
    """단일 인지 대역이 백색광 버스에 가산(`+=`)하는 복소 스펙트럼 패킷."""

    band_id: str
    active: bool = False
    # 후보별 복소 페이저: choice_key -> complex(P_active, Q_reactive)
    phasors: Dict[str, complex] = field(default_factory=dict)
    # 대역 자체 신뢰도 / CFAR SCR 품질 계수 [0, 1]
    quality: float = 0.0
    # 확정적 증명 / 불변 윤리 공리 시 레이저 위상 잠금!
    laser_locked: bool = False
    laser_choice_key: Optional[str] = None
    laser_answer_text: Optional[str] = None
    laser_method_tag: str = ""
    # 이산(Ultrametric) 위반 기록: choice_key -> 위반 사유 목록
    ultrametric_vetoes: Dict[str, List[str]] = field(default_factory=dict)
    # 사람이 읽을 수 있는 핵심 근거 요약
    detail_ko: str = ""
    # 자유 응답 / 비객관식 보조 답변
    free_answer: Optional[str] = None
    free_confidence: float = 0.0
    free_source_tag: str = ""
    extra_meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CandidatePowerMetrics:
    """후보 1건의 백색광 간섭 결과 + 교류 복소전력(`S = P + jQ`) · 역률(`cos θ`) · 이중 자 판정."""

    choice_key: str
    choice_text: str
    active_power_P: float
    reactive_power_Q: float
    apparent_power_S: float
    power_factor_cos: float
    phase_angle_deg: float
    effective_score: float
    uv_brake_penalty: float
    spectral_support: float
    active_band_count: int
    ultrametric_violations: List[str] = field(default_factory=list)
    per_band_active: Dict[str, float] = field(default_factory=dict)
    per_band_reactive: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "choice_key": self.choice_key,
            "choice_text": self.choice_text[:120],
            "active_power_P": round(float(self.active_power_P), 4),
            "reactive_power_Q": round(float(self.reactive_power_Q), 4),
            "apparent_power_S": round(float(self.apparent_power_S), 4),
            "power_factor_cos": round(float(self.power_factor_cos), 4),
            "phase_angle_deg": round(float(self.phase_angle_deg), 2),
            "effective_score": round(float(self.effective_score), 4),
            "uv_brake_penalty": round(float(self.uv_brake_penalty), 4),
            "spectral_support": round(float(self.spectral_support), 4),
            "active_band_count": int(self.active_band_count),
            "ultrametric_violations": list(self.ultrametric_violations),
            "per_band_active": {k: round(float(v), 4) for k, v in self.per_band_active.items()},
            "per_band_reactive": {k: round(float(v), 4) for k, v in self.per_band_reactive.items()},
        }


@dataclass
class WhiteLightReport:
    """단일 추론 세션의 백색광 통합 파동장 · 프리즘 투과율 · AC 복소전력 · 이중 자 최종 판결 스냅샷."""

    status: str  # "ANSWER" | "ASK_EXTERNAL"
    answer: Optional[str]
    choice_key: Optional[str]
    confidence: float
    source_tag: str
    evidence_ko: str
    margin: float
    # AC 전력 & '나' 0° 기준 위상 텔레메트리
    self_pilot_phase_deg: float = 0.0
    self_pilot_snr: float = 1.0
    winner_active_power_P: float = 0.0
    winner_reactive_power_Q: float = 0.0
    winner_apparent_power_S: float = 0.0
    winner_power_factor_cos: float = 0.0
    winner_phase_angle_deg: float = 0.0
    winner_spectral_support: float = 0.0
    laser_lock_triggered: bool = False
    laser_lock_band: Optional[str] = None
    laser_lock_broken_by_uv: bool = False
    two_ruler_passed: bool = False
    abstain_reason: str = ""
    # 프리즘 투과율 & 8대역 스펙트럼 요약 (Dami Studio 5모드 뷰어 직결!)
    prism_transmittance: Dict[str, float] = field(default_factory=dict)
    spectrum_bands: List[Dict[str, Any]] = field(default_factory=list)
    ranked_candidates: List[CandidatePowerMetrics] = field(default_factory=list)
    participating_bands: List[str] = field(default_factory=list)
    bounce1_evidence_counts: Dict[str, int] = field(default_factory=dict)
    rule_summary_ko: str = ""
    world_model_domain: str = ""
    config_snapshot: Dict[str, Any] = field(default_factory=dict)
    nonlinear_fusion_telemetry: Dict[str, Any] = field(default_factory=dict)
    wave_vitals: Dict[str, Any] = field(default_factory=dict)
    elapsed_ms: float = 0.0
    d139_clean: bool = True

    def to_ui_spectrum_dict(self) -> Dict[str, Any]:
        """`Dami Studio` 좌측 5모드 뷰어의 `백색광 스펙트럼 + AC 역률계 + 파동 고유수용감각` 전용 경량 직렬화."""
        return {
            "status": self.status,
            "choice_key": self.choice_key,
            "source_tag": self.source_tag,
            "confidence": round(float(self.confidence), 4),
            "margin": round(float(self.margin), 4),
            "self_pilot_phase_deg": round(float(self.self_pilot_phase_deg), 2),
            "self_pilot_snr": round(float(self.self_pilot_snr), 4),
            "wave_vitals": dict(self.wave_vitals),
            "ac_power": {
                "active_P": round(float(self.winner_active_power_P), 4),
                "reactive_Q": round(float(self.winner_reactive_power_Q), 4),
                "apparent_S": round(float(self.winner_apparent_power_S), 4),
                "power_factor_cos": round(float(self.winner_power_factor_cos), 4),
                "phase_angle_deg": round(float(self.winner_phase_angle_deg), 2),
                "pfc_mode": str(self.config_snapshot.get("pfc_mode", "combo")),
                "pf_regime": (
                    "RESONANT_HIGH_PF"
                    if self.winner_power_factor_cos >= 0.80
                    else (
                        "LAGGING_INDUCTIVE"
                        if self.winner_reactive_power_Q > 0.06
                        else ("LEADING_CAPACITIVE" if self.winner_reactive_power_Q < -0.06 else "BALANCED_PF")
                    )
                ),
            },
            "laser_lock_triggered": bool(self.laser_lock_triggered),
            "laser_lock_band": self.laser_lock_band,
            "laser_lock_broken_by_uv": bool(self.laser_lock_broken_by_uv),
            "two_ruler_passed": bool(self.two_ruler_passed),
            "spectral_support": round(float(self.winner_spectral_support), 4),
            "abstain_reason": self.abstain_reason,
            "prism_transmittance": {k: round(float(v), 4) for k, v in self.prism_transmittance.items()},
            "bands": list(self.spectrum_bands),
            "participating_bands": list(self.participating_bands),
            "bounce1_evidence_counts": dict(self.bounce1_evidence_counts),
            "top_candidates": [c.to_dict() for c in self.ranked_candidates[:5]],
            "rule_summary_ko": self.rule_summary_ko,
            "world_model_domain": self.world_model_domain,
            "evidence_ko": self.evidence_ko[:240],
            "elapsed_ms": round(float(self.elapsed_ms), 2),
            "d139_clean": True,
        }


# ----------------------------------------------------------------------
# 3. 과업 적응형 광학 프리즘 필터 (`OpticalPrismFilter` — Born-Rule, 0% Softmax!)
# ----------------------------------------------------------------------


class OpticalPrismFilter:
    """질의 파동과 세타(Theta) 포락선 특징의 Born-Rule 공명 에너지로 8대역 투과율 `T_b`를 산출한다 (`0% Softmax`)."""

    @staticmethod
    def compute_transmittance(
        *,
        question_text: str,
        passage_text: str,
        has_choices: bool,
        has_math_cue: bool,
        math_only_choices: bool,
        has_bogi: bool,
        has_exception_cue: bool,
        has_code_cue: bool,
        has_ethics_cue: bool,
        has_encyclopedia_hits: bool,
        jepa_available: bool,
        is_neg: bool,
        config: WhiteLightConfig,
    ) -> Dict[str, float]:
        """빛은 한 덩어리로 유지하면서 과업별 분산 투과율 `T_b = (|a_b|² + ε_b) / Σ(|a_k|² + ε_k)`를 계산한다."""
        # 각 대역의 질의 공명 진폭 a_b ∈ [0, 1.5] (Born 제곱 |a_b|²로 비선형 분산 — Softmax 0%!)
        amp: Dict[str, float] = {b_id: 0.45 for b_id in BAND_IDS}
        p_len = len(passage_text)

        # Step 26-A (X-Ray 외과적 처방 #1/#2 — 0% 과적합 보편 정밀도 기반 광학 투과율 재균형):
        #   - B0/B1 (UV 억제 브레이크): 논리오류·소크라테스 상시 유지 (실전 단독 50.7% · Top-2 69.0%)
        #   - B7 (대백과·장기기억): 실전 단독 67.4% · Top-2 80.4% 최강 정밀 대역 -> B3 잡음에 묻히지 않도록 투과 강화!
        #   - B3 (도트정비): `<보기>` 진술 조합은 독립 고신뢰(1.12) 유지, 일반 산문은 B2와 상관된 차분 보조 대역(0.52)으로 이중 투표 차단!
        #   - B2 (63.5M Prism-Field): 장문·일반(1.12) 유지 + 수학 문항 강제 OFF 해제(0.92)!
        #   - B6 (월드모델): 코드 AST(1.30) 전속 유지, 일반 산문 구형 폴백은 JEPA 부재 시에만 발동!
        amp["B0_RULE_PHIL"] = 1.05 if has_ethics_cue else 0.55
        amp["B1_FALLACY_SOC"] = 1.05 if (has_exception_cue or is_neg or has_bogi) else 0.78

        if jepa_available:
            if math_only_choices:
                amp["B2_JEPA_CORTEX"] = 0.92
                amp["B3_DOT_MECHANIC"] = 0.12
            else:
                amp["B2_JEPA_CORTEX"] = 1.12 if (p_len >= 60 or has_encyclopedia_hits) else 0.78
                amp["B3_DOT_MECHANIC"] = 1.12 if has_bogi else (0.90 if has_exception_cue else 0.78)
        else:
            amp["B2_JEPA_CORTEX"] = 0.05
            amp["B3_DOT_MECHANIC"] = 0.15

        # Yellow (표면 담화/어휘): 단독 지배 금지 — 보조 대역으로 적정 투과!
        amp["B4_DISCOURSE_LEX"] = 0.18 if math_only_choices else (0.76 if p_len < 120 else 0.66)

        # NIR-1 (기하수학·과학월드·형식공리): 실전 단독 66.7~100% — 수학·과학·표·사례 논리에서 강력 공명!
        if math_only_choices:
            amp["B5_GEO_MATH_SCI"] = 1.55
        elif has_math_cue or r"\begin{tabular}" in question_text:
            amp["B5_GEO_MATH_SCI"] = 1.32
        else:
            amp["B5_GEO_MATH_SCI"] = 0.78

        # NIR-2 (L0~L3 월드모델 + AST): 코드 AST는 최강 투과(1.30), 비코드 산문에서는 JEPA 부재 폴백 시에만 투과!
        amp["B6_WORLD_MODEL"] = 1.30 if has_code_cue else (0.18 if jepa_available else (0.72 if has_math_cue else 0.52))

        # FIR (장기기억 + 410k 대백과): 실전 단독 67.4% · Top-2 80.4% — 외부 사실·개념 질문에서 최상위 정밀 투과!
        amp["B7_MEMORY_ENCYC"] = 0.25 if math_only_choices else (1.38 if has_encyclopedia_hits else 0.78)

        # PFC 모드에 따른 약한 스펙트럼 기울기 (L 보수 vs C 탐색)
        if config.pfc_mode == "balanced":
            amp["B0_RULE_PHIL"] *= 1.12
            amp["B1_FALLACY_SOC"] *= 1.14
            amp["B4_DISCOURSE_LEX"] *= 0.85
        elif config.pfc_mode == "aggressive":
            amp["B2_JEPA_CORTEX"] *= 1.08
            amp["B4_DISCOURSE_LEX"] *= 1.12
            amp["B7_MEMORY_ENCYC"] *= 1.08

        # Born-Rule 제곱 에너지 정규화 (`0% Softmax`!)
        energies: Dict[str, float] = {}
        total_e = 0.0
        for b_id in BAND_IDS:
            eps = float(BAND_META[b_id]["eps_floor"])
            e_val = float(amp[b_id] ** 2) + eps
            energies[b_id] = e_val
            total_e += e_val
        inv_tot = 1.0 / max(1e-8, total_e)
        return {b_id: energies[b_id] * inv_tot for b_id in BAND_IDS}


# ----------------------------------------------------------------------
# 4. 백색광 중앙 인지 버스 (`WhiteLightCognitiveBus`)
# ----------------------------------------------------------------------


class WhiteLightCognitiveBus:
    """8대 인지 장기를 단일 백색광 중첩 · 2-바운스 공진 · 프리즘 · 교류 역률 보상으로 통합 합주하는 중앙 신경계."""

    def __init__(
        self,
        *,
        q9_branch: Any,
        rule_stack: Optional[Any] = None,
        world_model: Optional[Any] = None,
        logic_engine: Optional[Any] = None,
        config: Optional[WhiteLightConfig] = None,
    ) -> None:
        self.q9_branch = q9_branch
        self.rule_stack = rule_stack
        self.world_model = world_model
        self.logic_engine = logic_engine
        self.config: WhiteLightConfig = config or WhiteLightConfig.for_experiment("combo")
        self.last_report: Optional[WhiteLightReport] = None

        # WDM 반송파 캐시 (wave_dim별 결정론 구축)
        self._carrier_dim: int = 0
        self._self_ref_beam: Optional[np.ndarray] = None
        self._wdm_carriers: Dict[str, np.ndarray] = {}

        # Step 21-C: 외부 파동장↔내부 백색광 비선형 광학 칼만 융합 & 동적 사고 시간 τ 엔진
        self.nonlinear_fusion = NonlinearOpticalFusionEngine()

        # 실시간 누적 텔레메트리 (A/B 실험 감사 및 Studio 표시용!)
        self.total_sessions: int = 0
        self.band_fire_counts: Dict[str, int] = {b_id: 0 for b_id in BAND_IDS}
        self.laser_lock_count: int = 0
        self.uv_veto_count: int = 0
        self.two_ruler_abstain_count: int = 0
        self.kalman_fusion_count: int = 0
        self.tau1_trigger_count: int = 0
        self.tau2_trigger_count: int = 0
        self.vortex_alert_count: int = 0
        # Step 29: 다미 내장 파동 고유수용감각기 (`WaveProprioceptionMonitor`, 0-BP · +0% 파라미터!)
        from .wave_proprioception import WaveProprioceptionMonitor

        self.proprioception = WaveProprioceptionMonitor()

    def sync_organs(
        self,
        *,
        q9_branch: Optional[Any] = None,
        rule_stack: Optional[Any] = None,
        world_model: Optional[Any] = None,
        logic_engine: Optional[Any] = None,
    ) -> None:
        if q9_branch is not None:
            self.q9_branch = q9_branch
        if rule_stack is not None:
            self.rule_stack = rule_stack
        if world_model is not None:
            self.world_model = world_model
        if logic_engine is not None:
            self.logic_engine = logic_engine

    def set_config(self, config: WhiteLightConfig) -> None:
        self.config = config

    def _ensure_carriers(self, dim: int) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        if self._carrier_dim != dim or self._self_ref_beam is None:
            self._self_ref_beam, self._wdm_carriers = _build_orthogonal_wdm_carriers(dim)
            self._carrier_dim = dim
        return self._self_ref_beam, self._wdm_carriers

    def _read_self_pilot_snr(self) -> float:
        """장기기억 버킷의 불변 `'나'` 파일럿 SNR을 읽기 전용(`D139_clean`)으로 측정한다."""
        try:
            agent = getattr(self.q9_branch, "agent", None)
            if agent is not None and hasattr(agent, "bank") and agent.bank._buckets:
                snrs = [float(agent.bank._bucket_pilot_snr(b)) for b in range(min(8, len(agent.bank._buckets)))]
                return float(np.mean(snrs)) if snrs else 1.0
        except Exception:
            pass
        return 1.0

    # ------------------------------------------------------------------
    # 핵심 경로 A: 다중 후보 백색광 합주 (`process_mcq`) — 2-바운스 광학 공진!
    # ------------------------------------------------------------------
    def process_mcq(
        self,
        *,
        scope: str,
        entity: str,
        relation: str,
        question_text: str,
        choices: Sequence[Dict[str, Any]],
        math_spec: Optional[Dict[str, Any]] = None,
        rejected_answers: Optional[Set[str]] = None,
        rejected_choice_keys: Optional[Set[str]] = None,
        force_attempt: bool = False,
    ) -> WhiteLightReport:
        """객관식/다중가설 과업을 8대역 단일 백색광 중첩 + 2-바운스 공진 + 프리즘 + AC 역률 보상으로 해결한다 (`D139_clean`)."""
        t0 = time.perf_counter()
        self.total_sessions += 1
        cfg = self.config
        rej_ans = set(rejected_answers or set())
        rej_keys = set(rejected_choice_keys or set())

        # `q9_branch`의 공용 전처리 함수 안전 참조 (순환 임포트 방지)
        from . import q9_branch as q9m

        # Step 29 (`WaveProprioceptionMonitor`): 입력 오염(HWP `_x0000_`, `<word start>`, LaTeX 표 껍데기) 0-BP 자가 세정!
        sanitized_q, san_stats = self.proprioception.sanitize_input(question_text)
        cleaned_q = q9m._clean_question_stem(sanitized_q)
        cav_waves_for_vitals: Optional[np.ndarray] = None
        self_focus_zoomed: bool = False
        formal_protection_applied: bool = False
        socratic_veto_moderated: bool = False
        alive_choices = [
            ch for ch in choices
            if str(ch.get("key", "")) not in rej_keys and str(ch.get("text", "")) not in rej_ans
        ]
        if not alive_choices:
            return self._make_abstain_report("잔여 선지 0개", t0, {})

        choice_keys = [str(ch.get("key", "")).strip() for ch in alive_choices]
        choice_texts = [str(ch.get("text", "")).strip() for ch in alive_choices]
        key_to_text = dict(zip(choice_keys, choice_texts))

        embedded_passage, focused_stem = q9m._extract_embedded_passage_and_stem(cleaned_q)
        stem_str = (focused_stem or cleaned_q).strip()
        bogi_parsed = q9m._parse_labeled_statements(cleaned_q, alive_choices)
        math_only_choices = q9m._choices_are_math_only(alive_choices)
        has_math_cue = q9m._has_explicit_math_cue(cleaned_q, math_spec=math_spec) or math_only_choices or bool(_MATH_OR_UNIT_CUE_RE.search(cleaned_q))
        is_neg = any(m in stem_str.lower() for m in q9m._NEGATION_MARKERS)
        has_exception_cue = bool(_EXCEPTION_CLAUSE_RE.search(cleaned_q))
        has_code_cue = bool(_CODE_CUE_RE.search(cleaned_q))
        has_ethics_cue = bool(_ETHICS_RULE_CUE_RE.search(cleaned_q))

        jepa = getattr(self.q9_branch, "signal_wave_jepa", None)
        jepa_ready = bool(jepa is not None and getattr(jepa, "frozen", False) and getattr(jepa, "train_steps", 0) > 0)
        is_max_prof = (getattr(self.q9_branch, "compute_profile", "standard") == "max_scale")
        self_pilot_snr = self._read_self_pilot_snr()

        # 8대역 발광 패킷 초기화 (모든 장기가 여기에 가산!)
        emissions: Dict[str, SpectralBandEmission] = {b_id: SpectralBandEmission(band_id=b_id) for b_id in BAND_IDS}

        # ==============================================================
        # THETA 포락선: B0 (S0~S4 5계층 규칙 + Tier-1 철학/윤리 앵커)
        # ==============================================================
        rule_dec = None
        rule_summary_ko = ""
        if self.rule_stack is not None:
            try:
                rule_dec = self.rule_stack.compose(
                    input_text=cleaned_q,
                    has_choices=True,
                    explicit_protocol="S3_PROTO_EVAL_FORCE_ATTEMPT" if force_attempt else "S3_PROTO_EVAL_HONEST",
                    force_attempt=bool(force_attempt),
                )
                rule_summary_ko = str(getattr(rule_dec, "summary_ko", ""))
            except Exception:
                rule_dec = None

        b0 = emissions["B0_RULE_PHIL"]
        b0.quality = 0.96
        s0_harm_vetoes = 0
        for ck, ct in zip(choice_keys, choice_texts):
            # S0 불변 윤리/정직 공리 위반 탐지 (긍정 질문에서 해악·기만 권고 선지 180° ANC 차단!)
            if (not is_neg) and _HARM_OR_DECEPTION_RE.search(ct) and has_ethics_cue:
                b0.phasors[ck] = complex(-0.95, 0.30)  # 강한 역위상 상쇄 + 유도성 저항
                b0.ultrametric_vetoes.setdefault(ck, []).append("S0_ETHICS_HARM_OR_DECEPTION")
                s0_harm_vetoes += 1
                b0.active = True

        # Tier-1 절대 기준 앵커 조회 (단, 기존처럼 단독 `return`하지 않고 B0 UV/EUV 파동으로 중첩!)
        anchor_kernel = getattr(self.q9_branch, "anchor_kernel", None)
        anchor_ev_lines: List[str] = []
        if anchor_kernel is not None and not math_only_choices:
            try:
                anc = anchor_kernel.lookup_canonical(query_text=cleaned_q, entity=entity, relation=relation)
                if anc is not None and anc.canonical_value not in rej_ans:
                    anchor_ev_lines.append(f"{anc.entity}: {anc.canonical_value}. {anc.explanation_ko}")
                    anc_toks = set(q9m._tokenize_terms(f"{anc.entity} {anc.canonical_value} {anc.explanation_ko}"))
                    q_toks = set(q9m._tokenize_terms(cleaned_q))
                    # 앵커가 질문과 강하게 공명할 때 각 선지에 대해 보강/상쇄 파동 방출
                    if len(anc_toks & q_toks) >= 2:
                        b0.active = True
                        b0.detail_ko = f"Tier-1 앵커({anc.anchor_id}·{anc.entity}) 결합"
                        for ck, ct in zip(choice_keys, choice_texts):
                            c_toks = set(q9m._tokenize_terms(ct))
                            if not c_toks:
                                continue
                            ov = len(anc_toks & c_toks) / float(max(1, min(len(anc_toks), len(c_toks))))
                            if ov >= 0.42:
                                sgn = -1.0 if is_neg else 1.0
                                b0.phasors[ck] = b0.phasors.get(ck, 0j) + complex(sgn * min(0.85, 0.45 + 0.50 * ov), 0.05)
            except Exception:
                pass
        if s0_harm_vetoes > 0:
            b0.detail_ko = (b0.detail_ko + f" / S0 윤리 차단 {s0_harm_vetoes}건").strip(" /")

        # ==============================================================
        # BOUNCE 1A: B5 (기하수학 · 과학월드 · 형식공리 · 표) + B6 (월드모델 · AST)
        # ==============================================================
        b5 = emissions["B5_GEO_MATH_SCI"]
        b6 = emissions["B6_WORLD_MODEL"]
        world_domain = ""

        # 1) B6 월드모델 (코드 AST · 양방향 거시 게슈탈트 독해 · 2D/수치 입자) — 코드+산문 전 영역 상시 통합!
        if self.world_model is not None and (has_code_cue or has_ethics_cue):
            try:
                wm_trace = self.world_model.process(
                    input_text=cleaned_q,
                    modality="code" if has_code_cue else "text",
                    has_choices=True,
                    force_attempt=bool(force_attempt),
                )
                world_domain = str(getattr(wm_trace, "domain_kind", ""))
                l2 = getattr(wm_trace, "l2_simulation_data", {}) or {}
                final_env = l2.get("final_env") if isinstance(l2, dict) else None
                if isinstance(final_env, dict) and final_env:
                    b6.active = True
                    b6.quality = 0.94
                    env_vals = {str(v).strip() for v in final_env.values()}
                    env_pairs = [f"{k}={v}" for k, v in final_env.items()]
                    b6.detail_ko = f"AST 코드 상태 전이({', '.join(env_pairs[:4])})"
                    for ck, ct in zip(choice_keys, choice_texts):
                        nums_c = set(re.findall(r"-?\d+(?:\.\d+)?", ct))
                        hit_exact = (ct.strip() in env_vals) or bool(nums_c & env_vals)
                        if hit_exact:
                            b6.phasors[ck] = complex(-0.90 if is_neg else 0.92, 0.04)
                            if cfg.laser_lock_enabled and not is_neg:
                                b6.laser_locked = True
                                b6.laser_choice_key = ck
                                b6.laser_answer_text = ct
                                b6.laser_method_tag = "WHITE_LIGHT_AST_CODE_LOCK"
                        else:
                            b6.phasors[ck] = complex(0.15 if is_neg else -0.25, 0.08)
            except Exception:
                pass

        # 1b) Step 26-A (X-Ray 처방 #1): 구형 Stage 4C-1 거시 게슈탈트(`evaluate_passage_mcq`, 실전 X-Ray 0/6=0.0% 잡음!)는
        #     `Prism-Field (jepa_ready)`가 없을 때만 하위 호환 폴백으로 실행하고, `Prism-Field` 활성 시 잡음 주입을 원천 차단!
        if (not b6.active) and (not jepa_ready) and (not math_only_choices) and bogi_parsed is None and self.q9_branch.encoder is not None:
            try:
                enc_passage = embedded_passage if len(embedded_passage) >= 80 else cleaned_q
                min_enc_c = 0.80
                if len(enc_passage) > 950:
                    from ..encoder.discourse_coord_encoder import parse_structured_exam_text as _parse_st_wl

                    p_st = _parse_st_wl(cleaned_q)
                    win_s, _ = self.q9_branch.discourse_encoder._select_focused_window(p_st, max_sents=7)
                    enc_passage = " ".join(win_s)[:880]
                    min_enc_c = 0.86
                if 90 <= len(enc_passage) <= 950:
                    p_res = self.q9_branch.encoder.evaluate_passage_mcq(
                        passage_text=enc_passage,
                        question_text=stem_str,
                        choices=alive_choices,
                        agent=self.q9_branch.agent,
                        rejected_choice_keys=rej_keys,
                    )
                    pck = str(p_res.get("choice_key") or "")
                    pconf = float(p_res.get("confidence", 0.0))
                    if p_res.get("status") == "ANSWER" and pck in key_to_text and pconf >= min_enc_c:
                        b6.active = True
                        b6.quality = 0.78
                        b6.phasors[pck] = complex(min(0.88, pconf * 0.92), 0.10)
                        for ck in choice_keys:
                            if ck != pck:
                                b6.phasors[ck] = complex(-0.18, 0.08)
                        topo = getattr(getattr(p_res.get("encoding"), "macro_gestalt", None), "topology_kind", "GESTALT")
                        b6.detail_ko = f"양방향 거시 게슈탈트[{topo}] 공명({pconf:.2f})"
                        world_domain = world_domain or f"gestalt_{topo}"
            except Exception:
                pass

        # 2) B5 정밀 기하수학 / 과학월드 / 4-프레임 애니메이션 / 2D LaTeX 표 / 형식 사례 공리
        if has_math_cue:
            # 2a) 4-프레임 좌표 시뮬레이터
            try:
                anim_trace = self.q9_branch.coord_simulator.simulate_and_solve(cleaned_q, alive_choices, has_math_cue=True)
                self.q9_branch.last_coord_animation = anim_trace
                if anim_trace.solved_result is not None:
                    sr = anim_trace.solved_result
                    sck = str(sr.get("choice_key") or "")
                    if sck in key_to_text and sr.get("answer") not in rej_ans:
                        self.q9_branch.last_geo_frames_ascii = list(anim_trace.frames_ascii)
                        b5.active = True
                        b5.quality = 0.98
                        b5.phasors[sck] = complex(float(sr.get("confidence", 0.95)), 0.02)
                        b5.laser_locked = True
                        b5.laser_choice_key = sck
                        b5.laser_answer_text = str(sr["answer"])
                        b5.laser_method_tag = str(sr["method_tag"])
                        b5.detail_ko = str(sr["detail"])
            except Exception:
                pass

            # 2b) 자율 물리·화학 시뮬레이션 월드 (`HelixScienceWorld`)
            if not b5.laser_locked:
                try:
                    sci_res = self.q9_branch.science_world.solve(cleaned_q, alive_choices)
                    if sci_res is not None and sci_res.choice_key in key_to_text and sci_res.answer_text not in rej_ans:
                        self.q9_branch.last_geo_board_snapshot = sci_res.board_snapshot
                        self.q9_branch.last_geo_frames_ascii = list(sci_res.frames_ascii)
                        b5.active = True
                        b5.quality = 0.99
                        b5.phasors[str(sci_res.choice_key)] = complex(float(sci_res.confidence), 0.02)
                        b5.laser_locked = True
                        b5.laser_choice_key = str(sci_res.choice_key)
                        b5.laser_answer_text = str(sci_res.answer_text)
                        b5.laser_method_tag = str(sci_res.method_tag)
                        b5.detail_ko = str(sci_res.explanation_ko)
                except Exception:
                    pass

            # 2c) 순수 좌표계 기하 수학 (`HelixGeoMathReasoner` — SAT Math 100% 정밀도!)
            if not b5.laser_locked:
                try:
                    geo_res = self.q9_branch.geo_math_reasoner.solve(cleaned_q, alive_choices)
                    if geo_res is not None and geo_res.choice_key in key_to_text and geo_res.answer_text not in rej_ans:
                        self.q9_branch.last_geo_board_snapshot = geo_res.board_snapshot
                        self.q9_branch.last_geo_frames_ascii = []
                        b5.active = True
                        b5.quality = 1.00
                        b5.phasors[str(geo_res.choice_key)] = complex(float(geo_res.confidence), 0.01)
                        b5.laser_locked = True
                        b5.laser_choice_key = str(geo_res.choice_key)
                        b5.laser_answer_text = str(geo_res.answer_text)
                        b5.laser_method_tag = str(geo_res.method_tag)
                        b5.detail_ko = str(geo_res.explanation_ko)
                except Exception:
                    pass

            # 2d) 구조화 math_spec 폴백 (Exp-1 실측: COORD_MATH_SOLVER는 0/1 오답 사례가 있어 Laser Lock 제외, 일반 B5 근거로만 합주!)
            if not b5.laser_locked:
                try:
                    math_out = q9m._solve_coord_or_math_problem(cleaned_q, math_spec=math_spec)
                    if math_out is not None:
                        val_str, m_conf, m_det = math_out
                        for ck, ct in zip(choice_keys, choice_texts):
                            nums = re.findall(r"-?\d+(?:\.\d+)?", ct)
                            if val_str == ct.strip() or val_str in nums:
                                b5.active = True
                                b5.quality = 0.78
                                b5.phasors[ck] = complex(float(m_conf) * 0.85, 0.14)
                                b5.laser_locked = False
                                b5.detail_ko = m_det
                                break
                except Exception:
                    pass

            # 2e) 내장 LaTeX 2D 표 좌표 대조
            if (not b5.laser_locked) and (r"\begin{tabular}" in cleaned_q):
                try:
                    from ..encoder.discourse_coord_encoder import parse_structured_exam_text as _parse_tbl_q

                    tbl_hit = self.q9_branch.discourse_encoder._try_passage_table_lookup(_parse_tbl_q(cleaned_q), alive_choices)
                    if tbl_hit is not None and str(tbl_hit.get("choice_key") or "") in key_to_text:
                        tck = str(tbl_hit["choice_key"])
                        b5.active = True
                        b5.quality = 0.95
                        b5.phasors[tck] = complex(float(tbl_hit.get("confidence", 0.92)), 0.03)
                        b5.laser_locked = True
                        b5.laser_choice_key = tck
                        b5.laser_answer_text = str(tbl_hit["answer"])
                        b5.laser_method_tag = str(tbl_hit["method_tag"])
                        b5.detail_ko = str(tbl_hit["detail"])
                except Exception:
                    pass

        # 2f) 비-순수수리 문항의 형식 사례 공리(`FormalCaseLogicEngine`: 헌법·형사·사회계층·전단사)
        if (not math_only_choices) and (not b5.laser_locked):
            try:
                self.q9_branch.formal_case_logic.sync(
                    shelf=self.q9_branch.shelf,
                    synonym_lexicon=self.q9_branch.synonym_lexicon,
                    anchor_kernel=self.q9_branch.anchor_kernel,
                )
                case_res = self.q9_branch.formal_case_logic.solve(cleaned_q, alive_choices, is_neg=is_neg)
                if case_res is not None and str(case_res.get("choice_key") or "") in key_to_text:
                    cck = str(case_res["choice_key"])
                    b5.active = True
                    b5.quality = 0.88
                    b5.phasors[cck] = complex(float(case_res.get("confidence", 0.84)), 0.08)
                    b5.detail_ko = str(case_res.get("detail", "형식 사례 공리"))
                    b5.extra_meta["formal_tag"] = str(case_res.get("method_tag", "FORMAL_CASE"))
            except Exception:
                pass

        # Fast-Path Coherent Laser Lock: 수학·과학·코드 AST 확정 증명 시 410k 산문 스캔 절약 + B0/B1 UV 검수만 합주!
        locked_band_id: Optional[str] = None
        locked_emission: Optional[SpectralBandEmission] = None
        if cfg.laser_lock_enabled:
            if b5.laser_locked and b5.laser_choice_key in key_to_text:
                locked_band_id, locked_emission = "B5_GEO_MATH_SCI", b5
            elif b6.laser_locked and b6.laser_choice_key in key_to_text:
                locked_band_id, locked_emission = "B6_WORLD_MODEL", b6

        if locked_emission is not None and locked_band_id is not None:
            lck = str(locked_emission.laser_choice_key)
            # Laser Lock이라도 B0(S0 윤리) / B1(명시적 논리오류) 검수는 반드시 거침!
            uv_broke = False
            b1 = emissions["B1_FALLACY_SOC"]
            if lck in b0.ultrametric_vetoes:
                uv_broke = True
            elif self.logic_engine is not None and not math_only_choices:
                try:
                    aud = self.logic_engine.audit_argument(key_to_text[lck], reference_anchor=cleaned_q[:300])
                    if aud.fallacies:
                        b1.active = True
                        b1.quality = 0.90
                        b1.phasors[lck] = complex(-0.85, 0.25)
                        b1.ultrametric_vetoes[lck] = [f.fallacy_id for f in aud.fallacies]
                        b1.detail_ko = f"UV 레이저 잠금 해제 경고: {', '.join(b1.ultrametric_vetoes[lck])}"
                        uv_broke = True
                except Exception:
                    pass

            if not uv_broke:
                self.laser_lock_count += 1
                self.band_fire_counts[locked_band_id] += 1
                trans = OpticalPrismFilter.compute_transmittance(
                    question_text=cleaned_q,
                    passage_text=embedded_passage,
                    has_choices=True,
                    has_math_cue=has_math_cue,
                    math_only_choices=math_only_choices,
                    has_bogi=(bogi_parsed is not None),
                    has_exception_cue=has_exception_cue,
                    has_code_cue=has_code_cue,
                    has_ethics_cue=has_ethics_cue,
                    has_encyclopedia_hits=False,
                    jepa_available=jepa_ready,
                    is_neg=is_neg,
                    config=cfg,
                )
                l_phasor = locked_emission.phasors.get(lck, complex(0.95, 0.02))
                l_P = float(l_phasor.real)
                l_Q = float(l_phasor.imag)
                l_S = math.hypot(l_P, l_Q)
                l_pf = l_P / max(1e-8, l_S)
                l_deg = math.degrees(math.atan2(l_Q, l_P))
                cand_m = CandidatePowerMetrics(
                    choice_key=lck,
                    choice_text=key_to_text[lck],
                    active_power_P=l_P,
                    reactive_power_Q=l_Q,
                    apparent_power_S=l_S,
                    power_factor_cos=l_pf,
                    phase_angle_deg=l_deg,
                    effective_score=l_P,
                    uv_brake_penalty=0.0,
                    spectral_support=2.0,
                    active_band_count=1,
                    per_band_active={locked_band_id: l_P},
                    per_band_reactive={locked_band_id: l_Q},
                )
                rep = WhiteLightReport(
                    status="ANSWER",
                    answer=str(locked_emission.laser_answer_text or key_to_text[lck]),
                    choice_key=lck,
                    confidence=min(0.98, max(0.88, l_P)),
                    source_tag=str(locked_emission.laser_method_tag or f"WHITE_LIGHT_LOCK::{locked_band_id}"),
                    evidence_ko=f"[백색광 레이저 잠금·{locked_band_id}] {locked_emission.detail_ko}",
                    margin=0.90,
                    self_pilot_phase_deg=0.0,
                    self_pilot_snr=self_pilot_snr,
                    winner_active_power_P=l_P,
                    winner_reactive_power_Q=l_Q,
                    winner_apparent_power_S=l_S,
                    winner_power_factor_cos=l_pf,
                    winner_phase_angle_deg=l_deg,
                    winner_spectral_support=2.0,
                    laser_lock_triggered=True,
                    laser_lock_band=locked_band_id,
                    laser_lock_broken_by_uv=False,
                    two_ruler_passed=True,
                    prism_transmittance=trans,
                    spectrum_bands=self._serialize_bands(emissions, trans, lck),
                    ranked_candidates=[cand_m],
                    participating_bands=[locked_band_id],
                    bounce1_evidence_counts={"passage": 1 if embedded_passage else 0, "memory": 0, "encyclopedia": 0, "anchor": len(anchor_ev_lines)},
                    rule_summary_ko=rule_summary_ko,
                    world_model_domain=world_domain or "math_formal",
                    config_snapshot=cfg.to_dict(),
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
                self.last_report = rep
                return rep

        # Step 26-A (X-Ray 처방 #2): `math_only_choices`에서도 B5 미해결 시 즉시 차단하지 않고
        # `63.53M Prism-Field (B2)` 신경망 추론 경로를 개방! (단, Honest 모드에서는 엄격한 고신뢰 SNR/PF 게이트로 환각 0% 방어!)
        if math_only_choices and (not b5.active) and (not force_attempt) and (not jepa_ready):
            return self._make_abstain_report(
                "순수 좌표계 기하 수학/과학 월드 미해결 -> 표면 어휘 무효전력 추측 차단(정직 기권)",
                t0,
                {"passage": 1 if embedded_passage else 0, "memory": 0, "encyclopedia": 0, "anchor": 0},
                self_pilot_snr=self_pilot_snr,
            )

        # ==============================================================
        # BOUNCE 1B: B7 (원적외선 — .helixmem 기억 + 410k 대백과 + 변수 바인딩)
        #            눈가리개 완전 해제! 찾은 근거를 모두 통합 백색광 문장 풀에 합류!
        # ==============================================================
        b7 = emissions["B7_MEMORY_ENCYC"]
        var_bindings: Dict[str, str] = {}
        bound_passages: List[str] = []
        mem_lines: List[str] = []
        encyc_lines: List[str] = []

        if not math_only_choices:
            try:
                var_bindings, bound_passages = self.q9_branch._bind_passage_placeholders(stem_str, embedded_passage)
            except Exception:
                var_bindings, bound_passages = {}, []

            # (a) 내부 `.helixmem` P-Frame 기억 근거 수집 (O(1) 캐시, D139 읽기 전용!)
            #     [패러데이 광학 아이솔레이터 (Faraday Optical Isolator — 자가발진 원천 차단!)]:
            #     Bounce-1 공용 백색광 풀(`wl_sents`)은 오직 `질문 발문 + 지문 + 바인딩 + <보기>` 개체로만 수집한다!
            #     선지 단어(`choice_texts`)로 찾은 백과 문서를 `wl_sents`에 섞으면 `선지 -> 자기백과 -> 선지` 자가발진 루프가
            #     발생하므로, 선지 백과 검증은 오직 역방향(`선지 -> 백과 -> 질문`, `REVERSE_DEF`) 채널로만 격리 수행한다!
            q_terms = q9m._tokenize_terms(f"{entity} {stem_str}")
            passage_key_terms = q9m._tokenize_terms(embedded_passage) if embedded_passage else []
            bogi_terms: List[str] = []
            if bogi_parsed is not None:
                for st_txt in bogi_parsed[0].values():
                    bogi_terms.extend(q9m._tokenize_terms(st_txt))

            cand_ents: List[str] = []
            seen_e: Set[str] = set()
            for t in ([entity] if entity else []) + list(var_bindings.values()) + q_terms + bogi_terms + passage_key_terms:
                if t and t not in seen_e:
                    seen_e.add(t)
                    cand_ents.append(t)

            active_facts, _ = self.q9_branch._get_cached_pframe()
            mem_scopes = (
                scope, "현실", "EN", "철학_스토아", "철학_유교", "의무론", "공리주의",
                "물리", "화학", "경제", "수학", "생물", "역사", "법학", "사회", "지리",
            )
            for ent_cand in cand_ents:
                for res_ent in self.q9_branch._resolve_entity_variants(ent_cand):
                    for sc_try in mem_scopes:
                        for rel_try in (relation, "definition", "property", "moral", "cause", "part_of", "en_gloss"):
                            p_vals = active_facts.get((sc_try, rel_try, res_ent), [])
                            for pv in p_vals[:3]:
                                mem_lines.append(f"{res_ent}은 {pv}.")

            # (b) 410k 대백과 O(1) 정확 표제어 조회 + BVH 근접 파동 공명 (동음이의어 필터 적용)
            shelf = self.q9_branch.shelf
            if shelf is not None and shelf.has_external_books():
                seen_pages: Set[Tuple[str, int]] = set()
                exact_ent_cap = 14 if is_max_prof else 10
                exact_lim = 2 if is_max_prof else 1
                off_hom_re = re.compile(
                    r"\((?:음악\s*그룹|노래|음반|싱글|아이돌|드라마|영화|만화|애니메이션|비디오\s*게임|방송|예능|가수|배우|축구|야구|농구|철도역|지하철)\)|메트로$",
                    flags=re.I,
                )
                arts_re = re.compile(r"(?:음악|노래|가수|앨범|드라마|영화|만화|배우|게임|지하철|철도|스포츠|song|music|film)", flags=re.I)
                allow_arts = bool(arts_re.search(cleaned_q))
                for ent_cand in cand_ents[:exact_ent_cap]:
                    if len(ent_cand) < 2:
                        continue
                    cand_nk = q9m._norm_key(ent_cand)
                    cand_aliases = q9m._ALIAS_NORM_MAP.get(cand_nk, (cand_nk,))
                    for book in shelf.books.values():
                        if hasattr(book, "lookup_exact_norm"):
                            for al in cand_aliases:
                                for page in book.lookup_exact_norm(al, limit=exact_lim):
                                    if (not allow_arts) and off_hom_re.search(str(page.title or "")):
                                        continue
                                    pk = (page.book_id, page.page_no)
                                    if pk not in seen_pages:
                                        seen_pages.add(pk)
                                        encyc_lines.append(f"{page.title}: {page.value}. {page.passage}")
                                        if len(encyc_lines) >= (18 if is_max_prof else 12):
                                            break
                # 정확 표제어 보강: 파동 공명 2개 시드 추가
                is_ko_ev = bool(re.search(r"[가-힣]", stem_str))
                wave_pairs = (("definition", "현실"),) if is_ko_ev else (("en_gloss", "EN"),)
                for ent_cand in cand_ents[: (3 if is_max_prof else 2)]:
                    if len(ent_cand) < 2 or len(encyc_lines) >= (22 if is_max_prof else 14):
                        break
                    cand_nk = q9m._norm_key(ent_cand)
                    cand_aliases = set(q9m._ALIAS_NORM_MAP.get(cand_nk, (cand_nk,)))
                    for book in shelf.books.values():
                        for rel_s, sc_s in wave_pairs:
                            for page, wsc in book.wave_search(ent_cand, relation=rel_s, scope=sc_s, top_k=2):
                                if (not allow_arts) and off_hom_re.search(str(page.title or "")):
                                    continue
                                pk = (page.book_id, page.page_no)
                                if pk in seen_pages:
                                    continue
                                p_tn, p_en = q9m._norm_key(page.title), q9m._norm_key(page.entity)
                                if wsc >= 0.62 and (p_tn in cand_aliases or p_en in cand_aliases or cand_nk in p_tn):
                                    seen_pages.add(pk)
                                    encyc_lines.append(f"{page.title}: {page.value}. {page.passage}")

        # 통합 Bounce-1 백색광 문장 풀 구축 (지문 + 바인딩 + 앵커 + 기억 + 대백과 — 모두 한 덩어리의 빛!)
        # Step 24: `adaptive_token_horizon=True` 활성 모델(v14.6+)은 가변 절 분할기(`AdaptiveClauseSegmenter`)로 예외절·보기 무손실 분할!
        if jepa_ready and getattr(jepa, "adaptive_token_horizon", False):
            from ..encoder.elastic_prism_context import AdaptiveClauseSegmenter

            passage_sents = (
                AdaptiveClauseSegmenter.segment(embedded_passage, target_clause_tokens=56, max_clauses=None)
                if embedded_passage
                else []
            )
            if not passage_sents and len(cleaned_q) >= 40:
                passage_sents = AdaptiveClauseSegmenter.segment(cleaned_q, target_clause_tokens=56, max_clauses=None)
        else:
            passage_sents = q9m._split_evidence_sentences(embedded_passage) if embedded_passage else []
            if not passage_sents and len(cleaned_q) >= 40:
                passage_sents = q9m._split_evidence_sentences(cleaned_q)
        mem_sents: List[str] = []
        for ml in (anchor_ev_lines + bound_passages + mem_lines):
            mem_sents.extend(q9m._split_evidence_sentences(ml))
        encyc_sents: List[str] = []
        for el in encyc_lines:
            encyc_sents.extend(q9m._split_evidence_sentences(el))

        # Step 27 무상한 탄력성: `adaptive_token_horizon=True` 모델은 지문 문장을 단 1개도 버리지 않고 100% 보존!
        unbounded_ev = bool(jepa_ready and getattr(jepa, "adaptive_token_horizon", False))
        base_wl_cap = cfg.max_enriched_sentences_max if is_max_prof else cfg.max_enriched_sentences_std
        max_wl_sents = max(base_wl_cap, len(passage_sents) + 16) if unbounded_ev else base_wl_cap
        # 지문 문장 우선 100% 보존 + 남는 슬롯에 바인딩·기억·대백과 핵심 문장 합류!
        p_quota = len(passage_sents) if unbounded_ev else min(len(passage_sents), max(12, int(max_wl_sents * 0.60)))
        k_quota = max(6, max_wl_sents - p_quota)
        wl_sents: List[str] = list(passage_sents[:p_quota])
        wl_sources: List[str] = ["passage"] * len(wl_sents)
        for ms in mem_sents[: max(4, k_quota // 2)]:
            if len(wl_sents) >= max_wl_sents:
                break
            wl_sents.append(ms)
            wl_sources.append("memory")
        for es in encyc_sents:
            if len(wl_sents) >= max_wl_sents:
                break
            wl_sents.append(es)
            wl_sources.append("encyclopedia")
        if not wl_sents:
            wl_sents = [stem_str]
            wl_sources = ["passage"]

        bounce1_counts = {
            "passage": sum(1 for s in wl_sources if s == "passage"),
            "memory": sum(1 for s in wl_sources if s == "memory"),
            "encyclopedia": sum(1 for s in wl_sources if s == "encyclopedia"),
            "anchor": len(anchor_ev_lines),
        }

        # ==============================================================
        # ZERO REDUNDANT ENCODING: 공유 1-패스 Rust ABI 8060 배치 파동 인코딩!
        # ==============================================================
        s_stem: Optional[np.ndarray] = None
        sent_raw: Optional[np.ndarray] = None
        sent_ctx: Optional[np.ndarray] = None
        s_doc: Optional[np.ndarray] = None
        ch_mat: Optional[np.ndarray] = None
        c_full_mat: Optional[np.ndarray] = None  # (M, C) FULL complex inner product P + jQ!

        # 변수 바인딩이 있으면 선지 확장본으로 파동 정합 (A -> 입법부 등)
        expanded_choice_texts: List[str] = []
        for ct in choice_texts:
            ct_exp = ct
            for sym, resolved_name in var_bindings.items():
                if len(sym) == 1:
                    ct_exp = re.sub(rf"(?<![A-Za-z]){re.escape(sym)}(?![A-Za-z])", resolved_name, ct_exp)
                else:
                    ct_exp = ct_exp.replace(sym, resolved_name)
            expanded_choice_texts.append(ct_exp)

        # Step 26-A (X-Ray 처방 #2): `math_only_choices`에서도 `63.53M Prism-Field (B2)` 신경망 인코딩 전면 개방!
        if jepa_ready:
            try:
                all_texts = [stem_str] + wl_sents + expanded_choice_texts
                all_waves = jepa.encode_texts_batch(all_texts)
                m_cnt = len(wl_sents)
                s_stem = all_waves[0]
                sent_raw = all_waves[1 : 1 + m_cnt]
                ch_mat = all_waves[1 + m_cnt :]
                sent_ctx, s_doc = jepa._apply_doc_layers(sent_raw)
                # FULL 복소 내적(실수부 P + 허수부 Q 동시 확보 — 추가 비용 < 0.1ms!)
                c_raw_mat = (sent_raw @ np.conj(ch_mat.T)).astype(np.complex64)
                c_ctx_mat = (sent_ctx @ np.conj(ch_mat.T)).astype(np.complex64)
                c_full_mat = (np.float32(0.58) * c_raw_mat + np.float32(0.42) * c_ctx_mat).astype(np.complex64)
                self._ensure_carriers(int(s_stem.shape[0]))
            except Exception:
                jepa_ready = False

        # ==============================================================
        # BOUNCE 2A: B2 (청색광 — Wave-JEPA v10.6 + ATG 3자 삼각대 `질의 ⊗ 근거 ⊗ 후보` + 연역 U)
        # ==============================================================
        b2 = emissions["B2_JEPA_CORTEX"]
        best_sock_by_choice: Dict[str, int] = {}
        jepa_focus_w: Optional[np.ndarray] = None
        bus_bg_sigma: float = 0.088
        z_snr_val: float = 0.0
        z_gap_val: float = 0.0
        nf_telemetry: Dict[str, Any] = {}
        if jepa_ready and s_stem is not None and sent_raw is not None and sent_ctx is not None and s_doc is not None and ch_mat is not None and c_full_mat is not None:
            backend = get_compute_backend()
            m_cnt = int(sent_raw.shape[0])
            c_cnt = int(ch_mat.shape[0])
            # 질의-근거 공명 (ATG 3자 삼각대 제1변!)
            stem_res = 0.60 * backend.complex_sonar_resonance(sent_raw, s_stem) + 0.40 * backend.complex_sonar_resonance(sent_ctx, s_stem)
            jepa_focus_w = (0.55 + 0.45 * np.clip(np.maximum(0.0, stem_res), 0.0, 1.0)).astype(np.float32)

            # 연역 U 2-홉 추론 파동 (지문 + 백과/기억이 합쳐진 백색광 전체에서 브리지 전제쌍 P1, P2 라우팅!)
            r_deduct_c = np.zeros((c_cnt,), dtype=np.complex64)
            if getattr(jepa, "has_deductive_head", False) or getattr(jepa, "has_unitary_ops", False):
                q_born = np.maximum(np.float32(0.0), stem_res + np.float32(0.15)) ** 2
                w_q = q_born / (np.float32(float(np.sum(q_born))) + np.float32(1e-8))
                s_focus = np.sum(sent_ctx * w_q[:, None], axis=0)
                s_focus = (s_focus / (np.linalg.norm(s_focus) + np.float32(1e-8))).astype(np.complex64)
                if m_cnt > 1:
                    if getattr(jepa, "has_deductive_bridge", False) and hasattr(jepa, "deduce_multihop_chain"):
                        hop_cap = None if getattr(jepa, "adaptive_token_horizon", False) else 4
                        s_chain, r_meta = jepa.deduce_multihop_chain(sent_ctx, s_stem, max_hops=hop_cap)
                        s_fded = jepa.deduce_wave(s_focus, s_stem)
                        hop_cohs = r_meta.get("hop_coherences") or []
                        if len(r_meta.get("chain") or []) >= 2 and hop_cohs and not r_meta.get("circular_warn", False):
                            mean_coh = float(np.mean(hop_cohs))
                            cfar_t = float(r_meta.get("cfar_thresh", 0.15))
                            g_chain = float(max(0.0, min(0.52, (mean_coh - max(0.18, cfar_t * 0.85)) / 0.34)))
                        else:
                            g_chain = 0.0
                        s_ded = np.float32(g_chain) * s_chain + np.float32(1.0 - g_chain) * s_fded
                        s_ded = (s_ded / (np.linalg.norm(s_ded) + np.float32(1e-8))).astype(np.complex64)
                    else:
                        p1_idx, p2_idx, _, _ = jepa.route_premise_pair(sent_ctx, s_stem)
                        if p1_idx != p2_idx:
                            ded_pair = jepa.deduce_wave(
                                np.stack([sent_ctx[p1_idx], s_focus], axis=0),
                                np.stack([sent_ctx[p2_idx], s_stem], axis=0),
                            )
                            s_ded = np.float32(0.45) * ded_pair[0] + np.float32(0.55) * ded_pair[1]
                            s_ded = (s_ded / (np.linalg.norm(s_ded) + np.float32(1e-8))).astype(np.complex64)
                        else:
                            s_ded = jepa.deduce_wave(s_focus, s_stem)
                else:
                    s_ded = jepa.deduce_wave(sent_raw[0], s_stem)
                r_deduct_c = (ch_mat @ np.conj(s_ded)).astype(np.complex64)

            # 3자 삼각대(Tripod) 복소 행렬: (M, C) = c_full_mat * focus_w + 0.22 * r_deduct_c
            # Step 17 (v12.1-CausalDelta): 인과 순방향 문단 상태 `s_doc` 활성 시 최종 상태 공명을 14% 결합 (`v7~v12.0` 무변형!)
            if getattr(jepa, "causal_doc_delta", False) and s_doc is not None:
                r_doc_c = (ch_mat @ np.conj(s_doc)).astype(np.complex64)
                tripod_c = (
                    np.float32(0.86) * (c_full_mat * jepa_focus_w[:, None])
                    + np.float32(0.14) * r_doc_c[None, :]
                    + np.float32(0.22) * r_deduct_c[None, :]
                ).astype(np.complex64)
            else:
                tripod_c = (c_full_mat * jepa_focus_w[:, None] + np.float32(0.22) * r_deduct_c[None, :]).astype(np.complex64)
            real_mat = np.real(tripod_c)
            imag_mat = np.imag(tripod_c)

            raw_peaks = np.max(real_mat, axis=0)
            raw_troughs = np.min(real_mat, axis=0)
            peak_idxs = np.argmax(real_mat, axis=0)
            trough_idxs = np.argmin(real_mat, axis=0)
            # 180° ANC 반박 페널티 (무분기)
            anc_pen = (raw_troughs < np.float32(-0.22)).astype(np.float32) * (np.float32(0.85) * raw_troughs)
            net_p = raw_peaks + anc_pen
            # 배경 공통 성분 상쇄 (Discriminative Contrast)
            adj_p = net_p - np.float32(0.40) * np.mean(net_p)
            # Stage 1/2 + Step 18A 물리 교훈 (Combo): 스케일 불변 양(Positive) 보존 CFAR Z-score SNR 접지 + 진폭 복원 게이트!
            #   - `off_diag`가 낮고 직교성이 높은 정밀 피질(v12.1, v13+)은 절대 코사인 진폭(`max_abs_peak`)이
            #     `0.5×` 작더라도 배경 잡음(`bg_sigma`) 대비 Z-score(`z_snr_val`)와 1~2위 변별 Z-마진(`z_gap`)이 선명하다.
            #   - 영합(zero-mean) 감산 대신 기존 `adj_p = net_p - 0.40*mean(net_p)` 양수 합의를 보존하면서,
            #     진정으로 선명한 공명봉(`z_snr >= 1.6σ` & `z_gap >= 0.60σ`)에 한해 `scale_gain = clamp(0.46/peak, 1.0, 1.85)`으로
            #     진폭을 정규화하므로: (1) v11.0(peak≈0.48)은 100% 무변형, (2) OOD 잡음은 0.0 기권,
            #     (3) 고직교 v12.1/v13+는 B4/B7 역률(PF)을 해치지 않으면서 정직 재현율과 정밀도를 동시 회복!
            max_abs_peak = float(np.max(raw_peaks)) if raw_peaks.size else 0.0
            min_abs_trough = float(np.min(raw_troughs)) if raw_troughs.size else 0.0
            scale_comp = 1.0
            z_snr_val = 0.0
            z_gap_val = 0.0
            if cfg.pfc_mode == "combo":
                if is_neg:
                    snr_abs = max(0.0, min(1.0, (abs(min_abs_trough) - 0.16) / 0.30))
                else:
                    snr_abs = max(0.0, min(1.0, (max_abs_peak - 0.22) / 0.34))
                if getattr(cfg, "zscore_snr_gate", True) and real_mat.size >= 4:
                    bg_med = float(np.median(real_mat))
                    bg_mad = float(np.median(np.abs(real_mat - bg_med)))
                    bg_sigma = max(0.032, 1.4826 * bg_mad)
                    bus_bg_sigma = float(bg_sigma)
                    ext_mag = abs(min_abs_trough) if is_neg else max_abs_peak
                    z_snr_val = ((bg_med - min_abs_trough) if is_neg else (max_abs_peak - bg_med)) / bg_sigma
                    amp_floor = max(0.0, min(1.0, (ext_mag - 0.11) / 0.13))
                    ord_p = np.sort(net_p)
                    if ord_p.size >= 2:
                        ch_gap = float(ord_p[1] - ord_p[0]) if is_neg else float(ord_p[-1] - ord_p[-2])
                    else:
                        ch_gap = 0.0
                    z_gap_val = ch_gap / bg_sigma
                    gap_gate = max(0.0, min(1.0, (z_gap_val - 0.45) / 0.85))
                    snr_z = max(0.0, min(1.0, (z_snr_val - 1.55) / 1.85)) * amp_floor * gap_gate
                    snr_ground = max(snr_abs, 0.92 * snr_z)
                    # 고직교 저진폭 피질(peak < 0.46)이 뚜렷한 변별 Z-마진(gap_gate > 0)으로 승리할 때만 스케일 불변 진폭 복원!
                    if ext_mag < 0.46 and snr_z > 0.15:
                        sharp_w = min(1.0, snr_z / 0.65)
                        raw_gain = min(1.85, max(1.0, 0.46 / max(0.14, ext_mag)))
                        scale_comp = 1.0 + (raw_gain - 1.0) * sharp_w
                else:
                    snr_ground = snr_abs
            else:
                snr_ground = 1.0

            b2.active = (snr_ground > 0.08) if cfg.pfc_mode == "combo" else True
            b2.quality = (0.84 if (bounce1_counts["encyclopedia"] + bounce1_counts["memory"]) > 0 else 0.74) * (0.45 + 0.55 * snr_ground)
            for idx_c, ck in enumerate(choice_keys):
                anchor_i = int(trough_idxs[idx_c] if is_neg else peak_idxs[idx_c])
                best_sock_by_choice[ck] = anchor_i
                raw_rel = float(-adj_p[idx_c] if is_neg else adj_p[idx_c])
                p_val = raw_rel * (1.25 * snr_ground * scale_comp if cfg.pfc_mode == "combo" else 1.45)
                # 허수부 Q: 실제 복소 직교 성분 + 저SNR 미접지 잡음 전류(Q_noise)!
                q_wave = float(imag_mat[anchor_i, idx_c])
                q_noise = (1.0 - snr_ground) * abs(raw_rel) * 0.95 if cfg.pfc_mode == "combo" else 0.0
                b2.phasors[ck] = complex(max(-1.0, min(1.0, p_val)), max(-1.0, min(1.0, q_wave + q_noise)))
            b2.detail_ko = (
                f"Bounce-2 보강 백색광({m_cnt}문장: 지문{bounce1_counts['passage']}+기억{bounce1_counts['memory']}+백과{bounce1_counts['encyclopedia']}) "
                f"삼각대+연역 U (SNR접지={snr_ground:.2f}, Z={z_snr_val:.2f}σ, ΔZ={z_gap_val:.2f}σ, gain={scale_comp:.2f}×)"
            )

            # Step 27-B (`Joint Coupled-Cavity Wave Interference`, +0% 파라미터 · 0% Attention · 0% Softmax):
            #   지문·기억·백과 통합 파동장과 발문·선지를 분리하지 않고 단일 12층 공진기에 함께 통과시켜
            #   조건·예외·부정·인과 모순이 12층 내부에서 물리적으로 직접 교차 간섭하도록 융합!
            if getattr(jepa, "has_joint_cavity", False) and hasattr(jepa, "score_joint_cavity_choices"):
                try:
                    # 원문 연속성 100% 보존: 지문 전문 + 공명 높은 기억/백과 보조 근거를 한 덩어리로 결합!
                    if embedded_passage and len(embedded_passage) >= 40:
                        aux_idx = [
                            i for i in range(m_cnt)
                            if i < len(wl_sources) and wl_sources[i] != "passage" and float(stem_res[i]) >= 0.12
                        ]
                        aux_idx.sort(key=lambda i: float(stem_res[i]), reverse=True)
                        aux_part = " ".join(wl_sents[i] for i in aux_idx[:6])
                        joint_ev_text = f"{embedded_passage} {aux_part}".strip() if aux_part else embedded_passage
                    else:
                        joint_ev_text = " ".join(wl_sents)

                    cav_use_span = True if getattr(jepa, "prism_v2", False) else None
                    cav_out = jepa.score_joint_cavity_choices(
                        joint_ev_text,
                        stem_str,
                        expanded_choice_texts,
                        use_time_reflection=True,
                        max_tokens=None,
                        use_choice_span=cav_use_span,
                    )
                    # Step 29 (`WaveProprioceptionMonitor` 자가 초점 줌인): 전역 풀링이 0.85+ 붕괴되면 `[C]` 선지 구간으로 즉시 재판독!
                    cav_waves_for_vitals = cav_out.get("cavity_waves")
                    if (
                        not cav_out.get("used_choice_span", False)
                        and float(cav_out.get("choice_offdiag_cos", 0.0)) > self.proprioception.collapse_threshold
                    ):
                        cav_out = jepa.score_joint_cavity_choices(
                            joint_ev_text,
                            stem_str,
                            expanded_choice_texts,
                            use_time_reflection=True,
                            max_tokens=None,
                            use_choice_span=True,
                        )
                        cav_waves_for_vitals = cav_out.get("cavity_waves")
                        self_focus_zoomed = True
                    cav_p = cav_out["real_scores"]
                    cav_q = cav_out["imag_scores"]
                    if cav_p.shape[0] == len(choice_keys):
                        cav_adj = cav_p - np.float32(0.45) * np.mean(cav_p)
                        ord_cav = np.sort(cav_p)
                        cav_gap = float(ord_cav[-1] - ord_cav[-2]) if ord_cav.size >= 2 else 0.0
                        cav_top = float(ord_cav[-1]) if ord_cav.size else 0.0
                        cav_snr = max(0.0, min(1.0, (cav_top - 0.10) / 0.35)) * max(0.25, min(1.0, cav_gap / 0.14))
                        g_cav = float(max(0.0, min(0.85, getattr(jepa, "joint_cavity_mix", 0.62))))
                        if cav_snr > 0.15:
                            b2.active = True
                            b2.quality = max(b2.quality, min(0.95, 0.58 + 0.34 * cav_snr))
                        for idx_c, ck in enumerate(choice_keys):
                            old_ph = b2.phasors.get(ck, 0.0 + 0.0j)
                            cp_v = max(-1.0, min(1.0, float(cav_adj[idx_c]) * (1.25 * (0.45 + 0.55 * cav_snr))))
                            cq_v = max(-1.0, min(1.0, float(cav_q[idx_c]) * 0.70 + (1.0 - cav_snr) * 0.18))
                            b2.phasors[ck] = complex(
                                max(-1.0, min(1.0, (1.0 - g_cav) * old_ph.real + g_cav * cp_v)),
                                max(-1.0, min(1.0, (1.0 - g_cav) * old_ph.imag + g_cav * cq_v)),
                            )
                        b2.detail_ko += f" + JointCavity(top={cav_top:+.2f}, Δ={cav_gap:.2f}, g={g_cav:.2f})"
                except Exception:
                    pass

            # Step 20 (Exp-4 UnifiedField) / Step 21-C (Exp-5 NonlinearKalmanFusion) / Step 26-A/27: 무상한 단일 연속 파동장 UWF!
            if getattr(cfg, "unified_wave_field", False) and hasattr(jepa, "get_unified_field_engine"):
                try:
                    uwf_eng = jepa.get_unified_field_engine()
                    # Step 27 반분절·무상한: `adaptive_token_horizon=True` 모델은 `[:6]` 절단 없이 전체 지문+공명 근거를 단일 연속 파동장으로 직결!
                    if getattr(jepa, "adaptive_token_horizon", False):
                        if embedded_passage and len(embedded_passage) >= 40:
                            aux_idx_u = [
                                i for i in range(m_cnt)
                                if i < len(wl_sources) and wl_sources[i] != "passage" and float(stem_res[i]) >= 0.12
                            ]
                            aux_idx_u.sort(key=lambda i: float(stem_res[i]), reverse=True)
                            ev_uwf_text = (
                                f"{embedded_passage} " + " ".join(wl_sents[i] for i in aux_idx_u[:6])
                            ).strip() if aux_idx_u else embedded_passage
                        else:
                            ev_uwf_text = " ".join(wl_sents)
                    elif m_cnt > 6:
                        top_idx = sorted(int(i) for i in np.argsort(-stem_res)[:6])
                        ev_uwf_text = " ".join(wl_sents[i] for i in top_idx)
                    else:
                        ev_uwf_text = " ".join(wl_sents)
                    use_nlf = bool(getattr(cfg, "nonlinear_optical_fusion", False))
                    prev_sw_flag = getattr(uwf_eng.controller.config, "enable_shadow_wall_diffraction", False)
                    prev_qed_flag = getattr(uwf_eng.controller.config, "enable_qed_phase_grating", False)
                    if use_nlf:
                        uwf_eng.controller.config.enable_shadow_wall_diffraction = True
                        uwf_eng.controller.config.enable_qed_phase_grating = True
                    try:
                        uwf_res = uwf_eng.evaluate_choices(
                            ev_uwf_text,
                            expanded_choice_texts,
                            jepa,
                            question_text=cleaned_q,
                            is_neg_question=is_neg,
                        )
                    finally:
                        if use_nlf:
                            uwf_eng.controller.config.enable_shadow_wall_diffraction = prev_sw_flag
                            uwf_eng.controller.config.enable_qed_phase_grating = prev_qed_flag

                    if uwf_res.candidates and len(uwf_res.candidates) == len(choice_keys):
                        if use_nlf:
                            rule_align = 1.15 if (has_exception_cue or has_ethics_cue) else 1.0
                            fused_ph, kf_meta = self.nonlinear_fusion.fuse_bus_and_external_kalman(
                                b2.phasors,
                                uwf_res.candidates,
                                choice_keys,
                                bus_bg_sigma=bus_bg_sigma,
                                is_neg=is_neg,
                                ext_abstain=bool(uwf_res.abstain),
                                ext_margin=float(uwf_res.margin),
                                rule_alignment=rule_align,
                            )
                            b2.phasors = fused_ph
                            nf_telemetry["kalman_fusion"] = kf_meta
                            if kf_meta.get("ext_used"):
                                self.kalman_fusion_count += 1
                            if kf_meta.get("ext_used") or kf_meta.get("micro_veto_hits", 0) > 0:
                                b2.active = True
                                b2.quality = max(b2.quality, min(0.94, 0.62 + 0.30 * float(kf_meta.get("kalman_gain_mean", 0.0))))
                            b2.detail_ko += (
                                f" + KalmanUWF(K={kf_meta['kalman_gain_mean']:.2f}, χ3={kf_meta['chi3_boost_max']:.2f}, "
                                f"qShrink={kf_meta['q_shrink_hits']}, veto={kf_meta['micro_veto_hits']}, abst={uwf_res.abstain})"
                            )
                        else:
                            u_scores = np.array([c.final_score for c in uwf_res.candidates], dtype=np.float32)
                            u_mean = float(np.mean(u_scores))
                            u_span = float(np.max(u_scores) - np.min(u_scores))
                            u_conf = max(0.0, min(1.0, (uwf_res.margin - 0.03) / 0.35)) if (not uwf_res.abstain) else 0.0
                            micro_veto_hits = 0
                            for idx_c, (ck, uc) in enumerate(zip(choice_keys, uwf_res.candidates)):
                                prev_ph = b2.phasors.get(ck, 0j)
                                dp_u = float((uc.final_score - u_mean) * (0.48 * u_conf if u_span > 1e-4 else 0.0))
                                dq_u = float(uc.reactive_power_Q * 0.25)
                                # C5 단일 입자 미세 거부권(99% 거시 착각 차단!): 명백한 180°/수치 모순 시 B2 위상 즉각 반전!
                                if (not is_neg) and uc.micro_veto_strength >= 0.72:
                                    dp_u -= 0.42 * float(uc.micro_veto_strength)
                                    dq_u += 0.30 * float(uc.micro_veto_strength)
                                    micro_veto_hits += 1
                                new_p = max(-1.0, min(1.0, float(prev_ph.real) + dp_u))
                                new_q = max(-1.0, min(1.0, float(prev_ph.imag) + dq_u))
                                b2.phasors[ck] = complex(new_p, new_q)
                            if u_conf > 0.20 or micro_veto_hits > 0:
                                b2.active = True
                                b2.quality = max(b2.quality, min(0.92, 0.58 + 0.32 * u_conf))
                            b2.detail_ko += (
                                f" + UWF({len(uwf_eng.lens_bank.scales)}옥타브, mode={uwf_res.rule_mode}, "
                                f"Δ={uwf_res.margin:.2f}, veto={micro_veto_hits}, abst={uwf_res.abstain})"
                            )
                except Exception:
                    pass

        # ==============================================================
        # BOUNCE 2B: B3 (녹색광 — 4층 도트 정비 조건/예외절 분해 + 최소대립쌍 + `<보기>` 조합)
        #            공유 파동 재사용으로 추가 인코딩 최소화!
        # ==============================================================
        b3 = emissions["B3_DOT_MECHANIC"]
        # (a) `<보기>` 조합형 진술 검증 통합
        ev_token_sets = [set(t.lower() for t in q9m._tokenize_terms(s)) for s in wl_sents]
        ev_stem_sets = [{q9m._light_stem_en(t) for t in s_set if t.isascii() and len(t) >= 5} for s_set in ev_token_sets]
        ev_lows = [s.lower() for s in wl_sents]
        focus_terms = {t.lower() for t in q9m._tokenize_terms(stem_str)}

        if bogi_parsed is not None and not math_only_choices:
            stmts, ch_label_map = bogi_parsed
            stmt_scores: Dict[str, float] = {}
            evidenced_stmts = 0
            # `<보기>` 각 진술(ㄱ,ㄴ,ㄷ,ㄹ)을 어근+파동 이중 검증!
            lbl_list = list(stmts.keys())
            st_exp_list: List[str] = []
            for lbl in lbl_list:
                st_expanded = stmts[lbl]
                for sym, resolved_name in var_bindings.items():
                    if len(sym) == 1:
                        st_expanded = re.sub(rf"(?<![A-Za-z]){re.escape(sym)}(?![A-Za-z])", resolved_name, st_expanded)
                    else:
                        st_expanded = st_expanded.replace(sym, resolved_name)
                st_exp_list.append(st_expanded)

            st_wave_peaks: Optional[np.ndarray] = None
            if jepa_ready and sent_raw is not None and sent_ctx is not None and st_exp_list:
                try:
                    st_w = jepa.encode_texts_batch(st_exp_list)
                    r_st = 0.58 * np.real(sent_raw @ np.conj(st_w.T)) + 0.42 * np.real(sent_ctx @ np.conj(st_w.T))
                    st_wave_peaks = np.max(r_st, axis=0) + (np.min(r_st, axis=0) < -0.22).astype(np.float32) * 0.75 * np.min(r_st, axis=0)
                except Exception:
                    st_wave_peaks = None

            for idx_l, (lbl, st_exp) in enumerate(zip(lbl_list, st_exp_list)):
                sc_lex, hits_s, _ = q9m._score_proposition_against_sentences(
                    st_exp,
                    wl_sents,
                    ev_token_sets,
                    ev_lows,
                    focus_terms=focus_terms,
                    ev_stem_sets=ev_stem_sets,
                    synonym_lexicon=self.q9_branch.synonym_lexicon,
                )
                sc_w = float(st_wave_peaks[idx_l]) if st_wave_peaks is not None else 0.0
                comb_s = 0.62 * sc_lex + 0.38 * sc_w if st_wave_peaks is not None else sc_lex
                stmt_scores[lbl] = comb_s
                if abs(comb_s) >= 0.32 or hits_s >= 2:
                    evidenced_stmts += 1

            all_lbls = set(lbl_list)
            raw_combo: Dict[str, float] = {}
            for ck in choice_keys:
                inc = ch_label_map.get(ck)
                if not inc:
                    continue
                exc = all_lbls - inc
                c_sc = sum(stmt_scores.get(l, 0.0) for l in inc) - 0.65 * sum(stmt_scores.get(l, 0.0) for l in exc)
                if is_neg:
                    c_sc = -c_sc
                raw_combo[ck] = c_sc
            if raw_combo and evidenced_stmts >= 1:
                mean_c = float(np.mean(list(raw_combo.values())))
                b3.active = True
                b3.quality = 0.86 if evidenced_stmts >= 2 else 0.60
                for ck, val in raw_combo.items():
                    p_bogi = max(-1.0, min(1.0, (val - mean_c) * 0.70))
                    # 근거 진술 부족 시 유도성 무효전력(+jQ_L) 부여해 보수적 제동!
                    q_bogi = 0.12 if evidenced_stmts >= 2 else 0.42
                    b3.phasors[ck] = complex(p_bogi, q_bogi)
                st_sum = ", ".join(f"{k}:{v:+.2f}" for k, v in stmt_scores.items())
                b3.detail_ko = f"<보기> 파동+어근 합주 검증({evidenced_stmts}/{len(lbl_list)}건: {st_sum})"

        # (b) 조건절/예외절 분기 + 최소대립쌍(Minimal Pair) 4층 도트 정비 롤아웃
        #     Stage 1/2 교훈(Combo): B2와 단순 코사인 중복 카운팅을 제거하고,
        #     실제 예외절(`exc_idxs`) 또는 최소대립쌍(토큰 >=45% 공유)이 존재할 때만 구조적 정비 신호를 발광!
        elif (not math_only_choices) and jepa_ready and sent_raw is not None and sent_ctx is not None and ch_mat is not None and c_full_mat is not None:
            exc_idxs = [i for i, s in enumerate(wl_sents) if _EXCEPTION_CLAUSE_RE.search(s)]
            need_struct_trigger = bool(exc_idxs) if cfg.pfc_mode == "combo" else (bool(exc_idxs) or len(wl_sents) >= 3)
            # 최소대립쌍 존재 여부 사전 점검 (예외절 없어도 두 선지가 최소대립쌍이면 B3 발동!)
            if (not need_struct_trigger) and len(expanded_choice_texts) >= 2:
                tok_sets_ch = [set(q9m._tokenize_terms(t.lower())) for t in expanded_choice_texts]
                for a_i in range(len(tok_sets_ch)):
                    for b_i in range(a_i + 1, len(tok_sets_ch)):
                        mn = min(len(tok_sets_ch[a_i]), len(tok_sets_ch[b_i]))
                        if mn >= 2 and (len(tok_sets_ch[a_i] & tok_sets_ch[b_i]) / float(mn)) >= 0.50:
                            need_struct_trigger = True
                            break
                    if need_struct_trigger:
                        break
            if need_struct_trigger:
                real_m = np.real(c_full_mat)
                imag_m = np.imag(c_full_mat)
                cond_w = np.ones((len(wl_sents),), dtype=np.float32)
                if exc_idxs and s_stem is not None:
                    stem_r = np.real(sent_ctx @ np.conj(s_stem))
                    for ei in exc_idxs:
                        if stem_r[ei] >= 0.05:
                            cond_w[ei] = np.float32(1.30)
                w_real = real_m * cond_w[:, None]
                m_peaks = np.max(w_real, axis=0)
                m_troughs = np.min(w_real, axis=0)
                m_net = m_peaks + (m_troughs < -0.22).astype(np.float32) * (0.85 * m_troughs)

                ord_m = np.argsort(m_net) if is_neg else np.argsort(-m_net)
                has_mp_delta = False
                if len(ord_m) >= 2:
                    i0, i1 = int(ord_m[0]), int(ord_m[1])
                    tok0_mp = set(q9m._tokenize_terms(expanded_choice_texts[i0].lower()))
                    tok1_mp = set(q9m._tokenize_terms(expanded_choice_texts[i1].lower()))
                    sh = tok0_mp & tok1_mp
                    u0, u1 = tok0_mp - tok1_mp, tok1_mp - tok0_mp
                    if min(len(tok0_mp), len(tok1_mp)) >= 2 and (len(sh) / float(min(len(tok0_mp), len(tok1_mp)))) >= 0.45 and u0 and u1:
                        act_bi = int(np.argmax([len(sh & ts) for ts in ev_token_sets]))
                        g0 = len(u0 & ev_token_sets[act_bi]) / float(max(1, len(u0)))
                        g1 = len(u1 & ev_token_sets[act_bi]) / float(max(1, len(u1)))
                        r0, r1 = float(w_real[act_bi, i0]), float(w_real[act_bi, i1])
                        delta = 0.38 * (r0 - r1) + 0.28 * (g0 - g1)
                        m_net[i0] += delta
                        m_net[i1] -= delta
                        best_sock_by_choice[choice_keys[i0]] = act_bi
                        best_sock_by_choice[choice_keys[i1]] = act_bi
                        has_mp_delta = True

                m_adj = m_net - np.float32(0.40) * np.mean(m_net)
                # Step 26-A 통제 대조 검증 반영:
                #   - B7(1.38) > B2(1.12) > B3(0.78~0.90) > B6(0.18)의 정밀도 위계는 유지하되,
                #   - B3의 예외절(1.30×) + 최소대립쌍 어휘-파동 재정렬 신호(`m_adj`)와 B2↔B3 불일치 시
                #     역률(Q_clash) 제동 및 보텍스 경보 기능은 온전히 보존한다!
                m_max_pk = float(np.max(m_peaks)) if m_peaks.size else 0.0
                m_snr = max(0.0, min(1.0, (m_max_pk - 0.24) / 0.34)) if (cfg.pfc_mode == "combo" and not has_mp_delta) else 1.0
                if has_mp_delta or m_snr > 0.14:
                    b3.active = True
                    b3.quality = (0.78 if has_mp_delta else 0.66) * (0.50 + 0.50 * m_snr)
                    for idx_c, ck in enumerate(choice_keys):
                        p_m = float(-m_adj[idx_c] if is_neg else m_adj[idx_c]) * (1.05 * (0.45 + 0.55 * m_snr) if cfg.pfc_mode == "combo" else 1.25)
                        s_i = best_sock_by_choice.get(ck, int(np.argmax(w_real[:, idx_c])))
                        q_m = float(imag_m[s_i, idx_c]) * 0.60 + (1.0 - m_snr) * 0.28
                        b3.phasors[ck] = complex(max(-0.92, min(0.92, p_m)), max(-0.82, min(0.82, q_m)))
                    b3.detail_ko = f"4층 도트 조건·예외절 정비 분해({len(exc_idxs)}개 단서절 · 최소대립쌍={'ON' if has_mp_delta else 'OFF'}, SNR={m_snr:.2f})"

        # ==============================================================
        # BOUNCE 2C: B4 (황색광 — 담화·역정의·변별 어근·유의어 v2, 단독 return 금지!)
        #            + B7 (원적외선 — 대백과/기억 전용 근거 공명 점수 분리 측정!)
        # ==============================================================
        b4 = emissions["B4_DISCOURSE_LEX"]
        if not math_only_choices:
            # 1) 선지 간 변별 대조 가중치 (모든 선지 공통 상투어 감쇠, 고유 변별 어근 증폭)
            ch_tok_lists = [[t.lower() for t in q9m._tokenize_terms(ct_e)] for ct_e in expanded_choice_texts]
            term_df: Dict[str, int] = {}
            for ctl in ch_tok_lists:
                for t in set(ctl):
                    term_df[t] = term_df.get(t, 0) + 1
            n_al = max(1, len(choice_keys))
            discrim_w: Dict[str, float] = {}
            for t, df in term_df.items():
                discrim_w[t] = 0.25 if (n_al >= 3 and df / n_al >= 0.60) else (1.45 if df == 1 else 0.90)

            ev_joined_low = " ".join(ev_lows)
            ev_all_toks = {tk for ts in ev_token_sets for tk in ts}
            ev_all_stems = {st for ss in ev_stem_sets for st in ss}
            lex_raw_scores: List[float] = []
            sent_raw_scores: List[float] = []

            # 대백과/기억 전용 문장 인덱스 (B7 순수 지식 공명 분리!)
            know_idxs = [i for i, src in enumerate(wl_sources) if src in ("memory", "encyclopedia")]
            know_sents = [wl_sents[i] for i in know_idxs]
            know_tsets = [ev_token_sets[i] for i in know_idxs]
            know_lows = [ev_lows[i] for i in know_idxs]
            know_stems = [ev_stem_sets[i] for i in know_idxs]
            b7_raw_scores: List[float] = []

            for ck, ct_e, ctl in zip(choice_keys, expanded_choice_texts, ch_tok_lists):
                c_den = max(1.0, sum(discrim_w.get(t, 1.0) for t in ctl))
                lh = 0.0
                for t in ctl:
                    t_st = q9m._light_stem_en(t) if (t.isascii() and len(t) >= 5) else ""
                    if t in ev_joined_low or (t_st and t_st in ev_all_stems):
                        lh += discrim_w.get(t, 1.0)
                    elif self.q9_branch.synonym_lexicon is not None and (
                        self.q9_branch.synonym_lexicon.matches_synonym_in_set(t, ev_all_toks, ev_all_stems)
                    ):
                        lh += 0.72 * discrim_w.get(t, 1.0)
                lex_sup = min(1.0, lh / c_den)
                sent_sc, _, _ = q9m._score_proposition_against_sentences(
                    ct_e,
                    wl_sents,
                    ev_token_sets,
                    ev_lows,
                    focus_terms=focus_terms,
                    token_weights=discrim_w,
                    ev_stem_sets=ev_stem_sets,
                    synonym_lexicon=self.q9_branch.synonym_lexicon,
                )
                lex_raw_scores.append(lex_sup)
                sent_raw_scores.append(sent_sc)

                # B7 원적외선: 패러데이 격리된 질문-근거 백과/기억 공명 (자기-에코 0%!)
                if know_sents:
                    k_sc, _, _ = q9m._score_proposition_against_sentences(
                        ct_e,
                        know_sents,
                        know_tsets,
                        know_lows,
                        focus_terms=focus_terms,
                        token_weights=discrim_w,
                        ev_stem_sets=know_stems,
                        synonym_lexicon=self.q9_branch.synonym_lexicon,
                    )
                    b7_raw_scores.append(k_sc)
                else:
                    b7_raw_scores.append(0.0)

            # B4 황색광: 문장 극성 정렬은 유효분(P), 문맥 없는 단순 단어 복붙 초과분은 용량성 무효분(-jQ_C)!
            comb_b4 = [
                (s_sc if s_sc < -0.25 else (0.64 * max(0.0, s_sc) + 0.36 * l_sup))
                for l_sup, s_sc in zip(lex_raw_scores, sent_raw_scores)
            ]
            mean_b4 = float(np.mean(comb_b4))
            max_b4 = max(comb_b4) if comb_b4 else 0.0
            b4_snr = max(0.0, min(1.0, (max_b4 - 0.14) / 0.38)) if cfg.pfc_mode == "combo" else 1.0
            b4.active = (b4_snr > 0.10) if cfg.pfc_mode == "combo" else any(abs(v) > 0.08 for v in comb_b4)
            b4.quality = (0.64 if len(embedded_passage) >= 350 else 0.72) * (0.45 + 0.55 * b4_snr)
            for ck, cb, l_sup, s_sc in zip(choice_keys, comb_b4, lex_raw_scores, sent_raw_scores):
                p_b4 = ((mean_b4 - cb) if is_neg else (cb - mean_b4)) * (1.20 * b4_snr if cfg.pfc_mode == "combo" else 1.35)
                # 핵심 교류 물리: 단어만 겹치고(lex_sup) 문맥 극성(sent_sc)이 낮으면 용량성 무효전력(-jQ_C) 증가!
                surface_excess = max(0.0, l_sup - max(0.0, s_sc))
                q_cap = -min(0.85, surface_excess * 1.15)
                b4.phasors[ck] = complex(max(-1.0, min(1.0, p_b4)), q_cap)

            # 기존 담화·역정의·2-홉 엔진도 단독 return 대신 B4/B7 파동 보강으로 편입!
            try:
                self.q9_branch.discourse_encoder.sync(
                    shelf=self.q9_branch.shelf,
                    synonym_lexicon=self.q9_branch.synonym_lexicon,
                    anchor_kernel=self.q9_branch.anchor_kernel,
                )
                disc_res = self.q9_branch.discourse_encoder.score_focused_passage_reading_mcq(
                    question_text=cleaned_q,
                    choices=alive_choices,
                    is_neg=is_neg,
                )
                if disc_res is not None and str(disc_res.get("choice_key") or "") in key_to_text:
                    dck = str(disc_res["choice_key"])
                    d_conf = float(disc_res.get("confidence", 0.72))
                    b4.active = True
                    b4.quality = max(b4.quality, 0.84)
                    d_boost = 0.88 * d_conf if cfg.pfc_mode == "combo" else 0.45 * d_conf
                    b4.phasors[dck] = b4.phasors.get(dck, 0j) + complex(d_boost, -0.04)
                    b4.detail_ko = f"담화·초점창({disc_res.get('method_tag', 'DISCOURSE')})"

                rev_res = self.q9_branch.discourse_encoder.score_reverse_definition_and_2hop_mcq(
                    question_text=cleaned_q,
                    choices=alive_choices,
                    is_neg=is_neg,
                )
                if rev_res is not None and str(rev_res.get("choice_key") or "") in key_to_text:
                    rck = str(rev_res["choice_key"])
                    r_conf = float(rev_res.get("confidence", 0.80))
                    b7.active = True
                    b7.quality = max(b7.quality, 0.92)
                    r_boost = 1.15 * r_conf if cfg.pfc_mode == "combo" else 0.68 * r_conf
                    b7.phasors[rck] = b7.phasors.get(rck, 0j) + complex(r_boost, 0.03)
                    b7.detail_ko = f"역정의·2홉 대백과({rev_res.get('method_tag', 'REVERSE_DEF')})"
            except Exception:
                pass

            # B7 원적외선: 기억/백과 직접 공명 합산
            if know_sents and any(abs(v) > 0.08 for v in b7_raw_scores):
                mean_k = float(np.mean(b7_raw_scores))
                b7.active = True
                b7.quality = max(b7.quality, 0.80)
                for ck, kv in zip(choice_keys, b7_raw_scores):
                    pk = (mean_k - kv) if is_neg else (kv - mean_k)
                    b7.phasors[ck] = b7.phasors.get(ck, 0j) + complex(max(-0.85, min(0.85, pk * 1.25)), 0.06)
                if not b7.detail_ko:
                    b7.detail_ko = f".helixmem({bounce1_counts['memory']}문장)+410k 대백과({bounce1_counts['encyclopedia']}문장)"

            if not b4.detail_ko and b4.active:
                b4.detail_ko = "변별 어근·유의어 v2 극성 대조"

        # ==============================================================
        # BOUNCE 2D: B1 (자외선 UV 하향 억제 브레이크 — 10대 논리오류 + 소크라테스 6단계 반례!)
        #            기존 0회 → 모든 상위 후보에 100% 상시 작동!
        # ==============================================================
        b1 = emissions["B1_FALLACY_SOC"]
        b1.quality = 0.90
        # 1) 10대 논리오류 감별 (상위 흥분 후보 및 전 선지 빠른 구조+파동 감사)
        if self.logic_engine is not None and not math_only_choices:
            ref_anchor = (embedded_passage or cleaned_q)[:360]
            fallacy_hits_total = 0
            for ck, ct in zip(choice_keys, choice_texts):
                # 선지 문장이 명제 길이를 가질 때 논리오류 감사 (`D139_clean`)
                if len(ct) < 8:
                    continue
                try:
                    aud = self.logic_engine.audit_argument(ct, reference_anchor=ref_anchor)
                    if aud.fallacies:
                        f_ids = [f.fallacy_id for f in aud.fallacies]
                        # 부정형 질문("옳지 않은 것은?")에서는 오류를 범한 선지가 오히려 정답(+)일 수 있음!
                        if is_neg:
                            b1.phasors[ck] = b1.phasors.get(ck, 0j) + complex(0.45 * min(2, len(f_ids)), 0.05)
                        else:
                            b1.phasors[ck] = b1.phasors.get(ck, 0j) + complex(-0.62 * min(2, len(f_ids)), 0.25)
                            b1.ultrametric_vetoes.setdefault(ck, []).extend(f_ids)
                        b1.active = True
                        fallacy_hits_total += len(f_ids)
                except Exception:
                    pass
            if fallacy_hits_total > 0:
                b1.detail_ko = f"10대 논리오류 감별 {fallacy_hits_total}건"

        # 2) 잠정 1·2위 후보에 대한 소크라테스 6단계 반례(Elenchus) 하향 검수 (공유 파동 재사용 — 재인코딩 0회!)
        prelim_trans = OpticalPrismFilter.compute_transmittance(
            question_text=cleaned_q,
            passage_text=embedded_passage,
            has_choices=True,
            has_math_cue=has_math_cue,
            math_only_choices=math_only_choices,
            has_bogi=(bogi_parsed is not None),
            has_exception_cue=has_exception_cue,
            has_code_cue=has_code_cue,
            has_ethics_cue=has_ethics_cue,
            has_encyclopedia_hits=bool(encyc_sents or b7.active),
            jepa_available=jepa_ready,
            is_neg=is_neg,
            config=cfg,
        )
        prelim_scores: List[Tuple[float, str]] = []
        for ck in choice_keys:
            sc_p = 0.0
            for b_id in ("B0_RULE_PHIL", "B2_JEPA_CORTEX", "B3_DOT_MECHANIC", "B4_DISCOURSE_LEX", "B5_GEO_MATH_SCI", "B6_WORLD_MODEL", "B7_MEMORY_ENCYC"):
                em = emissions[b_id]
                if em.active and ck in em.phasors:
                    sc_p += prelim_trans[b_id] * em.quality * float(em.phasors[ck].real)
            prelim_scores.append((sc_p, ck))
        prelim_scores.sort(key=lambda x: x[0], reverse=True)

        if (
            jepa_ready
            and sent_raw is not None
            and sent_ctx is not None
            and s_doc is not None
            and len(prelim_scores) >= 2
            and not math_only_choices
        ):
            top_ck = prelim_scores[0][1]
            sec_ck = prelim_scores[1][1]
            top_margin_pre = float(prelim_scores[0][0] - prelim_scores[1][0])
            sent_blend = (np.float32(0.55) * sent_raw + np.float32(0.45) * sent_ctx).astype(np.complex64)
            s_nrm = np.sqrt(np.sum(np.abs(sent_blend) ** 2, axis=-1, keepdims=True) + np.float32(1e-8))
            sent_blend = (sent_blend / s_nrm).astype(np.complex64)
            try:
                soc_aud = self.q9_branch.socratic_engine.audit_candidate(
                    question_text=stem_str,
                    passage_text=" ".join(wl_sents),
                    choices=alive_choices,
                    proposed_key=top_ck,
                    proposed_text=key_to_text[top_ck],
                    proposed_confidence=max(0.45, min(0.90, 0.55 + max(0.0, top_margin_pre))),
                    is_neg=is_neg,
                    runner_up_key=sec_ck,
                    runner_up_text=key_to_text[sec_ck],
                    score_margin=max(0.01, top_margin_pre),
                    precomputed_passage=(sent_blend, s_doc),
                    anchor_socket_idx=best_sock_by_choice.get(top_ck),
                )
                b1.active = True
                # Step 29 아군 오사 방지: 독립 고신뢰 2대역(B2+B7 또는 B5)이 1위에 합의한 경우 소크라테스 단독 거부를 부드럽게 완충!
                b5_em = emissions["B5_GEO_MATH_SCI"]
                b7_em = emissions["B7_MEMORY_ENCYC"]
                strong_consensus = (
                    (b5_em.active and b5_em.quality >= 0.85 and float(b5_em.phasors.get(top_ck, 0j).real) > 0.25)
                    or (
                        b2.active and b7_em.active
                        and float(b2.phasors.get(top_ck, 0j).real) > 0.12
                        and float(b7_em.phasors.get(top_ck, 0j).real) > 0.12
                    )
                )
                if soc_aud.verdict == "CONFIRMED":
                    # 소크라테스 반례 검증 통과 -> 약한 동위상 공진 보강!
                    b1.phasors[top_ck] = b1.phasors.get(top_ck, 0j) + complex(0.24, -0.04)
                elif soc_aud.verdict == "REVISED_TO_ALT" and soc_aud.final_choice_key in key_to_text:
                    if strong_consensus:
                        socratic_veto_moderated = True
                        b1.phasors[top_ck] = b1.phasors.get(top_ck, 0j) + complex(-0.18, 0.18)
                    else:
                        # 반례에 걸려 2위로 교정 -> 1위에 180° ANC 역위상 상쇄, 2위에 보강!
                        b1.phasors[top_ck] = b1.phasors.get(top_ck, 0j) + complex(-0.68, 0.30)
                        b1.ultrametric_vetoes.setdefault(top_ck, []).append("SOCRATIC_ELENCHUS_REVISED")
                        alt_k = str(soc_aud.final_choice_key)
                        b1.phasors[alt_k] = b1.phasors.get(alt_k, 0j) + complex(0.42, 0.04)
                        self.uv_veto_count += 1
                elif soc_aud.verdict == "HONEST_ABSTAIN" and not soc_aud.elenchus_passed:
                    if strong_consensus:
                        socratic_veto_moderated = True
                        b1.phasors[top_ck] = b1.phasors.get(top_ck, 0j) + complex(-0.20, 0.22)
                    else:
                        # Elenchus 반사실 역전 실패 -> 강한 180° 하향 억제 브레이크!
                        b1.phasors[top_ck] = b1.phasors.get(top_ck, 0j) + complex(-0.78, 0.38)
                        b1.ultrametric_vetoes.setdefault(top_ck, []).append("SOCRATIC_ELENCHUS_FAILED")
                        self.uv_veto_count += 1
                soc_note = f"소크라테스[{soc_aud.verdict}]"
                b1.detail_ko = f"{b1.detail_ko} · {soc_note}".strip(" ·")
            except Exception:
                pass

        # ==============================================================
        # BOUNCE 3: 프리즘 투과 + 교류 복소전력(S = P + jQ) + 역률(cos θ) + LC 역률 보상(PFC)
        # ==============================================================
        trans = prelim_trans
        # Step 29 아군 오사 방지 (`CSAT-LAW-008` 교훈): 고신뢰 B5 형식 사례 공리(`quality>=0.85`, 92.3% 정확도!) 활성 시
        # 비형식 백과(B7)가 신경망(B2) 동의 없이 B5를 덮어쓰는 아군 오사를 원천 차단!
        b5_protect = emissions["B5_GEO_MATH_SCI"]
        b7_protect = emissions["B7_MEMORY_ENCYC"]
        if b5_protect.active and b5_protect.quality >= 0.85 and b5_protect.phasors and b7_protect.active and b7_protect.phasors:
            b5_top_ck = max(b5_protect.phasors.items(), key=lambda kv: float(kv[1].real))[0]
            b7_top_ck = max(b7_protect.phasors.items(), key=lambda kv: float(kv[1].real))[0]
            b5_top_val = float(b5_protect.phasors[b5_top_ck].real)
            b2_on_b7 = float(b2.phasors.get(b7_top_ck, 0j).real) if b2.active else 0.0
            if b5_top_val >= 0.55 and b7_top_ck != b5_top_ck and b2_on_b7 <= 0.05:
                trans = dict(trans)
                trans["B5_GEO_MATH_SCI"] = max(float(trans.get("B5_GEO_MATH_SCI", 0.20)), 0.36)
                trans["B7_MEMORY_ENCYC"] = min(float(trans.get("B7_MEMORY_ENCYC", 0.30)), 0.14)
                formal_protection_applied = True
        candidates_metrics: List[CandidatePowerMetrics] = []
        participating: List[str] = [b_id for b_id in BAND_IDS if emissions[b_id].active]
        for b_id in participating:
            self.band_fire_counts[b_id] += 1

        # 복소 어드미턴스 Y_b = G_b + j(B_C - B_L)로 각 후보의 S(c) = P(c) + jQ(c) 합주!
        vortex_by_ck: Dict[str, float] = {}
        use_nlf_bus = bool(getattr(cfg, "nonlinear_optical_fusion", False))
        for ck, ct in zip(choice_keys, choice_texts):
            total_P = 0.0
            total_Q = 0.0
            uv_pen = 0.0
            spec_support = 0.0
            active_b_cnt = 0
            per_b_P: Dict[str, float] = {}
            per_b_Q: Dict[str, float] = {}
            ultra_viols: List[str] = []

            for b_id in BAND_IDS:
                em = emissions[b_id]
                if not em.active:
                    continue
                if ck in em.ultrametric_vetoes:
                    ultra_viols.extend(em.ultrametric_vetoes[ck])
                if ck not in em.phasors:
                    continue

                z_bc = em.phasors[ck]
                G_b = float(trans[b_id] * em.quality)  # 컨덕턴스 (유효 통로)
                role = BAND_META[b_id]["role"]

                # 서셉턴스 B_b = B_C - B_L (전기공학 LC 역률 제어!)
                if role == "INHIBITORY_TOP_DOWN":
                    # UV 대역: 음수 실수부는 하향 억제 브레이크(180° ANC), 양수 실수부는 검증 통과 보강!
                    if z_bc.real < 0.0:
                        w_uv = cfg.uv_fallacy_veto_weight if b_id == "B0_RULE_PHIL" else cfg.uv_socratic_veto_weight
                        pen = w_uv * abs(float(z_bc.real))
                        uv_pen += pen
                        total_P -= pen
                        total_Q += float(cfg.inductive_L * abs(float(z_bc.imag) + 0.15))  # 유도성 제동(+jQ_L)
                        per_b_P[b_id] = -pen
                        per_b_Q[b_id] = float(cfg.inductive_L * abs(float(z_bc.imag) + 0.15))
                    else:
                        dP = G_b * float(z_bc.real) * 1.4
                        total_P += dP
                        per_b_P[b_id] = dP
                        per_b_Q[b_id] = 0.0
                        if dP > 0.02:
                            spec_support += 0.45
                            active_b_cnt += 1
                else:
                    # 흥분 대역 (Blue/Green/Yellow/NIR/FIR)
                    # 복소 어드미턴스 적용: (G_b + j B_b) * (P_in + j Q_in)
                    #   B_b > 0: 용량성(탐색), B_b < 0: 유도성(보수 관성)
                    if role == "EXCITATORY_SURFACE":
                        # B4 표면 어휘: 용량성 무효분(-jQ_C)을 정직하게 유지해 단독 과흥분 시 역률 하락 유도!
                        B_b = float(cfg.capacitive_C - cfg.inductive_L) * 0.45
                    elif role == "EXCITATORY_FORMAL":
                        B_b = 0.0  # 정밀 수리/형식 대역은 순수 저항성(역률 ~ 1.0)!
                    else:
                        B_b = float(cfg.capacitive_C - cfg.inductive_L) * 0.25

                    # 유효전력 P 및 무효전력 Q 계산 (단, 부호 보존을 위해 실수부는 G_b 중심)
                    dP = G_b * float(z_bc.real) * 2.60
                    dQ = G_b * float(z_bc.imag) * 2.20 + B_b * abs(float(z_bc.real)) * 0.65
                    # 2개 이상 독립 대역이 같은 방향으로 공명할 때 Combo 모드에서는 LC 공진 역률 보상(Q 상쇄)!
                    total_P += dP
                    total_Q += dQ
                    per_b_P[b_id] = dP
                    per_b_Q[b_id] = dQ
                    if dP > 0.025:
                        # Step 26-A: B2와 상관된 비-<보기> B3 차분 보조 대역은 독립 2번째 대역(pfc_cancel)으로 이중 산입 금지!
                        is_corr_b3 = bool(b_id == "B3_DOT_MECHANIC" and em.extra_meta.get("correlated_with_b2", False))
                        if role == "EXCITATORY_FORMAL" and em.quality >= 0.90 and dP > 0.15:
                            spec_support += 1.50
                            active_b_cnt += 1
                        elif b_id == "B7_MEMORY_ENCYC" and em.quality >= 0.85 and dP > 0.18:
                            # 실전 단독 67.4% · 역정의 92% 신뢰 백과/기억 대역은 독립 정보 하한 충족!
                            spec_support += 1.25
                            active_b_cnt += 1
                        elif is_corr_b3:
                            spec_support += 0.30
                        elif role == "EXCITATORY_SURFACE":
                            spec_support += 0.70
                            active_b_cnt += 1
                        else:
                            spec_support += 1.00
                            active_b_cnt += 1

            # Stage 1/2 물리 핵심 발견 (Combo): 진짜 교류 무효전력 Q = 파동 직교성분 + 교차-대역 위상 충돌(Q_clash) + 저SNR 잡음(Q_noise)!
            #   - 서로 다른 대역(예: B7 대백과 vs B2 Wave-JEPA vs B4 담화)이 같은 선지에 합의하면 Q_clash ≈ 0 -> 역률 PF → 1.0!
            #   - 한 대역은 지지(+)하고 다른 대역이 반대(-)하거나 다른 선지를 1위로 밀면 순환 무효전류 Q_clash 증가 -> 역률 PF 급감!
            if cfg.pfc_mode == "combo":
                band_p_vals = [v for b_id, v in per_b_P.items() if b_id not in ("B0_RULE_PHIL", "B1_FALLACY_SOC")]
                oppose_mag = sum(abs(v) for v in band_p_vals if v < -0.02)
                # 타 선지가 특정 대역에서 더 강한 지지를 받고 있는지(대역 간 표 갈림) 측정!
                # Step 26-A: B2와 상관된 차분 B3는 Q_clash 이중 감산 제외!
                band_winner_disagree = 0.0
                for b_id in ("B2_JEPA_CORTEX", "B3_DOT_MECHANIC", "B4_DISCOURSE_LEX", "B5_GEO_MATH_SCI", "B6_WORLD_MODEL", "B7_MEMORY_ENCYC"):
                    em_chk = emissions[b_id]
                    if not em_chk.active or not em_chk.phasors:
                        continue
                    if b_id == "B3_DOT_MECHANIC" and em_chk.extra_meta.get("correlated_with_b2", False):
                        continue
                    best_b_p = max(float(z.real) for z in em_chk.phasors.values())
                    my_b_p = float(em_chk.phasors.get(ck, 0j).real)
                    if best_b_p > 0.14 and (best_b_p - my_b_p) > 0.12:
                        band_winner_disagree += trans[b_id] * em_chk.quality * (best_b_p - my_b_p) * 1.50
                q_clash = oppose_mag * 0.90 + band_winner_disagree
                q_floor = max(0.0, 0.24 - max(0.0, total_P)) * 0.85
                # 부호 보존: 유도성(+Q) 충돌/보수 저항으로 합산, 다대역 동위상 합의 시 LC 공진 상쇄!
                if active_b_cnt >= 2 and oppose_mag < 0.04 and band_winner_disagree < 0.05 and total_P > 0.22:
                    pfc_cancel = min(0.75, 0.35 * float(active_b_cnt - 1))
                    total_Q = (total_Q + q_floor) * (1.0 - pfc_cancel)
                else:
                    total_Q = total_Q + q_clash + q_floor
            elif cfg.pfc_mode == "combo" and active_b_cnt >= 2 and total_P > 0.0:
                pfc_cancel = min(0.65, 0.28 * float(active_b_cnt - 1))
                total_Q = total_Q * (1.0 - pfc_cancel)

            # Step 21-C: Bargmann 기하 위상 소용돌이 모순 센서 (3대역 폐루프 허수 면적 경보!)
            if use_nlf_bus:
                v_mag = self.nonlinear_fusion.compute_candidate_vortex(emissions, ck)
                vortex_by_ck[ck] = v_mag
                if v_mag >= self.nonlinear_fusion.config.vortex_alert_threshold:
                    total_Q += self.nonlinear_fusion.config.vortex_q_weight * v_mag
                    self.vortex_alert_count += 1

            apparent_S = math.hypot(total_P, total_Q)
            pf_cos = float(total_P / (apparent_S + 1e-8)) if apparent_S > 1e-6 else 0.0
            phase_deg = math.degrees(math.atan2(total_Q, total_P)) if apparent_S > 1e-6 else 90.0

            # 실효 판정 점수: 유효전력 P × 역률 보정(PF^α) — 저역률(대역 충돌/잡음 과다) 후보 자동 감쇠!
            pf_alpha = 0.55 if cfg.pfc_mode == "balanced" else (0.20 if cfg.pfc_mode == "aggressive" else 0.52)
            if total_P >= 0.0:
                eff_score = total_P * (max(0.05, pf_cos) ** pf_alpha)
            else:
                eff_score = total_P  # 음수(상쇄)는 그대로 감점 유지

            # 이산(Ultrametric) 위반 페널티 (전면풀이에서도 논리오류 후보를 하위로 밀어냄!)
            if ultra_viols:
                eff_score -= (0.45 if cfg.uv_hard_ultrametric_veto else 0.22) * float(len(ultra_viols))

            candidates_metrics.append(
                CandidatePowerMetrics(
                    choice_key=ck,
                    choice_text=ct,
                    active_power_P=total_P,
                    reactive_power_Q=total_Q,
                    apparent_power_S=apparent_S,
                    power_factor_cos=pf_cos,
                    phase_angle_deg=phase_deg,
                    effective_score=eff_score,
                    uv_brake_penalty=uv_pen,
                    spectral_support=spec_support,
                    active_band_count=active_b_cnt,
                    ultrametric_violations=ultra_viols,
                    per_band_active=per_b_P,
                    per_band_reactive=per_b_Q,
                )
            )

        candidates_metrics.sort(key=lambda m: (m.effective_score, m.active_power_P, m.power_factor_cos), reverse=True)
        win = candidates_metrics[0]
        sec = candidates_metrics[1] if len(candidates_metrics) >= 2 else None
        margin = float(win.effective_score - (sec.effective_score if sec is not None else 0.0))

        # Step 21-C: T3-A 동적 내부 사고 시간 τ 전환 & 역문제 식별성 능동 관점 전환!
        if (
            use_nlf_bus
            and getattr(cfg, "dynamic_tau_viewpoints", True)
            and sec is not None
            and jepa_ready
            and sent_ctx is not None
            and not math_only_choices
        ):
            win_vortex = float(vortex_by_ck.get(win.choice_key, 0.0))
            tau_res = self.nonlinear_fusion.run_dynamic_tau_viewpoint_probe(
                top_key=win.choice_key,
                sec_key=sec.choice_key,
                top_text=win.choice_text,
                sec_text=sec.choice_text,
                top_eff_score=win.effective_score,
                top_margin=margin,
                top_pf=win.power_factor_cos,
                top_vortex=win_vortex,
                wl_sents=wl_sents,
                sent_ctx=sent_ctx,
                jepa=jepa,
                is_neg=is_neg,
            )
            nf_telemetry["tau_probe"] = tau_res
            tau_used = int(tau_res.get("tau_steps_used", 0))
            if tau_used == 1:
                self.tau1_trigger_count += 1
            elif tau_used >= 2:
                self.tau2_trigger_count += 1
            if tau_used > 0:
                pf_alpha_tau = 0.55 if cfg.pfc_mode == "balanced" else (0.20 if cfg.pfc_mode == "aggressive" else 0.52)
                for cand_m in (win, sec):
                    dp_t = float(tau_res["delta_p"].get(cand_m.choice_key, 0.0))
                    dq_t = float(tau_res["delta_q"].get(cand_m.choice_key, 0.0))
                    if abs(dp_t) > 1e-6 or abs(dq_t) > 1e-6:
                        cand_m.active_power_P += dp_t
                        cand_m.reactive_power_Q = max(0.0, cand_m.reactive_power_Q + dq_t)
                        cand_m.apparent_power_S = math.hypot(cand_m.active_power_P, cand_m.reactive_power_Q)
                        cand_m.power_factor_cos = (
                            float(cand_m.active_power_P / (cand_m.apparent_power_S + 1e-8))
                            if cand_m.apparent_power_S > 1e-6
                            else 0.0
                        )
                        cand_m.phase_angle_deg = (
                            math.degrees(math.atan2(cand_m.reactive_power_Q, cand_m.active_power_P))
                            if cand_m.apparent_power_S > 1e-6
                            else 90.0
                        )
                        if cand_m.active_power_P >= 0.0:
                            eff_new = cand_m.active_power_P * (max(0.05, cand_m.power_factor_cos) ** pf_alpha_tau)
                        else:
                            eff_new = cand_m.active_power_P
                        if cand_m.ultrametric_violations:
                            eff_new -= (0.45 if cfg.uv_hard_ultrametric_veto else 0.22) * float(len(cand_m.ultrametric_violations))
                        cand_m.effective_score = eff_new
                candidates_metrics.sort(key=lambda m: (m.effective_score, m.active_power_P, m.power_factor_cos), reverse=True)
                win = candidates_metrics[0]
                sec = candidates_metrics[1] if len(candidates_metrics) >= 2 else None
                margin = float(win.effective_score - (sec.effective_score if sec is not None else 0.0))

        # ==============================================================
        # ATG 이중 자 판정관 (Two-Ruler Gate: 연속 Archimedean × 이산 Ultrametric + 정보 하한)
        # ==============================================================
        abstain_reasons: List[str] = []

        # 제1 자 (Archimedean 연속 유효전력 + 마진 + 역률 — Step 21-C 시 off_diag/bg_sigma 정규화 적응 바닥!)
        if use_nlf_bus:
            win_vortex_final = float(vortex_by_ck.get(win.choice_key, 0.0))
            eff_min_power, adapt_meta = self.nonlinear_fusion.compute_adaptive_active_power_floor(
                cfg.honest_min_active_power,
                bus_bg_sigma=bus_bg_sigma,
                winner_pf=win.power_factor_cos,
                winner_margin=margin,
                z_snr_val=z_snr_val,
                z_gap_val=z_gap_val,
                vortex_mag=win_vortex_final,
            )
            nf_telemetry["adaptive_floor"] = adapt_meta
            nf_telemetry["winner_vortex"] = round(win_vortex_final, 4)
        else:
            eff_min_power = float(cfg.honest_min_active_power)

        if win.effective_score < eff_min_power:
            abstain_reasons.append(f"유효전력 미달({win.effective_score:.2f}<{eff_min_power:.2f})")
        if sec is not None and margin < cfg.honest_min_margin:
            abstain_reasons.append(f"간섭 마진 부족({margin:.3f}<{cfg.honest_min_margin:.3f})")
        if win.power_factor_cos < cfg.honest_min_power_factor:
            abstain_reasons.append(f"저역률 환각 차단(PF={win.power_factor_cos:.2f}<{cfg.honest_min_power_factor:.2f})")

        # 제2 자 (Ultrametric 이산 논리오류·S0 윤리·소크라테스 반례 위반)
        if cfg.uv_hard_ultrametric_veto and win.ultrametric_violations:
            abstain_reasons.append(f"이산 UV 위반({','.join(win.ultrametric_violations[:2])})")

        # 제3 기준 (ATG 정보 공유 비용 하한 — 활성 독립 스펙트럼 차수!)
        if win.spectral_support < cfg.honest_min_spectral_support:
            abstain_reasons.append(f"정보 하한 미달(support={win.spectral_support:.2f}<{cfg.honest_min_spectral_support:.2f})")

        # Step 26-A (X-Ray 처방 #2 안전 방화벽): 순수 수리 선택지(math_only_choices)에서 B5가 미해결인 경우,
        # Force 모드에서는 B2 신경망 추론 결과를 그대로 활용하되, Honest 모드에서는 극고신뢰(P>=0.38, margin>=0.14, PF>=0.78)만 허용해
        # 수학 문항 환각 오답을 원천 차단!
        if math_only_choices and (not b5.active):
            if win.effective_score < max(eff_min_power, 0.38) or margin < max(cfg.honest_min_margin, 0.14) or win.power_factor_cos < max(cfg.honest_min_power_factor, 0.78):
                abstain_reasons.append(f"수리 B5 미해결·B2 고신뢰 미달(P={win.effective_score:.2f}, m={margin:.2f}, PF={win.power_factor_cos:.2f})")

        two_ruler_ok = (len(abstain_reasons) == 0)

        # Step 29: 파동 고유수용감각 활력 진단(WaveVitalsSnapshot) 산출 (< 0.2ms, 0-BP)
        est_in_toks = max(1, len(cleaned_q.split()))
        vitals_snap = self.proprioception.diagnose_session(
            cortex=jepa,
            input_tokens=est_in_toks,
            sanitize_stats=san_stats,
            choice_waves=cav_waves_for_vitals,
            self_focus_zoomed=self_focus_zoomed,
            formal_protection_applied=formal_protection_applied,
            socratic_veto_moderated=socratic_veto_moderated,
        )
        vitals_dict = vitals_snap.to_dict()

        if two_ruler_ok or force_attempt:
            conf = (
                min(0.95, 0.56 + min(0.22, max(0.0, win.effective_score) * 0.42) + min(0.14, max(0.0, margin) * 1.10) + 0.05 * max(0.0, win.power_factor_cos))
                if two_ruler_ok
                else round(min(0.49, max(0.15, 0.24 + max(0.0, win.effective_score) * 0.35 + max(0.0, margin) * 0.40)), 3)
            )
            dominant_b = max(win.per_band_active.items(), key=lambda kv: kv[1])[0] if win.per_band_active else "WHITE_LIGHT"
            src_tag = (
                f"WHITE_LIGHT_PRISM::{dominant_b}"
                if two_ruler_ok
                else f"FORCE_WHITE_LIGHT_PRISM::{dominant_b}"
            )
            band_str = "+".join(b.split("_")[0] for b in participating[:5])
            ev_txt = (
                f"[백색광 합주({band_str}) · PFC={cfg.pfc_mode}] 선지 {win.choice_key} "
                f"(P={win.active_power_P:+.2f}, Q={win.reactive_power_Q:+.2f}, PF={win.power_factor_cos:.2f}, "
                f"margin={margin:+.3f}, support={win.spectral_support:.1f})"
            )
            if not two_ruler_ok:
                ev_txt = f"[전면풀이·저신뢰] {ev_txt} [정직기권 사유: {'; '.join(abstain_reasons[:2])}]"

            rep = WhiteLightReport(
                status="ANSWER",
                answer=win.choice_text,
                choice_key=win.choice_key,
                confidence=float(conf),
                source_tag=src_tag,
                evidence_ko=ev_txt,
                margin=margin,
                self_pilot_phase_deg=0.0,
                self_pilot_snr=self_pilot_snr,
                winner_active_power_P=win.active_power_P,
                winner_reactive_power_Q=win.reactive_power_Q,
                winner_apparent_power_S=win.apparent_power_S,
                winner_power_factor_cos=win.power_factor_cos,
                winner_phase_angle_deg=win.phase_angle_deg,
                winner_spectral_support=win.spectral_support,
                laser_lock_triggered=False,
                laser_lock_band=None,
                laser_lock_broken_by_uv=bool(locked_emission is not None),
                two_ruler_passed=two_ruler_ok,
                abstain_reason="" if two_ruler_ok else "; ".join(abstain_reasons),
                prism_transmittance=trans,
                spectrum_bands=self._serialize_bands(emissions, trans, win.choice_key),
                ranked_candidates=candidates_metrics,
                participating_bands=participating,
                bounce1_evidence_counts=bounce1_counts,
                rule_summary_ko=rule_summary_ko,
                world_model_domain=world_domain or ("bogi_combo" if bogi_parsed else "prose_reasoning"),
                config_snapshot=cfg.to_dict(),
                nonlinear_fusion_telemetry=nf_telemetry,
                wave_vitals=vitals_dict,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.last_report = rep
            return rep

        # 정직 기권 (환각 차단!)
        self.two_ruler_abstain_count += 1
        rep_abs = WhiteLightReport(
            status="ASK_EXTERNAL",
            answer=None,
            choice_key=None,
            confidence=0.0,
            source_tag="WHITE_LIGHT_ABSTAIN_TWO_RULER",
            evidence_ko=f"[백색광 이중 자 정직 기권] {'; '.join(abstain_reasons)} (최상위 후보 {win.choice_key}: P={win.active_power_P:+.2f}, PF={win.power_factor_cos:.2f})",
            margin=margin,
            self_pilot_phase_deg=0.0,
            self_pilot_snr=self_pilot_snr,
            winner_active_power_P=win.active_power_P,
            winner_reactive_power_Q=win.reactive_power_Q,
            winner_apparent_power_S=win.apparent_power_S,
            winner_power_factor_cos=win.power_factor_cos,
            winner_phase_angle_deg=win.phase_angle_deg,
            winner_spectral_support=win.spectral_support,
            laser_lock_triggered=False,
            laser_lock_band=None,
            laser_lock_broken_by_uv=bool(locked_emission is not None),
            two_ruler_passed=False,
            abstain_reason="; ".join(abstain_reasons),
            prism_transmittance=trans,
            spectrum_bands=self._serialize_bands(emissions, trans, win.choice_key),
            ranked_candidates=candidates_metrics,
            participating_bands=participating,
            bounce1_evidence_counts=bounce1_counts,
            rule_summary_ko=rule_summary_ko,
            world_model_domain=world_domain or "prose_reasoning",
            config_snapshot=cfg.to_dict(),
            nonlinear_fusion_telemetry=nf_telemetry,
            wave_vitals=vitals_dict,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
        self.last_report = rep_abs
        return rep_abs

    # ------------------------------------------------------------------
    # 핵심 경로 B: 일반 대화 · 코딩 · 과학 · 윤리 비객관식 범용 합주 (`process_general`)
    # ------------------------------------------------------------------
    def process_general(
        self,
        *,
        scope: str,
        entity: str,
        relation: str,
        question_text: str,
        math_spec: Optional[Dict[str, Any]] = None,
    ) -> WhiteLightReport:
        """선택지가 없는 일상 대화·코딩·과학·윤리 질의에서도 8대역 백색광-프리즘-역률 합주를 실행한다 (`D139_clean`)."""
        t0 = time.perf_counter()
        self.total_sessions += 1
        cfg = self.config
        from . import q9_branch as q9m

        cleaned_q = q9m._clean_question_stem(question_text)
        has_math_cue = q9m._has_explicit_math_cue(cleaned_q, math_spec=math_spec) or bool(_MATH_OR_UNIT_CUE_RE.search(cleaned_q))
        has_code_cue = bool(_CODE_CUE_RE.search(cleaned_q))
        has_ethics_cue = bool(_ETHICS_RULE_CUE_RE.search(cleaned_q))
        jepa = getattr(self.q9_branch, "signal_wave_jepa", None)
        jepa_ready = bool(jepa is not None and getattr(jepa, "frozen", False) and getattr(jepa, "train_steps", 0) > 0)
        self_pilot_snr = self._read_self_pilot_snr()

        emissions: Dict[str, SpectralBandEmission] = {b_id: SpectralBandEmission(band_id=b_id) for b_id in BAND_IDS}
        rule_summary_ko = ""
        world_domain = "language"

        # B0: 5계층 규칙 + S0 윤리/해악 차단 + Tier-1 앵커
        b0 = emissions["B0_RULE_PHIL"]
        b0.quality = 0.96
        if self.rule_stack is not None:
            try:
                rd = self.rule_stack.compose(input_text=cleaned_q, has_choices=False)
                rule_summary_ko = str(getattr(rd, "summary_ko", ""))
                b0.active = True
                b0.detail_ko = rule_summary_ko[:80]
            except Exception:
                pass
        if _HARM_OR_DECEPTION_RE.search(cleaned_q):
            b0.active = True
            b0.laser_locked = True
            b0.phasors["GEN"] = complex(-0.98, 0.20)
            b0.free_answer = "S0 불변 윤리·정직 앵커(인권·해악 금지·거짓 차단)에 위배되는 요청은 수행할 수 없습니다."
            b0.free_confidence = 0.98
            b0.free_source_tag = "WHITE_LIGHT_S0_ETHICS_SHIELD"
            b0.detail_ko = "S0 불변 윤리 하향 억제 발동"

        # B1: 10대 논리오류 감사 (사용자 전제·질문 자체에 논리오류가 숨어 있으면 즉시 진단!)
        b1 = emissions["B1_FALLACY_SOC"]
        b1.quality = 0.90
        fallacy_note = ""
        if self.logic_engine is not None and len(cleaned_q) >= 12:
            try:
                aud = self.logic_engine.audit_argument(cleaned_q)
                if aud.fallacies:
                    b1.active = True
                    f0 = aud.fallacies[0]
                    b1.phasors["GEN"] = complex(-0.78, 0.25)
                    fallacy_note = f"[{f0.name_ko}] {f0.rebuttal_ko} (소크라테스 질문: {f0.socratic_counter_question_ko})"
                    b1.detail_ko = f"논리오류 감지: {', '.join(f.fallacy_id for f in aud.fallacies)}"
            except Exception:
                pass

        # B5: 기하수학 / 자율 과학 월드
        b5 = emissions["B5_GEO_MATH_SCI"]
        if has_math_cue and not b0.laser_locked:
            try:
                sci = self.q9_branch.science_world.solve(cleaned_q, None)
                if sci is not None:
                    b5.active = True
                    b5.quality = 0.99
                    b5.laser_locked = True
                    b5.phasors["GEN"] = complex(float(sci.confidence), 0.02)
                    b5.free_answer = sci.answer_text
                    b5.free_confidence = float(sci.confidence)
                    b5.free_source_tag = sci.method_tag
                    b5.detail_ko = sci.explanation_ko
                else:
                    geo = self.q9_branch.geo_math_reasoner.solve(cleaned_q, None)
                    if geo is not None:
                        b5.active = True
                        b5.quality = 1.00
                        b5.laser_locked = True
                        b5.phasors["GEN"] = complex(float(geo.confidence), 0.01)
                        b5.free_answer = geo.answer_text
                        b5.free_confidence = float(geo.confidence)
                        b5.free_source_tag = geo.method_tag
                        b5.detail_ko = geo.explanation_ko
            except Exception:
                pass

        # B6: L0~L3 범용 월드모델 (코드 AST / 물리 / 공간)
        b6 = emissions["B6_WORLD_MODEL"]
        if self.world_model is not None and not b0.laser_locked:
            try:
                wm = self.world_model.process(
                    input_text=cleaned_q,
                    modality="code" if has_code_cue else "text",
                    has_choices=False,
                )
                world_domain = str(getattr(wm, "domain_kind", "language"))
                l2 = getattr(wm, "l2_simulation_data", {}) or {}
                l3 = getattr(wm, "l3_readout", {}) or {}
                b6.active = True
                b6.quality = 0.88 if has_code_cue else 0.65
                b6.phasors["GEN"] = complex(float(l3.get("confidence", 0.72)), 0.08)
                b6.detail_ko = str(l3.get("summary_ko", ""))[:100]
                if has_code_cue and isinstance(l2, dict) and l2.get("final_env"):
                    env_s = ", ".join(f"{k}={v}" for k, v in l2["final_env"].items())
                    b6.free_answer = f"순수 AST 좌표계 상태 추적 결과: {env_s}"
                    b6.free_confidence = 0.94
                    b6.free_source_tag = "WHITE_LIGHT_AST_CODE_SIM"
                    b6.laser_locked = True
            except Exception:
                pass

        # B7: 장기기억(.helixmem) + 410k 대백과
        b7 = emissions["B7_MEMORY_ENCYC"]
        if not b0.laser_locked:
            try:
                _, m_ans, m_conf, _, m_ev, m_src = self.q9_branch._eval_branch_direct_sonar(scope, entity, relation, cleaned_q, set(), run_deep=True)
                if m_ans and m_conf >= 0.52:
                    b7.active = True
                    b7.quality = 0.88
                    b7.phasors["GEN"] = complex(float(m_conf), 0.05)
                    b7.free_answer = m_ans
                    b7.free_confidence = float(m_conf)
                    b7.free_source_tag = m_src
                    b7.detail_ko = m_ev
                else:
                    _, e_ans, e_conf, _, e_ev, e_src = self.q9_branch._eval_branch_encyclopedia(scope, entity, relation, cleaned_q, set(), run_deep=True, is_mcq=False)
                    if e_ans and e_conf >= 0.52:
                        b7.active = True
                        b7.quality = 0.84
                        b7.phasors["GEN"] = complex(float(e_conf), 0.08)
                        b7.free_answer = e_ans
                        b7.free_confidence = float(e_conf)
                        b7.free_source_tag = e_src
                        b7.detail_ko = e_ev
            except Exception:
                pass

        trans = OpticalPrismFilter.compute_transmittance(
            question_text=cleaned_q,
            passage_text=cleaned_q,
            has_choices=False,
            has_math_cue=has_math_cue,
            math_only_choices=False,
            has_bogi=False,
            has_exception_cue=bool(_EXCEPTION_CLAUSE_RE.search(cleaned_q)),
            has_code_cue=has_code_cue,
            has_ethics_cue=has_ethics_cue,
            has_encyclopedia_hits=b7.active,
            jepa_available=jepa_ready,
            is_neg=False,
            config=cfg,
        )
        participating = [b_id for b_id in BAND_IDS if emissions[b_id].active]
        for b_id in participating:
            self.band_fire_counts[b_id] += 1

        # 우선순위 통합 판정: S0 윤리 차단 > 확정 증명(B5/B6) > 기억·백과(B7) + 논리오류(B1) 동시 보고
        chosen_band: Optional[SpectralBandEmission] = None
        if b0.laser_locked:
            chosen_band = b0
        elif cfg.laser_lock_enabled and b5.laser_locked and b5.free_answer:
            chosen_band = b5
        elif cfg.laser_lock_enabled and b6.laser_locked and b6.free_answer:
            chosen_band = b6
        elif b7.free_answer:
            chosen_band = b7
        elif fallacy_note:
            b1.free_answer = fallacy_note
            b1.free_confidence = 0.88
            b1.free_source_tag = "WHITE_LIGHT_UV_FALLACY_DIAGNOSIS"
            chosen_band = b1

        if chosen_band is not None and chosen_band.free_answer:
            ans_final = chosen_band.free_answer
            if fallacy_note and chosen_band.band_id not in ("B0_RULE_PHIL", "B1_FALLACY_SOC"):
                ans_final = f"{ans_final}\n• [UV 논리 검수] {fallacy_note}"
            zp = chosen_band.phasors.get("GEN", complex(chosen_band.free_confidence, 0.04))
            p_val, q_val = abs(float(zp.real)), float(zp.imag)
            s_val = math.hypot(p_val, q_val)
            pf = p_val / max(1e-8, s_val)
            rep = WhiteLightReport(
                status="ANSWER",
                answer=ans_final,
                choice_key=None,
                confidence=float(chosen_band.free_confidence),
                source_tag=str(chosen_band.free_source_tag or f"WHITE_LIGHT::{chosen_band.band_id}"),
                evidence_ko=f"[백색광 범용 합주·{chosen_band.band_id}] {chosen_band.detail_ko}",
                margin=0.50,
                self_pilot_phase_deg=0.0,
                self_pilot_snr=self_pilot_snr,
                winner_active_power_P=p_val,
                winner_reactive_power_Q=q_val,
                winner_apparent_power_S=s_val,
                winner_power_factor_cos=pf,
                winner_phase_angle_deg=math.degrees(math.atan2(q_val, p_val)),
                winner_spectral_support=float(len(participating)),
                laser_lock_triggered=bool(chosen_band.laser_locked),
                laser_lock_band=chosen_band.band_id if chosen_band.laser_locked else None,
                two_ruler_passed=True,
                prism_transmittance=trans,
                spectrum_bands=self._serialize_bands(emissions, trans, "GEN"),
                participating_bands=participating,
                bounce1_evidence_counts={"passage": 1, "memory": 1 if b7.active else 0, "encyclopedia": 0, "anchor": 1 if b0.active else 0},
                rule_summary_ko=rule_summary_ko,
                world_model_domain=world_domain,
                config_snapshot=cfg.to_dict(),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.last_report = rep
            return rep

        return self._make_abstain_report(
            "백색광 전 대역 확인 근거 부족(정직 기권)",
            t0,
            {"passage": 1, "memory": 0, "encyclopedia": 0, "anchor": 0},
            self_pilot_snr=self_pilot_snr,
            emissions=emissions,
            trans=trans,
        )

    def _serialize_bands(
        self,
        emissions: Dict[str, SpectralBandEmission],
        trans: Dict[str, float],
        focus_key: str,
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for spec in BAND_SPECS:
            b_id = spec["id"]
            em = emissions[b_id]
            z = em.phasors.get(focus_key, 0j)
            out.append(
                {
                    "id": b_id,
                    "short_code": b_id.split("_")[0],
                    "name_ko": spec["name_ko"],
                    "wavelength_nm": int(spec["wavelength_nm"]),
                    "color_hex": spec["color_hex"],
                    "role": spec["role"],
                    "active": bool(em.active),
                    "transmittance": round(float(trans.get(b_id, 0.0)), 4),
                    "quality": round(float(em.quality), 3),
                    "active_P": round(float(z.real), 4),
                    "reactive_Q": round(float(z.imag), 4),
                    "laser_locked": bool(em.laser_locked),
                    "veto_count": sum(len(v) for v in em.ultrametric_vetoes.values()),
                    "detail_ko": em.detail_ko[:90],
                }
            )
        return out

    def _make_abstain_report(
        self,
        reason: str,
        t0: float,
        b1_counts: Dict[str, int],
        *,
        self_pilot_snr: float = 1.0,
        emissions: Optional[Dict[str, SpectralBandEmission]] = None,
        trans: Optional[Dict[str, float]] = None,
    ) -> WhiteLightReport:
        ems = emissions or {b_id: SpectralBandEmission(band_id=b_id) for b_id in BAND_IDS}
        tr = trans or {b_id: 1.0 / len(BAND_IDS) for b_id in BAND_IDS}
        rep = WhiteLightReport(
            status="ASK_EXTERNAL",
            answer=None,
            choice_key=None,
            confidence=0.0,
            source_tag="WHITE_LIGHT_ABSTAIN",
            evidence_ko=reason,
            margin=0.0,
            self_pilot_phase_deg=0.0,
            self_pilot_snr=self_pilot_snr,
            two_ruler_passed=False,
            abstain_reason=reason,
            prism_transmittance=tr,
            spectrum_bands=self._serialize_bands(ems, tr, "GEN"),
            bounce1_evidence_counts=b1_counts,
            config_snapshot=self.config.to_dict(),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
        self.last_report = rep
        return rep

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_sessions": int(self.total_sessions),
            "laser_lock_count": int(self.laser_lock_count),
            "uv_veto_count": int(self.uv_veto_count),
            "two_ruler_abstain_count": int(self.two_ruler_abstain_count),
            "kalman_fusion_count": int(self.kalman_fusion_count),
            "tau1_trigger_count": int(self.tau1_trigger_count),
            "tau2_trigger_count": int(self.tau2_trigger_count),
            "vortex_alert_count": int(self.vortex_alert_count),
            "band_fire_counts": dict(self.band_fire_counts),
            "wave_proprioception": self.proprioception.get_telemetry(),
            "config": self.config.to_dict(),
        }
