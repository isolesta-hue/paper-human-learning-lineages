r"""Step 30: 5단계 마트료시카 체급·전력 모드 표준 레지스트리 (`Tier 1 ~ Tier 5`, `0% Attention · 0% Softmax`).

단일 중첩(Nested Matryoshka) 복소 파동장 계층(`T1 ⊂ T2 ⊂ T3 ⊂ T4 ⊂ T5`, 헤드 차원 `d_head = 32` 고정):
  - **1단계 (`tier1_standard`)**: 일반 모드 (`D=384, 6L, 12H, ~5.1M`, `4GB RAM CPU` 초경량 기본)
  - **2단계 (`tier2_max`)**: 최대전력 기준 (`D=1024, 12L, 32H, ~62.9M`, `v15.0` 표준)
  - **3단계 (`tier3_scale5x`)**: 5배 확장 (`D=2048, 16L, 64H, ~320M`, `v16.0`, `fp16 ~0.68GB`)
  - **4단계 (`tier4_scale10x`)**: 10배 확장 (`D=2560, 20L, 80H, ~615M`, `v17.0`, `fp16 ~1.27GB`)
  - **5단계 (`tier5_scale16x`)**: 16배 울트라 (`D=3072, 24L, 96H, ~1.04B`, `v18.0`, `fp16 ~2.11GB`)

하위 호환 불변식:
  - 기존 `"standard"` → `tier1_standard` (`use_std_slice=True`, 비트 동일!)
  - 기존 `"max_scale"` → 현재 로드된 체크포인트의 최상위 네이티브 체급 (`full_dim, full_layers`, 비트 동일!)
  - 더 작은 체크포인트에서 상위 단계(예: `v15.0`에서 3~5단계) 요청 시 충돌 없이 현재 모델 최상위로 안전 클램프 + 안내 메시지 반환!
  - 더 큰 체크포인트(예: `v16.0-320M`)에서 하위 단계(1단계/2단계) 요청 시 마트료시카 좌상단 슬라이스로 즉시 실행!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class PowerTierSpec:
    """5단계 마트료시카 체급·전력 모드 명세."""

    tier_id: str
    level: int
    label_ko: str
    short_ko: str
    wave_dim: int
    n_layers: int
    n_doc_layers: int
    sd_head_dim: int
    lowrank_rank: int
    lex_buckets: int
    lex_rank: int
    approx_active_m: float
    approx_fp16_mb: int
    recommended_hw_ko: str
    prefer_gpu: bool = True

    @property
    def n_heads(self) -> int:
        return self.wave_dim // max(1, self.sd_head_dim)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tier_id": self.tier_id,
            "level": self.level,
            "label_ko": self.label_ko,
            "short_ko": self.short_ko,
            "wave_dim": self.wave_dim,
            "n_layers": self.n_layers,
            "n_doc_layers": self.n_doc_layers,
            "sd_head_dim": self.sd_head_dim,
            "n_heads": self.n_heads,
            "lowrank_rank": self.lowrank_rank,
            "lex_buckets": self.lex_buckets,
            "lex_rank": self.lex_rank,
            "approx_active_m": self.approx_active_m,
            "approx_fp16_mb": self.approx_fp16_mb,
            "recommended_hw_ko": self.recommended_hw_ko,
            "prefer_gpu": self.prefer_gpu,
        }


POWER_TIERS: Tuple[PowerTierSpec, ...] = (
    PowerTierSpec(
        tier_id="tier1_standard",
        level=1,
        label_ko="1단계 · 일반 모드 (4GB PC)",
        short_ko="1단계 일반",
        wave_dim=384,
        n_layers=6,
        n_doc_layers=1,
        sd_head_dim=32,
        lowrank_rank=96,
        lex_buckets=8192,
        lex_rank=64,
        approx_active_m=5.1,
        approx_fp16_mb=14,
        recommended_hw_ko="4GB RAM 저사양 PC (CPU 초경량 기본)",
        prefer_gpu=False,
    ),
    PowerTierSpec(
        tier_id="tier2_max",
        level=2,
        label_ko="2단계 · 최대전력 (63M)",
        short_ko="2단계 63M",
        wave_dim=1024,
        n_layers=12,
        n_doc_layers=2,
        sd_head_dim=32,
        lowrank_rank=96,
        lex_buckets=8192,
        lex_rank=64,
        approx_active_m=62.9,
        approx_fp16_mb=144,
        recommended_hw_ko="4~8GB PC / T4·보급형 GPU (`v15.0` 표준)",
        prefer_gpu=True,
    ),
    PowerTierSpec(
        tier_id="tier3_scale5x",
        level=3,
        label_ko="3단계 · 5배 확장 (320M)",
        short_ko="3단계 320M",
        wave_dim=2048,
        n_layers=16,
        n_doc_layers=2,
        sd_head_dim=32,
        lowrank_rank=128,
        lex_buckets=32768,
        lex_rank=128,
        approx_active_m=320.5,
        approx_fp16_mb=690,
        recommended_hw_ko="8GB PC(fp16) / L4·RTX GPU (`v16.0` 5×)",
        prefer_gpu=True,
    ),
    PowerTierSpec(
        tier_id="tier4_scale10x",
        level=4,
        label_ko="4단계 · 10배 확장 (630M)",
        short_ko="4단계 630M",
        wave_dim=2560,
        n_layers=20,
        n_doc_layers=3,
        sd_head_dim=32,
        lowrank_rank=160,
        lex_buckets=32768,
        lex_rank=128,
        approx_active_m=613.6,
        approx_fp16_mb=1295,
        recommended_hw_ko="16GB PC / L4·RTX 12GB+ GPU (`v17.0` 10×)",
        prefer_gpu=True,
    ),
    PowerTierSpec(
        tier_id="tier5_scale16x",
        level=5,
        label_ko="5단계 · 16배 울트라 (1.0B)",
        short_ko="5단계 1.0B",
        wave_dim=3072,
        n_layers=24,
        n_doc_layers=3,
        sd_head_dim=32,
        lowrank_rank=192,
        lex_buckets=65536,
        lex_rank=128,
        approx_active_m=1038.9,
        approx_fp16_mb=2160,
        recommended_hw_ko="24GB+ GPU / 고사양 연구 워크스테이션 (`v18.0` 16×)",
        prefer_gpu=True,
    ),
)

POWER_TIER_MAP: Dict[str, PowerTierSpec] = {t.tier_id: t for t in POWER_TIERS}

_TIER_ALIASES: Dict[str, str] = {
    # Tier 1 (Standard)
    "standard": "tier1_standard",
    "std": "tier1_standard",
    "tier1": "tier1_standard",
    "tier1_standard": "tier1_standard",
    "t1": "tier1_standard",
    "1": "tier1_standard",
    "level1": "tier1_standard",
    "cpu": "tier1_standard",
    # Tier 2 (Max 63M)
    "tier2": "tier2_max",
    "tier2_max": "tier2_max",
    "t2": "tier2_max",
    "2": "tier2_max",
    "level2": "tier2_max",
    "63m": "tier2_max",
    "max_63m": "tier2_max",
    "v15": "tier2_max",
    # Tier 3 (5x 320M)
    "tier3": "tier3_scale5x",
    "tier3_scale5x": "tier3_scale5x",
    "t3": "tier3_scale5x",
    "3": "tier3_scale5x",
    "level3": "tier3_scale5x",
    "5x": "tier3_scale5x",
    "scale_5x": "tier3_scale5x",
    "scale5x": "tier3_scale5x",
    "320m": "tier3_scale5x",
    "v16": "tier3_scale5x",
    # Tier 4 (10x 630M)
    "tier4": "tier4_scale10x",
    "tier4_scale10x": "tier4_scale10x",
    "t4": "tier4_scale10x",
    "4": "tier4_scale10x",
    "level4": "tier4_scale10x",
    "10x": "tier4_scale10x",
    "scale_10x": "tier4_scale10x",
    "scale10x": "tier4_scale10x",
    "630m": "tier4_scale10x",
    "v17": "tier4_scale10x",
    # Tier 5 (16x 1.0B)
    "tier5": "tier5_scale16x",
    "tier5_scale16x": "tier5_scale16x",
    "t5": "tier5_scale16x",
    "5": "tier5_scale16x",
    "level5": "tier5_scale16x",
    "16x": "tier5_scale16x",
    "scale_16x": "tier5_scale16x",
    "scale16x": "tier5_scale16x",
    "1b": "tier5_scale16x",
    "1.0b": "tier5_scale16x",
    "ultra": "tier5_scale16x",
    "v18": "tier5_scale16x",
    # Special legacy full-native alias
    "max_scale": "max_scale",
    "max": "max_scale",
    "full": "max_scale",
    "cloud": "max_scale",
    "gpu": "max_scale",
}


def normalize_power_tier(mode_or_tier: Optional[str]) -> str:
    """임의 사용자/레거시 모드 문자열을 정규 `tier_id` 또는 `"max_scale"`(최상위 네이티브)로 정규화한다."""
    raw = str(mode_or_tier or "standard").strip().lower().replace("-", "_").replace(" ", "_")
    return _TIER_ALIASES.get(raw, "tier1_standard")


def is_standard_tier(mode_or_tier: Optional[str]) -> bool:
    return normalize_power_tier(mode_or_tier) == "tier1_standard"


def infer_native_tier(wave_dim: int, n_layers: int) -> PowerTierSpec:
    """로드된 체크포인트의 `(wave_dim, n_layers)`가 대응하는 최상위 마트료시카 티어를 판별한다."""
    d = int(wave_dim)
    l = int(n_layers)
    best = POWER_TIERS[0]
    for spec in POWER_TIERS:
        if d >= spec.wave_dim and l >= spec.n_layers:
            best = spec
        elif d >= spec.wave_dim * 0.85 and l >= spec.n_layers:
            best = spec
    return best


def get_power_tier_spec(mode_or_tier: str, *, full_dim: int = 1024, full_layers: int = 12) -> PowerTierSpec:
    norm = normalize_power_tier(mode_or_tier)
    if norm == "max_scale":
        return infer_native_tier(full_dim, full_layers)
    return POWER_TIER_MAP[norm]


@dataclass(frozen=True)
class ResolvedTierSlice:
    """특정 피질 인스턴스에 대해 해석된 실제 활성 `(d_act, l_act)` 마트료시카 슬라이스."""

    requested_mode: str
    effective_tier_id: str
    effective_level: int
    d_act: int
    l_act: int
    use_std_slice: bool
    clamped: bool
    note_ko: str


def resolve_slice_for_cortex(
    mode_or_tier: Optional[str],
    *,
    full_dim: int,
    full_layers: int,
    std_dim: int,
    std_layers: int,
    elastic_enabled: bool,
    dim_override: Optional[int] = None,
    layers_override: Optional[int] = None,
) -> ResolvedTierSlice:
    """5단계 티어 또는 레거시(`standard`/`max_scale`) 요청을 실제 피질의 `(d_act, l_act, use_std_slice)`로 해석한다."""
    fd = int(full_dim)
    fl = int(full_layers)
    sd = int(std_dim) if int(std_dim) > 0 else fd
    sl = int(std_layers) if int(std_layers) > 0 else fl
    native_top = infer_native_tier(fd, fl)

    norm = normalize_power_tier(mode_or_tier)
    if dim_override is not None or layers_override is not None:
        d_act = max(32, min(fd, int(dim_override) if dim_override is not None else fd))
        l_act = max(1, min(fl, int(layers_override) if layers_override is not None else fl))
        use_std = bool(elastic_enabled and d_act == sd and l_act == sl and norm == "tier1_standard")
        eff = infer_native_tier(d_act, l_act)
        return ResolvedTierSlice(
            requested_mode=norm,
            effective_tier_id=eff.tier_id,
            effective_level=eff.level,
            d_act=d_act,
            l_act=l_act,
            use_std_slice=use_std,
            clamped=False,
            note_ko=f"{eff.label_ko} (커스텀 슬라이스 D={d_act}, L={l_act})",
        )

    if norm == "tier1_standard":
        if elastic_enabled and fl >= 2:
            return ResolvedTierSlice(
                requested_mode="tier1_standard",
                effective_tier_id="tier1_standard",
                effective_level=1,
                d_act=sd,
                l_act=sl,
                use_std_slice=True,
                clamped=False,
                note_ko=f"1단계 일반 모드 활성 (D={sd}, {sl}층 · 4GB PC 초경량)",
            )
        return ResolvedTierSlice(
            requested_mode="tier1_standard",
            effective_tier_id=native_top.tier_id,
            effective_level=native_top.level,
            d_act=fd,
            l_act=fl,
            use_std_slice=False,
            clamped=False,
            note_ko=f"{native_top.label_ko} 활성 (D={fd}, {fl}층)",
        )

    if norm == "max_scale":
        return ResolvedTierSlice(
            requested_mode="max_scale",
            effective_tier_id=native_top.tier_id,
            effective_level=native_top.level,
            d_act=fd,
            l_act=fl,
            use_std_slice=False,
            clamped=False,
            note_ko=f"{native_top.label_ko} 최상위 네이티브 가동 (D={fd}, {fl}층)",
        )

    req_spec = POWER_TIER_MAP[norm]
    if req_spec.wave_dim <= fd and req_spec.n_layers <= fl:
        # 정확히 모델 내부에 중첩된 마트료시카 티어!
        is_exact_std = bool(elastic_enabled and req_spec.wave_dim == sd and req_spec.n_layers == sl)
        return ResolvedTierSlice(
            requested_mode=norm,
            effective_tier_id=req_spec.tier_id,
            effective_level=req_spec.level,
            d_act=int(req_spec.wave_dim),
            l_act=int(req_spec.n_layers),
            use_std_slice=is_exact_std,
            clamped=False,
            note_ko=f"{req_spec.label_ko} 활성 (D={req_spec.wave_dim}, {req_spec.n_layers}층 마트료시카 슬라이스)",
        )

    # 요청한 티어가 현재 로드된 모델 파일보다 클 때 → 충돌 없이 현재 최상위 네이티브 티어로 안전 클램프!
    return ResolvedTierSlice(
        requested_mode=norm,
        effective_tier_id=native_top.tier_id,
        effective_level=native_top.level,
        d_act=fd,
        l_act=fl,
        use_std_slice=False,
        clamped=True,
        note_ko=(
            f"요청한 {req_spec.label_ko}은 현재 로드된 체크포인트 최대 체급({native_top.label_ko}, D={fd}/{fl}층)을 초과하여 "
            f"{native_top.short_ko}으로 안전 실행합니다. 상위 모델 파일 장착 시 즉시 확장됩니다."
        ),
    )


def list_tiers_for_cortex(
    full_dim: int,
    full_layers: int,
    active_mode: str = "tier1_standard",
) -> List[Dict[str, Any]]:
    """Dami Studio UI 및 API용 5단계 체급 선택지 메타데이터 목록을 생성한다."""
    fd = int(full_dim)
    fl = int(full_layers)
    native_top = infer_native_tier(fd, fl)
    norm_act = normalize_power_tier(active_mode)
    eff_act = native_top.tier_id if norm_act == "max_scale" else norm_act
    out: List[Dict[str, Any]] = []
    for spec in POWER_TIERS:
        avail = bool(spec.wave_dim <= fd and spec.n_layers <= fl)
        d = spec.to_dict()
        d["available_in_loaded_model"] = avail
        d["is_native_top"] = bool(spec.tier_id == native_top.tier_id)
        d["is_active"] = bool(spec.tier_id == eff_act or (eff_act == spec.tier_id))
        out.append(d)
    return out


# ==============================================================================
# 3대 계보 통합 5단계 체급 스케일링 레지스트리 (Dami · Ara 2.1 · Sia 2.0)
# ==============================================================================


@dataclass(frozen=True)
class AraPowerTierSpec:
    """아라 2.1 (`Ara-Next`: 파동+트랜스포머 하이브리드) 5단계 체급 명세."""

    tier_id: str
    level: int
    label_ko: str
    short_ko: str
    wave_dim: int
    wave_layers: int
    d_model: int
    tf_layers: int
    n_heads: int
    n_kv_heads: int
    d_ff: int
    max_particles_m: int
    approx_active_m: float
    approx_fp16_mb: int
    recommended_hw_ko: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lineage": "ara",
            "tier_id": self.tier_id,
            "level": self.level,
            "label_ko": self.label_ko,
            "short_ko": self.short_ko,
            "wave_dim": self.wave_dim,
            "wave_layers": self.wave_layers,
            "d_model": self.d_model,
            "tf_layers": self.tf_layers,
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "d_ff": self.d_ff,
            "max_particles_m": self.max_particles_m,
            "approx_active_m": self.approx_active_m,
            "approx_fp16_mb": self.approx_fp16_mb,
            "recommended_hw_ko": self.recommended_hw_ko,
        }


ARA_POWER_TIERS: Tuple[AraPowerTierSpec, ...] = (
    AraPowerTierSpec(
        tier_id="tier1_standard",
        level=1,
        label_ko="1단계 · 일반 모드 (6.3M)",
        short_ko="1단계 6.3M",
        wave_dim=256,
        wave_layers=2,
        d_model=256,
        tf_layers=4,
        n_heads=4,
        n_kv_heads=2,
        d_ff=688,
        max_particles_m=32,
        approx_active_m=6.3,
        approx_fp16_mb=13,
        recommended_hw_ko="4GB RAM 저사양 PC (CPU 초경량)",
    ),
    AraPowerTierSpec(
        tier_id="tier2_max",
        level=2,
        label_ko="2단계 · 최대전력 (33.0M)",
        short_ko="2단계 33M",
        wave_dim=512,
        wave_layers=3,
        d_model=512,
        tf_layers=8,
        n_heads=8,
        n_kv_heads=4,
        d_ff=1376,
        max_particles_m=48,
        approx_active_m=33.0,
        approx_fp16_mb=66,
        recommended_hw_ko="4~8GB PC / 무료 Colab T4 GPU",
    ),
    AraPowerTierSpec(
        tier_id="tier3_scale5x",
        level=3,
        label_ko="3단계 · 5배 확장 (165.6M)",
        short_ko="3단계 166M",
        wave_dim=1024,
        wave_layers=4,
        d_model=1024,
        tf_layers=12,
        n_heads=16,
        n_kv_heads=4,
        d_ff=2752,
        max_particles_m=64,
        approx_active_m=165.6,
        approx_fp16_mb=331,
        recommended_hw_ko="Colab T4 / L4 GPU (아라 2단계 대비 5.0×)",
    ),
    AraPowerTierSpec(
        tier_id="tier4_scale10x",
        level=4,
        label_ko="4단계 · 10배 확장 (321.3M · 다미 v16.0 대조)",
        short_ko="4단계 321M",
        wave_dim=1280,
        wave_layers=4,
        d_model=1280,
        tf_layers=16,
        n_heads=20,
        n_kv_heads=4,
        d_ff=3456,
        max_particles_m=80,
        approx_active_m=321.3,
        approx_fp16_mb=643,
        recommended_hw_ko="T4 (GC) / L4 16GB+ GPU (다미 v16.0 317.7M 1:1 동급)",
    ),
    AraPowerTierSpec(
        tier_id="tier5_scale16x",
        level=5,
        label_ko="5단계 · 16배 울트라 (572.1M)",
        short_ko="5단계 572M",
        wave_dim=1536,
        wave_layers=6,
        d_model=1536,
        tf_layers=20,
        n_heads=24,
        n_kv_heads=6,
        d_ff=4096,
        max_particles_m=96,
        approx_active_m=572.1,
        approx_fp16_mb=1144,
        recommended_hw_ko="24GB+ 연구 워크스테이션 GPU",
    ),
)


@dataclass(frozen=True)
class SiaPowerTierSpec:
    """시아 2.0 (`Sia-Next`: 0% Attention · 0% Backprop 3D 뉴로모픽 가변 반도체) 5단계 체급 명세."""

    tier_id: str
    level: int
    label_ko: str
    short_ko: str
    grid_shape: Tuple[int, int, int]
    sensory_dim: int
    n_walkers: int
    num_columns: int
    approx_npz_kb: int
    recommended_hw_ko: str

    @property
    def neurons(self) -> int:
        gx, gy, gz = self.grid_shape
        return int(gx * gy * gz * self.num_columns)

    @property
    def memristor_synapses(self) -> int:
        # 6방향 국소 멤리스터 시냅스 + 감각·판독 투영
        return int(self.neurons * 6)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lineage": "sia",
            "tier_id": self.tier_id,
            "level": self.level,
            "label_ko": self.label_ko,
            "short_ko": self.short_ko,
            "grid_shape": list(self.grid_shape),
            "num_columns": self.num_columns,
            "neurons": self.neurons,
            "memristor_synapses": self.memristor_synapses,
            "sensory_dim": self.sensory_dim,
            "n_walkers": self.n_walkers,
            "approx_npz_kb": self.approx_npz_kb,
            "recommended_hw_ko": self.recommended_hw_ko,
        }


SIA_POWER_TIERS: Tuple[SiaPowerTierSpec, ...] = (
    SiaPowerTierSpec(
        tier_id="tier1_standard",
        level=1,
        label_ko="1단계 · 일반 격자 (512 뉴런)",
        short_ko="1단계 512N",
        grid_shape=(8, 8, 8),
        sensory_dim=32,
        n_walkers=24,
        num_columns=1,
        approx_npz_kb=17,
        recommended_hw_ko="4GB RAM 저사양 PC (CPU 실시간)",
    ),
    SiaPowerTierSpec(
        tier_id="tier2_max",
        level=2,
        label_ko="2단계 · 최대전력 격자 (4,096 뉴런)",
        short_ko="2단계 4K-N",
        grid_shape=(16, 16, 16),
        sensory_dim=128,
        n_walkers=128,
        num_columns=1,
        approx_npz_kb=140,
        recommended_hw_ko="4~8GB PC / 무료 Colab T4 GPU",
    ),
    SiaPowerTierSpec(
        tier_id="tier3_scale5x",
        level=3,
        label_ko="3단계 · 5배 피질 핵 (21,952 뉴런)",
        short_ko="3단계 22K-N",
        grid_shape=(28, 28, 28),
        sensory_dim=256,
        n_walkers=512,
        num_columns=1,
        approx_npz_kb=760,
        recommended_hw_ko="무료 Colab T4 GPU (~2.6 ms/틱)",
    ),
    SiaPowerTierSpec(
        tier_id="tier4_scale10x",
        level=4,
        label_ko="4단계 · 10배 다엽 피질 (64,000 뉴런)",
        short_ko="4단계 64K-N",
        grid_shape=(40, 40, 40),
        sensory_dim=512,
        n_walkers=1024,
        num_columns=1,
        approx_npz_kb=2200,
        recommended_hw_ko="Colab T4 / L4 GPU (16GB VRAM)",
    ),
    SiaPowerTierSpec(
        tier_id="tier5_scale16x",
        level=5,
        label_ko="5단계 · 16배 군집 대뇌 (221,184 뉴런)",
        short_ko="5단계 221K-N",
        grid_shape=(48, 48, 48),
        sensory_dim=1024,
        n_walkers=2048,
        num_columns=2,
        approx_npz_kb=7600,
        recommended_hw_ko="24GB+ 연구 워크스테이션 GPU",
    ),
)

ARA_POWER_TIER_MAP: Dict[str, AraPowerTierSpec] = {t.tier_id: t for t in ARA_POWER_TIERS}
SIA_POWER_TIER_MAP: Dict[str, SiaPowerTierSpec] = {t.tier_id: t for t in SIA_POWER_TIERS}


def get_lineage_power_tiers(lineage: str) -> List[Dict[str, Any]]:
    """지정 계보(`dami` | `ara` | `sia`)의 5단계 체급 명세 목록을 반환한다."""
    key = str(lineage or "dami").strip().lower()
    if key == "ara":
        return [t.to_dict() for t in ARA_POWER_TIERS]
    if key == "sia":
        return [t.to_dict() for t in SIA_POWER_TIERS]
    return [t.to_dict() for t in POWER_TIERS]


def summarize_three_lineage_tiers() -> Dict[str, List[Dict[str, Any]]]:
    """다미 · 아라 · 시아 3계보 통합 5단계 체급 대조표를 반환한다."""
    return {
        "dami": get_lineage_power_tiers("dami"),
        "ara": get_lineage_power_tiers("ara"),
        "sia": get_lineage_power_tiers("sia"),
    }
