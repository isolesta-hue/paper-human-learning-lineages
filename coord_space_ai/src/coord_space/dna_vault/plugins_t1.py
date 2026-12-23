"""Step 2 (주제 1) 고대역폭 국소 피드백 DNA 플러그인 4종 (`T1-A` ~ `T1-D`) + 기준선 플러그인.

모든 플러그인은 코어(`CoordSpaceModel`) 본체에 조건문을 추가하지 않고
`DNAPlugin` 표준 슬롯을 통해 가역적으로 장착·해제되며, `T1-A ~ T1-D` 전원은
전역 역전파 방화벽(`global_bp_to_engine = 0.0`, `global_bp_to_adapter = 0.0`)을 100% 엄수한다.

플러그인 목록:
  - `M0FullBPTTPlugin`        : 참조 상한선 (`full_bptt`)
  - `M2LocalPCPlugin`         : 현 국소 챔피언 (`local_pc`)
  - `T1ALocalDEQPlugin`       : M2 방화벽 + 내부 1-Step DEQ (`M3` 노이즈 제거)
  - `T1BGeoTargetPlugin`      : 공유 기하 좌표계(`memory_atoms.detach()`) +
                                진짜 Difference Target Propagation(DTP) + Task S 국소 공간/범위 타깃
  - `T1CGeoTargetDEQPlugin`   : T1-A(1-Step DEQ) + T1-B(기하 타깃 전파) 결합
  - `T1DFreeBoundaryGatePlugin`: T1-C + WaveField 자유경계 게이트(`d-13` 수용/무시 차별 + `d-6` ∇²τ 공유, +0 params!)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .schema import DNASlot
from .slots import DNAPlugin


def _find_wave_fields(model: nn.Module) -> List[Any]:
    """모델 내 모든 CompressedGaugeWaveField 인스턴스를 찾는다."""
    found: List[Any] = []
    engine = getattr(model, "engine", None)
    if engine is None:
        return found
    for law in getattr(engine, "laws", []):
        fld = getattr(law, "field", None)
        if fld is not None and hasattr(fld, "free_boundary_gate"):
            found.append(fld)
    return found


class M0FullBPTTPlugin(DNAPlugin):
    """기준선 1: 표준 전체 시간축 역전파 (Reference Ceiling)."""

    dna_id = "M0_full_bptt"
    slot = DNASlot.FEEDBACK_RULE
    code_complexity_lines = 0
    expect_firewall = False

    def attach(self, shadow_model: Any) -> None:
        shadow_model.set_feedback_mode("full_bptt")


class M2LocalPCPlugin(DNAPlugin):
    """기준선 2: Phase 5-C 현 국소 챔피언 (`local_pc` 방화벽)."""

    dna_id = "M2_local_pc"
    slot = DNASlot.FEEDBACK_RULE
    code_complexity_lines = 0
    expect_firewall = True

    def attach(self, shadow_model: Any) -> None:
        shadow_model.set_feedback_mode("local_pc")


class T1ALocalDEQPlugin(DNAPlugin):
    """T1-A: M2 모듈 간 방화벽(`global_bp=0.0`) + 모듈 내부 1-Step DEQ(`M1`) 결합.

    Phase 5-C에서 `M4 hybrid_123`의 하락 원인이었던 `M3` 무작위 섭동 노이즈를 완전히 제거하고,
    모듈 경계 독립성(Swap 0%p)과 내부 평형 수렴 메모리 절감(-67% VRAM)만 순수 결합한다.
    """

    dna_id = "T1-A_local_deq"
    slot = DNASlot.FEEDBACK_RULE
    code_complexity_lines = 8
    expect_firewall = True

    def attach(self, shadow_model: Any) -> None:
        shadow_model.set_feedback_mode("local_pc")
        shadow_model.use_1step_deq = True
        if shadow_model.engine is not None:
            shadow_model.engine.use_1step_deq = True

    def detach(self, shadow_model: Any) -> None:
        shadow_model.use_1step_deq = False
        if shadow_model.engine is not None:
            shadow_model.engine.use_1step_deq = False


class T1BGeoTargetPlugin(DNAPlugin):
    """T1-B: 순수 기하학적 국소 타깃 전파 (Shared Prototype Frame + True Difference Target Prop).

    전역 기울기 누수 0.0을 유지하면서 Block 1과 Block 0의 정보 대역폭 병목을 해소한다:
      1) Block 1 (`RuleEngine`): 무작위 `local_phys_head` 대신 Block 2의 불변 기하 좌표계
         `memory_atoms.detach()`에 직접 공명·코사인 정렬하고, Task S에서는 국소 24×24 공간
         점유율 프로브 및 D22 범위(scope) 타깃을 블록 1 내부에서 직접 학습한다.
      2) Block 0 (`Adapter`): 학습된 국소 역투영 g_inv(z1.detach()) -> x0.detach()를 이용해
         Difference Target Propagation(Lee et al.) 64차원 기하 타깃
             x0_hat = (x0 + alpha * (g_inv(z1_hat) - g_inv(z1))).detach()
         를 생성해 Block 0에 전달한다 (Block 1/2 -> Block 0 전역 역전파 0.0!).
    """

    dna_id = "T1-B_geo_target"
    slot = DNASlot.FEEDBACK_RULE
    code_complexity_lines = 68
    expect_firewall = True
    use_1step_deq_flag: bool = False

    def __init__(self, dtp_alpha: float = 0.65) -> None:
        self.dtp_alpha = dtp_alpha

    def attach(self, shadow_model: Any) -> None:
        shadow_model.set_feedback_mode("local_pc")
        # T1-B는 비정렬 임시 선형 헤드 대신 불변 기하 좌표계(memory_atoms.detach()) + DTP로 대체!
        shadow_model.local_sensory_head = None
        shadow_model.local_phys_head = None
        shadow_model.use_1step_deq = self.use_1step_deq_flag
        if shadow_model.engine is not None:
            shadow_model.engine.use_1step_deq = self.use_1step_deq_flag

        d_h = int(shadow_model.d_h)
        dev = shadow_model.memory_atoms.device

        aux = nn.ModuleDict()
        # 국소 역투영 g_inv: z1 -> x0 (순수 국소 재구성 손실로만 학습 -> 전역 BP 차단!)
        aux["dtp_inv_main"] = nn.Sequential(
            nn.LayerNorm(d_h),
            nn.Linear(d_h, d_h),
            nn.GELU(),
            nn.Linear(d_h, d_h),
        )
        if getattr(shadow_model, "modality", "") == "ascii_multimodal":
            aux["dtp_inv_txt"] = nn.Sequential(
                nn.LayerNorm(d_h),
                nn.Linear(d_h, d_h),
                nn.GELU(),
                nn.Linear(d_h, d_h),
            )
            # D22 그림판(0) vs 글판(1) 범위 정보를 Block 0/1 텍스트 분기에 국소 직결!
            aux["local_scope_b0"] = nn.Linear(d_h, 2)
            aux["local_scope_b1"] = nn.Linear(d_h, 2)
            # Block 1 WaveField용 초경량 2D 공간 점유율 프로브 (~9.4k params, 추론 시 0 params!)
            aux["local_occ_fc"] = nn.Sequential(
                nn.LayerNorm(d_h),
                nn.Linear(d_h, 4 * 6 * 6),
                nn.GELU(),
            )
            aux["local_occ_conv"] = nn.Sequential(
                nn.Upsample(size=(24, 24), mode="bilinear", align_corners=False),
                nn.Conv2d(4, 1, kernel_size=3, padding=1),
            )
        shadow_model._t1_geo_aux = aux.to(dev)

    def detach(self, shadow_model: Any) -> None:
        shadow_model.use_1step_deq = False
        if shadow_model.engine is not None:
            shadow_model.engine.use_1step_deq = False
        if hasattr(shadow_model, "_t1_geo_aux"):
            delattr(shadow_model, "_t1_geo_aux")

    def _compute_dtp_pair_loss(
        self,
        x0: torch.Tensor,
        z1: torch.Tensor,
        labels: torch.Tensor,
        atoms_det: torch.Tensor,
        bias_det: torch.Tensor,
        g_inv: nn.Module,
    ) -> torch.Tensor:
        """공유 원형 좌표계 정렬(Block 1) + 진짜 DTP 기하 타깃(Block 0) + 국소 역투영 손실."""
        # 1) Block 1 -> Block 2 불변 좌표계(`memory_atoms.detach()`) 직접 공명 + 코사인 정렬
        proto_logits_b1 = torch.matmul(z1, atoms_det.t()) + bias_det
        target_atoms = atoms_det[labels]
        loss_b1_ce = F.cross_entropy(proto_logits_b1, labels)
        loss_b1_cos = (1.0 - F.cosine_similarity(z1, target_atoms, dim=-1)).mean()

        # 2) 국소 역투영 g_inv 학습 (z1.detach() -> x0.detach(): Block 0/1에 기울기 0!)
        x0_det = x0.detach()
        z1_det = z1.detach()
        g_cur = g_inv(z1_det)
        loss_inv = F.mse_loss(g_cur, x0_det)

        # 3) Difference Target Propagation (Lee et al.): 64차원 기하 타깃 x0_hat 생성 (100% detach!)
        with torch.no_grad():
            z1_norm = z1_det.norm(dim=-1, keepdim=True).clamp(min=0.5)
            z1_hat = F.normalize(target_atoms, dim=-1) * z1_norm
            g_hat = g_inv(z1_hat)
            x0_hat = (x0_det + self.dtp_alpha * (g_hat - g_cur.detach())).detach()

        loss_b0_dtp = F.mse_loss(x0, x0_hat)
        loss_b0_ce = F.cross_entropy(torch.matmul(x0, atoms_det.t()) + bias_det, labels)
        return 0.90 * loss_b1_ce + 0.45 * loss_b1_cos + 0.35 * loss_inv + 0.55 * loss_b0_dtp + 0.45 * loss_b0_ce

    def compute_local_signal(self, ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        model = ctx["model"]
        out: Dict[str, Any] = ctx["out"]
        batch: Dict[str, torch.Tensor] = ctx["batch"]
        modality: str = ctx["modality"]
        aux = getattr(model, "_t1_geo_aux", None)
        if aux is None:
            return None

        atoms_det = model.memory_atoms.detach()
        bias_det = model.memory_bias.detach()
        lbl = batch["labels"]
        extra_loss = atoms_det.sum() * 0.0

        if modality == "physics":
            if "_b0_pool" in out and "_b1_z_phys" in out:
                extra_loss = extra_loss + self._compute_dtp_pair_loss(
                    x0=out["_b0_pool"],
                    z1=out["_b1_z_phys"],
                    labels=lbl,
                    atoms_det=atoms_det,
                    bias_det=bias_det,
                    g_inv=aux["dtp_inv_main"],
                )
            return {"extra_loss": extra_loss}

        # Task S (ascii_multimodal)
        scope_t = batch["scope_target"]
        has_asc = batch["has_ascii"]
        asc_m = has_asc & (scope_t == 0)
        txt_m = scope_t == 1

        # A) 시각(ASCII) 분기: 공유 좌표계 정렬 + DTP + 국소 24x24 공간 형상 타깃!
        if "_b0_asc_pool" in out and "_b1_asc_phys" in out:
            x0_a = out["_b0_asc_pool"]
            z1_a = out["_b1_asc_phys"]
            if bool(asc_m.any().item()):
                extra_loss = extra_loss + self._compute_dtp_pair_loss(
                    x0=x0_a[asc_m],
                    z1=z1_a[asc_m],
                    labels=lbl[asc_m],
                    atoms_det=atoms_det,
                    bias_det=bias_det,
                    g_inv=aux["dtp_inv_main"],
                )
            if "target_occupancy" in batch and bool(asc_m.any().item()):
                occ_feat = aux["local_occ_fc"](z1_a[asc_m]).view(-1, 4, 6, 6)
                occ_logits = aux["local_occ_conv"](occ_feat).squeeze(1)
                extra_loss = extra_loss + 0.45 * F.binary_cross_entropy_with_logits(
                    occ_logits, batch["target_occupancy"][asc_m]
                )

        # B) 텍스트 분기: 전 샘플 D22 범위(scope) 국소 타깃 + 글판(scope==1) 공유 좌표계·DTP!
        if "_b0_txt_pool" in out and "_b1_txt_phys" in out:
            x0_t = out["_b0_txt_pool"]
            z1_t = out["_b1_txt_phys"]
            extra_loss = extra_loss + 0.55 * F.cross_entropy(aux["local_scope_b0"](x0_t), scope_t)
            extra_loss = extra_loss + 0.65 * F.cross_entropy(aux["local_scope_b1"](z1_t), scope_t)
            if bool(txt_m.any().item()):
                extra_loss = extra_loss + 0.85 * self._compute_dtp_pair_loss(
                    x0=x0_t[txt_m],
                    z1=z1_t[txt_m],
                    labels=lbl[txt_m],
                    atoms_det=atoms_det,
                    bias_det=bias_det,
                    g_inv=aux["dtp_inv_txt"],
                )

        return {"extra_loss": extra_loss}


class T1CGeoTargetDEQPlugin(T1BGeoTargetPlugin):
    """T1-C: 기하학적 국소 타깃 전파(T1-B) + 모듈 내부 1-Step DEQ(T1-A) 결합."""

    dna_id = "T1-C_geotarget_deq"
    slot = DNASlot.FEEDBACK_RULE
    code_complexity_lines = 72
    expect_firewall = True
    use_1step_deq_flag: bool = True


class T1DFreeBoundaryGatePlugin(T1CGeoTargetDEQPlugin):
    """T1-D: T1-C 베이스 위에 1변수 독립 ON/OFF — WaveField 자유경계 게이트(d-13 + d-6).

    추가 파라미터 0개:
      - d-13 (수용 vs 무시 차별 피드백): 진공 컷(`amp <= tau`) 순전파는 0.0 유지,
        역전파에서만 `raw_tau`에 경계 개방 탐색 기울기(STE)를 분리 제공.
      - d-6 (인접 대역 공유): 인접 파동 속도 대역 간 `raw_tau` 1D 라플라시안 평활화(`∇²τ`).
    """

    dna_id = "T1-D_free_boundary_gate"
    slot = DNASlot.BOUNDARY_GATE
    code_complexity_lines = 84
    expect_firewall = True
    use_1step_deq_flag: bool = True

    def __init__(self, dtp_alpha: float = 0.65, leak: float = 0.18, lap_weight: float = 0.08) -> None:
        super().__init__(dtp_alpha=dtp_alpha)
        self.leak = leak
        self.lap_weight = lap_weight

    def attach(self, shadow_model: Any) -> None:
        super().attach(shadow_model)
        for wf in _find_wave_fields(shadow_model):
            wf.free_boundary_gate = True
            wf.free_boundary_leak = self.leak

    def detach(self, shadow_model: Any) -> None:
        for wf in _find_wave_fields(shadow_model):
            wf.free_boundary_gate = False
        super().detach(shadow_model)

    def compute_local_signal(self, ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        sig = super().compute_local_signal(ctx)
        model = ctx["model"]
        extra = sig["extra_loss"] if (sig is not None and "extra_loss" in sig) else None
        for wf in _find_wave_fields(model):
            lap = self.lap_weight * wf.laplacian_smooth_loss()
            extra = lap if extra is None else (extra + lap)
        return {"extra_loss": extra} if extra is not None else None


def _local_occ_bce_dice_logits(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Task S `M0`과 동일한 가중 BCE(w_pos=1+2t) + Soft Dice 국소 공간 복원 손실."""
    p = torch.sigmoid(logits).clamp(1e-5, 1.0 - 1e-5)
    t = target.clamp(0.0, 1.0)
    bce_map = F.binary_cross_entropy(p, t, reduction="none")
    w_bce = (bce_map * (1.0 + 2.0 * t)).mean()
    inter = (p * t).sum()
    dice = 1.0 - (2.0 * inter + 1e-4) / (p.sum() + t.sum() + 1e-4)
    return 0.55 * w_bce + 0.45 * dice


class T1EOODLocalPlugin(DNAPlugin):
    """T1-E (방향 B 정밀 보강): M2/T1-A의 강점 + T1-B 공간 대역폭 + Block 0 OOD 기호·위치 불변성.

    Step 2 X-Ray 진단에서 적발된 `-18%p` OOD 갭의 3대 원인을 전역 방화벽(0.0)을 유지한 채 정면 돌파:
      1) M2 선형 국소 헤드 유지: `Task C 100%` 및 `Task S stage2_compression_identity 100% / w2aIoU 0.92` 사수!
      2) Block 0 OOD 불변성 & 입자 기하 보존 (평균 풀링 붕괴 방지!):
         - 문자 ID를 0으로 가린 순수 잉크 뷰(`char_ids=0`)와 원본 뷰 간 **입자별 자기지도 일관성 손실**
           (`encode_external(0, ink)` -> `ortho_projector`)로 미학습 OOD 아스키 기호 불변성 강제!
         - 입자별 초경량 기하 복원 프로브(`64 -> 6`: 정규화 3D 좌표 + 획 방향)로 16개 입자의 고유 획 정보 보존!
      3) Block 1 고대역폭 공간·교차모달·범위 국소 정렬:
         - 가중 BCE + Soft Dice 24×24 국소 공간 프로브 (`stage3_masked_inpainting` & `stage2_covering_novelty` 타격)
         - Block 1 내부 동일 클래스 `[시각 z1_a <-> 텍스트 z1_t]` 교차모달 광선 정렬
         - Block 0/1 텍스트 분기 D22 범위(scope) 국소 지도 (`stage1_d22_scope` 강화)
    """

    dna_id = "T1-E_ood_local"
    slot = DNASlot.FEEDBACK_RULE
    code_complexity_lines = 78
    expect_firewall = True
    use_1step_deq_flag: bool = False

    def attach(self, shadow_model: Any) -> None:
        # M2 선형 헤드를 그대로 유지해 Task C 100% 및 stage2 100% / w2aIoU 0.92+ 강점을 100% 흡수!
        shadow_model.set_feedback_mode("local_pc")
        shadow_model.use_1step_deq = self.use_1step_deq_flag
        if shadow_model.engine is not None:
            shadow_model.engine.use_1step_deq = self.use_1step_deq_flag

        d_h = int(shadow_model.d_h)
        dev = shadow_model.memory_atoms.device
        aux = nn.ModuleDict()
        if getattr(shadow_model, "modality", "") == "ascii_multimodal":
            # 1) Block 0 입자별 국소 기하 보존 프로브 (64 -> 6: [pos_norm(3), orient(3)], ~390 params!)
            aux["b0_particle_geo"] = nn.Linear(d_h, 6)
            # 2) Block 0/1 텍스트 분기 D22 범위(scope) 국소 헤드 (~260 params)
            aux["local_scope_b0"] = nn.Linear(d_h, 2)
            aux["local_scope_b1"] = nn.Linear(d_h, 2)
            # 3) Block 1 24x24 공간 점유율 2D 프로브 (~9.4k params, 추론 시 0 params!)
            aux["local_occ_fc"] = nn.Sequential(
                nn.LayerNorm(d_h),
                nn.Linear(d_h, 4 * 6 * 6),
                nn.GELU(),
            )
            aux["local_occ_conv"] = nn.Sequential(
                nn.Upsample(size=(24, 24), mode="bilinear", align_corners=False),
                nn.Conv2d(4, 1, kernel_size=3, padding=1),
            )
        shadow_model._t1e_aux = aux.to(dev)

    def detach(self, shadow_model: Any) -> None:
        shadow_model.use_1step_deq = False
        if shadow_model.engine is not None:
            shadow_model.engine.use_1step_deq = False
        if hasattr(shadow_model, "_t1e_aux"):
            delattr(shadow_model, "_t1e_aux")

    def compute_local_signal(self, ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        model = ctx["model"]
        out: Dict[str, Any] = ctx["out"]
        batch: Dict[str, torch.Tensor] = ctx["batch"]
        modality: str = ctx["modality"]
        aux = getattr(model, "_t1e_aux", None)
        if aux is None or modality != "ascii_multimodal":
            # Task C에서는 M2 챔피언 강점(100.0%) 그대로 보존!
            return None

        lbl = batch["labels"]
        scope_t = batch["scope_target"]
        has_asc = batch["has_ascii"]
        asc_m = has_asc & (scope_t == 0)
        txt_m = scope_t == 1
        extra_loss = model.memory_atoms.sum() * 0.0

        # =====================================================================
        # [Block 0 전용] 1) 기호-무시(Char-Blind) 자기지도 OOD 불변성 + 2) 입자별 기하 보존
        # (모두 Block 0 내부 입력만 사용 -> Block 1/2 전역 BP 누수 0.0!)
        # =====================================================================
        if (
            "_b0_asc_particles" in out
            and "_b0_asc_valid" in out
            and model.ascii_adapter is not None
            and bool(has_asc.any().item())
        ):
            x_part = out["_b0_asc_particles"]       # (B, K, d_h)
            v_part = out["_b0_asc_valid"]           # (B, K) bool
            has_f = has_asc.view(-1, 1, 1).to(x_part.dtype)
            vm_f = v_part.unsqueeze(-1).to(x_part.dtype) * has_f
            denom = vm_f.sum().clamp(min=1.0)

            # (A) 기호-무시(char_ids=0) + 랜덤 사분면 국소 가림(Self-Supervised JEPA/BYOL 뷰) 불변성 일치!
            #     -> Swap 테스트 중 ascii_adapter가 동결된 경우(requires_grad=False)에는 자동 스킵
            if any(p.requires_grad for p in model.ascii_adapter.parameters()):
                zero_chars = torch.zeros_like(batch["ascii_char_ids"])
                ink_in = batch["ascii_ink_feats"]
                # 뷰 1: 순수 잉크(기호 0) 뷰 -> 입자별 기호 불변성 강제
                x_blind, v_blind, _, _, _ = model.ascii_adapter.encode_external(zero_chars, ink_in)
                if model.ortho_projector is not None:
                    o_blind = model.ortho_projector(x_blind, v_blind, disable=False)
                    x_blind = o_blind.h_out
                diff_ab = ((x_part - x_blind.detach()) ** 2 * vm_f).sum() / (denom * x_part.size(-1))
                diff_ba = ((x_blind - x_part.detach()) ** 2 * vm_f).sum() / (denom * x_part.size(-1))
                extra_loss = extra_loss + 0.65 * 0.5 * (diff_ab + diff_ba)

                # 뷰 2: 순수 잉크 + 랜덤 국소 블록 가림(30% 면적 마스킹) -> 전역 풀링 가림 불변성(JEPA)!
                B_sz, _, H_g, W_g = ink_in.shape
                cut_mask = torch.ones((B_sz, 1, H_g, W_g), device=ink_in.device, dtype=ink_in.dtype)
                r0 = int(torch.randint(0, max(1, H_g - 8), (1,), device=ink_in.device).item())
                c0 = int(torch.randint(0, max(1, W_g - 8), (1,), device=ink_in.device).item())
                cut_mask[:, :, r0 : r0 + 8, c0 : c0 + 8] = 0.0
                x_occ, v_occ, _, _, _ = model.ascii_adapter.encode_external(zero_chars, ink_in * cut_mask)
                if model.ortho_projector is not None:
                    o_occ = model.ortho_projector(x_occ, v_occ, disable=False)
                    x_occ = o_occ.h_out
                v_occ_f = v_occ.unsqueeze(-1).to(x_occ.dtype)
                pool_occ = (x_occ * v_occ_f).sum(dim=1) / v_occ_f.sum(dim=1).clamp(min=1.0)
                pool_clean = out["_b0_asc_pool"]
                has_1d = has_asc.to(pool_occ.dtype)
                inv_cos = (1.0 - F.cosine_similarity(pool_occ, pool_clean.detach(), dim=-1)) * has_1d
                extra_loss = extra_loss + 0.40 * (inv_cos.sum() / has_1d.sum().clamp(min=1.0))

            # (B) 입자별 국소 3D 좌표 + 획 방향 복원 (평균 풀링에 의한 입자 다양성 붕괴 차단!)
            if "_b0_asc_pos" in out and "_b0_asc_orient" in out:
                pos_norm = (out["_b0_asc_pos"].detach() / max(1e-4, float(model.bounds))) * 2.0 - 1.0
                ori_t = out["_b0_asc_orient"].detach()
                geo_target = torch.cat([pos_norm, ori_t], dim=-1)  # (B, K, 6)
                geo_pred = aux["b0_particle_geo"](x_part)
                geo_mse = (((geo_pred - geo_target) ** 2) * vm_f).sum() / (denom * 6.0)
                extra_loss = extra_loss + 0.45 * geo_mse

        # =====================================================================
        # [Block 1 전용] 1) BCE+Dice 24x24 공간 프로브 + 2) 내부 교차모달 정렬 + 3) D22 범위 지도
        # =====================================================================
        if "_b1_asc_phys" in out and "target_occupancy" in batch and bool(asc_m.any().item()):
            z1_a = out["_b1_asc_phys"]
            occ_feat = aux["local_occ_fc"](z1_a[asc_m]).view(-1, 4, 6, 6)
            occ_logits = aux["local_occ_conv"](occ_feat).squeeze(1)
            extra_loss = extra_loss + 0.75 * _local_occ_bce_dice_logits(
                occ_logits, batch["target_occupancy"][asc_m]
            )

        if "_b0_txt_pool" in out and "_b1_txt_phys" in out:
            x0_t = out["_b0_txt_pool"]
            z1_t = out["_b1_txt_phys"]
            extra_loss = extra_loss + 0.50 * F.cross_entropy(aux["local_scope_b0"](x0_t), scope_t)
            extra_loss = extra_loss + 0.65 * F.cross_entropy(aux["local_scope_b1"](z1_t), scope_t)

            # Block 1 내부 교차모달 광선 정렬 (시각 z1_a <-> 텍스트 z1_t, 동일 사물 클래스 밀착!)
            if "_b1_asc_phys" in out and bool(asc_m.any().item()) and bool(txt_m.any().item()):
                va = F.normalize(out["_b1_asc_phys"], dim=-1, eps=1e-6)
                vt = F.normalize(z1_t, dim=-1, eps=1e-6)
                align_terms: List[torch.Tensor] = []
                n_cls = int(model.num_classes)
                for c in range(n_cls):
                    ma = asc_m & (lbl == c)
                    mt = txt_m & (lbl == c)
                    if bool(ma.any().item()) and bool(mt.any().item()):
                        pa = F.normalize(va[ma].mean(dim=0), dim=-1, eps=1e-6)
                        pt = F.normalize(vt[mt].mean(dim=0), dim=-1, eps=1e-6)
                        align_terms.append(1.0 - (pa * pt).sum())
                if align_terms:
                    extra_loss = extra_loss + 0.40 * torch.stack(align_terms).mean()

        return {"extra_loss": extra_loss}


class T1EOODLocalDEQPlugin(T1EOODLocalPlugin):
    """T1-E-DEQ: T1-E(Block 0 OOD 불변 + Block 1 BCE-Dice/교차모달) + T1-A 내부 1-Step DEQ 결합."""

    dna_id = "T1-E_ood_local_deq"
    slot = DNASlot.FEEDBACK_RULE
    code_complexity_lines = 82
    expect_firewall = True
    use_1step_deq_flag: bool = True


def build_step2_t1_contenders(only_ids: Optional[List[str]] = None) -> List[tuple[str, str, DNAPlugin]]:
    """Step 2 배치 대결 공식 후보 라인업을 반환한다."""
    all_contenders: List[tuple[str, str, DNAPlugin]] = [
        ("M0_full_bptt", "M0: Full BPTT (Ceiling)", M0FullBPTTPlugin()),
        ("M2_local_pc", "M2: Local PC (Champion)", M2LocalPCPlugin()),
        ("T1-A_local_deq", "T1-A: Local-DEQ (M2+M1)", T1ALocalDEQPlugin()),
        ("T1-B_geo_target", "T1-B: GeoTarget (DTP)", T1BGeoTargetPlugin()),
        ("T1-C_geotarget_deq", "T1-C: GeoTarget+DEQ", T1CGeoTargetDEQPlugin()),
        ("T1-D_free_boundary_gate", "T1-D: T1-C + FreeBnd(d13/d6)", T1DFreeBoundaryGatePlugin()),
        ("T1-E_ood_local", "T1-E: OOD-Inv Local (B0+B1)", T1EOODLocalPlugin()),
        ("T1-E_ood_local_deq", "T1-E-DEQ: T1-E + 1-Step DEQ", T1EOODLocalDEQPlugin()),
    ]
    if only_ids is None:
        return all_contenders[:6]
    wanted = set(only_ids)
    return [c for c in all_contenders if c[0] in wanted]
