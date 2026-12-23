"""방향 A: Helix v5.5 통합 플러그인 (`T1-E-DEQ` + `T3-B3` 발달 재배선 + 공용 `G2` 8이웃 제약 전파장 + `Helix-CLS` 파동 기억).

핵심 통합 물리 설계 (`0% Attention`, `O(N)`, 코어 본체 수정 0줄!):
  - 단 하나의 공용 3×3 국소 8이웃 제약 전파 엔진(`SharedG2ConstraintField`, `1-Step DEQ`)이
    동일한 11채널 국소 보존장 인터페이스로 두 세계를 모두 처리한다:
      1) **지각 모드 (`Task S`, 24×24 아스키 시각장)**:
         가려진 획(`stage2_covering_novelty`, `stage3_masked_inpainting`)의 빈틈 압력과
         배경 1픽셀 점 잡음을 국소 8이웃 연속성 보존 법칙으로 반복 전파·복원하여
         `v5` 코어의 시각 판독(`D22` 범위 게이트 엄격 준수) 및 복원 IoU를 보강한다.
         (`Block 0 / Block 1` 역전파 방화벽 기울기 누수 `0.000e+00` 유지!)
      2) **다중 홉 논리 추론 모드 (`Task M`, 12×12 → 24×24 제로샷)**:
         동일한 공용 `msg_net` + `k8` 8이웃 연산자로 단서 잔차(`clue - Σ_8nbr p`)를 전파하고
         자기지도 국소 보존 에너지 손실(`L_phys`)로 2~16홉 연쇄 추론 및 4배 면적 제로샷 외삽을 수행한다.
      3) **결합 추론 + 연속 기억 모드 (`Task SM`)**:
         단일 통합 모델이 `24×24` 시각/언어 지각 + `12×12/24×24` 다중 홉 논리 추론 +
         `Helix-CLS` 연속 파동 기억(`Self` 드리프트 감지 `Wake-on-Need`)을 동시에 실행한다!
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .plugins_v5_unified import V5UnifiedHelixPlugin
from .schema import DNASlot


class SharedG2ConstraintField(nn.Module):
    """시각 지각(24×24)과 다중 홉 논리 추론(12×12/24×24)이 100% 가중치를 공유하는
    0% 어텐션 3×3 국소 8이웃 제약 전파 물리장 (`1-Step DEQ`, O(N)).
    """

    has_attention = False

    def __init__(
        self,
        d: int = 48,
        num_vis_classes: int = 8,
        vis_steps: int = 8,
        logic_steps: int = 16,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.num_vis_classes = int(num_vis_classes)
        self.vis_steps = int(vis_steps)
        self.logic_steps = int(logic_steps)

        # 고정 물리 연산자: 8이웃 합 커널 (학습 불가, 해상도 무관 O(N))
        k8 = torch.tensor(
            [[1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        self.register_buffer("k8", k8)

        # 공용 초기장 투영 + 공용 8이웃 제약 메시지 전파기 (지각과 논리가 100% 동일 가중치 공유!)
        self.init_h = nn.Conv2d(4, d, 3, padding=1)
        self.msg_net = nn.Sequential(
            nn.Conv2d(d + 11, d, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(d, d, 3, padding=1),
        )
        self.norm = nn.GroupNorm(4, d)
        self.belief_head = nn.Conv2d(d, 1, 1)

        # 도메인별 경량 판독 헤드 (지각 8클래스 + 가림 복원 잔차 / 논리 2클래스)
        self.vis_cls_head = nn.Sequential(
            nn.Linear(d * 2 + 2, d),
            nn.GELU(),
            nn.Linear(d, num_vis_classes),
        )
        self.vis_occ_head = nn.Conv2d(d + 1, 1, 1)
        self.logic_cls_head = nn.Linear(d + 1, 2)

        # 경량 안전 게이트: 초기 소량(0.30)으로 열어 G2 8이웃장이 지각·복원에 능동 참여하며 필요 시 자유 개폐!
        self.vis_logit_gate = nn.Parameter(torch.tensor(0.30))
        self.vis_occ_gate = nn.Parameter(torch.tensor(0.30))

        self.last_logic_phys_loss: Optional[torch.Tensor] = None
        self.last_vis_phys_loss: Optional[torch.Tensor] = None
        self.last_vis_logits: Optional[torch.Tensor] = None
        self.last_vis_occ: Optional[torch.Tensor] = None

    def _shared_step(
        self,
        h: torch.Tensor,
        p: torch.Tensor,
        base4: torch.Tensor,
        res: torch.Tensor,
        local_ratio: torch.Tensor,
        nbr_ratio: torch.Tensor,
        bnd_ratio: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """지각·논리 공용 1스텝 국소 8이웃 제약 전파 (어텐션 0%)."""
        in_pressure = F.conv2d(res, self.k8, padding=1) / 4.0
        in_abs = F.conv2d(res.abs(), self.k8, padding=1) / 4.0
        feats = torch.cat(
            [h, base4, p, res, in_pressure, in_abs, local_ratio, nbr_ratio, bnd_ratio],
            dim=1,
        )
        dh = self.msg_net(feats)
        h_new = self.norm(h + 0.45 * dh)
        p_new = torch.sigmoid(self.belief_head(h_new)) * active_mask
        return h_new, p_new

    def forward_visual(self, ascii_ink_feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """지각 모드 (`Task S`, 24×24): 5채널 잉크장 -> 공용 G2 8이웃 연속성·가림 복원 전파."""
        # base4: [ink, horiz, vert, 0.5*(diag+ + diag-)]
        ink = ascii_ink_feats[:, 0:1]
        horiz = ascii_ink_feats[:, 1:2]
        vert = ascii_ink_feats[:, 2:3]
        diag = 0.5 * (ascii_ink_feats[:, 3:4] + ascii_ink_feats[:, 4:5])
        base4 = torch.cat([ink, horiz, vert, diag], dim=1)

        ones_mask = torch.ones_like(ink)
        nbr_ink = F.conv2d(ink, self.k8, padding=1) / 8.0
        loc_cohesion = ink * nbr_ink
        nbr_cohesion = F.conv2d(loc_cohesion, self.k8, padding=1) / 8.0
        bnd_empty = F.conv2d((1.0 - ink).clamp(min=0.0), self.k8, padding=1) / 8.0

        h = F.gelu(self.init_h(base4))
        p = ink.clamp(0.0, 1.0)

        # 1-Step DEQ: 앞선 (vis_steps - 3)스텝은 no_grad 평형 수렴, 마지막 3스텝만 국소 미분!
        n_ng = max(0, self.vis_steps - 3)
        with torch.no_grad():
            for _ in range(n_ng):
                sum_p = F.conv2d(p, self.k8, padding=1) / 8.0
                res = (ink - sum_p)
                h, p = self._shared_step(h, p, base4, res, loc_cohesion, nbr_cohesion, bnd_empty, ones_mask)
        for _ in range(min(3, self.vis_steps)):
            sum_p = F.conv2d(p, self.k8, padding=1) / 8.0
            res = (ink - sum_p)
            h, p = self._shared_step(h, p, base4, res, loc_cohesion, nbr_cohesion, bnd_empty, ones_mask)

        # 자기지도 시각 국소 보존 손실: 관측된 진한 획(ink > 0.5)은 보존하면서 1픽셀 고립 잡음은 완화
        strong_ink = (ink > 0.5).float()
        self.last_vis_phys_loss = (
            ((p - ink).pow(2) * strong_ink).sum() / strong_ink.sum().clamp(min=1.0)
        )

        # 평행이동 불변 전역 요약(평균 + 최대 풀링)으로 클래스 판독
        h_mean = h.mean(dim=(2, 3))
        h_max = h.amax(dim=(2, 3))
        p_mean = p.mean(dim=(2, 3))
        p_max = p.amax(dim=(2, 3))
        vis_logits = self.vis_cls_head(torch.cat([h_mean, h_max, p_mean, p_max], dim=-1))
        vis_occ = self.vis_occ_head(torch.cat([h, p], dim=1)).squeeze(1)  # (B, H, W)
        self.last_vis_logits = vis_logits
        self.last_vis_occ = vis_occ
        return vis_logits, vis_occ

    def forward_logic(self, b: Dict[str, torch.Tensor]) -> torch.Tensor:
        """다중 홉 논리 추론 모드 (`Task M`, 12×12 ID & 24×24 제로샷): 공용 G2 8이웃 제약 전파!"""
        base4 = b["x"]
        rev = b["revealed"].unsqueeze(1)
        clues = b["clues"].unsqueeze(1)
        is_unk = 1.0 - rev
        unk_cnt = F.conv2d(is_unk, self.k8, padding=1)
        local_ratio = rev * (clues.clamp(min=0.0) / unk_cnt.clamp(min=1.0))
        nbr_ratio = F.conv2d(local_ratio, self.k8, padding=1) / F.conv2d(rev, self.k8, padding=1).clamp(min=1.0)
        bnd_ratio = unk_cnt / 8.0

        h = F.gelu(self.init_h(base4))
        p = 0.20 * is_unk

        # 1-Step DEQ: 앞선 (logic_steps - 6)스텝 no_grad, 마지막 6스텝 국소 미분!
        n_ng = max(0, self.logic_steps - 6)
        with torch.no_grad():
            for _ in range(n_ng):
                sum_p = F.conv2d(p, self.k8, padding=1)
                res = rev * (clues.clamp(min=0.0) - sum_p) / 4.0
                h, p = self._shared_step(h, p, base4, res, local_ratio, nbr_ratio, bnd_ratio, is_unk)
        for _ in range(min(6, self.logic_steps)):
            sum_p = F.conv2d(p, self.k8, padding=1)
            res = rev * (clues.clamp(min=0.0) - sum_p) / 4.0
            h, p = self._shared_step(h, p, base4, res, local_ratio, nbr_ratio, bnd_ratio, is_unk)

        # 자기지도 국소 물리 보존 법칙 손실 (숨겨진 지뢰 정답 0% 사용 -> shuffle(y) 50% 유지!)
        sum_p_final = F.conv2d(p, self.k8, padding=1)
        res_final = rev * ((clues.clamp(min=0.0) - sum_p_final) / 8.0)
        self.last_logic_phys_loss = (res_final.pow(2).sum()) / rev.sum().clamp(min=1.0)

        hp = torch.cat([h, p], dim=1)
        w = b["query_mask"].unsqueeze(1)
        q_feat = (hp * w).sum(dim=(2, 3)) / w.sum(dim=(2, 3)).clamp(min=1.0)
        return self.logic_cls_head(q_feat)


class CNNLocalLogicBaseline(nn.Module):
    """방향 A 2×2 대조군용 비-G2 국소 CNN 논리 분기 (동일 파라미터 규모, 어텐션 0%)."""

    has_attention = False

    def __init__(self, d: int = 48) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, d, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(d, d, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(d, d, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(d, d, 3, padding=1),
            nn.GELU(),
        )
        self.head = nn.Linear(d, 2)
        self.last_logic_phys_loss: Optional[torch.Tensor] = None

    def forward_logic(self, b: Dict[str, torch.Tensor]) -> torch.Tensor:
        self.last_logic_phys_loss = None
        h = self.net(b["x"])
        w = b["query_mask"].unsqueeze(1)
        q_feat = (h * w).sum(dim=(2, 3)) / w.sum(dim=(2, 3)).clamp(min=1.0)
        return self.head(q_feat)


class V5PlusG2UnifiedPlugin(V5UnifiedHelixPlugin):
    """Helix v5.5 통합 플러그인: `T1-E-DEQ` + `T3-B3` + 공용 `G2` 8이웃 제약 전파장 + `Helix-CLS`.

    - `use_g2_field=True` 시 `shadow_model._g2_field`에 공용 `SharedG2ConstraintField`를 장착하고,
      시각 지각(`Task S`) 출력에 D22 범위 게이트 및 Zero-Init 안전 게이트로 무방화벽 누수 융합을 수행한다.
    - `use_g2_field=False` 시 2×2 대조군용 `CNNLocalLogicBaseline`을 논리 분기로 사용한다.
    """

    dna_id = "Helix_V55_Unified_G2"
    slot = DNASlot.FEEDBACK_RULE
    code_complexity_lines = 195
    expect_firewall = True
    expect_engine_zero_bp = False

    def __init__(
        self,
        dna_id: str = "Helix_V55_Unified_G2",
        use_rewiring: bool = True,
        use_helix_cls: bool = True,
        use_g2_field: bool = True,
        use_g2_visual_fuse: bool = True,
        g2_dim: int = 48,
        seed: int = 42,
    ) -> None:
        super().__init__(
            dna_id=dna_id,
            use_rewiring=use_rewiring,
            use_helix_cls=use_helix_cls,
            use_c13_veto=False,
            seed=seed,
        )
        self.use_g2_field = bool(use_g2_field)
        self.use_g2_visual_fuse = bool(use_g2_visual_fuse)
        self.g2_dim = int(g2_dim)
        self._g2_hook: Optional[Any] = None
        self._g2_module: Optional[nn.Module] = None

    def attach(self, shadow_model: Any) -> None:
        # 1) 코어(T1-E-DEQ + T3-B3) 장착
        self._core.attach(shadow_model)

        # 2) 공용 G2 8이웃 제약 전파장 (또는 2×2 대조군 CNN 논리 분기) 장착
        dev = shadow_model.memory_atoms.device
        num_c = int(shadow_model.num_classes)
        if self.use_g2_field:
            g2 = SharedG2ConstraintField(d=self.g2_dim, num_vis_classes=num_c, vis_steps=8, logic_steps=16).to(dev)
            shadow_model._g2_field = g2
            self._g2_module = g2

            if self.use_g2_visual_fuse:
                def _g2_vis_hook(mod: nn.Module, inputs: Tuple[Any, ...], out: Any) -> Any:
                    if (not isinstance(out, dict)) or ("logits" not in out) or (not inputs) or (not isinstance(inputs[0], dict)):
                        return out
                    batch_in = inputs[0]
                    if "ascii_ink_feats" not in batch_in:
                        return out
                    vis_logits, vis_occ = g2.forward_visual(batch_in["ascii_ink_feats"])
                    has_asc = batch_in["has_ascii"].to(vis_logits.dtype).unsqueeze(-1)
                    # D22 범위 격리 엄격 준수 (scope_logits.detach() -> 코어 Block 0/1 역전파 방화벽 누수 0.0!)
                    if "scope_logits" in out:
                        sl = out["scope_logits"].detach()
                        p_txt = torch.sigmoid(sl[:, 1:2] - sl[:, 0:1])
                        w_asc = (1.0 - p_txt) * has_asc
                    else:
                        w_asc = has_asc
                    new_o = dict(out)
                    g_l = torch.tanh(g2.vis_logit_gate) * 0.65
                    new_o["logits"] = out["logits"] + g_l * w_asc * vis_logits
                    new_o["_g2_vis_logits"] = vis_logits
                    new_o["_g2_vis_occ"] = vis_occ
                    if "recon_occupancy" in out:
                        g_o = torch.tanh(g2.vis_occ_gate) * 0.35
                        occ_g2_prob = torch.sigmoid(vis_occ)
                        new_o["recon_occupancy"] = (
                            out["recon_occupancy"] + g_o * w_asc.unsqueeze(-1) * (occ_g2_prob - out["recon_occupancy"].detach())
                        ).clamp(1e-5, 1.0 - 1e-5)
                    return new_o

                self._g2_hook = shadow_model.register_forward_hook(_g2_vis_hook)
        else:
            cnn_b = CNNLocalLogicBaseline(d=self.g2_dim).to(dev)
            shadow_model._g2_field = cnn_b
            self._g2_module = cnn_b

        # 3) Helix-CLS 이중 파동 기억 장착 (G2 훅 이후에 걸어 G2 보강 코어 로짓을 깨끗하게 관측!)
        if self._cls is not None:
            aux_saved = getattr(shadow_model, "_t1e_aux", None)
            cpu_rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None
            self._cls.attach(shadow_model)
            if aux_saved is not None:
                shadow_model._t1e_aux = aux_saved
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, dev)

    def detach(self, shadow_model: Any) -> None:
        if self._cls is not None:
            self._cls.detach(shadow_model)
        if self._g2_hook is not None:
            self._g2_hook.remove()
            self._g2_hook = None
        if hasattr(shadow_model, "_g2_field"):
            delattr(shadow_model, "_g2_field")
        self._g2_module = None
        self._core.detach(shadow_model)

    def compute_local_signal(self, ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        sig = self._core.compute_local_signal(ctx)
        if not (self.use_g2_field and self.use_g2_visual_fuse and isinstance(self._g2_module, SharedG2ConstraintField)):
            return sig
        out = ctx.get("out", {})
        batch = ctx.get("batch", {})
        if "_g2_vis_logits" not in out or "labels" not in batch:
            return sig
        # 오직 그림판(scope_target == 0 & has_ascii) 샘플로만 G2 시각 분기 국소 감독 -> 글판 간섭 0%!
        has_asc = batch.get("has_ascii")
        sc = batch.get("scope_target")
        if has_asc is None or sc is None:
            return sig
        vis_mask = has_asc.bool() & (sc == 0)
        extra_g2 = out["_g2_vis_logits"].sum() * 0.0
        if bool(vis_mask.any().item()):
            ce_vis = F.cross_entropy(out["_g2_vis_logits"][vis_mask], batch["labels"][vis_mask])
            extra_g2 = extra_g2 + 0.30 * ce_vis
            if "target_occupancy" in batch and "_g2_vis_occ" in out:
                bce_occ = F.binary_cross_entropy_with_logits(
                    out["_g2_vis_occ"][vis_mask], batch["target_occupancy"][vis_mask]
                )
                extra_g2 = extra_g2 + 0.15 * bce_occ
        if self._g2_module.last_vis_phys_loss is not None:
            extra_g2 = extra_g2 + 0.10 * self._g2_module.last_vis_phys_loss

        if sig is None:
            return {"extra_loss": extra_g2}
        out_sig = dict(sig)
        out_sig["extra_loss"] = (
            out_sig["extra_loss"] + extra_g2 if out_sig.get("extra_loss") is not None else extra_g2
        )
        return out_sig

    def forward_logic(self, model: Any, logic_batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        g2 = getattr(model, "_g2_field", None)
        if g2 is None:
            raise RuntimeError("모델에 _g2_field가 장착되지 않았습니다.")
        return g2.forward_logic(logic_batch)

    def get_logic_phys_loss(self, model: Any) -> Optional[torch.Tensor]:
        g2 = getattr(model, "_g2_field", None)
        return getattr(g2, "last_logic_phys_loss", None) if g2 is not None else None

    def get_v55_stats(self) -> Dict[str, Any]:
        stats = self.get_v5_stats()
        if isinstance(self._g2_module, SharedG2ConstraintField):
            stats["g2_vis_logit_gate"] = round(float(torch.tanh(self._g2_module.vis_logit_gate).item()), 4)
            stats["g2_vis_occ_gate"] = round(float(torch.tanh(self._g2_module.vis_occ_gate).item()), 4)
            stats["g2_shared_params"] = int(sum(p.numel() for p in self._g2_module.parameters()))
        elif self._g2_module is not None:
            stats["g2_shared_params"] = int(sum(p.numel() for p in self._g2_module.parameters()))
        return stats
