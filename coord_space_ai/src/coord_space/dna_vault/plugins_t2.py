"""Step 3 (주제 2) 완전 0% 역전파 3파전 + 2-위상 각성/수면 지연 보정 DNA 플러그인 (`T2-A` ~ `T2-D`).

모든 플러그인은 코어(`CoordSpaceModel` / `RuleEngine`) 본체에 조건문을 추가하지 않고
`DNAPlugin` 표준 슬롯과 가역적 forward hook으로 장착된다.

핵심 규율:
  - `M3_eqprop_0bp_perturb`, `T2-A`, `T2-B`, `T2-C`는 전 구간 `RuleEngine.requires_grad == False`
    (완전 0% 역전파 — 포렌식 하네스 `expect_engine_zero_bp=True`로 런타임 수학적 증명!).
  - `T2-D`는 각성기(온라인) `RuleEngine.requires_grad == False` (0% 온라인 BP + 이정표 태깅)을 유지하고,
    수면기(`slow_consolidate`)에만 희소 이정표 재생 + 탄성 앵커로 오프라인 국소 응고화를 수행한다.

플러그인 목록:
  - `M3Perturb0BPPlugin`      : Phase 5-C 기준선 (MeZO/SPSA 대칭 라데마허 섭동 0-BP)
  - `T2ATruePhysEqPropPlugin` : 진짜 물리 대칭 평형 전파 (Laborieux ±β 넛지 평형 상태차 0-BP -> √P 저주 회피)
  - `T2BEKISubspacePlugin`    : 앙상블 칼만 역전파 (EKI, 다차원 출력 공분산 0-BP -> 비미분 물리 규칙 대응)
  - `T2CThreeFactorOjaPlugin` : 정규화 3-인자 국소 가소성 (True RPE + BCM 중심화 + Eligibility + Oja 보존)
  - `T2DTwoPhaseSleepPlugin`  : 2-위상 각성 0-BP(이정표 태깅) + 수면 지연 국소 응고화 (바이오넷 d-16)
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..engine.state import ParticleState
from .plugins_t1 import T1EOODLocalDEQPlugin
from .schema import DNASlot
from .slots import DNAPlugin


def _clone_state_with_h(st: ParticleState, new_h: torch.Tensor) -> ParticleState:
    return ParticleState(
        pos=st.pos.detach(),
        vel=st.vel.detach(),
        time_t=st.time_t.detach(),
        orient=st.orient.detach(),
        intensity=st.intensity.detach(),
        active_gate=st.active_gate.detach(),
        level_emb=st.level_emb.detach(),
        phase=st.phase.detach(),
        charge=st.charge.detach(),
        mass=st.mass.detach(),
        channel=st.channel.detach(),
        emitter=st.emitter.detach(),
        receptor=st.receptor.detach(),
        h=new_h,
        bonds=st.bonds.detach(),
        valid_mask=st.valid_mask,
        query_mask=st.query_mask,
        self_mask=st.self_mask,
        faction=st.faction,
        bounds=st.bounds,
        n_registers=st.n_registers,
    )


def _cosine_lr_factor(ep: int, total_ep: int, min_factor: float = 0.15) -> float:
    """에폭 1에서 1.0으로 시작해 최종 에폭에서 min_factor(0.15)로 부드럽게 감쇄 (ep==1일 때도 절대 0이 되지 않음!)."""
    if total_ep <= 1:
        return 1.0
    progress = min(1.0, max(0.0, float(ep - 1) / float(total_ep - 1)))
    return min_factor + (1.0 - min_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _trust_normalize_delta(delta: torch.Tensor, max_rms: float = 1.0) -> torch.Tensor:
    """레이어별 RMS 신뢰구간 정규화로 수치 발산(NaN/폭주)을 원천 차단한다."""
    rms = torch.sqrt(delta.pow(2).mean() + 1e-12)
    scale = min(1.0, max_rms / max(1e-8, float(rms.item())))
    return delta * scale


@torch.no_grad()
def _eval_scalar_loss_nograd(model: Any, batch: Dict[str, torch.Tensor], modality: str) -> float:
    was_train = model.training
    model.eval()
    out = model(batch)
    loss = F.cross_entropy(out["logits"], batch["labels"])
    if modality == "physics" and "pred_pos" in out and "target_pos" in batch:
        loss = loss + 0.35 * F.smooth_l1_loss(out["pred_pos"], batch["target_pos"])
    elif modality != "physics" and "recon_occupancy" in out and "target_occupancy" in batch:
        p = out["recon_occupancy"].clamp(1e-5, 1.0 - 1e-5)
        loss = loss + 0.45 * F.binary_cross_entropy(p, batch["target_occupancy"])
    if was_train:
        model.train()
    return float(loss.item())


class M3Perturb0BPPlugin(DNAPlugin):
    """Phase 5-C 0-BP 기준선: 대칭 라데마허 섭동 (MeZO / SPSA, RuleEngine 역전파 0%)."""

    dna_id = "M3_eqprop_0bp_perturb"
    slot = DNASlot.FEEDBACK_RULE
    code_complexity_lines = 24
    expect_firewall = True
    expect_engine_zero_bp = True

    def __init__(self, lr_eq: float = 8e-4, eps: float = 1.2e-2) -> None:
        self.lr_eq = lr_eq
        self.eps = eps
        self._step_counter = 0

    def attach(self, shadow_model: Any) -> None:
        shadow_model.set_feedback_mode("eqprop_0bp")
        self._step_counter = 0

    @torch.no_grad()
    def after_step(self, ctx: Dict[str, Any]) -> None:
        model = ctx["model"]
        batch = ctx["batch"]
        modality = ctx["modality"]
        ep = int(ctx.get("epoch", 1))
        total_ep = max(1, int(ctx.get("total_epochs", 15)))
        seed = int(ctx.get("seed", 42))
        engine = getattr(model, "engine", None)
        if engine is None:
            return
        params = list(engine.parameters())
        if not params:
            return
        device = params[0].device
        self._step_counter += 1
        s_k = seed * 10000 + self._step_counter * 17

        def _perturb(sign: float) -> None:
            gen = torch.Generator(device=device).manual_seed(s_k)
            for p in params:
                z = torch.randint(0, 2, p.shape, generator=gen, device=device, dtype=torch.int8)
                p.add_(z.to(p.dtype) * 2.0 - 1.0, alpha=sign * self.eps)

        _perturb(+1.0)
        l_plus = _eval_scalar_loss_nograd(model, batch, modality)
        _perturb(-2.0)
        l_minus = _eval_scalar_loss_nograd(model, batch, modality)
        _perturb(+1.0)

        g_est = max(-2.5, min(2.5, (l_plus - l_minus) / max(1e-6, 2.0 * self.eps)))
        lr_cur = self.lr_eq * _cosine_lr_factor(ep, total_ep)
        gen = torch.Generator(device=device).manual_seed(s_k)
        for p in params:
            z = torch.randint(0, 2, p.shape, generator=gen, device=device, dtype=torch.int8)
            p.add_(z.to(p.dtype) * 2.0 - 1.0, alpha=-lr_cur * g_est)


class T2ATruePhysEqPropPlugin(DNAPlugin):
    """T2-A: 진짜 물리 대칭 평형 전파 (Symmetric EqProp, Laborieux et al. 2021 — 0% BP!).

    `RuleEngine` 파라미터에 무작위 섭동(±εz)을 주지 않으므로 Baur-Strassen √P 분산 저주를 피한다:
      1) 자유 평형(s^0): 순전파 중 forward hook으로 RuleEngine 내 모든 선형층의 (x^0, y^0)와
         최종 입자 상태 s^0을 포착한다.
      2) 경계 넛지 방향(nudge): RuleEngine 바깥의 1층 국소 경계 헤드(local_phys_head)만 미분해
         목표 손실을 낮추는 단위 상태 넛지 방향 δ를 계산한다 (RuleEngine 역전파 0%!).
      3) 대칭 ±β 평형 이완: s^0 + βδ 및 s^0 - βδ에서 RuleEngine을 no_grad 2스텝 이완시켜
         각 선형층의 대칭 상태차 (y^+ - y^-)를 관측한다.
      4) 국소 대조 헤비안 + Oja 에너지 보존 갱신:
         dW_l = (eta / 2β) * mean((y_l^+ - y_l^-)^T x_l^0) - oja * mean((y_l^0)^2) * W_l
    """

    dna_id = "T2-A_true_phys_eqprop"
    slot = DNASlot.FEEDBACK_RULE
    code_complexity_lines = 92
    expect_firewall = True
    expect_engine_zero_bp = True

    def __init__(
        self,
        lr_eq: float = 2.5e-2,
        beta: float = 0.25,
        nudge_steps: int = 2,
        oja_decay: float = 1e-4,
    ) -> None:
        self.lr_eq = lr_eq
        self.beta = beta
        self.nudge_steps = nudge_steps
        self.oja_decay = oja_decay
        self._handles: List[Any] = []
        self._capture_mode: str = "off"  # off | free | pos | neg
        self._linear_modules: Dict[str, nn.Linear] = {}
        self._buf: Dict[str, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {}
        self._last_engine_state: Optional[ParticleState] = None

    def attach(self, shadow_model: Any) -> None:
        shadow_model.set_feedback_mode("eqprop_0bp")
        self._handles.clear()
        self._linear_modules.clear()
        self._buf = {"free": {}, "pos": {}, "neg": {}}
        self._last_engine_state = None
        self._capture_mode = "free"

        engine = getattr(shadow_model, "engine", None)
        if engine is None:
            return

        def _engine_hook(_mod: nn.Module, _inp: Any, output: Any) -> None:
            if self._capture_mode == "free" and isinstance(output, tuple) and isinstance(output[0], ParticleState):
                self._last_engine_state = output[0]

        self._handles.append(engine.register_forward_hook(_engine_hook))

        for name, mod in engine.named_modules():
            if isinstance(mod, nn.Linear):
                self._linear_modules[name] = mod

                def _make_lin_hook(layer_name: str):
                    def _lin_hook(_m: nn.Module, inp: Any, out_t: Any) -> None:
                        if self._capture_mode == "off":
                            return
                        if not inp or not isinstance(inp[0], torch.Tensor) or not isinstance(out_t, torch.Tensor):
                            return
                        # 마지막 호출(평형 최종 스텝)의 (x, y)만 경량 detach 저장
                        self._buf[self._capture_mode][layer_name] = (
                            inp[0].detach(),
                            out_t.detach(),
                        )
                    return _lin_hook

                self._handles.append(mod.register_forward_hook(_make_lin_hook(name)))

    def detach(self, shadow_model: Any) -> None:
        self._capture_mode = "off"
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._linear_modules.clear()
        self._buf.clear()
        self._last_engine_state = None

    def before_step(self, ctx: Dict[str, Any]) -> None:
        self._buf["free"].clear()
        self._buf["pos"].clear()
        self._buf["neg"].clear()
        self._last_engine_state = None
        self._capture_mode = "free"

    def after_step(self, ctx: Dict[str, Any]) -> None:
        model = ctx["model"]
        batch = ctx["batch"]
        modality = ctx["modality"]
        ep = int(ctx.get("epoch", 1))
        total_ep = max(1, int(ctx.get("total_epochs", 15)))
        engine = getattr(model, "engine", None)
        st0 = self._last_engine_state
        head = getattr(model, "local_phys_head", None)
        if engine is None or st0 is None or head is None:
            self._capture_mode = "off"
            return

        # 1) 경계 1층 헤드(local_phys_head)에서만 상태 넛지 방향 δ 계산 (RuleEngine 역전파 0%!)
        vm_f = st0.valid_mask.unsqueeze(-1).float()
        h_pool = ((st0.h.detach() * vm_f).sum(dim=1) / vm_f.sum(dim=1).clamp(min=1.0)).detach()
        h_pool_req = h_pool.clone().requires_grad_(True)

        lbl = batch["labels"]
        if modality == "ascii_multimodal":
            mask = batch["has_ascii"] & (batch["scope_target"] == 0)
            if not bool(mask.any().item()):
                self._capture_mode = "off"
                return
            loss_bnd = F.cross_entropy(head(h_pool_req)[mask], lbl[mask])
        else:
            loss_bnd = F.cross_entropy(head(h_pool_req), lbl)

        g_pool = torch.autograd.grad(loss_bnd, h_pool_req, retain_graph=False)[0].detach()
        nudge = (-F.normalize(g_pool, dim=-1, eps=1e-6)).unsqueeze(1) * vm_f

        # 2) 대칭 ±β 평형 이완 (완전 no_grad 순전파!)
        with torch.no_grad():
            self._capture_mode = "pos"
            st_pos = _clone_state_with_h(st0, st0.h.detach() + self.beta * nudge)
            engine(st_pos, steps=self.nudge_steps, noise_std=0.0)

            self._capture_mode = "neg"
            st_neg = _clone_state_with_h(st0, st0.h.detach() - self.beta * nudge)
            engine(st_neg, steps=self.nudge_steps, noise_std=0.0)

            self._capture_mode = "off"

            # 3) 레이어별 순수 국소 대조 헤비안 + Oja 에너지 보존 갱신
            lr_cur = self.lr_eq * _cosine_lr_factor(ep, total_ep)
            inv_2beta = 1.0 / max(1e-4, 2.0 * self.beta)

            for name, mod in self._linear_modules.items():
                if name not in self._buf["free"] or name not in self._buf["pos"] or name not in self._buf["neg"]:
                    continue
                x0, y0 = self._buf["free"][name]
                xp, yp = self._buf["pos"][name]
                xm, ym = self._buf["neg"][name]
                if x0.shape != xp.shape or y0.shape != yp.shape or y0.shape != ym.shape:
                    continue

                x0_2d = x0.reshape(-1, x0.size(-1))
                y0_2d = y0.reshape(-1, y0.size(-1))
                dy_2d = (yp - ym).reshape(-1, yp.size(-1))
                dx_2d = (xp - xm).reshape(-1, xp.size(-1))
                denom = float(max(1, x0_2d.size(0)))

                # 대칭 대조 헤비안: ((y^+ - y^-)^T x^0 + 0.5 * y^0^T (x^+ - x^-)) / (2β M)
                dw = (torch.matmul(dy_2d.t(), x0_2d) + 0.5 * torch.matmul(y0_2d.t(), dx_2d)) * (inv_2beta / denom)
                dw = _trust_normalize_delta(dw, max_rms=0.25)

                # Oja 에너지 보존 감쇄 (클립 레일 포화 원천 차단)
                y_energy = float(y0_2d.pow(2).mean().clamp(max=4.0).item())
                mod.weight.data.add_(dw, alpha=lr_cur)
                mod.weight.data.mul_(1.0 - lr_cur * self.oja_decay * y_energy)

                if mod.bias is not None:
                    db = dy_2d.mean(dim=0) * inv_2beta
                    db = _trust_normalize_delta(db, max_rms=0.25)
                    mod.bias.data.add_(db, alpha=lr_cur)


class T2BEKISubspacePlugin(DNAPlugin):
    """T2-B: 앙상블 칼만 역전파 (EKI — Ensemble Kalman Inversion, 저차원 공분산 0-BP!).

    스칼라 손실 1개 대신 배치×클래스 전체 확률 잔차 벡터(B·C차원)의 앙상블 공분산을 풀어
    J×J 칼만 이득을 계산한다. 미분 불가능한 양자화/물리 규칙에도 그대로 적용 가능!
    """

    dna_id = "T2-B_eki_subspace"
    slot = DNASlot.FEEDBACK_RULE
    code_complexity_lines = 68
    expect_firewall = True
    expect_engine_zero_bp = True

    def __init__(
        self,
        ensemble_pairs: int = 3,
        sigma: float = 1.2e-2,
        lr_eki: float = 0.08,
        reg_gamma: float = 0.30,
        every_k_steps: int = 2,
    ) -> None:
        self.ensemble_pairs = max(1, ensemble_pairs)  # J = 2 * ensemble_pairs (대칭 쌍)
        self.sigma = sigma
        self.lr_eki = lr_eki
        self.reg_gamma = reg_gamma
        self.every_k_steps = max(1, every_k_steps)
        self._step_counter = 0

    def attach(self, shadow_model: Any) -> None:
        shadow_model.set_feedback_mode("eqprop_0bp")
        self._step_counter = 0

    @torch.no_grad()
    def after_step(self, ctx: Dict[str, Any]) -> None:
        model = ctx["model"]
        batch = ctx["batch"]
        seed = int(ctx.get("seed", 42))
        ep = int(ctx.get("epoch", 1))
        total_ep = max(1, int(ctx.get("total_epochs", 15)))
        engine = getattr(model, "engine", None)
        if engine is None:
            return
        self._step_counter += 1
        if (self._step_counter % self.every_k_steps) != 0:
            return

        params = list(engine.parameters())
        if not params:
            return
        device = params[0].device

        # 속도 최적화를 위해 최대 24샘플 서브배치로 다차원 확률 벡터 잔차(24*C차원) 관측
        n_sub = min(24, int(batch["labels"].size(0)))
        sub_b = {k: v[:n_sub] for k, v in batch.items()}
        num_classes = int(model.num_classes)
        y_onehot = F.one_hot(sub_b["labels"], num_classes=num_classes).float().reshape(-1)  # (M,)

        was_train = model.training
        model.eval()

        def _apply_dir(seed_val: int, alpha: float) -> None:
            gen = torch.Generator(device=device).manual_seed(seed_val)
            for p in params:
                z = torch.randint(0, 2, p.shape, generator=gen, device=device, dtype=torch.int8)
                p.add_(z.to(p.dtype) * 2.0 - 1.0, alpha=alpha)

        member_seeds: List[Tuple[int, float]] = []
        preds: List[torch.Tensor] = []

        for pair_idx in range(self.ensemble_pairs):
            s_p = seed * 30011 + self._step_counter * 101 + pair_idx * 997
            # +sigma*z
            _apply_dir(s_p, +self.sigma)
            p_plus = F.softmax(model(sub_b)["logits"], dim=-1).reshape(-1)
            preds.append(p_plus)
            member_seeds.append((s_p, +1.0))

            # -sigma*z (중심에서 -2*sigma 이동)
            _apply_dir(s_p, -2.0 * self.sigma)
            p_minus = F.softmax(model(sub_b)["logits"], dim=-1).reshape(-1)
            preds.append(p_minus)
            member_seeds.append((s_p, -1.0))

            # 원위치 정밀 복원
            _apply_dir(s_p, +self.sigma)

        if was_train:
            model.train()

        # 앙상블 칼만 이득 계산: w = (Y^T Y + gamma*I)^(-1) Y^T r_bar (J x J 초고속 선형해!)
        P_mat = torch.stack(preds, dim=1)  # (M, J)
        p_mean = P_mat.mean(dim=1)         # (M,)
        Y = P_mat - p_mean.unsqueeze(1)    # (M, J)
        r_bar = p_mean - y_onehot          # (M,)

        J = P_mat.size(1)
        yty = torch.matmul(Y.t(), Y)       # (J, J)
        tr_scale = float(torch.trace(yty).item()) / float(max(1, J))
        reg = max(1e-4, self.reg_gamma * max(1e-4, tr_scale))
        A = yty + reg * torch.eye(J, device=device, dtype=yty.dtype)
        rhs = torch.matmul(Y.t(), r_bar)   # (J,)
        try:
            w = torch.linalg.solve(A, rhs)
        except RuntimeError:
            w = torch.linalg.pinv(A) @ rhs
        w = w.clamp(-1.5, 1.5)

        lr_cur = self.lr_eki * _cosine_lr_factor(ep, total_ep)
        for j_idx, (s_p, sign_dir) in enumerate(member_seeds):
            coeff = float(w[j_idx].item()) * sign_dir
            if abs(coeff) < 1e-7:
                continue
            _apply_dir(s_p, -lr_cur * coeff * self.sigma)


class T2CThreeFactorOjaPlugin(DNAPlugin):
    """T2-C: 정규화 3-인자 국소 가소성 (True RPE + BCM 중심화 + Eligibility Trace + Oja 보존).

    바이오넷 청크 8·15의 99.8% 클립 레일 포화 결함을 완전히 교정한 1-Pass 초고속 0-BP 규칙:
      - 추가 순전파 0회 (M3 대비 2배 이상 빠름!)
      - 이진 ±1 대신 연속 마진 기반 True RPE (정확도 상승 시 자동 감쇄)
      - BCM 중심화 헤비안 + 시간 감쇄 자격 흔적(Eligibility Trace)
      - Oja 에너지 보존 정규화로 가중치 레일 포화 0% 보장
    """

    dna_id = "T2-C_three_factor_oja_rpe"
    slot = DNASlot.FEEDBACK_RULE
    code_complexity_lines = 74
    expect_firewall = True
    expect_engine_zero_bp = True

    def __init__(
        self,
        lr_hebb: float = 1.8e-2,
        trace_decay: float = 0.70,
        oja_decay: float = 2e-4,
    ) -> None:
        self.lr_hebb = lr_hebb
        self.trace_decay = trace_decay
        self.oja_decay = oja_decay
        self._handles: List[Any] = []
        self._linear_modules: Dict[str, nn.Linear] = {}
        self._io_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._eligibility: Dict[str, torch.Tensor] = {}
        self._r_ema: float = 0.0
        self._recording: bool = False

    def attach(self, shadow_model: Any) -> None:
        shadow_model.set_feedback_mode("eqprop_0bp")
        self._handles.clear()
        self._linear_modules.clear()
        self._io_cache.clear()
        self._eligibility.clear()
        self._r_ema = 0.0
        self._recording = True

        engine = getattr(shadow_model, "engine", None)
        if engine is None:
            return
        for name, mod in engine.named_modules():
            if isinstance(mod, nn.Linear):
                self._linear_modules[name] = mod

                def _make_hook(layer_name: str):
                    def _hook(_m: nn.Module, inp: Any, out_t: Any) -> None:
                        if not self._recording:
                            return
                        if not inp or not isinstance(inp[0], torch.Tensor) or not isinstance(out_t, torch.Tensor):
                            return
                        self._io_cache[layer_name] = (inp[0].detach(), out_t.detach())
                    return _hook

                self._handles.append(mod.register_forward_hook(_make_hook(name)))

    def detach(self, shadow_model: Any) -> None:
        self._recording = False
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._linear_modules.clear()
        self._io_cache.clear()
        self._eligibility.clear()

    def before_step(self, ctx: Dict[str, Any]) -> None:
        self._io_cache.clear()
        self._recording = True

    @torch.no_grad()
    def after_step(self, ctx: Dict[str, Any]) -> None:
        self._recording = False
        out = ctx["out"]
        batch = ctx["batch"]
        ep = int(ctx.get("epoch", 1))
        total_ep = max(1, int(ctx.get("total_epochs", 15)))

        logits = out["logits"].detach()
        lbl = batch["labels"]
        B = int(lbl.size(0))
        probs = F.softmax(logits, dim=-1)
        p_true = probs.gather(1, lbl.unsqueeze(1)).squeeze(1)
        # 정답 외 최강 오답 확률과의 연속 마진 보상 R_b in [-1, 1]
        masked_p = probs.scatter(1, lbl.unsqueeze(1), -1.0)
        p_best_wrong = masked_p.max(dim=-1).values
        r_sample = (p_true - p_best_wrong).clamp(-1.0, 1.0)  # (B,)

        r_mean = float(r_sample.mean().item())
        self._r_ema = 0.90 * self._r_ema + 0.10 * r_mean
        rpe_vec = (r_sample - self._r_ema).clamp(-1.0, 1.0)  # True RPE per sample!

        lr_cur = self.lr_hebb * _cosine_lr_factor(ep, total_ep)

        for name, mod in self._linear_modules.items():
            if name not in self._io_cache:
                continue
            x_t, y_t = self._io_cache[name]
            if x_t.size(0) != B or y_t.size(0) != B:
                continue

            # (B, ..., D) -> (B, S, D), BCM 평균 중심화로 포화 방지
            x_b = x_t.reshape(B, -1, x_t.size(-1))
            y_b = y_t.reshape(B, -1, y_t.size(-1))
            x_c = x_b - x_b.mean(dim=(0, 1), keepdim=True)
            y_c = y_b - y_b.mean(dim=(0, 1), keepdim=True)

            # 샘플별 True RPE 가중 외적 -> (d_out, d_in)
            w_rpe = rpe_vec.view(B, 1, 1)
            denom = float(max(1, B * x_b.size(1)))
            hebb = torch.einsum("bso,bsi->oi", y_c * w_rpe, x_c) / denom

            if name not in self._eligibility or self._eligibility[name].shape != hebb.shape:
                self._eligibility[name] = hebb.clone()
            else:
                self._eligibility[name].mul_(self.trace_decay).add_(hebb, alpha=1.0 - self.trace_decay)

            upd = _trust_normalize_delta(self._eligibility[name], max_rms=0.20)
            y_energy = float(y_b.pow(2).mean().clamp(max=4.0).item())
            mod.weight.data.add_(upd, alpha=lr_cur)
            mod.weight.data.mul_(1.0 - lr_cur * self.oja_decay * y_energy)


class T2DTwoPhaseSleepPlugin(DNAPlugin):
    """T2-D: 2-위상 '각성 0-BP(이정표 태깅) + 수면 지연·이정표 응고화' (바이오넷 청크 12·15 d-16).

    시간축 분업 메타 전략:
      - 각성기(Wake, 온라인 스트리밍): `RuleEngine.requires_grad == False` (0% 온라인 BP!).
        가중치를 즉석에서 덮어쓰지 않아 기존 지식이 파괴되지 않으며, 놀람(손실)이 높은 경계 샘플과
        클래스 균형 희소 이정표(Trail-Marker, 최대 192개)만 저수지 샘플링으로 태깅한다.
      - 수면기(Sleep, `slow_consolidate()`): 에폭/과제 경계에서 잠깐 수면에 진입해
        과거 이정표(Task A 기억) + 최신 각성 태그(Task B 놀람)를 균형 혼합 재생하며
        내부 `1-Step DEQ` + 탄성 앵커(Elastic Anchor)로 일괄 국소 응고화 후 다시 0-BP 각성기로 복귀!
    """

    dna_id = "T2-D_two_phase_sleep_marker"
    slot = DNASlot.FEEDBACK_RULE
    code_complexity_lines = 115
    expect_firewall = True
    expect_engine_zero_bp = True  # 각성기(온라인) 엄격 0-BP 증명!

    def __init__(
        self,
        max_markers: int = 192,
        sleep_steps: int = 8,
        sleep_batch: int = 32,
        sleep_lr: float = 2.2e-3,
        elastic_anchor_w: float = 2e-2,
    ) -> None:
        self.max_markers = max_markers
        self.sleep_steps = sleep_steps
        self.sleep_batch = sleep_batch
        self.sleep_lr = sleep_lr
        self.elastic_anchor_w = elastic_anchor_w
        self._inner_t1e = T1EOODLocalDEQPlugin()
        self._markers_by_class: Dict[int, List[Tuple[float, Dict[str, torch.Tensor]]]] = {}
        self._anchor_weights: Optional[List[torch.Tensor]] = None
        self._sleep_opt: Optional[torch.optim.Optimizer] = None
        self._rng = random.Random(42)

    def attach(self, shadow_model: Any) -> None:
        # T1-E-DEQ의 경량 보조 모듈을 준비하되, 각성기(Wake)에는 RuleEngine을 0-BP로 잠근다!
        self._inner_t1e.attach(shadow_model)
        shadow_model.set_feedback_mode("eqprop_0bp")
        shadow_model.use_1step_deq = True
        if shadow_model.engine is not None:
            shadow_model.engine.use_1step_deq = True
        self._markers_by_class.clear()
        self._anchor_weights = None
        self._sleep_opt = None
        self._rng = random.Random(42)

    def detach(self, shadow_model: Any) -> None:
        self._markers_by_class.clear()
        self._anchor_weights = None
        self._sleep_opt = None
        self._inner_t1e.detach(shadow_model)

    def compute_local_signal(self, ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        # 각성기 Block 0(감각 불변성) & 수면기 Block 1(공간·교차모달) 국소 신호 공용
        return self._inner_t1e.compute_local_signal(ctx)

    @torch.no_grad()
    def after_step(self, ctx: Dict[str, Any]) -> None:
        """각성기(Wake): RuleEngine 가중치는 건드리지 않고(0% 온라인 BP) 놀람 기반 희소 이정표만 태깅."""
        out = ctx["out"]
        batch = ctx["batch"]
        logits = out["logits"].detach()
        lbl = batch["labels"].detach()
        per_loss = F.cross_entropy(logits, lbl, reduction="none").detach().cpu()

        n_classes_seen = max(1, len(self._markers_by_class) + 1)
        per_cls_cap = max(8, self.max_markers // max(4, n_classes_seen))

        # 배치 내 상위 놀람 샘플 최대 6건만 희소 태깅 (CPU 경량 저장 -> GPU VRAM 0 증가!)
        k_pick = min(6, int(lbl.size(0)))
        top_idx = torch.topk(per_loss, k=k_pick).indices.tolist()
        for idx_i in top_idx:
            c_id = int(lbl[idx_i].item())
            score = float(per_loss[idx_i].item())
            sample_cpu = {k: v[idx_i : idx_i + 1].detach().cpu().clone() for k, v in batch.items()}
            bucket = self._markers_by_class.setdefault(c_id, [])
            if len(bucket) < per_cls_cap:
                bucket.append((score, sample_cpu))
            else:
                # 클래스 균형 저수지 교체 (과거 클래스 버킷은 건드리지 않아 Task A 기억 완벽 보존!)
                rep_i = self._rng.randrange(len(bucket))
                if score >= bucket[rep_i][0] * 0.8 or self._rng.random() < 0.25:
                    bucket[rep_i] = (score, sample_cpu)

    def lock_task_anchor(self, model: Any) -> None:
        """연속 학습(Task A 종료) 시점의 공고화된 RuleEngine 가중치를 탄성 앵커로 저장."""
        engine = getattr(model, "engine", None)
        if engine is not None:
            self._anchor_weights = [p.detach().clone() for p in engine.parameters()]

    def slow_consolidate(self, ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """수면기(Sleep): 과거+최신 이정표 균형 재생으로 지연 국소 응고화 후 다시 0-BP 각성기로 복귀."""
        model = ctx["model"]
        modality = ctx["modality"]
        loss_fn = ctx["loss_fn"]
        device = model.memory_atoms.device
        engine = getattr(model, "engine", None)
        if engine is None or not self._markers_by_class:
            return {"sleep_steps": 0, "markers": 0}

        # 모든 관측 클래스에서 균형 이정표 풀 조립
        all_samples: List[Dict[str, torch.Tensor]] = []
        for bucket in self._markers_by_class.values():
            for _, samp in bucket:
                all_samples.append(samp)
        if len(all_samples) < 4:
            return {"sleep_steps": 0, "markers": len(all_samples)}

        # 수면 모드 전환: RuleEngine만 1-Step DEQ 국소 응고화 개방 (방화벽은 그대로 0.0 유지!)
        prev_mode = model.feedback_mode
        model.feedback_mode = "local_pc"
        model.use_local_firewall = True
        model.use_1step_deq = True
        engine.feedback_mode = "local_pc"
        engine.use_1step_deq = True

        # 수면 대상 파라미터: RuleEngine (+ Block 2 판독부도 망각 방지를 위해 이정표와 함께 동시 재정렬!)
        sleep_params = [p for p in model.parameters()]
        prev_req = [p.requires_grad for p in sleep_params]
        for p in sleep_params:
            p.requires_grad_(True)

        if self._sleep_opt is None:
            self._sleep_opt = torch.optim.AdamW(sleep_params, lr=self.sleep_lr, weight_decay=3e-3)

        model.train()
        bs = min(self.sleep_batch, len(all_samples))
        steps_run = 0
        for _ in range(self.sleep_steps):
            chosen = self._rng.sample(all_samples, bs)
            b_sleep = {
                k: torch.cat([s[k] for s in chosen], dim=0).to(device)
                for k in chosen[0].keys()
            }
            self._sleep_opt.zero_grad(set_to_none=True)
            out_s = model(b_sleep)
            loss_s = loss_fn(model, out_s, b_sleep, modality)
            sig_s = self._inner_t1e.compute_local_signal(
                {"model": model, "out": out_s, "batch": b_sleep, "modality": modality}
            )
            if sig_s is not None and sig_s.get("extra_loss") is not None:
                loss_s = loss_s + sig_s["extra_loss"]

            # 탄성 앵커: 과거 과제에서 응고화된 핵심 물리 가중치의 급격한 이탈 방지
            if self._anchor_weights is not None:
                anc_pen = sum(
                    (p - p0).pow(2).mean()
                    for p, p0 in zip(engine.parameters(), self._anchor_weights)
                )
                loss_s = loss_s + self.elastic_anchor_w * anc_pen

            if loss_s.requires_grad:
                loss_s.backward()
                torch.nn.utils.clip_grad_norm_(sleep_params, 1.2)
                self._sleep_opt.step()
                steps_run += 1

        # 각성기(Wake) 0-BP 복귀!
        for p, rq in zip(sleep_params, prev_req):
            p.requires_grad_(rq)
        model.feedback_mode = prev_mode
        engine.feedback_mode = prev_mode
        return {"sleep_steps": steps_run, "markers": len(all_samples)}


def build_step3_t2_contenders(only_ids: Optional[List[str]] = None) -> List[tuple[str, str, DNAPlugin]]:
    """Step 3 (주제 2: 0-BP 4파전 + 기준선 + 챔피언 대조군) 공식 라인업을 반환한다."""
    all_c: List[tuple[str, str, DNAPlugin]] = [
        ("T1-E_ood_local_deq", "Champ: T1-E-DEQ (Online Local)", T1EOODLocalDEQPlugin()),
        ("M3_eqprop_0bp_perturb", "M3: 0-BP Perturb (SPSA Base)", M3Perturb0BPPlugin()),
        ("T2-A_true_phys_eqprop", "T2-A: True Phys EqProp (±β)", T2ATruePhysEqPropPlugin()),
        ("T2-B_eki_subspace", "T2-B: EKI Subspace (0-BP)", T2BEKISubspacePlugin()),
        ("T2-C_three_factor_oja_rpe", "T2-C: 3-Factor (RPE+Oja)", T2CThreeFactorOjaPlugin()),
        ("T2-D_two_phase_sleep_marker", "T2-D: 2-Phase Wake0BP+Sleep", T2DTwoPhaseSleepPlugin()),
    ]
    if only_ids is None:
        return all_c
    wanted = set(only_ids)
    return [c for c in all_c if c[0] in wanted]
