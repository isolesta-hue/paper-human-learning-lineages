"""Step 4-A (주제 3): M-Path 인지 부조화 학습 게이트(`T3-A`) + 초저속 구조 관리 3파전(`T3-B1/B2/B3`) DNA 플러그인.

모든 플러그인은 현 `ACTIVE_CORE` 챔피언인 `T1-E_ood_local_deq` 위에 코어 본체 수정 0줄(Zero Core Pollution)로
장착되어 독립 1변수 비교(정적 Task S OOD · Swap 회복성 · 연속 학습 망각 · 속도/희소도)를 수행한다:

  1. `T1-E_ood_local_deq` (현 챔피언 기준선)
  2. `T3-A_mpath_dissonance_gate` (바이오넷 청크 15 §4 M-Path):
     - Block 0 감각 풀링 직후 초경량 직관 경로(Fast Path)를 두고,
       `인지 부조화 = (pred_fast != pred_precise) OR (loss > eps)` 인 샘플에만 높은 가소성을 허용.
     - 이미 익숙한(부조화 없는) 샘플의 중복 가중치 덮어쓰기를 억제해 연산·망각 절감 효과를 측정!
  3. `T3-B1_mconn_energy_norm` (초저속 구조 관리 후보 1 — 간결 물리형):
     - `RuleEngine` 선형층에 연속 희소 마스크 `M_conn ∈ [0, 1]`(하위 20% 약연결 부드러운 감쇄) +
       전역 프로베니우스 에너지 보존 정규화(항상성)를 에폭 경계(`slow_consolidate`)에 적용.
  4. `T3-B2_neg_detector_c13` (초저속 구조 관리 후보 2 — 바이오넷 청크 14 `c-13` 오답 검출기 억제 보존형):
     - 오답을 유발한 패턴을 지우지 않고 클래스별 억제 검출기(`neg_inhib_bank`, 0-BP)로 보존해
       재발 오답 패턴이 들어올 때 사전 억제(Veto)함으로써 정밀도와 망각 저항을 검증.
  5. `T3-B3_dev_invariant_rewiring_v8` (초저속 구조 관리 후보 3 — `v8.0 / d-11` 발달 불변식 이웃 재배선형):
     - 최소 활성 용량 60% 불변식을 엄격히 지키면서, 기여도가 바닥인 비효율 뉴런을
       최고 기여 이웃 뉴런 구조로 분할·재배선(기능 보존 Rewiring)해 구조 효율성을 비교!
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .plugins_t1 import T1EOODLocalDEQPlugin
from .schema import DNASlot
from .slots import DNAPlugin


def _iter_engine_linears(model: Any) -> List[Tuple[str, nn.Linear]]:
    engine = getattr(model, "engine", None)
    if engine is None:
        return []
    out: List[Tuple[str, nn.Linear]] = []
    for name, mod in engine.named_modules():
        if isinstance(mod, nn.Linear) and mod.weight.ndim == 2 and mod.in_features >= 8 and mod.out_features >= 8:
            out.append((name, mod))
    return out


class T3AMPathDissonancePlugin(T1EOODLocalDEQPlugin):
    """T3-A: M-Path 고속 직관 경로 + 인지 부조화 학습 게이트 (바이오넷 청크 15 §4).

    원리:
      - Fast Path(Block 0 직후 초경량 선형 직관기)와 Precise Path(Block 1/2 물리 추론기)를 병렬 관측.
      - 부조화 트리거: `dissonant = (pred_fast != pred_precise) OR (ce_loss > loss_thresh)`
      - 이미 익숙해 직관과 정밀 경로가 일치하고 오차도 작은 샘플은 Block 1 추가 국소 손실 가중치를
        `consonant_scale(0.15)`로 줄여 불필요한 시냅스 덮어쓰기를 방지한다.
      - 추론 시 Fast Path의 확신 일치율(`fast_early_agree_rate`)도 함께 계측한다.
    """

    dna_id = "T3-A_mpath_dissonance_gate"
    slot = DNASlot.BOUNDARY_GATE
    code_complexity_lines = 78
    expect_firewall = True
    use_1step_deq_flag: bool = True

    def __init__(
        self,
        loss_thresh: float = 0.65,
        consonant_scale: float = 0.15,
        fast_conf_thresh: float = 0.78,
    ) -> None:
        super().__init__()
        self.loss_thresh = float(loss_thresh)
        self.consonant_scale = float(consonant_scale)
        self.fast_conf_thresh = float(fast_conf_thresh)
        self._total_train_samples: int = 0
        self._consonant_skipped_samples: int = 0
        self._eval_total: int = 0
        self._eval_fast_agree: int = 0
        self._eval_hook: Optional[Any] = None

    def attach(self, shadow_model: Any) -> None:
        super().attach(shadow_model)
        d_h = int(shadow_model.d_h)
        num_cls = int(shadow_model.num_classes)
        dev = shadow_model.memory_atoms.device
        # 초경량 M-Path 고속 직관기 (Block 0 특징만 사용 -> 방화벽 0.0 유지!)
        shadow_model._t3a_mpath = nn.ModuleDict(
            {
                "fast_asc": nn.Linear(d_h, num_cls),
                "fast_txt": nn.Linear(d_h, num_cls),
                "fast_scope": nn.Linear(d_h, 2),
            }
        ).to(dev)
        self.reset_stats()

        # 추론 시 고속 직관 경로의 조기 종료 가능률(fast_early_agree_rate) 계측 훅 (출력 로짓은 그대로 유지)
        def _mpath_eval_hook(mod: nn.Module, inputs: Tuple[Any, ...], output: Any) -> Any:
            if mod.training or (not isinstance(output, dict)) or ("logits" not in output):
                return output
            mpath = getattr(mod, "_t3a_mpath", None)
            if mpath is None or not inputs or (not isinstance(inputs[0], dict)):
                return output
            b_in = inputs[0]
            if "_b0_asc_pool" not in output or "_b0_txt_pool" not in output or "has_ascii" not in b_in:
                return output
            with torch.no_grad():
                f_asc = mpath["fast_asc"](output["_b0_asc_pool"])
                f_txt = mpath["fast_txt"](output["_b0_txt_pool"])
                sc_l = mpath["fast_scope"](output["_b0_txt_pool"])
                p_txt = torch.sigmoid(sc_l[:, 1:2] - sc_l[:, 0:1])
                has_a = b_in["has_ascii"].unsqueeze(-1).to(f_asc.dtype)
                w_t = torch.where(b_in["has_ascii"].unsqueeze(-1), p_txt, torch.ones_like(p_txt))
                w_a = (1.0 - w_t) * has_a
                fast_logits = w_a * f_asc + w_t * f_txt
                fast_probs = F.softmax(fast_logits, dim=-1)
                fast_conf, fast_pred = fast_probs.max(dim=-1)
                prec_pred = output["logits"].argmax(dim=-1)
                confident_and_agree = (fast_conf >= self.fast_conf_thresh) & (fast_pred == prec_pred)
                self._eval_total += int(prec_pred.size(0))
                self._eval_fast_agree += int(confident_and_agree.sum().item())
            return output

        self._eval_hook = shadow_model.register_forward_hook(_mpath_eval_hook)

    def detach(self, shadow_model: Any) -> None:
        if self._eval_hook is not None:
            self._eval_hook.remove()
            self._eval_hook = None
        if hasattr(shadow_model, "_t3a_mpath"):
            delattr(shadow_model, "_t3a_mpath")
        super().detach(shadow_model)

    def reset_stats(self) -> None:
        self._total_train_samples = 0
        self._consonant_skipped_samples = 0
        self._eval_total = 0
        self._eval_fast_agree = 0

    def get_t3_stats(self) -> Dict[str, float]:
        skip_r = self._consonant_skipped_samples / max(1, self._total_train_samples)
        agree_r = self._eval_fast_agree / max(1, self._eval_total)
        return {
            "consonant_skip_ratio": round(float(skip_r), 4),
            "fast_early_agree_ratio": round(float(agree_r), 4),
        }

    def compute_local_signal(self, ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        base_sig = super().compute_local_signal(ctx)
        model = ctx["model"]
        out: Dict[str, Any] = ctx["out"]
        batch: Dict[str, torch.Tensor] = ctx["batch"]
        mpath = getattr(model, "_t3a_mpath", None)
        if mpath is None or "_b0_asc_pool" not in out or "_b0_txt_pool" not in out:
            return base_sig

        lbl = batch["labels"]
        scope_t = batch["scope_target"]
        has_a = batch["has_ascii"]
        x0_a = out["_b0_asc_pool"].detach()  # Block 0 출력 detach -> 직관 경로가 감각 인코더를 교란하지 않음!
        x0_t = out["_b0_txt_pool"].detach()

        f_asc = mpath["fast_asc"](x0_a)
        f_txt = mpath["fast_txt"](x0_t)
        sc_l = mpath["fast_scope"](x0_t)
        p_txt = torch.sigmoid(sc_l[:, 1:2] - sc_l[:, 0:1])
        w_t = torch.where(has_a.unsqueeze(-1), p_txt, torch.ones_like(p_txt))
        w_a = (1.0 - w_t) * has_a.unsqueeze(-1).to(f_asc.dtype)
        fast_logits = w_a * f_asc + w_t * f_txt

        # 직관 경로 자체의 경량 지도 손실
        fast_loss = 0.35 * F.cross_entropy(fast_logits, lbl) + 0.25 * F.cross_entropy(sc_l, scope_t)

        # 인지 부조화 게이트 계산: (pred_fast != pred_precise) OR (loss > eps)
        with torch.no_grad():
            pred_fast = fast_logits.detach().argmax(dim=-1)
            pred_prec = out["logits"].detach().argmax(dim=-1)
            per_ce = F.cross_entropy(out["logits"].detach(), lbl, reduction="none")
            dissonant = (pred_fast != pred_prec) | (per_ce > self.loss_thresh)
            n_b = int(lbl.size(0))
            n_skip = int((~dissonant).sum().item())
            self._total_train_samples += n_b
            self._consonant_skipped_samples += n_skip
            # 배치 평균 부조화 게이트 계수 ∈ [consonant_scale, 1.0]
            gate_factor = float(
                torch.where(
                    dissonant,
                    torch.ones_like(per_ce),
                    torch.full_like(per_ce, self.consonant_scale),
                ).mean().item()
            )

        # 부조화가 높은 배치에 정밀 물리 블록(Block 1) 집중 보정, 일치 배치는 부드럽게 통과!
        extra = fast_loss
        if base_sig is not None and base_sig.get("extra_loss") is not None:
            extra = extra + gate_factor * base_sig["extra_loss"]
        return {"extra_loss": extra}


class T3B1MConnEnergyPlugin(T1EOODLocalDEQPlugin):
    """T3-B1: 간결 물리형 초저속 구조 관리 (`M_conn` 연속 희소 마스크 + 전역 에너지 보존 정규화).

    복잡한 세포/생태계 분기 없이 단 두 가지 물리 법칙만 `slow_consolidate`(에폭 경계)에서 작동시킨다:
      1) `M_conn ∈ [0, 1]` 연속 희소 게이트: 활동·가중치 기여도가 하위 `prune_ratio(20%)`인 약한 연결을
         점진 감쇄(0.85x)해 잡음 경로를 가지치기한다.
      2) 전역 프로베니우스 에너지 보존(`E_0` 항상성): 가지치기 후 살아남은 가중치의 L2 에너지를
         초기 평형 에너지 범위 내로 부드럽게 재정규화해 폭주·소멸을 원천 차단한다.
    """

    dna_id = "T3-B1_mconn_energy_norm"
    slot = DNASlot.SLOW_PLASTICITY
    code_complexity_lines = 54
    expect_firewall = True
    use_1step_deq_flag: bool = True

    def __init__(self, prune_ratio: float = 0.20, decay_rate: float = 0.85, energy_pull: float = 0.25) -> None:
        super().__init__()
        self.prune_ratio = float(prune_ratio)
        self.decay_rate = float(decay_rate)
        self.energy_pull = float(energy_pull)
        self._init_norms: Dict[str, float] = {}
        self._masks: Dict[str, torch.Tensor] = {}
        self._last_sparsity: float = 0.0
        self._last_energy_drift: float = 0.0

    def attach(self, shadow_model: Any) -> None:
        super().attach(shadow_model)
        self._init_norms.clear()
        self._masks.clear()
        for name, mod in _iter_engine_linears(shadow_model):
            self._init_norms[name] = float(mod.weight.data.norm(p=2).item()) + 1e-6
            self._masks[name] = torch.ones_like(mod.weight.data)
        self._last_sparsity = 0.0
        self._last_energy_drift = 0.0

    def detach(self, shadow_model: Any) -> None:
        self._init_norms.clear()
        self._masks.clear()
        super().detach(shadow_model)

    @torch.no_grad()
    def slow_consolidate(self, ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        model = ctx["model"]
        total_w = 0
        sparse_w = 0
        e_drifts: List[float] = []

        for name, mod in _iter_engine_linears(model):
            w = mod.weight.data
            m = self._masks.get(name)
            if m is None or m.shape != w.shape:
                m = torch.ones_like(w)
                self._masks[name] = m

            # 1) M_conn 연속 희소 마스크 갱신: 하위 prune_ratio 연결 감쇄, 상위 연결 회복
            abs_w = w.abs().reshape(-1)
            k_cut = max(1, int(abs_w.numel() * self.prune_ratio))
            thresh = torch.kthvalue(abs_w, k_cut).values
            weak = w.abs() <= thresh
            m.copy_(torch.where(weak, (m * self.decay_rate).clamp(min=0.05), (m * 1.04).clamp(max=1.0)))
            w.mul_(m)

            # 2) 전역 에너지 보존 정규화 (Zero-Init 안전 게이트 e0 < 0.1 은 보존 제외!)
            cur_n = float(w.norm(p=2).item()) + 1e-6
            e0 = self._init_norms.get(name, cur_n)
            if e0 >= 0.10:
                target_n = min(max(cur_n, 0.85 * e0), 1.35 * e0)
                blended_n = (1.0 - self.energy_pull) * cur_n + self.energy_pull * target_n
                w.mul_(blended_n / cur_n)
                e_drifts.append(abs(blended_n - e0) / e0)

            total_w += int(w.numel())
            sparse_w += int((m < 0.35).sum().item())

        self._last_sparsity = sparse_w / max(1, total_w)
        self._last_energy_drift = float(sum(e_drifts) / max(1, len(e_drifts)))
        return self.get_t3_stats()

    def get_t3_stats(self) -> Dict[str, float]:
        return {
            "mconn_sparsity": round(float(self._last_sparsity), 4),
            "energy_drift_ratio": round(float(self._last_energy_drift), 4),
        }


class T3B2NegDetectorC13Plugin(T1EOODLocalDEQPlugin):
    """T3-B2: 바이오넷 청크 14 `c-13` 오답 검출기 억제 보존형 (0-BP 억제 필터 + Oja 에너지 보존).

    원리:
      - 오답을 낸 경로를 무작정 지우지 않고, `pred != true_label` 이 발생한 상태 벡터 `valence`를
        잘못 예측한 오답 클래스 `pred`의 **음의 억제 검출기(`neg_inhib_bank[pred]`)**로 축적 보존한다.
      - 추론 시 현재 상태가 클래스 `k`의 오답 검출기와 임계치(`sim > veto_thresh`) 이상 강하게 공명하면
        해당 클래스 로짓을 부드럽게 억제(`-veto_strength * relu(sim - veto_thresh)`)해 반복 오답을 차단!
      - 포렌식 정직성: 오직 학습 중(`after_step`)에만 오답 기록, 추론 시 라벨 0% 참조!
    """

    dna_id = "T3-B2_neg_detector_c13"
    slot = DNASlot.SLOW_PLASTICITY
    code_complexity_lines = 74
    expect_firewall = True
    use_1step_deq_flag: bool = True

    def __init__(
        self,
        veto_strength: float = 1.2,
        veto_thresh: float = 0.68,
        ema_alpha: float = 0.12,
        oja_pull: float = 0.015,
    ) -> None:
        super().__init__()
        self.veto_strength = float(veto_strength)
        self.veto_thresh = float(veto_thresh)
        self.ema_alpha = float(ema_alpha)
        self.oja_pull = float(oja_pull)
        self._neg_bank: Optional[torch.Tensor] = None       # (C, d_h)
        self._neg_counts: Optional[torch.Tensor] = None     # (C,)
        self._hook_handle: Optional[Any] = None
        self._veto_fires: int = 0
        self._eval_calls: int = 0

    def attach(self, shadow_model: Any) -> None:
        super().attach(shadow_model)
        d_h = int(shadow_model.d_h)
        n_c = int(shadow_model.num_classes)
        dev = shadow_model.memory_atoms.device
        self._neg_bank = torch.zeros((n_c, d_h), device=dev, dtype=torch.float32)
        self._neg_counts = torch.zeros((n_c,), device=dev, dtype=torch.float32)
        self._veto_fires = 0
        self._eval_calls = 0

        def _c13_veto_hook(mod: nn.Module, _inputs: Tuple[Any, ...], output: Any) -> Any:
            if mod.training or (not isinstance(output, dict)) or ("logits" not in output) or ("valence" not in output):
                return output
            if self._neg_bank is None or self._neg_counts is None or float(self._neg_counts.sum().item()) < 1.0:
                return output
            with torch.no_grad():
                v = F.normalize(output["valence"].detach().float(), dim=-1, eps=1e-6)  # (B, d_h)
                b_norm = F.normalize(self._neg_bank, dim=-1, eps=1e-6)                 # (C, d_h)
                active_c = (self._neg_counts >= 3.0).to(v.dtype).unsqueeze(0)          # (1, C)
                sim = torch.matmul(v, b_norm.t()) * active_c                           # (B, C)
                veto = F.relu(sim - self.veto_thresh) * self.veto_strength
                self._eval_calls += int(v.size(0))
                self._veto_fires += int((veto.max(dim=-1).values > 1e-4).sum().item())
                new_out = dict(output)
                new_out["logits"] = output["logits"] - veto.to(output["logits"].dtype)
                return new_out

        self._hook_handle = shadow_model.register_forward_hook(_c13_veto_hook)

    def detach(self, shadow_model: Any) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None
        self._neg_bank = None
        self._neg_counts = None
        super().detach(shadow_model)

    def reset_stats(self) -> None:
        self._veto_fires = 0
        self._eval_calls = 0

    @torch.no_grad()
    def after_step(self, ctx: Dict[str, Any]) -> None:
        """오답 샘플의 상태를 오답 클래스의 억제 검출기(`c-13`)에 0-BP 축적한다."""
        if self._neg_bank is None or self._neg_counts is None:
            return
        out = ctx["out"]
        batch = ctx["batch"]
        if "logits" not in out or "valence" not in out or "labels" not in batch:
            return
        logits = out["logits"].detach()
        lbl = batch["labels"].detach()
        pred = logits.argmax(dim=-1)
        wrong = pred != lbl
        if not bool(wrong.any().item()):
            return
        v_wrong = F.normalize(out["valence"].detach().float()[wrong], dim=-1, eps=1e-6)
        p_wrong = pred[wrong]
        for i in range(int(p_wrong.size(0))):
            c_err = int(p_wrong[i].item())
            if 0 <= c_err < self._neg_bank.size(0):
                if float(self._neg_counts[c_err].item()) < 0.5:
                    self._neg_bank[c_err].copy_(v_wrong[i])
                else:
                    self._neg_bank[c_err].mul_(1.0 - self.ema_alpha).add_(v_wrong[i], alpha=self.ema_alpha)
                self._neg_counts[c_err] += 1.0

    @torch.no_grad()
    def slow_consolidate(self, ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """에폭 경계 경량 Oja 에너지 보존(과도한 가중치 성장 방지)."""
        model = ctx["model"]
        for _, mod in _iter_engine_linears(model):
            mod.weight.data.mul_(1.0 - self.oja_pull)
        return self.get_t3_stats()

    def get_t3_stats(self) -> Dict[str, float]:
        n_stored = float(self._neg_counts.sum().item()) if self._neg_counts is not None else 0.0
        veto_r = self._veto_fires / max(1, self._eval_calls)
        return {
            "neg_detectors_recorded": round(n_stored, 1),
            "veto_fire_ratio": round(float(veto_r), 4),
        }


class T3B3DevInvariantRewiringPlugin(T1EOODLocalDEQPlugin):
    """T3-B3: 바이오넷 `v8.0 / d-11` 발달 불변식(최소 용량 60% 하한) 기반 이웃 재배선형.

    원리:
      - `slow_consolidate`(주기적 3에폭마다)에서 `RuleEngine` 선형층의 행(출력 뉴런) 기여도(L2 노름)를 계측.
      - **발달 불변식(active_capacity >= 0.60)**을 엄격히 검증하면서, 전체 뉴런의 하위 `rewire_frac(8%)`
        비효율 뉴런만 **상위 기여 이웃 뉴런의 가중치를 복제 + 직교 미세 섭동**으로 재배선(기능 보존 분할!).
      - 복잡도 대비 실제 OOD/연속학습 효용이 `T3-B1`(간결 물리형)을 이기는지 1:1 공정 판결한다.
    """

    dna_id = "T3-B3_dev_invariant_rewiring_v8"
    slot = DNASlot.SLOW_PLASTICITY
    code_complexity_lines = 82
    expect_firewall = True
    use_1step_deq_flag: bool = True

    def __init__(
        self,
        min_capacity_floor: float = 0.60,
        rewire_frac: float = 0.08,
        rewire_interval: int = 3,
        perturb_std: float = 0.04,
    ) -> None:
        super().__init__()
        self.min_capacity_floor = float(min_capacity_floor)
        self.rewire_frac = float(rewire_frac)
        self.rewire_interval = max(1, int(rewire_interval))
        self.perturb_std = float(perturb_std)
        self._total_rewired: int = 0
        self._min_observed_cap: float = 1.0

    def attach(self, shadow_model: Any) -> None:
        super().attach(shadow_model)
        self._total_rewired = 0
        self._min_observed_cap = 1.0

    @torch.no_grad()
    def slow_consolidate(self, ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        ep = int(ctx.get("epoch", 1))
        if ep % self.rewire_interval != 0:
            return self.get_t3_stats()

        model = ctx["model"]
        cap_ratios: List[float] = []
        for _, mod in _iter_engine_linears(model):
            w = mod.weight.data  # (out, in)
            n_out = int(w.size(0))
            if n_out < 16:
                continue
            row_norms = w.norm(p=2, dim=1)
            med_n = float(row_norms.median().item()) + 1e-6
            active_ratio = float((row_norms > 0.25 * med_n).float().mean().item())
            cap_ratios.append(active_ratio)

            # 발달 불변식: 활성 용량이 하한(60%) 밑으로 떨어지지 않도록 비효율 노드만 고기여 이웃으로 재배선!
            k_rw = max(1, int(n_out * self.rewire_frac))
            if active_ratio < self.min_capacity_floor:
                # 불변식 하한 위반 방지를 위해 부족분만큼 추가 재생성
                need = int((self.min_capacity_floor - active_ratio) * n_out) + 1
                k_rw = min(n_out // 4, max(k_rw, need))

            low_idx = torch.topk(row_norms, k=k_rw, largest=False).indices
            high_idx = torch.topk(row_norms, k=k_rw, largest=True).indices
            noise = torch.randn_like(w[low_idx]) * (self.perturb_std * med_n)
            # 이웃 구조 복제 + 소폭 직교 섭동(기존 고기여 뉴런은 약간 감쇄해 총 출력 에너지 보존)
            w[low_idx].copy_(0.65 * w[high_idx] + noise)
            w[high_idx].mul_(0.88)
            if mod.bias is not None:
                mod.bias.data[low_idx].copy_(0.65 * mod.bias.data[high_idx])
            self._total_rewired += int(k_rw)

        if cap_ratios:
            self._min_observed_cap = min(self._min_observed_cap, float(min(cap_ratios)))
        return self.get_t3_stats()

    def get_t3_stats(self) -> Dict[str, float]:
        return {
            "total_rewired_units": float(self._total_rewired),
            "min_capacity_ratio": round(float(self._min_observed_cap), 4),
            "invariant_60pct_held": 1.0 if self._min_observed_cap >= self.min_capacity_floor else 0.0,
        }


def build_step4a_t3_contenders(only_ids: Optional[List[str]] = None) -> List[Tuple[str, str, DNAPlugin]]:
    """Step 4-A (주제 3: M-Path 부조화 게이트 + 초저속 구조 관리 3파전) 공식 5파전 라인업."""
    all_c: List[Tuple[str, str, DNAPlugin]] = [
        ("T1-E_ood_local_deq", "Champ: T1-E-DEQ (Base)", T1EOODLocalDEQPlugin()),
        ("T3-A_mpath_dissonance_gate", "T3-A: M-Path Dissonance Gate", T3AMPathDissonancePlugin()),
        ("T3-B1_mconn_energy_norm", "T3-B1: M_conn + Energy Norm", T3B1MConnEnergyPlugin()),
        ("T3-B2_neg_detector_c13", "T3-B2: Neg Detector (c-13)", T3B2NegDetectorC13Plugin()),
        ("T3-B3_dev_invariant_rewiring_v8", "T3-B3: Dev Rewiring (v8.0)", T3B3DevInvariantRewiringPlugin()),
    ]
    if only_ids is None:
        return all_c
    wanted = set(only_ids)
    return [c for c in all_c if c[0] in wanted]
