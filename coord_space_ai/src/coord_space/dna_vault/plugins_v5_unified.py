"""방향 1: 다미 4판 v5 완전체 통합 플러그인 (`T1-E-DEQ` + `T3-B3` 발달 재배선 + `Helix-CLS` 이중 파동 기억 + 선택적 `c-13`).

1단계 승격된 5대 핵심 DNA를 코어 본체 수정 0줄로 단일 파이프라인에 통합해
정적 OOD(`64%+`) · Mid-Model Swap(`65%+`) · 연속 학습(`67~70%+`)의 **동시 달성(3관왕)**과
`T3-B2 (c-13)` 충격 방어 결합의 1변수 시너지/간섭 여부를 검증한다.

핵심 정밀 계측:
  - `set_wave_hook_enabled(False/True)`로 **동일 학습 가중치 위에서** 순수 코어 vs `Helix-CLS` 동적 기상의
    잡음 없는 순효과(Exact Same-Weights Delta)를 직접 측정한다.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .plugins_helix_cls import HelixCLSWaveAnchorPlugin
from .plugins_t1 import T1EOODLocalDEQPlugin
from .plugins_t3 import T3B2NegDetectorC13Plugin, T3B3DevInvariantRewiringPlugin
from .schema import DNASlot
from .slots import DNAPlugin


class V5UnifiedHelixPlugin(DNAPlugin):
    """다미 4판 v5 완전체: `T1-E-DEQ` (국소 1-Step DEQ) + `T3-B3` (발달 불변식 60% 이웃 재배선)
    + `Helix-CLS` (`Self` 파일럿 자동동결 복소 홀로그램 `W` + 제타 지형 `|W|` + `Top-64` 정수 박제 + `Wake-on-Need`)
    + 선택적 `T3-B2` (`c-13` 오답 억제기).
    """

    dna_id = "V5_Unified_HelixCLS"
    slot = DNASlot.FEEDBACK_RULE
    code_complexity_lines = 165
    expect_firewall = True
    expect_engine_zero_bp = False

    def __init__(
        self,
        dna_id: str = "V5_Unified_HelixCLS",
        use_rewiring: bool = True,
        use_helix_cls: bool = True,
        use_c13_veto: bool = False,
        seed: int = 42,
    ) -> None:
        self.dna_id = dna_id
        self.use_rewiring = bool(use_rewiring)
        self.use_helix_cls = bool(use_helix_cls)
        self.use_c13_veto = bool(use_c13_veto)
        self.seed = int(seed)

        self._core = T3B3DevInvariantRewiringPlugin() if use_rewiring else T1EOODLocalDEQPlugin()
        self._cls: Optional[HelixCLSWaveAnchorPlugin] = (
            HelixCLSWaveAnchorPlugin(
                dna_id=f"{dna_id}_cls",
                wake_policy="wake_on_need",
                wave_dim=256,
                sub_prototypes=6,
                top_k_snap=64,
                max_snaps_per_class=8,
                static_margin_wake_thresh=0.35,  # 정적에서는 초저신뢰 경계만 보정해 코어 64%+ 보존!
                seed=seed,
            )
            if use_helix_cls
            else None
        )
        # c-13 오답 억제기 (선택적 1변수 애블레이션 — Swap 0ep 충격 방어 시너지 검증!)
        self._c13_neg_bank: Optional[torch.Tensor] = None
        self._c13_neg_counts: Optional[torch.Tensor] = None
        self._c13_hook: Optional[Any] = None
        self._c13_veto_thresh: float = 0.68
        self._c13_veto_strength: float = 1.1
        self._wave_hook_enabled: bool = True
        self._cls_saved_hook_fn: Optional[Any] = None

    def attach(self, shadow_model: Any) -> None:
        # 1) 코어(T1-E-DEQ + 선택적 T3-B3 발달 재배선) 장착
        self._core.attach(shadow_model)

        # 2) 선택적 c-13 오답 검출기 억제 훅 장착 (주의: Helix-CLS보다 먼저 걸어 순수 코어 로짓을 안정화!)
        if self.use_c13_veto:
            d_h = int(shadow_model.d_h)
            n_c = int(shadow_model.num_classes)
            dev = shadow_model.memory_atoms.device
            self._c13_neg_bank = torch.zeros((n_c, d_h), device=dev, dtype=torch.float32)
            self._c13_neg_counts = torch.zeros((n_c,), device=dev, dtype=torch.float32)

            def _c13_hook(mod: nn.Module, _inp: Tuple[Any, ...], out: Any) -> Any:
                if mod.training or (not isinstance(out, dict)) or ("logits" not in out) or ("valence" not in out):
                    return out
                if self._c13_neg_bank is None or self._c13_neg_counts is None or float(self._c13_neg_counts.sum().item()) < 1.0:
                    return out
                with torch.no_grad():
                    v = F.normalize(out["valence"].detach().float(), dim=-1, eps=1e-6)
                    bn = F.normalize(self._c13_neg_bank, dim=-1, eps=1e-6)
                    act = (self._c13_neg_counts >= 3.0).to(v.dtype).unsqueeze(0)
                    sim = torch.matmul(v, bn.t()) * act
                    veto = F.relu(sim - self._c13_veto_thresh) * self._c13_veto_strength
                    new_o = dict(out)
                    new_o["logits"] = out["logits"] - veto.to(out["logits"].dtype)
                    return new_o

            self._c13_hook = shadow_model.register_forward_hook(_c13_hook)

        # 3) Helix-CLS 이중 파동 기억 장착 (코어 RNG 및 _t1e_aux 가중치 100% 보존!)
        if self._cls is not None:
            aux_saved = getattr(shadow_model, "_t1e_aux", None)
            cpu_rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state(shadow_model.memory_atoms.device) if shadow_model.memory_atoms.is_cuda else None
            self._cls.attach(shadow_model)
            if aux_saved is not None:
                shadow_model._t1e_aux = aux_saved
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, shadow_model.memory_atoms.device)

    def detach(self, shadow_model: Any) -> None:
        if self._cls is not None:
            self._cls.detach(shadow_model)
        if self._c13_hook is not None:
            self._c13_hook.remove()
            self._c13_hook = None
        self._c13_neg_bank = None
        self._c13_neg_counts = None
        self._core.detach(shadow_model)

    def complexity_cost(self, shadow_model: Any) -> Dict[str, Any]:
        return self._core.complexity_cost(shadow_model)

    def compute_local_signal(self, ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        return self._core.compute_local_signal(ctx)

    @torch.no_grad()
    def after_step(self, ctx: Dict[str, Any]) -> None:
        # 1) 선택적 c-13 오답 기록 (0% BP)
        if self.use_c13_veto and self._c13_neg_bank is not None and self._c13_neg_counts is not None:
            out = ctx["out"]
            batch = ctx["batch"]
            if "logits" in out and "valence" in out and "labels" in batch:
                pred = out["logits"].detach().argmax(dim=-1)
                lbl = batch["labels"].detach()
                wrong = pred != lbl
                if bool(wrong.any().item()):
                    vw = F.normalize(out["valence"].detach().float()[wrong], dim=-1, eps=1e-6)
                    pw = pred[wrong]
                    for i in range(int(pw.size(0))):
                        ce = int(pw[i].item())
                        if 0 <= ce < self._c13_neg_bank.size(0):
                            if float(self._c13_neg_counts[ce].item()) < 0.5:
                                self._c13_neg_bank[ce].copy_(vw[i])
                            else:
                                self._c13_neg_bank[ce].mul_(0.88).add_(vw[i], alpha=0.12)
                            self._c13_neg_counts[ce] += 1.0
        # 2) Helix-CLS 이중 파동 기억 (0% BP)
        if self._cls is not None:
            self._cls.after_step(ctx)

    @torch.no_grad()
    def slow_consolidate(self, ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        # T3-B3 발달 불변식 이웃 재배선 수행!
        return self._core.slow_consolidate(ctx)

    def record_self_anchor(self, model: Any) -> None:
        if self._cls is not None:
            self._cls.record_self_anchor(model)

    def measure_self_core_drift(self, model: Any) -> float:
        if self._cls is not None:
            return self._cls.measure_self_core_drift(model)
        return 0.0

    def reset_eval_stats(self) -> None:
        if self._cls is not None:
            self._cls.reset_eval_stats()

    def set_cls_hook_active(self, model: Any, enabled: bool) -> None:
        """동일 가중치 위에서 순수 코어 vs Helix-CLS 보정 순효과를 잡음 없이 비교하기 위한 가역 토글."""
        if self._cls is None:
            return
        if not enabled and self._cls._hook_handle is not None:
            self._cls._hook_handle.remove()
            self._cls._hook_handle = None
        elif enabled and self._cls._hook_handle is None:
            cls_ref = self._cls

            def _reattach_hook(mod: nn.Module, inputs: Tuple[Any, ...], output: Any) -> Any:
                if mod.training or (not isinstance(output, dict)) or ("logits" not in output):
                    return output
                if not inputs or (not isinstance(inputs[0], dict)):
                    return output
                if cls_ref._class_seen_total is None or float(cls_ref._class_seen_total.sum()) < 1.0:
                    return output
                if "ascii_ink_feats" not in inputs[0]:
                    return output
                no = dict(output)
                no["logits"] = cls_ref._fuse_eval_logits(inputs[0], output)
                return no

            self._cls._hook_handle = model.register_forward_hook(_reattach_hook)

    def get_v5_stats(self) -> Dict[str, Any]:
        stats: Dict[str, Any] = {}
        if hasattr(self._core, "get_t3_stats"):
            stats.update(self._core.get_t3_stats())
        if self._cls is not None:
            stats.update(self._cls.get_eval_stats())
            stats["holo_fidelity"] = self._cls.measure_holographic_bank_fidelity()
        if self.use_c13_veto and self._c13_neg_counts is not None:
            stats["c13_neg_recorded"] = float(self._c13_neg_counts.sum().item())
        return stats


def build_phase1_v5_contenders(only_ids: Optional[List[str]] = None) -> List[Tuple[str, str, DNAPlugin]]:
    """방향 1 (다미 4판 v5 완전체 통합 검증) 4파전 라인업."""
    all_c: List[Tuple[str, str, DNAPlugin]] = [
        ("T1-E_ood_local_deq", "v4 Champ: T1-E-DEQ", T1EOODLocalDEQPlugin()),
        (
            "V5_Core_T1E_T3B3",
            "v5 Core: T1-E + T3-B3 Rewire",
            V5UnifiedHelixPlugin(dna_id="V5_Core_T1E_T3B3", use_rewiring=True, use_helix_cls=False, use_c13_veto=False),
        ),
        (
            "V5_Unified_HelixCLS",
            "v5 Unified: T1-E+T3-B3+CLS",
            V5UnifiedHelixPlugin(dna_id="V5_Unified_HelixCLS", use_rewiring=True, use_helix_cls=True, use_c13_veto=False),
        ),
        (
            "V5_Unified_CLS_C13",
            "v5 + c-13 Shock Veto",
            V5UnifiedHelixPlugin(dna_id="V5_Unified_CLS_C13", use_rewiring=True, use_helix_cls=True, use_c13_veto=True),
        ),
    ]
    if only_ids is None:
        return all_c
    wanted = set(only_ids)
    return [c for c in all_c if c[0] in wanted]
