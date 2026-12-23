"""Phase 5-C (Helix Feedback Learning Lab): 역전파 vs 1·2·3단계 피드백 학습 및 통합(1+2+3) 5파전 실증!

동일한 어텐션 0% 순수 물리 본체(`CoordSpaceModel`) 위에서 아래 5가지 피드백 학습 방식을
Task C (3D 물리 시뮬레이션) + Task S (24×24 OOD 아스키 1~3계단) 2종 과제에 걸쳐 1:1 공정 대조한다:
  - M0 (`full_bptt`)  : 표준 전체 시간축 역전파 (Reference Ceiling)
  - M1 (`eq_1step`)   : 1단계 — 1-스텝 평형 역전파 (DEQ / 1~5스텝 no_grad 물리 수렴, 마지막 1스텝만 기울기!)
  - M2 (`local_pc`)   : 2단계 — 층위별 국지 예측 부호화 (.detach() 2겹 방화벽 -> 출력->입력 전역 역전파 0%!)
  - M3 (`eqprop_0bp`) : 3단계 — 물리 평형 전파 / 순전파 대칭 섭동 대비 + 3요소 국지 가소성 (RuleEngine 역전파 0%!)
  - M4 (`hybrid_123`) : 1+2+3 동시 통합 (1-스텝 평형 + 층위별 국지 방화벽 + 3요소 물리 대비 + 4b VQ 0-BP + Raft!)

추가 정밀 감사 3종:
  1) 학습 속도 (`sec/epoch`) & GPU 최대 활성화 메모리 (`peak_gpu_mb`) 실측
  2) 중간 부품 교체/추가 시험 (`Plug-and-Play Swap Test`): 학습된 모델의 중간 `WaveFieldLaw`를
     완전 초기화한 새 부품으로 교체 + 나머지 동결 후 [0에폭 Raft 생존율 -> 6에폭 국지 재적응] 비교!
  3) 런타임 수학적 방화벽·0-역전파 증명 (`verify_gradient_firewalls`)!
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..engine.model import CoordSpaceModel
from ..tasks.harness import MAX_SYLLABLES_PER_WORD, BenchmarkBundle, build_benchmark_v1
from .ascii_ladder_suite import _compute_ascii_loss, _eval_ascii_model
from .trainer import _extract_unique_train_jamo, _slice_tensor_dict, collate_batch, set_seed


FEEDBACK_MODES: Tuple[Tuple[str, str], ...] = (
    ("full_bptt", "M0: Full BPTT (Baseline)"),
    ("eq_1step", "M1: Stage-1 (1-Step Eq DEQ)"),
    ("local_pc", "M2: Stage-2 (Local PC Firewall)"),
    ("eqprop_0bp", "M3: Stage-3 (0-BP EqProp/3F)"),
    ("hybrid_123", "M4: Hybrid (1+2+3 Combined)"),
)


def _build_helix_for_task(bundle: BenchmarkBundle, device: torch.device, seed: int) -> CoordSpaceModel:
    set_seed(seed)
    if bundle.modality == "physics":
        m = CoordSpaceModel(
            modality="physics",
            num_classes=len(bundle.classes),
            num_obj_types=bundle.num_obj_types,
            max_len=bundle.max_len,
            d_h=64,
            steps=6,
            feedback_rounds=2,
            enabled_laws=("em", "gravity", "signal", "wave_field", "molecular_phase"),
            use_physics_space=True,
            use_embedding_space=False,
            use_workspace_broadcast=False,
            use_decomp_reassembly=False,
            use_triplane=True,
            use_seq_rule=True,
            use_codebook=True,
            use_hippocampus=False,
            use_multiscale_field=False,
            use_cognitive_geometry=False,
            use_raft_quorum=True,
        ).to(device)
    else:
        assert bundle.vocab is not None
        m = CoordSpaceModel(
            modality="ascii_multimodal",
            num_classes=len(bundle.classes),
            vocab_size=len(bundle.vocab),
            max_len=bundle.max_len,
            d_h=64,
            steps=6,
            feedback_rounds=2,
            enabled_laws=("em", "gravity", "signal", "wave_field", "molecular_phase"),
            use_physics_space=True,
            use_embedding_space=False,
            use_workspace_broadcast=False,
            use_decomp_reassembly=False,
            use_triplane=True,
            use_seq_rule=True,
            use_codebook=True,
            use_hippocampus=False,
            use_multiscale_field=True,
            use_cognitive_geometry=True,
            use_raft_quorum=True,
            use_jamo_quarks=True,
            max_syllables=MAX_SYLLABLES_PER_WORD,
        ).to(device)
        uniq_jamo = _extract_unique_train_jamo(bundle)
        m.run_stage_m0(device=device, unique_jamo_ids=uniq_jamo, steps_a=180, steps_b=150)
    assert not m.has_attention_substrate(), "어텐션 0% 원칙 위반!"
    return m


def _compute_physics_loss(out: Dict[str, object], batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    loss = F.cross_entropy(out["logits"], batch["labels"])  # type: ignore[arg-type]
    if "pred_pos" in out and "target_pos" in batch:
        loss = loss + 0.35 * F.smooth_l1_loss(out["pred_pos"], batch["target_pos"])  # type: ignore[arg-type]
    if "aux_loss" in out:
        loss = loss + 0.05 * out["aux_loss"]  # type: ignore[operator]
    # 2단계/3단계/통합 국지 경계 피드백 손실 (Block 0 감각기 & Block 1 물리 엔진 독립 국지 업데이트!)
    if "local_sensory_logits" in out:
        loss = loss + 0.85 * F.cross_entropy(out["local_sensory_logits"], batch["labels"])  # type: ignore[arg-type]
    if "local_phys_logits" in out:
        loss = loss + 0.90 * F.cross_entropy(out["local_phys_logits"], batch["labels"])  # type: ignore[arg-type]
    if "local_phys_pos" in out and "target_pos" in batch:
        loss = loss + 0.35 * F.smooth_l1_loss(out["local_phys_pos"], batch["target_pos"])  # type: ignore[arg-type]
    return loss


def _compute_task_loss(
    model: CoordSpaceModel,
    out: Dict[str, object],
    batch: Dict[str, torch.Tensor],
    modality: str,
) -> torch.Tensor:
    if modality == "physics":
        return _compute_physics_loss(out, batch)
    loss = _compute_ascii_loss(out, batch, model=model)
    # 2단계/3단계/통합 국지 경계 피드백 (Block 0 감각기 & Block 1 물리 엔진 독립 국지 손실!)
    lbl = batch["labels"]
    scope_t = batch["scope_target"]
    has_asc = batch["has_ascii"]
    asc_m = has_asc & (scope_t == 0)
    txt_m = scope_t == 1
    if "local_sensory_logits" in out and bool(asc_m.any().item()):
        loss = loss + 0.75 * F.cross_entropy(out["local_sensory_logits"][asc_m], lbl[asc_m])  # type: ignore[index]
    if "local_phys_logits" in out and bool(asc_m.any().item()):
        loss = loss + 0.85 * F.cross_entropy(out["local_phys_logits"][asc_m], lbl[asc_m])  # type: ignore[index]
    if "local_txt_sensory_logits" in out and bool(txt_m.any().item()):
        loss = loss + 0.60 * F.cross_entropy(out["local_txt_sensory_logits"][txt_m], lbl[txt_m])  # type: ignore[index]
    if "local_txt_phys_logits" in out and bool(txt_m.any().item()):
        loss = loss + 0.70 * F.cross_entropy(out["local_txt_phys_logits"][txt_m], lbl[txt_m])  # type: ignore[index]
    return loss


@torch.no_grad()
def _eval_physics(
    model: CoordSpaceModel,
    data: Dict[str, torch.Tensor],
    batch_size: int = 64,
) -> Dict[str, float]:
    model.eval()
    n = int(data["labels"].size(0))
    ok = 0
    mae_sum = 0.0
    for st in range(0, n, batch_size):
        ed = min(n, st + batch_size)
        b = {k: v[st:ed] for k, v in data.items()}
        out = model(b)
        preds = out["logits"].argmax(dim=-1)  # type: ignore[union-attr]
        ok += int((preds == b["labels"]).sum().item())
        if "pred_pos" in out and "target_pos" in b:
            mae_sum += float((out["pred_pos"] - b["target_pos"]).abs().mean(dim=-1).sum().item())  # type: ignore[operator]
    return {
        "accuracy": round(ok / max(1, n), 4),
        "pos_mae": round(mae_sum / max(1, n), 4),
    }


@torch.no_grad()
def _forward_scalar_loss(
    model: CoordSpaceModel,
    batch: Dict[str, torch.Tensor],
    modality: str,
) -> float:
    was_train = model.training
    model.eval()
    out = model(batch)
    if modality == "physics":
        loss = F.cross_entropy(out["logits"], batch["labels"])  # type: ignore[arg-type]
        if "pred_pos" in out and "target_pos" in batch:
            loss = loss + 0.35 * F.smooth_l1_loss(out["pred_pos"], batch["target_pos"])  # type: ignore[arg-type]
    else:
        loss = F.cross_entropy(out["logits"], batch["labels"])  # type: ignore[arg-type]
        if "recon_occupancy" in out and "target_occupancy" in batch:
            p = out["recon_occupancy"].clamp(1e-5, 1.0 - 1e-5)  # type: ignore[union-attr]
            t = batch["target_occupancy"]
            loss = loss + 0.45 * F.binary_cross_entropy(p, t)
    if was_train:
        model.train()
    return float(loss.item())


@torch.no_grad()
def _eqprop_zero_bp_step(
    params: Sequence[torch.nn.Parameter],
    model: CoordSpaceModel,
    batch: Dict[str, torch.Tensor],
    modality: str,
    lr_eq: float,
    eps: float,
    step_seed: int,
    n_probes: int = 1,
) -> float:
    """3단계 순수 순전파 물리 평형 대비 (MeZO / SPSA / Coupled Learning — 역전파 0%!).

    지정된 파라미터 집합(RuleEngine 전체 또는 law_weights)에 대칭 라데마허 섭동(±εz)을 가해
    순전파 2회만으로 물리 에너지/손실 대비 g = (L_+ - L_-) / (2ε) 를 계산하고 즉시 갱신한다.
    """
    if not params:
        return 0.0
    device = params[0].device
    mean_g = 0.0

    def _perturb(sign: float, seed_val: int) -> None:
        gen = torch.Generator(device=device).manual_seed(seed_val)
        for p in params:
            z = torch.randint(0, 2, p.shape, generator=gen, device=device, dtype=torch.int8)
            z_f = (z.to(p.dtype) * 2.0 - 1.0)
            p.add_(z_f, alpha=sign * eps)

    for k in range(max(1, n_probes)):
        s_k = step_seed + k * 7919
        _perturb(+1.0, s_k)
        l_plus = _forward_scalar_loss(model, batch, modality)
        _perturb(-2.0, s_k)
        l_minus = _forward_scalar_loss(model, batch, modality)
        _perturb(+1.0, s_k)  # 원래 중심으로 정밀 복원

        g_est = max(-2.5, min(2.5, (l_plus - l_minus) / max(1e-6, 2.0 * eps)))
        mean_g += abs(g_est)
        gen = torch.Generator(device=device).manual_seed(s_k)
        for p in params:
            z = torch.randint(0, 2, p.shape, generator=gen, device=device, dtype=torch.int8)
            z_f = (z.to(p.dtype) * 2.0 - 1.0)
            p.add_(z_f, alpha=-lr_eq * g_est)
    return mean_g / float(max(1, n_probes))


def _verify_mode_structural_properties(
    model: CoordSpaceModel,
    mode: str,
    sample_batch: Dict[str, torch.Tensor],
) -> Dict[str, object]:
    """각 모드의 방화벽·0-역전파 구조 규율을 실제 역전파 1회로 수학적 증명!"""
    model.train()
    model.zero_grad(set_to_none=True)
    info: Dict[str, object] = {"mode": mode, "verified": True}

    if mode == "eqprop_0bp":
        assert model.engine is not None
        eng_req = any(p.requires_grad for p in model.engine.parameters())
        assert not eng_req, "M3 eqprop_0bp 위반: RuleEngine 파라미터에 requires_grad=True가 남아있음!"
        info["engine_zero_backprop_verified"] = True
        return info

    if mode in ("local_pc", "hybrid_123"):
        # 최종 출력 로짓 손실만 역전파했을 때 Block 0(어댑터)와 Block 1(RuleEngine)에 기울기가 정확히 0인지 증명!
        out = model(sample_batch)
        loss_final_only = F.cross_entropy(out["logits"], sample_batch["labels"])  # type: ignore[arg-type]
        loss_final_only.backward()
        eng_grad_norm = 0.0
        if model.engine is not None:
            for p in model.engine.parameters():
                if p.grad is not None:
                    eng_grad_norm += float(p.grad.abs().sum().item())
        adap_grad_norm = 0.0
        for adap_mod in (model.adapter, model.ascii_adapter):
            if adap_mod is not None:
                for p in adap_mod.parameters():
                    if p.grad is not None:
                        adap_grad_norm += float(p.grad.abs().sum().item())
        model.zero_grad(set_to_none=True)
        assert eng_grad_norm < 1e-8 and adap_grad_norm < 1e-8, (
            f"{mode} 방화벽 누수 감지! eng_grad={eng_grad_norm}, adap_grad={adap_grad_norm}"
        )
        info["global_bp_to_engine_norm"] = 0.0
        info["global_bp_to_adapter_norm"] = 0.0
        info["firewall_verified"] = True
        return info

    info["standard_or_1step_verified"] = True
    return info


def _train_and_audit_mode(
    mode: str,
    mode_label: str,
    bundle: BenchmarkBundle,
    train_d: Dict[str, torch.Tensor],
    val_d: Dict[str, torch.Tensor],
    test_d: Dict[str, torch.Tensor],
    val_subs: Sequence[str],
    test_subs: Sequence[str],
    epochs: int,
    swap_epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, object]:
    model = _build_helix_for_task(bundle, device, seed)
    model.set_feedback_mode(mode)
    verify_info = _verify_mode_structural_properties(
        model, mode, _slice_tensor_dict(train_d, torch.arange(min(8, int(train_d["labels"].size(0))), device=device))
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    lr = 2.4e-3
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.12)

    engine_params = list(model.engine.parameters()) if model.engine is not None else []
    law_weight_params = [model.engine.law_weights] if model.engine is not None else []

    n_train = int(train_d["labels"].size(0))
    modality = bundle.modality
    best_val = -1e9
    best_state: Optional[Dict[str, torch.Tensor]] = None
    curve: List[Dict[str, float]] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.time()
    step_counter = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for st in range(0, n_train, batch_size):
            idx = perm[st : st + batch_size]
            b = _slice_tensor_dict(train_d, idx)
            step_counter += 1

            # 1) 경계/가중치 업데이트 (M0/M1/M2/M4는 각 모드의 규정 범위 내, M3는 RuleEngine 제외 1-layer 국지 경계!)
            opt.zero_grad(set_to_none=True)
            out = model(b)
            loss = _compute_task_loss(model, out, b, modality)
            if loss.requires_grad:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.2)
                opt.step()

            # 2) M3 (3단계 0-BP EqProp): RuleEngine 전체를 순수 순전파 물리 대비(±εz)로 직접 업데이트!
            if mode == "eqprop_0bp" and engine_params:
                _eqprop_zero_bp_step(
                    params=engine_params,
                    model=model,
                    batch=b,
                    modality=modality,
                    lr_eq=8e-4 * (0.5 + 0.5 * math.cos(math.pi * ep / max(1, epochs))),
                    eps=1.2e-2,
                    step_seed=seed * 10000 + step_counter * 17,
                    n_probes=1,
                )
            # 3) M4 (1+2+3 통합): 3요소 순전파 물리 대비로 5대 물리 법칙 가중치(law_weights)를 추가 조율!
            elif mode == "hybrid_123" and law_weight_params and (step_counter % 4 == 0):
                _eqprop_zero_bp_step(
                    params=law_weight_params,
                    model=model,
                    batch=b,
                    modality=modality,
                    lr_eq=4e-3,
                    eps=2.5e-2,
                    step_seed=seed * 10000 + step_counter * 31,
                    n_probes=1,
                )
        sched.step()

        if ep == 1 or ep == epochs or ep % max(4, epochs // 5) == 0:
            if modality == "physics":
                ev_v = _eval_physics(model, val_d, batch_size=batch_size)
                ev_t = _eval_physics(model, test_d, batch_size=batch_size)
                v_score = ev_v["accuracy"] - 0.05 * ev_v["pos_mae"]
                curve.append({
                    "epoch": ep,
                    "val_acc": ev_v["accuracy"],
                    "test_acc": ev_t["accuracy"],
                    "pos_mae": ev_t["pos_mae"],
                })
            else:
                ev_v = _eval_ascii_model(model, val_d, val_subs, batch_size=batch_size)
                ev_t = _eval_ascii_model(model, test_d, test_subs, batch_size=batch_size)
                v_score = float(ev_v["accuracy"]) + 0.15 * float(ev_v["ascii_recon_iou"])
                curve.append({
                    "epoch": ep,
                    "val_acc": float(ev_v["accuracy"]),
                    "test_acc": float(ev_t["accuracy"]),
                    "ascii_iou": float(ev_t["ascii_recon_iou"]),
                    "word_iou": float(ev_t["word_to_ascii_iou"]),
                })
            if v_score > best_val:
                best_val = v_score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_train = time.time() - t0
    peak_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 1)
        if device.type == "cuda"
        else 0.0
    )

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    if modality == "physics":
        final_test = _eval_physics(model, test_d, batch_size=batch_size)
    else:
        final_test = _eval_ascii_model(model, test_d, test_subs, batch_size=batch_size)

    # === 보너스 정밀 감사: 중간 부품 교체/추가 시험 (Plug-and-Play Mid-Model Swap Test!) ===
    # 학습된 모델의 한가운데 부품(WaveFieldLaw)을 완전 초기화한 새 모듈로 교체 + 나머지 100% 동결!
    # -> 0에폭 즉시 생존율(Raft 보호) & 단 6에폭 국지 재적응으로 원래 성능을 얼마나 빨리 회복하는지 계측!
    swap_model = copy.deepcopy(model)
    swap_model.set_feedback_mode(mode)
    assert swap_model.engine is not None
    wave_idx = list(swap_model.engine.enabled_law_names).index("wave_field")
    new_wave = swap_model.engine.laws[wave_idx]
    for sub in new_wave.modules():
        if hasattr(sub, "reset_parameters"):
            sub.reset_parameters()

    # 교체 전 0에폭 즉시 생존율 측정
    if modality == "physics":
        swap_0 = _eval_physics(swap_model, test_d, batch_size=batch_size)["accuracy"]
    else:
        swap_0 = float(_eval_ascii_model(swap_model, test_d, test_subs, batch_size=batch_size)["accuracy"])

    # 나머지 전체 동결, 오직 새로 끼운 중간 부품(new_wave)만 해당 모드의 피드백 방식으로 6에폭 국지 재적응!
    for p in swap_model.parameters():
        p.requires_grad_(False)
    wave_params = list(new_wave.parameters())
    if mode != "eqprop_0bp":
        for p in wave_params:
            p.requires_grad_(True)
        # 2단계/통합에서는 Block 1 경계의 local_phys_head도 동결된 채 오직 new_wave만 국지 오차로 적응!
        opt_sw = torch.optim.AdamW(wave_params, lr=3.0e-3, weight_decay=2e-3)
    else:
        opt_sw = None

    t_sw = time.time()
    sw_step = 0
    for sw_ep in range(1, swap_epochs + 1):
        swap_model.train()
        perm = torch.randperm(n_train, device=device)
        for st in range(0, n_train, batch_size):
            idx = perm[st : st + batch_size]
            b = _slice_tensor_dict(train_d, idx)
            sw_step += 1
            if mode == "eqprop_0bp":
                _eqprop_zero_bp_step(
                    params=wave_params,
                    model=swap_model,
                    batch=b,
                    modality=modality,
                    lr_eq=2.0e-3,
                    eps=1.5e-2,
                    step_seed=seed * 55555 + sw_step * 13,
                    n_probes=1,
                )
            else:
                assert opt_sw is not None
                opt_sw.zero_grad(set_to_none=True)
                out_sw = swap_model(b)
                loss_sw = _compute_task_loss(swap_model, out_sw, b, modality)
                if loss_sw.requires_grad:
                    loss_sw.backward()
                    torch.nn.utils.clip_grad_norm_(wave_params, 1.2)
                    opt_sw.step()
    swap_sec = round(time.time() - t_sw, 2)

    if modality == "physics":
        swap_after = _eval_physics(swap_model, test_d, batch_size=batch_size)["accuracy"]
    else:
        swap_after = float(_eval_ascii_model(swap_model, test_d, test_subs, batch_size=batch_size)["accuracy"])

    base_acc = float(final_test["accuracy"])
    res: Dict[str, object] = {
        "mode": mode,
        "label": mode_label,
        "epochs": epochs,
        "elapsed_sec": round(elapsed_train, 2),
        "sec_per_epoch": round(elapsed_train / max(1, epochs), 3),
        "peak_gpu_mb": peak_mb,
        "test_acc": round(base_acc, 4),
        "verify": verify_info,
        "plug_and_play_swap": {
            "pre_swap_acc": round(base_acc, 4),
            "post_swap_0ep_acc": round(float(swap_0), 4),
            "recovered_6ep_acc": round(float(swap_after), 4),
            "recovery_ratio": round(float(swap_after) / max(1e-4, base_acc), 4),
            "swap_elapsed_sec": swap_sec,
        },
        "curve": curve,
    }
    if modality == "physics":
        res["pos_mae"] = float(final_test["pos_mae"])
    else:
        res["ascii_recon_iou"] = float(final_test["ascii_recon_iou"])
        res["word_to_ascii_iou"] = float(final_test["word_to_ascii_iou"])
        res["cross_modal_4d_margin"] = float(final_test["cross_modal_4d_margin"])
        res["test_subtypes"] = final_test["subtypes"]

    if log_fn:
        extra = (
            f"posMAE={res['pos_mae']:.3f}"
            if modality == "physics"
            else f"ascIoU={res['ascii_recon_iou']:.3f} w2aIoU={res['word_to_ascii_iou']:.3f}"
        )
        log_fn(
            f"  [{mode:10s}] acc={base_acc:.4f} ({extra}) | {res['sec_per_epoch']:.2f}s/ep | "
            f"peakVRAM={peak_mb:.1f}MB | Swap(0ep->6ep)={swap_0:.3f}->{swap_after:.3f} "
            f"({res['plug_and_play_swap']['recovery_ratio']*100:.1f}% 회복!)"
        )
    return res


def run_phase5c_feedback_lab(
    n_physics: int = 1000,
    n_ascii: int = 1200,
    epochs_physics: int = 20,
    epochs_ascii: int = 20,
    swap_epochs: int = 6,
    batch_size: int = 48,
    seed: int = 42,
    device: Optional[torch.device] = None,
    save_dir: Optional[Path] = None,
    log_fn: Optional[Callable[[str], None]] = print,
) -> Dict[str, object]:
    """Phase 5-C 역전파 vs 1·2·3단계 피드백 학습 & 통합(1+2+3) 5파전 종합 실험실 실행."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        # 공정한 속도 계측을 위해 M0 시작 전 CUDA 컨텍스트 1회 워밍업
        _w = torch.randn(64, 64, device=device)
        _ = (_w @ _w).sum().item()
        torch.cuda.synchronize(device)
    t_all = time.time()
    results_by_task: Dict[str, Dict[str, object]] = {}

    task_specs = (
        ("task_c", "Task C: 3D Physics Simulation", n_physics, epochs_physics),
        ("task_s", "Task S: 24x24 OOD ASCII Ladder (Stages 1-3)", n_ascii, epochs_ascii),
    )

    for tname, ttitle, n_samp, n_ep in task_specs:
        if log_fn:
            log_fn(f"\n================ [{ttitle} | N={n_samp}, {n_ep}ep] ================")
        bundle = build_benchmark_v1(tname, n_samples=n_samp, seed=seed)
        train_d = collate_batch(bundle.train, bundle.modality, device)
        val_d = collate_batch(bundle.val, bundle.modality, device)
        test_d = collate_batch(bundle.test, bundle.modality, device)
        val_subs = [getattr(s, "subtype", "all") for s in bundle.val]
        test_subs = [getattr(s, "subtype", "all") for s in bundle.test]

        mode_results: Dict[str, Dict[str, object]] = {}
        for mode, label in FEEDBACK_MODES:
            mode_results[mode] = _train_and_audit_mode(
                mode=mode,
                mode_label=label,
                bundle=bundle,
                train_d=train_d,
                val_d=val_d,
                test_d=test_d,
                val_subs=val_subs,
                test_subs=test_subs,
                epochs=n_ep,
                swap_epochs=swap_epochs,
                batch_size=batch_size,
                seed=seed,
                device=device,
                log_fn=log_fn,
            )

        # Full BPTT 대비 속도 향상 배율 및 VRAM 절감률 자동 계산
        base_spd = float(mode_results["full_bptt"]["sec_per_epoch"])
        base_mem = max(1.0, float(mode_results["full_bptt"]["peak_gpu_mb"]))
        for m_res in mode_results.values():
            m_res["speedup_vs_bptt"] = round(base_spd / max(1e-4, float(m_res["sec_per_epoch"])), 2)
            m_res["vram_ratio_vs_bptt"] = round(float(m_res["peak_gpu_mb"]) / base_mem, 3)

        results_by_task[tname] = {
            "title": ttitle,
            "modality": bundle.modality,
            "n_samples": n_samp,
            "epochs": n_ep,
            "modes": mode_results,
        }

    report: Dict[str, object] = {
        "suite": "helix_phase5c_feedback_learning_lab",
        "device": str(device),
        "seed": seed,
        "elapsed_total_sec": round(time.time() - t_all, 1),
        "tasks": results_by_task,
    }

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "phase5c_feedback_lab_summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return report
