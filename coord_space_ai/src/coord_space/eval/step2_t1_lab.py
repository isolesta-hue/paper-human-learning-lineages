"""Step 2 GPU 배치 대결 1 (`주제 1: T1-A ~ T1-D` vs `M0 / M2` 6파전) 실험실 러너.

Step 1에서 구축한 `DNAVaultRegistry` + `ShadowSlotContext` + `forensic_harness`를 전면 연동해
Task C (3D 물리) & Task S (24×24 OOD 아스키 1~3계단) 2종 과제에서 6개 후보를 동일 조건으로 대결시킨다.

매 후보 자동 검증 항목:
  1. `verify_structural_firewall` (어텐션 0% + 방화벽 기울기 0.0 수학적 증명)
  2. `verify_parameter_movement` (실제 `RuleEngine` 및 어댑터 학습 이동 증명)
  3. `check_activity_and_weight_health` (NaN/폭주 · 단일 클래스 붕괴 적발)
  4. Mid-Model `WaveFieldLaw` Swap 시험 (0ep 즉시 생존율 -> 6ep 국지 재적응)
  5. `run_permutation_null_control` (`shuffle(y)` 순열 음성 대조군!)
  6. `D169OccamRatchet` (`strict` vs `lenient` 1단계 인간 승인 제안서 자동 생성)
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..dna_vault import (
    DNAPlugin,
    DNAVaultRegistry,
    EvidenceRecord,
    ShadowSlotContext,
    ensure_seed_registry_file,
)
from ..dna_vault.plugins_t1 import build_step2_t1_contenders
from ..engine.model import CoordSpaceModel
from ..tasks.harness import BenchmarkBundle, build_benchmark_v1
from .ascii_ladder_suite import _eval_ascii_model
from .feedback_learning_lab import _build_helix_for_task, _compute_task_loss, _eval_physics
from .forensic_harness import (
    D169OccamRatchet,
    check_activity_and_weight_health,
    run_permutation_null_control,
    snapshot_params,
    verify_parameter_movement,
    verify_structural_firewall,
)
from .trainer import _slice_tensor_dict, collate_batch, set_seed


def _eval_and_collect_logits(
    model: CoordSpaceModel,
    data: Dict[str, torch.Tensor],
    modality: str,
    subtypes: Sequence[str],
    batch_size: int = 64,
) -> Tuple[Dict[str, object], torch.Tensor]:
    model.eval()
    logits_list: List[torch.Tensor] = []
    n = int(data["labels"].size(0))
    with torch.no_grad():
        for st in range(0, n, batch_size):
            ed = min(n, st + batch_size)
            b = {k: v[st:ed] for k, v in data.items()}
            o = model(b)
            logits_list.append(o["logits"].detach().cpu())  # type: ignore[union-attr]
    all_logits = torch.cat(logits_list, dim=0)
    if modality == "physics":
        metrics: Dict[str, object] = dict(_eval_physics(model, data, batch_size=batch_size))
    else:
        metrics = dict(_eval_ascii_model(model, data, subtypes, batch_size=batch_size))
    return metrics, all_logits


def _train_contender_once(
    base_champion: CoordSpaceModel,
    dna_id: str,
    label: str,
    plugin: DNAPlugin,
    bundle: BenchmarkBundle,
    train_d: Dict[str, torch.Tensor],
    val_d: Dict[str, torch.Tensor],
    test_d: Dict[str, torch.Tensor],
    val_subs: Sequence[str],
    test_subs: Sequence[str],
    epochs: int,
    swap_epochs: int,
    null_epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Tuple[Dict[str, object], EvidenceRecord]:
    set_seed(seed)
    modality = bundle.modality
    n_train = int(train_d["labels"].size(0))
    num_classes = len(bundle.classes)
    sample_b = _slice_tensor_dict(train_d, torch.arange(min(8, n_train), device=device))

    with ShadowSlotContext(base_champion, plugin) as (model, active_plugin):
        extra_params = int(active_plugin.complexity_cost(model)["extra_params"])
        expect_fw = bool(getattr(active_plugin, "expect_firewall", True))

        # 1) 학습 전 포렌식 방화벽 구조 증명!
        fw_rep = verify_structural_firewall(
            model=model,
            sample_batch=sample_b,
            expect_zero_attention=True,
            expect_firewall=expect_fw,
            expect_engine_zero_bp=False,
        )
        assert fw_rep.passed, f"[{dna_id}] 방화벽 구조 증명 실패: {fw_rep.failures}"

        eng_params = list(model.engine.parameters()) if model.engine is not None else []
        eng_before = snapshot_params(eng_params)

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        lr = 2.4e-3
        opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=5e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.12)

        best_val = -1e9
        best_state: Optional[Dict[str, torch.Tensor]] = None
        curve: List[Dict[str, float]] = []

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        t0 = time.time()

        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(n_train, device=device)
            for st in range(0, n_train, batch_size):
                idx = perm[st : st + batch_size]
                b = _slice_tensor_dict(train_d, idx)
                opt.zero_grad(set_to_none=True)
                out = model(b)
                loss = _compute_task_loss(model, out, b, modality)
                sig = active_plugin.compute_local_signal(
                    {"model": model, "out": out, "batch": b, "modality": modality}
                )
                if sig is not None and sig.get("extra_loss") is not None:
                    loss = loss + sig["extra_loss"]
                if loss.requires_grad:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.2)
                    opt.step()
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

        # 2) 죽은 학습 적발(실제 RuleEngine 파라미터 이동 검증)
        mv_rep = verify_parameter_movement(eng_before, eng_params, group_name=f"{dna_id}.engine")

        if best_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        final_test, test_logits = _eval_and_collect_logits(
            model, test_d, modality, test_subs, batch_size=batch_size
        )

        # 3) 가중치 유한성 · 단일 클래스 붕괴/침묵 편향 건강 진단
        health_rep = check_activity_and_weight_health(
            model=model,
            logits=test_logits,
            num_classes=num_classes,
            max_single_class_ratio=0.95 if epochs > 2 else 1.0,
            min_pred_entropy_ratio=0.10 if epochs > 2 else 0.0,
        )

        # 4) Mid-Model WaveFieldLaw Swap 시험 (0ep 충격 -> swap_epochs 국지 재적응)
        swap_model = copy.deepcopy(model)
        assert swap_model.engine is not None
        wave_idx = list(swap_model.engine.enabled_law_names).index("wave_field")
        new_wave = swap_model.engine.laws[wave_idx]
        for sub in new_wave.modules():
            if hasattr(sub, "reset_parameters"):
                sub.reset_parameters()

        if modality == "physics":
            swap_0 = float(_eval_physics(swap_model, test_d, batch_size=batch_size)["accuracy"])
        else:
            swap_0 = float(_eval_ascii_model(swap_model, test_d, test_subs, batch_size=batch_size)["accuracy"])

        for p in swap_model.parameters():
            p.requires_grad_(False)
        wave_params = list(new_wave.parameters())
        for p in wave_params:
            p.requires_grad_(True)
        wave_before_swap = snapshot_params(wave_params)
        opt_sw = torch.optim.AdamW(wave_params, lr=3.0e-3, weight_decay=2e-3)

        t_sw = time.time()
        for _sw_ep in range(1, swap_epochs + 1):
            swap_model.train()
            perm = torch.randperm(n_train, device=device)
            for st in range(0, n_train, batch_size):
                idx = perm[st : st + batch_size]
                b = _slice_tensor_dict(train_d, idx)
                opt_sw.zero_grad(set_to_none=True)
                out_sw = swap_model(b)
                loss_sw = _compute_task_loss(swap_model, out_sw, b, modality)
                sig_sw = active_plugin.compute_local_signal(
                    {"model": swap_model, "out": out_sw, "batch": b, "modality": modality}
                )
                if sig_sw is not None and sig_sw.get("extra_loss") is not None:
                    loss_sw = loss_sw + sig_sw["extra_loss"]
                if loss_sw.requires_grad:
                    loss_sw.backward()
                    torch.nn.utils.clip_grad_norm_(wave_params, 1.2)
                    opt_sw.step()
        swap_sec = round(time.time() - t_sw, 2)
        wave_sw_mv = verify_parameter_movement(wave_before_swap, wave_params, group_name=f"{dna_id}.swap_wave")

        if modality == "physics":
            swap_after = float(_eval_physics(swap_model, test_d, batch_size=batch_size)["accuracy"])
        else:
            swap_after = float(_eval_ascii_model(swap_model, test_d, test_subs, batch_size=batch_size)["accuracy"])

    # 5) shuffle(y) 순열 음성 대조군 (독립 ShadowSlotContext로 라벨 셔플 검증!)
    def _null_train_eval(shuf_train: Dict[str, torch.Tensor], te_data: Dict[str, torch.Tensor]) -> float:
        set_seed(seed + 777)
        with ShadowSlotContext(base_champion, copy.deepcopy(plugin)) as (null_m, null_p):
            t_params = [p for p in null_m.parameters() if p.requires_grad]
            op_n = torch.optim.AdamW(t_params, lr=2.4e-3, weight_decay=5e-3)
            n_tr = int(shuf_train["labels"].size(0))
            for _ in range(max(1, null_epochs)):
                null_m.train()
                pm = torch.randperm(n_tr, device=device)
                for st in range(0, n_tr, batch_size):
                    b = _slice_tensor_dict(shuf_train, pm[st : st + batch_size])
                    op_n.zero_grad(set_to_none=True)
                    o_n = null_m(b)
                    l_n = _compute_task_loss(null_m, o_n, b, modality)
                    s_n = null_p.compute_local_signal(
                        {"model": null_m, "out": o_n, "batch": b, "modality": modality}
                    )
                    if s_n is not None and s_n.get("extra_loss") is not None:
                        l_n = l_n + s_n["extra_loss"]
                    if l_n.requires_grad:
                        l_n.backward()
                        torch.nn.utils.clip_grad_norm_(t_params, 1.2)
                        op_n.step()
            if modality == "physics":
                return float(_eval_physics(null_m, te_data, batch_size=batch_size)["accuracy"])
            return float(_eval_ascii_model(null_m, te_data, test_subs, batch_size=batch_size)["accuracy"])

    null_rep = run_permutation_null_control(
        train_and_eval_fn=_null_train_eval,
        train_data=train_d,
        test_data=test_d,
        num_classes=num_classes,
        seed=seed + 1337,
        chance_margin=0.20 if epochs <= 2 else 0.14,
    )

    base_acc = float(final_test["accuracy"])
    swap_ret = round(swap_after / max(1e-4, base_acc), 4)
    sec_per_ep = round(elapsed_train / max(1, epochs), 3)
    forensic_all_ok = fw_rep.passed and mv_rep.passed and health_rep.passed and wave_sw_mv.passed

    ev_record = EvidenceRecord(
        run_id=f"step2_t1_{bundle.name}_s{seed}",
        task=bundle.name,
        accuracy=round(base_acc, 4),
        ood_accuracy=round(base_acc, 4),
        swap_0ep_acc=round(swap_0, 4),
        swap_recovered_acc=round(swap_after, 4),
        swap_retention=swap_ret,
        peak_vram_mb=peak_mb,
        sec_per_epoch=sec_per_ep,
        extra_params=extra_params,
        code_complexity_lines=int(plugin.code_complexity_lines),
        forensic_passed=forensic_all_ok,
        shuffle_control_passed=null_rep.passed,
        shuffle_control_acc=float(null_rep.checks["null_test_acc"]),
        notes=f"Step 2 T1 bake-off ({label})",
    )

    res: Dict[str, object] = {
        "dna_id": dna_id,
        "label": label,
        "epochs": epochs,
        "elapsed_sec": round(elapsed_train, 2),
        "sec_per_epoch": sec_per_ep,
        "peak_gpu_mb": peak_mb,
        "extra_params": extra_params,
        "test_acc": round(base_acc, 4),
        "plug_and_play_swap": {
            "pre_swap_acc": round(base_acc, 4),
            "post_swap_0ep_acc": round(swap_0, 4),
            "recovered_acc": round(swap_after, 4),
            "recovery_ratio": swap_ret,
            "swap_elapsed_sec": swap_sec,
            "wave_moved": wave_sw_mv.passed,
        },
        "forensic": {
            "passed": forensic_all_ok,
            "firewall": fw_rep.to_dict(),
            "engine_movement": mv_rep.to_dict(),
            "health": health_rep.to_dict(),
            "shuffle_null_control": null_rep.to_dict(),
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
        extra_s = (
            f"posMAE={res['pos_mae']:.3f}"
            if modality == "physics"
            else f"ascIoU={res['ascii_recon_iou']:.3f} w2aIoU={res['word_to_ascii_iou']:.3f}"
        )
        log_fn(
            f"  [{dna_id:24s}] acc={base_acc:.4f} ({extra_s}) | {sec_per_ep:.2f}s/ep | "
            f"VRAM={peak_mb:.1f}MB | +params={extra_params} | Swap={swap_0:.3f}->{swap_after:.3f}({swap_ret*100:.1f}%) | "
            f"forensic={'OK' if forensic_all_ok else 'FAIL'} | null={null_rep.checks['null_test_acc']:.3f}({'OK' if null_rep.passed else 'FAIL'})"
        )
    return res, ev_record


def run_step2_t1_bakeoff(
    n_physics: int = 1000,
    n_ascii: int = 1200,
    epochs_physics: int = 20,
    epochs_ascii: int = 20,
    swap_epochs: int = 6,
    null_epochs: int = 3,
    batch_size: int = 48,
    seed: int = 42,
    only_contenders: Optional[List[str]] = None,
    only_tasks: Optional[List[str]] = None,
    device: Optional[torch.device] = None,
    save_dir: Optional[Path] = None,
    log_fn: Optional[Callable[[str], None]] = print,
) -> Dict[str, object]:
    """Step 2 (주제 1: T1-A~E vs M0/M2) 종합 GPU 배치 대결 실행."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        _w = torch.randn(64, 64, device=device)
        _ = (_w @ _w).sum().item()
        torch.cuda.synchronize(device)

    t_all = time.time()
    reg_path = ensure_seed_registry_file(force=False)
    vault = DNAVaultRegistry.load(reg_path)

    strict_ratchet = D169OccamRatchet(policy="strict", autonomy_stage=1)
    lenient_ratchet = D169OccamRatchet(policy="lenient", autonomy_stage=1)

    results_by_task: Dict[str, Dict[str, object]] = {}
    all_task_specs = (
        ("task_c", "Task C: 3D Physics Simulation", n_physics, epochs_physics),
        ("task_s", "Task S: 24x24 OOD ASCII Ladder (Stages 1-3)", n_ascii, epochs_ascii),
    )
    task_specs = (
        tuple(s for s in all_task_specs if s[0] in set(only_tasks))
        if only_tasks
        else all_task_specs
    )
    contender_list = build_step2_t1_contenders(only_ids=only_contenders)

    for tname, ttitle, n_samp, n_ep in task_specs:
        if log_fn:
            log_fn(f"\n================ [Step 2 | {ttitle} | N={n_samp}, {n_ep}ep] ================")
        bundle = build_benchmark_v1(tname, n_samples=n_samp, seed=seed)
        train_d = collate_batch(bundle.train, bundle.modality, device)
        val_d = collate_batch(bundle.val, bundle.modality, device)
        test_d = collate_batch(bundle.test, bundle.modality, device)
        val_subs = [getattr(s, "subtype", "all") for s in bundle.val]
        test_subs = [getattr(s, "subtype", "all") for s in bundle.test]

        # 모든 후보가 100% 동일한 초기 가중치 챔피언 본체에서 그림자 복제(ShadowSlotContext)로 출발!
        base_champion = _build_helix_for_task(bundle, device, seed)
        base_param_count = base_champion.count_parameters()

        contender_results: Dict[str, Dict[str, object]] = {}
        evidence_map: Dict[str, EvidenceRecord] = {}
        for dna_id, label, plugin in contender_list:
            res, ev = _train_contender_once(
                base_champion=base_champion,
                dna_id=dna_id,
                label=label,
                plugin=plugin,
                bundle=bundle,
                train_d=train_d,
                val_d=val_d,
                test_d=test_d,
                val_subs=val_subs,
                test_subs=test_subs,
                epochs=n_ep,
                swap_epochs=swap_epochs,
                null_epochs=null_epochs,
                batch_size=batch_size,
                seed=seed,
                device=device,
                log_fn=log_fn,
            )
            contender_results[dna_id] = res
            evidence_map[dna_id] = ev
            if dna_id in vault.cards:
                vault.record_evidence(dna_id, ev)

        # 상대 속도·VRAM 비율 및 M2 챔피언 대비 D169 라쳇(strict vs lenient) 1단계 제안서 생성!
        ref_key = "M0_full_bptt" if "M0_full_bptt" in contender_results else next(iter(contender_results))
        base_spd = float(contender_results[ref_key]["sec_per_epoch"])
        base_mem = max(1.0, float(contender_results[ref_key]["peak_gpu_mb"]))
        champ_ev = evidence_map.get("M2_local_pc")
        ratchet_verdicts: Dict[str, Dict[str, object]] = {}

        for dna_id, c_res in contender_results.items():
            c_res["speedup_vs_bptt"] = round(base_spd / max(1e-4, float(c_res["sec_per_epoch"])), 2)
            c_res["vram_ratio_vs_bptt"] = round(float(c_res["peak_gpu_mb"]) / base_mem, 3)
            if champ_ev is not None and dna_id.startswith("T1-"):
                s_dec = strict_ratchet.evaluate(champ_ev, evidence_map[dna_id], base_param_count=base_param_count)
                l_dec = lenient_ratchet.evaluate(champ_ev, evidence_map[dna_id], base_param_count=base_param_count)
                ratchet_verdicts[dna_id] = {
                    "strict": s_dec.to_dict(),
                    "lenient": l_dec.to_dict(),
                }
                if log_fn:
                    log_fn(
                        f"    ↳ [D169 vs M2] {dna_id}: strict={s_dec.recommendation} (dU={s_dec.net_utility_delta:+.4f}) "
                        f"| lenient={l_dec.recommendation} (dOOD={l_dec.ood_acc_delta:+.4f}, tax={l_dec.complexity_tax:.4f})"
                    )

        results_by_task[tname] = {
            "title": ttitle,
            "modality": bundle.modality,
            "n_samples": n_samp,
            "epochs": n_ep,
            "base_param_count": base_param_count,
            "contenders": contender_results,
            "ratchet_vs_m2": ratchet_verdicts,
        }

    report: Dict[str, object] = {
        "suite": "helix_step2_t1_high_bandwidth_local_bakeoff",
        "device": str(device),
        "seed": seed,
        "elapsed_total_sec": round(time.time() - t_all, 1),
        "tasks": results_by_task,
    }

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "step2_t1_bakeoff_summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        vault.save(save_dir / "vault_registry_step2_snapshot.json")
    return report
