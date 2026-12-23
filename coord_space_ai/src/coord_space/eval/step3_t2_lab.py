"""Step 3 (주제 2: 완전 0-BP 4파전 + Task A -> Task B 연속 학습 망각 테스트) 종합 실험실 러너.

3대 무대를 동일한 포렌식 규율(`engine_zero_bp=True`, `verify_parameter_movement`,
`check_activity_and_weight_health`, `shuffle(y)` 순열 음성 대조군) 하에서 1:1 공정 대조한다:
  - 무대 1 (`task_c`): 3D 물리 시뮬레이션 (저차원 물리 0-BP 성능·속도)
  - 무대 2 (`task_s`): 24×24 OOD 아스키 1~3계단 (고차원 √P 분산 장벽 돌파 여부)
  - 무대 3 (`continual_ab`): Task S 클래스 분할 연속 학습 (Task A: 클래스 0..3 -> Task B: 클래스 4..7)
                             — 온라인 신임 챔피언(`T1-E-DEQ`) vs 0-BP 4종 vs `T2-D` 각성/수면 망각률 대결!
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from ..dna_vault import (
    DNAPlugin,
    DNAVaultRegistry,
    EvidenceRecord,
    ShadowSlotContext,
    ensure_seed_registry_file,
)
from ..dna_vault.plugins_t2 import T2DTwoPhaseSleepPlugin, build_step3_t2_contenders
from ..engine.model import CoordSpaceModel
from ..tasks.harness import BenchmarkBundle, build_benchmark_v1
from .ascii_ladder_suite import _eval_ascii_model
from .feedback_learning_lab import _build_helix_for_task, _compute_task_loss, _eval_physics
from .forensic_harness import (
    D169OccamRatchet,
    check_activity_and_weight_health,
    measure_continual_forgetting,
    run_permutation_null_control,
    snapshot_params,
    verify_parameter_movement,
    verify_structural_firewall,
)
from .trainer import _slice_tensor_dict, collate_batch, set_seed


def _filter_by_classes(
    data: Dict[str, torch.Tensor],
    subtypes: Sequence[str],
    class_ids: Sequence[int],
) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    lbl = data["labels"]
    mask = torch.zeros_like(lbl, dtype=torch.bool)
    for c in class_ids:
        mask = mask | (lbl == int(c))
    idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    sliced = _slice_tensor_dict(data, idx)
    sub_list = [subtypes[int(i.item())] for i in idx.cpu()]
    return sliced, sub_list


def _eval_and_logits(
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


def _run_training_epochs(
    model: CoordSpaceModel,
    plugin: DNAPlugin,
    train_d: Dict[str, torch.Tensor],
    modality: str,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    lr_base: float = 2.4e-3,
    is_smoke: bool = False,
) -> None:
    """단일 그림자 모델에 지정 에폭 동안 플러그인 학습(각성 + 선택적 수면 응고화)을 수행한다."""
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    # T2-D 각성기에는 온라인 덮어쓰기를 부드럽게 유지하고 수면기 응고화가 주역을 맡는다
    lr_eff = lr_base * (0.45 if isinstance(plugin, T2DTwoPhaseSleepPlugin) else 1.0)
    opt = torch.optim.AdamW(trainable_params, lr=lr_eff, weight_decay=5e-3) if trainable_params else None
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr_eff * 0.15)
        if opt is not None
        else None
    )
    if isinstance(plugin, T2DTwoPhaseSleepPlugin):
        plugin.sleep_steps = 2 if is_smoke else 10

    n_train = int(train_d["labels"].size(0))
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for st in range(0, n_train, batch_size):
            idx = perm[st : st + batch_size]
            b = _slice_tensor_dict(train_d, idx)
            ctx_step = {
                "model": model,
                "batch": b,
                "modality": modality,
                "epoch": ep,
                "total_epochs": epochs,
                "seed": seed,
            }
            plugin.before_step(ctx_step)

            if opt is not None:
                opt.zero_grad(set_to_none=True)
            out = model(b)
            ctx_step["out"] = out

            loss = _compute_task_loss(model, out, b, modality)
            sig = plugin.compute_local_signal(ctx_step)
            if sig is not None and sig.get("extra_loss") is not None:
                loss = loss + sig["extra_loss"]
            if opt is not None and loss.requires_grad:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.2)
                opt.step()

            plugin.after_step(ctx_step)

        if sched is not None:
            sched.step()

        # 수면기 응고화(T2-D 전용; 타 플러그인은 no-op)
        plugin.slow_consolidate(
            {
                "model": model,
                "modality": modality,
                "loss_fn": _compute_task_loss,
                "epoch": ep,
            }
        )


def _train_static_contender(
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
    null_epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    is_smoke: bool = False,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Tuple[Dict[str, object], EvidenceRecord]:
    set_seed(seed)
    modality = bundle.modality
    n_train = int(train_d["labels"].size(0))
    num_classes = len(bundle.classes)
    sample_b = _slice_tensor_dict(train_d, torch.arange(min(8, n_train), device=device))

    with ShadowSlotContext(base_champion, copy.deepcopy(plugin)) as (model, active_plugin):
        extra_params = int(active_plugin.complexity_cost(model)["extra_params"])
        expect_fw = bool(getattr(active_plugin, "expect_firewall", True))
        expect_0bp = bool(getattr(active_plugin, "expect_engine_zero_bp", False))

        # 1) 런타임 구조 증명 (방화벽 0.0 + 0-BP 모드에서는 RuleEngine requires_grad=False 수학적 증명!)
        fw_rep = verify_structural_firewall(
            model=model,
            sample_batch=sample_b,
            expect_zero_attention=True,
            expect_firewall=expect_fw,
            expect_engine_zero_bp=expect_0bp,
        )
        assert fw_rep.passed, f"[{dna_id}] 구조 증명 실패: {fw_rep.failures}"

        eng_params = list(model.engine.parameters()) if model.engine is not None else []
        eng_before = snapshot_params(eng_params)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        t0 = time.time()

        _run_training_epochs(
            model=model,
            plugin=active_plugin,
            train_d=train_d,
            modality=modality,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            device=device,
            is_smoke=is_smoke,
        )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_train = time.time() - t0
        peak_mb = (
            round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 1)
            if device.type == "cuda"
            else 0.0
        )

        # 2) 죽은 학습 적발 (0-BP 규칙이 진짜로 RuleEngine 가중치를 갱신했는지 L1 변화량 증명!)
        mv_rep = verify_parameter_movement(eng_before, eng_params, group_name=f"{dna_id}.engine")

        # 3) 평가 + 가중치/클립 레일 포화/클래스 붕괴 건강 진단
        final_test, test_logits = _eval_and_logits(model, test_d, modality, test_subs, batch_size=batch_size)
        health_rep = check_activity_and_weight_health(
            model=model,
            logits=test_logits,
            num_classes=num_classes,
            clip_rail_bound=8.0,
            max_single_class_ratio=0.95 if epochs > 2 else 1.0,
            min_pred_entropy_ratio=0.10 if epochs > 2 else 0.0,
        )

    # 4) shuffle(y) 순열 음성 대조군
    def _null_train_eval(shuf_train: Dict[str, torch.Tensor], te_data: Dict[str, torch.Tensor]) -> float:
        set_seed(seed + 777)
        with ShadowSlotContext(base_champion, copy.deepcopy(plugin)) as (null_m, null_p):
            _run_training_epochs(
                model=null_m,
                plugin=null_p,
                train_d=shuf_train,
                modality=modality,
                epochs=max(1, null_epochs),
                batch_size=batch_size,
                seed=seed + 777,
                device=device,
                is_smoke=True,
            )
            if modality == "physics":
                return float(_eval_physics(null_m, te_data, batch_size=batch_size)["accuracy"])
            return float(_eval_ascii_model(null_m, te_data, test_subs, batch_size=batch_size)["accuracy"])

    null_rep = run_permutation_null_control(
        train_and_eval_fn=_null_train_eval,
        train_data=train_d,
        test_data=test_d,
        num_classes=num_classes,
        seed=seed + 1337,
        chance_margin=0.22 if is_smoke else 0.14,
    )

    base_acc = float(final_test["accuracy"])
    sec_per_ep = round(elapsed_train / max(1, epochs), 3)
    forensic_ok = fw_rep.passed and mv_rep.passed and health_rep.passed

    ev = EvidenceRecord(
        run_id=f"step3_t2_{bundle.name}_s{seed}",
        task=bundle.name,
        accuracy=round(base_acc, 4),
        ood_accuracy=round(base_acc, 4),
        swap_retention=0.0,
        peak_vram_mb=peak_mb,
        sec_per_epoch=sec_per_ep,
        extra_params=extra_params,
        code_complexity_lines=int(plugin.code_complexity_lines),
        forensic_passed=forensic_ok,
        shuffle_control_passed=null_rep.passed,
        shuffle_control_acc=float(null_rep.checks["null_test_acc"]),
        notes=f"Step 3 T2 static bake-off ({label})",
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
        "engine_zero_bp": expect_0bp,
        "forensic": {
            "passed": forensic_ok,
            "firewall": fw_rep.to_dict(),
            "engine_movement": mv_rep.to_dict(),
            "health": health_rep.to_dict(),
            "shuffle_null_control": null_rep.to_dict(),
        },
    }
    if modality == "physics":
        res["pos_mae"] = float(final_test["pos_mae"])
    else:
        res["ascii_recon_iou"] = float(final_test["ascii_recon_iou"])
        res["word_to_ascii_iou"] = float(final_test["word_to_ascii_iou"])
        res["test_subtypes"] = final_test["subtypes"]

    if log_fn:
        extra_s = (
            f"posMAE={res['pos_mae']:.3f}"
            if modality == "physics"
            else f"ascIoU={res['ascii_recon_iou']:.3f} w2aIoU={res['word_to_ascii_iou']:.3f}"
        )
        eng_d = mv_rep.checks.get("total_l1_delta", 0.0)
        log_fn(
            f"  [{dna_id:27s}] acc={base_acc:.4f} ({extra_s}) | {sec_per_ep:.2f}s/ep | "
            f"VRAM={peak_mb:.1f}MB | engL1={eng_d:.1f} | 0BP={expect_0bp} | "
            f"forensic={'OK' if forensic_ok else 'FAIL'} | null={null_rep.checks['null_test_acc']:.3f}({'OK' if null_rep.passed else 'FAIL'})"
        )
    return res, ev


def _run_continual_ab_forgetting_arena(
    base_champion: CoordSpaceModel,
    contenders: List[Tuple[str, str, DNAPlugin]],
    bundle: BenchmarkBundle,
    train_d: Dict[str, torch.Tensor],
    test_d: Dict[str, torch.Tensor],
    test_subs: Sequence[str],
    epochs_a: int,
    epochs_b: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    is_smoke: bool = False,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, Dict[str, object]]:
    """무대 3: Task A (클래스 0..3) -> Task B (클래스 4..7) 연속 학습 파국적 망각률 공정 대결!"""
    tr_subs = [getattr(s, "subtype", "all") for s in bundle.train]
    tr_a, _ = _filter_by_classes(train_d, tr_subs, [0, 1, 2, 3])
    tr_b, _ = _filter_by_classes(train_d, tr_subs, [4, 5, 6, 7])
    te_a, te_a_subs = _filter_by_classes(test_d, test_subs, [0, 1, 2, 3])
    te_b, te_b_subs = _filter_by_classes(test_d, test_subs, [4, 5, 6, 7])

    if log_fn:
        log_fn(
            f"\n================ [Step 3 | Continual Learning Task A(0..3) -> Task B(4..7) | "
            f"trA={int(tr_a['labels'].size(0))}, trB={int(tr_b['labels'].size(0))}, {epochs_a}ep->{epochs_b}ep] ================"
        )

    out_map: Dict[str, Dict[str, object]] = {}
    for dna_id, label, plugin in contenders:
        set_seed(seed)
        t0 = time.time()
        with ShadowSlotContext(base_champion, copy.deepcopy(plugin)) as (model, active_plugin):
            # Phase A: Task A (클래스 0..3) 학습
            _run_training_epochs(
                model=model,
                plugin=active_plugin,
                train_d=tr_a,
                modality=bundle.modality,
                epochs=epochs_a,
                batch_size=batch_size,
                seed=seed,
                device=device,
                is_smoke=is_smoke,
            )
            acc_a_before = float(_eval_ascii_model(model, te_a, te_a_subs, batch_size=batch_size)["accuracy"])

            # T2-D 전용: Task A 공고화 완료 시점의 물리 가중치를 탄성 앵커로 기록!
            if isinstance(active_plugin, T2DTwoPhaseSleepPlugin):
                active_plugin.lock_task_anchor(model)

            # Phase B: 오직 Task B (클래스 4..7) 데이터만 연속 주입!
            _run_training_epochs(
                model=model,
                plugin=active_plugin,
                train_d=tr_b,
                modality=bundle.modality,
                epochs=epochs_b,
                batch_size=batch_size,
                seed=seed + 100,
                device=device,
                is_smoke=is_smoke,
            )
            acc_a_after = float(_eval_ascii_model(model, te_a, te_a_subs, batch_size=batch_size)["accuracy"])
            acc_b_after = float(_eval_ascii_model(model, te_b, te_b_subs, batch_size=batch_size)["accuracy"])

        forg = measure_continual_forgetting(acc_a_before, acc_a_after, acc_b_after)
        forg["elapsed_sec"] = round(time.time() - t0, 2)
        forg["dna_id"] = dna_id
        forg["label"] = label
        out_map[dna_id] = forg
        if log_fn:
            log_fn(
                f"  [{dna_id:27s}] A_before={acc_a_before:.3f} -> A_after={acc_a_after:.3f} "
                f"(drop={forg['forgetting_drop']:.3f}, ret={forg['retention_ratio']*100:.1f}%) | "
                f"B_after={acc_b_after:.3f} | H-Mean={forg['stability_plasticity_hmean']:.3f}"
            )
    return out_map


def run_step3_t2_bakeoff(
    n_physics: int = 1000,
    n_ascii: int = 1200,
    epochs_physics: int = 15,
    epochs_ascii: int = 15,
    continual_epochs_a: int = 10,
    continual_epochs_b: int = 8,
    null_epochs: int = 2,
    batch_size: int = 48,
    seed: int = 42,
    only_contenders: Optional[List[str]] = None,
    is_smoke: bool = False,
    device: Optional[torch.device] = None,
    save_dir: Optional[Path] = None,
    log_fn: Optional[Callable[[str], None]] = print,
) -> Dict[str, object]:
    """Step 3 (주제 2: 0-BP 4파전 + 연속 학습 망각 테스트) 종합 실행."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        _w = torch.randn(64, 64, device=device)
        _ = (_w @ _w).sum().item()
        torch.cuda.synchronize(device)

    t_all = time.time()
    reg_path = ensure_seed_registry_file(force=False)
    vault = DNAVaultRegistry.load(reg_path)
    contender_list = build_step3_t2_contenders(only_ids=only_contenders)

    strict_ratchet = D169OccamRatchet(policy="strict", autonomy_stage=1)
    lenient_ratchet = D169OccamRatchet(policy="lenient", autonomy_stage=1)

    results_by_task: Dict[str, Dict[str, object]] = {}

    # 1) 무대 1 (Task C) & 무대 2 (Task S) 정적 대결
    task_specs = (
        ("task_c", "Task C: 3D Physics Simulation", n_physics, epochs_physics),
        ("task_s", "Task S: 24x24 OOD ASCII Ladder (Stages 1-3)", n_ascii, epochs_ascii),
    )

    cached_task_s: Optional[Tuple[CoordSpaceModel, BenchmarkBundle, Dict[str, torch.Tensor], Dict[str, torch.Tensor], List[str]]] = None

    for tname, ttitle, n_samp, n_ep in task_specs:
        if log_fn:
            log_fn(f"\n================ [Step 3 | {ttitle} | N={n_samp}, {n_ep}ep] ================")
        bundle = build_benchmark_v1(tname, n_samples=n_samp, seed=seed)
        train_d = collate_batch(bundle.train, bundle.modality, device)
        val_d = collate_batch(bundle.val, bundle.modality, device)
        test_d = collate_batch(bundle.test, bundle.modality, device)
        val_subs = [getattr(s, "subtype", "all") for s in bundle.val]
        test_subs = [getattr(s, "subtype", "all") for s in bundle.test]

        base_champion = _build_helix_for_task(bundle, device, seed)
        base_param_count = base_champion.count_parameters()
        if tname == "task_s":
            cached_task_s = (base_champion, bundle, train_d, test_d, test_subs)

        contender_results: Dict[str, Dict[str, object]] = {}
        evidence_map: Dict[str, EvidenceRecord] = {}
        for dna_id, label, plugin in contender_list:
            res, ev = _train_static_contender(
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
                null_epochs=null_epochs,
                batch_size=batch_size,
                seed=seed,
                device=device,
                is_smoke=is_smoke,
                log_fn=log_fn,
            )
            contender_results[dna_id] = res
            evidence_map[dna_id] = ev
            if dna_id in vault.cards:
                vault.record_evidence(dna_id, ev)

        # M3 0-BP 기준선 대비 D169 판정
        m3_ev = evidence_map.get("M3_eqprop_0bp_perturb")
        ratchet_vs_m3: Dict[str, Dict[str, object]] = {}
        if m3_ev is not None:
            for dna_id in contender_results:
                if dna_id.startswith("T2-"):
                    s_dec = strict_ratchet.evaluate(m3_ev, evidence_map[dna_id], base_param_count=base_param_count)
                    l_dec = lenient_ratchet.evaluate(m3_ev, evidence_map[dna_id], base_param_count=base_param_count)
                    ratchet_vs_m3[dna_id] = {"strict": s_dec.to_dict(), "lenient": l_dec.to_dict()}
                    if log_fn:
                        log_fn(
                            f"    ↳ [D169 vs M3] {dna_id}: strict={s_dec.recommendation} (dU={s_dec.net_utility_delta:+.4f}) "
                            f"| lenient={l_dec.recommendation} (dOOD={l_dec.ood_acc_delta:+.4f})"
                        )

        results_by_task[tname] = {
            "title": ttitle,
            "modality": bundle.modality,
            "n_samples": n_samp,
            "epochs": n_ep,
            "base_param_count": base_param_count,
            "contenders": contender_results,
            "ratchet_vs_m3": ratchet_vs_m3,
        }

    # 2) 무대 3: Task A(0..3) -> Task B(4..7) 연속 학습 망각 테스트!
    assert cached_task_s is not None
    c_champ, c_bundle, c_tr, c_te, c_te_subs = cached_task_s
    continual_results = _run_continual_ab_forgetting_arena(
        base_champion=c_champ,
        contenders=contender_list,
        bundle=c_bundle,
        train_d=c_tr,
        test_d=c_te,
        test_subs=c_te_subs,
        epochs_a=continual_epochs_a,
        epochs_b=continual_epochs_b,
        batch_size=batch_size,
        seed=seed,
        device=device,
        is_smoke=is_smoke,
        log_fn=log_fn,
    )

    # 연속 학습 망각 지표를 보관소 최신 evidence에 병합 기록
    for dna_id, f_info in continual_results.items():
        if dna_id in vault.cards and vault.cards[dna_id].evidence_log:
            vault.cards[dna_id].evidence_log[-1].forgetting_drop = float(f_info["forgetting_drop"])

    report: Dict[str, object] = {
        "suite": "helix_step3_t2_zero_bp_and_continual_lab",
        "device": str(device),
        "seed": seed,
        "elapsed_total_sec": round(time.time() - t_all, 1),
        "tasks": results_by_task,
        "continual_ab": continual_results,
    }

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "step3_t2_bakeoff_summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        vault.save(save_dir / "vault_registry_step3_snapshot.json")
    return report
