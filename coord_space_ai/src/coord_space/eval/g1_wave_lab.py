"""G1-Wave (4축 네모로직 + 유한 디리클레/푸리에 복소 파동 기억) 실전 GPU 비교 실험실 러너.

Step 3과 100% 동일한 `Task S` (N=1200, 15ep) 및 `Continual Learning Task A(0..3) -> Task B(4..7)`
무대 위에서 다음 6개 후보를 동일 포렌식 규율(`global_bp=0.0`, `shuffle(y)` 순열 음성 대조군,
0% 라벨/스코프 추론 누수) 하에 정면 대결시킨다:
  1. `T1-E_ood_local_deq`         : 현 챔피언 단독 (기준선)
  2. `T2-D_two_phase_sleep_marker`: Step 3 연속학습 우승자 (기준선)
  3. `G1-Wave_pure_0bp`           : 신경망 학습 0% — 순수 복소 파동 공명 1-패스 단독
  4. `T1-E_plus_G1-Wave`          : 주력(`T1-E-DEQ`) + 보조·보정(`G1-Wave` 0-BP 복소 파동)
  5. `T1-E_plus_G1-Wave_Sleep`    : 3중 통합(`T1-E-DEQ` + `G1-Wave` + `T2-D` 수면 응고화)
  6. `T1-E_plus_G1-Wave_NoPhase`  : [함정 2 애블레이션] 위상 버린 3D 높이 지형(|W|) 대조군
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from ..dna_vault import (
    DNAPlugin,
    DNAVaultRegistry,
    EvidenceRecord,
    ShadowSlotContext,
    ensure_seed_registry_file,
)
from ..dna_vault.plugins_g1_wave import G1WaveMemoryPlugin, build_g1_wave_contenders
from ..dna_vault.plugins_t2 import T2DTwoPhaseSleepPlugin
from ..engine.model import CoordSpaceModel
from ..tasks.harness import BenchmarkBundle, build_benchmark_v1
from .ascii_ladder_suite import _eval_ascii_model
from .feedback_learning_lab import _build_helix_for_task, _compute_task_loss
from .forensic_harness import (
    D169OccamRatchet,
    check_activity_and_weight_health,
    measure_continual_forgetting,
    run_permutation_null_control,
    snapshot_params,
    verify_parameter_movement,
    verify_structural_firewall,
)
from .step3_t2_lab import _eval_and_logits, _filter_by_classes, _run_training_epochs
from .trainer import _slice_tensor_dict, collate_batch, set_seed


def _train_g1_static_contender(
    base_champion: CoordSpaceModel,
    dna_id: str,
    label: str,
    plugin: DNAPlugin,
    bundle: BenchmarkBundle,
    train_d: Dict[str, torch.Tensor],
    test_d: Dict[str, torch.Tensor],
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
    is_pure_wave = isinstance(plugin, G1WaveMemoryPlugin) and plugin.pure_wave_only
    eff_epochs = 1 if is_pure_wave else epochs

    with ShadowSlotContext(base_champion, copy.deepcopy(plugin)) as (model, active_plugin):
        extra_params = int(active_plugin.complexity_cost(model)["extra_params"])
        expect_fw = bool(getattr(active_plugin, "expect_firewall", True))
        expect_0bp = bool(getattr(active_plugin, "expect_engine_zero_bp", False))

        # 1) 런타임 구조 방화벽 증명 (global_bp=0.0, 0% Attention)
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
            epochs=eff_epochs,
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

        # 2) 학습 실체 확인 (순수 파동 기억은 파동장 축적 확인, 신경망 결합형은 RuleEngine L1 이동 확인!)
        if is_pure_wave:
            assert isinstance(active_plugin, G1WaveMemoryPlugin)
            total_w = float(active_plugin._class_seen_total.sum()) if active_plugin._class_seen_total is not None else 0.0
            mv_passed = total_w > 0.0
            mv_dict: Dict[str, object] = {
                "passed": mv_passed,
                "checks": {"group": f"{dna_id}.wave_field", "total_wave_writes": total_w},
                "failures": [] if mv_passed else ["파동장 기록 0건"],
            }
            eng_l1_display = total_w
        else:
            mv_rep = verify_parameter_movement(eng_before, eng_params, group_name=f"{dna_id}.engine")
            mv_passed = mv_rep.passed
            mv_dict = mv_rep.to_dict()
            eng_l1_display = float(mv_rep.checks.get("total_l1_delta", 0.0))

        # 3) 평가 + 건강 진단 + (G1-Wave 보유 시) 실제 24x24 홀로그램 뱅크 복원 충실도 계측!
        final_test, test_logits = _eval_and_logits(model, test_d, modality, test_subs, batch_size=batch_size)
        health_rep = check_activity_and_weight_health(
            model=model,
            logits=test_logits,
            num_classes=num_classes,
            clip_rail_bound=8.0,
            max_single_class_ratio=0.95 if (eff_epochs > 2 or is_pure_wave) else 1.0,
            min_pred_entropy_ratio=0.10 if (eff_epochs > 2 or is_pure_wave) else 0.0,
        )
        holo_fidelity = (
            active_plugin.measure_holographic_bank_fidelity()
            if isinstance(active_plugin, G1WaveMemoryPlugin)
            else None
        )

    # 4) shuffle(y) 순열 음성 대조군 (파동 기억 치트/누수 0% 증명!)
    def _null_train_eval(shuf_train: Dict[str, torch.Tensor], te_data: Dict[str, torch.Tensor]) -> float:
        set_seed(seed + 777)
        with ShadowSlotContext(base_champion, copy.deepcopy(plugin)) as (null_m, null_p):
            _run_training_epochs(
                model=null_m,
                plugin=null_p,
                train_d=shuf_train,
                modality=modality,
                epochs=1 if is_pure_wave else max(1, null_epochs),
                batch_size=batch_size,
                seed=seed + 777,
                device=device,
                is_smoke=True,
            )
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
    sec_per_ep = round(elapsed_train / max(1, eff_epochs), 3)
    forensic_ok = fw_rep.passed and mv_passed and health_rep.passed

    ev = EvidenceRecord(
        run_id=f"g1_wave_{bundle.name}_s{seed}",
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
        notes=f"G1-Wave static bake-off ({label})",
    )

    res: Dict[str, object] = {
        "dna_id": dna_id,
        "label": label,
        "epochs": eff_epochs,
        "elapsed_sec": round(elapsed_train, 2),
        "sec_per_epoch": sec_per_ep,
        "peak_gpu_mb": peak_mb,
        "extra_params": extra_params,
        "test_acc": round(base_acc, 4),
        "ascii_recon_iou": float(final_test["ascii_recon_iou"]),
        "word_to_ascii_iou": float(final_test["word_to_ascii_iou"]),
        "test_subtypes": final_test["subtypes"],
        "holographic_bank_fidelity": holo_fidelity,
        "forensic": {
            "passed": forensic_ok,
            "firewall": fw_rep.to_dict(),
            "movement": mv_dict,
            "health": health_rep.to_dict(),
            "shuffle_null_control": null_rep.to_dict(),
        },
    }

    if log_fn:
        holo_s = (
            f" | holoCos={holo_fidelity['mean_cosine']:.3f}(top1={holo_fidelity['top1_id_acc']*100:.0f}%)"
            if holo_fidelity is not None
            else ""
        )
        log_fn(
            f"  [{dna_id:27s}] acc={base_acc:.4f} (ascIoU={res['ascii_recon_iou']:.3f}) | "
            f"{sec_per_ep:.2f}s/ep ({eff_epochs}ep) | VRAM={peak_mb:.1f}MB | mv={eng_l1_display:.1f}{holo_s} | "
            f"forensic={'OK' if forensic_ok else 'FAIL'} | null={null_rep.checks['null_test_acc']:.3f}({'OK' if null_rep.passed else 'FAIL'})"
        )
    return res, ev


def _run_g1_continual_ab_arena(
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
    """Task A(클래스 0..3) -> Task B(클래스 4..7) 연속 학습 파국적 망각 대결 (외부 Task ID 0%!)."""
    tr_subs = [getattr(s, "subtype", "all") for s in bundle.train]
    tr_a, _ = _filter_by_classes(train_d, tr_subs, [0, 1, 2, 3])
    tr_b, _ = _filter_by_classes(train_d, tr_subs, [4, 5, 6, 7])
    te_a, te_a_subs = _filter_by_classes(test_d, test_subs, [0, 1, 2, 3])
    te_b, te_b_subs = _filter_by_classes(test_d, test_subs, [4, 5, 6, 7])

    if log_fn:
        log_fn(
            f"\n================ [G1-Wave | Continual Learning Task A(0..3) -> Task B(4..7) | "
            f"trA={int(tr_a['labels'].size(0))}, trB={int(tr_b['labels'].size(0))}, {epochs_a}ep->{epochs_b}ep] ================"
        )

    out_map: Dict[str, Dict[str, object]] = {}
    for dna_id, label, plugin in contenders:
        set_seed(seed)
        is_pure_wave = isinstance(plugin, G1WaveMemoryPlugin) and plugin.pure_wave_only
        ep_a = 1 if is_pure_wave else epochs_a
        ep_b = 1 if is_pure_wave else epochs_b
        t0 = time.time()
        with ShadowSlotContext(base_champion, copy.deepcopy(plugin)) as (model, active_plugin):
            # Phase A: 오직 Task A (클래스 0..3)만 학습
            _run_training_epochs(
                model=model,
                plugin=active_plugin,
                train_d=tr_a,
                modality=bundle.modality,
                epochs=ep_a,
                batch_size=batch_size,
                seed=seed,
                device=device,
                is_smoke=is_smoke,
            )
            acc_a_before = float(_eval_ascii_model(model, te_a, te_a_subs, batch_size=batch_size)["accuracy"])

            # 수면 지원 플러그인은 Task A 종료 시점 가중치 앵커 저장
            if isinstance(active_plugin, (T2DTwoPhaseSleepPlugin, G1WaveMemoryPlugin)):
                active_plugin.lock_task_anchor(model)

            # Phase B: 오직 Task B (클래스 4..7)만 연속 학습
            _run_training_epochs(
                model=model,
                plugin=active_plugin,
                train_d=tr_b,
                modality=bundle.modality,
                epochs=ep_b,
                batch_size=batch_size,
                seed=seed + 100,
                device=device,
                is_smoke=is_smoke,
            )
            acc_a_after = float(_eval_ascii_model(model, te_a, te_a_subs, batch_size=batch_size)["accuracy"])
            acc_b_after = float(_eval_ascii_model(model, te_b, te_b_subs, batch_size=batch_size)["accuracy"])
            holo_fid = (
                active_plugin.measure_holographic_bank_fidelity()
                if isinstance(active_plugin, G1WaveMemoryPlugin)
                else None
            )

        forg = measure_continual_forgetting(acc_a_before, acc_a_after, acc_b_after)
        forg["elapsed_sec"] = round(time.time() - t0, 2)
        forg["dna_id"] = dna_id
        forg["label"] = label
        if holo_fid is not None:
            forg["holographic_bank_fidelity"] = holo_fid
        out_map[dna_id] = forg
        if log_fn:
            log_fn(
                f"  [{dna_id:27s}] A_before={acc_a_before:.3f} -> A_after={acc_a_after:.3f} "
                f"(drop={forg['forgetting_drop']:.3f}, ret={forg['retention_ratio']*100:.1f}%) | "
                f"B_after={acc_b_after:.3f} | H-Mean={forg['stability_plasticity_hmean']:.3f} | {forg['elapsed_sec']:.1f}s"
            )
    return out_map


def run_g1_wave_bakeoff(
    n_ascii: int = 1200,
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
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        _w = torch.randn(64, 64, device=device)
        _ = (_w @ _w).sum().item()
        torch.cuda.synchronize(device)

    t_all = time.time()
    reg_path = ensure_seed_registry_file(force=False)
    vault = DNAVaultRegistry.load(reg_path)
    contender_list = build_g1_wave_contenders(only_ids=only_contenders)

    strict_ratchet = D169OccamRatchet(policy="strict", autonomy_stage=1)
    lenient_ratchet = D169OccamRatchet(policy="lenient", autonomy_stage=1)

    if log_fn:
        log_fn(f"\n================ [G1-Wave | Task S Static OOD | N={n_ascii}, {epochs_ascii}ep] ================")

    bundle = build_benchmark_v1("task_s", n_samples=n_ascii, seed=seed)
    train_d = collate_batch(bundle.train, bundle.modality, device)
    test_d = collate_batch(bundle.test, bundle.modality, device)
    test_subs = [getattr(s, "subtype", "all") for s in bundle.test]

    base_champion = _build_helix_for_task(bundle, device, seed)
    base_param_count = base_champion.count_parameters()

    static_results: Dict[str, Dict[str, object]] = {}
    evidence_map: Dict[str, EvidenceRecord] = {}
    for dna_id, label, plugin in contender_list:
        res, ev = _train_g1_static_contender(
            base_champion=base_champion,
            dna_id=dna_id,
            label=label,
            plugin=plugin,
            bundle=bundle,
            train_d=train_d,
            test_d=test_d,
            test_subs=test_subs,
            epochs=epochs_ascii,
            null_epochs=null_epochs,
            batch_size=batch_size,
            seed=seed,
            device=device,
            is_smoke=is_smoke,
            log_fn=log_fn,
        )
        static_results[dna_id] = res
        evidence_map[dna_id] = ev

    # D169 라쳇 vs 현 챔피언 T1-E-DEQ
    ratchet_vs_champ: Dict[str, Dict[str, object]] = {}
    champ_ev = evidence_map.get("T1-E_ood_local_deq")
    if champ_ev is not None:
        for dna_id, cand_ev in evidence_map.items():
            if dna_id == "T1-E_ood_local_deq":
                continue
            r_s = strict_ratchet.evaluate(champ_ev, cand_ev, base_param_count=base_param_count)
            r_l = lenient_ratchet.evaluate(champ_ev, cand_ev, base_param_count=base_param_count)
            ratchet_vs_champ[dna_id] = {"strict": r_s.to_dict(), "lenient": r_l.to_dict()}
            if log_fn:
                log_fn(
                    f"    ↳ [D169 vs T1-E] {dna_id}: strict={r_s.recommendation} (dU={r_s.net_utility_delta:+.4f}) "
                    f"| lenient={r_l.recommendation} (dOOD={r_l.ood_acc_delta:+.4f})"
                )

    continual_ab = _run_g1_continual_ab_arena(
        base_champion=base_champion,
        contenders=contender_list,
        bundle=bundle,
        train_d=train_d,
        test_d=test_d,
        test_subs=test_subs,
        epochs_a=continual_epochs_a,
        epochs_b=continual_epochs_b,
        batch_size=batch_size,
        seed=seed,
        device=device,
        is_smoke=is_smoke,
        log_fn=log_fn,
    )

    # Vault의 G1_wave_dirichlet_memory 카드에 핵심 결합 증거 기록 (1단계 권한: 자동 승격 금지!)
    if "G1_wave_dirichlet_memory" in vault.cards:
        best_wave_id = (
            "T1-E_plus_G1-Wave_Sleep"
            if "T1-E_plus_G1-Wave_Sleep" in evidence_map
            else ("T1-E_plus_G1-Wave" if "T1-E_plus_G1-Wave" in evidence_map else None)
        )
        if best_wave_id is not None:
            ev_g1 = copy.deepcopy(evidence_map[best_wave_id])
            if best_wave_id in continual_ab:
                ev_g1.forgetting_drop = float(continual_ab[best_wave_id]["forgetting_drop"])
                ev_g1.notes = (
                    f"G1-Wave 실전 ({best_wave_id}): TaskS={ev_g1.ood_accuracy:.4f}, "
                    f"Continual A_after={continual_ab[best_wave_id]['task_a_after']:.3f}, "
                    f"B_after={continual_ab[best_wave_id]['task_b_after']:.3f}, "
                    f"H-Mean={continual_ab[best_wave_id]['stability_plasticity_hmean']:.3f}"
                )
            vault.record_evidence("G1_wave_dirichlet_memory", ev_g1)

    report: Dict[str, object] = {
        "suite": "helix_g1_wave_dirichlet_memory_lab",
        "device": str(device),
        "seed": seed,
        "elapsed_total_sec": round(time.time() - t_all, 1),
        "task_s": {
            "n_samples": n_ascii,
            "epochs": epochs_ascii,
            "base_param_count": base_param_count,
            "contenders": static_results,
            "ratchet_vs_champ": ratchet_vs_champ,
        },
        "continual_ab": continual_ab,
    }

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "g1_wave_gpu_summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        vault.save(save_dir / "vault_registry_g1_wave_snapshot.json")

    return report
