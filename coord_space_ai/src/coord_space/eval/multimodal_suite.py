"""Helix v6.0-Unified (Phase 5): 체화 멀티모달(3면도 시각 + 한국어 + 143b 해마) · 분자 상전이 · 다중 스케일 유효장 평가 스위트.

어텐션 0% 순수 파동장·응집물질 본체(`Helix v6.0-Unified`)를 동급 이상 파라미터
`SmallMultimodalTransformer` 및 셔플 대조군과 1:1 공정 대조하며 아래 5개 축을 실증한다:
  1. Task M 미학습 신조어 교차모달 종합 + 4종 하위유형 (시각기억 바인딩 / 화합물 상전이 결합 / D22 범위격리 / D188 취소·갱신)
  2. NH 166 8대 장기 제거 탐침 (시각 / 언어 / 분자 상전이 / 다중 스케일 유효장 응집 / 파동장 / 143b 해마 / D22 / D188)
  3. D17 상면(XZ) 완전 차단 3면도 복원 & 미래 도트 생성 + 잡음 내성(0.0 -> 0.3 -> 0.6)
  4. 0-역전파 온라인 멀티모달 장거리 스트림 (143b 해마 기억고, 36턴 -> 24슬롯 압박)
  5. 응집물질·분자 상전이(결정 질서도 · 유체 비율 · 경도 · 화합물 비율) 및 층위 1->2 유효장 진공 응집 텔레메트리
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..baselines.neural import SmallMultimodalTransformer
from ..engine.hippocampus import HippocampalMemoryBank
from ..engine.model import CoordSpaceModel
from ..jamo import encode_tokens_to_jamo_ids
from ..tasks.harness import MAX_SYLLABLES_PER_WORD, BenchmarkBundle, Vocab, build_benchmark_v1, make_shuffle_control
from ..tasks.multimodal_memory import generate_multimodal_stream_trials
from .grokking_probe import SelfAwareGrokkingController, measure_geometric_grokking_state
from .trainer import _extract_unique_train_jamo, _slice_tensor_dict, collate_batch, set_seed


def _binary_iou(pred: torch.Tensor, target: torch.Tensor, thresh: float = 0.35) -> float:
    """3면도 도트 복원·미래 예측 이진 IoU 계측 (Task V와 100% 동일 규격)."""
    p = (pred >= thresh).float()
    t = (target >= thresh).float()
    inter = (p * t).sum().item()
    union = ((p + t) > 0.5).float().sum().item()
    if union < 1e-6:
        return 1.0
    return float(inter / union)


def _sparse_dot_view_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """희소 3면도 도트(물체 픽셀 ~4%)용 양성 가중 BCE + Soft Dice 손실 (Helix/TF 100% 공용!)."""
    p = pred.clamp(1e-5, 1.0 - 1e-5)
    t = target.clamp(0.0, 1.0)
    bce_map = F.binary_cross_entropy(p, t, reduction="none")
    w_pos = 1.0 + 4.0 * t
    w_bce = (bce_map * w_pos).mean()
    inter = (p * t).sum()
    dice = 1.0 - (2.0 * inter + 1e-4) / (p.sum() + t.sum() + 1e-4)
    return 0.65 * w_bce + 0.35 * dice


def _compute_mm_loss(
    out: Dict[str, object],
    batch: Dict[str, torch.Tensor],
    sparsity_mult: float = 1.0,
) -> torch.Tensor:
    loss = F.cross_entropy(out["logits"], batch["labels"])  # type: ignore[arg-type]
    # v6.0.1 공정 시각 각성: Helix와 Multimodal-TF 모두 동일하게 시각 턴 원형 물리 정렬!
    if "support_vis_logits" in out and "support_vis_labels" in batch:
        v_logits = out["support_vis_logits"]  # type: ignore[assignment]
        v_lbl = batch["support_vis_labels"].reshape(-1)
        v_mask = v_lbl >= 0
        if bool(v_mask.any().item()):
            n_cls = int(v_logits.size(-1))  # type: ignore[union-attr]
            loss = loss + 0.55 * F.cross_entropy(v_logits.reshape(-1, n_cls)[v_mask], v_lbl[v_mask])  # type: ignore[union-attr]
    if "recon_init_views" in out and "init_target" in batch:
        loss = loss + 0.45 * _sparse_dot_view_loss(out["recon_init_views"], batch["init_target"])  # type: ignore[arg-type]
    if "pred_future_views" in out and "future_views" in batch:
        loss = loss + 0.55 * _sparse_dot_view_loss(out["pred_future_views"], batch["future_views"])  # type: ignore[arg-type]
    if "vq_loss" in out:
        loss = loss + 0.15 * out["vq_loss"]  # type: ignore[operator]
    if "mem_sparsity_loss" in out:
        # v6.0.2: 7턴(잡담 2턴) + 2.0x 대사·란다우어 균형 -> 잡담/취소 턴 p_write 자연 분화!
        loss = loss + (2.0 * sparsity_mult) * out["mem_sparsity_loss"]  # type: ignore[operator]
    if "aux_loss" in out:
        loss = loss + 0.05 * out["aux_loss"]  # type: ignore[operator]
    return loss


@torch.no_grad()
def _eval_multimodal(
    model: nn.Module,
    data: Dict[str, torch.Tensor],
    subtypes: Sequence[str],
    batch_size: int = 48,
    noise_std: float = 0.0,
    ablate: Optional[str] = None,
) -> Dict[str, object]:
    model.eval()
    n = int(data["labels"].size(0))
    correct = 0
    ce_sum = 0.0
    sub_ok: Dict[str, int] = {}
    sub_n: Dict[str, int] = {}
    init_ious: List[float] = []
    fut_ious: List[float] = []
    telem_sums: Dict[str, float] = {}
    telem_cnt = 0

    for st in range(0, n, batch_size):
        ed = min(n, st + batch_size)
        b = {k: v[st:ed] for k, v in data.items()}
        out = model(b, noise_std=noise_std, ablate=ablate)
        logits = out["logits"]  # type: ignore[assignment]
        lbls = b["labels"]
        ce_sum += float(F.cross_entropy(logits, lbls, reduction="sum").item())  # type: ignore[arg-type]
        preds = logits.argmax(dim=-1)  # type: ignore[union-attr]
        for i in range(ed - st):
            ok = int(preds[i].item() == lbls[i].item())
            correct += ok
            s_name = str(subtypes[st + i])
            sub_ok[s_name] = sub_ok.get(s_name, 0) + ok
            sub_n[s_name] = sub_n.get(s_name, 0) + 1
        if "recon_init_views" in out and "init_target" in b:
            init_ious.append(_binary_iou(out["recon_init_views"], b["init_target"]))  # type: ignore[arg-type]
        if "pred_future_views" in out and "future_views" in b:
            fut_ious.append(_binary_iou(out["pred_future_views"], b["future_views"]))  # type: ignore[arg-type]
        for tk in (
            "mol_crystal_order",
            "mol_fluid_ratio",
            "mol_hardness_mean",
            "mol_compound_ratio",
            "condense_vacuum",
            "macro_vacuum",
            "wave_vacuum_ratio",
        ):
            if tk in out:
                val = out[tk]
                telem_sums[tk] = telem_sums.get(tk, 0.0) + float(val.item() if isinstance(val, torch.Tensor) else val)
        telem_cnt += 1

    res: Dict[str, object] = {
        "accuracy": round(correct / max(1, n), 4),
        "val_loss": round(ce_sum / max(1, n), 4),
        "subtypes": {k: round(sub_ok[k] / max(1, sub_n[k]), 4) for k in sorted(sub_n)},
        "init_iou": round(sum(init_ious) / max(1, len(init_ious)), 4) if init_ious else 0.0,
        "future_iou": round(sum(fut_ious) / max(1, len(fut_ious)), 4) if fut_ious else 0.0,
    }
    if telem_sums:
        res["telemetry"] = {k: round(v / max(1, telem_cnt), 4) for k, v in telem_sums.items()}
    return res


@torch.no_grad()
def _eval_d17_occluded_xz(
    model: nn.Module,
    data: Dict[str, torch.Tensor],
    batch_size: int = 48,
) -> Dict[str, float]:
    """D17 상면(XZ) 완전 차단 복원 시험: 입력의 상면(plane 2)을 전부 0.0으로 지우고 가려진 XZ면 복원 IoU 계측!"""
    model.eval()
    n = int(data["labels"].size(0))
    init_all: List[float] = []
    fut_all: List[float] = []
    init_xz: List[float] = []
    fut_xz: List[float] = []

    for st in range(0, n, batch_size):
        ed = min(n, st + batch_size)
        b = {k: v[st:ed].clone() for k, v in data.items()}
        # 상면(plane index 2 = XZ) 100% 마스킹!
        b["init_views"][:, 2] = 0.0
        b["support_views"][:, :, 2] = 0.0
        if isinstance(model, CoordSpaceModel) and model.view_decoder is not None:
            rec = model.forward_vision_reconstruction(b["init_views"])
            ri, pf = rec["recon_init_views"], rec["pred_future_views"]
        else:
            out = model(b)
            ri = out.get("recon_init_views")
            pf = out.get("pred_future_views")
        if ri is not None and pf is not None:
            init_all.append(_binary_iou(ri, b["init_target"]))
            fut_all.append(_binary_iou(pf, b["future_views"]))
            init_xz.append(_binary_iou(ri[:, 2:3], b["init_target"][:, 2:3]))
            fut_xz.append(_binary_iou(pf[:, 2:3], b["future_views"][:, 2:3]))

    return {
        "occ_all_init_iou": round(sum(init_all) / max(1, len(init_all)), 4),
        "occ_all_future_iou": round(sum(fut_all) / max(1, len(fut_all)), 4),
        "occ_xz_only_init_iou": round(sum(init_xz) / max(1, len(init_xz)), 4),
        "occ_xz_only_future_iou": round(sum(fut_xz) / max(1, len(fut_xz)), 4),
    }


@torch.no_grad()
def _eval_online_multimodal_stream(
    model: CoordSpaceModel,
    vocab: Vocab,
    device: torch.device,
    n_trials: int = 30,
    bank_capacity: int = 18,
    n_noise_turns: int = 20,
    seed: int = 202660,
) -> Dict[str, object]:
    """0-역전파 온라인 멀티모달 장거리 스트림(36턴 시각+언어+취소+잡담20 -> 18슬롯 143b 해마 압박!)."""
    model.eval()
    trials = generate_multimodal_stream_trials(n_trials=n_trials, n_noise_turns=n_noise_turns, seed=seed)
    tot_ok = 0
    tot_q = 0
    cat_ok: Dict[str, int] = {"vision_binding": 0, "scope_visual": 0, "multimodal_update": 0}
    cat_n: Dict[str, int] = {"vision_binding": 0, "scope_visual": 0, "multimodal_update": 0}
    nrej_sum = 0.0
    pw_role_acc: Dict[str, float] = {}
    ps_role_acc: Dict[str, float] = {}
    role_trials: Dict[str, int] = {}
    bpe = 143

    for tr in trials:
        bank = HippocampalMemoryBank(capacity=bank_capacity)
        bpe = bank.bits_per_episode()
        for ev in tr["stream"]:  # type: ignore[index]
            toks = list(ev["tokens"])
            tb = {
                "token_ids": torch.tensor([vocab.encode(toks)], dtype=torch.long, device=device),
                "jamo_ids": torch.tensor(
                    [encode_tokens_to_jamo_ids(toks, max_syllables=MAX_SYLLABLES_PER_WORD)],
                    dtype=torch.long,
                    device=device,
                ),
            }
            has_v = bool(ev.get("has_vision", False))
            v_t = torch.tensor([ev["views"]], dtype=torch.float32, device=device) if has_v else None
            model.write_multimodal_turn(
                bank=bank,
                turn_batch=tb,
                views=v_t,
                has_vision=has_v,
                is_noise_gt=bool(ev.get("is_noise", False)),
                entity_gt=str(ev.get("entity", "")),
                role_gt=str(ev.get("role", "")),
            )
        bs = bank.stats()
        nrej_sum += float(bs.get("noise_rejection_rate", 0.0))
        rm_pw = bs.get("role_mean_pw", {})
        rm_ps = bs.get("role_mean_ps", {})
        if isinstance(rm_pw, dict):
            for rk, rv in rm_pw.items():
                pw_role_acc[rk] = pw_role_acc.get(rk, 0.0) + float(rv)
                role_trials[rk] = role_trials.get(rk, 0) + 1
        if isinstance(rm_ps, dict):
            for rk, rv in rm_ps.items():
                ps_role_acc[rk] = ps_role_acc.get(rk, 0.0) + float(rv)

        for q in tr["queries"]:  # type: ignore[index]
            qtoks = list(q["tokens"])
            qb = {
                "token_ids": torch.tensor([vocab.encode(qtoks)], dtype=torch.long, device=device),
                "jamo_ids": torch.tensor(
                    [encode_tokens_to_jamo_ids(qtoks, max_syllables=MAX_SYLLABLES_PER_WORD)],
                    dtype=torch.long,
                    device=device,
                ),
            }
            pred = int(model.query_memory_turn(bank, qb)["pred"])
            ok = int(pred == int(q["label"]))
            cat = str(q["category"])
            cat_ok[cat] = cat_ok.get(cat, 0) + ok
            cat_n[cat] = cat_n.get(cat, 0) + 1
            tot_ok += ok
            tot_q += 1

    return {
        "n_trials": n_trials,
        "total_queries": tot_q,
        "bank_capacity": bank_capacity,
        "bits_per_episode": bpe,
        "overall_acc": round(tot_ok / max(1, tot_q), 4),
        "vision_binding_acc": round(cat_ok["vision_binding"] / max(1, cat_n["vision_binding"]), 4),
        "scope_visual_acc": round(cat_ok["scope_visual"] / max(1, cat_n["scope_visual"]), 4),
        "multimodal_update_acc": round(cat_ok["multimodal_update"] / max(1, cat_n["multimodal_update"]), 4),
        "noise_rejection_rate": round(nrej_sum / max(1, len(trials)), 4),
        "role_mean_pw": {k: round(pw_role_acc[k] / max(1, role_trials[k]), 3) for k in sorted(role_trials)},
        "role_mean_ps": {k: round(ps_role_acc.get(k, 0.0) / max(1, role_trials[k]), 3) for k in sorted(role_trials)},
    }


def _train_multimodal_model(
    model: nn.Module,
    bundle: BenchmarkBundle,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int,
    tag: str,
    run_stage_m0: bool = False,
    use_self_aware_grokking: bool = False,
    base_wd: float = 5e-3,
) -> Tuple[nn.Module, Dict[str, object]]:
    set_seed(seed)
    model = model.to(device)
    t0 = time.time()

    if run_stage_m0 and isinstance(model, CoordSpaceModel):
        uniq = _extract_unique_train_jamo(bundle)
        m0_info = model.run_stage_m0(
            device=device,
            unique_jamo_ids=uniq,
            steps_a=250,
            steps_b=220,
            freeze_quarks=True,
            freeze_composer=True,
        )
        print(f"  [{tag}] Stage M0a/M0b 완료: {m0_info}")

    train_t = collate_batch(bundle.train, "multimodal", device)
    val_t = collate_batch(bundle.val, "multimodal", device)
    test_t = collate_batch(bundle.test, "multimodal", device)
    val_subs = [str(s.subtype) for s in bundle.val]
    test_subs = [str(s.subtype) for s in bundle.test]

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable)
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=base_wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    ctrl = SelfAwareGrokkingController(base_wd=base_wd, min_dwell=2) if use_self_aware_grokking else None

    n_train = int(train_t["labels"].size(0))
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    vq_warm = 2 if (isinstance(model, CoordSpaceModel) and epochs >= 6) else 0
    ckpt_min_ep = max(vq_warm + 1, epochs // 3)
    best_val = -1.0
    best_score = -1e9
    best_state = None
    last_safe_state = None
    n_ratchet_rollbacks = 0
    curve: List[Dict[str, object]] = []
    chance = 1.0 / float(max(1, len(bundle.classes)))

    # 300에폭 초장기 그로킹 대조(TF) 시 평가 속도 최적화: 80에폭 초과는 5에폭 간격 + 초기 주요 에폭 기록!
    eval_stride = 5 if epochs > 80 else 1
    log_stride = 30 if epochs > 100 else (8 if epochs >= 40 else 4)

    for ep in range(1, epochs + 1):
        if isinstance(model, CoordSpaceModel):
            model.set_hippo_vq_active(ep > vq_warm)

        act = ctrl.current_action() if ctrl is not None else None
        base_lr_now = sched.get_last_lr()[0]
        if act is not None:
            for pg in opt.param_groups:
                pg["lr"] = base_lr_now * act.lr_mult
                pg["weight_decay"] = act.weight_decay
            tr_noise = act.train_noise_std
            sp_mult = act.sparsity_mult
            if act.protect_ratchet:
                last_safe_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            tr_noise = 0.0
            sp_mult = 1.0

        model.train()
        perm = torch.randperm(n_train, generator=gen, device=device)
        loss_sum = 0.0
        tr_ok = 0
        nb = 0
        for st in range(0, n_train, batch_size):
            idx = perm[st : st + batch_size]
            b = _slice_tensor_dict(train_t, idx)
            opt.zero_grad(set_to_none=True)
            out = model(b, noise_std=tr_noise)
            loss = _compute_mm_loss(out, b, sparsity_mult=sp_mult)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            loss_sum += float(loss.detach().item())
            tr_ok += int((out["logits"].detach().argmax(dim=-1) == b["labels"]).sum().item())  # type: ignore[union-attr]
            nb += 1
        # 스케줄러는 기본 학습률 곡선 기준으로 전진
        if act is not None:
            for pg in opt.param_groups:
                pg["lr"] = base_lr_now
        sched.step()

        do_eval = (
            (eval_stride == 1)
            or (ep in (1, 2, 4, 8, 12, 16, 24, 32, 48))
            or (ep % eval_stride == 0)
            or (ep == epochs)
        )
        if not do_eval:
            continue

        tr_acc = round(tr_ok / max(1, n_train), 4)
        va = _eval_multimodal(model, val_t, val_subs, batch_size=batch_size)
        te = _eval_multimodal(model, test_t, test_subs, batch_size=batch_size)
        va_acc = float(va["accuracy"])
        va_loss = float(va["val_loss"])
        te_acc = float(te["accuracy"])

        # D169 PROTECT 모드 분리 검증 래칫: 그로킹 완료 후 검증이 4%p 이상 무너지면 안전 가중치 복원!
        rolled_back = False
        if act is not None and act.protect_ratchet and last_safe_state is not None and best_val > 0.0:
            if va_acc < best_val - 0.04:
                model.load_state_dict({k: v.to(device) for k, v in last_safe_state.items()}, strict=False)
                va = _eval_multimodal(model, val_t, val_subs, batch_size=batch_size)
                te = _eval_multimodal(model, test_t, test_subs, batch_size=batch_size)
                va_acc = float(va["accuracy"])
                va_loss = float(va["val_loss"])
                te_acc = float(te["accuracy"])
                n_ratchet_rollbacks += 1
                rolled_back = True

        cryst_q = float((te.get("telemetry") or {}).get("mol_crystal_order", 0.0))  # type: ignore[union-attr]
        g_probe = measure_geometric_grokking_state(
            model=model,
            train_acc=tr_acc,
            val_acc=va_acc,
            crystal_order=cryst_q,
            chance=chance,
        )
        next_act = ctrl.step(epoch=ep, train_acc=tr_acc, val_acc=va_acc, g_probe=g_probe) if ctrl is not None else None

        # 워밍업 이후 구간에서 val_acc - 0.03*val_loss 기준 최적 체크포인트 선정!
        ckpt_score = va_acc - 0.03 * va_loss
        if ep >= ckpt_min_ep and ckpt_score >= best_score:
            best_score = ckpt_score
            best_val = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif best_state is None and ep > vq_warm:
            best_val = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        row: Dict[str, object] = {
            "epoch": float(ep),
            "train_loss": round(loss_sum / max(1, nb), 4),
            "train_acc": tr_acc,
            "val_acc": va_acc,
            "val_loss": va_loss,
            "test_acc": te_acc,
            **g_probe,
        }
        if next_act is not None:
            row["ctrl_mode"] = next_act.mode
            row["ctrl_wd"] = next_act.weight_decay
            row["ctrl_rolled_back"] = rolled_back
        curve.append(row)

        if ep == 1 or ep % log_stride == 0 or ep == epochs:
            m_tag = f" | mode={next_act.mode}" if next_act is not None else ""
            print(
                f"  [{tag:<22s} ep {ep:03d}/{epochs}] "
                f"loss={loss_sum / max(1, nb):.3f} | tr={tr_acc:.3f} | val={va_acc:.3f} | test={te_acc:.3f} | "
                f"initIoU={te['init_iou']:.3f} | futIoU={te['future_iou']:.3f} | "
                f"phase={g_probe['grokking_phase']}{m_tag} (Q={cryst_q:.2f}, rank={g_probe['weight_eff_rank_ratio']:.2f}) | "
                f"t={time.time()-t0:.0f}s"
            )

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=False)
    if isinstance(model, CoordSpaceModel):
        model.set_hippo_vq_active(True)

    final_te = _eval_multimodal(model, test_t, test_subs, batch_size=batch_size)
    final_va = _eval_multimodal(model, val_t, val_subs, batch_size=batch_size)
    final_tr_acc = float(curve[-1]["train_acc"]) if curve else 0.0
    final_q = float((final_te.get("telemetry") or {}).get("mol_crystal_order", 0.0))  # type: ignore[union-attr]
    final_grok = measure_geometric_grokking_state(
        model=model,
        train_acc=final_tr_acc,
        val_acc=float(final_va["accuracy"]),
        crystal_order=final_q,
        chance=chance,
    )
    peak_test_acc = max((float(c["test_acc"]) for c in curve), default=float(final_te["accuracy"]))
    noise_03 = _eval_multimodal(model, test_t, test_subs, batch_size=batch_size, noise_std=0.3)["accuracy"]
    noise_06 = _eval_multimodal(model, test_t, test_subs, batch_size=batch_size, noise_std=0.6)["accuracy"]
    d17 = _eval_d17_occluded_xz(model, test_t, batch_size=batch_size)

    res_out: Dict[str, object] = {
        "params": n_params,
        "epochs": epochs,
        "best_val_acc": round(best_val, 4),
        "test_acc": final_te["accuracy"],
        "peak_test_acc": round(peak_test_acc, 4),
        "test_subtypes": final_te["subtypes"],
        "init_iou": final_te["init_iou"],
        "future_iou": final_te["future_iou"],
        "d17_occluded_xz": d17,
        "noise_resilience": {
            "0.0": final_te["accuracy"],
            "0.3": noise_03,
            "0.6": noise_06,
        },
        "telemetry": final_te.get("telemetry", {}),
        "grokking_final": final_grok,
        "curve": curve,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    if ctrl is not None:
        c_sum = ctrl.summary()
        c_sum["n_ratchet_rollbacks"] = n_ratchet_rollbacks
        res_out["self_aware_ctrl"] = c_sum
    return model, res_out


def run_phase5_multimodal_suite(
    n_samples: int = 1400,
    epochs: int = 48,
    tf_epochs: int = 300,
    batch_size: int = 64,
    seed: int = 42,
    steps: int = 2,
    feedback_rounds: int = 2,
    n_stream_trials: int = 30,
    run_grokking_feedback_study: bool = True,
    grokking_study_samples: int = 420,
    grokking_study_epochs: int = 48,
    fast_cpu_mode: bool = False,
    save_json: Optional[Path] = None,
) -> Dict[str, object]:
    """Helix v6.0.2-SelfAwareGrokking (Phase 5-A 졸업판):
      Part A: 0% Attn Helix (SelfAwareGrokking ON) vs 동급 이상 TF (300에폭 초장기 공정 대조!) + 30tr(300q) 0-역전파 스트림
      Part B: 저데이터 암기 함정 체제(N=420)에서 SelfAwareGrokking ON vs Blind-Fixed OFF vs TF 300ep 3파전 실증!
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_all = time.time()
    eff_tf_epochs = min(tf_epochs, 60) if fast_cpu_mode else tf_epochs
    eff_g_epochs = min(grokking_study_epochs, 20) if fast_cpu_mode else grokking_study_epochs

    bundle = build_benchmark_v1("task_m", n_samples=n_samples, seed=seed)
    bundle_shuf = make_shuffle_control(bundle, seed=seed + 999)
    assert bundle.vocab is not None

    def _make_helix_v6(ref_bundle: BenchmarkBundle = bundle) -> CoordSpaceModel:
        assert ref_bundle.vocab is not None
        return CoordSpaceModel(
            modality="multimodal",
            num_classes=len(ref_bundle.classes),
            vocab_size=len(ref_bundle.vocab),
            num_obj_types=1,
            max_len=max(ref_bundle.max_len + 2, 32),
            d_h=64,
            firing_mode="multilevel_25",
            steps=steps,
            feedback_rounds=feedback_rounds,
            enabled_laws=("em", "gravity", "signal", "wave_field", "molecular_phase"),
            use_physics_space=True,
            use_embedding_space=False,
            use_workspace_broadcast=False,
            use_decomp_reassembly=False,
            use_triplane=True,
            use_seq_rule=True,
            integrator_mode="slot_matching",
            use_sinkhorn_slots=True,
            use_context_shield=True,
            use_codebook=True,
            use_hippocampus=True,
            use_codec_ca1=True,
            use_multiscale_field=True,
            topographic_init=True,
            n_registers=3,
            fusion_mode="utility_poe",
            use_jamo_quarks=True,
        )

    def _make_mm_transformer(ref_bundle: BenchmarkBundle = bundle) -> SmallMultimodalTransformer:
        assert ref_bundle.vocab is not None
        # 공정 대조: Helix v6.0.2(~366k)보다 동급 이상 체급(d_model=100, 3-layer ~381k)!
        return SmallMultimodalTransformer(
            num_classes=len(ref_bundle.classes),
            vocab_size=len(ref_bundle.vocab),
            d_model=100,
            nhead=4,
            num_layers=3,
            dim_feedforward=288,
            max_turns=10,
            max_toks=16,
        )

    out: Dict[str, object] = {
        "model_name": "Helix",
        "version": "v6.0.2-self-aware-grokking",
        "phase": "Phase 5-A Final (Self-Aware Grokking + 300ep TF Fair Audit + 300q Online 143b Multimodal Stream)",
        "seed": seed,
        "n_samples": n_samples,
        "epochs": epochs,
        "tf_epochs": eff_tf_epochs,
        "fast_cpu_mode": fast_cpu_mode,
        "classes": bundle.classes,
    }

    def _save() -> None:
        if save_json is not None:
            p = Path(save_json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"================ [1/5] Helix v6.0.2 학습 (어텐션 0% · SelfAwareGrokking ON · {epochs}ep · N={n_samples}) ================"
    )
    helix_m, helix_res = _train_multimodal_model(
        model=_make_helix_v6(bundle),
        bundle=bundle,
        epochs=epochs,
        batch_size=batch_size,
        lr=2.4e-3,
        device=device,
        seed=seed,
        tag="Helix-v6.0.2 (0%Attn)",
        run_stage_m0=True,
        use_self_aware_grokking=True,
    )
    assert isinstance(helix_m, CoordSpaceModel)
    attention_free = not helix_m.has_attention_substrate()
    out["attention_free"] = attention_free
    out["helix_v6"] = helix_res

    # NH 166 8대 장기 제거 탐침 & 30tr/300q 온라인 스트림
    print(f"\n================ [2/5] NH 166 8대 장기 탐침 & 0-역전파 온라인 멀티모달 스트림 ({n_stream_trials}tr/{n_stream_trials*10}q) ================")
    test_t = collate_batch(bundle.test, "multimodal", device)
    test_subs = [str(s.subtype) for s in bundle.test]
    base_acc = float(helix_res["test_acc"])
    ablation_keys = [
        "no_vision_stream",
        "no_text_stream",
        "no_molecular_phase",
        "no_multiscale_condense",
        "no_wave_field",
        "no_hippocampus",
        "no_scope_tag",
        "no_cancel_reconsol",
    ]
    nh166: Dict[str, Dict[str, float]] = {}
    for ab in ablation_keys:
        ab_acc = float(_eval_multimodal(helix_m, test_t, test_subs, batch_size=batch_size, ablate=ab)["accuracy"])
        nh166[ab] = {
            "acc_without": ab_acc,
            "contribution_delta": round(base_acc - ab_acc, 4),
        }
        print(f"  [NH 166] {ab:<24s}: acc={ab_acc:.4f} (기여도 Δ={base_acc - ab_acc:+.4f})")
    out["nh166_ablations"] = nh166

    online_mm = _eval_online_multimodal_stream(
        model=helix_m,
        vocab=bundle.vocab,
        device=device,
        n_trials=n_stream_trials,
        bank_capacity=18,
        n_noise_turns=20,
        seed=seed + 202600,
    )
    print(
        f"  [0-역전파 멀티모달 스트림 ({online_mm['n_trials']}tr/{online_mm['total_queries']}q, {online_mm['bits_per_episode']}b, 18슬롯 압박)] "
        f"overall={online_mm['overall_acc']:.4f} | visBind={online_mm['vision_binding_acc']:.3f} | "
        f"scopeVis={online_mm['scope_visual_acc']:.3f} | mmUpd={online_mm['multimodal_update_acc']:.3f} | "
        f"noiseRej={online_mm['noise_rejection_rate']:.3f} | role_pw={online_mm.get('role_mean_pw')} | role_ps={online_mm.get('role_mean_ps')}"
    )
    out["online_multimodal_stream"] = online_mm
    _save()

    print(
        f"\n================ [3/5] 동급 이상 SmallMultimodalTransformer 초장기 그로킹 공정 대조 ({eff_tf_epochs}ep!) ================"
    )
    tf_m, tf_res = _train_multimodal_model(
        model=_make_mm_transformer(bundle),
        bundle=bundle,
        epochs=eff_tf_epochs,
        batch_size=batch_size,
        lr=2.0e-3,
        device=device,
        seed=seed,
        tag=f"Multimodal-TF({eff_tf_epochs}ep)",
        run_stage_m0=False,
        use_self_aware_grokking=False,
    )
    tf_no_vis = float(_eval_multimodal(tf_m, test_t, test_subs, batch_size=batch_size, ablate="no_vision_stream")["accuracy"])
    tf_no_txt = float(_eval_multimodal(tf_m, test_t, test_subs, batch_size=batch_size, ablate="no_text_stream")["accuracy"])
    tf_res["modality_ablations"] = {"no_vision_acc": tf_no_vis, "no_text_acc": tf_no_txt}
    out["multimodal_transformer"] = tf_res
    _save()

    print("\n================ [4/5] 셔플 라벨 대조군 (누수·지름길 0% 감사) ================")
    _, shuf_res = _train_multimodal_model(
        model=_make_helix_v6(bundle_shuf),
        bundle=bundle_shuf,
        epochs=max(8, min(12, epochs // 4)),
        batch_size=batch_size,
        lr=2.4e-3,
        device=device,
        seed=seed + 7,
        tag="Helix-ShuffledCtrl",
        run_stage_m0=True,
        use_self_aware_grokking=False,
    )
    out["shuffled_control"] = shuf_res
    _save()

    if run_grokking_feedback_study:
        print(
            f"\n================ [5/5] Part B: 저데이터 암기 함정(N={grokking_study_samples}) SelfAwareGrokking ON vs Blind-Fixed OFF vs TF({eff_tf_epochs}ep) ================"
        )
        b_low = build_benchmark_v1("task_m", n_samples=grokking_study_samples, seed=seed + 101)
        _, g_sa = _train_multimodal_model(
            model=_make_helix_v6(b_low),
            bundle=b_low,
            epochs=eff_g_epochs,
            batch_size=min(48, batch_size),
            lr=2.4e-3,
            device=device,
            seed=seed + 101,
            tag="LowData-SelfAware-ON",
            run_stage_m0=True,
            use_self_aware_grokking=True,
        )
        _, g_bl = _train_multimodal_model(
            model=_make_helix_v6(b_low),
            bundle=b_low,
            epochs=eff_g_epochs,
            batch_size=min(48, batch_size),
            lr=2.4e-3,
            device=device,
            seed=seed + 101,
            tag="LowData-Blind-OFF",
            run_stage_m0=True,
            use_self_aware_grokking=False,
        )
        _, g_tf = _train_multimodal_model(
            model=_make_mm_transformer(b_low),
            bundle=b_low,
            epochs=eff_tf_epochs,
            batch_size=min(48, batch_size),
            lr=2.0e-3,
            device=device,
            seed=seed + 101,
            tag=f"LowData-TF({eff_tf_epochs}ep)",
            run_stage_m0=False,
            use_self_aware_grokking=False,
        )
        out["grokking_feedback_study"] = {
            "n_samples": grokking_study_samples,
            "n_train": len(b_low.train),
            "n_test": len(b_low.test),
            "helix_epochs": eff_g_epochs,
            "tf_epochs": eff_tf_epochs,
            "helix_self_aware": g_sa,
            "helix_blind_fixed": g_bl,
            "tf_long": g_tf,
            "self_aware_gain_vs_blind": round(float(g_sa["test_acc"]) - float(g_bl["test_acc"]), 4),
            "self_aware_peak_gain": round(float(g_sa["peak_test_acc"]) - float(g_bl["peak_test_acc"]), 4),
        }
        print(
            f"  [Part B 요약 (저데이터 N={grokking_study_samples})] "
            f"SelfAware-ON={g_sa['test_acc']:.4f}(peak {g_sa['peak_test_acc']:.4f}, ctrl={g_sa.get('self_aware_ctrl', {}).get('final_mode')}) "
            f"vs Blind-OFF={g_bl['test_acc']:.4f}(peak {g_bl['peak_test_acc']:.4f}) "
            f"vs TF({eff_tf_epochs}ep)={g_tf['test_acc']:.4f}(peak {g_tf['peak_test_acc']:.4f})"
        )

    out["total_elapsed_sec"] = round(time.time() - t_all, 2)
    _save()

    print(
        f"\n================ [Phase 5-A Helix v6.0.2-SelfAwareGrokking 최종 요약] ================\n"
        f"  Helix v6.0.2 (0% Attn, {helix_res['params']:,}p, {epochs}ep): test={helix_res['test_acc']:.4f} (peak={helix_res['peak_test_acc']:.4f}) | "
        f"D17_XZ_init={helix_res['d17_occluded_xz']['occ_xz_only_init_iou']:.3f} / fut={helix_res['d17_occluded_xz']['occ_xz_only_future_iou']:.3f} | "
        f"Online_143b({online_mm['total_queries']}q)={online_mm['overall_acc']:.4f} (nRej={online_mm['noise_rejection_rate']:.3f}, upd={online_mm['multimodal_update_acc']:.3f})\n"
        f"  Multimodal-TF ({tf_res['params']:,}p, {eff_tf_epochs}ep!)       : test={tf_res['test_acc']:.4f} (peak={tf_res['peak_test_acc']:.4f}) | "
        f"D17_XZ_init={tf_res['d17_occluded_xz']['occ_xz_only_init_iou']:.3f} / fut={tf_res['d17_occluded_xz']['occ_xz_only_future_iou']:.3f}\n"
        f"  Shuffled Control (우연=0.167)                : test={shuf_res['test_acc']:.4f} | total_time={out['total_elapsed_sec']}s"
    )
    return out
