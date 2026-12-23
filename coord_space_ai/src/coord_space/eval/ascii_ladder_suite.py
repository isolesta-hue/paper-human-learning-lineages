"""Helix v6.1-AsciiLadder (Phase 5-B): 고해상도 24×24 아스키 아트 아동 발달 사다리(1~2계단) 종합 평가 스위트.

어텐션 0% / Softmax 0% 순수 물리·파동장·응집물질·3대 기하/위상/합의 본체(`Helix v6.1-AsciiLadder`)를
동급 이상 파라미터 `SmallAsciiTransformer` (2.5배 장기 학습!) 및 셔플 대조군과 1:1 공정 대조하며
아래 4개 파트를 완결 실증한다:
  - Part A: 엄격한 OOD 일반화(미학습 극단 크기·구석 이동·100% 미학습 아스키 기호·배경 잡음) 1:1 대결
            + 양방향 복원(`ASCII -> 4D VQ -> ASCII`) & 생성(`Word -> 4D VQ -> ASCII`) + 4D 압축 동일성!
  - Part B: NH 166 10대 장기 제거 탐침 (MolecularPhaseLaw 각성 + 3대 신규 메커니즘 기여도 정직 계측!)
  - Part C: 3대 신규 수학 메커니즘 전용 스트레스 테스트
            (C1: Conway-Soifer 커버링 가능성 · 조기 종료 · D193 미지 낙서 기권 AUROC /
             C2: 자유도 n-k 직교 사영 화풍 불변성 감사 /
             C3: 5대 물리 법칙 비잔틴 고장 주입 vs Raft 정족수 자율 복구!)
  - Part D: 8대 사물 실제 24×24 아스키 아트 복원·단어 기반 그리기 텍스트 갤러리 생성!
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..baselines.neural import SmallAsciiTransformer
from ..engine.model import CoordSpaceModel
from ..jamo import encode_tokens_to_jamo_ids
from ..tasks.ascii_ladder import (
    ASCII_CLASSES,
    GRID_SIZE,
    NUM_ASCII_CHARS,
    TEST_UNSEEN_CHARSET,
    TRAIN_CHARSET,
    _render_shape_roles,
    _roles_to_ascii_grid,
    ascii_grid_to_tensors,
    format_ascii_grid,
    generate_unknown_scribble_grid,
    render_prob_grid_as_ascii,
)
from ..tasks.harness import (
    MAX_SYLLABLES_PER_WORD,
    BenchmarkBundle,
    Vocab,
    build_benchmark_v1,
    make_shuffle_control,
)
from .grokking_probe import SelfAwareGrokkingController, measure_geometric_grokking_state
from .trainer import _extract_unique_train_jamo, _slice_tensor_dict, collate_batch, set_seed


def _binary_iou_2d(pred: torch.Tensor, target: torch.Tensor, thresh: float = 0.42) -> float:
    p = (pred >= thresh).float()
    t = (target >= 0.5).float()
    inter = (p * t).sum().item()
    union = ((p + t) > 0.5).float().sum().item()
    if union < 1e-6:
        return 1.0
    return float(inter / union)


def _occ_bce_dice_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """24×24 아스키 점유 맵 복원·생성용 가중 BCE + Soft Dice 손실 (Helix/TF 100% 공용!)."""
    p = pred.clamp(1e-5, 1.0 - 1e-5)
    t = target.clamp(0.0, 1.0)
    bce_map = F.binary_cross_entropy(p, t, reduction="none")
    w_pos = 1.0 + 2.0 * t
    w_bce = (bce_map * w_pos).mean()
    inter = (p * t).sum()
    dice = 1.0 - (2.0 * inter + 1e-4) / (p.sum() + t.sum() + 1e-4)
    return 0.55 * w_bce + 0.45 * dice


def _compute_ascii_loss(
    out: Dict[str, object],
    batch: Dict[str, torch.Tensor],
    model: Optional[nn.Module] = None,
) -> torch.Tensor:
    """Helix v6.1.1과 SmallAsciiTransformer 양쪽에 100% 동일하게 적용되는 공정 손실 함수."""
    lbl = batch["labels"]
    scope_t = batch["scope_target"]
    has_asc = batch["has_ascii"]

    loss = F.cross_entropy(out["logits"], lbl)  # type: ignore[arg-type]

    # D22 그림판(0) vs 글판(1) 범위 라우팅 지도 (양 모델 동일!)
    if "scope_logits" in out:
        loss = loss + 0.45 * F.cross_entropy(out["scope_logits"], scope_t)  # type: ignore[arg-type]

    # 공정 단일 모달 원형 정렬: 모순 없는(정답 스코프와 일치하는) 모달 브랜치만 공용 개념 공간에 정렬!
    asc_m = has_asc & (scope_t == 0)
    txt_m = scope_t == 1
    if "asc_logits" in out and bool(asc_m.any().item()):
        loss = loss + 0.40 * F.cross_entropy(out["asc_logits"][asc_m], lbl[asc_m])  # type: ignore[index]
    if "txt_logits" in out and bool(txt_m.any().item()):
        loss = loss + 0.40 * F.cross_entropy(out["txt_logits"][txt_m], lbl[txt_m])  # type: ignore[index]

    # v6.1.1 공정 교차모달 4D 압축 동일성 정렬 (Helix & SmallAsciiTransformer 양쪽에 100% 동일 적용!):
    # 같은 사물 클래스의 [아스키 그림 4D 점]과 [한국어 단어 4D 점]을 단위구 위 동일 광선으로 밀착 -> 동일 VQ 코드 공유!
    if "asc_macro" in out and "txt_macro" in out and bool(asc_m.any().item()) and bool(txt_m.any().item()):
        asc_v = F.normalize(out["asc_macro"], dim=-1, eps=1e-6)  # type: ignore[arg-type]
        txt_v = F.normalize(out["txt_macro"], dim=-1, eps=1e-6)  # type: ignore[arg-type]
        align_terms: List[torch.Tensor] = []
        n_cls = int(out["logits"].size(-1))  # type: ignore[union-attr]
        for c in range(n_cls):
            ma = asc_m & (lbl == c)
            mt = txt_m & (lbl == c)
            if bool(ma.any().item()) and bool(mt.any().item()):
                pa = F.normalize(asc_v[ma].mean(dim=0), dim=-1, eps=1e-6)
                pt = F.normalize(txt_v[mt].mean(dim=0), dim=-1, eps=1e-6)
                align_terms.append(1.0 - (pa * pt).sum())
        if align_terms:
            loss = loss + 0.45 * torch.stack(align_terms).mean()

    # 공유 클래스 원형 축(memory_atoms / head.weight)으로 latent_raw 방향 정렬 (양 모델 동일, 4b VQ 동일 코드 귀속 가속!)
    if model is not None and "latent_raw" in out:
        proto_mat = None
        if hasattr(model, "memory_atoms") and isinstance(getattr(model, "memory_atoms"), torch.Tensor):
            proto_mat = getattr(model, "memory_atoms").detach()
        elif hasattr(model, "head") and isinstance(getattr(model, "head"), nn.Linear):
            proto_mat = getattr(model, "head").weight.detach()
        if proto_mat is not None and proto_mat.size(1) == out["latent_raw"].size(-1):  # type: ignore[union-attr]
            z_u = F.normalize(out["latent_raw"], dim=-1, eps=1e-6)  # type: ignore[arg-type]
            p_u = F.normalize(proto_mat[lbl], dim=-1, eps=1e-6)
            loss = loss + 0.30 * (1.0 - (z_u * p_u).sum(dim=-1)).mean()

    # 양방향 24×24 정준 아스키 복원(ASCII->ASCII) & 3계단 빈칸 복원 & 자유 그리기(Word->ASCII) 손실 (양 모델 동일!)
    if "recon_occupancy" in out and "target_occupancy" in batch:
        loss = loss + 0.85 * _occ_bce_dice_loss(out["recon_occupancy"], batch["target_occupancy"])  # type: ignore[arg-type]

    # Gem 2 (v6.1.1 X-Ray 교정): 직교 교란 부분공간(h_nuis)은 클래스 무관(0 로짓), 순수 개념(h_pure)은 같은 사물끼리 결집!
    if "nuis_class_logits" in out and bool(asc_m.any().item()):
        loss = loss + 0.15 * (out["nuis_class_logits"][asc_m] ** 2).mean()  # type: ignore[index]
    if "h_pure_summary" in out and bool(asc_m.any().item()):
        hp_u = F.normalize(out["h_pure_summary"], dim=-1, eps=1e-6)  # type: ignore[arg-type]
        pure_terms: List[torch.Tensor] = []
        n_cls = int(out["logits"].size(-1))  # type: ignore[union-attr]
        for c in range(n_cls):
            mc = asc_m & (lbl == c)
            if int(mc.sum().item()) >= 2:
                mu_c = F.normalize(hp_u[mc].mean(dim=0, keepdim=True), dim=-1, eps=1e-6)
                pure_terms.append((1.0 - (hp_u[mc] * mu_c).sum(dim=-1)).mean())
        if pure_terms:
            loss = loss + 0.22 * torch.stack(pure_terms).mean()

    # Helix 고유 물리·거시 커버링·직교·VQ 경량 보조 손실
    if "vq_loss" in out:
        loss = loss + 0.18 * out["vq_loss"]  # type: ignore[operator]
    if "covering_loss" in out:
        loss = loss + 0.20 * out["covering_loss"]  # type: ignore[operator]
    if "ortho_loss" in out:
        loss = loss + 0.08 * out["ortho_loss"]  # type: ignore[operator]
    if "aux_loss" in out:
        loss = loss + 0.04 * out["aux_loss"]  # type: ignore[operator]
    return loss


def _compute_auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """순수 Python 정확한 Mann-Whitney U 기반 AUROC (외부 sklearn 무의존!)."""
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / float(len(pos_scores) * len(neg_scores)), 4)


@torch.no_grad()
def _eval_ascii_model(
    model: nn.Module,
    data: Dict[str, torch.Tensor],
    subtypes: Sequence[str],
    batch_size: int = 48,
    noise_std: float = 0.0,
    ablate: Optional[str] = None,
    fault_law: Optional[str] = None,
    fault_scale: float = 5.0,
    early_exit_thresh: Optional[float] = None,
) -> Dict[str, object]:
    model.eval()
    n = int(data["labels"].size(0))
    correct = 0
    scope_ok = 0
    ce_sum = 0.0
    sub_ok: Dict[str, int] = {}
    sub_n: Dict[str, int] = {}
    ascii_recon_ious: List[float] = []
    word_gen_ious: List[float] = []
    telem_sums: Dict[str, float] = {}
    telem_cnt = 0

    # 4D 압축 동일성(ASCII vs Word) 계측용 수집
    asc_latents: Dict[int, List[torch.Tensor]] = {}
    txt_latents: Dict[int, List[torch.Tensor]] = {}
    asc_vq_codes: Dict[int, List[int]] = {}
    txt_vq_codes: Dict[int, List[int]] = {}

    for st in range(0, n, batch_size):
        ed = min(n, st + batch_size)
        b = {k: v[st:ed] for k, v in data.items()}
        if isinstance(model, CoordSpaceModel):
            out = model(
                b,
                noise_std=noise_std,
                ablate=ablate,
                fault_law=fault_law,
                fault_scale=fault_scale,
                early_exit_thresh=early_exit_thresh,
            )
        else:
            out = model(b, noise_std=noise_std, ablate=ablate)

        logits = out["logits"]  # type: ignore[assignment]
        lbls = b["labels"]
        ce_sum += float(F.cross_entropy(logits, lbls, reduction="sum").item())  # type: ignore[arg-type]
        preds = logits.argmax(dim=-1)  # type: ignore[union-attr]
        if "scope_logits" in out:
            sc_pred = out["scope_logits"].argmax(dim=-1)  # type: ignore[union-attr]
            scope_ok += int((sc_pred == b["scope_target"]).sum().item())

        recon = out.get("recon_occupancy")
        lat4d = out.get("latent_4d")
        vq_ids = out.get("vq_code_id")

        for i in range(ed - st):
            ok = int(preds[i].item() == lbls[i].item())
            correct += ok
            s_name = str(subtypes[st + i])
            sub_ok[s_name] = sub_ok.get(s_name, 0) + ok
            sub_n[s_name] = sub_n.get(s_name, 0) + 1

            c_id = int(lbls[i].item())
            has_a = bool(b["has_ascii"][i].item())
            if recon is not None:
                iou_i = _binary_iou_2d(recon[i], b["target_occupancy"][i])  # type: ignore[index]
                if has_a:
                    ascii_recon_ious.append(iou_i)
                else:
                    word_gen_ious.append(iou_i)

            if lat4d is not None:
                v_vec = F.normalize(lat4d[i].detach().float(), dim=-1, eps=1e-6)  # type: ignore[index]
                if s_name == "stage1_invariance":
                    asc_latents.setdefault(c_id, []).append(v_vec)
                    if vq_ids is not None:
                        asc_vq_codes.setdefault(c_id, []).append(int(vq_ids[i].item()))  # type: ignore[index]
                elif s_name == "stage2_compression_identity":
                    txt_latents.setdefault(c_id, []).append(v_vec)
                    if vq_ids is not None:
                        txt_vq_codes.setdefault(c_id, []).append(int(vq_ids[i].item()))  # type: ignore[index]

        for tk in (
            "mol_crystal_order",
            "mol_fluid_ratio",
            "mol_hardness_mean",
            "mol_compound_ratio",
            "coverage_ratio",
            "early_exit_rate",
            "dof_ratio",
            "whitespace_pruned_ratio",
            "raft_quorum_mean",
            "raft_reject_rate",
            "topo_b0_mean",
            "topo_b1_mean",
            "condense_vacuum",
            "macro_vacuum",
            "wave_vacuum_ratio",
            "codebook_perplexity",
        ):
            if tk in out:
                val = out[tk]
                telem_sums[tk] = telem_sums.get(tk, 0.0) + float(val.item() if isinstance(val, torch.Tensor) else val)
        telem_cnt += 1

    # 2계단 4D 압축 동일성 (OOD ASCII <-> Korean Word 코사인 정렬 & 동일 5비트 VQ 코드 일치율!)
    same_cos_list: List[float] = []
    diff_cos_list: List[float] = []
    vq_match_hits = 0
    vq_match_tot = 0
    for c_id, a_vecs in asc_latents.items():
        if c_id not in txt_latents:
            continue
        a_mean = F.normalize(torch.stack(a_vecs, dim=0).mean(dim=0), dim=-1, eps=1e-6)
        t_mean = F.normalize(torch.stack(txt_latents[c_id], dim=0).mean(dim=0), dim=-1, eps=1e-6)
        same_cos_list.append(float((a_mean * t_mean).sum().item()))
        for oc_id, ot_vecs in txt_latents.items():
            if oc_id == c_id:
                continue
            ot_mean = F.normalize(torch.stack(ot_vecs, dim=0).mean(dim=0), dim=-1, eps=1e-6)
            diff_cos_list.append(float((a_mean * ot_mean).sum().item()))
        if c_id in asc_vq_codes and c_id in txt_vq_codes and txt_vq_codes[c_id]:
            # 각 클래스의 한국어 단어 대표 VQ 코드 집합과 OOD 아스키 VQ 코드 일치 비율
            t_set = set(txt_vq_codes[c_id])
            for ac in asc_vq_codes[c_id]:
                vq_match_tot += 1
                if ac in t_set:
                    vq_match_hits += 1

    same_cos = sum(same_cos_list) / max(1, len(same_cos_list))
    diff_cos = sum(diff_cos_list) / max(1, len(diff_cos_list))

    res: Dict[str, object] = {
        "accuracy": round(correct / max(1, n), 4),
        "scope_acc": round(scope_ok / max(1, n), 4),
        "val_loss": round(ce_sum / max(1, n), 4),
        "subtypes": {k: round(sub_ok[k] / max(1, sub_n[k]), 4) for k in sorted(sub_n)},
        "ascii_recon_iou": round(sum(ascii_recon_ious) / max(1, len(ascii_recon_ious)), 4) if ascii_recon_ious else 0.0,
        "word_to_ascii_iou": round(sum(word_gen_ious) / max(1, len(word_gen_ious)), 4) if word_gen_ious else 0.0,
        "cross_modal_4d_cos_same": round(same_cos, 4),
        "cross_modal_4d_cos_diff": round(diff_cos, 4),
        "cross_modal_4d_margin": round(same_cos - diff_cos, 4),
        "cross_modal_vq_match": round(vq_match_hits / max(1, vq_match_tot), 4) if vq_match_tot > 0 else 0.0,
    }
    if telem_sums:
        res["telemetry"] = {k: round(v / max(1, telem_cnt), 4) for k, v in telem_sums.items()}
    return res


def _train_ascii_model(
    model: nn.Module,
    train_data: Dict[str, torch.Tensor],
    val_data: Dict[str, torch.Tensor],
    val_subtypes: Sequence[str],
    test_data: Dict[str, torch.Tensor],
    test_subtypes: Sequence[str],
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    label_name: str,
    use_self_aware_grokking: bool = False,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, object]:
    set_seed(seed)
    n_train = int(train_data["labels"].size(0))
    base_wd = 5e-3
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=base_wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.10)
    ctrl = SelfAwareGrokkingController(base_wd=base_wd, min_dwell=2) if use_self_aware_grokking else None

    best_score = -1e9
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_epoch = 0
    curve: List[Dict[str, object]] = []
    grokking_first_ep: Optional[int] = None
    chance = 1.0 / float(len(ASCII_CLASSES))
    t0 = time.time()

    eval_stride = 2 if epochs <= 60 else 5
    tr_sub_dummy = ["train"] * min(n_train, 256)

    for ep in range(1, epochs + 1):
        model.train()
        cur_noise = 0.0
        if ctrl is not None and ep > 1 and curve:
            last_act = curve[-1].get("ctrl_action", {})
            if isinstance(last_act, dict):
                cur_noise = float(last_act.get("train_noise_std", 0.0))

        perm = torch.randperm(n_train, device=train_data["labels"].device)
        tr_ok = 0
        for st in range(0, n_train, batch_size):
            idx = perm[st : st + batch_size]
            b = _slice_tensor_dict(train_data, idx)
            opt.zero_grad(set_to_none=True)
            out = model(b, noise_std=cur_noise)
            loss = _compute_ascii_loss(out, b, model=model)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.2)
            opt.step()
            tr_ok += int((out["logits"].argmax(dim=-1) == b["labels"]).sum().item())  # type: ignore[union-attr]
        sched.step()
        tr_acc = tr_ok / max(1, n_train)

        if ep == 1 or ep == epochs or (ep % eval_stride == 0):
            ev_v = _eval_ascii_model(model, val_data, val_subtypes, batch_size=batch_size)
            ev_t = _eval_ascii_model(model, test_data, test_subtypes, batch_size=batch_size)
            v_acc = float(ev_v["accuracy"])
            v_iou = 0.5 * (float(ev_v["ascii_recon_iou"]) + float(ev_v["word_to_ascii_iou"]))
            score = v_acc + 0.18 * v_iou - 0.03 * float(ev_v["val_loss"])

            telem = ev_v.get("telemetry", {})
            cryst_q = float(telem.get("mol_crystal_order", 0.0)) if isinstance(telem, dict) else 0.0
            g_snap = measure_geometric_grokking_state(
                model=model, train_acc=tr_acc, val_acc=v_acc, crystal_order=cryst_q, chance=chance
            )
            if grokking_first_ep is None and g_snap["grokking_phase"] == "GROKKED":
                grokking_first_ep = ep

            # 검증셋 기반 최고 체크포인트 저장 (테스트 미사용!)
            if score > best_score:
                best_score = score
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            act_d: Dict[str, object] = {}
            if ctrl is not None:
                act = ctrl.step(epoch=ep, train_acc=tr_acc, val_acc=v_acc, g_probe=g_snap)
                act_d = act.to_dict()
                base_lr_now = float(sched.get_last_lr()[0])
                for pg in opt.param_groups:
                    pg["lr"] = base_lr_now * act.lr_mult
                    pg["weight_decay"] = act.weight_decay

            row: Dict[str, object] = {
                "epoch": ep,
                "train_acc": round(tr_acc, 4),
                "val_acc": round(v_acc, 4),
                "test_acc": float(ev_t["accuracy"]),
                "ascii_iou": float(ev_t["ascii_recon_iou"]),
                "word_iou": float(ev_t["word_to_ascii_iou"]),
                **g_snap,
            }
            if act_d:
                row["ctrl_action"] = act_d
            curve.append(row)

            if log_fn is not None and (ep == 1 or ep == epochs or ep % max(6, epochs // 6) == 0):
                ctrl_tag = f" | mode={act_d.get('mode')}" if act_d else ""
                log_fn(
                    f"  [{label_name} ep {ep:3d}/{epochs}] tr={tr_acc:.3f} val={v_acc:.3f} "
                    f"OOD_test={ev_t['accuracy']:.3f} (ascIoU={ev_t['ascii_recon_iou']:.3f}, "
                    f"w2aIoU={ev_t['word_to_ascii_iou']:.3f}) | {g_snap['grokking_phase']} "
                    f"(gap={g_snap['grokking_gap']:+.2f}, L2={g_snap['weight_l2_norm']:.2f}){ctrl_tag}"
                )

    if best_state is not None:
        model.load_state_dict({k: v.to(train_data["labels"].device) for k, v in best_state.items()})

    final_test = _eval_ascii_model(model, test_data, test_subtypes, batch_size=batch_size)
    final_val = _eval_ascii_model(model, val_data, val_subtypes, batch_size=batch_size)
    peak_test = max((float(c["test_acc"]) for c in curve), default=float(final_test["accuracy"]))
    return {
        "epochs": epochs,
        "best_epoch": best_epoch,
        "elapsed_sec": round(time.time() - t0, 1),
        "val_acc": float(final_val["accuracy"]),
        "test_acc": float(final_test["accuracy"]),
        "peak_test_acc": round(peak_test, 4),
        "scope_acc": float(final_test["scope_acc"]),
        "test_subtypes": final_test["subtypes"],
        "ascii_recon_iou": float(final_test["ascii_recon_iou"]),
        "word_to_ascii_iou": float(final_test["word_to_ascii_iou"]),
        "cross_modal_4d_cos_same": float(final_test["cross_modal_4d_cos_same"]),
        "cross_modal_4d_cos_diff": float(final_test["cross_modal_4d_cos_diff"]),
        "cross_modal_4d_margin": float(final_test["cross_modal_4d_margin"]),
        "cross_modal_vq_match": float(final_test["cross_modal_vq_match"]),
        "telemetry": final_test.get("telemetry", {}),
        "grokking_first_epoch": grokking_first_ep,
        "final_grokking_phase": curve[-1]["grokking_phase"] if curve else "UNKNOWN",
        "curve": curve,
    }


@torch.no_grad()
def _run_test_c1_covering_and_early_exit(
    helix_model: CoordSpaceModel,
    tf_model: SmallAsciiTransformer,
    vocab: Vocab,
    test_data: Dict[str, torch.Tensor],
    test_subtypes: Sequence[str],
    device: torch.device,
    seed: int = 202651,
) -> Dict[str, object]:
    """Test C1: Conway-Soifer 커버링 가능성 사전 판정 + 적응형 조기 종료 + D193 미지 낙서 기권 AUROC!"""
    helix_model.eval()
    tf_model.eval()
    rng = random.Random(seed)
    n_bucket = 96
    prompt_toks = ["그림판", ":", "이", "모양은", "무엇", "?"]
    prompt_ids = vocab.encode(prompt_toks)
    prompt_jamo = encode_tokens_to_jamo_ids(prompt_toks, max_syllables=MAX_SYLLABLES_PER_WORD)

    def _make_bucket_batch(kind: str) -> Dict[str, torch.Tensor]:
        c_ids_list, ink_list = [], []
        for i in range(n_bucket):
            ci = i % len(ASCII_CLASSES)
            if kind == "known_clean":
                roles = _render_shape_roles(ci, cx=11.5 + rng.uniform(-1.5, 1.5), cy=11.5 + rng.uniform(-1.5, 1.5), scale=rng.uniform(0.90, 1.02))
                grid = _roles_to_ascii_grid(roles, TRAIN_CHARSET, rng, stroke_drop_prob=0.0, n_clutter=0)
            elif kind == "ood_occluded":
                roles = _render_shape_roles(ci, cx=11.5 + rng.choice((-1, 1)) * rng.uniform(2.0, 3.8), cy=11.5 + rng.choice((-1, 1)) * rng.uniform(1.8, 3.5), scale=rng.uniform(0.72, 0.80))
                grid = _roles_to_ascii_grid(roles, TEST_UNSEEN_CHARSET, rng, stroke_drop_prob=0.25, n_clutter=4)
            else:
                grid = generate_unknown_scribble_grid(rng)
            cid, ink, _ = ascii_grid_to_tensors(grid)
            c_ids_list.append(cid)
            ink_list.append(ink)
        B = n_bucket
        tok_t = torch.tensor([prompt_ids] * B, dtype=torch.long, device=device)
        jamo_t = torch.tensor([prompt_jamo] * B, dtype=torch.long, device=device)
        q_m = torch.full((B, len(prompt_ids)), 1.0 / float(len(prompt_ids)), dtype=torch.float32, device=device)
        return {
            "token_ids": tok_t,
            "jamo_ids": jamo_t,
            "query_mask": q_m,
            "ascii_char_ids": torch.tensor(c_ids_list, dtype=torch.long, device=device),
            "ascii_ink_feats": torch.tensor(ink_list, dtype=torch.float32, device=device),
            "has_ascii": torch.ones(B, dtype=torch.bool, device=device),
            "scope_target": torch.zeros(B, dtype=torch.long, device=device),
            "target_occupancy": torch.zeros((B, GRID_SIZE, GRID_SIZE), dtype=torch.float32, device=device),
            "labels": torch.zeros(B, dtype=torch.long, device=device),
        }

    def _score_bucket(b: Dict[str, torch.Tensor]) -> Tuple[List[float], List[float], List[float], List[float]]:
        ho = helix_model(b)
        to = tf_model(b)
        cov = ho["coverage_ratio_vec"].detach().cpu().tolist()  # type: ignore[union-attr]
        hp = F.softmax(ho["logits"], dim=-1)  # type: ignore[arg-type]
        h_ent = (-(hp * torch.log(hp.clamp(min=1e-7))).sum(dim=-1) / math.log(float(hp.size(-1)))).detach().cpu().tolist()
        tp = F.softmax(to["logits"], dim=-1)  # type: ignore[arg-type]
        t_ent = (-(tp * torch.log(tp.clamp(min=1e-7))).sum(dim=-1) / math.log(float(tp.size(-1)))).detach().cpu().tolist()
        # 순수 커버링 낯섦 (1 - ρ) 및 커버링+엔트로피 통합 낯섦 점수
        h_pure_cov_unk = [1.0 - c for c in cov]
        h_unk = [0.65 * (1.0 - c) + 0.35 * e for c, e in zip(cov, h_ent)]
        return cov, h_pure_cov_unk, h_unk, t_ent

    cov_clean, h_cov_clean, h_unk_clean, t_unk_clean = _score_bucket(_make_bucket_batch("known_clean"))
    cov_ood, h_cov_ood, h_unk_ood, t_unk_ood = _score_bucket(_make_bucket_batch("ood_occluded"))
    cov_unk, h_cov_scrib, h_unk_scrib, t_unk_scrib = _score_bucket(_make_bucket_batch("unknown_scribble"))

    # Conway-Soifer 적응형 조기 종료 시험: 깨끗한 분포의 35백분위를 임계치로 삼아 Round-2 생략 시 무손실 검증!
    sorted_clean = sorted(cov_clean)
    ee_thresh = sorted_clean[int(0.35 * len(sorted_clean))]
    ev_full = _eval_ascii_model(helix_model, test_data, test_subtypes, early_exit_thresh=None)
    ev_ee = _eval_ascii_model(helix_model, test_data, test_subtypes, early_exit_thresh=ee_thresh)
    ee_rate = float((ev_ee.get("telemetry") or {}).get("early_exit_rate", 0.0))  # type: ignore[union-attr]

    return {
        "mean_cov_known_clean": round(sum(cov_clean) / len(cov_clean), 4),
        "mean_cov_ood_occluded": round(sum(cov_ood) / len(cov_ood), 4),
        "mean_cov_unknown_scribble": round(sum(cov_unk) / len(cov_unk), 4),
        "helix_pure_cov_auroc_vs_clean": _compute_auroc(h_cov_scrib, h_cov_clean),
        "helix_scribble_auroc_vs_clean": _compute_auroc(h_unk_scrib, h_unk_clean),
        "tf_scribble_auroc_vs_clean": _compute_auroc(t_unk_scrib, t_unk_clean),
        "helix_pure_cov_auroc_vs_ood": _compute_auroc(h_cov_scrib, h_cov_ood),
        "helix_scribble_auroc_vs_ood": _compute_auroc(h_unk_scrib, h_unk_ood),
        "tf_scribble_auroc_vs_ood": _compute_auroc(t_unk_scrib, t_unk_ood),
        "early_exit_threshold": round(ee_thresh, 4),
        "early_exit_skip_rate": round(ee_rate, 4),
        "acc_full_rounds": float(ev_full["accuracy"]),
        "acc_with_early_exit": float(ev_ee["accuracy"]),
        "early_exit_acc_delta": round(float(ev_ee["accuracy"]) - float(ev_full["accuracy"]), 4),
    }


@torch.no_grad()
def _run_test_c2_orthogonal_invariance(
    helix_model: CoordSpaceModel,
    vocab: Vocab,
    device: torch.device,
    seed: int = 202652,
) -> Dict[str, object]:
    """Test C2: 자유도(n-k) 직교 사영 분해 감사 — 동일 사물의 Train 기호 vs Unseen Test 기호 화풍 불변성!"""
    helix_model.eval()
    rng = random.Random(seed)
    n_pairs = 64
    prompt_toks = ["그림판", ":", "이", "모양은", "무엇", "?"]
    prompt_ids = vocab.encode(prompt_toks)
    prompt_jamo = encode_tokens_to_jamo_ids(prompt_toks, max_syllables=MAX_SYLLABLES_PER_WORD)

    c_a, f_a, c_b, f_b = [], [], [], []
    for i in range(n_pairs):
        ci = i % len(ASCII_CLASSES)
        roles_a = _render_shape_roles(ci, cx=11.5, cy=11.5, scale=0.95)
        grid_a = _roles_to_ascii_grid(roles_a, TRAIN_CHARSET, rng, stroke_drop_prob=0.0, n_clutter=0)
        # 동일한 사물을 구석 이동 + 축소 + 100% 미학습 문자셋 B + 배경 잡음으로 렌더링!
        roles_b = _render_shape_roles(ci, cx=11.5 + rng.choice((-3.0, 3.0)), cy=11.5 + rng.choice((-2.5, 2.5)), scale=0.76)
        grid_b = _roles_to_ascii_grid(roles_b, TEST_UNSEEN_CHARSET, rng, stroke_drop_prob=0.0, n_clutter=3)
        ca, fa, _ = ascii_grid_to_tensors(grid_a)
        cb, fb, _ = ascii_grid_to_tensors(grid_b)
        c_a.append(ca)
        f_a.append(fa)
        c_b.append(cb)
        f_b.append(fb)

    def _pack(c_l, f_l) -> Dict[str, torch.Tensor]:
        B = len(c_l)
        return {
            "token_ids": torch.tensor([prompt_ids] * B, dtype=torch.long, device=device),
            "jamo_ids": torch.tensor([prompt_jamo] * B, dtype=torch.long, device=device),
            "query_mask": torch.full((B, len(prompt_ids)), 1.0 / float(len(prompt_ids)), dtype=torch.float32, device=device),
            "ascii_char_ids": torch.tensor(c_l, dtype=torch.long, device=device),
            "ascii_ink_feats": torch.tensor(f_l, dtype=torch.float32, device=device),
            "has_ascii": torch.ones(B, dtype=torch.bool, device=device),
            "scope_target": torch.zeros(B, dtype=torch.long, device=device),
            "target_occupancy": torch.zeros((B, GRID_SIZE, GRID_SIZE), dtype=torch.float32, device=device),
            "labels": torch.zeros(B, dtype=torch.long, device=device),
        }

    oa = helix_model(_pack(c_a, f_a))
    ob = helix_model(_pack(c_b, f_b))
    oa_no = helix_model(_pack(c_a, f_a), ablate="no_ortho_decomp")
    ob_no = helix_model(_pack(c_b, f_b), ablate="no_ortho_decomp")

    pure_cos = float(F.cosine_similarity(oa["h_pure_summary"], ob["h_pure_summary"], dim=-1).mean().item())  # type: ignore[arg-type]
    nuis_cos = float(F.cosine_similarity(oa["h_nuis_summary"], ob["h_nuis_summary"], dim=-1).mean().item())  # type: ignore[arg-type]
    final_cos_on = float(F.cosine_similarity(oa["latent_raw"], ob["latent_raw"], dim=-1).mean().item())  # type: ignore[arg-type]
    final_cos_off = float(F.cosine_similarity(oa_no["latent_raw"], ob_no["latent_raw"], dim=-1).mean().item())  # type: ignore[arg-type]

    return {
        "dof_ratio_train_charset": float(oa["dof_ratio"]),
        "dof_ratio_unseen_charset": float(ob["dof_ratio"]),
        "h_pure_cross_charset_cos": round(pure_cos, 4),
        "h_nuis_cross_charset_cos": round(nuis_cos, 4),
        "final_latent_cos_ortho_on": round(final_cos_on, 4),
        "final_latent_cos_ortho_off": round(final_cos_off, 4),
        "invariance_gain": round(final_cos_on - final_cos_off, 4),
    }


@torch.no_grad()
def _run_test_c3_raft_byzantine_recovery(
    helix_model: CoordSpaceModel,
    test_data: Dict[str, torch.Tensor],
    test_subtypes: Sequence[str],
    fault_scale: float = 5.0,
) -> Dict[str, object]:
    """Test C3: 5대 물리 법칙 비잔틴 고장 주입(역방향 + 5.0x 폭주 노이즈) vs Raft 정족수 자율 방어 감사!"""
    clean_on = float(_eval_ascii_model(helix_model, test_data, test_subtypes)["accuracy"])
    clean_off = float(_eval_ascii_model(helix_model, test_data, test_subtypes, ablate="no_raft_quorum")["accuracy"])

    laws = ("em", "gravity", "signal", "wave_field", "molecular_phase")
    per_law: Dict[str, Dict[str, float]] = {}
    on_accs: List[float] = []
    off_accs: List[float] = []
    for lname in laws:
        set_seed(202653)
        ev_on = _eval_ascii_model(
            helix_model, test_data, test_subtypes, fault_law=lname, fault_scale=fault_scale
        )
        set_seed(202653)
        ev_off = _eval_ascii_model(
            helix_model, test_data, test_subtypes, ablate="no_raft_quorum", fault_law=lname, fault_scale=fault_scale
        )
        a_on = float(ev_on["accuracy"])
        a_off = float(ev_off["accuracy"])
        rej = float((ev_on.get("telemetry") or {}).get("raft_reject_rate", 0.0))  # type: ignore[union-attr]
        on_accs.append(a_on)
        off_accs.append(a_off)
        per_law[lname] = {
            "raft_on_acc": round(a_on, 4),
            "raft_off_acc": round(a_off, 4),
            "recovery_gain": round(a_on - a_off, 4),
            "raft_reject_rate": round(rej, 4),
        }

    mean_on = sum(on_accs) / len(on_accs)
    mean_off = sum(off_accs) / len(off_accs)
    return {
        "fault_scale": fault_scale,
        "clean_raft_on": round(clean_on, 4),
        "clean_raft_off": round(clean_off, 4),
        "mean_fault_raft_on": round(mean_on, 4),
        "mean_fault_raft_off": round(mean_off, 4),
        "mean_recovery_gain": round(mean_on - mean_off, 4),
        "per_law": per_law,
    }


@torch.no_grad()
def _run_test_c4_stage3_inpainting(
    helix_model: CoordSpaceModel,
    tf_model: SmallAsciiTransformer,
    vocab: Vocab,
    device: torch.device,
    seed: int = 202654,
) -> Dict[str, object]:
    """Test C4 (3계단 빈칸 복원 전용 감사): 정준 정렬 + 100% 미학습 기호셋 + 40% 절반 대형 가림!

    입력에서 완전히 지워진 40% 블라인드 영역 내부의 픽셀만 따로 잘라내어
    Helix vs SmallAsciiTransformer 의 실제 '보이지 않는 빈칸 채우기(Erased-Zone Inpainting IoU)'를 1:1 계측!
    """
    helix_model.eval()
    tf_model.eval()
    rng = random.Random(seed)
    n_eval = 128
    prompt_toks = ["그림판", ":", "빈칸", "채워", "그려", "?"]
    prompt_ids = vocab.encode(prompt_toks)
    prompt_jamo = encode_tokens_to_jamo_ids(prompt_toks, max_syllables=MAX_SYLLABLES_PER_WORD)

    c_ids_list, ink_list, target_list, blind_masks, lbl_list = [], [], [], [], []
    for i in range(n_eval):
        ci = i % len(ASCII_CLASSES)
        roles = _render_shape_roles(ci, cx=11.5, cy=11.5, scale=0.95)
        full_occ = [[1.0 if ch != " " else 0.0 for ch in row] for row in roles]
        # 40% 대형 가림(상/하/좌/우 절반) 적용 + 100% 미학습 기호셋 B + 잡음!
        grid = _roles_to_ascii_grid(roles, TEST_UNSEEN_CHARSET, rng, stroke_drop_prob=0.0, n_clutter=3, heavy_inpaint=True)
        cid, ink, _ = ascii_grid_to_tensors(grid)
        # 실제로 지워진 전경 영역 마스크: 정답엔 획이 있었으나 입력엔 공백/잡음으로 지워진 영역 (40% 블라인드 존!)
        b_mask = [
            [1.0 if (full_occ[r][c] > 0.5 and ink[0][r][c] < 0.45) else 0.0 for c in range(GRID_SIZE)]
            for r in range(GRID_SIZE)
        ]
        c_ids_list.append(cid)
        ink_list.append(ink)
        target_list.append(full_occ)
        blind_masks.append(b_mask)
        lbl_list.append(ci)

    B = n_eval
    batch = {
        "token_ids": torch.tensor([prompt_ids] * B, dtype=torch.long, device=device),
        "jamo_ids": torch.tensor([prompt_jamo] * B, dtype=torch.long, device=device),
        "query_mask": torch.full((B, len(prompt_ids)), 1.0 / float(len(prompt_ids)), dtype=torch.float32, device=device),
        "ascii_char_ids": torch.tensor(c_ids_list, dtype=torch.long, device=device),
        "ascii_ink_feats": torch.tensor(ink_list, dtype=torch.float32, device=device),
        "has_ascii": torch.ones(B, dtype=torch.bool, device=device),
        "scope_target": torch.zeros(B, dtype=torch.long, device=device),
        "target_occupancy": torch.tensor(target_list, dtype=torch.float32, device=device),
        "labels": torch.tensor(lbl_list, dtype=torch.long, device=device),
    }
    bm_t = torch.tensor(blind_masks, dtype=torch.float32, device=device)
    tgt_t = batch["target_occupancy"]
    lbl_t = batch["labels"]

    def _eval_one(m: nn.Module) -> Dict[str, float]:
        out = m(batch)
        acc = float((out["logits"].argmax(dim=-1) == lbl_t).float().mean().item())  # type: ignore[union-attr]
        rec = out["recon_occupancy"]  # type: ignore[assignment]
        full_ious = [_binary_iou_2d(rec[i], tgt_t[i]) for i in range(B)]  # type: ignore[index]
        # 가려진 블라인드 존 내부 복원 재현율(Recall) & 블라인드 영역 전용 IoU!
        p_bin = (rec >= 0.42).float()  # type: ignore[operator]
        blind_rec_list = []
        for i in range(B):
            denom = float(bm_t[i].sum().item())
            if denom > 0.5:
                blind_rec_list.append(float((p_bin[i] * bm_t[i]).sum().item()) / denom)
        return {
            "inpaint_acc": round(acc, 4),
            "full_24x24_iou": round(sum(full_ious) / len(full_ious), 4),
            "erased_zone_recall": round(sum(blind_rec_list) / max(1, len(blind_rec_list)), 4),
        }

    h_m = _eval_one(helix_model)
    t_m = _eval_one(tf_model)
    mean_erased_frac = float(bm_t.sum().item() / max(1.0, float(tgt_t.sum().item())))
    return {
        "n_eval": n_eval,
        "mean_erased_stroke_fraction": round(mean_erased_frac, 4),
        "helix": h_m,
        "ascii_transformer": t_m,
    }


@torch.no_grad()
def _generate_ascii_gallery_report(
    helix_model: CoordSpaceModel,
    tf_model: SmallAsciiTransformer,
    bundle: BenchmarkBundle,
    device: torch.device,
) -> Tuple[str, Dict[str, object]]:
    """Part D: 8대 사물 실제 24×24 OOD 아스키 복원 & 한국어 단어 -> 24×24 그리기 갤러리 생성."""
    helix_model.eval()
    tf_model.eval()
    lines: List[str] = [
        "========================================================================",
        "Helix v6.1-AsciiLadder (Phase 5-B · 0% Attn) — 24x24 ASCII Art Gallery",
        "========================================================================",
        "",
    ]
    gallery_data: Dict[str, object] = {"ood_recon": [], "word_to_ascii": []}

    # 1) OOD 미학습 문자셋·축소/이동 아스키 -> 4D VQ 압축 -> 정준 24x24 복원 (클래스당 1개)
    seen_inv = set()
    for s in bundle.test:
        if s.subtype != "stage1_invariance" or s.label in seen_inv:
            continue
        seen_inv.add(s.label)
        b = collate_batch([s], "ascii_multimodal", device)
        ho = helix_model(b)
        to = tf_model(b)
        h_prob = ho["recon_occupancy"][0].detach().cpu().tolist()  # type: ignore[index]
        t_prob = to["recon_occupancy"][0].detach().cpu().tolist()  # type: ignore[index]
        h_pred = ASCII_CLASSES[int(ho["logits"].argmax(dim=-1)[0].item())]  # type: ignore[union-attr]
        t_pred = ASCII_CLASSES[int(to["logits"].argmax(dim=-1)[0].item())]  # type: ignore[union-attr]
        h_iou = _binary_iou_2d(ho["recon_occupancy"][0], b["target_occupancy"][0])  # type: ignore[index]
        t_iou = _binary_iou_2d(to["recon_occupancy"][0], b["target_occupancy"][0])  # type: ignore[index]
        vq_id = int(ho["vq_code_id"][0].item())  # type: ignore[index]
        cls_name = ASCII_CLASSES[s.label]
        lines.append(
            f"[OOD Stage 1-2] 정답={cls_name} | Helix 예측={h_pred} (VQ#{vq_id:02d}, IoU={h_iou:.2f}) "
            f"| TF 예측={t_pred} (IoU={t_iou:.2f})"
        )
        # 입력 아스키, Helix 복원, TF 복원 나란히 출력
        in_chars = [[chr(32) if cid == 0 else None for cid in row] for row in s.ascii_char_ids]
        from ..tasks.ascii_ladder import ALL_ASCII_CHARS
        in_grid = [[ALL_ASCII_CHARS[cid] for cid in row] for row in s.ascii_char_ids]
        g1 = format_ascii_grid(in_grid).splitlines()
        g2 = render_prob_grid_as_ascii(h_prob).splitlines()
        g3 = render_prob_grid_as_ascii(t_prob).splitlines()
        lines.append(f"  {'[OOD Unseen Input]':26s}   {'[Helix 4D-VQ Recon]':26s}   {'[Transformer Recon]':26s}")
        for l1, l2, l3 in zip(g1, g2, g3):
            lines.append(f"  {l1}   {l2}   {l3}")
        lines.append("")
        if len(gallery_data["ood_recon"]) < 4:  # type: ignore[arg-type]
            gallery_data["ood_recon"].append({  # type: ignore[union-attr]
                "class": cls_name,
                "helix_pred": h_pred,
                "tf_pred": t_pred,
                "helix_iou": round(h_iou, 3),
                "tf_iou": round(t_iou, 3),
                "vq_code": vq_id,
                "input_ink": s.ascii_ink_feats[0],
                "target_occ": s.target_occupancy,
                "helix_prob": h_prob,
                "tf_prob": t_prob,
            })
        if len(seen_inv) >= len(ASCII_CLASSES):
            break

    # 2) 한국어 단어만 보고 4D VQ 점으로 24x24 아스키 그리기 (Word -> ASCII, 클래스당 1개)
    seen_w = set()
    for s in bundle.test:
        if s.subtype != "stage2_compression_identity" or s.label in seen_w:
            continue
        seen_w.add(s.label)
        b = collate_batch([s], "ascii_multimodal", device)
        ho = helix_model(b)
        to = tf_model(b)
        h_prob = ho["recon_occupancy"][0].detach().cpu().tolist()  # type: ignore[index]
        t_prob = to["recon_occupancy"][0].detach().cpu().tolist()  # type: ignore[index]
        h_iou = _binary_iou_2d(ho["recon_occupancy"][0], b["target_occupancy"][0])  # type: ignore[index]
        t_iou = _binary_iou_2d(to["recon_occupancy"][0], b["target_occupancy"][0])  # type: ignore[index]
        vq_id = int(ho["vq_code_id"][0].item())  # type: ignore[index]
        cls_name = ASCII_CLASSES[s.label]
        prompt_str = " ".join(s.tokens)
        lines.append(
            f"[Word -> 4D Point -> ASCII] 지시문=\"{prompt_str}\" (정답={cls_name}) "
            f"| Helix VQ#{vq_id:02d} IoU={h_iou:.2f} | TF IoU={t_iou:.2f}"
        )
        g1 = render_prob_grid_as_ascii(s.target_occupancy).splitlines()
        g2 = render_prob_grid_as_ascii(h_prob).splitlines()
        g3 = render_prob_grid_as_ascii(t_prob).splitlines()
        lines.append(f"  {'[Canonical Target]':26s}   {'[Helix Word->ASCII]':26s}   {'[TF Word->ASCII]':26s}")
        for l1, l2, l3 in zip(g1, g2, g3):
            lines.append(f"  {l1}   {l2}   {l3}")
        lines.append("")
        if len(gallery_data["word_to_ascii"]) < 4:  # type: ignore[arg-type]
            gallery_data["word_to_ascii"].append({  # type: ignore[union-attr]
                "class": cls_name,
                "prompt": prompt_str,
                "helix_iou": round(h_iou, 3),
                "tf_iou": round(t_iou, 3),
                "vq_code": vq_id,
                "target_occ": s.target_occupancy,
                "helix_prob": h_prob,
                "tf_prob": t_prob,
            })
        if len(seen_w) >= len(ASCII_CLASSES):
            break

    # 3) 3계단 40% 절반 대형 가림 빈칸 복원(Masked Inpainting) 갤러리 (4개 대표 사물)
    seen_inp = set()
    for s in bundle.test:
        if s.subtype != "stage3_masked_inpainting" or s.label in seen_inp:
            continue
        seen_inp.add(s.label)
        b = collate_batch([s], "ascii_multimodal", device)
        ho = helix_model(b)
        to = tf_model(b)
        h_prob = ho["recon_occupancy"][0].detach().cpu().tolist()  # type: ignore[index]
        t_prob = to["recon_occupancy"][0].detach().cpu().tolist()  # type: ignore[index]
        h_pred = ASCII_CLASSES[int(ho["logits"].argmax(dim=-1)[0].item())]  # type: ignore[union-attr]
        t_pred = ASCII_CLASSES[int(to["logits"].argmax(dim=-1)[0].item())]  # type: ignore[union-attr]
        h_iou = _binary_iou_2d(ho["recon_occupancy"][0], b["target_occupancy"][0])  # type: ignore[index]
        t_iou = _binary_iou_2d(to["recon_occupancy"][0], b["target_occupancy"][0])  # type: ignore[index]
        vq_id = int(ho["vq_code_id"][0].item())  # type: ignore[index]
        cls_name = ASCII_CLASSES[s.label]
        from ..tasks.ascii_ladder import ALL_ASCII_CHARS
        in_grid = [[ALL_ASCII_CHARS[cid] for cid in row] for row in s.ascii_char_ids]
        g1 = format_ascii_grid(in_grid).splitlines()
        g2 = render_prob_grid_as_ascii(h_prob).splitlines()
        g3 = render_prob_grid_as_ascii(t_prob).splitlines()
        lines.append(
            f"[Stage 3: 40% Masked Inpainting] 정답={cls_name} | Helix 예측={h_pred} (VQ#{vq_id:02d}, IoU={h_iou:.2f}) "
            f"| TF 예측={t_pred} (IoU={t_iou:.2f})"
        )
        lines.append(f"  {'[40% Erased OOD Input]':26s}   {'[Helix Inpainted 24x24]':26s}   {'[TF Inpainted 24x24]':26s}")
        for l1, l2, l3 in zip(g1, g2, g3):
            lines.append(f"  {l1}   {l2}   {l3}")
        lines.append("")
        if len(seen_inp) >= 4:
            break

    return "\n".join(lines), gallery_data


def run_phase5b_ascii_ladder_suite(
    n_samples: int = 2400,
    helix_epochs: int = 48,
    tf_epochs: int = 120,
    batch_size: int = 48,
    seed: int = 42,
    device: Optional[torch.device] = None,
    save_dir: Optional[Path] = None,
    log_fn: Optional[Callable[[str], None]] = print,
) -> Dict[str, object]:
    """Phase 5-B (Helix v6.1-AsciiLadder) 완결 평가 스위트 실행."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t_all = time.time()
    bundle = build_benchmark_v1("task_s", n_samples=n_samples, seed=seed)
    shuf_bundle = make_shuffle_control(bundle, seed=seed + 555)
    assert bundle.vocab is not None

    train_d = collate_batch(bundle.train, "ascii_multimodal", device)
    val_d = collate_batch(bundle.val, "ascii_multimodal", device)
    test_d = collate_batch(bundle.test, "ascii_multimodal", device)
    shuf_train_d = collate_batch(shuf_bundle.train, "ascii_multimodal", device)
    val_subs = [s.subtype for s in bundle.val]
    test_subs = [s.subtype for s in bundle.test]

    if log_fn:
        log_fn(
            f"[Phase 5-B Task S (ascii_ladder)] device={device} | N={n_samples} "
            f"(tr={len(bundle.train)} / val={len(bundle.val)} / OOD_test={len(bundle.test)}) "
            f"| classes={len(bundle.classes)} | vocab={len(bundle.vocab)} | Helix {helix_epochs}ep vs TF {tf_epochs}ep"
        )

    # 1) Helix v6.1-AsciiLadder (0% Attention / 0% Softmax!)
    set_seed(seed)
    helix = CoordSpaceModel(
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
    assert not helix.has_attention_substrate(), "어텐션 0% 원칙 위반!"
    h_params = helix.count_parameters()

    # 2) 동급 이상 파라미터 ViT + Text SmallAsciiTransformer (Helix 382k보다 +24k 더 큰 406k!)
    set_seed(seed)
    tf = SmallAsciiTransformer(
        vocab_size=len(bundle.vocab),
        num_classes=len(bundle.classes),
        num_ascii_chars=NUM_ASCII_CHARS,
        d_model=96,
        nhead=4,
        num_layers=3,
        dim_feedforward=384,
        max_toks=max(16, bundle.max_len + 2),
    ).to(device)
    tf_params = tf.count_parameters()
    if log_fn:
        log_fn(
            f"  [파라미터 공정성 확인] Helix v6.1-AsciiLadder (0% Attn) = {h_params:,}p "
            f"vs SmallAsciiTransformer = {tf_params:,}p (TF가 {tf_params - h_params:+,}p 큼!)"
        )

    # Stage M0 자모·단어 자기지도 워밍업 (정답 라벨 0%!)
    uniq_jamo = _extract_unique_train_jamo(bundle)
    m0_info = helix.run_stage_m0(device=device, unique_jamo_ids=uniq_jamo, steps_a=220, steps_b=180)
    if log_fn and m0_info:
        log_fn(f"  [Stage M0 자모·단어 0-라벨 워밍업] {m0_info}")

    # === Part A: 1:1 엄격 OOD 대결 ===
    if log_fn:
        log_fn(f"\n[Part A-1] Helix v6.1-AsciiLadder (0% Attn · SelfAwareGrokking · {helix_epochs}ep) 학습 시작...")
    helix_res = _train_ascii_model(
        model=helix,
        train_data=train_d,
        val_data=val_d,
        val_subtypes=val_subs,
        test_data=test_d,
        test_subtypes=test_subs,
        epochs=helix_epochs,
        batch_size=batch_size,
        lr=2.4e-3,
        seed=seed,
        label_name="Helix-v6.1",
        use_self_aware_grokking=True,
        log_fn=log_fn,
    )
    helix_res["params"] = h_params
    helix_res["attention_free"] = not helix.has_attention_substrate()

    # 잡음 내성(0.0 -> 0.3 -> 0.6)
    h_noise = {}
    for ns in (0.0, 0.3, 0.6):
        h_noise[str(ns)] = float(_eval_ascii_model(helix, test_d, test_subs, noise_std=ns)["accuracy"])
    helix_res["noise_resilience"] = h_noise

    if log_fn:
        log_fn(f"\n[Part A-2] SmallAsciiTransformer ({tf_params:,}p · {tf_epochs}ep 장기 대조) 학습 시작...")
    tf_res = _train_ascii_model(
        model=tf,
        train_data=train_d,
        val_data=val_d,
        val_subtypes=val_subs,
        test_data=test_d,
        test_subtypes=test_subs,
        epochs=tf_epochs,
        batch_size=batch_size,
        lr=1.5e-3,
        seed=seed,
        label_name="Ascii-TF",
        use_self_aware_grokking=False,
        log_fn=log_fn,
    )
    tf_res["params"] = tf_params
    t_noise = {}
    for ns in (0.0, 0.3, 0.6):
        t_noise[str(ns)] = float(_eval_ascii_model(tf, test_d, test_subs, noise_std=ns)["accuracy"])
    tf_res["noise_resilience"] = t_noise

    shuf_epochs = min(24, helix_epochs)
    if log_fn:
        log_fn(f"\n[Part A-3] Shuffled Control (셔플 대조군 · {shuf_epochs}ep) 학습 시작...")
    set_seed(seed + 99)
    shuf_model = CoordSpaceModel(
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
    shuf_res = _train_ascii_model(
        model=shuf_model,
        train_data=shuf_train_d,
        val_data=val_d,
        val_subtypes=val_subs,
        test_data=test_d,
        test_subtypes=test_subs,
        epochs=shuf_epochs,
        batch_size=batch_size,
        lr=2.4e-3,
        seed=seed + 99,
        label_name="Shuffled",
        use_self_aware_grokking=False,
        log_fn=log_fn,
    )

    # === Part B: NH 166 10대 장기 제거 탐침 ===
    if log_fn:
        log_fn("\n[Part B] NH 166 10대 장기 제거 탐침 (MolecularPhase & 3대 신규 메커니즘 정직 감사)...")
    base_acc = float(helix_res["test_acc"])
    ablate_keys = (
        "no_ascii_stream",
        "no_text_stream",
        "no_wave_field",
        "no_molecular_phase",
        "no_multiscale_condense",
        "no_covering_gate",
        "no_ortho_decomp",
        "no_raft_quorum",
        "no_topo_homology",
        "no_codebook",
    )
    nh_abl: Dict[str, Dict[str, float]] = {}
    for ak in ablate_keys:
        ev_a = _eval_ascii_model(helix, test_d, test_subs, ablate=ak)
        acc_a = float(ev_a["accuracy"])
        delta = round(base_acc - acc_a, 4)
        nh_abl[ak] = {
            "ablated_acc": round(acc_a, 4),
            "contribution_delta": delta,
            "ascii_iou": float(ev_a["ascii_recon_iou"]),
            "word_iou": float(ev_a["word_to_ascii_iou"]),
        }
        if log_fn:
            log_fn(f"  - {ak:24s}: acc={acc_a:.4f} (Δ={delta:+.4f}) | ascIoU={ev_a['ascii_recon_iou']:.3f} w2aIoU={ev_a['word_to_ascii_iou']:.3f}")

    # === Part C: 3대 신규 수학 메커니즘 + 3계단 40% 빈칸 복원 전용 스트레스 테스트 ===
    if log_fn:
        log_fn("\n[Part C] 전용 스트레스 감사 (C1 거시 커버링/조기종료/D193 | C2 직교불변 | C3 Raft 비잔틴 | C4 3계단 40% 빈칸 복원)...")
    c1_res = _run_test_c1_covering_and_early_exit(helix, tf, bundle.vocab, test_d, test_subs, device)
    c2_res = _run_test_c2_orthogonal_invariance(helix, bundle.vocab, device)
    c3_res = _run_test_c3_raft_byzantine_recovery(helix, test_d, test_subs, fault_scale=5.0)
    c4_res = _run_test_c4_stage3_inpainting(helix, tf, bundle.vocab, device)
    if log_fn:
        log_fn(
            f"  [C1 Macro Covering] Clean={c1_res['mean_cov_known_clean']:.3f} | OOD-Occ={c1_res['mean_cov_ood_occluded']:.3f} "
            f"| Unknown={c1_res['mean_cov_unknown_scribble']:.3f} | PureCov AUROC={c1_res['helix_pure_cov_auroc_vs_clean']:.3f} "
            f"| Combined AUROC Helix={c1_res['helix_scribble_auroc_vs_clean']:.3f} vs TF={c1_res['tf_scribble_auroc_vs_clean']:.3f} "
            f"| EarlyExit skip={c1_res['early_exit_skip_rate']*100:.1f}% (Δacc={c1_res['early_exit_acc_delta']:+.4f})"
        )
        log_fn(
            f"  [C2 Ortho DoF] dof_ratio(Train/Unseen)={c2_res['dof_ratio_train_charset']:.3f}/{c2_res['dof_ratio_unseen_charset']:.3f} "
            f"| pure_cos={c2_res['h_pure_cross_charset_cos']:.3f} vs nuis_cos={c2_res['h_nuis_cross_charset_cos']:.3f} "
            f"| latent_cos ON={c2_res['final_latent_cos_ortho_on']:.3f} vs OFF={c2_res['final_latent_cos_ortho_off']:.3f} "
            f"(gain={c2_res['invariance_gain']:+.4f})"
        )
        log_fn(
            f"  [C3 Raft Byzantine (5x)] Mean Fault Acc: Raft-ON={c3_res['mean_fault_raft_on']:.4f} "
            f"vs Raft-OFF={c3_res['mean_fault_raft_off']:.4f} (회복 이득={c3_res['mean_recovery_gain']:+.4f}!)"
        )
        log_fn(
            f"  [C4 Stage-3 {c4_res['mean_erased_stroke_fraction']*100:.1f}% Masked Inpainting] "
            f"Helix acc={c4_res['helix']['inpaint_acc']:.3f} fullIoU={c4_res['helix']['full_24x24_iou']:.3f} "
            f"erasedRecall={c4_res['helix']['erased_zone_recall']:.3f} | "
            f"TF acc={c4_res['ascii_transformer']['inpaint_acc']:.3f} fullIoU={c4_res['ascii_transformer']['full_24x24_iou']:.3f} "
            f"erasedRecall={c4_res['ascii_transformer']['erased_zone_recall']:.3f}"
        )

    # === Part D: 실제 24×24 아스키 아트 갤러리 ===
    gallery_txt, gallery_data = _generate_ascii_gallery_report(helix, tf, bundle, device)

    report: Dict[str, object] = {
        "suite": "helix_v6_1_1_ascii_mastery_phase5b",
        "device": str(device),
        "n_samples": n_samples,
        "seed": seed,
        "elapsed_total_sec": round(time.time() - t_all, 1),
        "classes": list(bundle.classes),
        "helix_v6_1": helix_res,
        "ascii_transformer": tf_res,
        "shuffled_control": shuf_res,
        "nh166_ablations": nh_abl,
        "test_c1_covering_early_exit": c1_res,
        "test_c2_orthogonal_invariance": c2_res,
        "test_c3_raft_byzantine": c3_res,
        "test_c4_stage3_inpainting": c4_res,
        "gallery_preview": gallery_data,
    }

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        # gallery_preview는 대시보드 시각화용으로 별도 저장해 summary JSON을 경량화
        summary_out = {k: v for k, v in report.items() if k != "gallery_preview"}
        (save_dir / "phase5b_ascii_ladder_summary.json").write_text(
            json.dumps(summary_out, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (save_dir / "ascii_art_gallery.txt").write_text(gallery_txt, encoding="utf-8")

    return report
