"""Helix v3.0 평가·학습 하네스: 하향 분해↔재조립 손실 · 래칫 원자 승격 · NH 166 부품 제거 탐침 · D91 실패 결 진단.

v2.2.1 대비 핵심 업그레이드:
  1. 정답 라벨 0% 자기지도 재조립 손실(reassembly_weight=0.25)로 하향 분해 -> 역순 상향 재조립 루프 학습.
  2. 학습 중간 체크포인트에서 모델 스스로 발견한 덩어리 후보를 검증셋 래칫 게이트(D169)로 심사·승격!
  3. 시아 NH 166 부품 제거 탐침(추론 시 1초 이내): 물리·임베딩·작업공간·경로위상·분해재조립 각 장기의
     실제 정확도 기여도(Δacc)를 정직하게 자동 계측!
  4. 다미 D91 실패 결 진단: 통합 막힘(blocked_by_fusion) 및 오답 집중도(wrong_top_share) 계측.
  5. FAST_CPU_MODE 지원: GPU 할당량 소진 날에도 Colab CPU에서 10~15분 내 핵심 검증 완료.
"""

from __future__ import annotations

import copy
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..baselines.neural import SmallMLPBaseline, SmallTransformerBaseline
from ..baselines.simple import evaluate_simple_baselines
from ..engine.hippocampus import HippocampalMemoryBank
from ..engine.model import CoordSpaceModel
from ..engine.state import check_axioms
from ..jamo import encode_tokens_to_jamo_ids
from ..tasks.episodic_memory import TEST_NOVEL_ENTITIES, generate_oneshot_stream_trials
from ..tasks.harness import (
    MAX_SYLLABLES_PER_WORD,
    BenchmarkBundle,
    build_benchmark_v1,
    make_shuffle_control,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    m = sum(vals) / len(vals)
    var = sum((v - m) ** 2 for v in vals) / len(vals)
    return round(m, 4), round(math.sqrt(var), 4)


def _pearson_abs(x: torch.Tensor, y: torch.Tensor) -> float:
    xc = x - x.mean()
    yc = y - y.mean()
    denom = torch.sqrt((xc ** 2).sum() * (yc ** 2).sum())
    if float(denom.item()) < 1e-8:
        return 0.0
    return abs(float(((xc * yc).sum() / denom).item()))


def _find_text_query_idx(tokens: Sequence[str]) -> int:
    for i, t in enumerate(tokens):
        if t == "[MASK]":
            return i
    for i in range(len(tokens) - 1):
        if tokens[i] == ":" and i + 1 < len(tokens):
            return i + 1
    return max(0, len(tokens) - 1)


def _extract_unique_train_jamo(bundle: BenchmarkBundle) -> Optional[torch.Tensor]:
    """학습 분할(bundle.train)의 고유 단어 자모 슬롯만 추출(테스트/라벨 누수 0%)."""
    if bundle.modality not in ("text", "episodic", "multimodal", "ascii_multimodal"):
        return None
    seen = {}
    if bundle.modality in ("episodic", "multimodal"):
        for s in bundle.train:
            for turn_toks, turn_jamo in zip(s.support_turns, s.support_jamo_ids):
                for tok, slots in zip(turn_toks, turn_jamo):
                    if tok not in seen:
                        seen[tok] = slots
            for tok, slots in zip(s.query_tokens, s.query_jamo_ids):
                if tok not in seen:
                    seen[tok] = slots
    else:
        for s in bundle.train:
            s_jamo = getattr(s, "jamo_ids", None)
            if s_jamo is None:
                s_jamo = encode_tokens_to_jamo_ids(s.tokens, max_syllables=MAX_SYLLABLES_PER_WORD)
            for tok, slots in zip(s.tokens, s_jamo):
                if tok not in seen:
                    seen[tok] = slots
    if not seen:
        return None
    return torch.tensor(list(seen.values()), dtype=torch.long)


def collate_batch(
    samples: Sequence[object],
    modality: str,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    B = len(samples)
    if modality == "text":
        max_len = max(len(s.token_ids) for s in samples)
        token_ids = torch.zeros((B, max_len), dtype=torch.long)
        jamo_ids = torch.zeros((B, max_len, MAX_SYLLABLES_PER_WORD, 3), dtype=torch.long)
        query_mask = torch.zeros((B, max_len), dtype=torch.float32)
        labels = torch.zeros(B, dtype=torch.long)
        has_scalar = any(getattr(s, "target_scalar", None) is not None for s in samples)
        target_scalar = torch.zeros(B, dtype=torch.float32)

        for i, s in enumerate(samples):
            L = len(s.token_ids)
            token_ids[i, :L] = torch.tensor(s.token_ids, dtype=torch.long)
            s_jamo = getattr(s, "jamo_ids", None)
            if s_jamo is None:
                s_jamo = encode_tokens_to_jamo_ids(s.tokens, max_syllables=MAX_SYLLABLES_PER_WORD)
            jamo_ids[i, :L] = torch.tensor(s_jamo, dtype=torch.long)
            q_idx = _find_text_query_idx(s.tokens)
            query_mask[i, q_idx] = 1.0
            labels[i] = s.label
            if has_scalar and getattr(s, "target_scalar", None) is not None:
                target_scalar[i] = float(s.target_scalar)

        out = {
            "token_ids": token_ids.to(device),
            "jamo_ids": jamo_ids.to(device),
            "query_mask": query_mask.to(device),
            "labels": labels.to(device),
        }
        if has_scalar:
            out["target_scalar"] = target_scalar.to(device)
        return out

    if modality == "episodic":
        max_m = max(len(s.support_token_ids) for s in samples)
        max_ls = max(len(t) for s in samples for t in s.support_token_ids)
        max_lq = max(len(s.query_token_ids) for s in samples)
        max_flat = max(len(s.token_ids) for s in samples)

        sup_tok = torch.zeros((B, max_m, max_ls), dtype=torch.long)
        sup_jamo = torch.zeros((B, max_m, max_ls, MAX_SYLLABLES_PER_WORD, 3), dtype=torch.long)
        sup_valid = torch.zeros((B, max_m), dtype=torch.bool)
        qry_tok = torch.zeros((B, max_lq), dtype=torch.long)
        qry_jamo = torch.zeros((B, max_lq, MAX_SYLLABLES_PER_WORD, 3), dtype=torch.long)
        flat_tok = torch.zeros((B, max_flat), dtype=torch.long)
        labels = torch.zeros(B, dtype=torch.long)

        for i, s in enumerate(samples):
            for j, (t_ids, t_jamo) in enumerate(zip(s.support_token_ids, s.support_jamo_ids)):
                Lt = len(t_ids)
                sup_tok[i, j, :Lt] = torch.tensor(t_ids, dtype=torch.long)
                sup_jamo[i, j, :Lt] = torch.tensor(t_jamo, dtype=torch.long)
                sup_valid[i, j] = True
            Lq = len(s.query_token_ids)
            qry_tok[i, :Lq] = torch.tensor(s.query_token_ids, dtype=torch.long)
            qry_jamo[i, :Lq] = torch.tensor(s.query_jamo_ids, dtype=torch.long)
            Lf = len(s.token_ids)
            flat_tok[i, :Lf] = torch.tensor(s.token_ids, dtype=torch.long)
            labels[i] = s.label

        return {
            "support_token_ids": sup_tok.to(device),
            "support_jamo_ids": sup_jamo.to(device),
            "support_valid": sup_valid.to(device),
            "query_token_ids": qry_tok.to(device),
            "query_jamo_ids": qry_jamo.to(device),
            "flat_token_ids": flat_tok.to(device),
            "labels": labels.to(device),
        }

    if modality == "multimodal":
        max_m = max(len(s.support_token_ids) for s in samples)
        max_ls = max(len(t) for s in samples for t in s.support_token_ids)
        max_lq = max(len(s.query_token_ids) for s in samples)
        max_flat = max(len(s.token_ids) for s in samples)

        sup_tok = torch.zeros((B, max_m, max_ls), dtype=torch.long)
        sup_jamo = torch.zeros((B, max_m, max_ls, MAX_SYLLABLES_PER_WORD, 3), dtype=torch.long)
        sup_views = torch.zeros((B, max_m, 3, 7, 10, 10), dtype=torch.float32)
        sup_has_v = torch.zeros((B, max_m), dtype=torch.bool)
        sup_modal = torch.ones((B, max_m), dtype=torch.long)
        sup_vis_lbl = torch.full((B, max_m), -1, dtype=torch.long)
        sup_valid = torch.zeros((B, max_m), dtype=torch.bool)
        qry_tok = torch.zeros((B, max_lq), dtype=torch.long)
        qry_jamo = torch.zeros((B, max_lq, MAX_SYLLABLES_PER_WORD, 3), dtype=torch.long)
        q_iv = torch.zeros((B, 3, 7, 10, 10), dtype=torch.float32)
        q_it = torch.zeros((B, 3, 4, 10, 10), dtype=torch.float32)
        q_fv = torch.zeros((B, 3, 4, 10, 10), dtype=torch.float32)
        flat_tok = torch.zeros((B, max_flat), dtype=torch.long)
        labels = torch.zeros(B, dtype=torch.long)

        for i, s in enumerate(samples):
            v_lbls = getattr(s, "support_vis_labels", [-1] * len(s.support_token_ids))
            for j, (t_ids, t_jamo, t_v, has_v, m_id, v_lbl) in enumerate(
                zip(
                    s.support_token_ids,
                    s.support_jamo_ids,
                    s.support_views,
                    s.support_has_vision,
                    s.support_modal_ids,
                    v_lbls,
                )
            ):
                Lt = len(t_ids)
                sup_tok[i, j, :Lt] = torch.tensor(t_ids, dtype=torch.long)
                sup_jamo[i, j, :Lt] = torch.tensor(t_jamo, dtype=torch.long)
                if has_v:
                    sup_views[i, j] = torch.tensor(t_v, dtype=torch.float32)
                sup_has_v[i, j] = bool(has_v)
                sup_modal[i, j] = int(m_id)
                sup_vis_lbl[i, j] = int(v_lbl)
                sup_valid[i, j] = True
            Lq = len(s.query_token_ids)
            qry_tok[i, :Lq] = torch.tensor(s.query_token_ids, dtype=torch.long)
            qry_jamo[i, :Lq] = torch.tensor(s.query_jamo_ids, dtype=torch.long)
            q_iv[i] = torch.tensor(s.query_init_views, dtype=torch.float32)
            q_it[i] = torch.tensor(s.query_init_target, dtype=torch.float32)
            q_fv[i] = torch.tensor(s.query_future_views, dtype=torch.float32)
            Lf = len(s.token_ids)
            flat_tok[i, :Lf] = torch.tensor(s.token_ids, dtype=torch.long)
            labels[i] = s.label

        return {
            "support_token_ids": sup_tok.to(device),
            "support_jamo_ids": sup_jamo.to(device),
            "support_views": sup_views.to(device),
            "support_has_vision": sup_has_v.to(device),
            "support_modal_ids": sup_modal.to(device),
            "support_vis_labels": sup_vis_lbl.to(device),
            "support_valid": sup_valid.to(device),
            "query_token_ids": qry_tok.to(device),
            "query_jamo_ids": qry_jamo.to(device),
            "init_views": q_iv.to(device),
            "init_target": q_it.to(device),
            "future_views": q_fv.to(device),
            "flat_token_ids": flat_tok.to(device),
            "labels": labels.to(device),
        }

    if modality == "ascii_multimodal":
        max_len = max(len(s.token_ids) for s in samples)
        token_ids = torch.zeros((B, max_len), dtype=torch.long)
        jamo_ids = torch.zeros((B, max_len, MAX_SYLLABLES_PER_WORD, 3), dtype=torch.long)
        query_mask = torch.zeros((B, max_len), dtype=torch.float32)
        ascii_char_ids = torch.zeros((B, 24, 24), dtype=torch.long)
        ascii_ink_feats = torch.zeros((B, 5, 24, 24), dtype=torch.float32)
        has_ascii = torch.zeros(B, dtype=torch.bool)
        scope_target = torch.zeros(B, dtype=torch.long)
        target_occ = torch.zeros((B, 24, 24), dtype=torch.float32)
        labels = torch.zeros(B, dtype=torch.long)

        for i, s in enumerate(samples):
            L = len(s.token_ids)
            token_ids[i, :L] = torch.tensor(s.token_ids, dtype=torch.long)
            jamo_ids[i, :L] = torch.tensor(s.jamo_ids, dtype=torch.long)
            # v6.1.1 핵심 버그 수정: ':' 바로 뒤 첫 단어(미학습 수식어)에 100% 고정하던 query_mask를
            # 문장 전체 유효 토큰 균등 분배(1/L)로 전환 -> Transformer의 전체 평균 풀링과 100% 공정!
            query_mask[i, :L] = 1.0 / float(max(1, L))
            ascii_char_ids[i] = torch.tensor(s.ascii_char_ids, dtype=torch.long)
            ascii_ink_feats[i] = torch.tensor(s.ascii_ink_feats, dtype=torch.float32)
            has_ascii[i] = bool(s.has_ascii)
            scope_target[i] = int(s.scope_target)
            target_occ[i] = torch.tensor(s.target_occupancy, dtype=torch.float32)
            labels[i] = int(s.label)

        return {
            "token_ids": token_ids.to(device),
            "jamo_ids": jamo_ids.to(device),
            "query_mask": query_mask.to(device),
            "ascii_char_ids": ascii_char_ids.to(device),
            "ascii_ink_feats": ascii_ink_feats.to(device),
            "has_ascii": has_ascii.to(device),
            "scope_target": scope_target.to(device),
            "target_occupancy": target_occ.to(device),
            "labels": labels.to(device),
        }

    if modality == "vision":
        init_views = torch.tensor([s.init_views for s in samples], dtype=torch.float32)
        init_target = torch.tensor([s.init_target for s in samples], dtype=torch.float32)
        future_views = torch.tensor([s.future_views for s in samples], dtype=torch.float32)
        labels = torch.tensor([s.label for s in samples], dtype=torch.long)
        target_pos = torch.tensor([s.target_pos for s in samples], dtype=torch.float32)
        return {
            "init_views": init_views.to(device),
            "init_target": init_target.to(device),
            "future_views": future_views.to(device),
            "labels": labels.to(device),
            "target_pos": target_pos.to(device),
        }

    max_n = max(len(s.objects) for s in samples)
    type_ids = torch.zeros((B, max_n), dtype=torch.long)
    pos_xyz = torch.zeros((B, max_n, 3), dtype=torch.float32)
    vel_xyz = torch.zeros((B, max_n, 3), dtype=torch.float32)
    props = torch.zeros((B, max_n, 4), dtype=torch.float32)
    labels = torch.zeros(B, dtype=torch.long)
    target_pos = torch.zeros((B, 3), dtype=torch.float32)

    for i, s in enumerate(samples):
        for j, obj in enumerate(s.objects):
            type_ids[i, j] = int(obj["type_id"])
            pos_xyz[i, j] = torch.tensor(obj["pos"], dtype=torch.float32)
            vel_xyz[i, j] = torch.tensor(obj["vel"], dtype=torch.float32)
            props[i, j] = torch.tensor(
                [obj["mass"], obj["is_heavy"], obj["is_inside"], obj["is_query"]],
                dtype=torch.float32,
            )
        labels[i] = s.label
        target_pos[i] = torch.tensor(s.target_pos, dtype=torch.float32)

    return {
        "type_ids": type_ids.to(device),
        "pos_xyz": pos_xyz.to(device),
        "vel_xyz": vel_xyz.to(device),
        "props": props.to(device),
        "labels": labels.to(device),
        "target_pos": target_pos.to(device),
    }


def _slice_tensor_dict(data: Dict[str, torch.Tensor], idx: torch.Tensor) -> Dict[str, torch.Tensor]:
    return {k: v[idx] for k, v in data.items()}


@torch.no_grad()
def evaluate_tensors(
    model: nn.Module,
    data: Dict[str, torch.Tensor],
    modality: str,
    batch_size: int = 128,
    noise_std: float = 0.0,
    ablate: Optional[str] = None,
) -> Dict[str, object]:
    model.eval()
    n_total = int(data["labels"].size(0))
    correct = 0
    phys_correct = 0
    emb_correct = 0
    blocked_by_fusion = 0
    has_phys_head = False
    has_emb_head = False
    pos_err_sum = 0.0
    axioms_ok = True
    first_snapshot = None

    ext_int_sum = 0.0
    bonds_per_atom_sum = 0.0
    phase_align_sum = 0.0
    disc_sum = 0.0
    reasm_err_sum = 0.0
    surprise_sum = 0.0
    solo_escape_sum = 0.0
    ws_agree_sum = 0.0
    trust_phys_sum = 0.0
    trust_emb_sum = 0.0
    wave_agree_sum = 0.0
    int_gate_sum = 0.0
    int_metric_sum = 0.0
    div_curl_sum = 0.0
    wave_vac_sum = 0.0
    wave_pk_sum = 0.0
    wave_batches = 0
    init_mse_sum = 0.0
    fut_mse_sum = 0.0
    init_iou_sum = 0.0
    fut_iou_sum = 0.0
    perp_sum = 0.0
    hp_write_sum = 0.0
    hp_sup_sum = 0.0
    hp_surv_sum = 0.0
    hp_ptr_sum = 0.0
    view_batches = 0
    vq_batches = 0
    hippo_batches = 0
    state_batches = 0
    fusion_batches = 0
    decomp_batches = 0
    int_batches = 0
    first_vision_snap = None

    wrong_preds: Counter = Counter()
    qpos_all: List[torch.Tensor] = []
    scalar_all: List[torch.Tensor] = []
    is_helix = isinstance(model, CoordSpaceModel)

    for start in range(0, n_total, batch_size):
        end = min(n_total, start + batch_size)
        batch = {k: v[start:end] for k, v in data.items()}
        out = model(batch, noise_std=noise_std, ablate=ablate) if is_helix else model(batch, noise_std=noise_std)
        preds = out["logits"].argmax(dim=-1)
        labels = batch["labels"]
        is_right = preds == labels
        correct += int(is_right.sum().item())

        wrong_mask = ~is_right
        if bool(wrong_mask.any().item()):
            for wp in preds[wrong_mask].detach().cpu().tolist():
                wrong_preds[int(wp)] += 1

        p_right = None
        e_right = None
        if "logits_phys" in out:
            has_phys_head = True
            p_right = out["logits_phys"].argmax(dim=-1) == labels
            phys_correct += int(p_right.sum().item())
        if "logits_emb" in out:
            has_emb_head = True
            e_right = out["logits_emb"].argmax(dim=-1) == labels
            emb_correct += int(e_right.sum().item())
        if p_right is not None and e_right is not None:
            # D91 막힘 진단: 기판 중 하나는 정답을 알았는데 통합 출력에서 놓친 표본
            blocked_by_fusion += int((wrong_mask & (p_right | e_right)).sum().item())

        if modality in ("physics", "vision") and "pred_pos" in out:
            pos_err_sum += float((out["pred_pos"] - batch["target_pos"]).abs().mean(dim=-1).sum().item())

        if modality == "vision" and "pred_future_views" in out and "recon_init_views" in out:
            p_init = out["recon_init_views"]
            t_init = batch["init_target"]
            p_fut = out["pred_future_views"]
            t_fut = batch["future_views"]
            init_mse_sum += float(F.mse_loss(p_init, t_init).item())
            fut_mse_sum += float(F.mse_loss(p_fut, t_fut).item())
            # 도트 점유 IoU (threshold=0.35)
            pi_b = p_init >= 0.35
            ti_b = t_init >= 0.35
            pf_b = p_fut >= 0.35
            tf_b = t_fut >= 0.35
            init_iou_sum += float((pi_b & ti_b).float().sum().item()) / max(1.0, float((pi_b | ti_b).float().sum().item()))
            fut_iou_sum += float((pf_b & tf_b).float().sum().item()) / max(1.0, float((pf_b | tf_b).float().sum().item()))
            view_batches += 1
            if first_vision_snap is None and ablate is None:
                first_vision_snap = {
                    "init_target": t_init[0].detach().cpu().tolist(),
                    "true_future": t_fut[0].detach().cpu().tolist(),
                    "pred_init": p_init[0].detach().cpu().tolist(),
                    "pred_future": p_fut[0].detach().cpu().tolist(),
                }

        if "codebook_perplexity" in out:
            perp_sum += float(out["codebook_perplexity"].item())
            vq_batches += 1
        if "hippo_p_write" in out:
            hp_write_sum += float(out["hippo_p_write"].item())
            hp_sup_sum += float(out["hippo_p_suppress"].item())
            hp_surv_sum += float(out["hippo_survival"].item())
            hp_ptr_sum += float(out["hippo_ptr_max"].item())
            hippo_batches += 1

        if "fusion_trust_phys" in out:
            trust_phys_sum += float(out["fusion_trust_phys"].item())
            trust_emb_sum += float(out["fusion_trust_emb"].item())
            wave_agree_sum += float(out["fusion_wave_agree"].item())
            if "ws_agree" in out:
                ws_agree_sum += float(out["ws_agree"].item())
            fusion_batches += 1

        if "reassembly_err" in out:
            reasm_err_sum += float(out["reassembly_err"].item())
            surprise_sum += float(out["surprise_mean"].item())
            if "solo_escape_rate" in out:
                solo_escape_sum += float(out["solo_escape_rate"].item())
            decomp_batches += 1

        if "integrator_gate" in out:
            int_gate_sum += float(out["integrator_gate"].item())
            int_metric_sum += float(out["integrator_metric"].item())
            if "triplane_div_curl" in out:
                div_curl_sum += float(out["triplane_div_curl"].item())
            int_batches += 1
        if "wave_vacuum_ratio" in out:
            wave_vac_sum += float(out["wave_vacuum_ratio"].item())
            wave_pk_sum += float(out["wave_mean_peak"].item())
            wave_batches += 1

        if "query_pos" in out and "target_scalar" in batch:
            qpos_all.append(out["query_pos"].detach().cpu())
            scalar_all.append(batch["target_scalar"].detach().cpu())

        if "state" in out:
            st = out["state"]
            ax = check_axioms(st)
            axioms_ok = axioms_ok and ax["all_ok"]

            ext_m = st.external_mask()
            if bool(ext_m.any().item()):
                ext_int_sum += float(st.intensity.squeeze(-1)[ext_m].mean().item())
                p_coh = st.phase_coherence_vs_self().squeeze(-1)[ext_m]
                phase_align_sum += float(p_coh.mean().item())
            valid_cnt = st.valid_mask.float().sum(dim=-1).clamp(min=1.0)
            strong_bonds = (st.bonds > 0.15).float().sum(dim=(1, 2)) / valid_cnt
            bonds_per_atom_sum += float(strong_bonds.mean().item())
            if "feedback_discrepancy" in out:
                disc_sum += float(out["feedback_discrepancy"].item())
            state_batches += 1

            if first_snapshot is None and ablate is None:
                first_snapshot = st.detach_summary(0)

    n_wrong = max(0, n_total - correct)
    wrong_top_share = (wrong_preds.most_common(1)[0][1] / n_wrong) if (n_wrong > 0 and wrong_preds) else 0.0

    metrics: Dict[str, object] = {
        "accuracy": correct / max(1, n_total),
        "axioms_ok": axioms_ok,
        "d91_wrong_top_share": round(wrong_top_share, 4),
    }
    if has_phys_head:
        metrics["phys_head_acc"] = round(phys_correct / max(1, n_total), 4)
    if has_emb_head:
        metrics["emb_head_acc"] = round(emb_correct / max(1, n_total), 4)
    if has_phys_head and has_emb_head:
        metrics["d91_blocked_by_fusion"] = round(blocked_by_fusion / max(1, n_total), 4)
    if modality in ("physics", "vision"):
        metrics["pos_mae"] = pos_err_sum / max(1, n_total)
    if view_batches > 0:
        metrics["init_view_mse"] = round(init_mse_sum / view_batches, 5)
        metrics["future_view_mse"] = round(fut_mse_sum / view_batches, 5)
        metrics["init_view_iou"] = round(init_iou_sum / view_batches, 4)
        metrics["future_view_iou"] = round(fut_iou_sum / view_batches, 4)
    if vq_batches > 0:
        metrics["codebook_perplexity"] = round(perp_sum / vq_batches, 2)
    if hippo_batches > 0:
        metrics["hippo_p_write"] = round(hp_write_sum / hippo_batches, 4)
        metrics["hippo_p_suppress"] = round(hp_sup_sum / hippo_batches, 4)
        metrics["hippo_survival"] = round(hp_surv_sum / hippo_batches, 4)
        metrics["hippo_ptr_max"] = round(hp_ptr_sum / hippo_batches, 4)
    if first_vision_snap is not None:
        metrics["vision_snapshot"] = first_vision_snap
    if state_batches > 0:
        metrics["mean_ext_intensity"] = round(ext_int_sum / state_batches, 4)
        metrics["mean_bonds_per_atom"] = round(bonds_per_atom_sum / state_batches, 4)
        metrics["mean_phase_vs_self"] = round(phase_align_sum / state_batches, 4)
        metrics["mean_feedback_discrepancy"] = round(disc_sum / state_batches, 4)
    if decomp_batches > 0:
        metrics["mean_reassembly_err"] = round(reasm_err_sum / decomp_batches, 4)
        metrics["mean_surprise"] = round(surprise_sum / decomp_batches, 4)
        metrics["mean_solo_escape"] = round(solo_escape_sum / decomp_batches, 4)
    if fusion_batches > 0:
        metrics["fusion_trust_phys"] = round(trust_phys_sum / fusion_batches, 4)
        metrics["fusion_trust_emb"] = round(trust_emb_sum / fusion_batches, 4)
        metrics["fusion_wave_agree"] = round(wave_agree_sum / fusion_batches, 4)
        metrics["ws_agree"] = round(ws_agree_sum / fusion_batches, 4)
    if int_batches > 0:
        metrics["integrator_gate"] = round(int_gate_sum / int_batches, 4)
        metrics["integrator_metric"] = round(int_metric_sum / int_batches, 4)
    if wave_batches > 0:
        metrics["wave_vacuum_ratio"] = round(wave_vac_sum / wave_batches, 4)
        metrics["wave_mean_peak"] = round(wave_pk_sum / wave_batches, 4)
        metrics["triplane_div_curl"] = round(div_curl_sum / int_batches, 4)
    if qpos_all and scalar_all:
        qp = torch.cat(qpos_all, dim=0)
        sc = torch.cat(scalar_all, dim=0)
        dist_self = torch.sqrt(((qp - 10.0) ** 2).sum(dim=-1) + 1e-6)
        corr_max = max(
            _pearson_abs(qp[:, 0], sc),
            _pearson_abs(qp[:, 1], sc),
            _pearson_abs(qp[:, 2], sc),
            _pearson_abs(dist_self, sc),
        )
        metrics["embodied_pos_corr"] = round(corr_max, 4)
    if first_snapshot is not None:
        metrics["sample_snapshot"] = first_snapshot
    return metrics


@torch.no_grad()
def evaluate_missing_xz_view(
    model: nn.Module,
    data: Dict[str, torch.Tensor],
    batch_size: int = 128,
) -> Dict[str, object]:
    """D17 가림면 시험: 입력 3면도 중 상면(XZ, index 2)을 통째로 0으로 가리고,
    보지 못한 상면(XZ)의 현재·미래 도트 복원 IoU와 사건 분류 정확도를 계측한다."""
    model.eval()
    n_total = int(data["labels"].size(0))
    correct = 0
    xz_init_inter = 0.0
    xz_init_union = 0.0
    xz_fut_inter = 0.0
    xz_fut_union = 0.0
    first_pred_fut = None
    is_helix = isinstance(model, CoordSpaceModel)

    for start in range(0, n_total, batch_size):
        end = min(n_total, start + batch_size)
        batch = {k: v[start:end] for k, v in data.items()}
        masked_views = batch["init_views"].clone()
        masked_views[:, 2] = 0.0  # 상면(XZ) 완전 차폐!
        batch_occ = dict(batch)
        batch_occ["init_views"] = masked_views

        out = model(batch_occ, noise_std=0.0, ablate=None) if is_helix else model(batch_occ, noise_std=0.0)
        preds = out["logits"].argmax(dim=-1)
        correct += int((preds == batch["labels"]).sum().item())

        if "recon_init_views" in out and "pred_future_views" in out:
            p_xz_i = out["recon_init_views"][:, 2] >= 0.35
            t_xz_i = batch["init_target"][:, 2] >= 0.35
            p_xz_f = out["pred_future_views"][:, 2] >= 0.35
            t_xz_f = batch["future_views"][:, 2] >= 0.35
            xz_init_inter += float((p_xz_i & t_xz_i).float().sum().item())
            xz_init_union += float((p_xz_i | t_xz_i).float().sum().item())
            xz_fut_inter += float((p_xz_f & t_xz_f).float().sum().item())
            xz_fut_union += float((p_xz_f | t_xz_f).float().sum().item())
            if first_pred_fut is None:
                first_pred_fut = out["pred_future_views"][0].detach().cpu().tolist()

    return {
        "missing_xz_acc": round(correct / max(1, n_total), 4),
        "missing_xz_init_iou": round(xz_init_inter / max(1.0, xz_init_union), 4),
        "missing_xz_future_iou": round(xz_fut_inter / max(1.0, xz_fut_union), 4),
        "first_pred_missing_xz_future": first_pred_fut,
    }


@torch.no_grad()
def run_nh166_component_probe(
    model: CoordSpaceModel,
    test_data: Dict[str, torch.Tensor],
    modality: str,
    full_acc: float,
    batch_size: int = 128,
) -> Dict[str, object]:
    """시아 NH 166 부품 제거 탐침: 학습 완료된 단일 몸에서 추론 시 부품 하나씩만 꺼 기여도(Δacc) 계측."""
    probes: Dict[str, Dict[str, float]] = {}
    modes = [
        "no_phys",
        "no_emb",
        "no_workspace",
        "no_wave_field",
        "no_wave_interference",
        "no_vacuum_threshold",
        "no_circuit_prop",
        "no_em",
        "no_gravity",
        "no_signal",
        "no_path_topo",
        "no_registers",
        "no_triplane",
        "no_seq_rule",
        "no_integrator",
        "no_codebook",
        "no_hippocampus",
        "no_scope_tag",
        "no_cancel_reconsol",
        "dense_key_no_dg",
        "no_decomp",
    ]
    has_hippo = getattr(model, "hippocampus", None) is not None
    has_vq = (getattr(model, "view_decoder", None) is not None or has_hippo) and getattr(model, "use_codebook", False)
    law_names = tuple(model.engine.enabled_law_names) if model.engine is not None else ()
    for mode in modes:
        if mode == "no_phys" and not model.use_embedding_space:
            continue
        if mode == "no_emb" and (not model.use_physics_space or not model.use_embedding_space):
            continue
        if mode == "no_workspace" and model.workspace is None:
            continue
        if mode in ("no_wave_field", "no_wave_interference", "no_vacuum_threshold") and ("wave_field" not in law_names):
            continue
        if mode in ("no_circuit_prop", "no_em") and ("em" not in law_names):
            continue
        if mode == "no_gravity" and ("gravity" not in law_names):
            continue
        if mode == "no_signal" and ("signal" not in law_names):
            continue
        if mode == "no_path_topo" and not model.use_physics_space:
            continue
        if mode == "no_decomp" and model.decomp_memory is None:
            continue
        if mode == "no_registers" and getattr(model, "n_registers", 0) <= 0:
            continue
        if mode == "no_triplane" and getattr(model, "triplane", None) is None:
            continue
        if mode == "no_seq_rule" and getattr(model, "seq_rule", None) is None:
            continue
        if mode == "no_integrator" and getattr(model, "pattern_integrator", None) is None:
            continue
        if mode == "no_codebook" and not has_vq:
            continue
        if mode in ("no_hippocampus", "no_scope_tag", "no_cancel_reconsol", "dense_key_no_dg") and not has_hippo:
            continue
        m = evaluate_tensors(model, test_data, modality, batch_size=batch_size, ablate=mode)
        acc = float(m["accuracy"])
        # contribution = full_acc - ablated_acc (양수일수록 그 부품이 실제로 점수를 올림!)
        probes[mode] = {
            "ablated_acc": round(acc, 4),
            "contribution": round(full_acc - acc, 4),
        }
    return {"full_acc": round(full_acc, 4), "probes": probes}


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    samples: Sequence[object],
    modality: str,
    device: torch.device,
    batch_size: int = 128,
    noise_std: float = 0.0,
) -> Dict[str, object]:
    data = collate_batch(samples, modality, device)
    return evaluate_tensors(model, data, modality, batch_size=batch_size, noise_std=noise_std)


def train_and_evaluate(
    model_or_factory: nn.Module | Callable[[], nn.Module],
    bundle: BenchmarkBundle,
    epochs: int = 36,
    batch_size: int = 128,
    lr: float = 2.5e-3,
    homeo_weight: float = 0.05,
    sub_aux_weight: float = 0.35,
    reassembly_weight: float = 0.25,
    enable_ratchet: bool = True,
    run_nh166: bool = True,
    seed: int = 42,
    device: Optional[torch.device] = None,
    cached_tensors: Optional[Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]] = None,
    unique_train_jamo: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, object], nn.Module]:
    """시드 선고정 -> Stage M0a/M0b(지형 초기화) -> 하향/상향 재조립 + 래칫 승격 -> NH 166 탐침 평가."""
    set_seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = (
        model_or_factory()
        if callable(model_or_factory) and not isinstance(model_or_factory, nn.Module)
        else model_or_factory
    )
    model = model.to(device)

    if cached_tensors is None:
        train_t = collate_batch(bundle.train, bundle.modality, device)
        val_t = collate_batch(bundle.val, bundle.modality, device)
        test_t = collate_batch(bundle.test, bundle.modality, device)
    else:
        train_t, val_t, test_t = cached_tensors

    if unique_train_jamo is None and bundle.modality in ("text", "episodic"):
        unique_train_jamo = _extract_unique_train_jamo(bundle)

    if bundle.vocab is None:
        id_to_token = None
    elif hasattr(bundle.vocab, "itos"):
        id_to_token = {i: tok for i, tok in enumerate(bundle.vocab.itos)}
    else:
        id_to_token = {v: k for k, v in bundle.vocab.items()}

    t0 = time.time()
    m0_info = None
    if hasattr(model, "run_stage_m0"):
        m0_info = model.run_stage_m0(
            device=device,
            unique_jamo_ids=unique_train_jamo,
            steps_a=250,
            steps_b=220,
            freeze_quarks=True,
            freeze_composer=(bundle.modality == "episodic"),
        )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_val = -1.0
    best_state = copy.deepcopy(model.state_dict())
    history: List[Dict[str, float]] = []

    n_train = int(train_t["labels"].size(0))
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    ratchet_epochs = {max(2, epochs // 3), max(4, (2 * epochs) // 3)}
    ratchet_tot_disc = 0
    ratchet_tot_prom = 0
    ratchet_tot_rej = 0
    ratchet_labels: List[str] = []

    # Helix v4.5.1: Task E 초반 VQ Warmup (연속 공간에서 8개 장소 군집 먼저 형성 후 코사인 EMA VQ 스냅!)
    use_vq_warmup = (
        bundle.modality == "episodic"
        and hasattr(model, "set_hippo_vq_active")
        and bool(getattr(model, "use_codebook", False))
        and epochs >= 8
    )
    vq_warmup_ep = max(3, min(5, epochs // 4)) if use_vq_warmup else 0

    for ep in range(1, epochs + 1):
        if use_vq_warmup:
            model.set_hippo_vq_active(ep > vq_warmup_ep)
            if ep == vq_warmup_ep + 1:
                best_val = -1.0  # Warmup 이후 실제 5비트 VQ 적용 체크포인트만 best로 선택!
        model.train()
        perm = torch.randperm(n_train, generator=gen, device=device)
        loss_acc = torch.zeros((), device=device)
        n_batches = 0

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            batch = _slice_tensor_dict(train_t, idx)
            optimizer.zero_grad(set_to_none=True)
            out = model(batch)
            loss = F.cross_entropy(out["logits"], batch["labels"])

            # 두 기판 독립 책임 손실 (승자독식 차단)
            if sub_aux_weight > 0.0 and "logits_phys" in out and "logits_emb" in out:
                loss = loss + sub_aux_weight * (
                    F.cross_entropy(out["logits_phys"], batch["labels"])
                    + F.cross_entropy(out["logits_emb"], batch["labels"])
                )

            # Helix v3.0: 하향 분해 -> 역순 상향 재조립 자기지도 오차 손실 (정답 라벨 0%)
            if reassembly_weight > 0.0 and "reassembly_loss" in out:
                loss = loss + reassembly_weight * out["reassembly_loss"]

            if bundle.modality == "physics" and "pred_pos" in out:
                pos_loss = F.smooth_l1_loss(out["pred_pos"] / 20.0, batch["target_pos"] / 20.0)
                loss = loss + 2.0 * pos_loss
            elif bundle.modality == "vision":
                if "pred_future_views" in out:
                    loss = loss + 4.0 * F.mse_loss(out["pred_future_views"], batch["future_views"])
                if "recon_init_views" in out:
                    loss = loss + 2.0 * F.mse_loss(out["recon_init_views"], batch["init_target"])
                if "pred_pos" in out:
                    loss = loss + 1.5 * F.smooth_l1_loss(out["pred_pos"] / 20.0, batch["target_pos"] / 20.0)
                if "vq_loss" in out:
                    loss = loss + 0.15 * out["vq_loss"]
            elif bundle.modality == "episodic":
                if "vq_loss" in out:
                    loss = loss + 0.15 * out["vq_loss"]
                if "mem_sparsity_loss" in out:
                    loss = loss + out["mem_sparsity_loss"]
            if "aux_loss" in out and homeo_weight > 0.0:
                loss = loss + homeo_weight * out["aux_loss"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            loss_acc = loss_acc + loss.detach()
            n_batches += 1

        scheduler.step()

        # Phase 3-A 자기 발견 래칫 원자 승격 (D27 + D166 곁가지 + D169 분리 검증셋 래칫 게이트)
        if (
            enable_ratchet
            and (not bundle.is_shuffled_control)
            and (ep in ratchet_epochs)
            and hasattr(model, "discover_and_ratchet_promote")
        ):
            r_info = model.discover_and_ratchet_promote(
                train_data=train_t,
                val_data=val_t,
                id_to_token=id_to_token,
                max_candidates=3,
                batch_size=batch_size,
            )
            ratchet_tot_disc += int(r_info["discovered"])
            ratchet_tot_prom += int(r_info["promoted"])
            ratchet_tot_rej += int(r_info["rejected"])
            ratchet_labels.extend(list(r_info["promoted_labels"]))

        val_m = evaluate_tensors(model, val_t, bundle.modality, batch_size=batch_size)
        val_acc = float(val_m["accuracy"])
        hist_row: Dict[str, float] = {
            "epoch": float(ep),
            "train_loss": round(float(loss_acc.item()) / max(1, n_batches), 4),
            "val_acc": round(val_acc, 4),
        }
        if bundle.modality == "episodic":
            if "hippo_p_write" in val_m:
                hist_row["val_p_write"] = float(val_m["hippo_p_write"])
            if "hippo_p_suppress" in val_m:
                hist_row["val_p_suppress"] = float(val_m["hippo_p_suppress"])
            if "codebook_perplexity" in val_m:
                hist_row["val_vq_perp"] = float(val_m["codebook_perplexity"])
            if "wave_vacuum_ratio" in val_m:
                hist_row["val_wave_vac"] = float(val_m["wave_vacuum_ratio"])
        history.append(hist_row)
        if (not use_vq_warmup or ep > vq_warmup_ep) and val_acc > best_val:
            best_val = val_acc
            best_state = copy.deepcopy(model.state_dict())

    if use_vq_warmup:
        model.set_hippo_vq_active(True)
    if not bundle.is_shuffled_control:
        model.load_state_dict(best_state)

    test_m = evaluate_tensors(model, test_t, bundle.modality, batch_size=batch_size)
    full_test_acc = float(test_m["accuracy"])

    # Phase 4 D17 가림면 시험 (상면 XZ 완전 차폐 복원)
    if bundle.modality == "vision" and not bundle.is_shuffled_control:
        occ_m = evaluate_missing_xz_view(model, test_t, batch_size=batch_size)
        test_m["missing_xz_acc"] = occ_m["missing_xz_acc"]
        test_m["missing_xz_init_iou"] = occ_m["missing_xz_init_iou"]
        test_m["missing_xz_future_iou"] = occ_m["missing_xz_future_iou"]
        if "vision_snapshot" in test_m and occ_m["first_pred_missing_xz_future"] is not None:
            vsnap = dict(test_m["vision_snapshot"])  # type: ignore[arg-type]
            vsnap["pred_missing_xz_future"] = occ_m["first_pred_missing_xz_future"]
            vsnap["meta_str"] = (
                f"acc={full_test_acc:.3f} | futIoU={test_m.get('future_view_iou', 0):.3f} | "
                f"D17_occXZ_acc={occ_m['missing_xz_acc']:.3f} | D17_occXZ_futIoU={occ_m['missing_xz_future_iou']:.3f}"
            )
            test_m["vision_snapshot"] = vsnap

    # 시아 NH 166 부품 제거 탐침 (추론 시 1초 이내, 재학습 없음)
    nh166_res = None
    if run_nh166 and isinstance(model, CoordSpaceModel) and not bundle.is_shuffled_control:
        nh166_res = run_nh166_component_probe(
            model=model,
            test_data=test_t,
            modality=bundle.modality,
            full_acc=full_test_acc,
            batch_size=batch_size,
        )

    elapsed = time.time() - t0

    result: Dict[str, object] = {
        "seed": seed,
        "params": model.count_parameters() if hasattr(model, "count_parameters") else 0,
        "best_val_acc": round(best_val, 4),
        "test_acc": round(full_test_acc, 4),
        "axioms_ok": bool(test_m["axioms_ok"]),
        "elapsed_sec": round(elapsed, 2),
        "eval_mode": "final_epoch_shuffle_control" if bundle.is_shuffled_control else "best_val_checkpoint",
        "history": history,
    }
    if m0_info is not None:
        result["stage_m0"] = m0_info
    if isinstance(model, CoordSpaceModel) and model.decomp_memory is not None:
        result["ratchet"] = {
            "discovered": ratchet_tot_disc,
            "promoted": ratchet_tot_prom,
            "rejected": ratchet_tot_rej,
            "active_slots": model.decomp_memory.num_promoted_atoms(),
            "promoted_labels": ratchet_labels[:8],
        }
    if nh166_res is not None:
        result["nh166_probe"] = nh166_res

    for key in (
        "pos_mae",
        "phys_head_acc",
        "emb_head_acc",
        "d91_blocked_by_fusion",
        "d91_wrong_top_share",
        "mean_ext_intensity",
        "mean_bonds_per_atom",
        "mean_phase_vs_self",
        "mean_feedback_discrepancy",
        "mean_reassembly_err",
        "mean_surprise",
        "mean_solo_escape",
        "fusion_trust_phys",
        "fusion_trust_emb",
        "fusion_wave_agree",
        "ws_agree",
        "integrator_gate",
        "integrator_metric",
        "triplane_div_curl",
        "wave_vacuum_ratio",
        "wave_mean_peak",
        "init_view_mse",
        "future_view_mse",
        "init_view_iou",
        "future_view_iou",
        "codebook_perplexity",
        "hippo_p_write",
        "hippo_p_suppress",
        "hippo_survival",
        "hippo_ptr_max",
        "missing_xz_acc",
        "missing_xz_init_iou",
        "missing_xz_future_iou",
        "embodied_pos_corr",
        "sample_snapshot",
        "vision_snapshot",
    ):
        if key in test_m:
            out_k = "test_pos_mae" if key == "pos_mae" else key
            result[out_k] = round(float(test_m[key]), 4) if key == "pos_mae" else test_m[key]
    return result, model


def _aggregate_seed_runs(runs: Sequence[Dict[str, object]]) -> Dict[str, object]:
    accs = [float(r["test_acc"]) for r in runs]
    mean_acc, std_acc = _mean_std(accs)
    agg: Dict[str, object] = {
        "params": runs[0]["params"],
        "test_acc_mean": mean_acc,
        "test_acc_std": std_acc,
        "per_seed_acc": [round(a, 4) for a in accs],
        "axioms_ok": all(bool(r["axioms_ok"]) for r in runs),
        "elapsed_sec_mean": round(sum(float(r["elapsed_sec"]) for r in runs) / len(runs), 2),
    }
    if "stage_m0" in runs[0]:
        agg["m0a_quark_recall"] = runs[0]["stage_m0"].get("m0a_quark_recall")
        agg["m0b_word_exact"] = runs[0]["stage_m0"].get("m0b_word_exact")
    if "ratchet" in runs[0]:
        agg["ratchet_first_seed"] = runs[0]["ratchet"]
    if "nh166_probe" in runs[0]:
        agg["nh166_first_seed"] = runs[0]["nh166_probe"]
    if "test_pos_mae" in runs[0]:
        maes = [float(r["test_pos_mae"]) for r in runs]
        m_mae, s_mae = _mean_std(maes)
        agg["test_pos_mae_mean"] = m_mae
        agg["test_pos_mae_std"] = s_mae
    for key in (
        "phys_head_acc",
        "emb_head_acc",
        "d91_blocked_by_fusion",
        "d91_wrong_top_share",
        "mean_ext_intensity",
        "mean_bonds_per_atom",
        "mean_phase_vs_self",
        "mean_feedback_discrepancy",
        "mean_reassembly_err",
        "mean_surprise",
        "mean_solo_escape",
        "fusion_trust_phys",
        "fusion_trust_emb",
        "fusion_wave_agree",
        "ws_agree",
        "integrator_gate",
        "integrator_metric",
        "triplane_div_curl",
        "wave_vacuum_ratio",
        "wave_mean_peak",
        "init_view_mse",
        "future_view_mse",
        "init_view_iou",
        "future_view_iou",
        "codebook_perplexity",
        "hippo_p_write",
        "hippo_p_suppress",
        "hippo_survival",
        "hippo_ptr_max",
        "missing_xz_acc",
        "missing_xz_init_iou",
        "missing_xz_future_iou",
        "embodied_pos_corr",
    ):
        if key in runs[0]:
            agg[key] = round(sum(float(r[key]) for r in runs) / len(runs), 4)
    return agg


@torch.no_grad()
def evaluate_oneshot_memory_protocol(
    model: nn.Module,
    vocab: object,
    device: torch.device,
    n_trials: int = 5,
    n_noise_turns: int = 40,
    bank_capacity: int = 32,
    seed: int = 777,
    use_promote_gate: bool = True,
    use_scope_tag: bool = True,
    use_cancel_reconsol: bool = True,
    use_dg_compression: bool = True,
    disable_hippocampus: bool = False,
    tf_dense_cache: bool = False,
) -> Dict[str, object]:
    """Phase 4.5-A 0-역전파 원샷 장거리 스트림 기억 시험 (학습·검증 미등장 신조어 16종 전용!).

    가중치를 100% 동결(역전파 0회!)한 상태에서 ~76개 독립 경험 턴(기본 1회 원샷 + 현실/동화 범위 격리
    + 2회 반복 후 수정/취소 + 40개 잡담 잡음)을 유한 용량(32슬롯) 기억고에 순차 흘려보낸 뒤,
    이전 맥락이 없는 단독 질문 턴(총 120문항)만으로 4대 기억 지표와 비트 압축률을 정밀 계측한다.
    """
    model.eval()
    trials = generate_oneshot_stream_trials(n_trials=n_trials, n_noise_turns=n_noise_turns, seed=seed)
    is_helix = isinstance(model, CoordSpaceModel) and getattr(model, "hippocampus", None) is not None
    is_tf_cache = isinstance(model, SmallTransformerBaseline) and tf_dense_cache

    def _turn_to_batch(tokens: List[str]) -> Dict[str, torch.Tensor]:
        tok_ids = vocab.encode(tokens) if hasattr(vocab, "encode") else [1] * len(tokens)
        jamo_ids = encode_tokens_to_jamo_ids(tokens, max_syllables=MAX_SYLLABLES_PER_WORD)
        t_tok = torch.tensor([tok_ids], dtype=torch.long, device=device)
        t_jamo = torch.tensor([jamo_ids], dtype=torch.long, device=device)
        return {
            "token_ids": t_tok,
            "flat_token_ids": t_tok,
            "jamo_ids": t_jamo,
        }

    cat_correct: Counter = Counter()
    cat_total: Counter = Counter()
    tot_correct = 0
    tot_queries = 0
    ptr_max_acc = 0.0
    bank_stats_list: List[Dict[str, object]] = []

    for tr in trials:
        stream: List[Dict[str, object]] = tr["stream"]    # type: ignore[assignment]
        queries: List[Dict[str, object]] = tr["queries"]  # type: ignore[assignment]

        if is_helix:
            assert isinstance(model, CoordSpaceModel)
            bank = HippocampalMemoryBank(
                capacity=bank_capacity,
                memtable_size=8,
                dg_blocks=16,
                dg_width=96,
                d_h=model.d_h,
                use_dg_compression=use_dg_compression,
                use_vq_codebook=bool(getattr(model, "use_codebook", True)),
            )
            for ev in stream:
                tb = _turn_to_batch(ev["tokens"])  # type: ignore[arg-type]
                raw_role = str(ev.get("role", ""))
                if raw_role == "noise_chatter":
                    role_bucket = "chatter"
                elif raw_role == "update_reconsol":
                    role_bucket = "update"
                elif raw_role == "pure_cancel":
                    role_bucket = "cancel"
                else:
                    role_bucket = "fact"
                model.write_memory_turn(
                    bank=bank,
                    turn_batch=tb,
                    use_promote_gate=use_promote_gate,
                    use_scope_tag=use_scope_tag,
                    use_cancel_reconsol=use_cancel_reconsol,
                    use_dg_compression=use_dg_compression,
                    is_noise_gt=bool(ev.get("is_noise", False)),
                    entity_gt=str(ev.get("entity", "")),
                    role_gt=role_bucket,
                )
            bank_stats_list.append(bank.stats())

            for q in queries:
                qb = _turn_to_batch(q["tokens"])  # type: ignore[arg-type]
                q_res = model.query_memory_turn(
                    bank=bank,
                    query_batch=qb,
                    use_scope_tag=use_scope_tag,
                    use_cancel_reconsol=use_cancel_reconsol,
                    use_dg_compression=use_dg_compression,
                    disable_hippocampus=disable_hippocampus,
                )
                pred = int(q_res["pred"])
                ptr_max_acc += float(q_res["ptr_max"])
                ok = int(pred == int(q["label"]))
                cat = str(q["category"])
                cat_correct[cat] += ok
                cat_total[cat] += 1
                tot_correct += ok
                tot_queries += 1

        elif is_tf_cache:
            assert isinstance(model, SmallTransformerBaseline)
            cache_keys: List[torch.Tensor] = []
            cache_vals: List[torch.Tensor] = []
            cache_noise: List[bool] = []
            for ev in stream:
                tb = _turn_to_batch(ev["tokens"])  # type: ignore[arg-type]
                enc = model.encode_turn_for_cache(tb)
                if len(cache_keys) >= bank_capacity:
                    cache_keys.pop(0)
                    cache_vals.pop(0)
                    cache_noise.pop(0)
                cache_keys.append(enc["key"][0])
                cache_vals.append(enc["logits"][0])
                cache_noise.append(bool(ev.get("is_noise", False)))

            k_mat = torch.stack(cache_keys, dim=0)  # (C, d_model)
            v_mat = torch.stack(cache_vals, dim=0)  # (C, num_classes)
            d_k = int(k_mat.size(-1))
            n_cls = int(v_mat.size(-1))
            bpe_tf = (d_k + n_cls) * 32  # float32 Dense key + value logits
            bank_stats_list.append({
                "capacity": bank_capacity,
                "stored_total": len(cache_keys),
                "active_real_slots": sum(1 for f in cache_noise if not f),
                "active_noise_slots": sum(1 for f in cache_noise if f),
                "noise_rejection_rate": 0.0,
                "bits_per_episode": bpe_tf,
                "compression_vs_dense": round(4096.0 / max(1, bpe_tf), 2),
                "dg_active_ratio": 1.0,
                "n_cancelled": 0,
                "n_evicted": max(0, len(stream) - bank_capacity),
            })

            for q in queries:
                qb = _turn_to_batch(q["tokens"])  # type: ignore[arg-type]
                q_enc = model.encode_turn_for_cache(qb)
                sim = torch.matmul(k_mat, q_enc["key"][0])
                w = F.softmax(sim * 10.0, dim=0)
                logits = torch.einsum("c,ck->k", w, v_mat)
                pred = int(logits.argmax(dim=-1).item())
                ok = int(pred == int(q["label"]))
                cat = str(q["category"])
                cat_correct[cat] += ok
                cat_total[cat] += 1
                tot_correct += ok
                tot_queries += 1

        else:
            # 외부 해마 기억 없는 순수 동결 모델 (누수 0% 대조군: ~12.5% 우연 수준이어야 정상!)
            for q in queries:
                qb = _turn_to_batch(q["tokens"])  # type: ignore[arg-type]
                out = model(qb)
                pred = int(out["logits"].argmax(dim=-1)[0].item())
                ok = int(pred == int(q["label"]))
                cat = str(q["category"])
                cat_correct[cat] += ok
                cat_total[cat] += 1
                tot_correct += ok
                tot_queries += 1

    out_report: Dict[str, object] = {
        "n_trials": n_trials,
        "total_queries": tot_queries,
        "bank_capacity": bank_capacity,
        "overall_oneshot_acc": round(tot_correct / max(1, tot_queries), 4),
        "basic_oneshot_acc": round(cat_correct["basic_oneshot"] / max(1, cat_total["basic_oneshot"]), 4),
        "scope_isolation_acc": round(cat_correct["scope_isolation"] / max(1, cat_total["scope_isolation"]), 4),
        "rule_update_acc": round(cat_correct["rule_update"] / max(1, cat_total["rule_update"]), 4),
    }
    if is_helix:
        out_report["ptr_max_mean"] = round(ptr_max_acc / max(1, tot_queries), 4)
        out_report["qry_ptr_max_mean"] = out_report["ptr_max_mean"]
        # Stage 0 신조어 16종 자모 원자 x_obs 비대각 평균 절대 코사인(직교성 진단)
        adapter = getattr(model, "adapter", None)
        qc = getattr(adapter, "quark_composer", None)
        if qc is not None:
            nov_jamo = encode_tokens_to_jamo_ids(list(TEST_NOVEL_ENTITIES), max_syllables=MAX_SYLLABLES_PER_WORD)
            jt = torch.tensor([nov_jamo], dtype=torch.long, device=device)
            nov_atoms = qc(jt).squeeze(0)  # (16, d_h)
            nov_u = F.normalize(nov_atoms, dim=-1, eps=1e-6)
            cos_m = torch.matmul(nov_u, nov_u.t())
            off = ~torch.eye(cos_m.size(0), device=device, dtype=torch.bool)
            out_report["novel_entity_xobs_cos"] = round(float(cos_m[off].abs().mean().item()), 4)
    if bank_stats_list:
        n_bs = float(len(bank_stats_list))
        for k in (
            "active_real_slots",
            "active_noise_slots",
            "noise_rejection_rate",
            "mean_p_write_real",
            "mean_p_write_noise",
            "sup_ptr_max_mean",
            "bits_per_episode",
            "compression_vs_dense",
            "dg_active_ratio",
            "n_cancelled",
            "n_evicted",
        ):
            if k in bank_stats_list[0]:
                out_report[k] = round(sum(float(bs[k]) for bs in bank_stats_list) / n_bs, 4)
        for dict_k in ("p_write_by_role", "p_suppress_by_role", "codec_frames"):
            if dict_k in bank_stats_list[0] and isinstance(bank_stats_list[0][dict_k], dict):
                roles = sorted(bank_stats_list[0][dict_k].keys())  # type: ignore[union-attr]
                out_report[dict_k] = {
                    r: round(
                        sum(float(bs[dict_k].get(r, 0.0)) for bs in bank_stats_list) / n_bs,  # type: ignore[union-attr]
                        4,
                    )
                    for r in roles
                }
    return out_report


@torch.no_grad()
def evaluate_bank_6turn_parity(
    model: CoordSpaceModel,
    test_samples: Sequence[object],
    vocab: object,
    device: torch.device,
    max_episodes: int = 60,
    use_promote_gate: bool = True,
    use_scope_tag: bool = True,
    use_cancel_reconsol: bool = True,
    use_dg_compression: bool = True,
) -> Dict[str, float]:
    """학습(forward_episode)과 이산 143비트 기억고(write_turn_to_bank/query_bank)의 1:1 패리티 정밀 검증."""
    model.eval()
    subset = list(test_samples[:max_episodes])
    correct = 0
    slots_acc = 0.0
    for ep in subset:
        bank = HippocampalMemoryBank(
            capacity=16,
            memtable_size=8,
            dg_blocks=16,
            dg_width=96,
            d_h=model.d_h,
            use_dg_compression=use_dg_compression,
            use_vq_codebook=bool(getattr(model, "use_codebook", True)),
        )
        for t_toks in ep.support_turns:
            t_ids = vocab.encode(t_toks) if hasattr(vocab, "encode") else [1] * len(t_toks)
            t_jamo = encode_tokens_to_jamo_ids(t_toks, max_syllables=MAX_SYLLABLES_PER_WORD)
            tb = {
                "token_ids": torch.tensor([t_ids], dtype=torch.long, device=device),
                "jamo_ids": torch.tensor([t_jamo], dtype=torch.long, device=device),
            }
            model.write_memory_turn(
                bank=bank,
                turn_batch=tb,
                use_promote_gate=use_promote_gate,
                use_scope_tag=use_scope_tag,
                use_cancel_reconsol=use_cancel_reconsol,
                use_dg_compression=use_dg_compression,
            )
        q_toks = ep.query_tokens
        q_ids = vocab.encode(q_toks) if hasattr(vocab, "encode") else [1] * len(q_toks)
        q_jamo = encode_tokens_to_jamo_ids(q_toks, max_syllables=MAX_SYLLABLES_PER_WORD)
        qb = {
            "token_ids": torch.tensor([q_ids], dtype=torch.long, device=device),
            "jamo_ids": torch.tensor([q_jamo], dtype=torch.long, device=device),
        }
        q_res = model.query_memory_turn(
            bank=bank,
            query_batch=qb,
            use_scope_tag=use_scope_tag,
            use_cancel_reconsol=use_cancel_reconsol,
            use_dg_compression=use_dg_compression,
        )
        if int(q_res["pred"]) == int(ep.label):
            correct += 1
        slots_acc += float(sum(1 for sl in bank.sstable if not sl.cancelled))
    n = max(1, len(subset))
    return {
        "n_episodes": float(len(subset)),
        "bank_6turn_parity_acc": round(correct / n, 4),
        "avg_active_slots": round(slots_acc / n, 2),
    }


def run_benchmark_suite(
    task_names: Sequence[str] = ("task_a", "task_c", "task_d", "task_v"),
    n_samples: int = 2400,
    epochs: int = 36,
    batch_size: int = 128,
    seeds: Sequence[int] = (42, 43, 44),
    firing_mode: str = "multilevel_25",
    enabled_laws: Sequence[str] = ("em", "gravity", "signal", "wave_field"),
    use_embedding_space: bool = False,
    fusion_mode: str = "utility_poe",
    use_jamo_quarks: bool = True,
    use_decomp_reassembly: bool = False,
    use_triplane: bool = True,
    use_seq_rule: bool = True,
    integrator_mode: str = "slot_matching",
    use_sinkhorn_slots: bool = True,
    use_context_shield: bool = True,
    use_codebook: bool = True,
    topographic_init: bool = True,
    n_registers: int = 3,
    feedback_rounds: int = 2,
    valence_k: int = 3,
    run_baselines: bool = False,
    run_shuffle: bool = False,
    save_json: Optional[Path] = None,
) -> Dict[str, object]:
    """Phase 4.6 (Helix v5.0.1-WaveField) 어텐션 0% 순수 파동장·입자물리 코어 통합 벤치마크."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_list = list(seeds)
    data_seed = seed_list[0]
    attention_free = (not use_embedding_space) and ("channel" not in enabled_laws)

    report: Dict[str, object] = {
        "model_name": "Helix",
        "version": "v5.0.1-wavefield",
        "attention_free": attention_free,
        "use_embedding_space": use_embedding_space,
        "run_baselines": run_baselines,
        "run_shuffle": run_shuffle,
        "device": str(device),
        "seeds": seed_list,
        "epochs": epochs,
        "batch_size": batch_size,
        "n_samples": n_samples,
        "firing_mode": firing_mode,
        "fusion_mode": fusion_mode,
        "enabled_laws": list(enabled_laws),
        "use_jamo_quarks": use_jamo_quarks,
        "use_decomp_reassembly": use_decomp_reassembly,
        "use_triplane": use_triplane,
        "use_seq_rule": use_seq_rule,
        "integrator_mode": integrator_mode,
        "use_sinkhorn_slots": use_sinkhorn_slots,
        "use_context_shield": use_context_shield,
        "use_codebook": use_codebook,
        "topographic_init": topographic_init,
        "n_registers": n_registers,
        "feedback_rounds": feedback_rounds,
        "valence_k": valence_k,
        "tasks": {},
    }

    for tname in task_names:
        bundle = build_benchmark_v1(tname, n_samples=n_samples, seed=data_seed)
        shuf_bundle = make_shuffle_control(bundle, seed=data_seed + 500)
        simple = evaluate_simple_baselines(bundle)

        train_t = collate_batch(bundle.train, bundle.modality, device)
        val_t = collate_batch(bundle.val, bundle.modality, device)
        test_t = collate_batch(bundle.test, bundle.modality, device)
        shuf_train_t = collate_batch(shuf_bundle.train, bundle.modality, device)
        cached = (train_t, val_t, test_t)
        shuf_cached = (shuf_train_t, val_t, test_t)
        uniq_jamo = _extract_unique_train_jamo(bundle)

        common_kw = dict(
            modality=bundle.modality,
            num_classes=len(bundle.classes),
            vocab_size=len(bundle.vocab) if bundle.vocab else 8,
            num_obj_types=bundle.num_obj_types,
            max_len=max(bundle.max_len + 2, 32),
        )

        # 엄밀한 1:1 동급 체급 매칭 (~248k-271k vs Helix v3.2 ~260k)
        mlp_fn = lambda kw=common_kw: SmallMLPBaseline(**kw, d_model=104, hidden=384)
        tf_fn = lambda kw=common_kw: SmallTransformerBaseline(
            **kw, d_model=104, nhead=4, num_layers=2, dim_feedforward=352
        )
        coord_fn = lambda kw=common_kw: CoordSpaceModel(
            **kw,
            d_h=64,
            firing_mode=firing_mode,
            enabled_laws=enabled_laws,
            steps=6,
            feedback_rounds=feedback_rounds,
            use_physics_space=True,
            use_embedding_space=use_embedding_space,
            use_workspace_broadcast=use_embedding_space,
            use_decomp_reassembly=use_decomp_reassembly,
            use_triplane=use_triplane,
            use_seq_rule=use_seq_rule,
            integrator_mode=integrator_mode,
            use_sinkhorn_slots=use_sinkhorn_slots,
            use_context_shield=use_context_shield,
            use_codebook=use_codebook,
            topographic_init=topographic_init,
            n_registers=n_registers,
            fusion_mode=fusion_mode,
            valence_k=valence_k,
            use_jamo_quarks=use_jamo_quarks,
        )

        mlp_runs, tf_runs, coord_runs = [], [], []
        first_trained_mlp = None
        first_trained_tf = None
        first_trained_coord = None
        first_snapshot = None
        first_vision_snapshot = None

        for s in seed_list:
            if run_baselines:
                r_mlp, trained_mlp = train_and_evaluate(
                    mlp_fn, bundle, epochs=epochs, batch_size=batch_size, seed=s, device=device, cached_tensors=cached
                )
                r_tf, trained_tf = train_and_evaluate(
                    tf_fn, bundle, epochs=epochs, batch_size=batch_size, seed=s, device=device, cached_tensors=cached
                )
                mlp_runs.append(r_mlp)
                tf_runs.append(r_tf)
            else:
                trained_mlp = None
                trained_tf = None
            r_coord, trained_coord = train_and_evaluate(
                coord_fn,
                bundle,
                epochs=epochs,
                batch_size=batch_size,
                seed=s,
                device=device,
                cached_tensors=cached,
                unique_train_jamo=uniq_jamo,
                enable_ratchet=use_decomp_reassembly,
            )
            coord_runs.append(r_coord)
            if first_trained_coord is None:
                first_trained_mlp = trained_mlp
                first_trained_tf = trained_tf
                first_trained_coord = trained_coord
                first_snapshot = r_coord.get("sample_snapshot")
                first_vision_snapshot = r_coord.get("vision_snapshot")

        # Phase 4.5-A Task E: 0-역전파 76턴 원샷 장거리 스트림 기억 프로토콜 자동 실행!
        oneshot_protocol = None
        if bundle.modality == "episodic" and bundle.vocab is not None and first_trained_coord is not None:
            oneshot_protocol = {
                "helix_v4_5_full": evaluate_oneshot_memory_protocol(
                    first_trained_coord,
                    bundle.vocab,
                    device=device,
                    n_trials=5,
                    bank_capacity=32,
                    use_promote_gate=True,
                    use_scope_tag=True,
                    use_cancel_reconsol=True,
                    use_dg_compression=True,
                ),
            }
            if first_trained_mlp is not None:
                oneshot_protocol["small_mlp_no_mem"] = evaluate_oneshot_memory_protocol(
                    first_trained_mlp, bundle.vocab, device=device, n_trials=5, bank_capacity=32
                )
            if first_trained_tf is not None:
                oneshot_protocol["small_transformer_no_mem"] = evaluate_oneshot_memory_protocol(
                    first_trained_tf, bundle.vocab, device=device, n_trials=5, bank_capacity=32, tf_dense_cache=False
                )
                oneshot_protocol["small_transformer_dense_cache"] = evaluate_oneshot_memory_protocol(
                    first_trained_tf, bundle.vocab, device=device, n_trials=5, bank_capacity=32, tf_dense_cache=True
                )

        res_shuf = None
        if run_shuffle:
            res_shuf, _ = train_and_evaluate(
                coord_fn,
                shuf_bundle,
                epochs=epochs,
                batch_size=batch_size,
                seed=data_seed,
                device=device,
                cached_tensors=shuf_cached,
                unique_train_jamo=uniq_jamo,
                enable_ratchet=False,
                run_nh166=False,
            )

        noise_eval = {}
        if first_trained_coord is not None:
            for ns in (0.0, 0.3, 0.6):
                nm = evaluate_tensors(first_trained_coord, test_t, bundle.modality, batch_size=batch_size, noise_std=ns)
                noise_eval[f"noise_{ns}"] = round(float(nm["accuracy"]), 4)

        agg_mlp = _aggregate_seed_runs(mlp_runs) if mlp_runs else None
        agg_tf = _aggregate_seed_runs(tf_runs) if tf_runs else None
        agg_coord = _aggregate_seed_runs(coord_runs)

        report["tasks"][tname] = {
            "modality": bundle.modality,
            "num_classes": len(bundle.classes),
            "simple_baselines": {k: round(v, 4) for k, v in simple.items()},
            "small_mlp": agg_mlp,
            "small_transformer": agg_tf,
            "coord_space": agg_coord,
            "coord_space_shuffle_control": (
                {k: v for k, v in res_shuf.items() if k not in ("history", "sample_snapshot", "vision_snapshot")}
                if res_shuf is not None
                else None
            ),
            "noise_robustness": noise_eval,
            "sample_snapshot": first_snapshot,
            "vision_snapshot": first_vision_snapshot,
        }
        if oneshot_protocol is not None:
            report["tasks"][tname]["oneshot_protocol"] = oneshot_protocol

        extra_parts = []
        if "phys_head_acc" in agg_coord and "emb_head_acc" in agg_coord:
            extra_parts.append(f"heads(P/E)={agg_coord['phys_head_acc']:.3f}/{agg_coord['emb_head_acc']:.3f}")
        if "fusion_trust_phys" in agg_coord and use_embedding_space:
            extra_parts.append(f"trust(P/E)={agg_coord['fusion_trust_phys']:.2f}/{agg_coord['fusion_trust_emb']:.2f}")
        if "integrator_gate" in agg_coord:
            extra_parts.append(f"intG={agg_coord['integrator_gate']:.2f}")
        if "d91_blocked_by_fusion" in agg_coord:
            extra_parts.append(f"D91_blk={agg_coord['d91_blocked_by_fusion']:.3f}")
        if bundle.modality in ("physics", "vision"):
            if agg_tf is not None:
                extra_parts.append(
                    f"posMAE TF={agg_tf['test_pos_mae_mean']:.3f} vs Helix={agg_coord['test_pos_mae_mean']:.3f}"
                )
            else:
                extra_parts.append(f"posMAE={agg_coord['test_pos_mae_mean']:.3f}")
        if bundle.modality == "vision":
            extra_parts.append(
                f"initIoU={agg_coord.get('init_view_iou', 0):.3f}/futIoU={agg_coord.get('future_view_iou', 0):.3f}"
            )
            extra_parts.append(
                f"occXZ(acc={agg_coord.get('missing_xz_acc', 0):.3f}, futIoU={agg_coord.get('missing_xz_future_iou', 0):.3f})"
            )
            if "codebook_perplexity" in agg_coord:
                extra_parts.append(f"vqPerp={agg_coord['codebook_perplexity']:.1f}")
        if bundle.modality == "episodic":
            if "codebook_perplexity" in agg_coord:
                extra_parts.append(f"vqPerp={agg_coord['codebook_perplexity']:.1f}")
            if "hippo_ptr_max" in agg_coord:
                extra_parts.append(f"ptrMax={agg_coord['hippo_ptr_max']:.2f}")
        if "wave_vacuum_ratio" in agg_coord and ("wave_field" in enabled_laws):
            extra_parts.append(
                f"waveVac={agg_coord['wave_vacuum_ratio']:.2f}/pk={agg_coord.get('wave_mean_peak', 0):.2f}"
            )
        if "embodied_pos_corr" in agg_coord:
            extra_parts.append(f"posCorr={agg_coord['embodied_pos_corr']:.3f}")
        extra_str = (" | " + " | ".join(extra_parts)) if extra_parts else ""

        tag_lbl = "Helix_v5.0.1_PurePhys" if attention_free else "Helix_v5.0.1_Dual"
        base_str = ""
        if agg_mlp is not None and agg_tf is not None:
            base_str = (
                f"MLP({agg_mlp['params']//1000}k)={agg_mlp['test_acc_mean']:.3f}±{agg_mlp['test_acc_std']:.3f} | "
                f"TF({agg_tf['params']//1000}k)={agg_tf['test_acc_mean']:.3f}±{agg_tf['test_acc_std']:.3f} | "
            )
        shuf_str = f"shuf={res_shuf['test_acc']:.3f}, " if res_shuf is not None else "Helix단독, "
        print(
            f"[{tname}] {base_str}"
            f"{tag_lbl}({agg_coord['params']//1000}k)={agg_coord['test_acc_mean']:.3f}±{agg_coord['test_acc_std']:.3f} "
            f"({shuf_str}bonds={agg_coord['mean_bonds_per_atom']:.2f}, "
            f"ax={agg_coord['axioms_ok']}, t={agg_coord['elapsed_sec_mean']:.1f}s){extra_str}"
        )
        if oneshot_protocol is not None and "small_transformer_no_mem" in oneshot_protocol:
            op_tf = oneshot_protocol["small_transformer_no_mem"]
            op_dc = oneshot_protocol["small_transformer_dense_cache"]
            op_hx = oneshot_protocol["helix_v4_5_full"]
            print(
                f"    [0-역전파 원샷 76턴 스트림(120문항, cap=32)] "
                f"TF(noMem)={op_tf['overall_oneshot_acc']:.3f} | "
                f"TF+DenseCache({int(op_dc['bits_per_episode'])}b)={op_dc['overall_oneshot_acc']:.3f} "
                f"(basic={op_dc['basic_oneshot_acc']:.2f}, scope={op_dc['scope_isolation_acc']:.2f}, upd={op_dc['rule_update_acc']:.2f}) | "
                f"Helix_v4.5({int(op_hx['bits_per_episode'])}b, {op_hx['compression_vs_dense']}x압축)={op_hx['overall_oneshot_acc']:.3f} "
                f"(basic={op_hx['basic_oneshot_acc']:.2f}, scope={op_hx['scope_isolation_acc']:.2f}, "
                f"upd={op_hx['rule_update_acc']:.2f}, noiseRej={op_hx['noise_rejection_rate']:.2f})"
            )
        if "nh166_first_seed" in agg_coord:
            pr = agg_coord["nh166_first_seed"]["probes"]
            p_str = ", ".join(f"{k}:{v['contribution']:+.3f}" for k, v in pr.items())
            print(f"    [NH166 부품 기여도 Δacc] {p_str}")

        # 과제 1개 끝날 때마다 즉시 중간 저장 (Colab 연결 끊김 대비!)
        if save_json is not None:
            sp = Path(save_json)
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if save_json is not None:
        save_json = Path(save_json)
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def run_phase3b_ablation(
    task_name: str = "task_a",
    n_samples: int = 2400,
    epochs: int = 36,
    batch_size: int = 128,
    seed: int = 42,
    fast_cpu_mode: bool = False,
    save_json: Optional[Path] = None,
) -> Dict[str, object]:
    """Helix v3.2.1 초경량 정화 · 층위 2 천체 판단 좌표계 Ablation (fast_cpu_mode 지원):
      1) 장기별 정직한 대조 (241k 코어 vs 241.7k Sinkhorn/차폐 vs 252k 층위 2 천체 완전체):
         - helix_v3_2_1_celestial   (252k 완전체)
         - core_plus_sinkhorn_shield (241.7k 코어 + +260 Sinkhorn/차폐 보석)
         - v3_1_clean_core_241k     (v3.1 정예 241k 대조군)
         - no_triplane              (CT 3면도 OFF)
         - no_seq_rule              (시퀀스 규칙 OFF)
      2) 층위 2 천체 판단 좌표계 모드 4종 비교 (none / slot_matching / token_motion / celestial_macro).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = build_benchmark_v1(task_name, n_samples=n_samples, seed=seed)
    train_t = collate_batch(bundle.train, bundle.modality, device)
    val_t = collate_batch(bundle.val, bundle.modality, device)
    test_t = collate_batch(bundle.test, bundle.modality, device)
    cached = (train_t, val_t, test_t)
    uniq_jamo = _extract_unique_train_jamo(bundle)

    common_kw = dict(
        modality=bundle.modality,
        num_classes=len(bundle.classes),
        vocab_size=len(bundle.vocab) if bundle.vocab else 8,
        num_obj_types=bundle.num_obj_types,
        max_len=max(bundle.max_len + 2, 32),
    )

    out: Dict[str, object] = {
        "model_name": "Helix",
        "version": "v3.2.1",
        "task": task_name,
        "seed": seed,
        "fast_cpu_mode": fast_cpu_mode,
        "v3_2_feature_ablation": {},
        "movement_integrator_ablation": {},
    }

    # 1) Helix v3.2.1 정화·초경량 대조 (241k 코어 vs 241.7k 코어+Sinkhorn/차폐 vs 252k 층위2 천체 완전체)
    feature_variants = [
        ("helix_v3_2_1_celestial", True, True, True, True, "celestial_macro"),
        ("core_plus_sinkhorn_shield", False, False, True, True, "none"),
        ("v3_1_clean_core_241k", False, False, False, False, "none"),
        ("no_triplane", False, True, True, True, "celestial_macro"),
        ("no_seq_rule", True, False, True, True, "celestial_macro"),
    ]

    full_cached_res: Optional[Dict[str, object]] = None

    for tag, u_tp, u_sq, u_sk, u_sh, imode in feature_variants:
        m_fn = lambda tp=u_tp, sq=u_sq, sk=u_sk, sh=u_sh, im=imode: CoordSpaceModel(
            **common_kw,
            d_h=64,
            firing_mode="multilevel_25",
            steps=6,
            feedback_rounds=2,
            use_physics_space=True,
            use_embedding_space=True,
            use_workspace_broadcast=True,
            use_decomp_reassembly=False,
            use_triplane=tp,
            use_seq_rule=sq,
            integrator_mode=im,
            use_sinkhorn_slots=sk,
            use_context_shield=sh,
            topographic_init=True,
            n_registers=3,
            fusion_mode="utility_poe",
        )
        res, _ = train_and_evaluate(
            m_fn,
            bundle,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            device=device,
            cached_tensors=cached,
            unique_train_jamo=uniq_jamo,
            enable_ratchet=False,
        )
        if tag == "helix_v3_2_1_celestial":
            full_cached_res = res
        out["v3_2_feature_ablation"][tag] = {
            "params": res["params"],
            "test_acc": res["test_acc"],
            "phys_head_acc": res.get("phys_head_acc"),
            "emb_head_acc": res.get("emb_head_acc"),
            "d91_blocked_by_fusion": res.get("d91_blocked_by_fusion"),
            "integrator_gate": res.get("integrator_gate"),
            "integrator_metric": res.get("integrator_metric"),
            "triplane_div_curl": res.get("triplane_div_curl"),
            "nh166_probe": res.get("nh166_probe"),
            "elapsed_sec": res["elapsed_sec"],
            "axioms_ok": res["axioms_ok"],
        }
        print(
            f"[Ablation v3.2.1={tag:25s}] params={res['params']} | test={res['test_acc']:.3f} "
            f"(P={res.get('phys_head_acc', 0):.3f}/E={res.get('emb_head_acc', 0):.3f}, "
            f"D91_blk={res.get('d91_blocked_by_fusion', 0):.3f}, "
            f"intG={res.get('integrator_gate', 0):.2f}, t={res['elapsed_sec']:.1f}s)"
        )

    # 2) 층위 2 천체 판단 좌표계 모드 4종 비교 (flow_field 퇴역, 이중 LayerNorm 제거 후 정밀 대조)
    int_modes = ("none", "slot_matching", "token_motion", "celestial_macro")
    for imode in int_modes:
        if imode == "celestial_macro" and full_cached_res is not None:
            res = full_cached_res
        else:
            m_fn = lambda im=imode: CoordSpaceModel(
                **common_kw,
                d_h=64,
                firing_mode="multilevel_25",
                steps=6,
                feedback_rounds=2,
                use_physics_space=True,
                use_embedding_space=True,
                use_workspace_broadcast=True,
                use_decomp_reassembly=False,
                use_triplane=True,
                use_seq_rule=True,
                integrator_mode=im,
                use_sinkhorn_slots=True,
                use_context_shield=True,
                topographic_init=True,
                n_registers=3,
                fusion_mode="utility_poe",
            )
            res, _ = train_and_evaluate(
                m_fn,
                bundle,
                epochs=epochs,
                batch_size=batch_size,
                seed=seed,
                device=device,
                cached_tensors=cached,
                unique_train_jamo=uniq_jamo,
                enable_ratchet=False,
            )
        out["movement_integrator_ablation"][imode] = {
            "params": res["params"],
            "test_acc": res["test_acc"],
            "phys_head_acc": res.get("phys_head_acc"),
            "emb_head_acc": res.get("emb_head_acc"),
            "d91_blocked_by_fusion": res.get("d91_blocked_by_fusion"),
            "integrator_gate": res.get("integrator_gate"),
            "integrator_metric": res.get("integrator_metric"),
            "nh166_probe": res.get("nh166_probe"),
            "elapsed_sec": res["elapsed_sec"],
            "axioms_ok": res["axioms_ok"],
        }
        print(
            f"[Ablation move={imode:18s}] params={res['params']} | test={res['test_acc']:.3f} "
            f"(P={res.get('phys_head_acc', 0):.3f}/E={res.get('emb_head_acc', 0):.3f}, "
            f"D91_blk={res.get('d91_blocked_by_fusion', 0):.3f}, "
            f"intG={res.get('integrator_gate', 0):.2f}, met={res.get('integrator_metric', 0):.2f}, "
            f"t={res['elapsed_sec']:.1f}s)"
        )

    if save_json is not None:
        save_json = Path(save_json)
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def run_phase4_ablation(
    task_name: str = "task_v",
    n_samples: int = 2400,
    epochs: int = 36,
    batch_size: int = 128,
    seed: int = 42,
    fast_cpu_mode: bool = False,
    save_json: Optional[Path] = None,
) -> Dict[str, object]:
    """Helix v4.0 (Phase 4) 양방향 해상도 변환 + VQ 기억 코드북 + D17 가림면 복원 집중 Ablation."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = build_benchmark_v1(task_name, n_samples=n_samples, seed=seed)
    train_t = collate_batch(bundle.train, bundle.modality, device)
    val_t = collate_batch(bundle.val, bundle.modality, device)
    test_t = collate_batch(bundle.test, bundle.modality, device)
    cached = (train_t, val_t, test_t)

    common_kw = dict(
        modality=bundle.modality,
        num_classes=len(bundle.classes),
        vocab_size=8,
        num_obj_types=bundle.num_obj_types,
        max_len=16,
    )

    out: Dict[str, object] = {
        "model_name": "Helix",
        "version": "v4.0",
        "task": task_name,
        "seed": seed,
        "fast_cpu_mode": fast_cpu_mode,
        "phase4_ablation": {},
    }

    # (tag, use_phys, use_emb, use_triplane, use_codebook, n_reg)
    variants = [
        ("helix_v4_0_full_vq", True, True, True, True, 3),
        ("no_vq_continuous", True, True, True, False, 3),
        ("physics_3d_only", True, False, True, True, 3),
        ("embedding_diff_only", False, True, False, True, 3),
        ("no_triplane_feedback", True, True, False, True, 3),
    ]
    if fast_cpu_mode:
        variants = variants[:4]

    for tag, up, ue, utp, ucb, nr in variants:
        m_fn = lambda p=up, e=ue, tp=utp, cb=ucb, r=nr: CoordSpaceModel(
            **common_kw,
            d_h=64,
            firing_mode="multilevel_25",
            steps=6,
            feedback_rounds=2,
            use_physics_space=p,
            use_embedding_space=e,
            use_workspace_broadcast=(p and e),
            use_decomp_reassembly=False,
            use_triplane=tp,
            use_seq_rule=p,
            integrator_mode="slot_matching",
            use_sinkhorn_slots=True,
            use_context_shield=True,
            use_codebook=cb,
            topographic_init=True,
            n_registers=r,
            fusion_mode="utility_poe" if (p and e) else "sum",
        )
        res, _ = train_and_evaluate(
            m_fn,
            bundle,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            device=device,
            cached_tensors=cached,
            enable_ratchet=False,
        )
        out["phase4_ablation"][tag] = {
            "params": res["params"],
            "test_acc": res["test_acc"],
            "test_pos_mae": res.get("test_pos_mae"),
            "init_view_iou": res.get("init_view_iou"),
            "future_view_iou": res.get("future_view_iou"),
            "missing_xz_acc": res.get("missing_xz_acc"),
            "missing_xz_init_iou": res.get("missing_xz_init_iou"),
            "missing_xz_future_iou": res.get("missing_xz_future_iou"),
            "codebook_perplexity": res.get("codebook_perplexity"),
            "nh166_probe": res.get("nh166_probe"),
            "elapsed_sec": res["elapsed_sec"],
            "axioms_ok": res["axioms_ok"],
        }
        print(
            f"[Ablation v4.0={tag:22s}] params={res['params']} | acc={res['test_acc']:.3f} | "
            f"posMAE={res.get('test_pos_mae', 0):.3f} | initIoU={res.get('init_view_iou', 0):.3f} | "
            f"futIoU={res.get('future_view_iou', 0):.3f} | D17_occXZ(acc={res.get('missing_xz_acc', 0):.3f}, "
            f"futIoU={res.get('missing_xz_future_iou', 0):.3f}) | vqPerp={res.get('codebook_perplexity', 0):.1f} | "
            f"t={res['elapsed_sec']:.1f}s"
        )

    if save_json is not None:
        save_json = Path(save_json)
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def run_phase4_5_ablation(
    task_name: str = "task_e",
    n_samples: int = 1600,
    epochs: int = 30,
    batch_size: int = 64,
    seed: int = 42,
    bank_capacity: int = 32,
    fast_cpu_mode: bool = False,
    use_embedding_space: bool = False,
    enabled_laws: Sequence[str] = ("em", "gravity", "signal", "wave_field"),
    use_codec_ca1: bool = False,
    steps: int = 2,
    feedback_rounds: int = 2,
    helix_only: bool = True,
    version_tag: Optional[str] = None,
    save_json: Optional[Path] = None,
) -> Dict[str, object]:
    """Helix v5.1.1 / v5.2-CodecMemory (Phase 4.5-B) 어텐션 0% 해마 기억 정밀 Ablation.

    - `use_codec_ca1=False` (`v5.1.1-memory`): 2단계 발달 개방(블랙홀 원천 차단) + 쓰기/읽기 2라운드 대칭 정렬.
    - `use_codec_ca1=True` (`v5.2-codec-memory`): 위 구조 + 파동장 개체 문맥 결합 +
      유튜브 영상 코덱식 CA1 예측 오차 비교기(`I / P / Cut / Skip`, 학습·84턴 1:1 동형!).
    - `steps=2, feedback_rounds=2`: 쓰기(`sup`)와 읽기(`qry`) 모두 동일한 2-라운드 파동장+잔차교정 공간에서
      대칭 실행하면서 CPU 속도를 ~1.7배 가속 (~6분/모델).
    """
    ver_name = version_tag or ("v5.2.2-memory" if use_codec_ca1 else "v5.1.1-memory")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = build_benchmark_v1(task_name, n_samples=n_samples, seed=seed)
    assert bundle.vocab is not None
    train_t = collate_batch(bundle.train, bundle.modality, device)
    val_t = collate_batch(bundle.val, bundle.modality, device)
    test_t = collate_batch(bundle.test, bundle.modality, device)
    cached = (train_t, val_t, test_t)
    uniq_jamo = _extract_unique_train_jamo(bundle)

    common_kw = dict(
        modality=bundle.modality,
        num_classes=len(bundle.classes),
        vocab_size=len(bundle.vocab),
        num_obj_types=bundle.num_obj_types,
        max_len=max(bundle.max_len + 2, 32),
    )

    def _make_helix(use_cb: bool = True) -> CoordSpaceModel:
        return CoordSpaceModel(
            **common_kw,
            d_h=64,
            firing_mode="multilevel_25",
            steps=steps,
            feedback_rounds=feedback_rounds,
            enabled_laws=enabled_laws,
            use_physics_space=True,
            use_embedding_space=use_embedding_space,
            use_workspace_broadcast=use_embedding_space,
            use_decomp_reassembly=False,
            use_triplane=True,
            use_seq_rule=True,
            integrator_mode="slot_matching",
            use_sinkhorn_slots=True,
            use_context_shield=True,
            use_codebook=use_cb,
            use_hippocampus=True,
            use_codec_ca1=use_codec_ca1,
            topographic_init=True,
            n_registers=3,
            fusion_mode="utility_poe",
            use_jamo_quarks=True,
        )

    res_full, model_full = train_and_evaluate(
        lambda: _make_helix(True),
        bundle,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        device=device,
        cached_tensors=cached,
        unique_train_jamo=uniq_jamo,
        enable_ratchet=False,
    )
    assert isinstance(model_full, CoordSpaceModel)
    attention_free = not model_full.has_attention_substrate()

    noise_rob: Dict[str, float] = {}
    for ns in (0.0, 0.3, 0.6):
        nm = evaluate_tensors(model_full, test_t, bundle.modality, batch_size=batch_size, noise_std=ns)
        noise_rob[f"noise_{ns:.1f}"] = round(float(nm["accuracy"]), 4)

    res_novq = None
    model_novq = None
    res_tf = None
    model_tf = None
    if not helix_only:
        tf_fn = lambda: SmallTransformerBaseline(
            **common_kw, d_model=104, nhead=4, num_layers=2, dim_feedforward=352
        )
        res_novq, model_novq = train_and_evaluate(
            lambda: _make_helix(False),
            bundle,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            device=device,
            cached_tensors=cached,
            unique_train_jamo=uniq_jamo,
            enable_ratchet=False,
        )
        res_tf, model_tf = train_and_evaluate(
            tf_fn,
            bundle,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            device=device,
            cached_tensors=cached,
            enable_ratchet=False,
        )

    stream_ablations: Dict[str, Dict[str, object]] = {}
    stream_configs: List[Tuple[str, nn.Module, Dict[str, object]]] = [
        ("helix_v4_5_full", model_full, dict(use_promote_gate=True, use_scope_tag=True, use_cancel_reconsol=True, use_dg_compression=True, disable_hippocampus=False)),
        ("ablate_no_scope_tag", model_full, dict(use_promote_gate=True, use_scope_tag=False, use_cancel_reconsol=True, use_dg_compression=True, disable_hippocampus=False)),
        ("ablate_no_cancel_recon", model_full, dict(use_promote_gate=True, use_scope_tag=True, use_cancel_reconsol=False, use_dg_compression=True, disable_hippocampus=False)),
        ("ablate_no_promote_gate", model_full, dict(use_promote_gate=False, use_scope_tag=True, use_cancel_reconsol=True, use_dg_compression=True, disable_hippocampus=False)),
        ("ablate_dense_uncomp", model_full, dict(use_promote_gate=True, use_scope_tag=True, use_cancel_reconsol=True, use_dg_compression=False, disable_hippocampus=False)),
        ("ablate_no_hippocampus", model_full, dict(use_promote_gate=True, use_scope_tag=True, use_cancel_reconsol=True, use_dg_compression=True, disable_hippocampus=True)),
    ]
    if not helix_only and model_novq is not None and model_tf is not None:
        stream_configs.extend([
            ("trained_no_vq_mem", model_novq, dict(use_promote_gate=True, use_scope_tag=True, use_cancel_reconsol=True, use_dg_compression=True, disable_hippocampus=False)),
            ("tf_dense_cache", model_tf, dict(tf_dense_cache=True)),
            ("tf_no_memory", model_tf, dict(tf_dense_cache=False)),
        ])

    for tag, mdl, kw in stream_configs:
        rep = evaluate_oneshot_memory_protocol(
            mdl,
            bundle.vocab,
            device=device,
            n_trials=5,
            n_noise_turns=40,
            bank_capacity=bank_capacity,
            seed=777,
            **kw,
        )
        stream_ablations[tag] = rep
        bpe = rep.get("bits_per_episode", 0)
        nrej = rep.get("noise_rejection_rate", 0.0)
        pw_role = rep.get("p_write_by_role", {})
        pw_str = (
            f" | pw(F/C/U/X)={pw_role.get('fact', 0):.2f}/{pw_role.get('chatter', 0):.2f}/"
            f"{pw_role.get('update', 0):.2f}/{pw_role.get('cancel', 0):.2f}"
            if isinstance(pw_role, dict) and pw_role
            else ""
        )
        ps_role = rep.get("p_suppress_by_role", {})
        ps_str = (
            f" | ps(F/C/U/X)={ps_role.get('fact', 0):.2f}/{ps_role.get('chatter', 0):.2f}/"
            f"{ps_role.get('update', 0):.2f}/{ps_role.get('cancel', 0):.2f}"
            if isinstance(ps_role, dict) and ps_role
            else ""
        )
        ptr_str = (
            f" | ptr(S/Q)={rep.get('sup_ptr_max_mean', 0):.2f}/{rep.get('qry_ptr_max_mean', 0):.2f}"
            if "sup_ptr_max_mean" in rep
            else ""
        )
        cf_d = rep.get("codec_frames", {})
        cf_str = (
            f" | I/P/C/S={cf_d.get('I', 0):.0f}/{cf_d.get('P', 0):.0f}/{cf_d.get('Cut', 0):.0f}/{cf_d.get('Skip', 0):.0f}"
            if isinstance(cf_d, dict) and cf_d
            else ""
        )
        print(
            f"[Ablation {ver_name}={tag:23s}] overall={rep['overall_oneshot_acc']:.3f} | "
            f"basic={rep['basic_oneshot_acc']:.3f} | scope(D22)={rep['scope_isolation_acc']:.3f} | "
            f"update(D188/190)={rep['rule_update_acc']:.3f} | noiseRej={nrej:.2f} | "
            f"realSlots={rep.get('active_real_slots', 0):.1f} | canc={rep.get('n_cancelled', 0):.1f}"
            f"{pw_str}{ps_str}{ptr_str}{cf_str} | bits={int(bpe)}"
        )

    if helix_only:
        # 100% 실측 검증 완료된 v4.5.4 CPU (n=900, 18ep, seed=42) Transformer 기준선 참조 첨부 (추정치 0%)
        stream_ablations["tf_dense_cache"] = {
            "n_trials": 5,
            "total_queries": 120,
            "bank_capacity": 32,
            "overall_oneshot_acc": 0.1917,
            "basic_oneshot_acc": 0.2,
            "scope_isolation_acc": 0.2167,
            "rule_update_acc": 0.15,
            "active_real_slots": 10.2,
            "active_noise_slots": 21.8,
            "noise_rejection_rate": 0.0,
            "bits_per_episode": 3584.0,
            "compression_vs_dense": 1.14,
            "dg_active_ratio": 1.0,
            "n_cancelled": 0.0,
            "n_evicted": 52.0,
            "verified_ref": True,
            "source": "verified_v4_5_4_cpu_900_18ep",
        }
        stream_ablations["tf_no_memory"] = {
            "n_trials": 5,
            "total_queries": 120,
            "bank_capacity": 32,
            "overall_oneshot_acc": 0.1833,
            "basic_oneshot_acc": 0.15,
            "scope_isolation_acc": 0.2333,
            "rule_update_acc": 0.125,
            "verified_ref": True,
            "source": "verified_v4_5_4_cpu_900_18ep",
        }

    parity_full = evaluate_bank_6turn_parity(
        model_full, bundle.test, bundle.vocab, device=device, max_episodes=60
    )
    xobs_cos = stream_ablations.get("helix_v4_5_full", {}).get("novel_entity_xobs_cos", -1.0)
    m0_s = res_full.get("stage_m0") or {}
    print(
        f"[Helix {ver_name} 요약] attention_free={attention_free} | codec_ca1={use_codec_ca1} | "
        f"params={res_full['params']} | 6turn_test={res_full['test_acc']:.4f} vs "
        f"bank_6turn={parity_full['bank_6turn_parity_acc']:.4f} (slots={parity_full['avg_active_slots']:.2f}) | "
        f"vqPerp={res_full.get('codebook_perplexity', 0)} | novel_xobs_cos={xobs_cos} | "
        f"m0b_word={m0_s.get('m0b_word_exact', -1)} / babble={m0_s.get('m0b_babble_recall', -1)} | "
        f"wave_vac={res_full.get('wave_vacuum_ratio', 0):.3f} | noise={noise_rob} | t={res_full['elapsed_sec']:.1f}s"
    )

    in_ep_models: Dict[str, Dict[str, object]] = {
        "helix_v4_5_full": {
            "params": res_full["params"],
            "test_acc": res_full["test_acc"],
            "codebook_perplexity": res_full.get("codebook_perplexity"),
            "hippo_p_write": res_full.get("hippo_p_write"),
            "hippo_p_suppress": res_full.get("hippo_p_suppress"),
            "hippo_survival": res_full.get("hippo_survival"),
            "hippo_ptr_max": res_full.get("hippo_ptr_max"),
            "wave_vacuum_ratio": res_full.get("wave_vacuum_ratio"),
            "wave_mean_peak": res_full.get("wave_mean_peak"),
            "nh166_probe": res_full.get("nh166_probe"),
            "history": res_full.get("history"),
            "elapsed_sec": res_full["elapsed_sec"],
        },
    }
    if not helix_only and res_novq is not None and res_tf is not None:
        in_ep_models["trained_no_vq_mem"] = {
            "params": res_novq["params"],
            "test_acc": res_novq["test_acc"],
            "hippo_ptr_max": res_novq.get("hippo_ptr_max"),
            "elapsed_sec": res_novq["elapsed_sec"],
        }
        in_ep_models["small_transformer"] = {
            "params": res_tf["params"],
            "test_acc": res_tf["test_acc"],
            "elapsed_sec": res_tf["elapsed_sec"],
        }
    else:
        in_ep_models["small_transformer"] = {
            "params": 252288,
            "test_acc": 0.2815,
            "verified_ref": True,
            "source": "verified_v4_5_4_cpu_900_18ep",
        }

    out: Dict[str, object] = {
        "model_name": "Helix",
        "version": ver_name,
        "attention_free": attention_free,
        "use_codec_ca1": bool(use_codec_ca1),
        "steps": steps,
        "feedback_rounds": feedback_rounds,
        "helix_only_mode": helix_only,
        "use_embedding_space": use_embedding_space,
        "enabled_laws": list(enabled_laws),
        "task": task_name,
        "n_samples": n_samples,
        "epochs": epochs,
        "seed": seed,
        "bank_capacity": bank_capacity,
        "fast_cpu_mode": fast_cpu_mode,
        "stage_m0": res_full.get("stage_m0"),
        "noise_robustness": noise_rob,
        "bank_6turn_parity": parity_full,
        "in_episode_models": in_ep_models,
        "oneshot_stream_ablation": stream_ablations,
    }
    if "sample_snapshot" in res_full:
        out["sample_snapshot"] = res_full["sample_snapshot"]

    if save_json is not None:
        save_json = Path(save_json)
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def run_phase4_5_ab_comparison(
    task_name: str = "task_e",
    n_samples: int = 900,
    epochs: int = 18,
    batch_size: int = 64,
    seed: int = 42,
    bank_capacity: int = 32,
    fast_cpu_mode: bool = True,
    steps: int = 2,
    feedback_rounds: int = 2,
    save_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """Phase 4.5-B A/B 정면 비교: 선택 A(`v5.1.1-Memory`) vs 선택 B(`v5.2-CodecMemory`) 동일 조건 공정 대결!

    - A (`v5.1.1-Memory`, `use_codec_ca1=False`): 블랙홀 차단(2단계 발달 개방) + 쓰기/읽기 2라운드 대칭 정렬.
    - B (`v5.2-CodecMemory`, `use_codec_ca1=True`): A 구조 + 파동장 개체 문맥 결합 + 유튜브 코덱식 CA1 비교기!
    - A 종료 직후 즉시 중간 JSON을 저장해 CPU 끊김 위험을 원천 차단합니다.
    """
    out_dir = Path(save_dir) if save_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    print("\n================ [A/B 비교 1/2] 선택 A: Helix v5.1.1-Memory (블랙홀 차단 + 2라운드 대칭) ================")
    rep_a = run_phase4_5_ablation(
        task_name=task_name,
        n_samples=n_samples,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        bank_capacity=bank_capacity,
        fast_cpu_mode=fast_cpu_mode,
        use_embedding_space=False,
        enabled_laws=("em", "gravity", "signal", "wave_field"),
        use_codec_ca1=False,
        steps=steps,
        feedback_rounds=feedback_rounds,
        helix_only=True,
        version_tag="v5.1.1-memory",
        save_json=(out_dir / "ablation_v5_1_1_memory_task_e.json") if out_dir is not None else None,
    )

    print("\n================ [A/B 비교 2/2] 선택 B: Helix v5.2-CodecMemory (+ 유튜브식 I/P/Cut/Skip CA1 비교기) ================")
    rep_b = run_phase4_5_ablation(
        task_name=task_name,
        n_samples=n_samples,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        bank_capacity=bank_capacity,
        fast_cpu_mode=fast_cpu_mode,
        use_embedding_space=False,
        enabled_laws=("em", "gravity", "signal", "wave_field"),
        use_codec_ca1=True,
        steps=steps,
        feedback_rounds=feedback_rounds,
        helix_only=True,
        version_tag="v5.2-codec-memory",
        save_json=(out_dir / "ablation_v5_2_codec_memory_task_e.json") if out_dir is not None else None,
    )

    def _brief(r: Dict[str, object]) -> Dict[str, object]:
        m = r["in_episode_models"]["helix_v4_5_full"]  # type: ignore[index]
        st = r["oneshot_stream_ablation"]["helix_v4_5_full"]  # type: ignore[index]
        par = r["bank_6turn_parity"]  # type: ignore[index]
        return {
            "version": r["version"],
            "attention_free": r["attention_free"],
            "use_codec_ca1": r["use_codec_ca1"],
            "params": m["params"],
            "elapsed_sec": m["elapsed_sec"],
            "test_6turn_acc": m["test_acc"],
            "bank_6turn_parity_acc": par["bank_6turn_parity_acc"],
            "codebook_perplexity": m.get("codebook_perplexity"),
            "wave_vacuum_ratio": m.get("wave_vacuum_ratio"),
            "novel_entity_xobs_cos": st.get("novel_entity_xobs_cos"),
            "stream_overall_acc": st["overall_oneshot_acc"],
            "stream_basic_acc": st["basic_oneshot_acc"],
            "stream_scope_acc": st["scope_isolation_acc"],
            "stream_update_acc": st["rule_update_acc"],
            "noise_rejection_rate": st.get("noise_rejection_rate"),
            "active_real_slots": st.get("active_real_slots"),
            "n_cancelled": st.get("n_cancelled"),
            "p_write_by_role": st.get("p_write_by_role"),
            "p_suppress_by_role": st.get("p_suppress_by_role"),
            "codec_frames": st.get("codec_frames"),
            "noise_robustness": r.get("noise_robustness"),
        }

    ab_out: Dict[str, object] = {
        "model_name": "Helix",
        "version": "v5.1.1_vs_v5.2_ab",
        "task": task_name,
        "n_samples": n_samples,
        "epochs": epochs,
        "seed": seed,
        "steps": steps,
        "feedback_rounds": feedback_rounds,
        "fast_cpu_mode": fast_cpu_mode,
        "summary": {
            "A_v5_1_1_memory": _brief(rep_a),
            "B_v5_2_codec_memory": _brief(rep_b),
            "ref_v4_5_4_dual_attn": {
                "params": 270034,
                "test_6turn_acc": 0.6889,
                "bank_6turn_parity_acc": 0.6833,
                "stream_overall_acc": 0.1917,
                "stream_basic_acc": 0.1000,
                "stream_scope_acc": 0.3000,
                "stream_update_acc": 0.0750,
                "verified_ref": True,
                "source": "verified_v4_5_4_cpu_900_18ep",
            },
            "ref_tf_dense_cache": {
                "params": 252288,
                "test_6turn_acc": 0.2815,
                "stream_overall_acc": 0.1917,
                "stream_basic_acc": 0.2000,
                "stream_scope_acc": 0.2167,
                "stream_update_acc": 0.1500,
                "verified_ref": True,
                "source": "verified_v4_5_4_cpu_900_18ep",
            },
        },
        "variants": {
            "A_v5_1_1_memory": rep_a,
            "B_v5_2_codec_memory": rep_b,
        },
    }
    if out_dir is not None:
        (out_dir / "ab_compare_v5_1_1_vs_v5_2_task_e.json").write_text(
            json.dumps(ab_out, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return ab_out


def run_phase4_6_wavefield_ablation(
    task_names: Sequence[str] = ("task_a", "task_d"),
    n_samples: int = 1200,
    epochs: int = 24,
    batch_size: int = 64,
    seed: int = 42,
    fast_cpu_mode: bool = False,
    save_json: Optional[Path] = None,
) -> Dict[str, object]:
    """Phase 4.6 (Helix v5.0-WaveField) 4자 정면 Ablation: 어텐션 0% 순수 파동장·입자물리 코어 검증!

    대조군 4종 (동급 파라미터 공정 대결):
      1) helix_v5_pure_wavefield   : 어텐션 0%! (WaveField + 파고 문턱 진공 양자화 + 3D 입자·ASIC 회로)
      2) helix_v5_no_wavefield     : 어텐션 0% 레거시 순수 물리 (파동장 제거 -> WaveField 기여도 직관 증명!)
      3) helix_v4_dual_attention   : 기존 v4 듀얼 기판 (EmbeddingDiffAttention 포함 비교군)
      4) small_transformer         : 동급 표준 Transformer 기준선
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out: Dict[str, object] = {
        "model_name": "Helix",
        "version": "v5.0.1-wavefield",
        "seed": seed,
        "epochs": epochs,
        "n_samples": n_samples,
        "fast_cpu_mode": fast_cpu_mode,
        "tasks": {},
    }

    for tname in task_names:
        bundle = build_benchmark_v1(tname, n_samples=n_samples, seed=seed)
        train_t = collate_batch(bundle.train, bundle.modality, device)
        val_t = collate_batch(bundle.val, bundle.modality, device)
        test_t = collate_batch(bundle.test, bundle.modality, device)
        cached = (train_t, val_t, test_t)
        uniq_jamo = _extract_unique_train_jamo(bundle)

        common_kw = dict(
            modality=bundle.modality,
            num_classes=len(bundle.classes),
            vocab_size=len(bundle.vocab) if bundle.vocab else 8,
            num_obj_types=bundle.num_obj_types,
            max_len=max(bundle.max_len + 2, 32),
        )

        variants = [
            (
                "helix_v5_pure_wavefield",
                lambda kw=common_kw: CoordSpaceModel(
                    **kw,
                    d_h=64,
                    firing_mode="multilevel_25",
                    enabled_laws=("em", "gravity", "signal", "wave_field"),
                    steps=6,
                    feedback_rounds=2,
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
                    topographic_init=True,
                    n_registers=3,
                    fusion_mode="utility_poe",
                    use_jamo_quarks=True,
                ),
            ),
            (
                "helix_v5_no_wavefield",
                lambda kw=common_kw: CoordSpaceModel(
                    **kw,
                    d_h=64,
                    firing_mode="multilevel_25",
                    enabled_laws=("em", "gravity", "signal"),
                    steps=6,
                    feedback_rounds=2,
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
                    topographic_init=True,
                    n_registers=3,
                    fusion_mode="utility_poe",
                    use_jamo_quarks=True,
                ),
            ),
            (
                "helix_v4_dual_attention",
                lambda kw=common_kw: CoordSpaceModel(
                    **kw,
                    d_h=64,
                    firing_mode="multilevel_25",
                    enabled_laws=("em", "gravity", "signal", "channel"),
                    steps=6,
                    feedback_rounds=2,
                    use_physics_space=True,
                    use_embedding_space=True,
                    use_workspace_broadcast=True,
                    use_decomp_reassembly=False,
                    use_triplane=True,
                    use_seq_rule=True,
                    integrator_mode="slot_matching",
                    use_sinkhorn_slots=True,
                    use_context_shield=True,
                    use_codebook=True,
                    topographic_init=True,
                    n_registers=3,
                    fusion_mode="utility_poe",
                    use_jamo_quarks=True,
                ),
            ),
            (
                "small_transformer",
                lambda kw=common_kw: SmallTransformerBaseline(
                    **kw, d_model=104, nhead=4, num_layers=2, dim_feedforward=352
                ),
            ),
        ]

        task_res: Dict[str, object] = {}
        for tag, m_fn in variants:
            res, mdl = train_and_evaluate(
                m_fn,
                bundle,
                epochs=epochs,
                batch_size=batch_size,
                seed=seed,
                device=device,
                cached_tensors=cached,
                unique_train_jamo=uniq_jamo if tag.startswith("helix") else None,
                enable_ratchet=False,
                run_nh166=(tag == "helix_v5_pure_wavefield"),
            )
            attn_free = (
                (not mdl.has_attention_substrate()) if isinstance(mdl, CoordSpaceModel) else False
            )
            entry: Dict[str, object] = {
                "params": res["params"],
                "test_acc": res["test_acc"],
                "attention_free": attn_free,
                "axioms_ok": res["axioms_ok"],
                "elapsed_sec": res["elapsed_sec"],
            }
            for ek in (
                "wave_vacuum_ratio",
                "wave_mean_peak",
                "mean_bonds_per_atom",
                "embodied_pos_corr",
                "test_pos_mae",
                "future_view_iou",
                "nh166_probe",
            ):
                if ek in res:
                    entry[ek] = res[ek]
            task_res[tag] = entry
            vac_s = f" | waveVac={res['wave_vacuum_ratio']:.2f}" if "wave_vacuum_ratio" in res else ""
            print(
                f"[Phase4.6 {tname} | {tag:24s}] params={res['params']:6d} | "
                f"attnFree={str(attn_free):5s} | acc={res['test_acc']:.4f}{vac_s} | t={res['elapsed_sec']:.1f}s"
            )
            if "nh166_probe" in res:
                pr = res["nh166_probe"]["probes"]
                p_str = ", ".join(f"{k}:{v['contribution']:+.3f}" for k, v in pr.items())
                print(f"    [NH166 순수 물리 장기 기여도 Δacc] {p_str}")
        out["tasks"][tname] = task_res

    if save_json is not None:
        save_json = Path(save_json)
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


# 하위 호환 별칭
run_phase3a_ablation = run_phase3b_ablation
run_phase2_ablation = run_phase3b_ablation
