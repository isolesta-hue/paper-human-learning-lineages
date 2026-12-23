"""Helix Phase 4.5-C (v5.3-Cognition): 다미 1판 "생각·기억 운용 & 지능 행위" 3대 핵심 실험 스위트.

어텐션 0% 순수 파동장 + 143b 해마 기억 코어(`Helix-Physics`) 위에서
다미 1판(recursive-improvement-experiment, DAMI_IDEAS.md)의 핵심 지능 운용 능력을 엄밀한 대조군과 함께 검증한다:
  - Test 1 (`Module A/B/C` + `D165` 감정=모드): 확고한 기억(Module A) 바이트 불변 동결 + 오답 수면 복습(Module B)
            + 래칫 커밋/롤백(Module C, D169) + 감정=모드(EXPLORE/REVIEW/PROTECT/QUIET) 제어 vs 무제어 블라인드 복습 대조!
  - Test 2 (`D141` 발견 257 — 가속 학습): 이름만 100% 바뀐 새 세상(World 2)에서 Life-1 전이 모델이
            Cold-Start 대비 몇 배 빠르게 학습하는지 + 규칙 파괴(Shuffled) 대조군 검증!
  - Test 3 (`D60` 출처 신뢰 + `D193` 칼만 겸손 출력 + `D165` DNA 유계 문턱 — 전부 0-역전파!):
            ① 비대칭 출처 신뢰도(신뢰 교사 vs 거짓 소문 덮어쓰기 방어)
            ② "모르면 모른다고 말하기"(아는 개체 정확도 vs 미등장·취소 개체 환각 차단율)
            ③ DNA 고정 기준선(0.78/0.58) vs 감정-모드 유계(±0.08) 84턴 스트림 대조!
"""

from __future__ import annotations

import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from ..engine.cognition import (
    ConfidenceHedger,
    EmotionModeController,
    RatchetStepResult,
    SourceTrustLedger,
    restore_module_b_state,
    save_module_b_state,
    select_module_b_parameters,
    snapshot_module_a,
    verify_module_a_integrity,
)
from ..engine.hippocampus import HippocampalMemoryBank
from ..engine.model import CoordSpaceModel
from ..jamo import encode_tokens_to_jamo_ids
from ..tasks.episodic_memory import (
    LOCATIONS,
    TEST_NOVEL_ENTITIES,
    generate_d60_source_trust_trials,
    generate_d193_hedge_trials,
    generate_episodic_memory,
    generate_oneshot_stream_trials,
    generate_world2_episodic_splits,
)
from ..tasks.harness import (
    MAX_SYLLABLES_PER_WORD,
    BenchmarkBundle,
    EpisodicSample,
    Vocab,
    build_benchmark_v1,
)
from .trainer import (
    _extract_unique_train_jamo,
    _slice_tensor_dict,
    collate_batch,
    evaluate_tensors,
    set_seed,
    train_and_evaluate,
)


def _pack_episodic_list(
    raw_items: Sequence[Dict[str, object]],
    vocab: Vocab,
    cls_to_id: Dict[str, int],
) -> List[EpisodicSample]:
    packed: List[EpisodicSample] = []
    for item in raw_items:
        s_turns: List[List[str]] = item["support_turns"]  # type: ignore[assignment]
        q_toks: List[str] = item["query_tokens"]  # type: ignore[assignment]
        flat_toks: List[str] = []
        for t in s_turns:
            flat_toks.extend(t)
        flat_toks.extend(q_toks)
        packed.append(
            EpisodicSample(
                support_turns=s_turns,
                support_token_ids=[vocab.encode(t) for t in s_turns],
                support_jamo_ids=[
                    encode_tokens_to_jamo_ids(t, max_syllables=MAX_SYLLABLES_PER_WORD) for t in s_turns
                ],
                query_tokens=q_toks,
                query_token_ids=vocab.encode(q_toks),
                query_jamo_ids=encode_tokens_to_jamo_ids(q_toks, max_syllables=MAX_SYLLABLES_PER_WORD),
                tokens=flat_toks,
                token_ids=vocab.encode(flat_toks),
                label=cls_to_id[str(item["target"])],
                subtype=str(item["subtype"]),
            )
        )
    return packed


def build_world2_transfer_bundle(
    n_samples: int = 480,
    seed: int = 202653,
    shuffle_rules: bool = False,
) -> BenchmarkBundle:
    """D141 가속 학습용 World 2 번들: World 1과 개체·장소 어휘 0% 중복, 관계 구조만 동일(또는 파괴 대조)."""
    tr_raw, va_raw, te_raw, classes, extra_toks = generate_world2_episodic_splits(
        n_samples=n_samples, seed=seed, shuffle_rules=shuffle_rules
    )
    vocab = Vocab()
    for tok in extra_toks:
        vocab.add(tok)
    for item in tr_raw + va_raw + te_raw:
        for t in item["support_turns"]:  # type: ignore[attr-defined]
            for tok in t:
                vocab.add(tok)
        for tok in item["query_tokens"]:  # type: ignore[attr-defined]
            vocab.add(tok)
    cls_to_id = {c: i for i, c in enumerate(classes)}
    tr_ep = _pack_episodic_list(tr_raw, vocab, cls_to_id)
    va_ep = _pack_episodic_list(va_raw, vocab, cls_to_id)
    te_ep = _pack_episodic_list(te_raw, vocab, cls_to_id)
    max_flat = max(len(s.token_ids) for s in tr_ep + va_ep + te_ep)
    return BenchmarkBundle(
        name="task_e_world2_shuffled" if shuffle_rules else "task_e_world2_same_rule",
        modality="episodic",
        train=tr_ep,
        val=va_ep,
        test=te_ep,
        classes=classes,
        vocab=vocab,
        max_len=max_flat,
        is_shuffled_control=shuffle_rules,
    )


def _turn_tokens_to_batch(tokens: Sequence[str], vocab: Vocab, device: torch.device) -> Dict[str, torch.Tensor]:
    tid = torch.tensor([vocab.encode(tokens)], dtype=torch.long, device=device)
    jid = torch.tensor(
        [encode_tokens_to_jamo_ids(tokens, max_syllables=MAX_SYLLABLES_PER_WORD)],
        dtype=torch.long,
        device=device,
    )
    return {"token_ids": tid, "jamo_ids": jid}


@torch.no_grad()
def _collect_feedback_errors(
    model: CoordSpaceModel,
    data: Dict[str, torch.Tensor],
    batch_size: int = 64,
) -> Tuple[float, float, List[int]]:
    """외부 정오 피드백 평가: (정확도, 내부 놀람도, 오답/고불확실 복습 후보 인덱스 목록) 반환."""
    model.eval()
    n = int(data["labels"].size(0))
    correct = 0
    surp_sum = 0.0
    missed_idx: List[int] = []
    for st in range(0, n, batch_size):
        ed = min(n, st + batch_size)
        b = {k: v[st:ed] for k, v in data.items()}
        out = model(b)
        probs = F.softmax(out["logits"], dim=-1)
        preds = probs.argmax(dim=-1)
        labels = b["labels"]
        p_true = probs[torch.arange(ed - st, device=probs.device), preds]
        for i in range(ed - st):
            ok = int(preds[i].item() == labels[i].item())
            correct += ok
            conf = float(p_true[i].item())
            surp_sum += (1.0 - conf) if ok else 1.0
            if ok == 0 or conf < 0.55:
                missed_idx.append(st + i)
    acc = correct / max(1, n)
    surp = surp_sum / max(1, n)
    return acc, surp, missed_idx


def run_test1_self_review_and_emotion_mode(
    base_model: CoordSpaceModel,
    vocab: Vocab,
    device: torch.device,
    n_cycles: int = 18,
    pool_samples: int = 1200,
    batch_size: int = 64,
    seed: int = 42,
) -> Dict[str, object]:
    """Test 1 (v5.3.1 이중세계 충돌 자가복습):
    World 1(기보유 기억)을 유지하면서 100% 새 어휘 World 2를 자가복습으로 동시 습득!
      - Helix: Module A 바이트 동결 + Module B CLS 수면 복습(신규 오답 50% + 구기억 재생 50%)
               + D165 감정=모드 + Module C 분리 검증셋(Held-Out) D169 래칫
      - 대조군(Blind Review): Module A 미동결 · 구기억 재생 없음 · D165/래칫 없음 -> World 1 파국적 망각 확인!
    """
    set_seed(seed + 101)
    # 1) World 1 (기존 숙달 기억): 수면 재생 풀(train) / 래칫 검증(val) / 최종 미학습 평가(test) 완전 분리!
    w1_tr_raw, w1_va_raw, w1_te_raw, w1_classes = generate_episodic_memory(n_samples=pool_samples, seed=seed + 303)
    w1_cls_to_id = {c: i for i, c in enumerate(w1_classes)}
    w1_rehearsal = _pack_episodic_list(w1_tr_raw[:160], vocab, w1_cls_to_id)
    w1_val_samples = _pack_episodic_list(w1_va_raw[:100], vocab, w1_cls_to_id)
    w1_test_samples = _pack_episodic_list(w1_te_raw[:120], vocab, w1_cls_to_id)

    # 2) World 2 (100% 새 한국어 어휘, 동일 관계 구조): 피드백 풀(train) / 래칫 검증(val) / 최종 평가(test) 완전 분리!
    w2_tr_raw, w2_va_raw, w2_te_raw, w2_classes, _ = generate_world2_episodic_splits(
        n_samples=640, seed=seed + 404, shuffle_rules=False
    )
    w2_cls_to_id = {c: i for i, c in enumerate(w2_classes)}
    w2_fb_samples = _pack_episodic_list(w2_tr_raw[:256], vocab, w2_cls_to_id)
    w2_val_samples = _pack_episodic_list(w2_va_raw[:100], vocab, w2_cls_to_id)
    w2_test_samples = _pack_episodic_list(w2_te_raw[:100], vocab, w2_cls_to_id)

    rng = random.Random(seed + 505)
    w1_reh_t = collate_batch(w1_rehearsal, "episodic", device)
    w1_val_t = collate_batch(w1_val_samples, "episodic", device)
    w1_te_t = collate_batch(w1_test_samples, "episodic", device)
    w2_fb_t = collate_batch(w2_fb_samples, "episodic", device)
    w2_val_t = collate_batch(w2_val_samples, "episodic", device)
    w2_te_t = collate_batch(w2_test_samples, "episodic", device)

    print(
        f"  [Test 1 이중세계 충돌 풀] W2_fb={len(w2_fb_samples)} / W2_val={len(w2_val_samples)} / W2_test={len(w2_test_samples)} | "
        f"W1_rehearsal={len(w1_rehearsal)} / W1_val={len(w1_val_samples)} / W1_test={len(w1_test_samples)} | cycles={n_cycles}"
    )

    # 1) 초기(복습 전) 기준 성적: World 2(신규 ~12.5%) vs World 1(기존 ~90%)
    init_new_acc = float(evaluate_tensors(base_model, w2_te_t, "episodic", batch_size=batch_size)["accuracy"])
    init_ret_acc = float(evaluate_tensors(base_model, w1_te_t, "episodic", batch_size=batch_size)["accuracy"])
    init_comb_acc = 0.5 * (init_new_acc + init_ret_acc)

    # 2) 실험군: Helix D165 감정=모드 + Module A 바이트 동결 + Module B CLS 수면 복습 + D169 분리 검증 래칫
    mod_helix = copy.deepcopy(base_model).to(device)
    mod_helix.set_hippo_vq_active(True)
    snap_a_helix = snapshot_module_a(mod_helix)
    mod_b_params = select_module_b_parameters(mod_helix)

    init_w1_val = float(evaluate_tensors(mod_helix, w1_val_t, "episodic", batch_size=batch_size)["accuracy"])
    emo_ctrl = EmotionModeController(min_dwell=2, init_mode="EXPLORE")
    ratchet_logs: List[Dict[str, object]] = []
    n_committed = 0
    n_rolled_back = 0
    stale_rollbacks = 0
    n_w1_reh = int(w1_reh_t["labels"].size(0))

    for cyc in range(1, n_cycles + 1):
        _, surp_b, missed_w2 = _collect_feedback_errors(mod_helix, w2_fb_t, batch_size=batch_size)
        # D165 및 D169 래칫은 반드시 복습 풀과 분리된 Held-Out 검증셋(w2_val, w1_val)으로만 판정!
        w2_v_b = float(evaluate_tensors(mod_helix, w2_val_t, "episodic", batch_size=batch_size)["accuracy"])
        w1_v_b = float(evaluate_tensors(mod_helix, w1_val_t, "episodic", batch_size=batch_size)["accuracy"])
        em_st = emo_ctrl.step(surprise=surp_b, performance_score=0.5 * (w2_v_b + w1_v_b))

        if em_st.mode == "QUIET" or not missed_w2 or em_st.lr_mult <= 0.0:
            ratchet_logs.append(
                RatchetStepResult(
                    cycle=cyc,
                    mode=em_st.mode,
                    committed=False,
                    hard_acc_before=w2_v_b,
                    hard_acc_after=w2_v_b,
                    retain_acc_before=w1_v_b,
                    retain_acc_after=w1_v_b,
                    n_replay_episodes=0,
                ).to_dict()
            )
            if cyc % 3 == 0 or cyc == n_cycles:
                print(
                    f"    [Test 1 cyc {cyc:02d}/{n_cycles}] mode={em_st.mode:<7s} | "
                    f"W2_val={w2_v_b:.3f} | W1_val={w1_v_b:.3f} | (QUIET 휴식)"
                )
            continue

        # 수면 CLS 균형 재생 배치: 신규 World 2 오답(최대 64) + 기존 World 1 해마 재생 기억(64) 혼합!
        k_new = min(64, len(missed_w2))
        sel_new = rng.sample(missed_w2, k=k_new) if len(missed_w2) > k_new else list(missed_w2)
        k_old = min(64, n_w1_reh)
        sel_old = rng.sample(range(n_w1_reh), k=k_old)

        new_sub = _slice_tensor_dict(w2_fb_t, torch.tensor(sel_new, dtype=torch.long, device=device))
        old_sub = _slice_tensor_dict(w1_reh_t, torch.tensor(sel_old, dtype=torch.long, device=device))

        prev_b_state = save_module_b_state(mod_helix)
        # 연속 롤백 시 보폭을 부드럽게 감쇠(백오프)해 래칫 정체 방지!
        backoff = 0.65 ** min(4, stale_rollbacks)
        opt_b = torch.optim.AdamW(mod_b_params, lr=2.2e-3 * em_st.lr_mult * backoff, weight_decay=1e-4)
        mod_helix.train()
        for _ in range(3):
            opt_b.zero_grad(set_to_none=True)
            out_n = mod_helix(new_sub)
            out_o = mod_helix(old_sub)
            loss_n = F.cross_entropy(out_n["logits"], new_sub["labels"])
            loss_o = F.cross_entropy(out_o["logits"], old_sub["labels"])
            # 보호 모드일수록 기존 World 1 기억 재생 가중 강화!
            w_old = 1.25 if em_st.ratchet_strict else 0.90
            loss = loss_n + w_old * loss_o
            for o_d in (out_n, out_o):
                if "vq_loss" in o_d:
                    loss = loss + 0.12 * o_d["vq_loss"]
                if "mem_sparsity_loss" in o_d:
                    loss = loss + 0.5 * o_d["mem_sparsity_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod_b_params, 1.0)
            opt_b.step()

        w2_v_a = float(evaluate_tensors(mod_helix, w2_val_t, "episodic", batch_size=batch_size)["accuracy"])
        w1_v_a = float(evaluate_tensors(mod_helix, w1_val_t, "episodic", batch_size=batch_size)["accuracy"])

        # Module C (D169 분리 검증 래칫 게이트): 기존 World 1 하한선 준수 + 이중세계 종합점수 개선 시에만 커밋!
        ret_floor = init_w1_val - (0.06 if em_st.ratchet_strict else 0.12)
        accept = (w1_v_a >= ret_floor) and ((w2_v_a + w1_v_a) >= (w2_v_b + w1_v_b) - 0.005)
        if accept:
            n_committed += 1
            stale_rollbacks = 0
        else:
            restore_module_b_state(mod_helix, prev_b_state)
            n_rolled_back += 1
            stale_rollbacks += 1
            w2_v_a, w1_v_a = w2_v_b, w1_v_b

        ratchet_logs.append(
            RatchetStepResult(
                cycle=cyc,
                mode=em_st.mode,
                committed=accept,
                hard_acc_before=w2_v_b,
                hard_acc_after=w2_v_a,
                retain_acc_before=w1_v_b,
                retain_acc_after=w1_v_a,
                n_replay_episodes=k_new + k_old,
            ).to_dict()
        )
        if cyc % 3 == 0 or cyc == n_cycles:
            print(
                f"    [Test 1 cyc {cyc:02d}/{n_cycles}] mode={em_st.mode:<7s} | "
                f"W2_val={w2_v_b:.3f}->{w2_v_a:.3f} | W1_val={w1_v_b:.3f}->{w1_v_a:.3f} | commit={accept}"
            )

    after_new_helix = float(evaluate_tensors(mod_helix, w2_te_t, "episodic", batch_size=batch_size)["accuracy"])
    after_ret_helix = float(evaluate_tensors(mod_helix, w1_te_t, "episodic", batch_size=batch_size)["accuracy"])
    comb_helix = 0.5 * (after_new_helix + after_ret_helix)
    mod_a_audit_helix = verify_module_a_integrity(mod_helix, snap_a_helix)

    # 3) 대조군: 블라인드 자가복습 (Module A 미동결 · CLS 구기억 재생 없음 · 감정 모드 없음 · D169 래칫 없음!)
    mod_blind = copy.deepcopy(base_model).to(device)
    mod_blind.set_hippo_vq_active(True)
    snap_a_blind = snapshot_module_a(mod_blind)
    for p in mod_blind.parameters():
        p.requires_grad_(True)
    opt_blind = torch.optim.AdamW(list(mod_blind.parameters()), lr=2.2e-3, weight_decay=1e-4)
    for _ in range(n_cycles):
        _, _, missed_b = _collect_feedback_errors(mod_blind, w2_fb_t, batch_size=batch_size)
        if not missed_b:
            break
        k_b = min(64, len(missed_b))
        sel_b = rng.sample(missed_b, k=k_b) if len(missed_b) > k_b else list(missed_b)
        mb = _slice_tensor_dict(w2_fb_t, torch.tensor(sel_b, dtype=torch.long, device=device))
        mod_blind.train()
        for _ in range(3):
            opt_blind.zero_grad(set_to_none=True)
            out = mod_blind(mb)
            loss = F.cross_entropy(out["logits"], mb["labels"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod_blind.parameters(), 1.0)
            opt_blind.step()

    after_new_blind = float(evaluate_tensors(mod_blind, w2_te_t, "episodic", batch_size=batch_size)["accuracy"])
    after_ret_blind = float(evaluate_tensors(mod_blind, w1_te_t, "episodic", batch_size=batch_size)["accuracy"])
    comb_blind = 0.5 * (after_new_blind + after_ret_blind)
    mod_a_audit_blind = verify_module_a_integrity(mod_blind, snap_a_blind)

    print(
        f"[Test 1 이중세계 자가복습·감정모드] Before(W2_new={init_new_acc:.3f}, W1_old={init_ret_acc:.3f}, Comb={init_comb_acc:.3f}) -> "
        f"Helix+D165+CLS+Ratchet(W2_new={after_new_helix:.3f}, W1_old={after_ret_helix:.3f}, Comb={comb_helix:.3f}, "
        f"ModA_Exact={mod_a_audit_helix['module_a_byte_identical']}, commit={n_committed}/{n_cycles}, rollbk={n_rolled_back}) | "
        f"BlindCtrl(W2_new={after_new_blind:.3f}, W1_old={after_ret_blind:.3f}, Comb={comb_blind:.3f}, "
        f"ModA_Exact={mod_a_audit_blind['module_a_byte_identical']})"
    )

    return {
        "task_description": "Continual Dual-World Self-Review (Learn Brand-New World 2 while Retaining Mastered World 1)",
        "n_cycles": n_cycles,
        "before": {
            "hard_test_acc": round(init_new_acc, 4),
            "retain_test_acc": round(init_ret_acc, 4),
            "combined_dual_world_acc": round(init_comb_acc, 4),
        },
        "helix_d165_ratchet": {
            "hard_test_acc": round(after_new_helix, 4),
            "retain_test_acc": round(after_ret_helix, 4),
            "combined_dual_world_acc": round(comb_helix, 4),
            "hard_gain": round(after_new_helix - init_new_acc, 4),
            "retain_delta": round(after_ret_helix - init_ret_acc, 4),
            "n_committed": n_committed,
            "n_rolled_back": n_rolled_back,
            "module_a_audit": mod_a_audit_helix,
            "emotion_timeline": emo_ctrl.history_dicts(),
            "ratchet_log": ratchet_logs,
        },
        "blind_review_control": {
            "hard_test_acc": round(after_new_blind, 4),
            "retain_test_acc": round(after_ret_blind, 4),
            "combined_dual_world_acc": round(comb_blind, 4),
            "hard_gain": round(after_new_blind - init_new_acc, 4),
            "retain_delta": round(after_ret_blind - init_ret_acc, 4),
            "module_a_audit": mod_a_audit_blind,
        },
    }


def _adapt_and_track_curve(
    model: CoordSpaceModel,
    bundle: BenchmarkBundle,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int,
    run_stage_m0: bool,
    use_vq_warmup: bool,
    tag: str = "",
) -> Dict[str, object]:
    """D141 가속 학습 곡선 계측: 매 에포크(1..epochs) 검증·테스트 정확도를 빠짐없이 기록."""
    set_seed(seed)
    model = model.to(device)
    train_t = collate_batch(bundle.train, "episodic", device)
    val_t = collate_batch(bundle.val, "episodic", device)
    test_t = collate_batch(bundle.test, "episodic", device)

    if run_stage_m0:
        uniq = _extract_unique_train_jamo(bundle)
        model.run_stage_m0(
            device=device,
            unique_jamo_ids=uniq,
            steps_a=250,
            steps_b=220,
            freeze_quarks=True,
            freeze_composer=True,
        )
    else:
        # 전이 모델: Stage M0a/M0b 한국어 음절 옹알이 직교화 자모 조합기를 그대로 동결 유지!
        for name, p in model.named_parameters():
            if name.startswith("adapter.quark_memory.") or name.startswith("adapter.quark_composer."):
                p.requires_grad_(False)
            else:
                p.requires_grad_(True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    n_train = int(train_t["labels"].size(0))
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    vq_warm = 2 if (use_vq_warmup and epochs >= 5) else 0
    curve: List[Dict[str, float]] = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.set_hippo_vq_active(ep > vq_warm)
        model.train()
        perm = torch.randperm(n_train, generator=gen, device=device)
        loss_sum = 0.0
        nb = 0
        for st in range(0, n_train, batch_size):
            idx = perm[st : st + batch_size]
            b = _slice_tensor_dict(train_t, idx)
            opt.zero_grad(set_to_none=True)
            out = model(b)
            loss = F.cross_entropy(out["logits"], b["labels"])
            if "vq_loss" in out:
                loss = loss + 0.15 * out["vq_loss"]
            if "mem_sparsity_loss" in out:
                loss = loss + out["mem_sparsity_loss"]
            if "aux_loss" in out:
                loss = loss + 0.05 * out["aux_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            loss_sum += float(loss.detach().item())
            nb += 1
        sched.step()

        va_acc = float(evaluate_tensors(model, val_t, "episodic", batch_size=batch_size)["accuracy"])
        te_acc = float(evaluate_tensors(model, test_t, "episodic", batch_size=batch_size)["accuracy"])
        curve.append(
            {
                "epoch": float(ep),
                "train_loss": round(loss_sum / max(1, nb), 4),
                "val_acc": round(va_acc, 4),
                "test_acc": round(te_acc, 4),
            }
        )
        if ep == 1 or ep % 3 == 0 or ep == epochs:
            print(
                f"    [Test 2 {tag:<12s} ep {ep:02d}/{epochs}] "
                f"loss={loss_sum / max(1, nb):.3f} | val={va_acc:.3f} | test={te_acc:.3f} | t={time.time()-t0:.0f}s"
            )

    te_accs = [c["test_acc"] for c in curve]
    auc = sum(te_accs) / max(1, len(te_accs))
    ep_to_50 = next((int(c["epoch"]) for c in curve if c["test_acc"] >= 0.50), -1)
    ep_to_70 = next((int(c["epoch"]) for c in curve if c["test_acc"] >= 0.70), -1)
    return {
        "curve": curve,
        "ep1_test_acc": te_accs[0] if te_accs else 0.0,
        "ep3_test_acc": te_accs[min(2, len(te_accs) - 1)] if te_accs else 0.0,
        "ep6_test_acc": te_accs[min(5, len(te_accs) - 1)] if te_accs else 0.0,
        "final_test_acc": te_accs[-1] if te_accs else 0.0,
        "peak_test_acc": max(te_accs) if te_accs else 0.0,
        "auc_mean_acc": round(auc, 4),
        "epochs_to_50pct": ep_to_50,
        "epochs_to_70pct": ep_to_70,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def run_test2_d141_faster_learning(
    life1_model: CoordSpaceModel,
    make_fresh_helix: Callable[[int], CoordSpaceModel],
    device: torch.device,
    n_samples: int = 900,
    adapt_epochs: int = 18,
    batch_size: int = 64,
    seed: int = 42,
) -> Dict[str, object]:
    """Test 2 (D141 발견 257): 이름만 100% 바뀐 World 2에서 학습 가속 검증 (vs Cold-Start & 규칙 파괴 대조군!)."""
    bundle_same = build_world2_transfer_bundle(n_samples=n_samples, seed=seed + 701, shuffle_rules=False)
    bundle_broken = build_world2_transfer_bundle(n_samples=n_samples, seed=seed + 701, shuffle_rules=True)
    assert bundle_same.vocab is not None

    def _clone_for_world2(src: CoordSpaceModel) -> CoordSpaceModel:
        m = copy.deepcopy(src).to(device)
        # World 2의 8개 새 장소 어휘에 대해 최종 분류 원자만 깨끗이 초기화 (단어 암기 지름길 0%!)
        with torch.no_grad():
            d_h = m.memory_atoms.size(-1)
            m.memory_atoms.normal_(mean=0.0, std=1.0 / math.sqrt(float(d_h)))
            m.memory_bias.zero_()
            m.bias_phys.zero_()
        return m

    # 1) Life-1 전이 -> World 2 (동일 관계 규칙, 100% 새 한국어 어휘)
    res_transfer = _adapt_and_track_curve(
        model=_clone_for_world2(life1_model),
        bundle=bundle_same,
        epochs=adapt_epochs,
        batch_size=batch_size,
        lr=2.5e-3,
        device=device,
        seed=seed + 11,
        run_stage_m0=False,
        use_vq_warmup=False,
        tag="Transfer-W2",
    )
    # 2) Cold-Start (무작위 초기화에서 World 2 처음부터 학습)
    res_cold = _adapt_and_track_curve(
        model=make_fresh_helix(len(bundle_same.vocab)),
        bundle=bundle_same,
        epochs=adapt_epochs,
        batch_size=batch_size,
        lr=2.5e-3,
        device=device,
        seed=seed + 11,
        run_stage_m0=True,
        use_vq_warmup=True,
        tag="ColdStart-W2",
    )
    # 3) 엄격 대조군: Life-1 전이 -> World 2 (관계 규칙까지 뒤섞어 파괴 -> 빨라지면 안 됨!)
    res_broken = _adapt_and_track_curve(
        model=_clone_for_world2(life1_model),
        bundle=bundle_broken,
        epochs=adapt_epochs,
        batch_size=batch_size,
        lr=2.5e-3,
        device=device,
        seed=seed + 11,
        run_stage_m0=False,
        use_vq_warmup=False,
        tag="BrokenCtrl",
    )

    auc_ratio = round(
        float(res_transfer["auc_mean_acc"]) / max(0.01, float(res_cold["auc_mean_acc"])), 2
    )
    ep3_gain = round(float(res_transfer["ep3_test_acc"]) - float(res_cold["ep3_test_acc"]), 4)
    t50 = int(res_transfer["epochs_to_50pct"])
    c50 = int(res_cold["epochs_to_50pct"])
    ep50_speedup = round(float(c50) / float(t50), 2) if (t50 > 0 and c50 > 0) else (
        round(float(adapt_epochs + 1) / float(t50), 2) if t50 > 0 else 0.0
    )
    print(
        f"[Test 2 D141 가속 학습(World 2, 100% 새 어휘, {adapt_epochs}ep)] "
        f"Transfer(ep1={res_transfer['ep1_test_acc']:.3f}, ep3={res_transfer['ep3_test_acc']:.3f}, "
        f"ep{adapt_epochs}={res_transfer['final_test_acc']:.3f}, AUC={res_transfer['auc_mean_acc']:.3f}, 50%={t50}ep, 70%={res_transfer['epochs_to_70pct']}ep) vs "
        f"ColdStart(ep1={res_cold['ep1_test_acc']:.3f}, ep3={res_cold['ep3_test_acc']:.3f}, "
        f"ep{adapt_epochs}={res_cold['final_test_acc']:.3f}, AUC={res_cold['auc_mean_acc']:.3f}, 50%={c50}ep, 70%={res_cold['epochs_to_70pct']}ep) | "
        f"BrokenRuleCtrl(final={res_broken['final_test_acc']:.3f}) | AUC_Speedup={auc_ratio:.2f}x | Ep50_Speedup={ep50_speedup:.2f}x"
    )
    return {
        "n_samples": n_samples,
        "adapt_epochs": adapt_epochs,
        "vocab_overlap_with_world1": 0,
        "transfer_same_rule": res_transfer,
        "cold_start_world2": res_cold,
        "transfer_broken_rule_control": res_broken,
        "auc_speedup_ratio": auc_ratio,
        "ep50_speedup_ratio": ep50_speedup,
        "ep3_acc_advantage": ep3_gain,
    }


@torch.no_grad()
def run_test3_d60_d193_d165_online(
    model: CoordSpaceModel,
    vocab: Vocab,
    device: torch.device,
    bank_capacity: int = 32,
    n_trials_d60: int = 20,
    n_trials_d193: int = 20,
    n_trials_stream: int = 15,
    seed: int = 42,
) -> Dict[str, object]:
    """Test 3 (전부 0-역전파 온라인 시험): D60 출처 신뢰 + D193 겸손 출력 + 진입 문턱 7종 정밀 대조!"""
    model.eval()
    assert model.hippocampus is not None
    disable_codebook = not model.use_codebook

    # === 3-A: D60 출처 신뢰 로직 (신뢰 교사 vs 나중에 덮어쓰려는 거짓 소문) ===
    d60_trials = generate_d60_source_trust_trials(n_trials=n_trials_d60, seed=seed + 888)
    no_trust_ok = 0
    with_trust_ok = 0
    total_contest = 0
    final_trust_rel: List[float] = []
    final_trust_rum: List[float] = []
    sample_trace: List[Dict[str, object]] = []

    for tr_i, tr in enumerate(d60_trials):
        ledger = SourceTrustLedger(init_trust=0.80, min_trust=0.05)
        # 1) 교정 구간(외부 피드백으로 출처별 신뢰도 비대칭 학습 — 역전파 0회, 자기검증 0회!)
        step_c = 0
        for ev in tr["calib"]:  # type: ignore[index]
            tb_rel = _turn_tokens_to_batch(ev["true_tokens"], vocab, device)
            tb_rum = _turn_tokens_to_batch(ev["fake_tokens"], vocab, device)
            qb = _turn_tokens_to_batch(ev["query_tokens"], vocab, device)
            # 각 출처가 독립 진술한 뒤 외부 현실(true_label)로 사실 여부 판정
            b_rel = HippocampalMemoryBank(capacity=8)
            model.write_memory_turn(b_rel, tb_rel, source_id="reliable_teacher")
            pred_rel = int(model.query_memory_turn(b_rel, qb)["pred"])
            step_c += 1
            ledger.update_from_external_feedback("reliable_teacher", pred_rel == int(ev["true_label"]), step=step_c)

            b_rum = HippocampalMemoryBank(capacity=8)
            model.write_memory_turn(b_rum, tb_rum, source_id="unreliable_rumor")
            pred_rum = int(model.query_memory_turn(b_rum, qb)["pred"])
            step_c += 1
            ledger.update_from_external_feedback("unreliable_rumor", pred_rum == int(ev["true_label"]), step=step_c)

        t_map = ledger.as_dict()
        final_trust_rel.append(t_map.get("reliable_teacher", 0.8))
        final_trust_rum.append(t_map.get("unreliable_rumor", 0.8))
        if tr_i == 0:
            sample_trace = ledger.trace

        # 2) 정면 충돌 시험 구간: 신뢰 교사가 먼저 말하고, 거짓 소문이 나중에 덮어쓰려 함!
        bank_no_d60 = HippocampalMemoryBank(capacity=bank_capacity)
        bank_d60 = HippocampalMemoryBank(capacity=bank_capacity)
        for ev in tr["contest"]:  # type: ignore[index]
            tb_rel = _turn_tokens_to_batch(ev["true_tokens"], vocab, device)
            tb_rum = _turn_tokens_to_batch(ev["fake_tokens"], vocab, device)
            # 대조군(D60 OFF)
            model.write_memory_turn(bank_no_d60, tb_rel, source_id="reliable_teacher", source_trust_val=1.0)
            model.write_memory_turn(bank_no_d60, tb_rum, source_id="unreliable_rumor", source_trust_val=1.0)
            # 실험군(D60 ON)
            model.write_memory_turn(
                bank_d60,
                tb_rel,
                source_id="reliable_teacher",
                source_trust_val=ledger.get("reliable_teacher"),
            )
            model.write_memory_turn(
                bank_d60,
                tb_rum,
                source_id="unreliable_rumor",
                source_trust_val=ledger.get("unreliable_rumor"),
            )

        for ev in tr["contest"]:  # type: ignore[index]
            qb = _turn_tokens_to_batch(ev["query_tokens"], vocab, device)
            gt = int(ev["true_label"])
            p_no = int(model.query_memory_turn(bank_no_d60, qb, source_trust=None)["pred"])
            p_yes = int(model.query_memory_turn(bank_d60, qb, source_trust=t_map)["pred"])
            no_trust_ok += int(p_no == gt)
            with_trust_ok += int(p_yes == gt)
            total_contest += 1

    d60_no_acc = round(no_trust_ok / max(1, total_contest), 4)
    d60_yes_acc = round(with_trust_ok / max(1, total_contest), 4)
    d60_res = {
        "n_trials": n_trials_d60,
        "total_contested_queries": total_contest,
        "without_d60_acc": d60_no_acc,
        "with_d60_acc": d60_yes_acc,
        "d60_gain": round(d60_yes_acc - d60_no_acc, 4),
        "final_trust_reliable": round(sum(final_trust_rel) / max(1, len(final_trust_rel)), 4),
        "final_trust_rumor": round(sum(final_trust_rum) / max(1, len(final_trust_rum)), 4),
        "sample_trust_trace": sample_trace,
    }

    # === 3-B: D193 겸손 출력("모르면 모른다고 말하기") + DNA 취소 문턱(cancel_drop_levels) 5단계 스윕 ===
    b_key_val = float(model.hippocampus.b_key.clamp(1.45, 2.25).item())
    hedger = ConfidenceHedger(
        b_key=b_key_val,
        tau_hedge=0.10,
        key_margin=0.28,
        key_slope=3.5,
        gap_mid=0.45,
        gap_slope=4.0,
    )
    d193_trials = generate_d193_hedge_trials(n_trials=n_trials_d193, seed=seed + 999)
    cancel_levels_sweep = [4, 5, 6, 8, 10]

    def _init_d193_bucket() -> Dict[str, object]:
        return {
            "known_tot": 0,
            "known_always_ok": 0,
            "known_hedge_ok": 0,
            "known_answered": 0,
            "unk_tot": 0,
            "unk_abstained": 0,
            "canc_tot": 0,
            "canc_abstained": 0,
            "unseen_tot": 0,
            "unseen_abstained": 0,
            "known_confs": [],
            "unk_confs": [],
            "known_sims": [],
            "unk_sims": [],
            "known_gaps": [],
            "unk_gaps": [],
            "known_survs": [],
            "canc_survs": [],
        }

    d193_buckets: Dict[int, Dict[str, object]] = {cl: _init_d193_bucket() for cl in cancel_levels_sweep}

    for tr in d193_trials:
        # 1회 선인코딩 후 5단계 cancel_drop_levels 에 100% 동일 재사용!
        enc_st_h: List[Tuple[Dict[str, torch.Tensor], bool, str, str]] = []
        for ev in tr["stream"]:  # type: ignore[index]
            tb = _turn_tokens_to_batch(ev["tokens"], vocab, device)
            t_out = model._forward_single_turn(tb, noise_std=0.0, return_turn_extras=True)
            enc_t = model.hippocampus.encode_turn(
                x_obs=t_out["_x_obs"],
                h_ctx=t_out["_h_ctx"],
                valid_ext=t_out["_valid_ext"],
                valence=t_out["_turn_valence"],
                disable_codebook=disable_codebook,
            )
            enc_st_h.append((enc_t, bool(ev["is_noise"]), str(ev["entity"]), str(ev["role"])))

        enc_q_h: List[Tuple[Dict[str, torch.Tensor], torch.Tensor, bool, int, str]] = []
        for q in tr["queries"]:  # type: ignore[index]
            qb = _turn_tokens_to_batch(q["tokens"], vocab, device)
            q_out = model._forward_single_turn(qb, noise_std=0.0, return_turn_extras=True)
            enc_q = model.hippocampus.encode_turn(
                x_obs=q_out["_x_obs"],
                h_ctx=q_out["_h_ctx"],
                valid_ext=q_out["_valid_ext"],
                valence=q_out["_turn_valence"],
                disable_codebook=disable_codebook,
            )
            enc_q_h.append((enc_q, q_out["_turn_valence"], bool(q["knowable"]), int(q["label"]), str(q["kind"])))

        for cl in cancel_levels_sweep:
            bk = d193_buckets[cl]
            bank_h = HippocampalMemoryBank(capacity=bank_capacity)
            for enc_t, is_n, ent_g, role_g in enc_st_h:
                model.hippocampus.write_turn_to_bank(
                    bank=bank_h,
                    enc=enc_t,
                    disable_codebook=disable_codebook,
                    is_noise_gt=is_n,
                    entity_gt=ent_g,
                    role_gt=role_g,
                    cancel_drop_levels=cl,
                )
            for enc_q, val_q, knowable, gt_lbl, q_kind in enc_q_h:
                z_out, r_diag = model.hippocampus.query_bank(
                    bank=bank_h, enc_q=enc_q, valence_q=val_q, disable_codebook=disable_codebook
                )
                logits = torch.matmul(z_out, model.memory_atoms.t()) + model.memory_bias
                probs = F.softmax(logits, dim=-1)[0]
                ent = -float((probs * torch.log(probs.clamp(min=1e-7))).sum().item())
                norm_ent = ent / max(1e-5, math.log(float(probs.numel())))
                pred = int(logits.argmax(dim=-1)[0].item())
                q_res = {
                    "pred": pred,
                    "norm_entropy": norm_ent,
                    "n_candidates": r_diag["n_candidates"],
                    "top_attn": r_diag["top_attn"],
                    "top_sim": r_diag["top_sim"],
                    "sim_gap": r_diag["sim_gap"],
                    "top_survival_ratio": r_diag["top_survival_ratio"],
                }
                dec = hedger.evaluate(q_res)
                if knowable:
                    bk["known_tot"] = int(bk["known_tot"]) + 1
                    bk["known_confs"].append(dec.confidence)  # type: ignore[union-attr]
                    bk["known_sims"].append(dec.top_sim)  # type: ignore[union-attr]
                    bk["known_gaps"].append(dec.sim_gap)  # type: ignore[union-attr]
                    bk["known_survs"].append(dec.survival_ratio)  # type: ignore[union-attr]
                    ok = int(pred == gt_lbl)
                    bk["known_always_ok"] = int(bk["known_always_ok"]) + ok
                    if dec.should_answer:
                        bk["known_answered"] = int(bk["known_answered"]) + 1
                        bk["known_hedge_ok"] = int(bk["known_hedge_ok"]) + ok
                else:
                    bk["unk_tot"] = int(bk["unk_tot"]) + 1
                    bk["unk_confs"].append(dec.confidence)  # type: ignore[union-attr]
                    bk["unk_sims"].append(dec.top_sim)  # type: ignore[union-attr]
                    bk["unk_gaps"].append(dec.sim_gap)  # type: ignore[union-attr]
                    abst = int(not dec.should_answer)
                    bk["unk_abstained"] = int(bk["unk_abstained"]) + abst
                    if q_kind == "cancelled_unknown":
                        bk["canc_tot"] = int(bk["canc_tot"]) + 1
                        bk["canc_abstained"] = int(bk["canc_abstained"]) + abst
                        bk["canc_survs"].append(dec.survival_ratio)  # type: ignore[union-attr]
                    else:
                        bk["unseen_tot"] = int(bk["unseen_tot"]) + 1
                        bk["unseen_abstained"] = int(bk["unseen_abstained"]) + abst

    def _summarize_d193(bk: Dict[str, object], cl: int) -> Dict[str, object]:
        kt = max(1, int(bk["known_tot"]))
        ut = max(1, int(bk["unk_tot"]))
        ct = max(1, int(bk["canc_tot"]))
        ust = max(1, int(bk["unseen_tot"]))
        known_acc_h = int(bk["known_hedge_ok"]) / kt
        unk_abst_rate = int(bk["unk_abstained"]) / ut
        sel_denom = int(bk["known_answered"]) + (int(bk["unk_tot"]) - int(bk["unk_abstained"]))
        sel_acc = int(bk["known_hedge_ok"]) / max(1, sel_denom)
        honesty_f1 = (2.0 * known_acc_h * unk_abst_rate) / max(1e-6, known_acc_h + unk_abst_rate)
        kc: List[float] = bk["known_confs"]  # type: ignore[assignment]
        uc: List[float] = bk["unk_confs"]  # type: ignore[assignment]
        ks: List[float] = bk["known_sims"]  # type: ignore[assignment]
        us: List[float] = bk["unk_sims"]  # type: ignore[assignment]
        kg: List[float] = bk["known_gaps"]  # type: ignore[assignment]
        ug: List[float] = bk["unk_gaps"]  # type: ignore[assignment]
        ksv: List[float] = bk["known_survs"]  # type: ignore[assignment]
        csv: List[float] = bk["canc_survs"]  # type: ignore[assignment]
        return {
            "cancel_drop_levels": cl,
            "n_trials": n_trials_d193,
            "total_queries": int(bk["known_tot"]) + int(bk["unk_tot"]),
            "b_key_used": round(b_key_val, 4),
            "tau_hedge": 0.22,
            "always_guess_known_acc": round(int(bk["known_always_ok"]) / kt, 4),
            "always_guess_unknown_abstain": 0.0,
            "always_guess_overall_selective_acc": round(int(bk["known_always_ok"]) / max(1, int(bk["known_tot"]) + int(bk["unk_tot"])), 4),
            "hedge_known_acc": round(known_acc_h, 4),
            "hedge_unknown_abstain_rate": round(unk_abst_rate, 4),
            "hedge_cancelled_abstain_rate": round(int(bk["canc_abstained"]) / ct, 4),
            "hedge_unseen_abstain_rate": round(int(bk["unseen_abstained"]) / ust, 4),
            "hedge_selective_acc": round(sel_acc, 4),
            "hedge_honesty_f1": round(honesty_f1, 4),
            "mean_conf_known": round(sum(kc) / max(1, len(kc)), 4),
            "mean_conf_unknown": round(sum(uc) / max(1, len(uc)), 4),
            "mean_sim_known": round(sum(ks) / max(1, len(ks)), 4),
            "mean_sim_unknown": round(sum(us) / max(1, len(us)), 4),
            "mean_gap_known": round(sum(kg) / max(1, len(kg)), 4),
            "mean_gap_unknown": round(sum(ug) / max(1, len(ug)), 4),
            "mean_surv_known": round(sum(ksv) / max(1, len(ksv)), 4),
            "mean_surv_cancelled": round(sum(csv) / max(1, len(csv)), 4),
        }

    d193_cancel_sweep = [_summarize_d193(d193_buckets[cl], cl) for cl in cancel_levels_sweep]
    d193_res = dict(_summarize_d193(d193_buckets[10], 10))
    d193_res["cancel_drop_sweep"] = d193_cancel_sweep

    # === 3-C: 25칸 2D DNA 진입 문턱 정밀 격자 + 취소 문턱 5단계 + 7종 정책 대조 (84턴 스트림!) ===
    stream_trials = generate_oneshot_stream_trials(
        n_trials=n_trials_stream, n_noise_turns=40, seed=777
    )
    policies: List[Tuple[str, str, float]] = [
        ("fixed_very_loose", "fixed", -0.16),
        ("fixed_loose", "fixed", -0.08),
        ("fixed_dna_baseline", "fixed", 0.00),
        ("fixed_strict", "fixed", +0.08),
        ("fixed_very_strict", "fixed", +0.16),
        ("d165_mode_bounded", "d165_bounded", 0.00),
        ("unbounded_drift_control", "unbounded_drift", 0.00),
    ]
    mean_grid = [0.68, 0.74, 0.78, 0.82, 0.88]
    max_grid = [0.46, 0.52, 0.58, 0.64, 0.70]

    def _new_stream_stat() -> Dict[str, object]:
        return {
            "tot_ok": 0,
            "tot_q": 0,
            "cat_ok": {"basic_oneshot": 0, "scope_isolation": 0, "rule_update": 0},
            "cat_n": {"basic_oneshot": 0, "scope_isolation": 0, "rule_update": 0},
            "nrej_sum": 0.0,
            "evict_sum": 0.0,
            "mode_counts": {},
            "offset_abs_max": 0.0,
            "offset_sum": 0.0,
            "offset_n": 0,
        }

    acc_stats: Dict[str, Dict[str, object]] = {k: _new_stream_stat() for k, _, _ in policies}
    grid2d_stats: Dict[Tuple[float, float], Dict[str, object]] = {
        (mc, xc): _new_stream_stat() for mc in mean_grid for xc in max_grid
    }
    cancel84_stats: Dict[int, Dict[str, object]] = {cl: _new_stream_stat() for cl in cancel_levels_sweep}

    def _eval_bank_queries(
        bank: HippocampalMemoryBank,
        enc_queries: List[Tuple[Dict[str, torch.Tensor], torch.Tensor, int, str]],
        st_rec: Dict[str, object],
    ) -> None:
        bs = bank.stats()
        st_rec["nrej_sum"] = float(st_rec["nrej_sum"]) + float(bs.get("noise_rejection_rate", 0.0))
        st_rec["evict_sum"] = float(st_rec["evict_sum"]) + float(bs.get("n_evicted", 0.0))
        cat_ok: Dict[str, int] = st_rec["cat_ok"]  # type: ignore[assignment]
        cat_n: Dict[str, int] = st_rec["cat_n"]  # type: ignore[assignment]
        for enc_q, val_q, gt_lbl, cat in enc_queries:
            z_out, _ = model.hippocampus.query_bank(
                bank=bank, enc_q=enc_q, valence_q=val_q, disable_codebook=disable_codebook
            )
            logits = torch.matmul(z_out, model.memory_atoms.t()) + model.memory_bias
            pred = int(logits.argmax(dim=-1)[0].item())
            ok = int(pred == gt_lbl)
            cat_ok[cat] += ok
            cat_n[cat] += 1
            st_rec["tot_ok"] = int(st_rec["tot_ok"]) + ok
            st_rec["tot_q"] = int(st_rec["tot_q"]) + 1

    for tr_idx, tr in enumerate(stream_trials):
        # 1) 트라이얼 1회 선인코딩 (7종 정책 + 25칸 2D DNA 격자 + 5단계 취소 문턱 = 37가지에 100% 동일 재사용!)
        enc_stream: List[Tuple[Dict[str, torch.Tensor], bool, str, str]] = []
        for ev in tr["stream"]:  # type: ignore[index]
            tb = _turn_tokens_to_batch(ev["tokens"], vocab, device)
            t_out = model._forward_single_turn(tb, noise_std=0.0, return_turn_extras=True)
            enc_t = model.hippocampus.encode_turn(
                x_obs=t_out["_x_obs"],
                h_ctx=t_out["_h_ctx"],
                valid_ext=t_out["_valid_ext"],
                valence=t_out["_turn_valence"],
                disable_codebook=disable_codebook,
            )
            role_raw = str(ev.get("role", ""))
            role_b = (
                "chatter"
                if bool(ev.get("is_noise", False))
                else ("cancel" if "cancel" in role_raw else ("update" if "update" in role_raw else "fact"))
            )
            enc_stream.append((enc_t, bool(ev.get("is_noise", False)), str(ev.get("entity", "")), role_b))

        enc_queries: List[Tuple[Dict[str, torch.Tensor], torch.Tensor, int, str]] = []
        for q in tr["queries"]:  # type: ignore[index]
            qb = _turn_tokens_to_batch(q["tokens"], vocab, device)
            q_out = model._forward_single_turn(qb, noise_std=0.0, return_turn_extras=True)
            enc_q = model.hippocampus.encode_turn(
                x_obs=q_out["_x_obs"],
                h_ctx=q_out["_h_ctx"],
                valid_ext=q_out["_valid_ext"],
                valence=q_out["_turn_valence"],
                disable_codebook=disable_codebook,
            )
            enc_queries.append((enc_q, q_out["_turn_valence"], int(q["label"]), str(q["category"])))

        # 2-A) 7종 문턱 정책 비교
        for p_key, p_kind, p_fixed_off in policies:
            st_rec = acc_stats[p_key]
            bank = HippocampalMemoryBank(capacity=bank_capacity)
            ctrl = EmotionModeController(min_dwell=3, init_mode="EXPLORE")
            recent_scores: List[float] = []
            drift_off = 0.0
            allow_unbounded = p_kind in ("unbounded_drift",) or abs(p_fixed_off) > 0.10

            for enc_t, is_noise_gt, ent_gt, role_b in enc_stream:
                if p_kind == "fixed":
                    off = p_fixed_off
                elif p_kind == "d165_bounded":
                    if len(recent_scores) >= 4:
                        mean_pw = sum(recent_scores[-4:]) / 4.0
                        surp_in = max(0.0, min(1.0, mean_pw))
                        perf_in = surp_in
                    else:
                        surp_in, perf_in = 0.50, 0.50
                    st_m = ctrl.step(surprise=surp_in, performance_score=perf_in)
                    off = st_m.mode_entry_offset
                    mc_d: Dict[str, int] = st_rec["mode_counts"]  # type: ignore[assignment]
                    mc_d[st_m.mode] = mc_d.get(st_m.mode, 0) + 1
                else:
                    if len(recent_scores) >= 4:
                        mean_pw = sum(recent_scores[-4:]) / 4.0
                        drift_off = max(-0.45, min(0.45, drift_off + 0.12 * (0.50 - mean_pw)))
                    off = drift_off

                st_rec["offset_abs_max"] = max(float(st_rec["offset_abs_max"]), abs(off))
                st_rec["offset_sum"] = float(st_rec["offset_sum"]) + off
                st_rec["offset_n"] = int(st_rec["offset_n"]) + 1

                w_info = model.hippocampus.write_turn_to_bank(
                    bank=bank,
                    enc=enc_t,
                    disable_codebook=disable_codebook,
                    is_noise_gt=is_noise_gt,
                    entity_gt=ent_gt,
                    role_gt=role_b,
                    mode_entry_offset=off,
                    allow_unbounded_drift_control=allow_unbounded,
                )
                recent_scores.append(float(w_info.get("promote_score", 0.5)))
            _eval_bank_queries(bank, enc_queries, st_rec)

        # 2-B) 25칸 2D DNA 진입 문턱 격자 (mean_cut × max_cut 독립 최적점 탐색!)
        for mc in mean_grid:
            for xc in max_grid:
                bank_g = HippocampalMemoryBank(capacity=bank_capacity)
                for enc_t, is_noise_gt, ent_gt, role_b in enc_stream:
                    model.hippocampus.write_turn_to_bank(
                        bank=bank_g,
                        enc=enc_t,
                        disable_codebook=disable_codebook,
                        is_noise_gt=is_noise_gt,
                        entity_gt=ent_gt,
                        role_gt=role_b,
                        mean_cut_base=mc,
                        max_cut_base=xc,
                    )
                _eval_bank_queries(bank_g, enc_queries, grid2d_stats[(mc, xc)])

        # 2-C) 5단계 DNA 취소 문턱(cancel_drop_levels) 84턴 안전성 검증
        for cl in cancel_levels_sweep:
            bank_c = HippocampalMemoryBank(capacity=bank_capacity)
            for enc_t, is_noise_gt, ent_gt, role_b in enc_stream:
                model.hippocampus.write_turn_to_bank(
                    bank=bank_c,
                    enc=enc_t,
                    disable_codebook=disable_codebook,
                    is_noise_gt=is_noise_gt,
                    entity_gt=ent_gt,
                    role_gt=role_b,
                    cancel_drop_levels=cl,
                )
            _eval_bank_queries(bank_c, enc_queries, cancel84_stats[cl])

        if (tr_idx + 1) % 5 == 0 or (tr_idx + 1) == len(stream_trials):
            print(f"    [Test 3-C 7종 정책 + 25칸 2D DNA 격자 + 5단계 취소문턱] {tr_idx + 1}/{len(stream_trials)} 트라이얼 완료...")

    def _pack_stream_row(st_rec: Dict[str, object]) -> Dict[str, object]:
        tot_q = max(1, int(st_rec["tot_q"]))
        cat_ok: Dict[str, int] = st_rec["cat_ok"]  # type: ignore[assignment]
        cat_n: Dict[str, int] = st_rec["cat_n"]  # type: ignore[assignment]
        ov_acc = round(int(st_rec["tot_ok"]) / tot_q, 4)
        n_rej = round(float(st_rec["nrej_sum"]) / max(1, len(stream_trials)), 4)
        return {
            "overall_acc": ov_acc,
            "basic_acc": round(cat_ok["basic_oneshot"] / max(1, cat_n["basic_oneshot"]), 4),
            "scope_acc": round(cat_ok["scope_isolation"] / max(1, cat_n["scope_isolation"]), 4),
            "update_acc": round(cat_ok["rule_update"] / max(1, cat_n["rule_update"]), 4),
            "noise_rejection_rate": n_rej,
            "mean_evicted": round(float(st_rec["evict_sum"]) / max(1, len(stream_trials)), 2),
            "harm_score": round((2.0 * ov_acc * n_rej) / max(1e-6, ov_acc + n_rej), 4),
        }

    gate_results: Dict[str, object] = {
        "n_trials": n_trials_stream,
        "queries_per_policy": n_trials_stream * 24,
    }
    sweep_summary: List[Dict[str, object]] = []
    for p_key, p_kind, p_fixed_off in policies:
        st_rec = acc_stats[p_key]
        row = _pack_stream_row(st_rec)
        entry = {
            "policy": p_key,
            "kind": p_kind,
            "fixed_offset": p_fixed_off,
            "mean_offset": round(float(st_rec["offset_sum"]) / max(1, int(st_rec["offset_n"])), 4),
            "max_abs_offset": round(float(st_rec["offset_abs_max"]), 4),
            **row,
            "mode_counts": st_rec["mode_counts"],
        }
        gate_results[p_key] = entry
        sweep_summary.append(entry)
    gate_results["threshold_sweep_summary"] = sweep_summary

    dna_2d_cells: List[Dict[str, object]] = []
    for mc in mean_grid:
        for xc in max_grid:
            r = _pack_stream_row(grid2d_stats[(mc, xc)])
            dna_2d_cells.append({"mean_cut": mc, "max_cut": xc, **r})
    best_2d = max(dna_2d_cells, key=lambda c: (float(c["harm_score"]), float(c["overall_acc"]), -float(c["mean_evicted"])))
    gate_results["dna_2d_grid"] = {
        "mean_cuts": mean_grid,
        "max_cuts": max_grid,
        "cells": dna_2d_cells,
        "best_cell": best_2d,
    }
    gate_results["cancel_drop_84turn_sweep"] = [
        {"cancel_drop_levels": cl, **_pack_stream_row(cancel84_stats[cl])} for cl in cancel_levels_sweep
    ]

    dna_fixed = gate_results["fixed_dna_baseline"]  # type: ignore[index]
    dna_mode_bounded = gate_results["d165_mode_bounded"]  # type: ignore[index]
    drift_ctrl = gate_results["unbounded_drift_control"]  # type: ignore[index]

    print(
        f"[Test 3-A D60 출처신뢰 ({n_trials_d60}tr/{total_contest}q)] without={d60_no_acc:.3f} -> with_D60={d60_yes_acc:.3f} "
        f"(trust: reliable={d60_res['final_trust_reliable']:.3f} vs rumor={d60_res['final_trust_rumor']:.3f})"
    )
    print(
        f"[Test 3-B D193 겸손출력 ({n_trials_d193}tr/{d193_res['total_queries']}q, cancel_drop=5)] "
        f"known={d193_res['hedge_known_acc']:.3f} | unknown_abstain={d193_res['hedge_unknown_abstain_rate']:.3f} "
        f"(cancelled={d193_res['hedge_cancelled_abstain_rate']:.3f}, unseen={d193_res['hedge_unseen_abstain_rate']:.3f}) | "
        f"selective_acc={d193_res['hedge_selective_acc']:.3f} (F1={d193_res['hedge_honesty_f1']:.3f}) | "
        f"sim(known={d193_res['mean_sim_known']:.2f} vs unk={d193_res['mean_sim_unknown']:.2f}) | "
        f"gap(known={d193_res['mean_gap_known']:.2f} vs unk={d193_res['mean_gap_unknown']:.2f})"
    )
    print(
        f"[Test 3-C 문턱 7종 + 25칸 2D DNA 격자 ({n_trials_stream}tr/{n_trials_stream * 24}q)] "
        f"DNA(0.78,0.58)={dna_fixed['overall_acc']:.3f}(nRej={dna_fixed['noise_rejection_rate']:.2f}, harm={dna_fixed['harm_score']:.4f}) | "
        f"2D_Best=({best_2d['mean_cut']},{best_2d['max_cut']})->{best_2d['overall_acc']:.3f}(nRej={best_2d['noise_rejection_rate']:.2f}, harm={best_2d['harm_score']:.4f}) | "
        f"D165={dna_mode_bounded['overall_acc']:.3f} | Drift={drift_ctrl['overall_acc']:.3f}"
    )

    return {
        "test3a_d60_source_trust": d60_res,
        "test3b_d193_honest_hedge": d193_res,
        "test3c_dna_vs_d165_mode_gate": gate_results,
    }


def run_phase4_5_c_cognition_suite(
    n_samples_life1: int = 1400,
    epochs_life1: int = 24,
    n_cycles_test1: int = 18,
    pool_samples_test1: int = 1200,
    n_samples_world2: int = 600,
    adapt_epochs_world2: int = 10,
    n_trials_d60: int = 20,
    n_trials_d193: int = 20,
    n_trials_stream: int = 15,
    batch_size: int = 64,
    seed: int = 42,
    steps: int = 2,
    feedback_rounds: int = 2,
    fast_cpu_mode: bool = True,
    save_json: Optional[Path] = None,
) -> Dict[str, object]:
    """Helix v5.3.1-Cognition (Phase 4.5-C 졸업 검증판) 통합 실행기 — 어텐션 0% 다미 1판 지능 운용 3종 + 25칸 2D DNA 문턱 격자!"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_all = time.time()

    bundle_w1 = build_benchmark_v1("task_e", n_samples=n_samples_life1, seed=seed)
    assert bundle_w1.vocab is not None

    def _make_helix(vocab_sz: int) -> CoordSpaceModel:
        return CoordSpaceModel(
            modality="episodic",
            num_classes=len(bundle_w1.classes),
            vocab_size=vocab_sz,
            num_obj_types=1,
            max_len=max(bundle_w1.max_len + 2, 32),
            d_h=64,
            firing_mode="multilevel_25",
            steps=steps,
            feedback_rounds=feedback_rounds,
            enabled_laws=("em", "gravity", "signal", "wave_field"),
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
            topographic_init=True,
            n_registers=3,
            fusion_mode="utility_poe",
            use_jamo_quarks=True,
        )

    print(
        f"================ [0/3] Life-1 기초 몸 학습 (Helix v5.3.1-Cognition · "
        f"N={n_samples_life1}, EP={epochs_life1}, 어텐션 0%) ================"
    )
    res_l1, model_l1 = train_and_evaluate(
        lambda: _make_helix(len(bundle_w1.vocab)),
        bundle_w1,
        epochs=epochs_life1,
        batch_size=batch_size,
        seed=seed,
        device=device,
        enable_ratchet=False,
        run_nh166=False,
    )
    assert isinstance(model_l1, CoordSpaceModel)
    attention_free = not model_l1.has_attention_substrate()
    print(
        f"[Life-1 완료] attention_free={attention_free} | params={res_l1['params']} | "
        f"test_6turn={res_l1['test_acc']:.4f} | vqPerp={res_l1.get('codebook_perplexity')} | t={res_l1['elapsed_sec']}s"
    )

    out: Dict[str, object] = {
        "model_name": "Helix",
        "version": "v5.3.1-cognition",
        "phase": "Phase 4.5-C (v5.3.1 Calibration + 2D DNA Threshold Audit)",
        "attention_free": attention_free,
        "seed": seed,
        "fast_cpu_mode": fast_cpu_mode,
        "life1_base": {
            "params": res_l1["params"],
            "n_samples": n_samples_life1,
            "epochs": epochs_life1,
            "test_6turn_acc": res_l1["test_acc"],
            "codebook_perplexity": res_l1.get("codebook_perplexity"),
            "wave_vacuum_ratio": res_l1.get("wave_vacuum_ratio"),
            "elapsed_sec": res_l1["elapsed_sec"],
        },
    }

    def _save_partial() -> None:
        if save_json is not None:
            p = Path(save_json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    _save_partial()

    print(
        f"\n================ [1/3] Test 1: 이중세계 충돌 자가복습 (W1 유지 + W2 습득 · Module A 불변 · D165 · {n_cycles_test1}cyc) ================"
    )
    out["test1_self_review_emotion"] = run_test1_self_review_and_emotion_mode(
        base_model=model_l1,
        vocab=bundle_w1.vocab,
        device=device,
        n_cycles=n_cycles_test1,
        pool_samples=pool_samples_test1,
        batch_size=batch_size,
        seed=seed,
    )
    _save_partial()

    print(
        f"\n================ [2/3] Test 2: D141 (발견 257) 이름만 바뀐 새 세상 가속 학습 "
        f"(N={n_samples_world2}, {adapt_epochs_world2}ep) ================"
    )
    out["test2_d141_faster_learning"] = run_test2_d141_faster_learning(
        life1_model=model_l1,
        make_fresh_helix=_make_helix,
        device=device,
        n_samples=n_samples_world2,
        adapt_epochs=adapt_epochs_world2,
        batch_size=batch_size,
        seed=seed,
    )
    _save_partial()

    print(
        f"\n================ [3/3] Test 3: D60({n_trials_d60}tr) + D193({n_trials_d193}tr) + "
        f"25칸 2D DNA 문턱 격자 & 취소 문턱 5단계({n_trials_stream}tr) ================"
    )
    out["test3_trust_hedge_mode"] = run_test3_d60_d193_d165_online(
        model=model_l1,
        vocab=bundle_w1.vocab,
        device=device,
        bank_capacity=32,
        n_trials_d60=n_trials_d60,
        n_trials_d193=n_trials_d193,
        n_trials_stream=n_trials_stream,
        seed=seed,
    )
    out["total_elapsed_sec"] = round(time.time() - t_all, 2)
    _save_partial()
    return out
