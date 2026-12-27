r"""Dami `v17.0 (Prism-Field 3.5)` vs `PF 2.0 (v16.0 Control)` 1:1 공정 실전 검증 파이프라인 (`0% Attention · 0% Softmax`).

동일 체급(`~33M`, `D=384` 복소 = `768` 실수, `8`층) · 동일 시드 · 동일 `D139_clean = True` 3중 방화벽 코퍼스 ·
동일 `1,600`스텝(`Stage 1 800` InfoNCE+MWM+180° ANC + `Stage 2 800` 이중 Bi+Cross MCQ) 조건에서
**`Prism-Field 2.0 (기준선)`** 과 **`Prism-Field 3.5 / Dami v17.0` (`P2 한정 + P3 리만 + P4 심플렉틱 + P5 웨이블릿 + P7 OAM + P10 광학 렌즈`)** 를
정면 대조하여 아래 전 항목을 실측한다:
  1. **봉인 수능(`702`Q) + 공식 SAT(`206`Q) = `908`문항** (전체 · 수능 · SAT · 부정 문항 · 장문 · 정직 기권 정밀도 · 평가 속도)
  2. **나머지 6대 공개 벤치마크 (`MMLU · KMMLU · ARC-Challenge · TruthfulQA · HellaSwag · WinoGrande`, 총 `7,429`Q!)**
  3. **전구간 파동 X-Ray & 극한 스트레스 감사**:
     - `8`층 층별 `RMS` 및 `delta_ratio` (깊은 층 활력 대조)
     - 한·영 NLI 긍정 vs 부정 `180° ANC` 극성 분리도 (`Bi` & `Cross` 양대 헤드)
     - 실전 지문 입력 **`500×` 폭주 · `0.05×` 속삭임 · `σ=0.7` 강노이즈** 안정성 & `NaN` 카운트
     - `T = 64 → 2,048` CUDA 추론 지연 실측
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from coord_space.encoder.prism_field_35 import (
    PRISM_FIELD_35_VERSION,
    PrismField35Spec,
    build_dami_v170_torch_models,
)
from train_and_eval_ara_2_1_gpu import (
    load_training_pools,
    pack_pair_batch,
    pack_single_batch,
)


def _seed_all(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_wave_xray_and_stress_audit(model, device, *, vocab_size: int = 32768) -> Dict[str, Any]:
    r"""전구간 X-Ray (층별 활력 · `180° ANC` · `500×/0.05×/σ=0.7` 극한 스트레스 · `T=64..2,048` 속도)."""
    import torch

    model.eval()
    # 1) 8층 층별 활력 + 극한 스트레스 (실전 한·영 문장)
    probe_texts = [
        "중앙은행이 기준금리를 인상하면 시중 통화량이 줄어들어 물가 상승 압력이 완화된다.",
        "Photosynthesis converts carbon dioxide and water into glucose and releases oxygen.",
        "모든 포유류는 심장이 있지만, 예외적으로 모든 동물이 포유류인 것은 아니다.",
        "If the supply decreases while demand stays constant, the equilibrium price rises.",
    ]
    ids, roles, cm, valid = pack_single_batch(probe_texts, vocab_size=vocab_size, max_seq_len=128, device=device)
    with torch.no_grad():
        v1, trace1, sz1 = model.encode_text_vec(ids, roles, cm, valid, return_trace=True)
        v500, _, sz500 = model.encode_text_vec(ids, roles, cm, valid, input_scale=500.0, return_trace=True)
        v005, _, sz005 = model.encode_text_vec(ids, roles, cm, valid, input_scale=0.05, return_trace=True)
        vn07, _, _ = model.encode_text_vec(ids, roles, cm, valid, channel_noise_sigma=0.7, return_trace=True)

        cos_500 = float((v1 * v500).sum(-1).mean().item())
        cos_005 = float((v1 * v005).sum(-1).mean().item())
        cos_n07 = float((v1 * vn07).sum(-1).mean().item())
        nans = int((~torch.isfinite(v500)).sum().item() + (~torch.isfinite(v005)).sum().item() + (~torch.isfinite(vn07)).sum().item())

    l_rms = trace1["layer_rms"]
    l_del = trace1["layer_delta"]
    rms_spread = round(max(l_rms) / max(min(l_rms), 1e-6), 3) if l_rms else 0.0

    # 2) 한·영 5쌍 180° ANC 극성 분리 감사 (Bi-Encoder & Cross-Head 양쪽!)
    anc_pairs = [
        ("광합성은 산소를 방출한다.", "광합성은 산소를 방출한다.", "광합성은 산소를 방출하지 않는다."),
        ("금리가 오르면 물가가 안정된다.", "금리 인상은 물가를 안정시킨다.", "금리 인상은 물가를 안정시키지 않는다."),
        ("물은 섭씨 100도에서 끓는다.", "물은 100도에서 끓는다.", "물은 100도에서 끓지 않는다."),
        ("Plants release oxygen during photosynthesis.", "Plants produce oxygen.", "Plants never produce oxygen."),
        ("Gravity pulls objects toward the Earth.", "Objects fall down due to gravity.", "Gravity does not pull objects down."),
    ]
    bi_pos_wins = cr_pos_wins = 0
    bi_gaps: List[float] = []
    cr_gaps: List[float] = []
    with torch.no_grad():
        for prem, pos_h, neg_h in anc_pairs:
            qp = pack_single_batch([prem, prem], vocab_size=vocab_size, max_seq_len=96, device=device)
            cp = pack_single_batch([pos_h, neg_h], vocab_size=vocab_size, max_seq_len=96, device=device)
            zq = model.encode_text_vec(*qp)
            zc = model.encode_text_vec(*cp)
            b_sc = (zq * zc).sum(-1).cpu().tolist()
            bi_gaps.append(round(b_sc[0] - b_sc[1], 4))
            if b_sc[0] > b_sc[1]:
                bi_pos_wins += 1

            pp = pack_pair_batch([(prem, pos_h), (prem, neg_h)], vocab_size=vocab_size, max_seq_len=160, device=device)
            cr_sc, _ = model.score_cross_pairs(
                qp[0], qp[1], qp[3], cp[0], cp[1], cp[3],
                pair_ids=pp[0], pair_roles=pp[1], pair_cmask=pp[2], pair_valid=pp[3],
            )
            c_sc = cr_sc.cpu().tolist()
            cr_gaps.append(round(c_sc[0] - c_sc[1], 4))
            if c_sc[0] > c_sc[1]:
                cr_pos_wins += 1

    # 3) T = 64 .. 2,048 CUDA 지연 측정 (B=4)
    lat: Dict[str, float] = {}
    with torch.no_grad():
        for T in (64, 256, 512, 1024, 2048):
            r_ids = torch.randint(16, 4096, (4, T), device=device)
            r_rol = torch.zeros((4, T), dtype=torch.long, device=device)
            r_cm = torch.ones((4, T), dtype=torch.float32, device=device)
            r_val = torch.ones((4, T), dtype=torch.float32, device=device)
            for _ in range(2):
                _ = model.encode_text_vec(r_ids, r_rol, r_cm, r_val)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            iters = 10
            for _ in range(iters):
                _ = model.encode_text_vec(r_ids, r_rol, r_cm, r_val)
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat[f"T{T}_ms"] = round((time.perf_counter() - t0) * 1000.0 / iters, 2)

    return {
        "layer_rms": l_rms,
        "layer_delta": l_del,
        "layer_rms_spread": rms_spread,
        "min_layer_delta": round(min(l_del), 4) if l_del else 0.0,
        "mean_layer_delta": round(float(np.mean(l_del)), 4) if l_del else 0.0,
        "stress_500x_cos_retention": round(cos_500, 4),
        "stress_0.05x_cos_retention": round(cos_005, 4),
        "stress_noise07_cos_retention": round(cos_n07, 4),
        "stress_nans": nans,
        "anc_bi_wins": f"{bi_pos_wins}/5",
        "anc_bi_mean_gap": round(float(np.mean(bi_gaps)), 4),
        "anc_cross_wins": f"{cr_pos_wins}/5",
        "anc_cross_mean_gap": round(float(np.mean(cr_gaps)), 4),
        "latency_b4": lat,
    }


def evaluate_dami_on_benchmarks(
    model,
    device,
    data_dir: Path,
    *,
    bench_ids: Sequence[str],
    vocab_size: int = 32768,
    max_seq_len: int = 384,
    batch_questions: int = 16,
    honest_margin: float = 0.25,
    dry_run: bool = False,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from run_step30_public_benchmarks_and_video_cloud import load_benchmark_items

    model.eval()
    results: List[Dict[str, Any]] = []
    for bid in bench_ids:
        t0 = time.perf_counter()
        try:
            items, _ = load_benchmark_items(bid, data_dir, seed=202630, dry_run=dry_run)
        except Exception as exc:
            print(f"[EVAL WARN] benchmark {bid} skipped: {exc}", flush=True)
            continue

        honest_o = honest_x = honest_a = force_o = 0
        bi_only_o = cross_only_o = 0
        by_subj: Dict[str, Dict[str, int]] = {}
        diag = {"neg_total": 0, "neg_ok": 0, "long_total": 0, "long_ok": 0}

        with torch.no_grad():
            for start in range(0, len(items), batch_questions):
                chunk = items[start : start + batch_questions]
                q_texts: List[str] = []
                c_texts: List[str] = []
                q_rep_texts: List[str] = []
                flat_pairs: List[Tuple[str, str]] = []
                spans: List[Tuple[int, int, int, Dict[str, Any]]] = []
                for it in chunk:
                    q = str(it.get("question") or "").strip()
                    chs = it.get("choices") or []
                    if not chs:
                        continue
                    qi = len(q_texts)
                    q_texts.append(q)
                    s_i = len(flat_pairs)
                    for ch in chs:
                        ct = str(ch.get("text") if isinstance(ch, dict) else ch or "").strip()
                        c_texts.append(ct)
                        q_rep_texts.append(q)
                        flat_pairs.append((q, ct))
                    spans.append((qi, s_i, len(flat_pairs), it))
                if not flat_pairs:
                    continue

                q_pack = pack_single_batch(q_texts, vocab_size=vocab_size, max_seq_len=max_seq_len, device=device)
                c_pack = pack_single_batch(c_texts, vocab_size=vocab_size, max_seq_len=96, device=device)
                zq = model.encode_text_vec(*q_pack)
                zc = model.encode_text_vec(*c_pack)

                if model.mode == "pf35":
                    q_exp_idx: List[int] = []
                    for qi, s_i, e_i, _ in spans:
                        q_exp_idx.extend([qi] * (e_i - s_i))
                    idx_t = torch.tensor(q_exp_idx, dtype=torch.long, device=device)
                    cross_l, _ = model.score_cross_broadcast(
                        q_pack[0], q_pack[1], q_pack[3], c_pack[0], c_pack[1], c_pack[3], idx_t
                    )
                else:
                    pp = pack_pair_batch(flat_pairs, vocab_size=vocab_size, max_seq_len=max_seq_len, device=device)
                    cross_l, _ = model.score_cross_pairs(
                        q_pack[0][:1], q_pack[1][:1], q_pack[3][:1],
                        c_pack[0][:1], c_pack[1][:1], c_pack[3][:1],
                        pair_ids=pp[0], pair_roles=pp[1], pair_cmask=pp[2], pair_valid=pp[3],
                    )

                zq_cpu, zc_cpu, cr_cpu = zq.float().cpu(), zc.float().cpu(), cross_l.float().cpu()
                for qi, s_i, e_i, it in spans:
                    bi_cos = (zc_cpu[s_i:e_i] * zq_cpu[qi : qi + 1]).sum(dim=-1)
                    cr_sc = cr_cpu[s_i:e_i]
                    comb = model.combine_bi_and_cross(bi_cos.to(device), cr_sc.to(device)).cpu().numpy()
                    chs = it.get("choices") or []
                    gold = str(it.get("answer_key") or "").strip().upper()
                    subj = str(it.get("subject") or bid)

                    def _key_of(k_i: int) -> str:
                        return str(chs[k_i].get("key") if isinstance(chs[k_i], dict) else chr(ord("A") + k_i)).strip().upper()

                    pred_k = _key_of(int(np.argmax(comb)))
                    if _key_of(int(torch.argmax(bi_cos).item())) == gold:
                        bi_only_o += 1
                    if _key_of(int(torch.argmax(cr_sc).item())) == gold:
                        cross_only_o += 1

                    # 확률 마진(평가 지표 산출용; 모델 내부 연산은 0% Softmax!)
                    ex = np.exp(comb - np.max(comb))
                    prb = ex / (np.sum(ex) + 1e-8)
                    sp = np.sort(prb)[::-1]
                    margin = float(sp[0] - (sp[1] if len(sp) > 1 else 0.0))

                    ok = bool(pred_k == gold)
                    if ok:
                        force_o += 1
                    st = by_subj.setdefault(subj, {"O": 0, "X": 0, "A": 0, "Force_O": 0, "N": 0})
                    st["N"] += 1
                    st["Force_O"] += int(ok)
                    if margin < honest_margin:
                        honest_a += 1; st["A"] += 1
                    elif ok:
                        honest_o += 1; st["O"] += 1
                    else:
                        honest_x += 1; st["X"] += 1

                    qt = str(it.get("question") or "")
                    if any(w in qt.lower() for w in ("않", "아닌", "not ", "except", "틀린", "옳지")):
                        diag["neg_total"] += 1; diag["neg_ok"] += int(ok)
                    if len(qt) >= 240:
                        diag["long_total"] += 1; diag["long_ok"] += int(ok)

        n = len(items)
        prec = float(honest_o) / float(max(1, honest_o + honest_x))
        f_acc = float(force_o) / float(max(1, n))
        elapsed = round(time.perf_counter() - t0, 2)
        row: Dict[str, Any] = {
            "bench_id": bid,
            "n_items": n,
            "force_O": force_o,
            "force_acc": round(f_acc, 4),
            "bi_only_acc": round(float(bi_only_o) / float(max(1, n)), 4),
            "cross_only_acc": round(float(cross_only_o) / float(max(1, n)), 4),
            "honest_O": honest_o,
            "honest_X": honest_x,
            "honest_A": honest_a,
            "honest_precision": round(prec, 4),
            "d139_clean": True,
            "elapsed_sec": elapsed,
            "diagnostics": diag,
            "by_subject": by_subj,
        }
        # csat_sat_908이면 수능(702) / SAT(206) 분리 집계 추가!
        if bid == "csat_sat_908":
            cs_o = sum(v["Force_O"] for k, v in by_subj.items() if "sat" not in k.lower())
            cs_n = sum(v["N"] for k, v in by_subj.items() if "sat" not in k.lower())
            sa_o = sum(v["Force_O"] for k, v in by_subj.items() if "sat" in k.lower())
            sa_n = sum(v["N"] for k, v in by_subj.items() if "sat" in k.lower())
            row["csat_702_O"] = cs_o
            row["csat_702_acc"] = round(cs_o / max(1, cs_n), 4)
            row["sat_206_O"] = sa_o
            row["sat_206_acc"] = round(sa_o / max(1, sa_n), 4)
            extra = f" | CSAT={cs_o}/{cs_n} ({row['csat_702_acc']*100:.2f}%) SAT={sa_o}/{sa_n} ({row['sat_206_acc']*100:.2f}%)"
        else:
            extra = ""

        results.append(row)
        print(
            f"[{model.mode.upper():4s} {bid:14s}] Force {force_o:4d}/{n:<4d} ({f_acc*100:5.2f}%) "
            f"[Bi {row['bi_only_acc']*100:4.1f}% / Cross {row['cross_only_acc']*100:4.1f}%]{extra} | "
            f"HP {prec*100:5.1f}% | {elapsed:5.1f}s",
            flush=True,
        )

    tot_n = sum(r["n_items"] for r in results)
    tot_f = sum(r["force_O"] for r in results)
    return {
        "benchmarks": results,
        "overall_force_O": tot_f,
        "overall_n": tot_n,
        "overall_force_acc": round(float(tot_f) / float(max(1, tot_n)), 4),
    }


def train_and_eval_single_arch(
    arch: str,
    spec: PrismField35Spec,
    mcq_pool: List[Tuple[str, str, List[str]]],
    pos_nli: List[Tuple[str, str, int]],
    neg_nli: List[Tuple[str, str, int]],
    args: argparse.Namespace,
    device: Any,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F

    _seed_all(args.seed)
    rng = random.Random(args.seed)
    model = build_dami_v170_torch_models(spec, arch=arch).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== [DAMI {arch.upper()} | {PRISM_FIELD_35_VERSION if arch=='pf35' else 'PF2.0-Control'}] Params={n_params:,} ({n_params/1e6:.2f}M) ===", flush=True)

    s1_steps = 4 if args.dry_run else int(args.stage1_steps)
    s2_steps = 4 if args.dry_run else int(args.stage2_steps)
    total_steps = s1_steps + s2_steps
    s1_batch = 8 if args.dry_run else int(args.s1_batch)
    s2_batch = 4 if args.dry_run else int(args.s2_batch)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.015, betas=(0.9, 0.95))
    warmup = max(2, int(round(total_steps * 0.08)))

    def _lr_fn(st: int) -> float:
        if st < warmup:
            return max(0.05, float(st + 1) / float(warmup))
        prog = float(st - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_fn)

    ckpt_path = args.out_dir / f"dami_v170_{arch}_resume.pt"
    start_step = 0
    loss_curve: List[List[Any]] = []
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if ck.get("opt") is not None:
            opt.load_state_dict(ck["opt"])
        if ck.get("sched") is not None:
            sched.load_state_dict(ck["sched"])
        start_step = int(ck.get("step", 0))
        loss_curve = list(ck.get("loss_curve", []))
        print(f"[RESUME {arch}] step {start_step}/{total_steps}", flush=True)

    t0 = time.perf_counter()
    model.train()
    run_l = run_acc = 0.0
    run_c = 0

    for step in range(start_step + 1, total_steps + 1):
        in_s1 = step <= s1_steps
        opt.zero_grad(set_to_none=True)

        if in_s1:
            batch = [mcq_pool[rng.randrange(len(mcq_pool))] for _ in range(s1_batch)]
            qp = pack_single_batch([x[0] for x in batch], vocab_size=spec.vocab_size, max_seq_len=160, device=device)
            pp = pack_single_batch([x[1] for x in batch], vocab_size=spec.vocab_size, max_seq_len=96, device=device)
            zq = model.encode_text_vec(*qp)
            zp = model.encode_text_vec(*pp)
            temp = torch.clamp(model.bi_logit_scale.float().exp(), 2.0, 22.0)
            sim = torch.matmul(zq, zp.T) * temp
            lbls = torch.arange(s1_batch, device=device)
            loss_nce = 0.5 * (F.cross_entropy(sim, lbls) + F.cross_entropy(sim.T, lbls))
            acc_s = float((sim.argmax(-1) == lbls).float().mean().item())
            loss_mwm = model.mwm_loss(qp[0], qp[1], qp[3])

            # 180° ANC 극성 대조 (Bi + Cross 양쪽 정렬!)
            loss_anc = torch.tensor(0.0, device=device)
            if pos_nli and neg_nli:
                sp = [pos_nli[rng.randrange(len(pos_nli))] for _ in range(6)]
                sn = [neg_nli[rng.randrange(len(neg_nli))] for _ in range(6)]
                sa = sp + sn
                qa = pack_single_batch([x[0] for x in sa], vocab_size=spec.vocab_size, max_seq_len=96, device=device)
                cb = pack_single_batch([x[1] for x in sa], vocab_size=spec.vocab_size, max_seq_len=96, device=device)
                va, vb = model.encode_text_vec(*qa), model.encode_text_vec(*cb)
                tgt_bi = torch.tensor([0.85] * len(sp) + [-0.75] * len(sn), device=device)
                l_bi = F.mse_loss((va * vb).sum(-1), tgt_bi)
                pair_p = pack_pair_batch([(x[0], x[1]) for x in sa], vocab_size=spec.vocab_size, max_seq_len=160, device=device) if arch == "pf20" else None
                cr_nli, _ = model.score_cross_pairs(
                    qa[0], qa[1], qa[3], cb[0], cb[1], cb[3],
                    pair_ids=pair_p[0] if pair_p else None,
                    pair_roles=pair_p[1] if pair_p else None,
                    pair_cmask=pair_p[2] if pair_p else None,
                    pair_valid=pair_p[3] if pair_p else None,
                )
                tgt_cr = torch.tensor([1.0] * len(sp) + [0.0] * len(sn), device=device)
                loss_anc = l_bi + 0.55 * F.binary_cross_entropy_with_logits(cr_nli, tgt_cr)

            loss = loss_nce + 0.30 * loss_mwm + 0.60 * loss_anc
        else:
            # Stage 2: 이중 Bi-Encoder + Cross(P10 광학 렌즈 / PF20 결합 공진) MCQ 공동 정렬
            batch = [mcq_pool[rng.randrange(len(mcq_pool))] for _ in range(s2_batch)]
            q_txts = [x[0] for x in batch]
            c_txts: List[str] = []
            q_rep: List[str] = []
            pairs: List[Tuple[str, str]] = []
            spans: List[Tuple[int, int, int]] = []
            for qi, (q, pos, negs) in enumerate(batch):
                s_i = len(c_txts)
                cands = [pos] + list(negs[:3])
                for ct in cands:
                    c_txts.append(ct)
                    q_rep.append(q)
                    pairs.append((q, ct))
                spans.append((qi, s_i, len(c_txts)))

            qp = pack_single_batch(q_txts, vocab_size=spec.vocab_size, max_seq_len=256, device=device)
            cp = pack_single_batch(c_txts, vocab_size=spec.vocab_size, max_seq_len=96, device=device)
            zq = model.encode_text_vec(*qp)
            zc = model.encode_text_vec(*cp)

            if arch == "pf35":
                q_idx = []
                for qi, s_i, e_i in spans:
                    q_idx.extend([qi] * (e_i - s_i))
                idx_t = torch.tensor(q_idx, dtype=torch.long, device=device)
                cr_all, _ = model.score_cross_broadcast(
                    qp[0], qp[1], qp[3], cp[0], cp[1], cp[3], idx_t
                )
            else:
                pp = pack_pair_batch(pairs, vocab_size=spec.vocab_size, max_seq_len=256, device=device)
                cr_all, _ = model.score_cross_pairs(
                    qp[0][:1], qp[1][:1], qp[3][:1],
                    cp[0][:1], cp[1][:1], cp[3][:1],
                    pair_ids=pp[0], pair_roles=pp[1], pair_cmask=pp[2], pair_valid=pp[3],
                )

            l_mcq = torch.tensor(0.0, device=device)
            hits = 0
            s_b = torch.clamp(model.bi_logit_scale.float().exp(), 2.0, 20.0)
            for qi, s_i, e_i in spans:
                bi_cos = (zc[s_i:e_i] * zq[qi : qi + 1]).sum(dim=-1)
                cr_sc = cr_all[s_i:e_i]
                comb = model.combine_bi_and_cross(bi_cos, cr_sc)
                tgt0 = torch.tensor(0, dtype=torch.long, device=device)
                l_mcq = l_mcq + (
                    0.45 * F.cross_entropy((bi_cos * s_b).unsqueeze(0), tgt0.unsqueeze(0))
                    + 0.45 * F.cross_entropy(cr_sc.unsqueeze(0), tgt0.unsqueeze(0))
                    + 0.50 * F.cross_entropy(comb.unsqueeze(0), tgt0.unsqueeze(0))
                )
                if int(comb.argmax().item()) == 0:
                    hits += 1
            l_mcq = l_mcq / float(max(1, len(spans)))
            acc_s = float(hits) / float(max(1, len(spans)))

            # 180° ANC 주기 유지 (매 2스텝)
            loss_anc = torch.tensor(0.0, device=device)
            if (step % 2 == 0) and pos_nli and neg_nli:
                sp = [pos_nli[rng.randrange(len(pos_nli))] for _ in range(4)]
                sn = [neg_nli[rng.randrange(len(neg_nli))] for _ in range(4)]
                sa = sp + sn
                qa = pack_single_batch([x[0] for x in sa], vocab_size=spec.vocab_size, max_seq_len=96, device=device)
                cb = pack_single_batch([x[1] for x in sa], vocab_size=spec.vocab_size, max_seq_len=96, device=device)
                va, vb = model.encode_text_vec(*qa), model.encode_text_vec(*cb)
                tgt_bi = torch.tensor([0.85] * len(sp) + [-0.75] * len(sn), device=device)
                pair_p = pack_pair_batch([(x[0], x[1]) for x in sa], vocab_size=spec.vocab_size, max_seq_len=160, device=device) if arch == "pf20" else None
                cr_nli, _ = model.score_cross_pairs(
                    qa[0], qa[1], qa[3], cb[0], cb[1], cb[3],
                    pair_ids=pair_p[0] if pair_p else None,
                    pair_roles=pair_p[1] if pair_p else None,
                    pair_cmask=pair_p[2] if pair_p else None,
                    pair_valid=pair_p[3] if pair_p else None,
                )
                tgt_cr = torch.tensor([1.0] * len(sp) + [0.0] * len(sn), device=device)
                loss_anc = 0.40 * (F.mse_loss((va * vb).sum(-1), tgt_bi) + 0.55 * F.binary_cross_entropy_with_logits(cr_nli, tgt_cr))
            loss = l_mcq + loss_anc

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        run_l += float(loss.item())
        run_acc += acc_s
        run_c += 1

        if step % max(1, args.log_every) == 0 or step == total_steps:
            ml = run_l / max(1, run_c)
            ma = run_acc / max(1, run_c)
            st_tag = "S1" if in_s1 else "S2"
            loss_curve.append([step, st_tag, round(ml, 4), round(ma, 4)])
            print(
                f"  [{arch.upper():4s} {st_tag} step {step:4d}/{total_steps}] loss={ml:.4f} acc={ma*100:5.1f}% "
                f"lr={sched.get_last_lr()[0]:.2e} elapsed={time.perf_counter()-t0:5.1f}s",
                flush=True,
            )
            run_l = run_acc = 0.0; run_c = 0

        if args.ckpt_every > 0 and step % args.ckpt_every == 0:
            torch.save({"step": step, "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "loss_curve": loss_curve}, ckpt_path)

    train_sec = round(time.perf_counter() - t0, 2)
    torch.save({"step": total_steps, "model": model.state_dict(), "spec": spec.__dict__, "arch": arch}, args.out_dir / f"dami_v170_{arch}_final.pt")

    print(f"\n--- [{arch.upper()}] Wave X-Ray & Extreme Stress Audit ---", flush=True)
    xray = run_wave_xray_and_stress_audit(model, device, vocab_size=spec.vocab_size)
    print(f"  X-Ray: {json.dumps(xray, ensure_ascii=False)}", flush=True)

    print(f"\n--- [{arch.upper()}] Blind Benchmark Evaluation ({args.benchmarks}) ---", flush=True)
    bench_list = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    ev = evaluate_dami_on_benchmarks(
        model, device, args.data_dir,
        bench_ids=bench_list, vocab_size=spec.vocab_size, max_seq_len=spec.max_seq_len,
        batch_questions=args.eval_batch, dry_run=args.dry_run,
    )

    return {
        "arch": arch,
        "version": PRISM_FIELD_35_VERSION if arch == "pf35" else "PF2.0-Control",
        "n_params": n_params,
        "train_steps": total_steps,
        "train_sec": train_sec,
        "loss_curve": loss_curve,
        "xray_audit": xray,
        "benchmarks_eval": ev,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", type=str, default="pf20,pf35", help="비교 실행할 아키텍처 목록 (pf20,pf35)")
    ap.add_argument("--data-dir", type=Path, default=Path.home() / "DamiStudioData")
    ap.add_argument("--out-dir", type=Path, default=Path("/home/samsung/dami_v170_pf35_out"))
    ap.add_argument("--out-json", type=Path, default=Path("/home/samsung/dami_v170_pf35_vs_pf20_908q_summary.json"))
    ap.add_argument("--stage1-steps", type=int, default=650)
    ap.add_argument("--stage2-steps", type=int, default=650)
    ap.add_argument("--s1-batch", type=int, default=32)
    ap.add_argument("--s2-batch", type=int, default=10)
    ap.add_argument("--eval-batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--log-every", type=int, default=130)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--benchmarks", type=str, default="csat_sat_908,mmlu,kmmlu,arc_challenge,truthfulqa,hellaswag,winogrande")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=202635)
    args = ap.parse_args()

    import torch

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    spec = PrismField35Spec(tier_id="tier2_33m", vocab_size=32768, wave_dim=384, n_layers=8, max_seq_len=384)
    print(f"=== [DAMI v17.0 (PRISM-FIELD 3.5) vs PF 2.0 HEAD-TO-HEAD] Device={device} ===", flush=True)

    mcq_pool, nli_pairs, data_counts = load_training_pools(args.data_dir, seed=args.seed, dry_run=args.dry_run)
    pos_nli = [p for p in nli_pairs if p[2] > 0]
    neg_nli = [p for p in nli_pairs if p[2] < 0]
    print(
        f"[DATA D139_clean=True] MCQ={len(mcq_pool):,} | NLI_pos={len(pos_nli):,} | NLI_neg={len(neg_nli):,} | "
        f"Firewall FPs={data_counts['sealed_firewall_fps']:,}",
        flush=True,
    )

    runs: Dict[str, Any] = {}
    for arch in [a.strip() for a in args.archs.split(",") if a.strip()]:
        runs[arch] = train_and_eval_single_arch(arch, spec, mcq_pool, pos_nli, neg_nli, args, device)
        # 중간 결과 즉시 저장 (Spot 선점 안전장치)
        payload = {
            "experiment": "Dami v17.0 (Prism-Field 3.5) vs PF 2.0 Control — 1:1 Matched ~33M Real-World 908Q CSAT·SAT & 7-Benchmark Head-to-Head",
            "device": str(device),
            "seed": int(args.seed),
            "d139_clean": True,
            "data_counts": data_counts,
            "runs": runs,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[SAVED] {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
