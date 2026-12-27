r"""3계보 상호 융합 GPU 실측 파이프라인 — **`Ara v2.4 (Ara-PF35-Bio)`** & **`Dami v17.1 (PF35-Bio-Veto)`**!

동일 `~33M` 체급 · 동일 `D139_clean = True` (`71,694` MCQ + `49,028` NLI) · 동일 `1,300`스텝 (`S1 650 + S2 650`)에서:
  1. **`Ara v2.4 (Ara-PF35-Bio)`**:
     - 다미 `PF 3.5` (`P2 + P5 + P4 + P7 + P3 + P10`) → 아라 Stage 1·2 전면 이식
     - 시아 무선 `ACh × NE` 브리지 제어 + `z-score` 헤드 융합 + `0-BP` 연속 기억 슬롯 이식
     - vs 기존 `Ara v2.3 (tier2_max 33.0M)` 1:1 정면 비교!
  2. **`Dami v17.1 (PF35-Bio-Veto, 0% Attention · 0% Softmax)`**:
     - 시아 무선 `ACh × NE` 광학 변조 + `z-score` 헤드 융합 + `0-BP` 연속 기억 슬롯 이식
     - 아라 `Micro-Veto` 핵심 단서 Born 앵커 풀링 이식
     - vs 기존 `Dami v17.0 (PF 3.5 33.6M)` 1:1 정면 비교!
"""

from __future__ import annotations

import argparse
import gc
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

import importlib.util as _ilu

_ara24_path = SRC / "coord_space" / "ara" / "ara_v24_pf35_torch.py"
_ara24_spec = _ilu.spec_from_file_location("ara_v24_pf35_torch", _ara24_path)
assert _ara24_spec is not None and _ara24_spec.loader is not None
_ara24_mod = _ilu.module_from_spec(_ara24_spec)
_ara24_spec.loader.exec_module(_ara24_mod)
ARA_V24_VERSION = _ara24_mod.ARA_V24_VERSION
build_ara24_pf35_torch_model = _ara24_mod.build_ara24_pf35_torch_model

_ara25_path = SRC / "coord_space" / "ara" / "ara_v25_symplectic_torch.py"
_ara25_spec = _ilu.spec_from_file_location("ara_v25_symplectic_torch", _ara25_path)
assert _ara25_spec is not None and _ara25_spec.loader is not None
_ara25_mod = _ilu.module_from_spec(_ara25_spec)
_ara25_spec.loader.exec_module(_ara25_mod)
ARA_V25_VERSION = _ara25_mod.ARA_V25_VERSION
build_ara25_symplectic_torch_model = _ara25_mod.build_ara25_symplectic_torch_model
from coord_space.cross_lineage_fusion import (
    eval_zero_bp_continual_episodic_overlay,
    zscore_fuse_bi_cross_np,
)
from coord_space.encoder.prism_field_35 import (
    PRISM_FIELD_35_V171_VERSION,
    PrismField35Spec,
    build_dami_v170_torch_models,
)
from coord_space.power_tiers import ARA_POWER_TIER_MAP
from train_and_eval_ara_2_1_gpu import (
    load_training_pools,
    pack_pair_batch,
    pack_single_batch,
)
from train_and_eval_dami_v170_pf35_gpu import run_wave_xray_and_stress_audit


def _seed_all(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _eval_7bench_zscore(
    mode: str,
    model: Any,
    device: Any,
    data_dir: Path,
    *,
    bench_ids: Sequence[str],
    vocab_size: int = 32768,
    max_seq_len: int = 384,
    batch_questions: int = 12,
    w_bi: float = 0.55,
    w_cross: float = 0.45,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """`z-score` 정규화 결합(`0%` 스케일 불일치)으로 `Ara v2.4` 또는 `Dami v17.1`을 7대 벤치마크(`7,429`Q) 평가."""
    import torch
    from run_step30_public_benchmarks_and_video_cloud import load_benchmark_items

    model.eval()
    results: List[Dict[str, Any]] = []
    for bid in bench_ids:
        t0 = time.perf_counter()
        try:
            items, _ = load_benchmark_items(bid, data_dir, seed=202630, dry_run=dry_run)
        except Exception as exc:
            print(f"[EVAL WARN] {bid} skipped: {exc}", flush=True)
            continue

        honest_o = honest_x = honest_a = force_o = raw_force_o = 0
        bi_only_o = cross_only_o = 0
        by_subj: Dict[str, Dict[str, int]] = {}
        diag = {"neg_total": 0, "neg_ok": 0, "long_total": 0, "long_ok": 0}

        with torch.no_grad():
            for start in range(0, len(items), batch_questions):
                chunk = items[start : start + batch_questions]
                q_texts: List[str] = []
                c_texts: List[str] = []
                flat_pairs: List[Tuple[str, str]] = []
                spans: List[Tuple[int, int, int, Dict[str, Any]]] = []
                for it in chunk:
                    q = str(it.get("question") or "").strip()
                    chs = it.get("choices") or []
                    if not chs:
                        continue
                    qi = len(q_texts)
                    q_texts.append(q)
                    s_i = len(c_texts)
                    for ch in chs:
                        ct = str(ch.get("text") if isinstance(ch, dict) else ch or "").strip()
                        c_texts.append(ct)
                        flat_pairs.append((q, ct))
                    spans.append((qi, s_i, len(c_texts), it))
                if not c_texts:
                    continue

                qp = pack_single_batch(q_texts, vocab_size=vocab_size, max_seq_len=max_seq_len, device=device)
                cp = pack_single_batch(c_texts, vocab_size=vocab_size, max_seq_len=96, device=device)
                zq = model.encode_text_vec(*qp)
                zc = model.encode_text_vec(*cp)

                if mode == "dami_v171":
                    q_idx = []
                    for qi, s_i, e_i, _ in spans:
                        q_idx.extend([qi] * (e_i - s_i))
                    idx_t = torch.tensor(q_idx, dtype=torch.long, device=device)
                    cross_l, _ = model.score_cross_broadcast(qp[0], qp[1], qp[3], cp[0], cp[1], cp[3], idx_t)
                else:
                    pp = pack_pair_batch(flat_pairs, vocab_size=vocab_size, max_seq_len=max_seq_len, device=device)
                    cross_l, _ = model(*pp)

                zq_c, zc_c, cr_c = zq.float().cpu(), zc.float().cpu(), cross_l.float().cpu()
                for qi, s_i, e_i, it in spans:
                    bi_cos = (zc_c[s_i:e_i] * zq_c[qi : qi + 1]).sum(dim=-1)
                    cr_sc = cr_c[s_i:e_i]
                    comb_z = zscore_fuse_bi_cross_np(bi_cos.numpy(), cr_sc.numpy(), w_bi=w_bi, w_cross=w_cross)
                    comb_raw = model.combine_bi_and_cross(bi_cos.to(device), cr_sc.to(device)).cpu().numpy()

                    chs = it.get("choices") or []
                    gold = str(it.get("answer_key") or "").strip().upper()
                    subj = str(it.get("subject") or bid)

                    def _key_of(k_i: int) -> str:
                        return str(chs[k_i].get("key") if isinstance(chs[k_i], dict) else chr(ord("A") + k_i)).strip().upper()

                    pred_k = _key_of(int(np.argmax(comb_z)))
                    if _key_of(int(np.argmax(comb_raw))) == gold:
                        raw_force_o += 1
                    if _key_of(int(torch.argmax(bi_cos).item())) == gold:
                        bi_only_o += 1
                    if _key_of(int(torch.argmax(cr_sc).item())) == gold:
                        cross_only_o += 1

                    s_comb = np.sort(comb_z)[::-1]
                    margin = float(s_comb[0] - (s_comb[1] if len(s_comb) > 1 else 0.0))

                    ok = bool(pred_k == gold)
                    if ok:
                        force_o += 1
                    st = by_subj.setdefault(subj, {"O": 0, "X": 0, "A": 0, "Force_O": 0, "N": 0})
                    st["N"] += 1
                    st["Force_O"] += int(ok)
                    if margin < 0.80:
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
            "raw_comb_acc": round(float(raw_force_o) / float(max(1, n)), 4),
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
            f"[{mode.upper():9s} {bid:14s}] Z-Force {force_o:4d}/{n:<4d} ({f_acc*100:5.2f}%) "
            f"[Raw {row['raw_comb_acc']*100:4.1f}% | Bi {row['bi_only_acc']*100:4.1f}% / Cr {row['cross_only_acc']*100:4.1f}%]{extra} | "
            f"HP {prec*100:5.1f}% | {elapsed:5.1f}s",
            flush=True,
        )

    tot_n = max(1, sum(r["n_items"] for r in results))
    tot_f = sum(r["force_O"] for r in results)
    tot_r = sum(round(r["raw_comb_acc"] * r["n_items"]) for r in results)
    tot_bi = sum(round(r["bi_only_acc"] * r["n_items"]) for r in results)
    tot_cr = sum(round(r["cross_only_acc"] * r["n_items"]) for r in results)
    return {
        "benchmarks": results,
        "overall_force_O": tot_f,
        "overall_n": tot_n,
        "overall_force_acc": round(float(tot_f) / float(tot_n), 4),
        "overall_raw_comb_acc": round(float(tot_r) / float(tot_n), 4),
        "overall_bi_acc": round(float(tot_bi) / float(tot_n), 4),
        "overall_cross_acc": round(float(tot_cr) / float(tot_n), 4),
        "total_eval_sec": round(sum(r["elapsed_sec"] for r in results), 2),
    }


def run_ara_v24_xray(model: Any, device: Any, *, vocab_size: int = 32768) -> Dict[str, Any]:
    """Ara `v2.4` 전구간 X-Ray: 파동층·TF 8층 활력(RMS/delta) + 500× 폭주/0.05× 속삭임 + 5쌍 ANC + 속도 + 0-BP 연속기억."""
    import torch

    model.eval()
    probe_texts = [
        "중앙은행이 기준금리를 인상하면 시중 통화량이 줄어들어 물가 상승 압력이 완화된다.",
        "Photosynthesis converts carbon dioxide and water into glucose and releases oxygen.",
        "모든 포유류는 심장이 있지만, 예외적으로 모든 동물이 포유류인 것은 아니다.",
        "If supply decreases while demand stays constant, the equilibrium price rises.",
    ]
    pk = pack_single_batch(probe_texts, vocab_size=vocab_size, max_seq_len=128, device=device)
    with torch.no_grad():
        _, v1, diag = model(*pk, return_diag=True)
        _, v500 = model(*pk, input_scale=500.0)
        _, v005 = model(*pk, input_scale=0.05)
        _, vn07 = model(*pk, channel_noise_sigma=0.7)
        cos_500 = float((v1 * v500).sum(-1).mean().item())
        cos_005 = float((v1 * v005).sum(-1).mean().item())
        cos_n07 = float((v1 * vn07).sum(-1).mean().item())
        nans = int((~torch.isfinite(v500)).sum().item() + (~torch.isfinite(v005)).sum().item() + (~torch.isfinite(vn07)).sum().item())

    anc_pairs = [
        ("광합성은 산소를 방출한다.", "광합성은 산소를 방출한다.", "광합성은 산소를 방출하지 않는다."),
        ("금리가 오르면 물가가 안정된다.", "금리 인상은 물가를 안정시킨다.", "금리 인상은 물가를 안정시키지 않는다."),
        ("물은 섭씨 100도에서 끓는다.", "물은 100도에서 끓는다.", "물은 100도에서 끓지 않는다."),
        ("Plants release oxygen during photosynthesis.", "Plants produce oxygen.", "Plants never produce oxygen."),
        ("Gravity pulls objects toward the Earth.", "Objects fall down due to gravity.", "Gravity does not pull objects down."),
    ]
    bi_w = cr_w = 0
    bi_g: List[float] = []
    cr_g: List[float] = []
    with torch.no_grad():
        for prem, pos_h, neg_h in anc_pairs:
            zq = model.encode_text_vec(*pack_single_batch([prem, prem], vocab_size=vocab_size, max_seq_len=96, device=device))
            zc = model.encode_text_vec(*pack_single_batch([pos_h, neg_h], vocab_size=vocab_size, max_seq_len=96, device=device))
            bs = (zq * zc).sum(-1).cpu().tolist()
            bi_g.append(round(bs[0] - bs[1], 4))
            if bs[0] > bs[1]: bi_w += 1
            cl, _ = model(*pack_pair_batch([(prem, pos_h), (prem, neg_h)], vocab_size=vocab_size, max_seq_len=160, device=device))
            cs = cl.cpu().tolist()
            cr_g.append(round(cs[0] - cs[1], 4))
            if cs[0] > cs[1]: cr_w += 1

    lat: Dict[str, float] = {}
    with torch.no_grad():
        for T in (64, 256, 512, 1024, 2048):
            r_ids = torch.randint(16, 4096, (4, T), device=device)
            r_rol = torch.zeros((4, T), dtype=torch.long, device=device)
            r_cm = torch.ones((4, T), dtype=torch.float32, device=device)
            r_val = torch.ones((4, T), dtype=torch.float32, device=device)
            for _ in range(2):
                _ = model(r_ids, r_rol, r_cm, r_val)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(8):
                _ = model(r_ids, r_rol, r_cm, r_val)
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat[f"T{T}_ms"] = round((time.perf_counter() - t0) * 1000.0 / 8.0, 2)

    # [시아 이식 검증] 동결 아라 v2.4 표현 위 0-BP 10-클래스 무망각 연속 기억!
    def _enc_fn(txts: List[str]):
        return model.encode_text_vec(*pack_single_batch(txts, vocab_size=vocab_size, max_seq_len=96, device=device))

    continual = eval_zero_bp_continual_episodic_overlay(_enc_fn, model.d_model, device)

    return {
        "diag": diag,
        "stress_500x_cos_retention": round(cos_500, 4),
        "stress_0.05x_cos_retention": round(cos_005, 4),
        "stress_noise07_cos_retention": round(cos_n07, 4),
        "stress_nans": nans,
        "anc_bi_wins": f"{bi_w}/5",
        "anc_bi_mean_gap": round(float(np.mean(bi_g)), 4),
        "anc_cross_wins": f"{cr_w}/5",
        "anc_cross_mean_gap": round(float(np.mean(cr_g)), 4),
        "latency_b4": lat,
        "sia_0bp_continual_overlay": continual,
    }


def train_and_eval_ara_v24(
    mcq_pool: List[Tuple[str, str, List[str]]],
    pos_nli: List[Tuple[str, str, int]],
    neg_nli: List[Tuple[str, str, int]],
    args: argparse.Namespace,
    device: Any,
    *,
    use_v25: bool = False,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F

    _seed_all(args.seed)
    rng = random.Random(args.seed)
    spec = ARA_POWER_TIER_MAP["tier2_max"]
    if use_v25:
        model = build_ara25_symplectic_torch_model(spec, vocab_size=32768, grad_checkpoint=False).to(device)
        ver_tag = ARA_V25_VERSION
        eval_tag = "ara_v25"
    else:
        model = build_ara24_pf35_torch_model(spec, vocab_size=32768, grad_checkpoint=False).to(device)
        ver_tag = ARA_V24_VERSION
        eval_tag = "ara_v24"
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== [ARA {ver_tag} | tier2_max] Params={n_params:,} ({n_params/1e6:.2f}M) ===", flush=True)

    s1_steps = 4 if args.dry_run else int(args.stage1_steps)
    s2_steps = 4 if args.dry_run else int(args.stage2_steps)
    total_steps = s1_steps + s2_steps
    s1_batch = 8 if args.dry_run else int(args.s1_batch)
    s2_batch = 4 if args.dry_run else int(args.s2_batch)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_ara, weight_decay=0.015, betas=(0.9, 0.95))
    warmup = max(2, int(round(total_steps * 0.08)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda st: max(0.05, float(st + 1) / float(warmup))
        if st < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, float(st - warmup) / float(max(1, total_steps - warmup))))),
    )

    t0 = time.perf_counter()
    model.train()
    loss_curve: List[List[Any]] = []
    run_l = run_acc = 0.0
    run_c = 0

    for step in range(1, total_steps + 1):
        in_s1 = step <= s1_steps
        opt.zero_grad(set_to_none=True)

        if in_s1:
            batch = [mcq_pool[rng.randrange(len(mcq_pool))] for _ in range(s1_batch)]
            qp = pack_single_batch([x[0] for x in batch], vocab_size=32768, max_seq_len=160, device=device)
            pp = pack_single_batch([x[1] for x in batch], vocab_size=32768, max_seq_len=96, device=device)
            zq = model.encode_text_vec(*qp)
            zp = model.encode_text_vec(*pp)
            temp = torch.clamp(model.bi_logit_scale.float().exp(), 2.0, 22.0)
            sim = torch.matmul(zq, zp.T) * temp
            lbls = torch.arange(s1_batch, device=device)
            loss_nce = 0.5 * (F.cross_entropy(sim, lbls) + F.cross_entropy(sim.T, lbls))
            acc_s = float((sim.argmax(-1) == lbls).float().mean().item())
            loss_mwm = model.mwm_loss(qp[0], qp[1], qp[3])

            loss_anc = torch.tensor(0.0, device=device)
            if pos_nli and neg_nli:
                sp = [pos_nli[rng.randrange(len(pos_nli))] for _ in range(6)]
                sn = [neg_nli[rng.randrange(len(neg_nli))] for _ in range(6)]
                sa = sp + sn
                va = model.encode_text_vec(*pack_single_batch([x[0] for x in sa], vocab_size=32768, max_seq_len=96, device=device))
                vb = model.encode_text_vec(*pack_single_batch([x[1] for x in sa], vocab_size=32768, max_seq_len=96, device=device))
                tgt_bi = torch.tensor([0.85] * len(sp) + [-0.75] * len(sn), device=device)
                cr_nli, _ = model(*pack_pair_batch([(x[0], x[1]) for x in sa], vocab_size=32768, max_seq_len=160, device=device))
                tgt_cr = torch.tensor([1.0] * len(sp) + [0.0] * len(sn), device=device)
                loss_anc = F.mse_loss((va * vb).sum(-1), tgt_bi) + 0.55 * F.binary_cross_entropy_with_logits(cr_nli, tgt_cr)
            loss = loss_nce + 0.30 * loss_mwm + 0.60 * loss_anc
        else:
            batch = [mcq_pool[rng.randrange(len(mcq_pool))] for _ in range(s2_batch)]
            q_txts = [x[0] for x in batch]
            c_txts: List[str] = []
            pairs: List[Tuple[str, str]] = []
            spans: List[Tuple[int, int, int]] = []
            for qi, (q, pos, negs) in enumerate(batch):
                s_i = len(c_txts)
                for ct in [pos] + list(negs[:3]):
                    c_txts.append(ct)
                    pairs.append((q, ct))
                spans.append((qi, s_i, len(c_txts)))
            zq = model.encode_text_vec(*pack_single_batch(q_txts, vocab_size=32768, max_seq_len=256, device=device))
            zc = model.encode_text_vec(*pack_single_batch(c_txts, vocab_size=32768, max_seq_len=96, device=device))
            cr_all, _ = model(*pack_pair_batch(pairs, vocab_size=32768, max_seq_len=256, device=device))

            l_mcq = torch.tensor(0.0, device=device)
            hits = 0
            s_b = torch.clamp(model.bi_logit_scale.float().exp(), 2.0, 22.0)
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

            loss_anc = torch.tensor(0.0, device=device)
            if (step % 2 == 0) and pos_nli and neg_nli:
                sp = [pos_nli[rng.randrange(len(pos_nli))] for _ in range(4)]
                sn = [neg_nli[rng.randrange(len(neg_nli))] for _ in range(4)]
                sa = sp + sn
                va = model.encode_text_vec(*pack_single_batch([x[0] for x in sa], vocab_size=32768, max_seq_len=96, device=device))
                vb = model.encode_text_vec(*pack_single_batch([x[1] for x in sa], vocab_size=32768, max_seq_len=96, device=device))
                cr_nli, _ = model(*pack_pair_batch([(x[0], x[1]) for x in sa], vocab_size=32768, max_seq_len=160, device=device))
                tgt_bi = torch.tensor([0.85] * len(sp) + [-0.75] * len(sn), device=device)
                tgt_cr = torch.tensor([1.0] * len(sp) + [0.0] * len(sn), device=device)
                loss_anc = 0.40 * (F.mse_loss((va * vb).sum(-1), tgt_bi) + 0.55 * F.binary_cross_entropy_with_logits(cr_nli, tgt_cr))
            loss = l_mcq + loss_anc

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run_l += float(loss.item()); run_acc += acc_s; run_c += 1
        if step % max(1, args.log_every) == 0 or step == total_steps:
            ml, ma = run_l / max(1, run_c), run_acc / max(1, run_c)
            tag = "S1" if in_s1 else "S2"
            loss_curve.append([step, tag, round(ml, 4), round(ma, 4)])
            print(f"  [ARA v2.4 {tag} step {step:4d}/{total_steps}] loss={ml:.4f} acc={ma*100:5.1f}% elapsed={time.perf_counter()-t0:5.1f}s", flush=True)
            run_l = run_acc = 0.0; run_c = 0

    train_sec = round(time.perf_counter() - t0, 2)
    torch.save({"model": model.state_dict(), "version": ver_tag}, args.out_dir / f"{eval_tag}_final.pt")

    print(f"\n--- [{eval_tag.upper()}] Full Wave+Particle X-Ray & 0-BP Continual Audit ---", flush=True)
    xray = run_ara_v24_xray(model, device)
    print(f"  X-Ray: {json.dumps(xray, ensure_ascii=False)}", flush=True)

    print(f"\n--- [{eval_tag.upper()}] 7-Benchmark Blind Evaluation (z-score Fusion) ---", flush=True)
    bench_list = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    ev = _eval_7bench_zscore(
        eval_tag, model, device, args.data_dir,
        bench_ids=bench_list, batch_questions=args.eval_batch, w_bi=0.55, w_cross=0.45, dry_run=args.dry_run,
    )

    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "version": ver_tag,
        "tier_id": "tier2_max",
        "n_params": n_params,
        "train_steps": total_steps,
        "train_sec": train_sec,
        "loss_curve": loss_curve,
        "xray_audit": xray,
        "benchmarks_eval": ev,
    }


def train_and_eval_dami_v171(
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
    spec = PrismField35Spec(tier_id="tier2_33m", vocab_size=32768, wave_dim=384, n_layers=8, max_seq_len=384)
    model = build_dami_v170_torch_models(spec, arch="pf35_v171").to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== [DAMI {PRISM_FIELD_35_V171_VERSION} (0% Attn · 0% Softmax)] Params={n_params:,} ({n_params/1e6:.2f}M) ===", flush=True)

    s1_steps = 4 if args.dry_run else int(args.stage1_steps)
    s2_steps = 4 if args.dry_run else int(args.stage2_steps)
    total_steps = s1_steps + s2_steps
    s1_batch = 8 if args.dry_run else int(args.s1_batch)
    s2_batch = 4 if args.dry_run else int(args.s2_batch)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_dami, weight_decay=0.015, betas=(0.9, 0.95))
    warmup = max(2, int(round(total_steps * 0.08)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda st: max(0.05, float(st + 1) / float(warmup))
        if st < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, float(st - warmup) / float(max(1, total_steps - warmup))))),
    )

    t0 = time.perf_counter()
    model.train()
    loss_curve: List[List[Any]] = []
    run_l = run_acc = 0.0
    run_c = 0

    for step in range(1, total_steps + 1):
        in_s1 = step <= s1_steps
        opt.zero_grad(set_to_none=True)
        if in_s1:
            batch = [mcq_pool[rng.randrange(len(mcq_pool))] for _ in range(s1_batch)]
            qp = pack_single_batch([x[0] for x in batch], vocab_size=32768, max_seq_len=160, device=device)
            pp = pack_single_batch([x[1] for x in batch], vocab_size=32768, max_seq_len=96, device=device)
            zq = model.encode_text_vec(*qp)
            zp = model.encode_text_vec(*pp)
            temp = torch.clamp(model.bi_logit_scale.float().exp(), 2.0, 22.0)
            sim = torch.matmul(zq, zp.T) * temp
            lbls = torch.arange(s1_batch, device=device)
            loss_nce = 0.5 * (F.cross_entropy(sim, lbls) + F.cross_entropy(sim.T, lbls))
            acc_s = float((sim.argmax(-1) == lbls).float().mean().item())
            loss_mwm = model.mwm_loss(qp[0], qp[1], qp[3])

            loss_anc = torch.tensor(0.0, device=device)
            if pos_nli and neg_nli:
                sp = [pos_nli[rng.randrange(len(pos_nli))] for _ in range(6)]
                sn = [neg_nli[rng.randrange(len(neg_nli))] for _ in range(6)]
                sa = sp + sn
                qa = pack_single_batch([x[0] for x in sa], vocab_size=32768, max_seq_len=96, device=device)
                cb = pack_single_batch([x[1] for x in sa], vocab_size=32768, max_seq_len=96, device=device)
                va, vb = model.encode_text_vec(*qa), model.encode_text_vec(*cb)
                tgt_bi = torch.tensor([0.85] * len(sp) + [-0.75] * len(sn), device=device)
                cr_nli, _ = model.score_cross_pairs(qa[0], qa[1], qa[3], cb[0], cb[1], cb[3])
                tgt_cr = torch.tensor([1.0] * len(sp) + [0.0] * len(sn), device=device)
                loss_anc = F.mse_loss((va * vb).sum(-1), tgt_bi) + 0.55 * F.binary_cross_entropy_with_logits(cr_nli, tgt_cr)
            loss = loss_nce + 0.30 * loss_mwm + 0.60 * loss_anc
        else:
            batch = [mcq_pool[rng.randrange(len(mcq_pool))] for _ in range(s2_batch)]
            q_txts = [x[0] for x in batch]
            c_txts: List[str] = []
            spans: List[Tuple[int, int, int]] = []
            for qi, (q, pos, negs) in enumerate(batch):
                s_i = len(c_txts)
                for ct in [pos] + list(negs[:3]):
                    c_txts.append(ct)
                spans.append((qi, s_i, len(c_txts)))
            qp = pack_single_batch(q_txts, vocab_size=32768, max_seq_len=256, device=device)
            cp = pack_single_batch(c_txts, vocab_size=32768, max_seq_len=96, device=device)
            zq = model.encode_text_vec(*qp)
            zc = model.encode_text_vec(*cp)
            q_idx = []
            for qi, s_i, e_i in spans:
                q_idx.extend([qi] * (e_i - s_i))
            idx_t = torch.tensor(q_idx, dtype=torch.long, device=device)
            cr_all, _ = model.score_cross_broadcast(qp[0], qp[1], qp[3], cp[0], cp[1], cp[3], idx_t)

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

            loss_anc = torch.tensor(0.0, device=device)
            if (step % 2 == 0) and pos_nli and neg_nli:
                sp = [pos_nli[rng.randrange(len(pos_nli))] for _ in range(4)]
                sn = [neg_nli[rng.randrange(len(neg_nli))] for _ in range(4)]
                sa = sp + sn
                qa = pack_single_batch([x[0] for x in sa], vocab_size=32768, max_seq_len=96, device=device)
                cb = pack_single_batch([x[1] for x in sa], vocab_size=32768, max_seq_len=96, device=device)
                va, vb = model.encode_text_vec(*qa), model.encode_text_vec(*cb)
                cr_nli, _ = model.score_cross_pairs(qa[0], qa[1], qa[3], cb[0], cb[1], cb[3])
                tgt_bi = torch.tensor([0.85] * len(sp) + [-0.75] * len(sn), device=device)
                tgt_cr = torch.tensor([1.0] * len(sp) + [0.0] * len(sn), device=device)
                loss_anc = 0.40 * (F.mse_loss((va * vb).sum(-1), tgt_bi) + 0.55 * F.binary_cross_entropy_with_logits(cr_nli, tgt_cr))
            loss = l_mcq + loss_anc

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run_l += float(loss.item()); run_acc += acc_s; run_c += 1
        if step % max(1, args.log_every) == 0 or step == total_steps:
            ml, ma = run_l / max(1, run_c), run_acc / max(1, run_c)
            tag = "S1" if in_s1 else "S2"
            loss_curve.append([step, tag, round(ml, 4), round(ma, 4)])
            print(f"  [DAMI v17.1 {tag} step {step:4d}/{total_steps}] loss={ml:.4f} acc={ma*100:5.1f}% elapsed={time.perf_counter()-t0:5.1f}s", flush=True)
            run_l = run_acc = 0.0; run_c = 0

    train_sec = round(time.perf_counter() - t0, 2)
    torch.save({"model": model.state_dict(), "version": PRISM_FIELD_35_V171_VERSION}, args.out_dir / "dami_v171_pf35_bio_veto_final.pt")

    print("\n--- [DAMI v17.1] Wave X-Ray & 0-BP Continual Audit ---", flush=True)
    xray = run_wave_xray_and_stress_audit(model, device, vocab_size=32768)

    def _enc_fn(txts: List[str]):
        return model.encode_text_vec(*pack_single_batch(txts, vocab_size=32768, max_seq_len=96, device=device))

    xray["sia_0bp_continual_overlay"] = eval_zero_bp_continual_episodic_overlay(_enc_fn, 2 * spec.wave_dim, device)
    print(f"  X-Ray: {json.dumps(xray, ensure_ascii=False)}", flush=True)

    print("\n--- [DAMI v17.1] 7-Benchmark Blind Evaluation (z-score Fusion) ---", flush=True)
    bench_list = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    ev = _eval_7bench_zscore(
        "dami_v171", model, device, args.data_dir,
        bench_ids=bench_list, batch_questions=args.eval_batch, w_bi=0.58, w_cross=0.42, dry_run=args.dry_run,
    )

    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "version": PRISM_FIELD_35_V171_VERSION,
        "n_params": n_params,
        "train_steps": total_steps,
        "train_sec": train_sec,
        "loss_curve": loss_curve,
        "xray_audit": xray,
        "benchmarks_eval": ev,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default="ara_v24,dami_v171")
    ap.add_argument("--data-dir", type=Path, default=Path.home() / "DamiStudioData")
    ap.add_argument("--out-dir", type=Path, default=Path("/home/samsung/cross_lineage_v2_out"))
    ap.add_argument("--out-json", type=Path, default=Path("/home/samsung/cross_lineage_ara24_dami171_summary.json"))
    ap.add_argument("--stage1-steps", type=int, default=650)
    ap.add_argument("--stage2-steps", type=int, default=650)
    ap.add_argument("--s1-batch", type=int, default=32)
    ap.add_argument("--s2-batch", type=int, default=10)
    ap.add_argument("--eval-batch", type=int, default=12)
    ap.add_argument("--lr-ara", type=float, default=6e-4)
    ap.add_argument("--lr-dami", type=float, default=1.2e-3)
    ap.add_argument("--log-every", type=int, default=130)
    ap.add_argument("--benchmarks", type=str, default="csat_sat_908,mmlu,kmmlu,arc_challenge,truthfulqa,hellaswag,winogrande")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=202635)
    args = ap.parse_args()

    import torch

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== [CROSS-LINEAGE SYNERGY: ARA v2.4 & DAMI v17.1] Device={device} ===", flush=True)

    mcq_pool, nli_pairs, data_counts = load_training_pools(args.data_dir, seed=args.seed, dry_run=args.dry_run)
    pos_nli = [p for p in nli_pairs if p[2] > 0]
    neg_nli = [p for p in nli_pairs if p[2] < 0]

    runs: Dict[str, Any] = {}
    for m in [x.strip() for x in args.models.split(",") if x.strip()]:
        if m == "ara_v24":
            runs[m] = train_and_eval_ara_v24(mcq_pool, pos_nli, neg_nli, args, device, use_v25=False)
        elif m == "ara_v25":
            runs[m] = train_and_eval_ara_v24(mcq_pool, pos_nli, neg_nli, args, device, use_v25=True)
        elif m == "dami_v171":
            runs[m] = train_and_eval_dami_v171(mcq_pool, pos_nli, neg_nli, args, device)
        payload = {
            "experiment": "Cross-Lineage Mutual Fusion: Ara v2.4 (PF3.5+Sia) & Dami v17.1 (PF3.5+Sia+Ara) 1:1 Matched ~33M 7-Benchmark & X-Ray",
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
