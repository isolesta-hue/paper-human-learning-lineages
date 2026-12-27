r"""Sia `v2.2` (`Sia-Next`: `0% Attention · 0% Softmax · 0% Backprop`) — X-Ray 3대 외과 수술 + 3계보 융합 + **4단 체급 (`512N → 4,096N → 21,952N → 64,000N`)** 실측!

불변식:
  - `0% Attention · 0% Softmax · 0% Backprop` (`@torch.no_grad()` 전면 봉인!)
  - `D139_clean = True` (`71,694` MCQ + `49,028` NLI, 봉인 908문항 3중 방화벽)
  - 4단 스케일링 (`tier1_standard 512N → tier2_max 4,096N → tier3_scale5x 21,952N → tier4_scale10x 64,000N`)
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from coord_space.sia.sia_v22_gpu_brain import SIA_V22_VERSION, Sia22BuildConfig, build_sia22_gpu_brain
from train_and_eval_ara_2_1_gpu import load_training_pools, pack_single_batch
from train_and_eval_sia_2_1_scaling_gpu import evaluate_sia_on_7_benchmarks


def run_tier_v22(
    tier_id: str,
    mcq_pool: List[Tuple[str, str, List[str]]],
    pos_nli: List[Tuple[str, str, int]],
    neg_nli: List[Tuple[str, str, int]],
    args: argparse.Namespace,
    device: Any,
) -> Dict[str, Any]:
    import torch

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    cfg = Sia22BuildConfig.from_tier(tier_id, vocab_size=args.vocab_size, seed=args.seed)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    brain = build_sia22_gpu_brain(cfg, device)
    syn_stats = brain.count_plastic_synapses()
    print(
        f"\n=== [SIA {SIA_V22_VERSION} (0-BP · 0-Attn · 0-Softmax) | {tier_id}] Grid={cfg.grid_shape} ({cfg.neurons:,}N, W={cfg.n_walkers}) | "
        f"Total Plastic Synapses={syn_stats['total_plastic_synapses']:,} ({syn_stats['total_plastic_synapses']/1e6:.2f}M) ===",
        flush=True,
    )

    steps = 6 if args.dry_run else int(args.steps)
    if args.dry_run:
        batch_sz, eval_bs = 4, 4
    elif cfg.neurons >= 50000:
        batch_sz, eval_bs = 8, 4
    elif cfg.neurons >= 16000:
        batch_sz, eval_bs = 16, 8
    else:
        batch_sz, eval_bs = int(args.batch_size), int(args.eval_batch)

    t0 = time.perf_counter()
    bi_hist: List[float] = []
    ib_hist: List[float] = []
    cr_hist: List[float] = []
    train_curve: List[List[Any]] = []

    with torch.no_grad():
        for step in range(1, steps + 1):
            if (step % 5 == 0) and pos_nli and neg_nli:
                sp = [pos_nli[rng.randrange(len(pos_nli))] for _ in range(batch_sz)]
                sn = [neg_nli[rng.randrange(len(neg_nli))] for _ in range(batch_sz)]
                qp = pack_single_batch([x[0] for x in sp], vocab_size=cfg.vocab_size, max_seq_len=128, device=device)
                pp = pack_single_batch([x[1] for x in sp], vocab_size=cfg.vocab_size, max_seq_len=96, device=device)
                npk = pack_single_batch([x[1] for x in sn], vocab_size=cfg.vocab_size, max_seq_len=96, device=device)
            else:
                batch = [mcq_pool[rng.randrange(len(mcq_pool))] for _ in range(batch_sz)]
                qp = pack_single_batch([x[0] for x in batch], vocab_size=cfg.vocab_size, max_seq_len=192, device=device)
                pp = pack_single_batch([x[1] for x in batch], vocab_size=cfg.vocab_size, max_seq_len=96, device=device)
                neg_txts = [x[2][rng.randrange(len(x[2]))] for x in batch]
                npk = pack_single_batch(neg_txts, vocab_size=cfg.vocab_size, max_seq_len=96, device=device)

            decay_f = 1.0 - 0.65 * (float(step) / float(max(1, steps)))
            st = brain.learn_0bp_contrastive_batch(
                qp, pp, npk,
                lr_lex=0.042 * decay_f,
                lr_sem=0.060 * decay_f,
                lr_judge=0.11 * decay_f,
                lr_terrain=0.035 * decay_f,
            )
            bi_hist.append(st["bi_pair_acc"])
            ib_hist.append(st["bi_inbatch_acc"])
            cr_hist.append(st["cross_pair_acc"])

            if step % 150 == 0:
                brain.sleep_consolidate(steps=2)

            if step % max(1, args.log_every) == 0 or step == steps:
                mb = float(np.mean(bi_hist[-args.log_every:]))
                mi = float(np.mean(ib_hist[-args.log_every:]))
                mc = float(np.mean(cr_hist[-args.log_every:]))
                train_curve.append([step, round(mb, 4), round(mi, 4), round(mc, 4), st["mean_active_pct"], st["branching_sigma"]])
                print(
                    f"  [SIA v2.2 {tier_id:14s} step {step:4d}/{steps}] 0-BP Bi={mb*100:5.1f}% InBatch={mi*100:5.1f}% Cross={mc*100:5.1f}% | "
                    f"act={st['mean_active_pct']:4.1f}% σ={st['branching_sigma']:.3f} | {time.perf_counter()-t0:5.1f}s",
                    flush=True,
                )

    train_sec = round(time.perf_counter() - t0, 2)
    peak_vram_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 1) if device.type == "cuda" else 0.0

    probe_texts = [
        "중앙은행이 기준금리를 인상하면 시중 통화량이 줄어들어 물가 상승 압력이 완화된다.",
        "Photosynthesis converts carbon dioxide and water into glucose and releases oxygen.",
        "모든 포유류는 심장이 있지만, 예외적으로 모든 동물이 포유류인 것은 아니다.",
        "If supply decreases while demand stays constant, the equilibrium price rises.",
    ]
    probe_packs = [pack_single_batch([t], vocab_size=cfg.vocab_size, max_seq_len=128, device=device) for t in probe_texts]
    anc_raw = [
        ("광합성은 산소를 방출한다.", "광합성은 산소를 방출한다.", "광합성은 산소를 방출하지 않는다."),
        ("금리가 오르면 물가가 안정된다.", "금리 인상은 물가를 안정시킨다.", "금리 인상은 물가를 안정시키지 않는다."),
        ("물은 섭씨 100도에서 끓는다.", "물은 100도에서 끓는다.", "물은 100도에서 끓지 않는다."),
        ("Plants release oxygen during photosynthesis.", "Plants produce oxygen.", "Plants never produce oxygen."),
        ("Gravity pulls objects toward the Earth.", "Objects fall down due to gravity.", "Gravity does not pull objects down."),
    ]
    nli_anc_packs = [
        (
            pack_single_batch([p], vocab_size=cfg.vocab_size, max_seq_len=96, device=device),
            pack_single_batch([h1], vocab_size=cfg.vocab_size, max_seq_len=96, device=device),
            pack_single_batch([h2], vocab_size=cfg.vocab_size, max_seq_len=96, device=device),
        )
        for p, h1, h2 in anc_raw
    ]
    print(f"\n--- [SIA v2.2 {tier_id}] Neuromorphic X-Ray Audit ---", flush=True)
    xray = brain.run_neuromorphic_xray(probe_packs, nli_anc_packs)
    print(f"  X-Ray: {json.dumps(xray, ensure_ascii=False)}", flush=True)

    print(f"\n--- [SIA v2.2 {tier_id}] 7-Benchmark Blind Evaluation ---", flush=True)
    bench_list = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    ev = evaluate_sia_on_7_benchmarks(
        brain, device, args.data_dir,
        bench_ids=bench_list, vocab_size=cfg.vocab_size, max_seq_len=args.max_seq_len,
        batch_questions=eval_bs, dry_run=args.dry_run,
    )

    # Calculate exact overall Bi / Cross / Eval sec too
    bs = ev["benchmarks"]
    tot_n = max(1, sum(b["n_items"] for b in bs))
    ev["overall_bi_acc"] = round(sum(round(b["bi_only_acc"] * b["n_items"]) for b in bs) / float(tot_n), 4)
    ev["overall_cross_acc"] = round(sum(round(b["cross_only_acc"] * b["n_items"]) for b in bs) / float(tot_n), 4)
    ev["total_eval_sec"] = round(sum(b["elapsed_sec"] for b in bs), 2)

    npz_path = brain.save_npz(args.out_dir / f"sia22_{tier_id}_0bp.npz")
    npz_mb = round(npz_path.stat().st_size / (1024.0 * 1024.0), 2)

    del brain
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "version": SIA_V22_VERSION,
        "tier_id": tier_id,
        "grid_shape": list(cfg.grid_shape),
        "n_walkers": cfg.n_walkers,
        "synapse_stats": syn_stats,
        "zero_backprop": True,
        "zero_attention": True,
        "zero_softmax": True,
        "train_steps": steps,
        "train_sec": train_sec,
        "peak_vram_mb": peak_vram_mb,
        "saved_npz_mb": npz_mb,
        "train_curve": train_curve,
        "neuromorphic_xray": xray,
        "benchmarks_eval": ev,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", type=str, default="tier1_standard,tier2_max,tier3_scale5x,tier4_scale10x")
    ap.add_argument("--data-dir", type=Path, default=Path.home() / "DamiStudioData")
    ap.add_argument("--out-dir", type=Path, default=Path("/home/samsung/sia_2_2_scaling_out"))
    ap.add_argument("--out-json", type=Path, default=Path("/home/samsung/sia_2_2_4tier_64k_7bench_xray_summary.json"))
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=384)
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--log-every", type=int, default=120)
    ap.add_argument("--benchmarks", type=str, default="csat_sat_908,mmlu,kmmlu,arc_challenge,truthfulqa,hellaswag,winogrande")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=202635)
    args = ap.parse_args()

    import torch

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== [SIA {SIA_V22_VERSION} 4-TIER (512N -> 64,000N) 0-BP SCALING] Device={device} ===", flush=True)

    mcq_pool, nli_pairs, data_counts = load_training_pools(args.data_dir, seed=args.seed, dry_run=args.dry_run)
    pos_nli = [p for p in nli_pairs if p[2] > 0]
    neg_nli = [p for p in nli_pairs if p[2] < 0]

    tiers_out: Dict[str, Any] = {}
    for tid in [t.strip() for t in args.tiers.split(",") if t.strip()]:
        tiers_out[tid] = run_tier_v22(tid, mcq_pool, pos_nli, neg_nli, args, device)
        payload = {
            "experiment": f"Sia {SIA_V22_VERSION} 4-Tier (512N -> 4,096N -> 21,952N -> 64,000N) 0-BP Scaling + Cross-Lineage Fusion",
            "device": str(device),
            "seed": int(args.seed),
            "d139_clean": True,
            "zero_backprop": True,
            "zero_attention": True,
            "zero_softmax": True,
            "data_counts": data_counts,
            "tiers": tiers_out,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[SAVED] {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
