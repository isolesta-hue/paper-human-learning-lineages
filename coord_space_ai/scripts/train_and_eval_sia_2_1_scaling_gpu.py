r"""Sia 2.1 (`Sia-Next`: `0% Attention · 0% Softmax · 0% Backprop`) 3단 체급 스케일링 (`512N → 4,096N → 21,952N`)
`0-BP` 실전 언어 학습 + 7대 블라인드 벤치마크(`7,429`Q: 봉인 수능·SAT `908`Q 포함) + 전구간 뉴로모픽 X-Ray 정밀 진단!

불변식:
  - **`0% Attention · 0% Softmax · 0% Backprop`** (`loss.backward()` 및 옵티마이저 0회 호출 — 전량 `@torch.no_grad()`!)
  - **`D139_clean = True`**: 다미·아라와 100% 동일한 `71,694` MCQ + `49,028` NLI (봉인 908문항 3중 방화벽 통과) 코퍼스 및 동일 토크나이저!
  - **체급 스케일링 대조 (`SIA_POWER_TIERS`)**:
    1. `tier1_standard` (`8×8×8 = 512` 뉴런, 4GB PC 실시간 체급)
    2. `tier2_max` (`16×16×16 = 4,096` 뉴런, `8×` 확장)
    3. `tier3_scale5x` (`28×28×28 = 21,952` 뉴런, `43×` 확장!)
"""

from __future__ import annotations

import argparse
import json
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

from coord_space.sia.sia_gpu_brain import Sia21BuildConfig, build_sia21_gpu_brain
from train_and_eval_ara_2_1_gpu import load_training_pools, pack_single_batch


def evaluate_sia_on_7_benchmarks(
    brain,
    device,
    data_dir: Path,
    *,
    bench_ids: Sequence[str],
    vocab_size: int = 32768,
    max_seq_len: int = 384,
    batch_questions: int = 16,
    honest_margin: float = 0.08,
    dry_run: bool = False,
) -> Dict[str, Any]:
    import torch
    from run_step30_public_benchmarks_and_video_cloud import load_benchmark_items

    results: List[Dict[str, Any]] = []
    with torch.no_grad():
        for bid in bench_ids:
            t0 = time.perf_counter()
            try:
                items, _ = load_benchmark_items(bid, data_dir, seed=202630, dry_run=dry_run)
            except Exception as exc:
                print(f"[SIA EVAL WARN] {bid} skipped: {exc}", flush=True)
                continue

            honest_o = honest_x = honest_a = force_o = 0
            bi_only_o = cross_only_o = 0
            by_subj: Dict[str, Dict[str, int]] = {}
            diag = {"neg_total": 0, "neg_ok": 0, "long_total": 0, "long_ok": 0}

            for start in range(0, len(items), batch_questions):
                chunk = items[start : start + batch_questions]
                q_texts: List[str] = []
                c_texts: List[str] = []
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
                    spans.append((qi, s_i, len(c_texts), it))
                if not c_texts:
                    continue

                qp = pack_single_batch(q_texts, vocab_size=vocab_size, max_seq_len=max_seq_len, device=device)
                cp = pack_single_batch(c_texts, vocab_size=vocab_size, max_seq_len=96, device=device)
                zq, _, uq = brain.encode_semantic_batch(qp[0], qp[1], qp[3])
                zc, _, uc = brain.encode_semantic_batch(cp[0], cp[1], cp[3])

                # 교차 3D 멤리스터 판정: 질문 감각 벡터를 선지 수만큼 확장하여 배치 병렬 3D 격자 실행!
                q_exp_idx: List[int] = []
                for qi, s_i, e_i, _ in spans:
                    q_exp_idx.extend([qi] * (e_i - s_i))
                idx_t = torch.tensor(q_exp_idx, dtype=torch.long, device=device)
                cr_all, _ = brain.score_cross_batch(uq[idx_t], uc, ne=0.30, return_elig=False)

                zq_c, zc_c, cr_c = zq.cpu(), zc.cpu(), cr_all.cpu()
                for qi, s_i, e_i, it in spans:
                    bi_sc = (zc_c[s_i:e_i] * zq_c[qi : qi + 1]).sum(dim=-1).numpy()
                    cr_sc = cr_c[s_i:e_i].numpy()
                    # z-score 정규화 결합 (다미 v17.0 X-Ray 교훈 반영: 스케일 불일치 원천 제거, 0% Softmax!)
                    bi_z = (bi_sc - np.mean(bi_sc)) / (np.std(bi_sc) + 1e-6)
                    cr_z = (cr_sc - np.mean(cr_sc)) / (np.std(cr_sc) + 1e-6)
                    comb = 0.60 * bi_z + 0.40 * cr_z

                    chs = it.get("choices") or []
                    gold = str(it.get("answer_key") or "").strip().upper()
                    subj = str(it.get("subject") or bid)

                    def _key_of(k_i: int) -> str:
                        return str(chs[k_i].get("key") if isinstance(chs[k_i], dict) else chr(ord("A") + k_i)).strip().upper()

                    pred_k = _key_of(int(np.argmax(comb)))
                    if _key_of(int(np.argmax(bi_sc))) == gold:
                        bi_only_o += 1
                    if _key_of(int(np.argmax(cr_sc))) == gold:
                        cross_only_o += 1

                    # 순수 비-Softmax 정규화 마진 (1위 - 2위 z-score 격차)
                    s_comb = np.sort(comb)[::-1]
                    margin = float(s_comb[0] - (s_comb[1] if len(s_comb) > 1 else 0.0))

                    ok = bool(pred_k == gold)
                    if ok:
                        force_o += 1
                    st = by_subj.setdefault(subj, {"O": 0, "X": 0, "A": 0, "Force_O": 0, "N": 0})
                    st["N"] += 1
                    st["Force_O"] += int(ok)
                    if margin < honest_margin * 10.0:  # z-score 마진 < 0.80이면 정직 기권!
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
                f"[SIA {brain.cfg.tier_id:14s} {bid:14s}] Force {force_o:4d}/{n:<4d} ({f_acc*100:5.2f}%) "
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


def run_tier(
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

    cfg = Sia21BuildConfig.from_tier(tier_id, vocab_size=args.vocab_size, seed=args.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    brain = build_sia21_gpu_brain(cfg, device)
    syn_stats = brain.count_plastic_synapses()
    print(
        f"\n=== [SIA 2.1 (0-BP · 0-Attn · 0-Softmax) | {tier_id}] Grid={cfg.grid_shape} ({cfg.neurons:,}N) | "
        f"Total Plastic Synapses={syn_stats['total_plastic_synapses']:,} ({syn_stats['total_plastic_synapses']/1e6:.2f}M) ===",
        flush=True,
    )

    steps = 6 if args.dry_run else int(args.steps)
    batch_sz = 8 if args.dry_run else (16 if cfg.neurons >= 16000 else int(args.batch_size))
    eval_bs = 4 if args.dry_run else (8 if cfg.neurons >= 16000 else int(args.eval_batch))

    t0 = time.perf_counter()
    bi_hist: List[float] = []
    cr_hist: List[float] = []
    train_curve: List[List[Any]] = []

    with torch.no_grad():
        for step in range(1, steps + 1):
            # 80% MCQ 대조 경험 + 20% 한·영 NLI 부정/긍정 극성 경험 (0% Backprop!)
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

            # 코사인 학습률 감쇠 없이도 생체 평형 유지, 후반부 점진 안정화
            decay_f = 1.0 - 0.65 * (float(step) / float(max(1, steps)))
            st = brain.learn_0bp_contrastive_batch(
                qp, pp, npk,
                lr_lex=0.045 * decay_f,
                lr_sem=0.055 * decay_f,
                lr_judge=0.14 * decay_f,
                lr_terrain=0.035 * decay_f,
            )
            bi_hist.append(st["bi_pair_acc"])
            cr_hist.append(st["cross_pair_acc"])

            # 주기적 세로토닌 수면 정리 (매 150스텝: 잡음 평탄화 + 고속도로 보존)
            if step % 150 == 0:
                brain.sleep_consolidate(steps=2)

            if step % max(1, args.log_every) == 0 or step == steps:
                mb = float(np.mean(bi_hist[-args.log_every:]))
                mc = float(np.mean(cr_hist[-args.log_every:]))
                train_curve.append([step, round(mb, 4), round(mc, 4), st["mean_active_pct"], st["branching_sigma"]])
                print(
                    f"  [SIA {tier_id:14s} step {step:4d}/{steps}] 0-BP Bi={mb*100:5.1f}% Cross={mc*100:5.1f}% | "
                    f"act={st['mean_active_pct']:4.1f}% σ={st['branching_sigma']:.3f} | {time.perf_counter()-t0:5.1f}s",
                    flush=True,
                )

    train_sec = round(time.perf_counter() - t0, 2)
    peak_vram_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 1) if device.type == "cuda" else 0.0

    # 전구간 뉴로모픽 X-Ray 정밀 진단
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
    print(f"\n--- [SIA {tier_id}] Neuromorphic X-Ray Audit ---", flush=True)
    xray = brain.run_neuromorphic_xray(probe_packs, nli_anc_packs)
    print(f"  X-Ray: {json.dumps(xray, ensure_ascii=False)}", flush=True)

    # 7대 블라인드 벤치마크 평가 (`7,429`Q)
    print(f"\n--- [SIA {tier_id}] 7-Benchmark Blind Evaluation ({args.benchmarks}) ---", flush=True)
    bench_list = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    ev = evaluate_sia_on_7_benchmarks(
        brain, device, args.data_dir,
        bench_ids=bench_list, vocab_size=cfg.vocab_size, max_seq_len=args.max_seq_len,
        batch_questions=eval_bs, dry_run=args.dry_run,
    )

    npz_path = brain.save_npz(args.out_dir / f"sia21_{tier_id}_0bp.npz")
    npz_mb = round(npz_path.stat().st_size / (1024.0 * 1024.0), 2)

    return {
        "tier_id": tier_id,
        "grid_shape": list(cfg.grid_shape),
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
    ap.add_argument("--tiers", type=str, default="tier1_standard,tier2_max,tier3_scale5x")
    ap.add_argument("--data-dir", type=Path, default=Path.home() / "DamiStudioData")
    ap.add_argument("--out-dir", type=Path, default=Path("/home/samsung/sia_2_1_scaling_out"))
    ap.add_argument("--out-json", type=Path, default=Path("/home/samsung/sia_2_1_3tier_7bench_xray_summary.json"))
    ap.add_argument("--steps", type=int, default=600, help="티어별 0-BP 3인자 도파민 경험 스텝 수")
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
    print(f"=== [SIA 2.1 (Sia-Next) 3-TIER 0-BP SCALING & 7-BENCHMARK X-RAY] Device={device} ===", flush=True)

    mcq_pool, nli_pairs, data_counts = load_training_pools(args.data_dir, seed=args.seed, dry_run=args.dry_run)
    pos_nli = [p for p in nli_pairs if p[2] > 0]
    neg_nli = [p for p in nli_pairs if p[2] < 0]
    print(
        f"[DATA D139_clean=True] MCQ={len(mcq_pool):,} | NLI_pos={len(pos_nli):,} | NLI_neg={len(neg_nli):,} | "
        f"Firewall FPs={data_counts['sealed_firewall_fps']:,}",
        flush=True,
    )

    tiers_out: Dict[str, Any] = {}
    for tid in [t.strip() for t in args.tiers.split(",") if t.strip()]:
        tiers_out[tid] = run_tier(tid, mcq_pool, pos_nli, neg_nli, args, device)
        payload = {
            "experiment": "Sia 2.1 (Sia-Next) 3-Tier (512N -> 4,096N -> 21,952N) 0-BP Real-Language Scaling, 7-Benchmark & Neuromorphic X-Ray",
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
