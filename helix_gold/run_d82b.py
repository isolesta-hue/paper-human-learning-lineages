"""D82 second step (2026-10-23; D82_DESIGN.md "둘째 걸음"; the user's "응, 너의 추천대로 진행하자."). Written and fixed BEFORE
any life of this test (the seed-0 peek reads the record only, no outcome key).

Question: finding 175 -- Voyager's confidence fell only where its kind gate abstains; on negation and the slippery floor it
was confident while wrong (0.78 at accuracy 0.20; 0.80 at 0.13). Can a signal the learner keeps for itself tell it that an
item holds something it has never been able to account for?
The signal ("+unexpl", record only; integrated.unexpl_observe, run_long.d72_keys): before a session's new moments enter any
memory, every moment with exactly one arrival cell is answered from the rest (predict first, compare after), and every
element of the rest records whether the answer was right. An element's "explained" value is (right + 1) / (moments + 2)
(Laplace, the tracker's rule); an item's is the smallest over its elements (the least-explained element; none recorded:
1/2). The adjusted confidence c' = c x explained, c = finding 175's confidence (the top candidate's share among the item's
four). Main: the whole answer's record (the answer c belongs to); reported: the body alone's record (D21) and a shuffled
record (each element reads another element's record, a fixed permutation) -- the rule-1 controls, with c itself.
Conditions: finding 175's five (CAT NEG ICE NEXT CHAIN, each "+d82") + "+unexpl", seeds 0-9 (50 lives).
Pre-registered:
  R0 record only: every "d72 ..." and "d82 ..." key of every session equals the stored "+d82" life's -- else no table.
  END, per kind, for c' (main): accuracy | confidence | overconfidence | AUROC (items pooled over seeds).
  K1' per seed: mean c' over the four outside subjects' items minus CHAIN's -- decided at p < 0.005 (10:0), mean <= -0.10.
  K2' AUROC of c' over the outside items pooled >= 0.60.
  K3' pooled outside overconfidence of c' <= +0.10.
  Verdict: "모름을 앎" = K1' and K3'; else "나아짐" = outside overconfidence of c' at least 0.20 below c's (the same lives)
  with AUROC of c' not below c's by more than 0.02; else "안 됨". If the shuffled record reaches the same verdict, the
  finding does not say that the element's own record is what lowers confidence.
  Report: CHAIN's own calibration under c' (the in-design control should stay confident); by hearings k (outside).
    python3 run_d82b.py [N_SEEDS=10] [WORKERS=1]"""
import json
import os
import pickle
import sys

import numpy as np

import run_d82 as D
import run_long as RL
from run_d72 import BUCKETS, sign

CONDS = {k: c + "+unexpl" for k, c in D.CONDS.items()}
VARIANTS = (("whole", "c' (whole record) -- main"), ("body", "c' (body record)"), ("whole shuf", "c' (shuffled record)"))


def pairs_of(life, kinds, var=None):
    """END pairs: var None -> finding 175's c ("d82 d72 <kind> ... pairs"); else "d82e d72 <kind> <j> <var> pairs"."""
    out = []
    for k, v in life[-1].items():
        parts = k.split()
        if not k.endswith(" pairs") or len(parts) < 4 or parts[1] != "d72" or parts[2] not in kinds:
            continue
        if var is None and parts[0] == "d82":
            out += v
        elif var is not None and parts[0] == "d82e" and " ".join(parts[4:-1]) == var:
            out += v
    return out


def k_pairs(life, kinds, var):
    out = []
    for s in life:
        for k, v in s.items():
            parts = k.split()
            if (k.endswith(" pairs") and parts[0] == "d82e" and len(parts) > 4 and parts[2] in kinds
                    and " ".join(parts[4:-1]) == var):
                kk = s.get(f"d72 k{parts[3]}", np.nan) if parts[3].isdigit() else np.nan
                out += [(kk, c, ok) for c, ok in v]
    return out


def readings(R, n_seeds, var):
    k1 = []
    for i in range(n_seeds):
        o = [a for sub, kinds in D.OUTSIDE.items() for a, _ in pairs_of(R[sub][i], kinds, var)]
        ch = [a for a, _ in pairs_of(R["chain"][i], ("chain",), var)]
        k1.append(np.mean(o) - np.mean(ch))
    m1, pos, neg, p1 = sign(k1)
    pooled = [p for sub, kinds in D.OUTSIDE.items() for life in R[sub] for p in pairs_of(life, kinds, var)]
    pc = np.array([a for a, _ in pooled]); pk = np.array([b for _, b in pooled])
    return dict(m1=m1, pos=pos, neg=neg, p1=p1, au=D.auroc(pooled), over=pc.mean() - pk.mean(), conf=pc.mean(),
                acc=pk.mean(), n=len(pooled))


if __name__ == "__main__":
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    seeds = list(range(n_seeds))
    tasks = [(sd, c) for c in CONDS.values() for sd in seeds]
    res = RL.map_lives(tasks, workers)
    if any(r is None for r in res):
        print(f"PIECE DEADLINE: {sum(r is not None for r in res)} of {len(res)} lives ready -- no table", flush=True)
        sys.exit(0)
    out = dict(zip(tasks, res))
    R = {k: [out[(sd, c)] for sd in seeds] for k, c in CONDS.items()}
    bad = []
    for k, c in D.CONDS.items():
        for sd in seeds:
            f = os.path.join(RL.CACHE, f"seed{sd}_{c}.pkl")
            b = pickle.load(open(f, "rb")) if os.path.exists(f) else []
            a = R[k][sd]
            if len(a) != len(b):
                bad.append((k, sd, "sessions"))
                continue
            for i, (sa, sb) in enumerate(zip(a, b)):
                for key in set(sa) | set(sb):
                    if (key.startswith("d72 ") or key.startswith("d82 ")) and not D.same(sa.get(key, "missing"),
                                                                                       sb.get(key, "missing")):
                        bad.append((k, sd, i, key))
    print(f"=== D82 second step: the unexplained-element signal on the D72 subjects, {n_seeds} seeds ===")
    print(f"R0 record only (every d72 / d82 key equal to the stored +d82 life): {'PASS' if not bad else 'FAIL ' + str(bad[:6])}")
    if bad:
        sys.exit("R0 failed -- no table")
    print("END per kind, c' (main): accuracy | confidence | overconfidence | AUROC | mean explained")
    for sub, kinds in list(D.OUTSIDE.items()) + [("chain", ("chain", "verb"))]:
        for kind in kinds:
            pr = [p for life in R[sub] for p in pairs_of(life, (kind,), "whole")]
            if not pr:
                continue
            c = np.array([a for a, _ in pr]); ok = np.array([b for _, b in pr])
            ex = np.mean([v for life in R[sub] for kk, v in life[-1].items()
                          if kk.startswith(f"d82e d72 {kind} ") and kk.endswith(" whole expl")])
            print(f"  {sub:5s} {kind:5s}: {ok.mean():.3f} | {c.mean():.3f} | {c.mean() - ok.mean():+.3f} | {D.auroc(pr):.3f} | "
                  f"{ex:.3f}  (n {len(pr)})")
    base = readings(R, n_seeds, None)
    print(f"c (finding 175's, same lives): K1 {base['m1']:+.3f} ({base['pos']}:{base['neg']}) | AUROC {base['au']:.3f} | "
          f"overconfidence {base['over']:+.3f}")
    verdicts = {}
    for var, name in VARIANTS:
        r = readings(R, n_seeds, var)
        K1 = r["p1"] < 0.005 and r["m1"] <= -0.10
        K2 = r["au"] >= 0.60
        K3 = r["over"] <= 0.10
        better = r["over"] <= base["over"] - 0.20 and r["au"] >= base["au"] - 0.02
        verdicts[var] = "모름을 앎" if (K1 and K3) else "나아짐" if better else "안 됨"
        print(f"{name}: K1' {r['m1']:+.3f} ({r['pos']}:{r['neg']}, p = {r['p1']:.4f}) {'held' if K1 else 'not'} | "
              f"K2' AUROC {r['au']:.3f} {'held' if K2 else 'not'} | K3' overconfidence {r['conf']:.3f} - {r['acc']:.3f} = "
              f"{r['over']:+.3f} {'held' if K3 else 'not'} -> {verdicts[var]}")
    chain = [p for life in R["chain"] for p in pairs_of(life, ("chain",), "whole")]
    print(f"CHAIN under c' (main): accuracy {np.mean([b for _, b in chain]):.3f}, confidence {np.mean([a for a, _ in chain]):.3f}")
    label = lambda lo, hi: f"{lo}" if lo == hi else f"{lo}+" if hi > 100 else f"{lo}-{hi}"
    for sub, kinds in D.OUTSIDE.items():
        kp = [x for life in R[sub] for x in k_pairs(life, kinds, "whole")]
        row = []
        for lo, hi in BUCKETS:
            v = [(c, ok) for kk, c, ok in kp if lo <= kk <= hi]
            row.append(f"k {label(lo, hi)}: {np.mean([c for c, _ in v]):.2f}/{np.mean([ok for _, ok in v]):.2f}" if v
                       else f"k {label(lo, hi)}: -")
        print(f"  by hearings, {sub} (c'/accuracy): " + " | ".join(row))
    note = (" -- the shuffled record reaches the same verdict: do not say the element's own record lowers confidence"
            if verdicts["whole shuf"] == verdicts["whole"] and verdicts["whole"] != "안 됨" else "")
    print(f"DECISION: {verdicts['whole']}{note}")
    cpu = [json.load(open(f)).get("cpu_cum_s", [0])[-1] / 60 for c in CONDS.values() for sd in seeds
           if os.path.exists(f := os.path.join(RL.CACHE + "_cpu", f"seed{sd}_{c}.json"))]
    if cpu:
        print(f"cost: CPU per life {np.mean(cpu):.1f} min")
    print("exit 0")
