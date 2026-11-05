"""D93 (b) partner 2 x 2s -- a read-only look AFTER the table (2026-10-31; d93b2.out came first; no new life, it decides
nothing: the readings are run_d93b2.py's). Why is D_A exactly 0.000 in every seed and every session?
  (1) Per pair (A, B) and seed 0-2: FULL - B and FULL - A - B compared key by key in every session (NaN-aware: two NaN are
      the same). Keys in only one of the two are listed (A's own use counters exist only while A's flag is on).
  (2) A's use counters in FULL - B, all sessions (run_long.py: "use <p> changed" = rows where the part's answer differed
      from the body's in the usefulness record, "forms" = question forms recorded for it, "says in" = forms it speaks in,
      "said rows" = answer rows it spoke), and in FULL at END for contrast.
    python3 look_d93b2.py > look_d93b2.out"""
import math
import os
import pickle

import run_d93b as B
import run_d93b2 as P
import run_long as RL

COUNTERS = ("changed", "forms", "says in", "said rows")


def life(sd, c):
    return pickle.load(open(os.path.join(RL.CACHE, f"seed{sd}_{c}.pkl"), "rb"))


def same(x, y):
    if isinstance(x, dict) and isinstance(y, dict):
        return x.keys() == y.keys() and all(same(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        return len(x) == len(y) and all(same(a, b) for a, b in zip(x, y))
    if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
        return True
    try:
        return bool(x == y)
    except (TypeError, ValueError):
        return repr(x) == repr(y)


def main():
    print("=== D93 (b) partner 2 x 2s -- read-only look after the table (decides nothing) ===")
    for world, (a, b) in P.PAIRS.items():
        for sd in P.SEEDS:
            mb, mab, f = life(sd, B.minus(world, b)), life(sd, P.minus2(world, a, b)), life(sd, B.full(world))
            diff, only_mb, only_mab = set(), set(), set()
            for i in range(len(mb)):
                only_mb |= set(mb[i]) - set(mab[i])
                only_mab |= set(mab[i]) - set(mb[i])
                diff |= {k for k in set(mb[i]) & set(mab[i]) if not same(mb[i][k], mab[i][k])}
            mx = {c: max(s.get(f"use {a} {c}", 0) for s in mb) for c in COUNTERS}
            full = {c: f[-1].get(f"use {a} {c}", 0) for c in COUNTERS}
            print(f"--- {world} seed {sd}: pair ({a}, {b}); {len(mb)} sessions")
            print(f"  (1) FULL - {b} vs FULL - {a} - {b}: common keys differing in any session {sorted(diff) or 'none'}; "
                  f"keys only in FULL - {b}: {sorted(only_mb) or 'none'}; only in FULL - {a} - {b}: {sorted(only_mab) or 'none'}")
            print(f"  (2) {a}'s counters in FULL - {b} (max over sessions): "
                  + ", ".join(f"{c} {v:.0f}" for c, v in mx.items())
                  + f" | in FULL at END: " + ", ".join(f"{c} {v:.0f}" for c, v in full.items()))
    print("exit 0")


if __name__ == "__main__":
    main()
