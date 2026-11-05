"""T3 report lines (Q36 (가), 2026-10-29: the surprise-margin keys are reported at T3 and every later verdict, not counted as
harm). Read-only over T3's cached lives: per world, every "voe" key at END -- B and T per seed and the mean T - B; and the
ability keys' smallest mean T - B (how near the harm screen's line any key came). No new life, no verdict.
    python3 look_t3_voe.py   -> look_t3_voe.out"""
import os
import pickle

import numpy as np

import run_long as RL
import run_t3 as T

ED = T.EDITIONS["gen"]


def life(sd, c):
    return pickle.load(open(os.path.join(RL.CACHE, f"seed{sd}_{c}.pkl"), "rb"))


if __name__ == "__main__":
    for w in ("TEN", "SP", "BELL"):
        b, t = T.base(w), T.with_part(w, ed := ED)
        E = {c: {sd: life(sd, c)[-1] for sd in T.S1} for c in (b, t)}
        print(f"=== {w} ===")
        for k in sorted(k for k in E[t][0] if "voe" in k):
            vb = [E[b][sd].get(k, np.nan) for sd in T.S1]
            vt = [E[t][sd].get(k, np.nan) for sd in T.S1]
            print(f"  {k:22s} B {np.round(vb, 3).tolist()} T {np.round(vt, 3).tolist()} mean T - B "
                  f"{np.nanmean(np.subtract(vt, vb)):+.3f}")
        keys = T.keys_of(E[b][0], E[t][0])
        abil = T.ability(w, keys)
        d = sorted(((np.nanmean([E[t][sd].get(k, np.nan) - E[b][sd].get(k, np.nan) for sd in T.S1]), k) for k in abil))
        print(f"  ability keys {len(abil)}: smallest mean T - B {[(k, round(float(m), 3)) for m, k in d[:4]]}; "
              f"largest {[(k, round(float(m), 3)) for m, k in d[-3:]]}")
