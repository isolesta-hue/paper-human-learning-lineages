"""Finding 192's open question -- why the context book's share appears only from session 13 (2026-11-01; read only: saved
lives and the world generator's records, no new life, no learning; it decides nothing).
  (1) The bell world's schedule: rooms come phase by phase (run_long: order = phase after phase, PER_SESSION rooms a
      session); per seed, the phase that holds the upside-down rooms ("flipped": every move turned, the bell's "up" with
      it) and the first session that meets one.
  (2) Per session, seeds 0-9 (the D93 (b) lives): the bell score of FULL, FULL - wmctx, FULL - branch; the context book's
      gate counters in FULL (median "use wmctx said rows", "changed"); the branch maker's median "branch made" and
      "branch bell made" in FULL and in FULL - wmctx.
    python3 look_d93b2_s13.py > look_d93b2_s13.out"""
import os
import pickle
import warnings

import numpy as np

import run_d93b as B
import run_long as RL
from integrated import build_world
from run_d72 import score as d72score

SEEDS = range(10)


def life(sd, c):
    return pickle.load(open(os.path.join(RL.CACHE, f"seed{sd}_{c}.pkl"), "rb"))


def main():
    warnings.simplefilter("ignore", RuntimeWarning)
    print("=== why from session 13 -- read only ===")
    print("(1) the bell world's schedule (world records)")
    for sd in (0, 1, 2):
        w = build_world("ascii-d72next", sd)
        ph = [sorted(int(c) for c in p) for p in w.phases]
        turned = {c for c, cat in enumerate(w.categories) if cat.get("flipped")}
        flat = [c for p in ph for c in p]       # a room's phase fixes its session block; the order inside a phase does not
        sess = [flat[i:i + RL.PER_SESSION] for i in range(0, len(flat), RL.PER_SESSION)]
        first = next(i + 1 for i, s in enumerate(sess) if any(c in turned for c in s))
        print(f"  seed {sd}: phase sizes {[len(p) for p in ph]}, turned rooms in phase(s) "
              f"{[i for i, p in enumerate(ph) if set(p) & turned]}, {len(sess)} sessions, first session with a turned room "
              f"{first}, turned rooms per session from it {[sum(c in turned for c in s) for s in sess[first - 1:]]}")
    F = [life(sd, B.full("BELL")) for sd in SEEDS]
    MW = [life(sd, B.minus("BELL", "wmctx")) for sd in SEEDS]
    MB = [life(sd, B.minus("BELL", "branch")) for sd in SEEDS]
    med = lambda L, k, i: float(np.nanmedian([x[i].get(k, np.nan) for x in L]))
    sc = lambda L, i: float(np.nanmean([np.nanmean([d72score(x[i], j, "next") for j in range(4)]) for x in L]))
    print("(2) per session, seeds 0-9: bell score FULL / -wmctx / -branch | FULL wmctx said rows, changed (median) | "
          "branch made / bell made (median): FULL, -wmctx")
    for i in range(len(F[0])):
        print(f"  {i + 1:2d}: {sc(F, i):.3f} / {sc(MW, i):.3f} / {sc(MB, i):.3f} | {med(F, 'use wmctx said rows', i):.0f}, "
              f"{med(F, 'use wmctx changed', i):.0f} | {med(F, 'branch made', i):.1f} / {med(F, 'branch bell made', i):.1f}, "
              f"{med(MW, 'branch made', i):.1f} / {med(MW, 'branch bell made', i):.1f}")
    print("exit 0")


if __name__ == "__main__":
    main()
