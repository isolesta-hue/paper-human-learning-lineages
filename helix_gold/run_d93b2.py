"""D93 (b) partner 2 x 2s -- finding 191 decision (a)(ii), CLAUDE.md 실-9 (2026-10-31; written and fixed BEFORE any life of
this test). Which part is each synergy part's partner?

Candidates named before any life (finding 191, "짐작"):
  BELL "@d72next": wmctx <-> branch -- both synergy (I +0.307 / +0.299), both appear from session 13, removing either
       pushes the bell answers into abstention.
  SP "@sp": contain <-> track -- findings 177 / 178: contain answers only with track.
Cells on the FULL background (the whole brain, where the synergy was seen): FULL, FULL - A, FULL - B are the cached D93 (b)
lives (seeds 0-9); FULL - A - B is new, seeds 0-2 (실-9: 3 seeds). No new flag, flags only removed (실-6 untouched).
Per seed s (seeds 0-2), with S the D93 (b) main score at END (run_d93b.score):
  D_A = S(FULL - B) - S(FULL - A - B)   (A's removal effect when B is absent)
  D_B = S(FULL - A) - S(FULL - A - B)   (B's removal effect when A is absent)
  X   = S(FULL) - S(FULL - A) - S(FULL - B) + S(FULL - A - B)   (the pair's interaction; reported)
Readings (fixed here; 3 seeds = direction, 실-9):
  "A needs B" when D_A <= Δ/2 (0.025) in all 3 seeds -- A's whole-brain contribution (R_A, finding 191) mostly vanishes
      without B.
  BELL also "branch needs wmctx (beyond its alone share)" when D_branch <= A_branch + Δ/2 in all 3 seeds (A_branch = the
      seed's own +branch - EMPTY from D93 (b)) -- without wmctx, branch gives no more than it gives alone.
  SP: only "contain needs track" is read (track's alone share 0.268 is larger than its whole-brain share -- an overlap
      part, finding 191; its D_track is reported).
  Partner named for A when "A needs B"; not named -> the partner is elsewhere: recorded, and whether to search further
      (2 x 2s with the other speaking parts: BELL wmrev, the gate, epi; SP wmrev, bind, the gate, epi) is asked.
What it changes (실-1 (2)): the effect map's pair edges (D97 (a) second edition) and the reading of Q38 (a named pair is
judged together: neither part is put to sleep or adopted on a test without the other); a "not named" sends the search on.
What it assumes (실-1 (3)): D93 (b)'s worlds, FULL and score; the FULL background (not EMPTY -- the synergy was seen in the
whole); 3 seeds catch only large effects (R_wmctx 0.307, R_branch 0.461, R_contain 0.064 -- contain's margin is small:
a "not needs" there is read as "direction unclear" unless D_contain >= Δ/2 in all 3 seeds). In-session decisions
(설-10): none new. Late effects (실-1 (5)): END read; the per-session D curves are reported. Innate / learned / timing
(실-1 (6)): nothing new. SIGN (실-8 (4)): the bell items of FULL - wmctx - branch (abstain share, wrong shares) reported.
Cost: BELL 3 lives x ~15 min + SP 3 lives x ~40 min ~ 2.5 CPU-hours (~1.3 h on 2 workers, pieces under RIE_DEADLINE).
    python3 run_d93b2.py [WORKERS=2]"""
import os
import pickle
import sys

import numpy as np

import run_d69 as D69
import run_d93b as B
import run_long as RL

SEEDS = [0, 1, 2]
PAIRS = {"BELL": ("wmctx", "branch"), "SP": ("contain", "track")}
HALF = B.DELTA / 2


def minus2(world, a, b):
    body, tail = B.WORLDS[world]
    head, fl = B.flags_of(body)
    return head + "".join(f for f in fl if f not in ("+" + a, "+" + b)) + tail


def cached(sd, c):
    return pickle.load(open(os.path.join(RL.CACHE, f"seed{sd}_{c}.pkl"), "rb"))


def s_at(world, stats, i, keys):
    if world == "BELL":
        from run_d72 import score as d72score
        return float(np.nanmean([d72score(stats[i], j, "next") for j in range(4)]))
    v = [stats[i].get(k, np.nan) for k in keys]
    v = [float(x) if isinstance(x, (int, float)) else np.nan for x in v]
    return float(np.nanmean(v)) if not all(np.isnan(v)) else np.nan


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    tasks = [(sd, minus2(w, *PAIRS[w])) for w in ("SP", "BELL") for sd in SEEDS]
    res = RL.map_lives(tasks, workers)
    if any(r is None for r in res):
        print(f"PIECE DEADLINE: {sum(r is not None for r in res)} of {len(res)} lives ready -- no table", flush=True)
        sys.exit(0)
    out = dict(zip(tasks, res))
    keys = D69.r1_keys("sp", cached(0, B.full("SP")))
    print(f"=== D93 (b) partner 2 x 2s, seeds 0-2, FULL background, Δ/2 = {HALF} ===")
    for world in ("BELL", "SP"):
        a, b = PAIRS[world]
        F = [cached(sd, B.full(world)) for sd in SEEDS]
        MA = [cached(sd, B.minus(world, a)) for sd in SEEDS]
        MB = [cached(sd, B.minus(world, b)) for sd in SEEDS]
        MAB = [out[(sd, minus2(world, a, b))] for sd in SEEDS]
        S = lambda L, i=-1: [s_at(world, x, i, keys) for x in L]
        f, ma, mb, mab = np.array(S(F)), np.array(S(MA)), np.array(S(MB)), np.array(S(MAB))
        DA, DB, X = mb - mab, ma - mab, f - ma - mb + mab
        print(f"--- {world}: pair ({a}, {b}); S FULL {np.round(f, 3).tolist()} -{a} {np.round(ma, 3).tolist()} "
              f"-{b} {np.round(mb, 3).tolist()} -both {np.round(mab, 3).tolist()}")
        print(f"  D_{a} (its removal with {b} absent) {np.round(DA, 3).tolist()} mean {DA.mean():+.3f}; "
              f"D_{b} {np.round(DB, 3).tolist()} mean {DB.mean():+.3f}; X {np.round(X, 3).tolist()} mean {X.mean():+.3f}")
        needs_a = bool(np.all(DA <= HALF))
        print(f"  '{a} needs {b}': {needs_a}" + ("" if needs_a or world != "SP" or np.all(DA >= HALF)
                                                  else " (direction unclear -- the margin is small)"))
        if world == "BELL":
            E = [cached(sd, B.empty(world)) for sd in SEEDS]
            P = [cached(sd, B.plus(world, b)) for sd in SEEDS]
            Ab = np.array(S(P)) - np.array(S(E))
            needs_b = bool(np.all(DB <= Ab + HALF))
            print(f"  '{b} needs {a} (beyond its alone share)': {needs_b} (alone share per seed {np.round(Ab, 3).tolist()})")
            e = [x[-1] for x in MAB]
            if all(f"d72pick next {j} c1" in x for x in e for j in range(4)):
                right = np.mean([x[f"d72 next {j}"] for x in e for j in range(4)])
                ab = np.mean([x[f"d72 next {j} abstain"] for x in e for j in range(4)])
                pick = [np.mean([x[f"d72pick next {j} c{q}"] for x in e for j in range(4)]) for q in (1, 2, 3)]
                print(f"  SIGN -both (END, 3 lives x 4 bells): right {right:.3f} abstain {ab:.3f} wrong {np.round(pick, 3).tolist()}"
                      f" -> {'gathered' if max(pick) > 0.5 * (1 - ab) and max(pick) > right else 'not gathered'}")
        n = len(F[0])
        cDA = [np.nanmean([s_at(world, MB[i], s, keys) - s_at(world, MAB[i], s, keys) for i in range(len(SEEDS))])
               for s in range(n)]
        cDB = [np.nanmean([s_at(world, MA[i], s, keys) - s_at(world, MAB[i], s, keys) for i in range(len(SEEDS))])
               for s in range(n)]
        print(f"  D_{a} per session: " + " ".join(f"{x:+.2f}" for x in cDA))
        print(f"  D_{b} per session: " + " ".join(f"{x:+.2f}" for x in cDB))
    print("exit 0")
