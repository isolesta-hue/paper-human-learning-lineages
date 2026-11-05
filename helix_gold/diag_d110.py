"""D110 first step (2026-11-03; the user, 11-03: "응, 셋 다 추천대로 진행해줘." -- written and committed BEFORE it is run):
"the amount one must record = the amount one did not predict" (ledger D110, from the Braid rewind post). Does an amount the
learner measures on itself, with no outside grading, fall over a life and move with the outside scores? If it does, it is a
candidate for the closed loop's inner signal (the method layer could steer by it). A read-only diagnostic of saved lives -- no
new life (CLAUDE.md 결-2).
THE MEASURE (what exists in every saved base-brain life -- D82's per-element records were never lived, finding 176): before a
session's new rooms are practised, the method layer's "stay" branch is asked the new rooms' held-out heard sentences
("dash fresh before", run_long.py: judge_score on the set-aside sentences, before any practice of them). U_s = 1 - that =
the share of the new experience the learner did NOT predict from what it already knew (sessions 2-16; session 1 has none).
THE OUTSIDE SCORE O_s (graded by the world's keys, never seen by the learner): BELL the mean of "d72 next 0-3"; SP / TEN the
mean over the world's ability keys present in that session (run_t3.ability on the life's keys); @grav s_i (run_d49.s_curve).
POPULATION A (judged): the base brain's cached lives -- base_brain.BASE(BELL / SP / TEN) seeds 0-2 and run_d49.GRAV seeds
0-9 (19 lives). Per life:
  FALL  = the least-squares slope of U over sessions 2-16 is below 0;
  TRACK = the correlation of the session-to-session changes, corr(-dU_s, dO_s) over s = 3-16 (first differences remove the
          common drift of both with time), is above 0;
  CONTROL = the same correlation with O taken from another life of the same world (the next seed, cyclic) -- what a shared
          schedule of rooms alone gives.
DECISION (fixed here; sign tests over the 19 lives, p < 0.005 -> 16 of 19):
  (a) FALL in >= 16 and TRACK in >= 16 and CONTROL in <= 12 -> a candidate inner signal: D110 step 2 = a pre-registered test
      in which the method layer reads U (its own unpredicted share) as an extra score -- asked before it starts (a new use in
      the method layer, 설-6 (1): a knob first).
  (b) FALL in >= 16 but TRACK in <= 12 -> "falls by memorising, not with ability" (the ledger's falsifier) -> not usable as
      is; D110 parked with its reopen condition.
  (c) FALL in <= 12 -> this measure does not fall -> D110 parked (reopen: a true description length -- bits of the new
      moments under the model -- or a world whose new rooms do not grow harder by phase).
  (d) otherwise -> described and asked.
ASSUMES (실-1 (3)): U is a prediction share on held-out heard sentences, not a bit count; the rooms come in phases, so later
  new rooms may be harder (U can rise while learning) -- the reason for first differences and the control; 15 sessions; the
  method layer on (every base-brain life has it).
NEW LOGIC: none (read only). NOT THE EXAM'S SHAPE: any world with new experience.
    PYTHONDONTWRITEBYTECODE=1 python3 diag_d110.py > diag_d110.out
"""
import os
import pickle

import numpy as np

import base_brain as BB
import run_d49 as D
import run_long as RL
import run_t3 as T3
from run_d72 import sign


def life(c, sd):
    with open(os.path.join(RL.CACHE, f"seed{sd}_{c}.pkl"), "rb") as f:
        return pickle.load(f)


def outside(world, st):
    if world == "GRAV":
        return D.s_curve(st)
    if world == "BELL":
        return [float(np.nanmean([s.get(f"d72 next {j}", np.nan) for j in range(4)])) for s in st]
    keys = T3.ability(world, [k for k in st[-1] if isinstance(st[-1][k], (int, float))])
    return [float(np.nanmean([s.get(k, np.nan) for k in keys])) if keys else np.nan for s in st]


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 4 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return np.nan
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def main():
    pop = [(w, BB.BASE_Q37(w), [0, 1, 2]) for w in ("BELL", "SP", "TEN")] + [("GRAV", D.GRAV, list(range(10)))]
    rows = []
    for w, c, seeds in pop:
        L = {sd: life(c, sd) for sd in seeds}
        for i, sd in enumerate(seeds):
            st = L[sd]
            U = np.array([1 - float(s.get("dash fresh before", np.nan)) for s in st])[1:]
            O = np.array(outside(w, st))[1:]
            other = L[seeds[(i + 1) % len(seeds)]]
            Oc = np.array(outside(w, other))[1:]
            s_ = np.arange(len(U))
            ok = ~np.isnan(U)
            slope = float(np.polyfit(s_[ok], U[ok], 1)[0]) if ok.sum() >= 4 else np.nan
            tr = corr(-np.diff(U), np.diff(O))
            ct = corr(-np.diff(U), np.diff(Oc))
            rows.append((w, sd, slope, tr, ct, U, O))
            print(f"{w} seed {sd}: U first {np.nanmean(U[:3]):.3f} last {np.nanmean(U[-3:]):.3f} slope {slope:+.4f}/session; "
                  f"O first {np.nanmean(O[:3]):.3f} last {np.nanmean(O[-3:]):.3f}; corr(-dU, dO) {tr:+.3f}; control {ct:+.3f}",
                  flush=True)
    n = len(rows)
    fall = sum(r[2] < 0 for r in rows if r[2] == r[2])
    track = sum(r[3] > 0 for r in rows if r[3] == r[3])
    ctrl = sum(r[4] > 0 for r in rows if r[4] == r[4])
    _, pf, nf, _ = sign([-r[2] for r in rows])
    print(f"FALL {fall} of {n}; TRACK {track} of {n}; CONTROL {ctrl} of {n}", flush=True)
    for w in ("BELL", "SP", "TEN", "GRAV"):
        rr = [r for r in rows if r[0] == w]
        print(f"   {w}: FALL {sum(r[2] < 0 for r in rr)}/{len(rr)}, TRACK {sum(r[3] > 0 for r in rr)}/{len(rr)}, "
              f"CONTROL {sum(r[4] > 0 for r in rr)}/{len(rr)}; mean corr {np.nanmean([r[3] for r in rr]):+.3f} "
              f"(control {np.nanmean([r[4] for r in rr]):+.3f})", flush=True)
    if fall >= 16 and track >= 16 and ctrl <= 12:
        v = "(a) a candidate inner signal -- D110 step 2 is asked"
    elif fall >= 16 and track <= 12:
        v = "(b) falls by memorising, not with ability -- not usable as is; D110 parked"
    elif fall <= 12:
        v = "(c) this measure does not fall -- D110 parked"
    else:
        v = "(d) in between -- described and asked"
    print(f"D110 step 1 -> {v}", flush=True)


if __name__ == "__main__":
    main()
    os._exit(0)
