"""D93 (b) confirm -- the report items the pre-registration (run_d93b.py docstring, STAGE 2) names but the runner's
table does not print (2026-10-31; written AFTER the table, read only: no new life, it decides nothing -- the verdicts are
the runner's, d93b_c.out):
  (1) per confirmed part, R_p and A_p (and I_p) with their 95% intervals and sign counts, seeds 0-9;
  (2) SIGN (CLAUDE.md 실-8 (4), all lives and items) for the bell items of FULL and of every confirmed "-p": at END, pooled
      over the 10 lives and the four bells -- the right share, the abstain share, each wrong candidate's share (c1 = stay,
      c2 / c3 = the two other neighbours; the d72pick keys); "gathered" = one wrong candidate holds more than half of the
      non-abstained answers AND more than the right answer (the D91 rule);
  (3) the per-session curve of the confirmed parts (late effects, 실-1 (5)): mean over seeds of the removal effect R per
      session, and of the alone effect A.
  R0 (regression): the END means of R / A / I recomputed here equal the runner's table, and so does each verdict.
    python3 look_d93b.py > look_d93b.out"""
import os
import pickle

import warnings

import numpy as np

import run_d69 as D69
import run_d93b as B
import run_long as RL
from run_d72 import score as d72score, sign
from run_d89 import ci95

SEEDS = B.CONFIRM
CONFIRMED = {"BELL": ["wmctx", "branch"], "SP": ["wmrev", "bind", "track", "contain", "gate"]}
TABLE = {("BELL", "wmctx"): (0.307, 0.000, 0.307, "함께여야만(시너지)"), ("BELL", "branch"): (0.461, 0.162, 0.299, "함께여야만(시너지)"),
         ("SP", "wmrev"): (0.118, 0.117, 0.001, "효과 없음"), ("SP", "bind"): (0.100, 0.206, -0.106, "대신하는 부품 있음(중복)"),
         ("SP", "track"): (0.179, 0.268, -0.089, "대신하는 부품 있음(중복)"),
         ("SP", "contain"): (0.064, 0.000, 0.064, "함께여야만(시너지)"), ("SP", "gate"): (0.124, None, None, None)}


def life(sd, c):
    return pickle.load(open(os.path.join(RL.CACHE, f"seed{sd}_{c}.pkl"), "rb"))


def s_at(world, stats, i, keys):
    """the main score at session i (END = the last), the same reading as run_d93b.score"""
    if world == "BELL":
        return float(np.nanmean([d72score(stats[i], j, "next") for j in range(4)]))
    v = [stats[i].get(k, np.nan) for k in keys]
    v = [float(x) if isinstance(x, (int, float)) else np.nan for x in v]
    return float(np.nanmean(v)) if not all(np.isnan(v)) else np.nan


def verdict(R, A, I):
    mI, a, b, pI = sign(I)
    _, loI, hiI = ci95(I)
    mR, aR, bR, pR = sign(R)
    D = B.DELTA
    return ("함께여야만(시너지)" if pI < 0.005 and mI >= D else "대신하는 부품 있음(중복)" if pI < 0.005 and mI <= -D
            else "방해" if pR < 0.005 and mR <= -D else "효과 없음" if -D < loI and hiI < D else "판정 안 남")


def main():
    warnings.simplefilter("ignore", RuntimeWarning)
    keys = D69.r1_keys("sp", life(0, B.full("SP")))
    ok_all = True
    print("=== D93 (b) confirm -- report items (read only; verdicts are the runner's, d93b_c.out) ===")
    for world in ("BELL", "SP"):
        F = [life(sd, B.full(world)) for sd in SEEDS]
        E = [life(sd, B.empty(world)) for sd in SEEDS]
        n_s = len(F[0])
        print(f"--- {world} (seeds 0-9, {n_s} sessions)")
        for p in CONFIRMED[world]:
            M = [life(sd, B.minus(world, p)) for sd in SEEDS]
            R = np.array([s_at(world, F[i], -1, keys) - s_at(world, M[i], -1, keys) for i in range(len(SEEDS))])
            if p == "gate":
                mR, aR, bR, pR = sign(R)
                _, lo, hi = ci95(R)
                t = TABLE[(world, p)]
                same = abs(mR - t[0]) < 0.0006
                ok_all &= same
                print(f"  (1) {p}: R {mR:+.3f} [{lo:+.3f}, {hi:+.3f}] ({aR}:{bR}, p = {pR:.4f}); A, I undefined (no gate alone)"
                      f" | R0 same as the table: {same}")
                curve = [np.nanmean([s_at(world, F[i], s, keys) - s_at(world, M[i], s, keys) for i in range(len(SEEDS))])
                         for s in range(n_s)]
                print(f"  (3) {p} R per session: " + " ".join(f"{x:+.2f}" for x in curve))
                continue
            P = [life(sd, B.plus(world, p)) for sd in SEEDS]
            A = np.array([s_at(world, P[i], -1, keys) - s_at(world, E[i], -1, keys) for i in range(len(SEEDS))])
            I = R - A
            v = verdict(R, A, I)
            t = TABLE[(world, p)]
            same = (abs(R.mean() - t[0]) < 0.0006 and abs(A.mean() - t[1]) < 0.0006 and abs(I.mean() - t[2]) < 0.0006
                    and v == t[3])
            ok_all &= same
            line = []
            for name, d in (("R", R), ("A", A), ("I", I)):
                m, a, b, pp = sign(d)
                _, lo, hi = ci95(d)
                line.append(f"{name} {m:+.3f} [{lo:+.3f}, {hi:+.3f}] ({a}:{b}, p = {pp:.4f})")
            print(f"  (1) {p}: " + " | ".join(line) + f" -> {v} | R0 same as the table: {same}")
            cR = [np.nanmean([s_at(world, F[i], s, keys) - s_at(world, M[i], s, keys) for i in range(len(SEEDS))])
                  for s in range(n_s)]
            cA = [np.nanmean([s_at(world, P[i], s, keys) - s_at(world, E[i], s, keys) for i in range(len(SEEDS))])
                  for s in range(n_s)]
            print(f"  (3) {p} R per session: " + " ".join(f"{x:+.2f}" for x in cR))
            print(f"  (3) {p} A per session: " + " ".join(f"{x:+.2f}" for x in cA))
        if world == "BELL":
            for name, lives in [("FULL", F)] + [(f"-{p}", [life(sd, B.minus(world, p)) for sd in SEEDS])
                                                  for p in CONFIRMED[world]]:
                e = [L[-1] for L in lives]
                have = all(f"d72pick next {j} c1" in x for x in e for j in range(4))
                if not have:
                    print(f"  (2) SIGN {name}: the d72pick keys are not in these lives -- not recorded")
                    continue
                def shares(xs):
                    right = np.mean([x[f"d72 next {j}"] for x in xs for j in range(4)])
                    ab = np.mean([x[f"d72 next {j} abstain"] for x in xs for j in range(4)])
                    pick = [np.mean([x[f"d72pick next {j} c{q}"] for x in xs for j in range(4)]) for q in (1, 2, 3)]
                    return right, ab, pick, max(pick) > 0.5 * (1 - ab) and max(pick) > right
                right, ab, pick, g = shares(e)
                n_g = sum(shares([x])[3] for x in e)
                print(f"  (2) SIGN {name} (END, 10 lives x 4 bells): right {right:.3f} abstain {ab:.3f} wrong: stay "
                      f"{pick[0]:.3f} others {pick[1]:.3f} / {pick[2]:.3f} (non-abstained {1 - ab:.3f}; largest wrong share "
                      f"of it {max(pick) / max(1 - ab, 1e-9):.2f}) -> {'gathered' if g else 'not gathered'}; lives gathered "
                      f"{n_g} of {len(e)}")
    print(f"R0 (the table recomputed, means and verdicts): {'PASS' if ok_all else 'FAIL'}")


if __name__ == "__main__":
    main()
