"""D93 ceiling check (2026-10-27; world side only, before any life -- CLAUDE.md 설-4 "천장 시험", D93_DESIGN.md section 6):
does the relation world give enough evidence to tell its four relations apart, and which evidence is needed?

An ideal reader sees every room's ticks (the moves, never the "why") and, in the acting edition, Dami's acts. For every
ordered pair of things (x, y) and lag dt in 0..4 it counts the ticks where x moved and y moved dt ticks later, against y's
base rate of moving in a tick (one-sided binomial tail; threshold 0.01 / the number of pair-lag candidates, the branch
maker's rule -- no new constant). Observation alone: "x then y at dt" pairs. With acts: the same count over Dami's acts
on x only ("do x"). The ideal labels: cause x -> y = do(x) moves y at some dt > 0 and do(y) does not move x; mutual = do
moves the other both ways; corr = seen together at dt 0 but do(x) does not move y either way; seq = seen x then y at
dt > 0 but do(x) does not move y; none = nothing. Reported per world size (rooms per life 23, the bell world's; ticks
per room T) and per edition (watch only / with N_ACT acts per room on things chosen at random): the share of the four true
pairs labelled right, and false labels on the 52 unrelated ordered pairs, mean over seeds 0-19. Not a decision rule: it
sets the world's size before the pre-registration (section 6 -- grow rooms / ticks if the ideal reader cannot tell).
    python3 peek_d93.py"""
import itertools
import math

import numpy as np

import rel3t as R

TRUE = {("A", "B"): "cause", ("C", "D"): "corr", ("D", "C"): "corr", ("E", "F"): "mutual", ("F", "E"): "mutual",
        ("G", "J"): "seq"}
LAGS = range(5)


def tail(k, n, p):
    """P(X >= k), X ~ Binomial(n, p)."""
    if k <= 0:
        return 1.0
    return float(sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def life(seed, rooms, T, n_act):
    rng = np.random.default_rng(seed)
    lag = int(rng.integers(1, 4))
    obs = {}                                          # (x, y, dt) -> [hits, trials]
    do = {}
    moved_ticks, ticks_total = {x: 0 for x in R.THINGS}, 0
    for _ in range(rooms):
        room = R.Room(rng, lag=lag)
        acts = {}
        for _ in range(n_act):
            t = int(rng.integers(0, T - 4))
            acts[t] = (R.THINGS[int(rng.integers(len(R.THINGS)))], R.DIRS[int(rng.integers(6))])
        ticks = room.run(T, acts)
        ticks_total += T
        for t, out in enumerate(ticks):
            for x in out:
                moved_ticks[x] += 1
                book = do if t in acts and acts[t][0] == x else obs
                for y in R.THINGS:
                    if y == x:
                        continue
                    for dt in LAGS:
                        if t + dt < T:
                            c = book.setdefault((x, y, dt), [0, 0])
                            c[1] += 1
                            c[0] += y in ticks[t + dt] and not (dt == 0 and False)
    base = {y: moved_ticks[y] / ticks_total for y in R.THINGS}
    n_cand = len(R.THINGS) * (len(R.THINGS) - 1) * len(LAGS)
    thr = 0.01 / n_cand

    def dep(book, x, y, lags):
        return any(book.get((x, y, dt), [0, 0])[1] > 0 and
                   tail(book[(x, y, dt)][0], book[(x, y, dt)][1], base[y]) < thr for dt in lags)
    labels = {}
    for x, y in itertools.permutations(R.THINGS, 2):
        d_xy, d_yx = dep(do, x, y, range(1, 5)), dep(do, y, x, range(1, 5))
        o0, o_late = dep(obs, x, y, [0]), dep(obs, x, y, range(1, 5))
        if n_act:
            lab = ("mutual" if d_xy and d_yx else "cause" if d_xy else "corr" if o0 else "seq" if o_late else "none")
        else:                                         # watching only: the order is all there is
            o_back = dep(obs, y, x, range(1, 5))
            lab = ("corr" if o0 else "mutual" if o_late and o_back else "cause or seq" if o_late else "none")
        labels[(x, y)] = lab
    return labels


if __name__ == "__main__":
    print("=== D93 ceiling: an ideal reader of the relation world (rel3t), seeds 0-19 ===")
    for rooms, T, n_act in ((23, 12, 0), (46, 24, 0), (23, 12, 2), (23, 24, 2), (46, 12, 2), (23, 12, 4), (23, 24, 4),
                            (46, 12, 4), (46, 24, 4)):
        right = {k: 0 for k in ("cause", "corr", "mutual", "seq")}
        false, watch = 0, {}
        for sd in range(20):
            lab = life(sd, rooms, T, n_act)
            for (x, y), v in lab.items():
                t = TRUE.get((x, y))
                if t is None:
                    false += v not in ("none",) and (y, x) not in TRUE
                elif n_act:
                    right[t] += v == t
                else:
                    watch[(t, v)] = watch.get((t, v), 0) + 1
        if n_act:
            per = {k: right[k] / (20 * sum(1 for v in TRUE.values() if v == k)) for k in right}
            print(f"rooms {rooms} T {T} acts {n_act}: right " + " ".join(f"{k} {v:.2f}" for k, v in per.items()) +
                  f" | false labels on unrelated pairs {false / 20:.2f} per life")
        else:
            print(f"rooms {rooms} T {T} watching only: true pair -> label counts {sorted(watch.items())} | false "
                  f"{false / 20:.2f} per life")
    print("exit 0")
