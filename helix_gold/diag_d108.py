"""D108 first step (2026-11-03, after sealed exam v2's grading; written and committed BEFORE it is run): does a part's speaking
flip on and off from session to session? A read-only diagnostic of saved lives -- no new life (CLAUDE.md 결-2: a read-only
diagnostic, done and told). Ledger D108 (11-02, from the game-tech blog's "chunk streaming" post: a piece switched on and off
225 times at a border until the off line was put 0.6 cells beyond the on line -- hysteresis).
WHAT IS COUNTED: the usefulness gate (D83 (1), "+useful") decides per question form whether a part speaks; each session's record
"use <part> says in" = the number of forms in which the part speaks at the end of that session. Per life and part:
  changes   = sessions s = 2..16 whose "says in" differs from session s - 1;
  reversals = changes whose direction is opposite to the part's previous change (on -> off -> on counts 1 reversal at the
              second change) -- the back-and-forth that hysteresis would remove.
  Only (life, part) pairs where the part spoke in at least one session are counted ("speaking pairs").
POPULATION A (judged): the base brain's cached lives -- base_brain.BASE(world) for BELL, SP, TEN (every cached seed) and the
  base brain in @grav (run_d49.GRAV, T1's FULL, seeds 0-9). POPULATION B (described only): every cached life in cache_long_v2
  whose condition carries "+useful" (ablations included -- the same gate).
DECISION (fixed here, 실-1 (2)):
  FREQUENT if, in population A, the median reversals over speaking pairs is >= 2, or some part has >= 4 reversals in at least
    a quarter of its speaking pairs -> D108's second step: pre-register a two-line test (an "on" line and a farther "off" line)
    on the parts that flip, judged by the whole brain's curve (판-1), lives in queue pieces -- told before it starts.
  RARE if the median reversals is <= 1 and no part has > 2 reversals in more than a tenth of its speaking pairs -> D108's
    first step closes as "rare" (its own falsifier, the ledger: "뒤집힘이 드묾(생애당 한두 번)").
  Otherwise IN BETWEEN -> described, and the user is asked whether the second step is worth its cost.
ASSUMES (실-1 (3)): the per-session record only -- flips inside a session, and an "on" in one form offset by an "off" in another
  in the same session, are not seen, so the counts are a lower bound (written as such); 16 sessions; the gate as it is. The
  method-layer knobs and the old gate (D69) leave no per-session speaking record in these lives -- not counted (listed).
NEW LOGIC: none (read only). NOT THE EXAM'S SHAPE: the gate acts in every world.
    PYTHONDONTWRITEBYTECODE=1 python3 diag_d108.py > diag_d108.out
"""
import glob
import os
import pickle
import re
import statistics

import base_brain as BB
import run_d49 as D

CACHE = "cache_long_v2"
KEY = re.compile(r"^use (\S+) says in$")


def lives_of(cond):
    out = []
    for p in sorted(glob.glob(os.path.join(CACHE, f"seed*_{glob.escape(cond)}.pkl"))):
        m = re.match(r"seed(\d+)_", os.path.basename(p))
        if m and os.path.basename(p) == f"seed{m.group(1)}_{cond}.pkl":
            out.append((int(m.group(1)), p))
    return out


def counts(st):
    """{part: (changes, reversals)} for the parts that spoke in some session"""
    parts = sorted({m.group(1) for d in st for k in d for m in [KEY.match(str(k))] if m})
    out = {}
    for p in parts:
        seq = [d.get(f"use {p} says in") for d in st]
        seq = [float(x) if x is not None and x == x else None for x in seq]
        if not any(x for x in seq if x):
            continue
        ch = rev = 0
        last_dir = 0
        prev = None
        for x in seq:
            if x is None:
                continue
            if prev is not None and x != prev:
                ch += 1
                d_ = 1 if x > prev else -1
                if last_dir and d_ != last_dir:
                    rev += 1
                last_dir = d_
            prev = x
        out[p] = (ch, rev)
    return out


def summarise(name, lives):
    per_part = {}
    allrev = []
    for (label, sd, path) in lives:
        with open(path, "rb") as f:
            st = pickle.load(f)
        for p, (ch, rev) in counts(st).items():
            per_part.setdefault(p, []).append((label, sd, ch, rev))
            allrev.append(rev)
    print(f"== {name}: {len(lives)} lives, {len(allrev)} speaking (life, part) pairs", flush=True)
    for p in sorted(per_part):
        xs = per_part[p]
        ch = [x[2] for x in xs]
        rv = [x[3] for x in xs]
        print(f"   {p:10s} speaking in {len(xs):3d} lives; changes median {statistics.median(ch):.1f} max {max(ch)}; "
              f"reversals median {statistics.median(rv):.1f} max {max(rv)}; share with >= 4 reversals "
              f"{sum(r >= 4 for r in rv) / len(rv):.2f}; share with > 2 {sum(r > 2 for r in rv) / len(rv):.2f}", flush=True)
    return per_part, allrev


def main():
    conds = [(w, BB.BASE_Q37(w)) for w in BB.WORLDS] + [("GRAV", D.GRAV)]
    A = [(w, sd, p) for w, c in conds for sd, p in lives_of(c)]
    per_part, allrev = summarise("A (base brain)", A)
    med = statistics.median(allrev) if allrev else float("nan")
    q4 = any(sum(x[3] >= 4 for x in xs) / len(xs) >= 0.25 for xs in per_part.values())
    r2 = all(sum(x[3] > 2 for x in xs) / len(xs) <= 0.10 for xs in per_part.values())
    v = "FREQUENT" if (med >= 2 or q4) else ("RARE" if (med <= 1 and r2) else "IN BETWEEN")
    print(f"D108 step 1 (population A): median reversals {med:.1f}; a part with >= 4 reversals in a quarter of its lives: "
          f"{q4}; every part with > 2 reversals in at most a tenth: {r2} -> {v}", flush=True)
    B = []
    for p in sorted(glob.glob(os.path.join(CACHE, "seed*_*.pkl"))):
        m = re.match(r"seed(\d+)_(.+)\.pkl$", os.path.basename(p))
        if m and "useful" in re.split(r"[+@]", m.group(2)):          # the flag token "+useful" ("+usepair" is another)
            B.append((m.group(2)[:24], int(m.group(1)), p))
    summarise("B (every cached life with +useful, described)", B)
    print("not counted (no per-session speaking record in these lives): the method-layer knobs, the old gate D69", flush=True)


if __name__ == "__main__":
    main()
    os._exit(0)
