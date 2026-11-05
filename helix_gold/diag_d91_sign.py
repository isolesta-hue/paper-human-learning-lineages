"""D91 example check (2026-10-26; written BEFORE it is run; a read-only diagnosis -- CLAUDE.md 결-2 "하고 알림").
The first use of CLAUDE.md 실-8 (4) "틀리는 결" (Q26, q26_3.out SIGN) found the gate brain without the branch maker (GA)
failing the bell items by abstention (all four candidates tie: 0.56-0.75 per bell) with the rest spread over the four
candidates -- no wrong candidate gathered. D91's example list (README, the user's question 10-26; LEDGER D91) filed
finding 173 (the frozen brain NEXT in the same world, END 0.079) under "illusion" (below chance, a wrong rule used with
confidence). Finding 173's own R8 gave abstention (~2/3, the kind gate blocking all four candidates) as the cause of the
below-chance score, but its lives predate the "d72pick" keys: where its non-abstained answers went was never recorded.
Run: NEXT (run_d72d.NEXT) seeds 0-2 with the current code, one worker (the one check job beside the queue piece), resume
off, results kept out of the caches (실-3: no new result under the old name; the cached lives stay finding 173's).
Readings:
  S1 (decides) per seed at END, pooled over the four bells: the right share, the abstain share, and each wrong candidate's
     share (c1 = stay, c2 / c3 = the two other neighbours; the d72pick keys). "Gathered" = one wrong candidate holds more
     than half of the non-abstained answers AND more than the right answer.
  S2 (report; a regression by the way) every other key at every session equal to the cached NEXT life of the same seed,
     NaN equal to NaN, the two Q25 reading keys ("contain table right", "multi trust") left out.
DECISION (fixed here; the record it changes is D91's example for finding 173): gathered in at least 2 of 3 seeds -> the
  example stays under "illusion" (for the non-abstained part) and the README says so; gathered in no seed -> finding 173
  moves to "blocked (abstention), the rest spread" beside D87 section 6 edition 1 (the same kind gate); otherwise "mixed".
  Two signs must agree before the move (실-8 (4)): S1 here, and finding 173's R8 (abstention ~2/3 in all ten seeds).
What it assumes: finding 173's world and brain as cached (d72d_10.out); d72_keys' candidate order. Cost: three lives of
about 10 minutes CPU each.
    python3 diag_d91_sign.py"""
import os
import pickle
import sys

os.environ["RIE_NO_RESUME"] = "1"

import numpy as np
import torch

import run_long as RL
from run_d72d import NEXT

SEEDS = [0, 1, 2]
SKIP = ("contain table right", "multi trust", "d72pick")


def run(task):
    torch.set_num_threads(1)
    return RL.life(task[1], task[0])


def same(x, y):
    try:
        return bool((np.isnan(x) and np.isnan(y)) or x == y)
    except TypeError:
        return repr(x) == repr(y)


if __name__ == "__main__":
    res = RL.map_lives([(sd, NEXT) for sd in SEEDS], 1, fn=run)
    gathered = []
    print("=== D91 example check: where finding 173's brain (NEXT) puts its bell answers, seeds 0-2 ===")
    for sd, new in zip(SEEDS, res):
        e = new[-1]
        right = np.mean([e[f"d72 next {j}"] for j in range(4)])
        ab = np.mean([e[f"d72 next {j} abstain"] for j in range(4)])
        pick = [np.mean([e[f"d72pick next {j} c{q}"] for j in range(4)]) for q in (1, 2, 3)]
        g = max(pick) > 0.5 * (1 - ab) and max(pick) > right
        gathered.append(g)
        print(f"S1 seed {sd}: right {right:.3f} abstain {ab:.3f} stay {pick[0]:.3f} others {pick[1]:.3f}/{pick[2]:.3f} "
              f"(non-abstained {1 - ab:.3f}; largest wrong share of it {max(pick) / max(1 - ab, 1e-9):.2f}) -> "
              f"{'gathered' if g else 'not gathered'}")
        print("    per bell: " + " | ".join(
            f"bell{j} right {e[f'd72 next {j}']:.2f} abstain {e[f'd72 next {j} abstain']:.2f} picks "
            f"{[round(e[f'd72pick next {j} c{q}'], 2) for q in (1, 2, 3)]}" for j in range(4)))
        old = pickle.load(open(os.path.join(RL.CACHE, f"seed{sd}_{NEXT}.pkl"), "rb"))
        bad = {}
        for i, (a, b) in enumerate(zip(new, old)):
            for k in sorted(set(a) | set(b)):
                if not k.startswith(SKIP) and not same(a.get(k, "MISSING"), b.get(k, "MISSING")):
                    bad.setdefault(k, []).append(i + 1)
        print(f"S2 seed {sd}: sessions {len(new)} vs cached {len(old)}; keys differing {len(bad)} "
              f"{list(bad.items())[:6]}")
    n = sum(gathered)
    verdict = ("stays under illusion (the non-abstained part)" if n >= 2 else
               "moves to blocked (abstention), the rest spread" if n == 0 else "mixed")
    print(f"DECISION: gathered in {n} of {len(SEEDS)} seeds -> finding 173 {verdict}")
    print("exit 0")
    sys.exit(0)
