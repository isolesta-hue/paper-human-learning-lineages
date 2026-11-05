"""The learning device's base brain, read from one place (2026-10-30, ledger Q37 -- written before its check ran).

History: finding 178 (the gate brain: every part on + "+useful+usepair"; the partner world "@askback" where it applies)
-> finding 181 (Q26, 10-26: + the branch maker "+branch", `run_q26.GB`) -> finding 189 (T3, 10-30: the time-axis part's
general reader edition "+timeline+tlpred+tlquiet+tlgen" does no harm in the bell world, "@sp" and "@ten") -> Q37 (the user,
10-30: "응, 너의 추천대로 해줘.") -> that edition joins the base brain. No new flag, no new name (CLAUDE.md 실-6).
-> finding 198 (Q39, 11-03: the user's "응, 셋 다 추천대로 진행해줘." to the device after its gate test; run_d49g.py's
DECISION (a) -- no harm in BELL, SP, TEN, and the device alone equals the given parts in @grav and @sp): the distance-event
device "+evfull" (D49, distev.py) joins, in place of the given readings of "+grav" (until:edge+meet) and "+contain" (follow).
The older definitions (run_q26.GB, run_d93b.full, run_t3.base) stay as they were: runs pre-registered on them (D93 (b) stage
2, under way) keep their brains (실-3). Since Q39 the time-axis edition is BASE_Q37(world), the brain of the runs registered
on it (run_d49.py, run_d49g.py, diag_d108.py, diag_d110.py -- their condition strings are unchanged). Later learning-device
tests take their base brain from BASE(world) here.
    BASE(world), world in WORLDS = ("BELL", "SP", "TEN") -- the same strings as run_d49g.py's "T" conditions
    (run_d49g.with_dev(BASE_Q37(world))), so the gate test's T lives (seeds 0-2) are this brain's first lives.
    BASE_Q37(world) -- the same strings as T3's "T" conditions (run_t3.with_part(world, run_t3.EDITIONS["gen"])).
CHECK (python3 base_brain.py -> check_base_brain_q39.out; read-only, no new life; PASS needs all eight; K1-K4 are the
Q37 checks of check_base_brain.out, now on BASE_Q37):
  K1 BASE_Q37(world) == run_t3.with_part(world, EDITIONS["gen"]) for every world.
  K2 every flag of BASE_Q37(world) is one the code already reads (its quoted "+name" appears in run_long.py or
     worldmodel.py), and the four time-axis flags are among them.
  K3 the cached lives of BASE_Q37(world) exist for seeds 0-2 in every world.
  K4 the regression of finding 189's "다음": in the bell world (no question words) BASE_Q37's lives equal the old base
     brain's (run_q26.GB) on every key both carry, in every session, seeds 0-2 (repr); the keys only BASE_Q37 carries are
     listed (the part's own records) -- they are the part's, not a change of the old ones.
  K5 BASE(world) == run_d49g.with_dev(BASE_Q37(world)) for every world (the gate test's T).
  K6 every flag of BASE(world) is read by the code (run_long.py, worldmodel.py or distev.py), "+evfull" among them.
  K7 the cached lives of BASE(world) exist for seeds 0-2 in every world.
  K8 the regression of finding 198 in the bell world (where the device has no stopping motion or carrying relation to
     read): BASE's lives equal BASE_Q37's on every key both carry, in every session, seeds 0-2 (repr); the keys only BASE
     carries are listed (the device's own "ev ..." records)."""
import os
import pickle
import re
import sys

import run_long as RL
import run_q26 as Q26
import run_t3 as T

WORLDS = ("BELL", "SP", "TEN")
EDITION = "+timeline+tlpred+tlquiet+tlgen"     # finding 189, Q37 (10-30)
TL_FLAGS = ("+timeline", "+tlpred", "+tlquiet", "+tlgen")
EDITION_EV = "+evfull"                          # finding 198, Q39 (11-03): the distance-event device (D49, distev.py)
SEEDS = [0, 1, 2]


def BASE_Q37(world):
    """the base brain from Q37 to Q39 (the old base brain with EDITION before the partner tail "@askback")"""
    old = T.base(world)
    return old[:-len(T.TAILW)] + EDITION + T.TAILW if old.endswith(T.TAILW) else old + EDITION


def BASE(world):
    """the learning device's base brain in a world (Q39: BASE_Q37 with EDITION_EV before the partner tail "@askback")"""
    q = BASE_Q37(world)
    return q[:-len(T.TAILW)] + EDITION_EV + T.TAILW if q.endswith(T.TAILW) else q + EDITION_EV


def flags(cond):
    body = cond.split("@askback")[0]
    head, _, rest = body.partition("+")
    return ["+" + f for f in rest.split("+") if f]


def life(sd, c):
    f = os.path.join(RL.CACHE, f"seed{sd}_{c}.pkl")
    return pickle.load(open(f, "rb")) if os.path.exists(f) else None


def same_lives(old, new):
    """(key values compared, [(seed, session, key) that differ], keys only `new` carries) over seeds 0-2, every session"""
    diff, only_new, n = [], set(), 0
    for sd in SEEDS:
        lo, ln = life(sd, old), life(sd, new)
        if lo is None or ln is None or len(lo) != len(ln):
            diff.append((sd, "life missing or session count differs"))
            continue
        for i, (a, c) in enumerate(zip(lo, ln)):
            only_new |= set(c) - set(a)
            for k in set(a) & set(c):
                n += 1
                if repr(a[k]) != repr(c[k]):
                    diff.append((sd, i + 1, k))
    return n, diff, only_new


if __name__ == "__main__":
    import run_d49g as G                         # (imported here: run_d49g imports this module)
    ok = True
    src = open("run_long.py").read() + open("worldmodel.py").read()
    src_ev = src + open("distev.py").read()
    for w in WORLDS:
        b = BASE_Q37(w)
        k1 = b == T.with_part(w, T.EDITIONS["gen"])
        fl = flags(b)
        missing = [f for f in fl if not re.search(r"[\"']" + re.escape(f) + r"[\"']", src)]
        k2 = not missing and all(f in fl for f in TL_FLAGS)
        have = [sd for sd in SEEDS if os.path.exists(os.path.join(RL.CACHE, f"seed{sd}_{b}.pkl"))]
        k3 = have == SEEDS
        print(f"{w}: BASE_Q37 = {b}")
        print(f"  K1 same as T3's T: {k1}; K2 flags read by the code: {k2} ({len(fl)} flags{', missing ' + str(missing) if missing else ''});"
              f" K3 lives of seeds {have}: {k3}")
        ok &= k1 and k2 and k3
    n, diff, only_new = same_lives(Q26.GB, BASE_Q37("BELL"))
    k4 = not diff
    print(f"K4 bell world, old base brain vs BASE_Q37, seeds 0-2, every session: {n} key values compared, differing {len(diff)}"
          f"{' ' + str(diff[:5]) if diff else ''}; keys only BASE_Q37 carries: {sorted(only_new) if only_new else 'none'} -> {k4}")
    ok &= k4
    for w in WORLDS:
        b = BASE(w)
        k5 = b == G.with_dev(BASE_Q37(w))
        fl = flags(b)
        missing = [f for f in fl if not re.search(r"[\"']" + re.escape(f) + r"[\"']", src_ev)]
        k6 = not missing and EDITION_EV in fl
        have = [sd for sd in SEEDS if os.path.exists(os.path.join(RL.CACHE, f"seed{sd}_{b}.pkl"))]
        k7 = have == SEEDS
        print(f"{w}: BASE = {b}")
        print(f"  K5 same as the gate test's T: {k5}; K6 flags read by the code: {k6} ({len(fl)} flags"
              f"{', missing ' + str(missing) if missing else ''}); K7 lives of seeds {have}: {k7}")
        ok &= k5 and k6 and k7
    n, diff, only_new = same_lives(BASE_Q37("BELL"), BASE("BELL"))
    k8 = not diff
    print(f"K8 bell world, BASE_Q37 vs BASE, seeds 0-2, every session: {n} key values compared, differing {len(diff)}"
          f"{' ' + str(diff[:5]) if diff else ''}; keys only BASE carries: {sorted(only_new) if only_new else 'none'} -> {k8}")
    ok &= k8
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
