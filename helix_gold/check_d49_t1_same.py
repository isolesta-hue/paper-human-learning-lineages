"""D49 T1, a description after the judgement (2026-11-03; written after T1's verdict RECOVERED and before this check is run --
it judges nothing and moves no T1 number): T1 printed S(DEV) = S(FULL) to the fourth decimal in all ten seeds and every
described key of DEV equal to FULL's, so G = 1.000. Two readings fit that print: (a) the device's lives ARE the part's lives --
the device took the given reading (until:edge+meet) at the very session the part's own table first said "falls repeats", and
nothing else in the life moved; (b) the means only coincide. This reads the cached lives (cache_long_v2, read only) and tells
the two apart.
  For each seed 0-9 and each session 1-16: every record key of the FULL life against the DEV life -- equal (numbers equal, nan
  equal to nan; lists, tuples and dicts compared element by element), the device's own two record keys ("ev falls given", "ev
  falls reading", written for "+evfull" lives alone) left out and listed. Also NOG against FULL as a contrast (they must differ).
  Then, per seed, the first session whose "ev falls given" is 1 against the first whose "grav falls repeats" is 1 (DEV's life).
OUTCOME WORDS: "the same life" = every key equal in every session of every seed; else the keys and sessions that differ.
WHAT IT CHANGES (실-1 (2)): the wording of finding 194 (the same life vs equal means) and the cost of 실-10's gate test before the
  adoption question: if the lives are the same, a swap of "+grav" for the device needs no @grav lives in the gate test (the
  swap is the identity there) -- the gate test's lives go to the other worlds of the base brain.
ASSUMES: the T1 caches as they are (seeds 8 FULL, 9 DEV and 9 NOG were resumed from D11 states after the 14:06Z container
  restart; a resumed life equals an uninterrupted one -- check_resume).
    PYTHONDONTWRITEBYTECODE=1 python3 check_d49_t1_same.py > check_d49_t1_same.out
"""
import math
import pickle

import run_d49 as D

OWN = ("ev falls given", "ev falls reading")


def same(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    try:
        r = a == b
        return bool(r) if not hasattr(r, "all") else bool(r.all())
    except Exception:
        return repr(a) == repr(b)


def life(cond, sd):
    with open(f"cache_long_v2/seed{sd}_{cond}.pkl", "rb") as f:
        return pickle.load(f)


def compare(x, y, skip=()):
    """[(session, key)] that differ; keys present on one side only count as differing"""
    out = []
    for i, (a, b) in enumerate(zip(x, y)):
        for k in sorted(set(a) | set(b), key=str):
            if k in skip:
                continue
            if k not in a or k not in b or not same(a[k], b[k]):
                out.append((i + 1, k))
    if len(x) != len(y):
        out.append(("sessions", f"{len(x)} vs {len(y)}"))
    return out


def main():
    c = dict(D.T1)
    all_same, nog_diff = True, []
    for sd in D.T1_SEEDS:
        full, dev, nog = life(c["FULL"], sd), life(c["DEV"], sd), life(c["NOG"], sd)
        diff = compare(full, dev, skip=OWN)
        only_dev = sorted({k for s in dev for k in s} - {k for s in full for k in s}, key=str)
        nd = compare(full, nog)
        nog_diff.append(len(nd))
        g = next((i + 1 for i, s in enumerate(dev) if s.get("ev falls given") == 1.0), None)
        r = next((i + 1 for i, s in enumerate(dev) if s.get("grav falls repeats") == 1.0), None)
        all_same &= not diff
        keys = len(full[0])
        print(f"seed {sd}: FULL vs DEV {'every key equal' if not diff else f'{len(diff)} (session, key) differ: {diff[:8]}'}"
              f" ({keys} keys a session, 16 sessions; DEV's own keys left out: {only_dev}); FULL vs NOG: {len(nd)} differ; "
              f"DEV first session with the given reading {g}, with 'grav falls repeats' = 1: {r}", flush=True)
    print(f"RESULT: {'the same life -- every FULL key equals the DEV key in every session of every seed' if all_same else 'NOT the same life (see the seeds above)'}; "
          f"NOG differs from FULL in {min(nog_diff)}-{max(nog_diff)} (session, key) pairs a seed", flush=True)


if __name__ == "__main__":
    main()
