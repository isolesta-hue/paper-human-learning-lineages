"""D49 T0 -- the distance-event device (distev.py) in its degenerate mode must give exactly the lives of the given parts
(2026-11-03; written and committed BEFORE any life of this test -- D49_DESIGN.md 4, 6.4 and 8: the draft is fixed here).

WHAT: "+evdeg" turns the world model into distev.DistBooks in mode "degen" (the parts' own two readings, carry off), riding
on the slots of "+grav" / "+contain" (the run_long.py hook, added 11-03 after sealed exam v2's answers were made -- D49_DESIGN.md
7.4). The stub check (check_d49_dev.py K1, 11-02: 136,104 item comparisons + the tables every session, equal) showed
degen = given on the heard stories and test items without lives; this is the lives' regression (CLAUDE.md 실-3): the same
brain with and without "+evdeg" must give the same record. It also shows that the hook leaves the old lives untouched (the
SP side below is a cached life of the code before the hook).
BRAINS -- the learning device's base brain (base_brain.BASE; "later learning-device tests take their base brain from
BASE(world)"). The design's draft named D93 (b)'s FULL for @sp, an older definition without the time-axis edition; BASE is
the current base brain and its @sp lives are cached too, so the number of new lives is the same (9):
  SP    = base_brain.BASE("SP") (cached seeds 0-2, T3's lives)        vs  SP + "+evdeg"    (new)
  GRAV  = BASE("SP") with its world "@sp" -> "@grav" (the same flags and the same partner "@askback"; the base brain has no
          @grav entry and the cache has no @grav life -- D49_DESIGN.md 6.4)  vs  GRAV + "+evdeg"  (both new)
  The flag goes before the partner tail "@askback" (the cache names' convention). Seeds 0-2. GRAV's lives are also T1's FULL
  seeds 0-2 (below).
JUDGEMENT (pre-registered; a regression question -- 실-1 (5): exact equality, no interval):
  SAME(pair, seed) = every session, every key both lives carry has the same repr (base_brain K4's form; the records hold no
  time or CPU key -- the cost goes to a side file). Keys only one side carries are listed (none expected -- the device writes
  no record of its own).
  PASS = SAME in all 6 (2 worlds x 3 seeds).
THE DECISION IT CHANGES (실-1 (2)): PASS -> T1 (the rediscovery lives in @grav: GRAV, GRAV without "+grav", GRAV with
"+evfull" in place of the given reading, seeds 0-9; GRAV's seeds 0-2 are this test's) is registered in this docstring in a
later commit, before its lives. FAIL -> no T1; the first divergence (실-8 (4)): the first session and key that differ, then
the first story or item whose reading differs (check_d49_dev.py's form on that life's world), the device is fixed, and the
fixed device gets a new pre-registration.
ASSUMES (실-1 (3)): the @sp and @grav generators as they are (5 x 5 grid, half-gap contact), 16 sessions, the parts from the
first session, the given parts' two readings (what is regressed against). Nothing here is fixed to the exam.
NEW LOGIC (실-1 (6)): none in T0 -- mode "degen" is the parts' own readings (the device's innate / learned / timing split:
D49_DESIGN.md 3).
SESSION DECISIONS (설-10): the device speaks only where the parts speak (the gate's views and the usefulness record keep
the device's class); the learner's practice choices stay the body's own.
FLAGS (실-6): flag_check() runs first -- "+evdeg" and "+evfull" against every quoted "+" / "@" / "-" name in the .py files,
both ways (neither may contain another name or be contained in one); the run stops on any hit. (11-02: clean against 165.)
COST: @sp ~40 min a life (T3's lives), @grav measured here (the design guessed 15-20 min); 9 new lives, 4 workers, one queue
piece (RIE_DEADLINE in the environment: no new life after it; a rerun continues from the cache).
    PYTHONDONTWRITEBYTECODE=1 RIE_DEADLINE=<epoch> python3 run_d49.py [WORKERS=4] > run_d49_t0.out

T1 -- "take the part away and learn it again" in @grav (written 2026-11-03 while T0's last two lives ran; committed BEFORE
T0's verdict and before any T1 life -- it runs only after T0's PASS, main_t1() checks run_d49_t0.out; D49_DESIGN.md 4 and 8
with their 11-02 corrections: gravity only -- containment's T1 is fixed by the code in the present worlds, K2 (a), and
waits for a world whose subjects move):
  FULL = GRAV (the given reading "until:edge+meet" on the slot of "+grav"; seeds 0-2 are T0's old side, cached)
  NOG  = GRAV without the flag "+grav" (the token; "+contain" and the world "@grav" stay) -- the part taken away
  DEV  = GRAV + "+evfull" (the device on the slot of "+grav" with every reading -- once, or until any of edge / meet / near --
         chosen by its vote on the heard stories; the slot of "+contain" gets every relation reading too, idle here: the
         @grav stories carry no relation particle, D49_DESIGN.md 4)
  Seeds 0-9 each; 27 new lives (FULL 3-9, NOG 0-9, DEV 0-9).
THE SCORE (one number a life, fixed here): S = the mean over sessions 1-16 of s_i = the mean of "grav floor" and "grav stack"
  in session i (the whole brain's accuracy on the falling questions of the rooms seen so far; the curve's area, 판-1 -- the
  question is how fast the device finds the reading: at the end its reading answers every test item as the part does,
  D49_DESIGN.md 4 K2 (b)). A session without both keys is left out and listed (none expected).
JUDGEMENT (pre-registered; the design's Delta = 0.05):
  d = S(DEV) - S(NOG) per seed; P = mean S(FULL) - mean S(NOG) (the part's share); G = mean d / P (the share recovered). The
  draft's "mean of G" becomes "G of the means" here, before the lives: a seed's own P can be near 0 (a body that learns the
  falling from the heard stories alone), and a ratio per seed would then be noise.
  P < Delta -> NOT JUDGED (the part's share in this brain and world is under Delta; no G).
  RECOVERED = the sign test on d (ties left out) gives p < 0.005 in d's favour (10 seeds: 10:0, or 9:0 with one tie) and mean
  d >= Delta and G >= 0.5.
  NOT RECOVERED = the 95% interval of mean d (t, 9 df) lies below Delta.
  Otherwise NOT JUDGED -> 30 seeds only if a decision still hangs on it (실-4 3, Q11): asked.
THE DECISION IT CHANGES (실-1 (2)): RECOVERED -> ask the user whether "+grav" sleeps with the device in its place (adoption only
  after 실-10's gate test: every part on, one taken out, and the device's pairs). NOT RECOVERED -> the given part stays, D103
  gets a "kept" line, and the error grain is read (실-8 (4): the first divergence -- the first session whose "ev falls given"
  is 0 against the first session whose s_i falls behind FULL's; chance on a falling question = 1/25 cells; where the wrong
  answers go -- one cell down, the given rule's stop, elsewhere -- counted per item in lives run again with item logging,
  registered then).
BASELINES AND SHUFFLE (실-2): run_baselines3.life as it is (M = the word heard most, C = co-occurrence counts with the item's
  context, N = the same normalised, and N on the session's words permuted across its sentences = the shuffle) on the world
  "ascii-grav" with the partner added as the lives add it (partner.add(w, answer=True) right after build_world), seeds 0-9, no
  learner; S of each from the same two keys. (Finding 130's run without the partner gave 0.000 on both keys in every session.)
  Reading: a baseline whose mean S reaches mean S(FULL) - Delta -> "the part is needed" is not written; one that reaches mean
  S(DEV) - Delta -> "the device found it" is not written.
DESCRIBED, NOT JUDGED: the curves (s_i per session, mean over seeds); the end session and the late mean (13-16); the first
  session with s_i >= 0.9 (판-1); "grav step" (the other motion words, one cell -- the device must not make them repeat: the
  harm side); "grav falls repeats" / "grav others repeat" (the tables); "voe float" / "voe through"; the body alone, "grav body
  unturned" / "grav body turned" (판-4: the whole brain judges, the body alone is recorded); DEV's own reading of "falls" per
  session -- "ev falls given" (1 = the given until:edge+meet) and "ev falls reading" (the index in distev.MOVE_READINGS), two
  record-only keys written for "+evfull" lives alone (run_long.py, this commit; T0's "+evdeg" records are untouched: the keys
  are written only when the device's mode is "full").
ASSUMES (실-1 (3)): the @grav generator as it is (5 x 5 grid; "falls" = the first motion word, the generator's fact; some rooms
  upside down), 16 sessions, the device's three stop events (edge, meet, near -- innate structure, D49_DESIGN.md 3 (가)), the
  base brain as it is, the partner "@askback".
LATE EFFECT / KIND (실-1 (5)): read as a curve (the late mean described); not a safety, leak or regression question.
NEW LOGIC (실-1 (6)): the composition of stop events = innate structure (가); which reading a motion word has = learned content
  (나); the timing = the part's (from session 1).
SESSION DECISIONS (설-10): as T0 -- the device speaks only where the part speaks; the learner's practice choices stay the
  body's own (NOG has no part to silence: the same silence holds trivially).
NOT THE EXAM'S SHAPE (D50, 실-1 (4)): @grav is not the sealed exam's form; whether a motion word moves once or until something
  stops it is a question of any world with motion.
FLAGS (실-6): no new flag ("+evfull" is in T0's check).
COST: an @grav life 32-49 min with 3-4 lives at once (T0); 27 lives, 3 workers (memory: the base brain's lives peak at 3.1-4.0
  GB and the container's limit is ~13.4 GiB; the new conditions have no recorded peak, so RIE_LIFE_GB=4.2), ~6-8 hours in
  queue pieces (RIE_DEADLINE = start + 50 min: the running lives then finish inside the two-hour limit).
    PYTHONDONTWRITEBYTECODE=1 RIE_LIFE_GB=4.2 RIE_DEADLINE=<epoch> python3 run_d49.py t1 [WORKERS=3] > run_d49_t1.out
"""
import glob
import math
import re
import sys

import numpy as np

import base_brain as BB
import run_long as RL

SEEDS = [0, 1, 2]
TAILW = "@askback"
DEG, FULLDEV = "+evdeg", "+evfull"


def with_flag(c, f):
    """the flag before the partner tail"""
    return c[:-len(TAILW)] + f + TAILW if c.endswith(TAILW) else c + f


SP = BB.BASE_Q37("SP")
GRAV = SP.replace("both@ascii@sp+", "both@ascii@grav+", 1)
PAIRS = [("SP", SP, with_flag(SP, DEG)), ("GRAV", GRAV, with_flag(GRAV, DEG))]


def flag_check():
    """(number of quoted names, collisions): the new flags against every quoted "+" / "@" / "-" name, both ways"""
    names = set()
    for f in sorted(glob.glob("*.py")):
        names |= set(re.findall(r"[\"']([+@-][A-Za-z0-9_]+)[\"']", open(f, encoding="utf-8").read()))
    new = (DEG, FULLDEV)
    bad = [(n, o) for n in new for o in sorted(names - set(new)) if n in o or o in n]
    bad += [(DEG, FULLDEV)] if DEG in FULLDEV or FULLDEV in DEG else []
    return len(names - set(new)), bad


def compare(a, b):
    """(key values compared, differing (session, key), keys only in a, keys only in b)"""
    if a is None or b is None or len(a) != len(b):
        return 0, [("life", "missing or the session count differs")], set(), set()
    n, diff, only_a, only_b = 0, [], set(), set()
    for i, (x, y) in enumerate(zip(a, b)):
        only_a |= set(x) - set(y)
        only_b |= set(y) - set(x)
        for k in sorted(set(x) & set(y)):
            n += 1
            if repr(x[k]) != repr(y[k]):
                diff.append((i + 1, k))
    return n, diff, only_a, only_b


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    assert SP.startswith("both@ascii@sp+") and SP.count("@sp") == 1 and "@grav" not in SP
    n_names, bad = flag_check()
    print(f"FLAGS (실-6): {DEG} / {FULLDEV} against {n_names} quoted names, both ways: {'clean' if not bad else bad}",
          flush=True)
    if bad:
        sys.exit("flag collision -- stop")
    for name, old, new in PAIRS:
        print(f"{name}: old {old}\n{' ' * len(name)}  new {new}", flush=True)
    # the longest lives first (@sp), then @grav; the cached SP lives load at once
    tasks = [(sd, c) for _, old, new in PAIRS for c in (new, old) for sd in SEEDS]
    res = RL.map_lives(tasks, workers)
    if any(r is None for r in res):
        print(f"PIECE DEADLINE: {sum(r is not None for r in res)} of {len(res)} lives ready -- no judgement yet", flush=True)
        sys.exit(0)
    life = dict(zip(tasks, res))
    ok = True
    for name, old, new in PAIRS:
        for sd in SEEDS:
            n, diff, only_old, only_new = compare(life[(sd, old)], life[(sd, new)])
            same = not diff
            ok &= same
            print(f"T0 {name} seed {sd}: {n} key values compared, differing {len(diff)}"
                  f"{' first ' + str(diff[:5]) if diff else ''}; keys only old {sorted(only_old) or 'none'}, only new "
                  f"{sorted(only_new) or 'none'} -> {'SAME' if same else 'DIFFERENT'}", flush=True)
    print(f"T0: {'PASS' if ok else 'FAIL'}", flush=True)


# ---- T1 (registered 11-03 before T0's verdict and any T1 life; it runs only after T0's PASS -- the docstring) ---------
T1_SEEDS = list(range(10))
DELTA = 0.05
KEYS_S = ("grav floor", "grav stack")
DESCR = ("grav step", "grav falls repeats", "grav others repeat", "voe float", "voe through", "grav body unturned",
         "grav body turned", "ev falls given", "ev falls reading")
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201,
        12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 19: 2.093, 29: 2.045, 99: 1.984}     # (run_d89.py's table)


def drop_flag(c, name):
    """c without the flag "+name" -- the token, not a substring ("@grav" the world and "+gravall" stay apart)"""
    toks = c.split("+")
    assert toks.count(name) == 1, (name, c)
    toks.remove(name)
    return "+".join(toks)


NOG = drop_flag(GRAV, "grav")
T1 = (("FULL", GRAV), ("NOG", NOG), ("DEV", with_flag(GRAV, FULLDEV)))


def s_curve(st):
    """s_i per session: the mean of the two falling keys; nan when either is missing"""
    out = []
    for d in st:
        v = [float(d.get(k, float("nan"))) for k in KEYS_S]
        out.append(sum(v) / len(v) if all(x == x for x in v) else float("nan"))
    return out


def s_of(st):
    """(S = the mean of s_i over the sessions that have it, the sessions left out)"""
    c = s_curve(st)
    v = [x for x in c if x == x]
    return (sum(v) / len(v) if v else float("nan")), [i + 1 for i, x in enumerate(c) if x != x]


def sign_p(w, l):
    """two-sided sign test"""
    n, k = w + l, max(w, l)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def ci95(d):
    """(mean, low, high): t interval (run_d89.py's form)"""
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
    t = T975.get(len(d) - 1) or T975[min((k for k in T975 if k >= len(d) - 1), default=99)]
    return m, m - t * se, m + t * se


def baselines_t1(seeds):
    """실-2: run_baselines3.life as it is on "ascii-grav" with the partner added as the lives add it -> {name: [S per seed]}"""
    import partner
    import run_baselines3 as B3
    bw = RL.build_world

    def with_partner(name, seed):
        w = bw(name, seed)
        partner.add(w, answer=True)
        return w
    out = {}
    try:
        RL.build_world = with_partner
        for sd in seeds:
            for shuffle in (False, True):
                recs, _ = B3.life("ascii-grav", sd, shuffle)
                for b in (("N",) if shuffle else ("M", "C", "N")):
                    st = [{k: r.get((b, k), float("nan")) for k in KEYS_S} for r in recs]
                    out.setdefault(b + ("/shuf" if shuffle else ""), []).append(s_of(st)[0])
    finally:
        RL.build_world = bw
    return out


def main_t1():
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    if "T0: PASS" not in open("run_d49_t0.out", encoding="utf-8").read():
        sys.exit("T1 runs only after T0's PASS (run_d49_t0.out) -- stop")
    assert GRAV.split("+").count("grav") == 1 and NOG.split("+").count("grav") == 0 and "@grav+" in NOG
    for name, c in T1:
        print(f"T1 {name}: {c}", flush=True)
    # seed by seed, the device first (a fault in its new record keys shows in the first minutes); FULL 0-2 are cached
    order = ("DEV", "NOG", "FULL")
    cond = dict(T1)
    tasks = [(sd, cond[n]) for sd in T1_SEEDS for n in order]
    res = RL.map_lives(tasks, workers)
    if any(r is None for r in res):
        print(f"PIECE DEADLINE: {sum(r is not None for r in res)} of {len(res)} lives ready -- no judgement yet", flush=True)
        sys.exit(0)
    life = dict(zip(tasks, res))
    S, left = {}, {}
    for name, c in T1:
        S[name] = []
        for sd in T1_SEEDS:
            s, lo = s_of(life[(sd, c)])
            S[name].append(s)
            if lo:
                left[(name, sd)] = lo
    print(f"sessions left out (a key missing): {left or 'none'}", flush=True)
    for name, c in T1:
        cur = np.array([s_curve(life[(sd, c)]) for sd in T1_SEEDS])
        print(f"T1 {name} s_i (mean over seeds): " + " ".join(f"{x:.3f}" for x in np.nanmean(cur, 0)), flush=True)
        first = [next((i + 1 for i, x in enumerate(row) if x >= 0.9), None) for row in cur]
        print(f"   {name} S per seed: " + " ".join(f"{x:.4f}" for x in S[name]) + f"; mean {np.mean(S[name]):.4f}; end "
              f"{np.nanmean(cur[:, -1]):.4f}; late (13-16) {np.nanmean(cur[:, 12:]):.4f}; first session >= 0.9 {first}",
              flush=True)
        for k in DESCR:
            m = np.array([[float(d.get(k, float("nan"))) for d in life[(sd, c)]] for sd in T1_SEEDS])
            if np.isnan(m).all():
                continue
            print(f"   {name} {k}: " + " ".join(f"{x:.3f}" for x in np.nanmean(m, 0)), flush=True)
    d = np.array(S["DEV"]) - np.array(S["NOG"])
    P = float(np.mean(S["FULL"]) - np.mean(S["NOG"]))
    w_, l_ = int((d > 1e-12).sum()), int((d < -1e-12).sum())
    p = sign_p(w_, l_)
    m, lo, hi = ci95(d)
    G = m / P if P > 0 else float("nan")
    if P < DELTA:
        v = "NOT JUDGED (the part's share P < Delta)"
    elif w_ > l_ and p < 0.005 and m >= DELTA and G >= 0.5:
        v = "RECOVERED"
    elif hi < DELTA:
        v = "NOT RECOVERED"
    else:
        v = "NOT JUDGED"
    print(f"T1: d = S(DEV) - S(NOG) per seed " + " ".join(f"{x:+.4f}" for x in d) + f"; mean {m:+.4f} ({w_}:{l_}, sign "
          f"p={p:.4f}), 95% [{lo:+.4f}, {hi:+.4f}]; P = S(FULL) - S(NOG) = {P:+.4f}; G = {G:.3f} -> {v}", flush=True)
    base = baselines_t1(T1_SEEDS)
    for b, xs in base.items():
        mb = float(np.mean(xs))
        notes = ([f"reaches S(FULL) - Delta: 'the part is needed' is not written"] if mb >= np.mean(S["FULL"]) - DELTA else []) \
            + ([f"reaches S(DEV) - Delta: 'the device found it' is not written"] if mb >= np.mean(S["DEV"]) - DELTA else [])
        print(f"BASELINE {b}: S per seed " + " ".join(f"{x:.4f}" for x in xs) + f"; mean {mb:.4f}"
              + (f" -- {'; '.join(notes)}" if notes else ""), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "t1":
        main_t1()
    else:
        main()
