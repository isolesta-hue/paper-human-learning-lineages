"""T3 (2026-10-28; written and fixed BEFORE any T3 life): the time-axis part does no harm in the base brain's other homes.

The plan (D93_DESIGN.md 14, ledger "지금 할 일" 1 and D95): regression -> T1 the relation world (finding 184) -> T2 "when"
(finding 185) -> Q33 "+tlquiet" (finding 186) -> D95 the general reader -> **T3: no harm in the worlds the part was not made
in** (the bell world, "@sp", "@ten"; Q26's C3 form) -> the adoption is asked (결-2) before the sealed exam v2 (Q34's order).
CLAUDE.md 실-1 (4) (10-25): a part made in one kind of world is checked in at least one other kind before it joins the brain
-- these three are that check. None of them holds a "when" question or a clock word; "@sp" and "@ten" hold GO-joined stories
with "where" (EODI) questions -- the tracker's -- which the general reader may bind and answer beside the tracker (the gate
decides who speaks, D95_DESIGN.md 8); the bell world holds ordered moments (the branch maker's). So what the part changes
there is the same answer by another route or a side effect -- T3 reads which.
EDITION (fixed here by D95's decision, read from run_d95.py's table only): D95 (a) -> "gen" = "+timeline+tlpred+tlquiet+
tlgen" (the general reader); D95 (b) -> "hand" = "+timeline+tlwhen+tlpred+tlquiet" (Q33's edition, finding 186); D95 (c) or
(d) -> the user is asked first and T3 waits.
Brains (the base brain = the gate brain + the order device + the branch maker, Q26; flags kept exactly -- no new flag, no
new name, CLAUDE.md 실-6 untouched):
  BELL  B = run_q26.GB ("@d72next"; seeds 0-2 cached -- D93 (b)'s FULL)          T = B + EDITION
  SP    B = run_d93b.full("SP") ("@sp" + "@askback"; seeds 0-2 cached -- (b))    T = B with EDITION before "@askback"
  TEN   B = run_w7pilot.cond("ten", "ALL") + run_d93b.TAIL + "@askback" (new)     T = B with EDITION before "@askback"
  The cached B lives are valid with the code now: check_d95_reg.py lived the bell world's GB (seed 0) and "@sp" FULL
  (seed 0) again for 3 sessions -- every key equal (check_d95_reg2.out PASS).
STAGE 1 (seeds 0-2, every world). Δ = 0.05 (Q26's C3 and D93 (b)'s size for these keys).
  H1 (main, per world -- the harm screen) on the ABILITY keys: the R1 keys (run_d69.r1_keys: the world's main keys --
     "@sp" "sp word4" / "sp scene4", "@ten" "ten count" / "ten pick" / "ten next" / "ten box new" / "voe ten" -- and the
     common "contain", "story", "never-heard", "chain", "multi", "describe"; body keys out); in BELL the "d72 next" keys and
     the common ones the same way; abstain shares and the part's own families (run_d95.OWN) out. FLAG a key when T - B is
     below 0 in all three seeds and the mean <= -Δ. No flag -> "해 없음 (3시드 거르기)".
     Why not T2 / D95's HARM filter as it is (run_t2.harm_keys): it also holds the method layer's knobs and counts ("lr",
     "chunk w", "side w", "fmt ...", "branch made" ...) -- values with no better direction (finding 185's "fmt candidate"
     was a path, not a loss); listed from a cached B life's key NAMES (no values) before this was fixed.
  PATH (report): the other keys of that filter (knobs, counts, records) changed 3:0 by |mean| >= Δ -> "the learner's path
     changed" (the gate grades every part on the part's own items too, so other parts' decisions can move); given with the
     adoption question, no decision of its own.
  SAME (report, per world): T equal to B (repr) on every key of that filter in every life -> "조용함 — 정확히 같음".
  GAIN (report, no claim): ability keys above 0 in all three seeds with the mean >= +Δ.
  SPEAK (report): END "use timeline said rows", "use timeline says in" / "forms", "tl gen bind" of every T life.
  SIGN (실-8 (4), every life and item): the bell items of B and T at END -- right, the share on each wrong candidate (stay /
     the two other neighbours; d72pick c1-c3), abstain; chance 0.25. In SP / TEN, for a flagged key: its per-seed values and
     the first session where T leaves B (the first divergence -- records).
STAGE 2 (only a world with a FLAG; seeds 3-9 of B and T in that world, read over seeds 0-9):
  per flagged key: "해" when run_d69.decided says worse (sign test p < 0.005 and |mean| >= 0.02); "해 없음" when the 95%
  interval's lower end > -Δ; else "판정 안 남".
DECISION (fixed here):
  (a) every world "해 없음" (no flag at stage 1, or every flagged key "해 없음" at stage 2) -> the adoption of EDITION into
      the base brain is asked (결-2), before the sealed exam v2.
  (b) a key "해" in a world -> report the world, the keys, whether the part spoke there, the first divergence -> ask (the gate
      should have kept it quiet there; any fix is a new pre-registration).
  (c) "판정 안 남" at stage 2 -> report and ask (more seeds only if a decision still turns on it -- Q11).
SEED 99 SMOKE (check_t3_smoke.py -> check_t3_smoke.out, 2 sessions, records only; seen before this was fixed): every
edition lives in every world without an error; the general reader's edition SPEAKS in "@sp" and "@ten" by the gate's all-
forms decision (use timeline said rows 489 / 550 by session 2, says in 0 of its recorded forms -- its own items moved the
all-forms sum above 0), Q33's edition stays quiet there (0), neither speaks in the bell world by session 2. Nothing changed
after it (the readings already held SPEAK and SAME).
What it assumes (실-1 (3)): these three worlds (the base brain's homes besides the part's own); the base brain of Q26; the
harm filter; 3 seeds catch only a harm >= Δ in every seed (a smaller harm in one world is left to the sealed exam and later
lives); EDITION from D95. 실-1 (6): the part = innate structure (the time axis, the event table, the story graph, the binding
device) + learned content (rules, clock readings, bindings, tables) + timing (all within a life as the record fills) -- as
in D95. In-session decisions (설-10): the part is quiet in the learner's own choices ("+tlquiet"), speaks when measured and
in the gate's grading. Late effect (실-1 (5)): a safety question -- END is read, the stage-2 curve of a flagged key is
reported. Overlap (실-9): none new.
Cost: stage 1 -- TEN B 3 + T 3 (~64 min each), SP T 3 (~39 min), BELL T 3 (~17 min) ~ 9 CPU-hours; stage 2 at most 14 lives
in a flagged world.
    python3 run_t3.py gen|hand [WORKERS=3]
    python3 run_t3.py gen|hand stage2 BELL|SP|TEN [WORKERS=3]"""
import json
import os
import sys

import numpy as np

import run_d69 as D69
import run_d93b as B93
import run_d95 as D95
import run_long as RL
import run_q26 as Q26
import run_t2 as T2
import run_w7pilot as P
from run_d72 import sign
from run_d89 import ci95

EDITIONS = {"gen": D95.GEN, "hand": D95.HAND}
WORLDS = ("TEN", "SP", "BELL")                       # the longest lives first (the piece window, HANDOFF 5)
DELTA = 0.05
S1, S2 = [0, 1, 2], list(range(10))
TAILW = "@askback"


def base(world):
    if world == "BELL":
        return Q26.GB
    if world == "SP":
        return B93.full("SP")
    return P.cond("ten", "ALL") + B93.TAIL + TAILW


def with_part(world, ed):
    b = base(world)
    return b[:-len(TAILW)] + ed + TAILW if b.endswith(TAILW) else b + ed


def keys_of(b, t):
    return [k for k in T2.harm_keys(b, t) if not k.startswith(D95.OWN)]


def ability(world, keys):
    main = ("d72 next",) if world == "BELL" else P.MAIN[world.lower()]
    return [k for k in keys if "body" not in k and "abstain" not in k and k.startswith(main + P.COMMON)]


def screen(E, world, ed):
    b, t = base(world), with_part(world, ed)
    keys = keys_of(E[b][S1[0]], E[t][S1[0]])
    abil = ability(world, keys)
    flag, gain, path = [], [], []
    for k in keys:
        d = [E[t][sd].get(k, np.nan) - E[b][sd].get(k, np.nan) for sd in S1]
        m, pos, neg, _ = sign(d)
        if k in abil:
            if neg == len(S1) and m <= -DELTA:
                flag.append((k, round(m, 3)))
            if pos == len(S1) and m >= DELTA:
                gain.append((k, round(m, 3)))
        elif max(pos, neg) == len(S1) and abs(m) >= DELTA:
            path.append((k, round(m, 3)))
    same = all(repr(E[t][sd].get(k)) == repr(E[b][sd].get(k)) for sd in S1 for k in keys)
    return abil, flag, gain, path, same


def first_divergence(lb, lt, k):
    for i, (x, y) in enumerate(zip(lb, lt)):
        if repr(x.get(k)) != repr(y.get(k)):
            return i + 1
    return None


def cpu_min(c, seeds):
    v = [json.load(open(f))["cpu_cum_s"][-1] / 60 for sd in seeds
         for f in [os.path.join(RL.CACHE + "_cpu", f"seed{sd}_{c}.json")] if os.path.exists(f)]
    return np.mean(v) if v else np.nan


def bell_sign(E, c, seeds):
    rows = []
    for j in range(4):
        v = [[E[c][sd].get(f"d72pick next {j} c{q}", np.nan) for q in range(1, 4)] for sd in seeds]
        rows.append(f"bell{j} right {np.nanmean([E[c][sd].get(f'd72 next {j}', np.nan) for sd in seeds]):.2f} stay "
                    f"{np.nanmean([x[0] for x in v]):.2f} others {np.nanmean([x[1] for x in v]):.2f}/"
                    f"{np.nanmean([x[2] for x in v]):.2f} abstain "
                    f"{np.nanmean([E[c][sd].get(f'd72 next {j} abstain', np.nan) for sd in seeds]):.2f}")
    return " | ".join(rows)


def lives(tasks, workers):
    res = RL.map_lives(tasks, workers)
    if any(r is None for r in res):
        print(f"PIECE DEADLINE: {sum(r is not None for r in res)} of {len(res)} lives ready -- no table", flush=True)
        sys.exit(0)
    return dict(zip(tasks, res))


if __name__ == "__main__":
    ed_name = sys.argv[1]
    ed = EDITIONS[ed_name]
    if len(sys.argv) > 2 and sys.argv[2] == "stage2":
        world = sys.argv[3]
        workers = int(sys.argv[4]) if len(sys.argv) > 4 else 3
        b, t = base(world), with_part(world, ed)
        out = lives([(sd, c) for sd in S2 for c in (t, b)], workers)
        E = {c: {sd: out[(sd, c)][-1] for sd in S2} for c in (b, t)}
        _, flag, _, _, _ = screen(E, world, ed)
        print(f"=== T3 stage 2 ({ed_name}): {world}, seeds 0-9, the keys flagged at stage 1: {flag} ===")
        verdicts = []
        for k, _ in flag:
            d = [E[t][sd].get(k, np.nan) - E[b][sd].get(k, np.nan) for sd in S2]
            dec, m, p = D69.decided(d)
            _, lo, hi = ci95(d)
            v = "해" if dec < 0 else "해 없음" if lo > -DELTA else "판정 안 남"
            verdicts.append(v)
            curve = [round(float(x), 3) for x in np.nanmean([[s.get(k, np.nan) for s in out[(sd, t)]] for sd in S2], axis=0)
                     - np.nanmean([[s.get(k, np.nan) for s in out[(sd, b)]] for sd in S2], axis=0)]
            print(f"{k}: T - B {m:+.3f} [{lo:+.3f}, {hi:+.3f}] (p = {p:.4f}) -> {v}; per-session T - B {curve}")
        if world == "BELL":
            for n, c in (("B", b), ("T", t)):
                print(f"SIGN {n}: {bell_sign(E, c, S2)}")
        dec = ("(b) harm -- report and ask" if "해" in verdicts else "(c) report and ask" if "판정 안 남" in verdicts
               else f"{world} 해 없음 -- with the other worlds' stage 1: (a) the adoption is asked")
        print(f"DECISION {dec}")
        print("exit 0")
        sys.exit(0)
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    tasks = [(sd, c) for sd in S1 for w in WORLDS for c in (with_part(w, ed), base(w))]
    out = lives(tasks, workers)
    E = {c: {sd: out[(sd, c)][-1] for sd in S1} for _, c in tasks}
    print(f"=== T3 ({ed_name} = {ed}): no harm in the base brain's other homes, seeds 0-2 ===")
    flagged = []
    for w in WORLDS:
        b, t = base(w), with_part(w, ed)
        abil, flag, gain, path, same = screen(E, w, ed)
        print(f"H1 {w}: {len(abil)} ability keys; flagged (3:0 down, mean <= -{DELTA}): {flag if flag else 'none'} -> "
              f"{'걸림 -> stage 2' if flag else '해 없음 (3시드 거르기)'}")
        print(f"PATH {w} (other keys 3:0, |mean| >= {DELTA}): {path if path else 'none'}")
        print(f"SAME {w}: {'조용함 — 정확히 같음' if same else 'not equal'}; GAIN (3:0 up, mean >= {DELTA}): {gain if gain else 'none'}")
        for sd in S1:
            e = E[t][sd]
            print(f"SPEAK {w} seed {sd}: use timeline said rows {e.get('use timeline said rows', 0)}, says in "
                  f"{e.get('use timeline says in', 0)}/{e.get('use timeline forms', 0)}; tl gen bind {e.get('tl gen bind')}")
        for k, _ in flag:
            print(f"SIGN {w} {k}: B {[E[b][sd].get(k) for sd in S1]} T {[E[t][sd].get(k) for sd in S1]}; first divergence "
                  f"{[first_divergence(out[(sd, b)], out[(sd, t)], k) for sd in S1]}")
        print(f"COST {w}: CPU per life B {cpu_min(b, S1):.1f} min, T {cpu_min(t, S1):.1f} min")
        if flag:
            flagged.append(w)
    print(f"SIGN BELL B: {bell_sign(E, base('BELL'), S1)}")
    print(f"SIGN BELL T: {bell_sign(E, with_part('BELL', ed), S1)}")
    dec = (f"stage 2 in {flagged} (python3 run_t3.py {ed_name} stage2 <WORLD>)" if flagged
           else "(a) every world 해 없음 -- the adoption is asked")
    print(f"DECISION {dec}")
    print("exit 0")
