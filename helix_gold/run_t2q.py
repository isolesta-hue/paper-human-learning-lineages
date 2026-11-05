"""Q33 check (2026-10-28; written and fixed BEFORE its lives): the time-axis part kept out of the learner's own choices.

The user (10-28), after finding 185 (T2: every main reading passed; one HARM key, `fmt candidate` -0.025, through the base
brain's method layer judging its branches with the world model -- finding 179's known gap -> decision (d), ledger Q33):
"둘다 너의 추천대로 진행해줘." -> T2 read as (a); the small fix of the recommendation: "+tlquiet" keeps the time-axis part
out of the learner's own choices (설-10 (1): the method layer's judging, the setter, the forgetting check, format practice).
Code (worldmodel / run_long): wm.tl_hush is on from birth and through each session and off when the session is measured
(the same place "+wmmeasure" switches the whole world model); while it is on, a call through wm.term() has the part quiet
(with the gate: taken out of the speaking set of each row; without: added to the quiet parts). The gate's grading reads its
views directly, so the gate still sees the part and decides where it speaks when measured. A record: "use timeline hushed
rows" (how many of the learner's own rows the part would have answered).
Flag check (실-6, before this commit): "+tlquiet" against the 160 flag / world literals and the 161 `"x" in cond` strings
of every .py file, substring both ways: none.

Lives: WQ = run_t2.WT + "+tlquiet" (the chosen T2 edition with the silence), seeds 5, 8, 6 -- the three T2 lives where the
HARM key fell most (-0.083, -0.073, -0.042); every WT life left W94 at session 2 or 3 (first divergence, 실-8 (4)), so each
is a sensitive test of the path. The comparisons are caches: W94 = finding 183's lives (T2's NW showed the code now gives
W94 on every key), WT = finding 185's.
Readings (pre-registered; no Δ -- equality is the test):
  Q1 (main) every key of every session both WQ and W94 carry, except the part's own measured families (run_t2.OWN prefixes
     "d94", "d93", "tl ", "use ", "d72 relq", "d72pick"; the whole-brain W4 keys "when ..." without "body"), repr-equal
     in all three lives -> "통로가 닫힘"; else the keys that differ and the first session they differ in, per life.
  Q2 "when to" END = 1.000 in all three lives and "use timeline says in" > 0 -> "부품은 답할 때 그대로".
  Q3 (report) "use timeline hushed rows" at END (> 0: the silence acted); `fmt candidate` WQ / W94 / WT per life.
DECISION (fixed here):
  (a) Q1 "통로가 닫힘" and Q2 -> the edition for every later test is WT + "+tlquiet" (finding 185's HARM key closed); next
      as the user decides on D95 (the general reader) and T3; adoption asked later (결-2).
  (b) Q1 keys differ -> another path: the first differing session's records (dash, switches) are read (diagnosis, records
      only) -> report and ask.
  (c) Q2 fails -> the silence reached the answer or the gate (a bug) -> fix, a new regression, these lives again -> report.
What it assumes (실-1 (3)): the "@when" world (finding 183); the session boundary = the learner's own choices vs a
measurement (the E14 probe: inside a session every world-model call is one of the learner's own choices; after the
measurement only records are made); the human share as T2's.
In-session decisions (설-10): this is the 설-10 (1) fix for this part (the whole world model's silence in practice -- E14's
open question -- stays separate). Outside the test (실-1 (4)): the principle is the world's-shape-free 설-10; the relation
world (GT2: no HARM key) is not run again here -- the edition's later tests carry it.
Late effect (실-1 (5)): a regression-type question (no harm is the claim) -- all sessions of three full lives.
Regression (실-3): check_t2q_reg.py runs beside these lives (lives without the flag unchanged); these lives are read only
after it passes, and thrown away if it fails.
Cost: 3 lives x ~60 min CPU.
    python3 run_t2q.py [WORKERS=3]"""
import sys

import numpy as np

import run_d94 as D94
import run_long as RL
import run_t2 as T2

WQ = T2.WT + "+tlquiet"
SEEDS = [5, 8, 6]


def own(k):
    return k.startswith(T2.OWN) or (k.startswith("when ") and "body" not in k) or k in ("when to", "when echo")


def differ(a, b):
    """(keys that differ in any session, first session that differs) over the sessions both lives have"""
    keys, first = set(), None
    for i, (x, y) in enumerate(zip(a, b)):
        d = [k for k in x if k in y and not own(k) and repr(x[k]) != repr(y[k])]
        if d and first is None:
            first = i + 1
        keys |= set(d)
    return sorted(keys), first


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    tasks = [(sd, WQ) for sd in SEEDS] + [(sd, c) for sd in SEEDS for c in (D94.W94, T2.WT)]
    res = RL.map_lives(tasks, workers)
    if any(r is None for r in res):
        print(f"PIECE DEADLINE: {sum(r is not None for r in res)} of {len(res)} lives ready -- no table", flush=True)
        sys.exit(0)
    out = dict(zip(tasks, res))
    print("=== Q33: the time-axis part kept out of the learner's own choices (+tlquiet), seeds 5, 8, 6 ===")
    closed = True
    for sd in SEEDS:
        q, w = out[(sd, WQ)], out[(sd, D94.W94)]
        keys, first = differ(q, w)
        n = len([k for k in q[-1] if k in w[-1] and not own(k)])
        closed &= not keys and len(q) == len(w)
        print(f"Q1 seed {sd}: {len(q)} / {len(w)} sessions; keys differing from W94 (of {n} at END): "
              f"{'none' if not keys else str(len(keys)) + ' ' + str(keys[:10])}; first session differing {first}")
    print(f"Q1 -> {'통로가 닫힘' if closed else 'keys differ (another path)'}")
    wt = [out[(sd, WQ)][-1].get("when to", np.nan) for sd in SEEDS]
    says = [out[(sd, WQ)][-1].get("use timeline says in", 0) for sd in SEEDS]
    ok2 = all(x == 1.0 for x in wt) and all(s > 0 for s in says)
    print(f"Q2 when to END {wt} (WT {[out[(sd, T2.WT)][-1]['when to'] for sd in SEEDS]}); says in {says} -> "
          f"{'부품은 답할 때 그대로' if ok2 else 'FAILS'}")
    print(f"Q3 use timeline hushed rows END {[out[(sd, WQ)][-1].get('use timeline hushed rows', np.nan) for sd in SEEDS]}")
    for sd in SEEDS:
        print(f"Q3 fmt candidate seed {sd}: WQ {out[(sd, WQ)][-1]['fmt candidate']:.3f} | W94 "
              f"{out[(sd, D94.W94)][-1]['fmt candidate']:.3f} | WT {out[(sd, T2.WT)][-1]['fmt candidate']:.3f}")
    dec = ("(a) the edition is WT + +tlquiet; HARM path closed" if closed and ok2 else
           "(c) the silence reached the answer or the gate -- fix" if not ok2 else "(b) another path -- diagnose, report and ask")
    print(f"DECISION {dec}")
    print("exit 0")
