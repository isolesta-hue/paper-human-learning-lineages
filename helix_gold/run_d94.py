"""D94 (a) -- does a story-time stamp t make "when" answerable? (2026-10-27; written and fixed BEFORE any judged life.)

The user (10-27): "2.물리적 상황 이외에도 언어를 다룰때 기억한 각 단어에 시간 변수 t를 삽입해 보는 것도 한번 시도해보는게 좋을까?"
-> answered (LEDGER D94): yes, first as the story time (each clause's words get its moment number) -- the place of D47 (the
user's temporary time axis, 10-13) and of stage-1 criterion 7 "when", which sits at chance (finding 152: 0.366, pass line
0.85; no part answers EONJE); as the language twin of D93 (a). Then "응, 추천대로 진행해줘."
The world "@when" (W4; data_ascii): stories of n = 2 / 3 / 4 clauses joined by GO, the asked object moves twice; "[X GA]
to(p) EONJE" (when did X go to p?) with p never said in the story; the answer = the clause's moment word (CHEOTJJAE ..
NETJJAE) among the story's n moment words. The probe (when_probe.py, records only -- it never feeds the learner): the
body's own tracker (track_state, "+track") asked where X stands after each clause; the first clause after which X stands
on p is stamped t; the table t -> moment word is the majority over the heard "when" sentences of the learner's record.
Readings per item: "brain" (the body's answer, strictly highest), "tstamp" (brain + probe; silent -> the brain), "tshuf"
(the shuffle control: every story's moment numbers permuted, the same permutation in the table and the answer).
Life (seeds 1-10; SEED 0 IS THE LOOK -- check_d94_look.out, the first sessions with the probe before this file's rules
were used): W = the learning device's base brain (finding 181) in "@when" -- run_w7pilot BASE + FIT["ten"] + EXTRA["ten"]
+ "+epi+useful+usepair+branch" (no partner world: "@askback" adds exchanges to the record and the probe asks the tracker
directly).
Readings (pre-registered; END; pooled = every "when to" item; Δ = 0.10; paired per life):
  M1 (main) tstamp - the best simple reading: max(chance, M, C, N, L) -- chance = the mean of 1/n over the items; M / C / N /
     L = run_when's baselines on the same items in the life's session order (frequency, co-occurrence, normalised
     co-occurrence, the order-aware word overlap L -- finding 152: L 0.498, the body 0.366): "t가 이김" when the sign test
     p < 0.005 (10:0) and the mean >= +Δ; "t가 더하는 것 없음" when the 95% interval's upper end < +Δ; else "판정 안 남".
  M1s (must hold for M1 to be read as time) tshuf - the best simple reading, mean < +Δ/2.
  M2 (report) brain - the best simple reading (finding 152 with the base brain).
  DIAG (report) END "d94 t found" / "t right" (the tracker's following + the stamp), "table right" (t = 1..4 to the true
     ordinal), "tstamp speaks"; by story length (two / three / four).
  SIGN (실-8 (4), all lives and items) the shares answered with c1..c3 for brain / tstamp / tshuf against 1/n.
  CURVE (report) tstamp and brain per session. COST CPU per life.
DECISION (fixed here):
  (a) M1 "t가 이김" and M1s -> the story-time stamp is the missing piece of "when" (criterion 7): with D93 (a)'s result --
      if D93 brought the time axis forward (its DECISION (a)), that part is designed to serve both the physical relations
      and the story time on one axis (the user's 10-13 addendum: "물체마다의 임시 시간축, 방의 시간축, 말 속 사건의
      시간축을 일치"); if not, the language time axis (D47) is a structure change before stage 1 (CLAUDE.md 설-4) -> asked.
  (b) M1 "t가 더하는 것 없음" -> not the stamp: "t right" low -> the "where" side (following the moves); "table right" low
      -> the label -> reported, D47 stays deferred, asked.
  (c) anything else -> reported as it is and asked.
What it assumes (실-1 (3)): story time = the clause order (W4's own definition); the tracker's state between clauses; the
table learned by majority (D47; as learn_numbers); 4 moment words; stories of 2-4 clauses; the same world as finding 152.
In-session decisions (설-10): none (records only). Whether it helps outside the test (실-1 (4)): a diagnosis, adopts
nothing. Overlap (실-9): D47 / D18 are not in code -- no 2 x 2.
    python3 run_d94.py [WORKERS=3]"""
import json
import os
import sys

import numpy as np

import run_long as RL
import run_w7pilot as P
import run_when as W
from run_d72 import sign
from run_d89 import ci95

W94 = "both@ascii@when" + P.BASE + P.FIT["ten"] + P.EXTRA["ten"] + "+epi+useful+usepair+branch"
SEEDS = list(range(1, 11))
DELTA = 0.10
KIND = "d94 when to"


def chance(e):
    n = {k: e.get(f"d94 when to {k} n", 0.0) for k in ("two", "three", "four")}
    tot = sum(n.values())
    return (n["two"] / 2 + n["three"] / 3 + n["four"] / 4) / tot if tot else np.nan


def best_simple(e, base_end):
    return max([chance(e)] + [base_end[(b, "when to")] for b in ("M", "C", "N", "L")])


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    tasks = [(sd, W94) for sd in SEEDS]
    res = RL.map_lives(tasks, workers)
    if any(r is None for r in res):
        print(f"PIECE DEADLINE: {sum(r is not None for r in res)} of {len(res)} lives ready -- no table", flush=True)
        sys.exit(0)
    out = dict(zip(SEEDS, res))
    base = {sd: W.base_job((sd, "ascii-when")) for sd in SEEDS}
    E = {sd: out[sd][-1] for sd in SEEDS}
    B = {sd: best_simple(E[sd], base[sd][-1]) for sd in SEEDS}
    print("=== D94 (a): does a story-time stamp make \"when\" answerable? seeds 1-10 (seed 0 = the look) ===")
    for r in ("brain", "tstamp", "tshuf"):
        print(f"END pooled {r}: {np.mean([E[sd][f'{KIND} {r}'] for sd in SEEDS]):.3f}  "
              f"per life {[round(E[sd][f'{KIND} {r}'], 3) for sd in SEEDS]}")
    print("simple readings END (mean over lives): chance " f"{np.mean([chance(E[sd]) for sd in SEEDS]):.3f} | " +
          " | ".join(f"{b} {np.mean([base[sd][-1][(b, 'when to')] for sd in SEEDS]):.3f}" for b in ("M", "C", "N", "L")) +
          f" | best per life {[round(B[sd], 3) for sd in SEEDS]}")
    d1 = [E[sd][f"{KIND} tstamp"] - B[sd] for sd in SEEDS]
    m1, p1, n1, pv1 = sign(d1)
    _, lo1, hi1 = ci95(d1)
    v1 = "t가 이김" if pv1 < 0.005 and m1 >= DELTA else "t가 더하는 것 없음" if hi1 < DELTA else "판정 안 남"
    print(f"M1 tstamp - best simple: {m1:+.3f} [{lo1:+.3f}, {hi1:+.3f}] ({p1}:{n1}, p = {pv1:.4f}) -> {v1}")
    ds = [E[sd][f"{KIND} tshuf"] - B[sd] for sd in SEEDS]
    ok_s = float(np.mean(ds)) < DELTA / 2
    print(f"M1s tshuf - best simple: {np.mean(ds):+.3f} per life {[round(x, 3) for x in ds]} -> {'holds' if ok_s else 'FAILS'}")
    d2 = [E[sd][f"{KIND} brain"] - B[sd] for sd in SEEDS]
    m2, p2, n2, pv2 = sign(d2)
    print(f"M2 brain - best simple (report): {m2:+.3f} ({p2}:{n2}, p = {pv2:.4f})")
    print("DIAG END: " + " | ".join(f"{k} {np.mean([E[sd].get(f'd94 {k}', np.nan) for sd in SEEDS]):.3f}"
                                  for k in ("t found", "t right", "table right", "when to tstamp speaks")))
    for kw in ("two", "three", "four"):
        print(f"BY N {kw}: " + " | ".join(f"{r} {np.mean([E[sd].get(f'd94 when to {kw} {r}', np.nan) for sd in SEEDS]):.3f}"
                                         for r in ("brain", "tstamp", "tshuf")))
    for r in ("brain", "tstamp", "tshuf"):
        n_ = [E[sd].get(f"{KIND} n", 0) for sd in SEEDS]
        w_ = lambda k: sum(E[sd].get(k, 0) * n for sd, n in zip(SEEDS, n_)) / sum(n_)
        print(f"SIGN {r} (all lives, item-weighted): right {w_(f'{KIND} {r}'):.2f} c1 {w_(f'd94pick when to {r} c1'):.2f} "
              f"c2 {w_(f'd94pick when to {r} c2'):.2f} c3 {w_(f'd94pick when to {r} c3'):.2f} (chance 1/n)")
    for r in ("brain", "tstamp"):
        cur = np.nanmean([[s.get(f"{KIND} {r}", np.nan) for s in out[sd]] for sd in SEEDS], axis=0)
        print(f"CURVE {r}: {[round(float(x), 2) for x in cur]}")
    cpu = [json.load(open(f))["cpu_cum_s"][-1] / 60 for sd in SEEDS
           for f in [os.path.join(RL.CACHE + "_cpu", f"seed{sd}_{W94}.json")] if os.path.exists(f)]
    print(f"COST CPU per life {np.mean(cpu) if cpu else float('nan'):.1f} min")
    if v1 == "t가 이김" and ok_s:
        dec = "(a) the story-time stamp is the missing piece of \"when\" -- one time axis with D93 if it came forward, else ask"
    elif v1 == "t가 더하는 것 없음":
        dec = "(b) not the stamp -- report the where side / the label and ask"
    else:
        dec = "(c) report and ask"
    print(f"DECISION {dec}")
    print("exit 0")
