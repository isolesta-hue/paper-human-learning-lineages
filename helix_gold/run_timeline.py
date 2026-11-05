"""Time-axis part T1 (2026-10-27; written and fixed BEFORE any judged life): does the time axis, made a part that must earn
its say through the gate, read the relations finding 182's probe read?

The user's conditional decision (10-27): "결과에 따라선 앞당기는게 맞는 것일꺼야." -> finding 182 "시간 축이 이김" -> decision (a):
the time axis before stage 1, scope D93_DESIGN.md 14 (reported to the user before code). The part "+timeline" (worldmodel:
tl_learn / tl_answer / timeline_items -- the probe's reader made a part, its two limits fixed: the kind of smallest tail,
the wall). The world "@d72stick" / "@d72srel" (data_ascii, check_timeline_world.out PASS): the relation world of finding 182
plus every relation item asked again as a STORY (its recent moments joined by GO, then the asked moment) -- a part sees
only its question and its record. Regression check_timeline_reg.out. SEED 0 WAS SEEN: the part's learning on seed 0's
whole world at birth (every rule of finding 182 at its true lag, story items ocause / omutual / icause 1.00, ocorr 0.92) and
an 8-session smoke (the gate let it speak from session 4, net +29 at session 8) -- judged seeds 1-10.
Lives (seeds 1-10): GBS = the base brain (finding 181) in "@d72stick"; GTS = GBS + "+timeline". Report (seeds 1-3): GBR /
GTR = the same in "@d72srel" (no clock: the part reads moment order).
Readings (pre-registered; END; "pooled story obs" = the item-weighted right share of the whole brain over "d72 relq ocause /
ocorr / omutual"; Δ = 0.10):
  T1 (main) GTS - GBS, pooled story obs, paired per life: "부품이 읽음" when the sign test p < 0.005 (10:0) and the mean >= +Δ;
     "부품이 더하는 것 없음" when the 95% interval's upper end < +Δ; else "판정 안 남".
  T1c (the gate let it speak) END "use timeline says in" > 0 in every GTS life; the session it first speaks (report).
  T1p (against the probe, report) GTS's pooled story obs beside the probe's tick reading on the same lives' one-moment items
     ("d93 <kind> tick", records) -- the part should not fall below the probe.
  T1k (report) every kind of story item (observation and intervention) for GBS / GTS; the intervention corr / seq items stay
     the observation-only illusion (expected 0 -- acts are D93 (c)'s).
  HARM every numeric END key both carry except "d72 relq", "d93", "tl ", "use ": decided worse in GTS (run_d69.decided:
     p < 0.005 and |mean| >= 0.02) -> listed (the part's side effects).
  SIGN (실-8 (4), all lives and items) the shares on c1..c3 per story kind, GBS and GTS.
  NOCLOCK (report, seeds 1-3) GTR - GBR pooled story obs.
DECISION (fixed here): T1 "부품이 읽음", T1c, no HARM key -> the part reads relations through the gate: next T2 ("@when",
  stage-1 criterion 7 -- the part's label table, D94's twin), T3 (no harm in the bell / @sp / @ten worlds), then the brain
  with the part for D93 (b)'s relation world and (c) play vs hearing. T1 "부품이 더하는 것 없음" or T1c failing -> the gate's
  questions are the missing piece (as finding 181) -> reported and the next fix designed. A HARM key -> reported, asked.
What it assumes (실-1 (3)): the relation world of finding 182 (3 x 3 x 3, four relations, 23 rooms, 16 clock words); the
story's window (the item's prefix: 4 ticks); the gate's record questions take the 8 moments before (assumption: 8 moments
~ 4 ticks at ~2 moves per tick -- to fix with the world); the part's recipe (HUMAN_SHARE: binomial threshold, cosine 1/2,
lags 0-3 / 1-4, the wall read as "a move never leaves the record's cells", continuity for things). In-session decisions
(설-10): the part speaks only at answer time (measurement and the gate's grading); practice stays with the body alone.
Whether it helps outside the test (실-1 (4)): T3 next. Overlap (실-9): finding 179's branch (lag 0 / 1 of the same thing)
-- both are in GTS; the branch answers only verbless questions with an "at" or one "from", the part only GO stories.
    python3 run_timeline.py [WORKERS=3]"""
import json
import os
import sys

import numpy as np

import run_d69 as D69
import run_long as RL
import run_d93 as D93
from run_d72 import sign
from run_d89 import ci95

GBS = D93.GT0.replace("@d72tick", "@d72stick")
GTS = GBS + "+timeline"
GBR, GTR = GBS.replace("@d72stick", "@d72srel"), GTS.replace("@d72stick", "@d72srel")
SEEDS, REPORT = list(range(1, 11)), [1, 2, 3]
DELTA = 0.10
OBS = ("ocause", "ocorr", "omutual")
KINDS = ("ocause", "ocorr", "omutual", "oself", "icause", "icorr", "iseq")


def pooled(e, kinds=OBS):
    v = [(e.get(f"d72 relq {k}", np.nan), e.get(f"d93 {k} n", 0)) for k in kinds]
    v = [(a, n) for a, n in v if n and not np.isnan(a)]
    return float(sum(a * n for a, n in v) / sum(n for _, n in v)) if v else np.nan


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    tasks = [(sd, c) for sd in SEEDS for c in (GBS, GTS)] + [(sd, c) for sd in REPORT for c in (GBR, GTR)]
    res = RL.map_lives(tasks, workers)
    if any(r is None for r in res):
        print(f"PIECE DEADLINE: {sum(r is not None for r in res)} of {len(res)} lives ready -- no table", flush=True)
        sys.exit(0)
    out = dict(zip(tasks, res))
    E = {c: {sd: out[(sd, c)][-1] for sd in (REPORT if c in (GBR, GTR) else SEEDS)} for c in (GBS, GTS, GBR, GTR)}
    print("=== Time-axis part T1: the part through the gate, @d72stick, seeds 1-10 (seed 0 seen) ===")
    for name, c in (("GBS", GBS), ("GTS", GTS)):
        print(f"{name} END pooled story obs: {np.mean([pooled(E[c][sd]) for sd in SEEDS]):.3f} per life "
              f"{[round(pooled(E[c][sd]), 3) for sd in SEEDS]}")
    d1 = [pooled(E[GTS][sd]) - pooled(E[GBS][sd]) for sd in SEEDS]
    m1, p1, n1, pv1 = sign(d1)
    _, lo1, hi1 = ci95(d1)
    v1 = "부품이 읽음" if pv1 < 0.005 and m1 >= DELTA else "부품이 더하는 것 없음" if hi1 < DELTA else "판정 안 남"
    print(f"T1 GTS - GBS: {m1:+.3f} [{lo1:+.3f}, {hi1:+.3f}] ({p1}:{n1}, p = {pv1:.4f}) -> {v1}")
    says = [E[GTS][sd].get("use timeline says in", 0) for sd in SEEDS]
    first = []
    for sd in SEEDS:
        first.append(next((i + 1 for i, s in enumerate(out[(sd, GTS)]) if s.get("use timeline says in", 0) > 0), None))
    ok_c = all(x > 0 for x in says)
    print(f"T1c the gate lets it speak at END: {says} -> {'every life' if ok_c else 'NOT every life'}; first session {first}")
    pr = [np.average([E[GTS][sd].get(f"d93 {k} tick", np.nan) for k in OBS],
                     weights=[E[GTS][sd].get(f"d93 {k} n", 0) for k in OBS]) for sd in SEEDS]
    print(f"T1p the probe's tick reading on the one-moment items (same lives): {np.mean(pr):.3f} vs the part {np.mean([pooled(E[GTS][sd]) for sd in SEEDS]):.3f}")
    for k in KINDS:
        print(f"T1k {k}: GBS {np.mean([E[GBS][sd].get(f'd72 relq {k}', np.nan) for sd in SEEDS]):.3f} | "
              f"GTS {np.mean([E[GTS][sd].get(f'd72 relq {k}', np.nan) for sd in SEEDS]):.3f}")
    keys = sorted(k for k in E[GBS][SEEDS[0]] if isinstance(E[GBS][SEEDS[0]][k], D69.NUM) and
                  not k.startswith(("d72 relq", "d93", "tl ", "use ")) and all(k in E[GTS][sd] for sd in SEEDS))
    harm = []
    for k in keys:
        dec, m, p = D69.decided([E[GTS][sd][k] - E[GBS][sd].get(k, np.nan) for sd in SEEDS])
        if dec < 0:
            harm.append((k, round(m, 3)))
    print(f"HARM keys decided worse in GTS: {harm if harm else 'none'} (of {len(keys)})")
    for k in KINDS:
        row = []
        for name, c in (("GBS", GBS), ("GTS", GTS)):
            n_ = [E[c][sd].get(f"d93 {k} n", 0) for sd in SEEDS]
            wv = lambda key: sum(E[c][sd].get(key, 0) * n for sd, n in zip(SEEDS, n_)) / max(sum(n_), 1)
            row.append(f"{name} right {wv(f'd72 relq {k}'):.2f} c1 {wv(f'd72pick relq {k} c1'):.2f} c2 {wv(f'd72pick relq {k} c2'):.2f} "
                       f"c3 {wv(f'd72pick relq {k} c3'):.2f}")
        print(f"SIGN {k}: " + " | ".join(row))
    dn = [pooled(E[GTR][sd]) - pooled(E[GBR][sd]) for sd in REPORT]
    print(f"NOCLOCK GTR - GBR (seeds 1-3): {[round(x, 3) for x in dn]} mean {np.mean(dn):+.3f}")
    cpu = {}
    for name, c in (("GBS", GBS), ("GTS", GTS)):
        v = [json.load(open(f))["cpu_cum_s"][-1] / 60 for sd in SEEDS
             for f in [os.path.join(RL.CACHE + "_cpu", f"seed{sd}_{c}.json")] if os.path.exists(f)]
        cpu[name] = np.mean(v) if v else np.nan
    print(f"COST CPU per life GBS {cpu['GBS']:.1f} min, GTS {cpu['GTS']:.1f} min")
    dec = ("(a) the part reads relations through the gate -> T2, T3" if v1 == "부품이 읽음" and ok_c and not harm else
           "(b) the gate's questions are the missing piece -- report" if v1 == "부품이 더하는 것 없음" or not ok_c else
           "(c) report and ask")
    print(f"DECISION {dec}")
    print("exit 0")
