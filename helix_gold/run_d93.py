"""D93 (a) -- does relation learning need a time axis? (2026-10-27; written and fixed BEFORE any judged life of this test.)

The user (10-27): "어떠한 복잡계는 처음 주어진 서로간의 연결과 구조가 그 복잡계가 작동하는데 아주 중요하게 작용해서 … 특히 최근
살펴보는 여러 관계의 인식에 대한 테스트는 이 공간과 별도로 존재하는 시간축 t를 처음부터 적용한 월드모델을 사용해서 실험 했어야 하는게
아니였을까?" and "일단 내 질문에 대답하고 추천대로 진행을 해줘." -> D93; then "응, 그렇게 진행해줘. … 결과에 따라선 앞당기는게 맞는
것일꺼야." (a conditional decision: if the results point to the time axis, the structural change D18 / D47 comes forward).
Design: D93_DESIGN.md 10-1 and 12. Done before this file: the world (D72 subject 5 in data_ascii; rel3t.py), its
regression (check_d93_world.out PASS: 12 worlds x 3 seeds unchanged; "rel" and "tick" the same world but the clock
words), the element check (check_d93_elements.out GATE PASS, seeds 0-9), the ceiling (peek_d93.out), the relation probe
rel_probe.py (records only), a 2-session smoke of GB on seed 0.
SEED 0 WAS SEEN (so the judged seeds are 1-10): the probe on seed 0's whole world with the memory and the brain at birth
-- first with a version that had three faults, fixed before this file (rel_probe.py docstring: a "timing" rule took the
first moving candidate, the right one by construction; the brain's argmax handed a tie to the first candidate; the
shuffle kept "the same tick"); the fixed version on seed 0, pooled observation items: tick 0.73, order 0.19, the best
simple baseline 0.50 (B3 -- "the opposite of the last move" -- and B0, the majority answer, near it), the brain at birth
0.13. What the look changed: the main comparison is against the best clock-free reading, not the order probe alone
(실-2: a simple baseline reached far above the order probe), and every baseline below was added.

The world (D72 subject 5): eight new things, four hidden relations at once (cause A -> B with a lag of 1-3 ticks per
life; correlation C ~ D through a hidden driver in one tick; mutual E <-> F, one bounce a tick later; sequence G -> J on a
timetable, two ticks), a 3 x 3 x 3 space; every room met hears 12 ticks, one move per moment, a tick's moves in random
order, empty ticks unheard; "@d72tick" adds the clock word (a 16-reading circle) to every moment. Items from 8 unheard
ticks: observation (ocause, ocorr, omutual; oself = spontaneous moves, the control) and intervention copies with one act
of Dami (icause, icorr, iseq); four candidates -- for a move item (right, stay, the opposite cell or a neighbour, another
neighbour), for a stay item (icorr, iseq: stay = right, three neighbours). The body answers the asked moment alone
([thing, from (+ clock word)] -> to, the item form of every D72 subject): it has no way to bring the earlier moments to
the question -- that is the current brain's relation reader (none), and M2 checks it.
Lives (seeds 1-10): GB = the learning device's base brain (finding 181: run_q26.GB) in "@d72rel"; GT0 = the same in
"@d72tick" (the body hears the clock words; nothing reads them as time). In every life, at every session's end, the
records (rel_probe.d93_keys -- they never feed the learner) answer every relation item of the rooms met in these ways:
  "brain"    the body's answer (the whole brain as the D72 keys, the candidate scoring strictly highest; a tie = wrong);
  "order"    GB + the relation probe reading time as the order of moments (lags 1-4 moments; silent -> the brain);
  "tick"     GB + the same probe reading the clock words (lags 0-3 readings, the clock's order learned from the heard
             succession; "@d72tick" only) -- D93_DESIGN 10-1's GT;
  "tickshuf" the shuffle control: "tick" with every room's clock words permuted among its moments (all timing gone);
  "B0".."B4" the simple baselines (실-2), none reading a clock: B0 the majority answer (the cell heard moves from the
             asked cell went to most often), B1 stay, B2 the last move before the asked moment copied, B3 its opposite,
             B4 the co-occurrence count (B2 or B3, as the heard consecutive moments of that mover and the asked thing did).
Readings (pre-registered; END = after the last session; "pooled obs" = the item-weighted right share over ocause, ocorr,
omutual; "the best clock-free reading" of a life = max(order, B0..B4) pooled obs; Δ = 0.10; paired per life):
  M1 (main -- the user's question) in the GT0 lives: tick - the best clock-free reading: "시간 축이 이김" when the sign test
     p < 0.005 (10:0) and the mean >= +Δ; "시간 축이 더하는 것 없음" when the 95% interval's upper end < +Δ; else "판정 안
     남". (A max over six readings per life favours the clock-free side -- the claim is the stricter for it.)
  M1s (must hold for M1 to be read as time): tickshuf - the best clock-free reading, mean < +Δ / 2 (a clock whose words
     are shuffled among the moments keeps none of the gain); else the finding says the gain is not the clock's timing.
  M1r (report): tick - order -- the same reader with the two representations of time (D93_DESIGN's GT - GE).
  M2 (the current brain): GB's brain pooled obs - max(0.25, B0..B4): "지금 뇌가 관계를 읽음" when 10:0 and >= +Δ, else
     "지금 뇌는 관계를 읽지 못함" (with the numbers; below chance -> 실-2: the answer form first).
  M3 (seeing time only, report): GT0 brain - GB brain, pooled obs.
  OSELF (the control kind, report): order / tick / tickshuf - brain on oself (no relation acts there; a gain beyond +Δ/2
     would mean the probe reads something else -- flagged in the finding).
  KINDS (report): every kind for every reading, both lives.
  SIGN (CLAUDE.md 실-8 (4), over ALL lives and items -- Q30): per reading and kind, the right share and the shares answered
     with c1, c2, c3 (move items: c1 = stay; stay items: c0 = stay = right, c1-c3 moves), chance 0.25 each; expected
     before any life: the observation-only readers answer icorr and iseq with a move (the illusion -- the ceiling's
     lesson that watching cannot separate them); the brain -- unknown (at birth it was below chance on observation).
  CURVE (report): pooled obs per session for tick, order and the best baseline (the rooms met so far).
  COST: CPU per life.
Stages (실-4): the first stage is seeds 1-10 (the seed-0 look: tick 0.73 against 0.50 -- 10 seeds, 10:0 gives p = 0.002);
if M1 reaches no verdict there, seeds 11-100 only if the decision below is still open then (Q11), with the same rules.
DECISION (fixed here):
  (a) M1 "시간 축이 이김", M1s holding, M2 "지금 뇌는 관계를 읽지 못함" -> the time axis is the missing piece of relation
      reading here and the current brain has no reader for it -> per the user's conditional decision (10-27) the
      structural change comes forward: D18 / D47 as the learning device's time axis (a world-model part that reads moments
      on a learned clock line -- the relation reader of this probe made a part, with Dami's acts tagged as her own, 실-8
      (3)); its design and scope are reported to the user before code; the (b) leave-one-out and (c) play-vs-hearing tests
      run on that brain.
  (b) M1 "시간 축이 더하는 것 없음" -> the time axis is not the missing piece at this size; the gap is the relation reader
      itself (logic, D77) -> D18 / D47 stay deferred; reported and the next step asked.
  (c) anything else (판정 안 남, M1s failing, the brain reading relations) -> reported as it is and asked.
What it assumes (실-1 (3), the world's side): 3 x 3 x 3 cells, unit moves, 12 heard + 8 test ticks per room, 23 rooms,
relations fixed within a life, one move per moment, empty ticks unheard, a 16-reading clock, the cause's lag 1-3 within
the probe's 0-3 (a fair-range assumption: to fix when the world grows -- D93_DESIGN 8); the probe's rule (the branch
maker's binomial threshold; cosine 1/2 for "the same way") and the learner's where memory as its geometry. Whether it
helps in worlds unlike the test (실-1 (4)): a diagnosis -- no part is adopted by it; the world is a D72 subject, not an
exam-form world. In-session decisions it enters (설-10): none (records only). Overlap (실-9): D18 / D47 / D77 / D12 are
not in code -- no 2 x 2. Late effects (실-1 (5)): none expected (the probe's readings depend on the world and the brain's
fallback, not on long learning).
    python3 run_d93.py [WORKERS=3]"""
import json
import os
import sys

import numpy as np

import run_long as RL
import run_w7pilot as P
from run_d72 import sign
from run_d89 import ci95

GB = "both@ascii@d72rel" + P.BASE + P.FIT["ten"] + P.EXTRA["ten"] + "+epi+useful+usepair+branch"
GT0 = GB.replace("@d72rel", "@d72tick")
SEEDS = list(range(1, 11))
DELTA = 0.10
OBS = ("ocause", "ocorr", "omutual")
KINDS = ("ocause", "ocorr", "omutual", "oself", "icause", "icorr", "iseq")
BASES = ("B0", "B1", "B2", "B3", "B4")


def pooled(e, reading, kinds=OBS):
    n = [e.get(f"d93 {k} n", 0.0) for k in kinds]
    v = [e.get(f"d93 {k} {reading}", np.nan) for k in kinds]
    good = [(a, b) for a, b in zip(v, n) if b > 0 and not np.isnan(a)]
    return float(sum(a * b for a, b in good) / sum(b for _, b in good)) if good else np.nan


def best_free(e):
    return max(pooled(e, r) for r in ("order",) + BASES)


def wavg(es, key):
    """item-weighted over lives (Q30: all lives and items)"""
    kind = key.split()[1]
    v = [(e.get(key, np.nan), e.get(f"d93 {kind} n", 0)) for e in es]
    v = [(a, b) for a, b in v if b and not np.isnan(a)]
    return sum(a * b for a, b in v) / sum(b for _, b in v) if v else np.nan


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    tasks = [(sd, c) for sd in SEEDS for c in (GB, GT0)]
    res = RL.map_lives(tasks, workers)
    if any(r is None for r in res):
        print(f"PIECE DEADLINE: {sum(r is not None for r in res)} of {len(res)} lives ready -- no table", flush=True)
        sys.exit(0)
    out = dict(zip(tasks, res))
    E = {c: [out[(sd, c)][-1] for sd in SEEDS] for c in (GB, GT0)}
    print("=== D93 (a): does relation learning need a time axis? seeds 1-10 (seed 0 seen in the premise look) ===")
    for name, c in (("GB @d72rel", GB), ("GT0 @d72tick", GT0)):
        reads = ("brain", "order") + (("tick", "tickshuf") if c == GT0 else ()) + BASES
        print(f"{name} END pooled obs: " + " | ".join(
            f"{r} {np.nanmean([pooled(e, r) for e in E[c]]):.3f}" for r in reads) +
            f" | best clock-free {np.mean([best_free(e) for e in E[c]]):.3f}")
    d1 = [pooled(e, "tick") - best_free(e) for e in E[GT0]]
    m1, p1, n1, pv1 = sign(d1)
    _, lo1, hi1 = ci95(d1)
    v1 = ("시간 축이 이김" if pv1 < 0.005 and m1 >= DELTA else "시간 축이 더하는 것 없음" if hi1 < DELTA else "판정 안 남")
    print(f"M1 tick - best clock-free (GT0 lives): {m1:+.3f} [{lo1:+.3f}, {hi1:+.3f}] ({p1}:{n1}, p = {pv1:.4f}) -> {v1}; "
          f"per life {[round(x, 3) for x in d1]}")
    ds = [pooled(e, "tickshuf") - best_free(e) for e in E[GT0]]
    ok_s = float(np.mean(ds)) < DELTA / 2
    print(f"M1s tickshuf - best clock-free: {np.mean(ds):+.3f} per life {[round(x, 3) for x in ds]} -> "
          f"{'holds' if ok_s else 'FAILS'}")
    dr = [pooled(e, "tick") - pooled(e, "order") for e in E[GT0]]
    mr, pr_, nr, pvr = sign(dr)
    print(f"M1r tick - order (report): {mr:+.3f} ({pr_}:{nr}, p = {pvr:.4f})")
    d2 = [pooled(e, "brain") - max([0.25] + [pooled(e, b) for b in BASES]) for e in E[GB]]
    m2, p2, n2, pv2 = sign(d2)
    v2 = "지금 뇌가 관계를 읽음" if pv2 < 0.005 and m2 >= DELTA else "지금 뇌는 관계를 읽지 못함"
    print(f"M2 GB brain - max(0.25, B0-B4), pooled obs: {m2:+.3f} ({p2}:{n2}, p = {pv2:.4f}) -> {v2}; GB brain per life "
          f"{[round(pooled(e, 'brain'), 3) for e in E[GB]]}")
    d3 = [pooled(a, "brain") - pooled(b, "brain") for a, b in zip(E[GT0], E[GB])]
    m3, p3, n3, pv3 = sign(d3)
    print(f"M3 GT0 brain - GB brain, pooled obs: {m3:+.3f} ({p3}:{n3}, p = {pv3:.4f}) (report)")
    osf = {r: float(np.mean([e.get(f"d93 oself {r}", np.nan) - e.get("d93 oself brain", np.nan) for e in E[GT0]]))
           for r in ("order", "tick", "tickshuf")}
    print("OSELF reading - brain (GT0 lives): " + " | ".join(f"{r} {v:+.3f}" for r, v in osf.items()) +
          (" -- a probe reading gains beyond +Δ/2 on the control kind" if max(osf.values()) > DELTA / 2 else " (within +Δ/2)"))
    for kind in KINDS:
        row = []
        for c, reads in ((GB, ("brain", "order") + BASES), (GT0, ("brain", "order", "tick", "tickshuf"))):
            row += [f"{'GB' if c == GB else 'GT0'} {r} {wavg(E[c], f'd93 {kind} {r}'):.3f}" for r in reads]
        n_ = np.mean([e.get(f"d93 {kind} n", 0) for e in E[GT0]])
        print(f"KIND {kind} (n ~{n_:.0f} per life): " + " | ".join(row))
    for kind in KINDS:
        rows = []
        for c, reads in ((GB, ("brain", "order", "B0", "B3")), (GT0, ("brain", "order", "tick", "tickshuf"))):
            for r in reads:
                rows.append(f"{'GB' if c == GB else 'GT0'} {r}: right {wavg(E[c], f'd93 {kind} {r}'):.2f} c1 "
                            f"{wavg(E[c], f'd93pick {kind} {r} c1'):.2f} c2 {wavg(E[c], f'd93pick {kind} {r} c2'):.2f} c3 "
                            f"{wavg(E[c], f'd93pick {kind} {r} c3'):.2f}")
        print(f"SIGN {kind} (chance 0.25 each; all lives, item-weighted): " + " | ".join(rows))
    cur = {}
    for r in ("order", "tick"):
        cur[r] = np.nanmean([[pooled(s, r) for s in out[(sd, GT0)]] for sd in SEEDS], axis=0)
    cur["best base"] = np.nanmean([[max(pooled(s, b) for b in BASES) for s in out[(sd, GT0)]] for sd in SEEDS], axis=0)
    print("CURVE GT0 pooled obs per session: " + " | ".join(f"{r} {[round(float(x), 2) for x in v]}" for r, v in cur.items()))
    cpu = {}
    for name, c in (("GB", GB), ("GT0", GT0)):
        v = []
        for sd in SEEDS:
            f = os.path.join(RL.CACHE + "_cpu", f"seed{sd}_{c}.json")
            if os.path.exists(f):
                v.append(json.load(open(f)).get("cpu_cum_s", [0])[-1] / 60)
        cpu[name] = np.mean(v) if v else np.nan
    print(f"COST CPU per life GB {cpu['GB']:.1f} min, GT0 {cpu['GT0']:.1f} min")
    if v1 == "시간 축이 이김" and ok_s and v2 == "지금 뇌는 관계를 읽지 못함":
        dec = "(a) the time axis is the missing piece -- bring D18 / D47 forward (the user's conditional decision 10-27)"
    elif v1 == "시간 축이 더하는 것 없음":
        dec = "(b) the time axis is not the missing piece -- the relation reader (D77) is; report and ask"
    else:
        dec = "(c) report and ask"
    print(f"DECISION {dec}")
    print("exit 0")
