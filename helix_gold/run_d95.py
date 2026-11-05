"""D95 (2026-10-28; written and fixed BEFORE any judged life): ONE general reader for the time-axis part -- its third edition.

The user (10-28): "…다미의 로직이 이걸 사용하는 법을 아직 잘 몰라서 범용으로 사용하지 못하고 각 사례별로 하나씩 살펴보며 시간
변수를 잘 사용할수 있는 로직을 하나씩 만드는 중이라고 알아들었는데 맞아? … 문자를 마치 변수가 가득한 다항식 공식처럼 생각하고서
좌표에 그레프로서 나타내고 다루어 보는 거야. 안돼려나?" and "그렇구나. 좋아 그럼 너가 분석하고 제안한 방식대로 진행해 보자."
(ledger D95, D95_DESIGN.md). "+tlgen" (worldmodel tlg_*): the story's graph (each mover's cell after each clause -- a literal
"to" word or the tracker's state; the clause's clock word), the question as one clause with one variable empty (every known
word explained -- a thing acting there or standing on a known "to" cell, a "to" word said or stood on, any other word said;
the tightest fit; first or last), and WHICH variable (t, clock, place, thing) a question word asks, first or last, said as it
is ("copy") or through a value -> word table, all learned from the record's heard questions (leave-one-out; bound when the
best candidate beats always saying the most common answer at binomial tail < 0.01 / the candidates). It replaces T2's two
hand-made "when" readings (tl_when_t); T1's story questions (no question word -- the next moment) stay with the rules.
실-1 (6) (CLAUDE.md 설-4, 10-28 Q34): innate structure = the graph, the empty-variable question, the binding device; learned
content = the bindings and tables; timing = a binding forms as heard questions accumulate (within a life).
New world "@d72swhen" (data_ascii d72 = "swhen"): the relation story world ("@d72stick": its rooms, moments and items
unchanged -- check_d95_reg.py) plus "when" -- stories of 6 consecutive moments over >= 4 ticks, each moment [thing, from,
to, clock word] in a drawn order, joined by GO; "[x] to(q) EONJE" / "EONJE + a moment without its clock word", answered by
that moment's CLOCK WORD; heard 3 per form per room, tests 4 per form per room among four of the story's clock words.
Flag / name check (실-6): "+tlgen" none; "@d72swhen" contains "@d72" -- intended (the D72 keys measure its items).
SEED 0 WAS SEEN (look_d95.py -> look_d95.out, the first 4 sessions in both worlds): the bindings formed in session 1 --
"@when" EODI -> place / first / copy (12/12; first and last tie on these stories, the sorted order keeps "first"), EONJE ->
t / first / table (23/24), "when to" and "when echo" 1.000 from session 1; "@d72swhen" EONJE -> clock / first / copy (11/12
-> 30/30 by session 4), "d72 when" to / echo 0.38 / 0.63 -> 0.85 / 0.95 by session 4 (the time axis's things and clock words
still settling: 13 -> 9 things of 8, 10 -> 15 clock words of 16 -- a moment whose words hold two "things" has no mover);
no hole found -- nothing changed after the look. Judged seeds 1-10.
Lives (seeds 1-10):
  WQ  = run_t2q.WQ (T2's edition + "+tlquiet", finding 186; seeds 5, 8, 6 cached) -- the hand-made reading, "@when"
  WG  = run_d94.W94 + "+timeline+tlpred+tlquiet+tlgen" -- the general reader, "@when"
  GQW = the "@d72swhen" base brain + "+timeline+tlwhen+tlpred+tlquiet" -- the hand-made reading, the new world
  GGW = the "@d72swhen" base brain + "+timeline+tlpred+tlquiet+tlgen" -- the general reader, the new world
  GGS = run_timeline.GBS + "+timeline+tlpred+tlquiet+tlgen" -- the final edition in the relation story world
  GQS = run_timeline.GBS + "+timeline+tlwhen+tlpred+tlquiet" (seeds 1-3, short) -- the hand-made edition there
Readings (pre-registered; END; paired per life):
  G1 (main, "@when", non-inferiority) WG - WQ on "when to" and on "when echo": "일반 읽기가 손으로 짠 읽기만큼" when BOTH 95%
     intervals' lower ends > -0.02; "일반 읽기가 낮음" when either upper end < 0; else "판정 안 남". Binding record ("tl gen
     bind"): EONJE -> t / first / table expected in every WG life (reported).
  G2 (main, the new world, generality) GGW - GQW on "d72 when" (the mean of "d72 when to" and "d72 when echo"): "새 코드 없이
     답함" when the sign test p < 0.005 (10:0) and the mean >= Δ = 0.10; "더하는 것 없음" when the 95% upper end < Δ; else
     "판정 안 남". Binding record: EONJE -> clock / copy expected in every GGW life. The hand-made reading cannot parse these
     questions (no particle; the echo's words in another order) -- GQW is the brain without a reader there.
     Baselines (실-2, from the world's items, no learner): (가) the candidate most often the heard answer; (나) the clock word
     of the story's moments holding every known word (literal) -- EXPECTED TO SOLVE THESE ITEMS (the moments are literal):
     G2 claims only that the general reader answers with no new code where the hand-made reading cannot; it does not say
     the reader is needed here (실-2). (다) the shuffle: "tl gen shuf bound" (the binding test on permuted heard answers, a
     record) must stay 0 in every GGW life.
  G3 (the relation story world) GGS - GBS (finding 184's cached base) on the pooled story observation items: "되풀이" when p
     < 0.005 and mean >= Δ (T1 / T2 replicated with the final edition); N3 (report) GQS - GGS on every key both carry but the
     part's own records: equal (the general reader reads no question there -- the story questions hold no question word).
  HARM every numeric END key both carry, filtered as run_t2.harm_keys, decided worse (run_d69.decided: p < 0.005 and |mean|
     >= 0.02) in WG (vs WQ), GGW (vs GQW) or GGS (vs GBS) -> listed.
  SIGN (실-8 (4), every life and item) WG "when to": the shares on c1..c3 (d94pick); GGW "d72 when": the "d72pick" shares;
     a general-reader error is split at its first divergence (the clause where its graph first leaves the tracker's truth --
     records, if any errors).
  COST CPU per life; the binding's first session (the curve).
DECISION (fixed here):
  (a) G1 "만큼", G2 "새 코드 없이 답함" with EONJE -> clock in >= 9 of 10 GGW lives, G3 "되풀이", no HARM key -> the general
      reader replaces the hand-made "when" reading (T2's tl_when_t goes to sleep -- 설-5); the edition = "+timeline+tlpred+
      tlquiet+tlgen"; then adoption into the base brain is asked (결-2), before the sealed exam v2 (Q34's order).
  (b) G1 "낮음" -> the hand-made reading stays (written in HUMAN_SHARE) -> report the binding / the graph and ask.
  (c) G2 not "새 코드 없이 답함" or the binding not EONJE -> clock -> the generality claim fails -> report and ask.
  (d) a HARM key, G3 not replicated, or anything else -> report and ask.
What it assumes (실-1 (3)): the question words given by the world (EODI, EONJE); the word kinds and particles; the tracker;
a story = clauses joined by GO; the four variables, first / last, copy / table; the tightest fit; the binding threshold;
"@when" (finding 152 / 183) and the new world as above; the human share at adoption (HUMAN_SHARE 1-1).
In-session decisions (설-10 / 실-1 (4)): the reader is the time-axis part's -- quiet in the learner's own choices ("+tlquiet",
finding 186), speaking when measured and in the gate's grading. Outside the test: "@d72swhen" is a world the exam does not
have (another shape and another variable).
Overlap (실-9): the general reader and T2's hand-made reading answer the same key -- compared head to head, never both on.
Late effect (실-1 (5)): a binding needs heard questions -- the END reading judges; the curve is reported.
Cost: WG 10 + WQ 7 (~60 min each), GQW 10 + GGW 10 + GGS 10 + GQS 3 (~25-30 min each) ~ 32 CPU-hours.
    python3 run_d95.py [WORKERS=3]"""
import json
import os
import sys

import numpy as np

import run_d69 as D69
import run_d94 as D94
import run_long as RL
import run_t2 as T2
import run_t2q as T2Q
import run_timeline as T1
from run_d72 import sign
from run_d89 import ci95

GEN = "+timeline+tlpred+tlquiet+tlgen"
HAND = "+timeline+tlwhen+tlpred+tlquiet"
WQ = T2Q.WQ
WG = D94.W94 + GEN
GBSW = T1.GBS.replace("@d72stick", "@d72swhen")
GQW, GGW = GBSW + HAND, GBSW + GEN
GGS, GQS = T1.GBS + GEN, T1.GBS + HAND
SEEDS, SHORT = list(range(1, 11)), [1, 2, 3]
DELTA = 0.10
OWN = T2.OWN + ("d72 when", "tl gen")


def judge_ni(d):
    m, lo, hi = ci95(d)
    return m, lo, hi, ("만큼" if lo > -0.02 else "낮음" if hi < 0 else "판정 안 남")


def when2(e):
    return np.nanmean([e.get("d72 when to", np.nan), e.get("d72 when echo", np.nan)])


def baselines(seed):
    """(가) the most common heard answer among each item's candidates; (나) the clock word of the story's moments holding every
    known word -- over every test "when" item of the world (no learner)"""
    import data_ascii
    w = data_ascii.build(seed, d72="swhen")
    heard = [s_[-1] for c in w.categories[1:] for k_, s_, _ in c.get("heard", []) if k_ == "d72-heard-when"]
    freq = {a: heard.count(a) for a in set(heard)}
    ticks = set(w.rel_ticks)
    got = {"M": [], "L": []}
    for c in w.categories[1:]:
        for k_, s_, cand in c.get("d72", []):
            if not k_.startswith("d72 when"):
                continue
            moms, cur = [], []
            for x in s_:
                if x == w.go:
                    moms.append(cur)
                    cur = []
                else:
                    cur.append(x)
            known = [x for x in cur if x != w.when_q]
            got["M"].append(max(cand, key=lambda a: (freq.get(a, 0), -a)) == cand[0])
            hit = [m for m in moms if all(x in m for x in known)]
            ck = [x for x in hit[0] if x in ticks] if hit else []
            got["L"].append(bool(ck) and ck[0] == cand[0])
    return {k: float(np.mean(v)) for k, v in got.items()}


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    tasks = ([(sd, c) for sd in SEEDS for c in (WG, GGW, GQW, GGS, WQ)] + [(sd, GQS) for sd in SHORT] +
             [(sd, c) for sd in SEEDS for c in (T1.GBS,)])
    res = RL.map_lives(tasks, workers)
    if any(r is None for r in res):
        print(f"PIECE DEADLINE: {sum(r is not None for r in res)} of {len(res)} lives ready -- no table", flush=True)
        sys.exit(0)
    out = dict(zip(tasks, res))
    E = {c: {sd: out[(sd, c)][-1] for sd in (SHORT if c == GQS else SEEDS)} for c in (WG, WQ, GGW, GQW, GGS, GQS, T1.GBS)}
    print("=== D95: one general reader (+tlgen) against the hand-made reading; the new world @d72swhen ===")
    g1 = {}
    for key in ("when to", "when echo"):
        d = [E[WG][sd][key] - E[WQ][sd][key] for sd in SEEDS]
        m, lo, hi, v = judge_ni(d)
        g1[key] = v
        print(f"G1 {key}: WG {np.mean([E[WG][sd][key] for sd in SEEDS]):.3f} | WQ {np.mean([E[WQ][sd][key] for sd in SEEDS]):.3f}"
              f" | WG - WQ {m:+.3f} [{lo:+.3f}, {hi:+.3f}] -> {v}")
    v1 = "일반 읽기가 손으로 짠 읽기만큼" if all(v == "만큼" for v in g1.values()) else \
        "일반 읽기가 낮음" if any(v == "낮음" for v in g1.values()) else "판정 안 남"
    print(f"G1 -> {v1}")
    for name, c in (("WG", WG), ("GGW", GGW), ("GGS", GGS)):
        print(f"BIND {name}: " + " | ".join(f"{sd}: {E[c][sd].get('tl gen bind')}" for sd in SEEDS))
        print(f"SHUF {name}: tl gen shuf bound {[E[c][sd].get('tl gen shuf bound') for sd in SEEDS]}")
    d2 = [when2(E[GGW][sd]) - when2(E[GQW][sd]) for sd in SEEDS]
    m2, p2, n2, pv2 = sign(d2)
    _, lo2, hi2 = ci95(d2)
    v2 = "새 코드 없이 답함" if pv2 < 0.005 and m2 >= DELTA else "더하는 것 없음" if hi2 < DELTA else "판정 안 남"
    clock_lives = sum(any(b.startswith("eonje:clock/") and b.split()[0].endswith("/copy") for b in (E[GGW][sd].get("tl gen bind") or []))
                      for sd in SEEDS)
    print(f"G2 d72 when: GGW {np.mean([when2(E[GGW][sd]) for sd in SEEDS]):.3f} | GQW {np.mean([when2(E[GQW][sd]) for sd in SEEDS]):.3f}"
          f" | GGW - GQW {m2:+.3f} [{lo2:+.3f}, {hi2:+.3f}] ({p2}:{n2}, p = {pv2:.4f}) -> {v2}; EONJE -> clock / copy in "
          f"{clock_lives} of 10 lives; shuffle bound in {sum((E[GGW][sd].get('tl gen shuf bound') or 0) > 0 for sd in SEEDS)}")
    for k in ("d72 when to", "d72 when echo"):
        print(f"G2 {k}: GGW {np.mean([E[GGW][sd].get(k, np.nan) for sd in SEEDS]):.3f} | GQW "
              f"{np.mean([E[GQW][sd].get(k, np.nan) for sd in SEEDS]):.3f}")
    bl = [baselines(sd) for sd in SEEDS]
    print(f"G2 baselines (from the items): (가) most common heard answer {np.mean([b['M'] for b in bl]):.3f}; "
          f"(나) the clock word of the moments holding every known word {np.mean([b['L'] for b in bl]):.3f} (chance 0.25)")
    d3 = [T1.pooled(E[GGS][sd]) - T1.pooled(E[T1.GBS][sd]) for sd in SEEDS]
    m3, p3, n3, pv3 = sign(d3)
    _, lo3, hi3 = ci95(d3)
    v3 = "되풀이" if pv3 < 0.005 and m3 >= DELTA else "되풀이 안 됨"
    print(f"G3 GGS - GBS pooled story obs: {m3:+.3f} [{lo3:+.3f}, {hi3:+.3f}] ({p3}:{n3}, p = {pv3:.4f}) -> {v3}")
    keys_n3 = [k for k in E[GGS][SHORT[0]] if k in E[GQS][SHORT[0]] and not k.startswith(("tl ", "use timeline"))]
    diff_n3 = sorted({k for sd in SHORT for k in keys_n3 if repr(E[GQS][sd][k]) != repr(E[GGS][sd][k])})
    print(f"N3 GQS - GGS (seeds 1-3) keys differing: {diff_n3[:8] if diff_n3 else 'none'} (of {len(keys_n3)})")
    harm = []
    for name, c, base in (("WG", WG, WQ), ("GGW", GGW, GQW), ("GGS", GGS, T1.GBS)):
        for k in T2.harm_keys(E[base][SEEDS[0]], E[c][SEEDS[0]]):
            if k.startswith(OWN):
                continue
            dec, m, p = D69.decided([E[c][sd].get(k, np.nan) - E[base][sd].get(k, np.nan) for sd in SEEDS])
            if dec < 0:
                harm.append((name, k, round(m, 3)))
    print(f"HARM keys decided worse: {harm if harm else 'none'}")
    n_ = [E[WG][sd].get("d94 when to n", 0) for sd in SEEDS]
    wv = lambda c, key: sum(E[c][sd].get(key, 0) * n for sd, n in zip(SEEDS, n_)) / max(sum(n_), 1)
    for name, c in (("WQ", WQ), ("WG", WG)):
        print(f"SIGN when to {name}: right {wv(c, 'd94 when to brain'):.2f} c1 {wv(c, 'd94pick when to brain c1'):.2f} "
              f"c2 {wv(c, 'd94pick when to brain c2'):.2f} c3 {wv(c, 'd94pick when to brain c3'):.2f}")
    for k in ("to", "echo"):
        print(f"SIGN GGW d72 when {k}: " + " ".join(
            f"c{q} {np.mean([E[GGW][sd].get(f'd72pick when {k} c{q}', np.nan) for sd in SEEDS]):.2f}" for q in (1, 2, 3)))
    first = [next((i + 1 for i, s in enumerate(out[(sd, GGW)]) if s.get("tl gen bound", 0) > 0), None) for sd in SEEDS]
    firstw = [next((i + 1 for i, s in enumerate(out[(sd, WG)]) if s.get("tl gen bound", 0) > 0), None) for sd in SEEDS]
    print(f"CURVE first session with a binding: WG {firstw} | GGW {first}")
    print(f"CURVE WG when to: {[round(float(x), 2) for x in np.nanmean([[s.get('when to', np.nan) for s in out[(sd, WG)]] for sd in SEEDS], axis=0)]}")
    print(f"CURVE WQ when to: {[round(float(x), 2) for x in np.nanmean([[s.get('when to', np.nan) for s in out[(sd, WQ)]] for sd in SEEDS], axis=0)]}")
    cpu = {}
    for name, c in (("WG", WG), ("WQ", WQ), ("GGW", GGW), ("GQW", GQW), ("GGS", GGS)):
        v = [json.load(open(f))["cpu_cum_s"][-1] / 60 for sd in SEEDS
             for f in [os.path.join(RL.CACHE + "_cpu", f"seed{sd}_{c}.json")] if os.path.exists(f)]
        cpu[name] = np.mean(v) if v else np.nan
    print("COST CPU per life " + ", ".join(f"{k} {v:.1f} min" for k, v in cpu.items()))
    if v1 == "일반 읽기가 손으로 짠 읽기만큼" and v2 == "새 코드 없이 답함" and clock_lives >= 9 and v3 == "되풀이" and not harm:
        dec = "(a) the general reader replaces the hand-made 'when' reading -> adoption asked"
    elif v1 == "일반 읽기가 낮음":
        dec = "(b) the hand-made reading stays -- report and ask"
    elif v2 != "새 코드 없이 답함" or clock_lives < 9:
        dec = "(c) the generality claim fails -- report and ask"
    else:
        dec = "(d) report and ask"
    print(f"DECISION {dec}")
    print("exit 0")
