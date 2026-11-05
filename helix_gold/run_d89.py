"""D89 (2026-10-26): PLAY -- does Dami learn a new rule sooner by trying things in the world itself, choosing what to try,
than by hearing the same number of extra moments? Written and fixed BEFORE any life of this test (the premise peek
peek_d89.py read the ordered record and the world tables only: no outcome key, no test item -- peek_d89.out).

The user (10-26): "응, 추천대로 D87 6절 다음에 D89로 진행해줘." D89 (ledger, 10-26): the user's pointer to "Is this machine
playing?" (Cloos et al. 2026, arXiv 2610.07130: coding agents left without a task on a virtual island set themselves
challenges and found a hidden rule by acting; principles only -- CLAUDE.md 설-8, 설-11). The ledger's falsifier, written
10-26: "if, against hearing the same number of moments, trying things does not learn the new rule sooner, play adds nothing
for Dami beyond the amount of experience". Children's exploratory play rises when the evidence is confounded (Schulz &
Bonawitz 2007) -- here the bell is heard among pictures that come and go, and only an act can single it out.

The world: finding 173's "@d72next" (D72 subject 4): the bell moment [BELL, picture, at(p)] is followed by the verbless move
[picture, from(p), to(p + up)], up turned with the room; for every bell pair three bell-less pairs move to the other three
neighbours. Four bells at densities 1 / 2 / 4 / 8 (heard 23 / 12 / 6 / 3 times in a life). Finding 179 ("+branch", the
branch maker -- worldmodel.learn_branches): the two denser bells' branches made in every seed (about 8 consistent events
against the 1-in-4 base, Bonferroni over about 330 candidates), the two sparser never; pooled END 0.541.

The action channel (play.py; its note has the details): in each bell room met (23 per life), right after the room's heard
material, Dami makes N_ACT = 2 moments [token, thing, at(p)] (46 per life; the thing one of the room's pictures at random,
p an inner cell -- for a bell, one where no test item of that bell asks in the room) and the world answers with its true
next moment [thing, from(p), to(q)] + other pictures: one up (turned with the room) after a bell, else one of the three other
neighbours (the world's contrast rule). Both moments join the room's material (heard and learned in the session, reviewed
later like any), tagged apart so the world's own count "d72 k{j}" stays the world's.

Conditions (seeds), every arm the frozen D72 brain of finding 179 (D72 principle 10: one brain across subjects):
  NB  = NEXT + "+branch"               0-9  cached (finding 179)
  P   = NB + "+play"                   0-9  NEW (main): the token = the branch maker's most promising UNDECIDED lag-1
                                             candidate (smallest binomial p among those not promoted; ties at random)
  H   = NB + "+hearmore"               0-9  NEW (main control, equal passive experience): 2 more natural pairs per bell
                                             room, drawn as the world draws its pairs (one of the room's recipes uniformly)
  R   = NB + "+playrand"               0-9  NEW (acting without choosing): the token uniform among the same candidates
  PS  = NB + "+playshuf"               0-2  NEW (reference, CLAUDE.md 실-2 (다)): P's chooser, the world's answer ignores
                                             the token (one up with the world's 1-in-4 share, else another neighbour)
Flag check (CLAUDE.md 실-6, flag_check below): "+play" is inside "+playrand" and "+playshuf" -- intended (both run the play
channel with another chooser / answer; play.mode_of tests the longer flags first); no other literal contains a new flag or
is contained in one.

Readings (pre-registered; "pooled END" = the mean of the four "d72 next j" keys after the last session; Δ = 0.05, a fifth
of one bell's jump):
  M1 (main) P - H, pooled END: lives won / lost, sign p, mean, 95% t-interval. "놀이가 이김" when p < 0.005 (10:0) and the
     mean >= +Δ; "놀이가 더하는 것 없음" when the interval's upper end < +Δ (Q10: no gain, at most Δ); else "판정 안 남".
  M2 P - R, the same rule: "고르기가 이김" / "고르기가 더하는 것 없음" / "판정 안 남" (does CHOOSING matter, beyond acting?).
  M3 R - H (report): acting without choosing against hearing.
  DENS (report): END score per bell density (1, 2, 4, 8) and arm; the share of lives with that bell's branch made at END and
     the mean session it was first made.
  R12 (report): run_d72d's rule per arm (R1 curve by the world's k, R2 (a) END - 0.25, (b) END - own k = 0): "배움" / ...
  MECH (report): per arm -- acts on bells (share of acts), skipped acts, "up" answers, bell branches made, false branches
     (any branch that is not a bell's lag 1), residuals at END; for P the bell moments in the record (world's + own) at each
     bell's first branch.
  HARM: P - NB and P - H over every END key both carry except "d72 ...", "branch ...", "play ...": decided (10:0, |mean| >=
     0.02) down / up.
  REF PS: pooled END minus NB's, expected <= +0.10 in each of the three seeds; if all three are above by more than 0.10,
     the finding does NOT say that play learned the rule through the world's answers.
  WORLD (a check of the design, fails loudly): "d72 k{j}" in every session equal to NB's in every arm (the world's own
     count is untouched) and acts + skipped = 46 per life.
  BODY (report, 판-4): the " body" keys (world model silent), P vs H vs NB.
  COST: CPU per life, P vs NB.
Expected before any life (peek_d89.out, seed 0; not a decision rule): S1 and S2 passed -- at every choice point where an
undecided bell had >= 2 residuals (20 of 20) the chooser's top candidate was a bell (20.2 of 21 in all; the first point is
a four-way tie at one residual). The chooser ranks first the bell nearest its pass count: the densest bell first (one
hearing alone would also finish), then the next; the sparser bells get the acts only once the denser are made. 46 acts
(about 2.9 per session with a bell room) look enough to bring all four in turn, the last one tightly (seed 0: 9 rings
needed for the density-8 bell, 6 for the density-4 bell, first heard in session 6, at the all-up pass count of 12). The
pass count rises toward 12 in P (its acts mostly bells, up share 0.42), falls toward 7 in R (a uniform chooser rings a bell
at 5.6% of the acts, about 2.6 a life; up share 0.21), stays at 8 in H (the world's mixture); H adds about 7.3 / 2.5 / 1.2 /
0.6 bell moments to the density 1 / 2 / 4 / 8 bells. So: P with four bells (three in some lives) -> END about 0.8-1.0;
H and R about NB's two (0.55; R may catch the density-4 bell, 6 events against its lowered pass count of 7, in some lives);
M1 and M2 "이김", M3 small (R >= H possible); PS below NB (its rings dilute the bell's evidence). Risks written now: the order
(densest first) spends early acts where hearing would finish anyway, and a bell first heard late leaves P with three.
DECISION (fixed here):
  (a) M1 "놀이가 이김", no decided harm in P - NB, REF as expected -> written as a finding and proposed to the user: the play
      channel joins the general learning device -- as a knob of the method layer (설-6: how much to play), never a fixed
      default -- and the next step is a world of another shape (실-1 (4) / D50: a hidden rule that is not the bell's form);
      M2 says whether the chooser earns its place (if "고르기가 더하는 것 없음", the channel joins as acting only).
  (b) M1 "놀이가 더하는 것 없음" -> the finding says so (the ledger's falsifier holds for Dami in this world), the channel
      sleeps (설-5), to be woken when a world needs acts the record cannot supply (a rule only an act can reveal).
  (c) anything else (판정 안 남, harm, REF not as expected) -> reported as it is and asked; nothing becomes a default.
What it assumes (실-1 (3); the world's side first): the bell world's rule and its contrast rule (an act without a bell is
answered as the world answers its own bell-less moments); acts only in the rooms where that rule lives; N_ACT = 2 per bell
room, right after the room's heard material (about 4.7% more moments in every arm but NB); the world keeps its test cells
unheard by the bells; Dami's act holds 1-3 of the room's other pictures as the world's moments do (the scene around it,
drawn by the world: an act has the form of the world's own first moment of a pair); the thing and the cell are not
chosen (random). Dami's side: the chooser reads the branch maker's lag-1 candidates only (a lag-0 cause cannot be tried
with an act of this form); "the most promising" = the smallest binomial p (a hunch closest to the rule); the device itself
unchanged (D87 section 6). A side effect of the device's rule, not a choice of D89: the base share of "up" moves with the
acts -- bell rings raise it (the pass count rises from 8 consistent events to 12 when every act is a bell ring, peek (3)),
picture acts lower it (to 7 when every act is a picture) -- so the base share works AGAINST P and FOR R. To fix when extending: act forms for lag-0 causes, choosing the thing and the
cell, how much to play as a knob, play in a world without a candidate yet (what to try first).
Whether it helps in worlds unlike the test (실-1 (4), D50): "try the hunch closest to a rule by doing it" serves any world
with a hidden cause -> effect that the learner can set off (pressing, pushing, saying); the test world is a D72 subject (the
learning-power yardstick), not an exam-form world.
In-session decisions it enters (설-10): what to try (a learning-use choice) -- it reads the branch maker's own candidate
statistics, no answer of the body or the brain (so no part can hide a mistake from it); measurement and question answers
as before (the brain). Overlap (실-9, D70 bundle C): D58, D62, D27 are not in code -- no 2x2.
EXTENSION (2026-10-26, written after the first stage's table d89_10.out and before any extension life -- CLAUDE.md 실-4
step 3, done-and-told under 결-2 as a stopping / extension within the rules): M1 came out 9:1 (p = 0.0215) with the mean
+0.228 [+0.149, +0.306] -> "판정 안 남" by the rule above (the one lost seed, 6, is a near-tie: both arms made three bells,
0.772 against 0.779); M2 7:2 (p = 0.18). A decision still hangs on M1 ((a) against (c)), so P, H and NB go to 100 seeds
(seeds 0-9 reused; 270 new lives, about 22 hours with 3 workers); R and PS stay at the first stage (M2, M3 and REF are
read there and reported as such -- R's gain runs through the base share, see EXPECTED, so more R lives would not separate
choosing from acting). Every rule above is unchanged and re-read at 100 seeds: M1 (p < 0.005 and mean >= +Δ, or the
interval below +Δ), HARM P - NB and P - H, WORLD; the table goes to d89_100.out.
    python3 run_d89.py [N_SEEDS=10] [WORKERS=3]  (N_SEEDS > 10: the extension -- P, H, NB only beyond the first stage)"""
import json
import os
import re
import sys

import numpy as np

import run_long as RL
from run_d72 import sign
from run_d72d import NEXT, curve, end_mean, k0_mean, points

NB = NEXT + "+branch"
P, H, R = NB + "+play", NB + "+hearmore", NB + "+playrand"
PS = NB + "+playshuf"
DELTA = 0.05
NEW = ("+play", "+playrand", "+playshuf", "+hearmore")
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201,
        12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 19: 2.093, 29: 2.045, 99: 1.984}


def flag_check():
    """CLAUDE.md 실-6: the new flags against every flag literal and world name in the code (substring both ways)."""
    lits = set()
    for f in ("run_long.py", "integrated.py", "worldmodel.py", "data_ascii.py", "play.py"):
        lits |= set(re.findall(r'"([+@\-][A-Za-z0-9_]+)"', open(f).read()))
    bad = [(a, b) for a in NEW for b in lits - set(NEW) if a in b or b in a]
    bad += [(a, b) for a in NEW for b in NEW if a != b and a in b and not (a == "+play" and b in ("+playrand", "+playshuf"))]
    return bad


def ci95(d):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
    t = T975.get(len(d) - 1) or T975[min((k for k in T975 if k >= len(d) - 1), default=99)]
    return m, m - t * se, m + t * se


def judge(d, win, none):
    m, pos, neg, p = sign(d)
    _, lo, hi = ci95(d)
    v = win if p < 0.005 and m >= DELTA else none if hi < DELTA else "판정 안 남"
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}] ({pos}:{neg}, p = {p:.4f}) -> {v}", v


def dens_end(r, dens, key="d72 next"):
    for j in range(4):
        if r[-1].get(f"d72 dens{j}") == dens:
            return r[-1].get(f"{key} {j}", np.nan) if key == "d72 next" else r[-1].get(f"{key}{j}", np.nan)
    return np.nan


def first_made(r, j):
    """(session, the world's k, the bell moments in the record = k + the arm's own) when bell j's branch is first made."""
    own = 0.0
    for i, s in enumerate(r):
        own += s.get(f"play bell{j}", 0.0)
        if s.get(f"branch bell{j}", 0) > 0:
            return i + 1, s.get(f"d72 k{j}", np.nan), s.get(f"d72 k{j}", np.nan) + own
    return None


def total(r, key):
    return float(sum(s.get(key, 0.0) for s in r))


if __name__ == "__main__":
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    bad = flag_check()
    if bad:
        sys.exit(f"FLAG CHECK FAILED: {bad}")
    seeds, ref = list(range(n_seeds)), list(range(min(3, n_seeds)))
    seeds_r = list(range(min(10, n_seeds)))          # the extension (N_SEEDS > 10) keeps R at the first stage
    tasks = ([(sd, c) for sd in seeds for c in (P, H)] + [(sd, R) for sd in seeds_r] + [(sd, PS) for sd in ref] +
             [(sd, NB) for sd in seeds])
    res = RL.map_lives(tasks, workers)
    if any(r is None for r in res):
        print(f"PIECE DEADLINE: {sum(r is not None for r in res)} of {len(res)} lives ready -- no table", flush=True)
        sys.exit(0)
    out = dict(zip(tasks, res))
    A = {c: [out[(sd, c)] for sd in (seeds_r if c == R else seeds)] for c in (P, H, R, NB)}
    names = {P: "P", H: "H", R: "R", NB: "NB", PS: "PS"}
    print(f"=== D89: play (self-chosen acts) vs equal passive experience on @d72next, {n_seeds} seeds ===")
    print("flag check: no collision (\"+play\" inside \"+playrand\" and \"+playshuf\" intended)")
    wbad = []
    for c in (P, H, R, PS):
        for sd in (ref if c == PS else seeds_r if c == R else seeds):
            r, b = out[(sd, c)], out[(sd, NB)]
            for i, (s, t) in enumerate(zip(r, b)):
                if any(s.get(f"d72 k{j}") != t.get(f"d72 k{j}") for j in range(4)):
                    wbad.append((names[c], sd, i + 1, "k"))
                    break
            if total(r, "play acts") + total(r, "play skipped") != 46:
                wbad.append((names[c], sd, "acts", total(r, "play acts"), total(r, "play skipped")))
    print(f"WORLD check: {'ok' if not wbad else 'FAILED ' + str(wbad[:6])}")
    print("END pooled: " + " | ".join(f"{names[c]} {np.mean([end_mean(r, 'next') for r in A[c]]):.3f}" for c in (P, H, R, NB)))
    s1, v1 = judge([end_mean(a, "next") - end_mean(b, "next") for a, b in zip(A[P], A[H])], "놀이가 이김", "놀이가 더하는 것 없음")
    print(f"M1 P - H pooled END {s1}")
    s2, v2 = judge([end_mean(a, "next") - end_mean(b, "next") for a, b in zip(A[P], A[R])], "고르기가 이김", "고르기가 더하는 것 없음")
    if len(seeds_r) < n_seeds:
        s2 += f" (seeds 0-{len(seeds_r) - 1}: the first stage)"
    print(f"M2 P - R pooled END {s2}")
    m3, p3_, n3_, p3 = sign([end_mean(a, "next") - end_mean(b, "next") for a, b in zip(A[R], A[H])])
    print(f"M3 R - H pooled END {m3:+.3f} ({p3_}:{n3_}, p = {p3:.4f})")
    for dens in (1, 2, 4, 8):
        row = []
        for c in (P, H, R, NB):
            made = [dens_end(r, dens, "branch bell") for r in A[c]]
            js = [next(j for j in range(4) if r[-1].get(f"d72 dens{j}") == dens) for r in A[c]]
            fs = [first_made(r, j) for r, j in zip(A[c], js)]
            ses = [f[0] for f in fs if f is not None]
            row.append(f"{names[c]} {np.nanmean([dens_end(r, dens) for r in A[c]]):.3f} (made {np.nanmean(made):.1f}, "
                       f"first session {np.mean(ses) if ses else float('nan'):.1f})")
        print(f"DENS {dens}: " + " | ".join(row))
    label = lambda lo, hi: f"{lo}" if lo == hi else f"{lo}+" if hi > 100 else f"{lo}-{hi}"
    for c in (P, H, R, NB):
        rows, rch = curve(points(A[c], "next"))
        ma, pa_, na_, pa = sign([end_mean(r, "next") - 0.25 for r in A[c]])
        mb, pb_, nb_, pb = sign([end_mean(r, "next") - k0_mean(r, "next") for r in A[c]])
        both = pa < 0.005 and ma > 0 and pb < 0.005 and mb > 0
        verdict = "배움" if both and rch is not None and rch <= 16 else "느린 배움" if both else "아직"
        print(f"R12 {names[c]}: " + " | ".join(f"k {label(lo, hi)}: {m:.3f} ({n})" for lo, hi, m, n in rows) +
              f" | line at k >= {rch}; (a) {ma:+.3f} ({pa_}:{na_}) (b) {mb:+.3f} ({pb_}:{nb_}) -> {verdict}")
    for c in (P, H, R, NB):
        acts = [total(r, "play acts") for r in A[c]]
        bell_acts = [sum(total(r, f"play bell{j}") for j in range(4)) for r in A[c]]
        print(f"MECH {names[c]}: acts {np.mean(acts):.1f} (bells {np.mean(bell_acts):.1f}, skipped "
              f"{np.mean([total(r, 'play skipped') for r in A[c]]):.1f}, up answers "
              f"{np.mean([total(r, 'play up answers') for r in A[c]]):.1f}); END bell branches "
              f"{np.mean([r[-1].get('branch bell made', np.nan) for r in A[c]]):.2f}, false "
              f"{np.mean([r[-1].get('branch false', np.nan) for r in A[c]]):.2f}, residuals "
              f"{np.mean([r[-1].get('branch residuals', np.nan) for r in A[c]]):.0f}")
    ev = [f[2] for r in A[P] for j in range(4) for f in [first_made(r, j)] if f is not None]
    evk = [f[1] for r in A[P] for j in range(4) for f in [first_made(r, j)] if f is not None]
    print(f"MECH P bell moments in the record at a first branch: mean {np.mean(ev) if ev else float('nan'):.1f} "
          f"(of them the world's k {np.mean(evk) if evk else float('nan'):.1f}; {len(ev)} branches)")
    for base, bn in ((NB, "NB"), (H, "H")):
        keys = sorted(k for k in set(A[P][0][-1]) & set(A[base][0][-1]) if not k.startswith(("d72", "branch", "play"))
                      and isinstance(A[P][0][-1][k], (int, float)))
        down, up = [], []
        for k in keys:
            mm, pp, nn, pv = sign([A[P][i][-1].get(k, np.nan) - A[base][i][-1].get(k, np.nan) for i in range(n_seeds)])
            if pv < 0.005 and abs(mm) >= 0.02:
                (up if mm > 0 else down).append((k, round(mm, 3)))
        print(f"HARM P - {bn} over {len(keys)} END keys: decided down {len(down)} {down[:8]}, up {len(up)} {up[:8]}")
        if base == NB:
            harm = down
    ps = [end_mean(out[(sd, PS)], "next") - end_mean(out[(sd, NB)], "next") for sd in ref]
    ref_ok = not all(d > 0.10 for d in ps)
    print(f"REF PS (seeds {ref}): pooled END - NB {[round(d, 3) for d in ps]}; END bell branches "
          f"{[out[(sd, PS)][-1].get('branch bell made', np.nan) for sd in ref]}; bell acts "
          f"{[sum(total(out[(sd, PS)], f'play bell{j}') for j in range(4)) for sd in ref]} -> "
          f"{'as expected' if ref_ok else 'PS gains too -- do not say play learned through the answers'}")
    print("BODY END (world model silent): " + " | ".join(
        f"{names[c]} {np.nanmean([end_mean(r, 'next', ' body') for r in A[c]]):.3f}" for c in (P, H, R, NB)))
    cpu = {}
    for c in (P, NB):
        v = []
        for sd in seeds:
            f = os.path.join(RL.CACHE + "_cpu", f"seed{sd}_{c}.json")
            if os.path.exists(f):
                d = json.load(open(f))
                v.append((d.get("cpu_cum_s", [0])[-1] / 60, d.get("peak_rss_gb", np.nan)))
        cpu[c] = v
    if cpu[P] and cpu[NB]:
        print(f"COST CPU per life P {np.mean([a for a, _ in cpu[P]]):.1f} min vs NB {np.mean([a for a, _ in cpu[NB]]):.1f}; "
              f"peak P {np.nanmax([b for _, b in cpu[P]]):.2f} GB vs NB {np.nanmax([b for _, b in cpu[NB]]):.2f}")
    if wbad:
        print("DECISION: none -- the WORLD check failed (the design did not hold); fix and redo")
    elif v1 == "놀이가 이김" and not harm and ref_ok:
        print(f"DECISION (a): play wins, no harm, reference as expected -> a finding; propose to the user: the play channel "
              f"joins the learning device as a method-layer knob; M2 {v2}; next a world of another shape")
    elif v1 == "놀이가 더하는 것 없음":
        print("DECISION (b): play adds nothing beyond the amount of experience -> a finding; the channel sleeps (설-5)")
    else:
        print(f"DECISION (c): M1 {v1}, harm {harm[:4]}, reference {'as expected' if ref_ok else 'NOT as expected'} -> "
              f"report and ask; nothing becomes a default")
    print("exit 0")
