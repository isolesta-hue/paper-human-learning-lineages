"""D87 section 6 (2026-10-26): NEW rule branches made from the record -- can a general rule maker learn a rule that is not
among the branches a human made? Written and fixed BEFORE any life of this test (the premise peek peek_d87b.py read the
ordered record only -- no outcome key, no test item: peek_d87b.out).

The user (10-26, ledger Q25): "너가 추천하는대로 진행해줘" = after D85 (finding 178) the next learning-device step is D87
section 6 ("기보에서 규칙의 새 갈래 만들기"; first target finding 173). The thought behind it (10-24, D87 addition): the general
learning logic is the player who carries the same board to new subjects and MAKES new rule branches (people re-use old
abilities for new work -- exaptation, neural recycling); so far every branch of Dami's board is one of two a human made
(once / until, carried / not, light / heavy).

The device "+branch" (worldmodel.WorldBooks.learn_branches; the note at its flag in __init__): a RESIDUAL is a heard moment
with one "from", one "to" and no motion word (a move no book explains); its candidate causes are the non-position tokens of
the moment right before it (lag 1, when that moment holds one "at" on the move's from cell -- the same thing) and of the
moment itself (lag 0); the moves (the books' measure, times the room's sign from the context book) are clustered at half a
gap; a candidate becomes a branch when its top cluster's binomial tail against that cluster's share among all residuals is
< 0.01 / (number of candidates) (Bonferroni). It re-uses the board (the books' measure, the context book's room sign, the
landing on "to" cells -- D87 section 6 point 1, "re-use first"); nothing in it names a token or a move. A branch answers a
question with no motion word and no "to": [cause + at(p)] (lag 1) or [cause + from(p)] (lag 0).

EDITION 2 (2026-10-26, after edition 1's seed-0 smoke -- smoke_d87b_ed1.out; the first stage was NOT started, CLAUDE.md 실-4
step 1 / finding 176's rule: a check that shows the yardstick cannot see what it is meant to see stops the run and the fixed
design is registered anew). Edition 1 at seed 0: the branches were made as the peek said (bell2 at session 8, k = 7; bell0 at
session 12, k = 8; no false branch), and every item the learner's kind gate let through was right -- but the kind gate
masked all four candidates of 62-81% of the items (the " abstain" keys, identical with NEXT's), so the whole brain's share
equalled 1 - abstain (bell2 END 0.319 = 1 - 0.681, bell0 0.246 = 1 - 0.754). The kind gate (finding 90's table) is learned
within one moment; the bell moment's next cell comes one moment later, so the gate cannot know it -- the same root as
findings 175-178 (a question form never met). The fix: a made branch carries its own answer kind, so the rows a branch
answered pass the kind gate where the decided world model speaks last (worldmodel.branch_rows; run_schema3 complete, the
"+wmlast" block; nothing changes in a row no branch answered, nor with the flag off -- regression check_d87b_reg.py edition 2).
Limits of the fix: only with "+wmlast" (this brain), and not under "+useful" (the copies' rows are not passed back -- not in
this test). Edition 1's NB and NBS lives (seed 0) are moved to cache_long_v2_d87b_ed1/ (실-3); BB's life is kept: no branch
can fire in its world (no residual), so edition 2 cannot change it (REF BB checks it equals BASE).
Correction of edition 1's 설-10 line: in this brain (no "+wmmeasure") the world model's answers also enter the learner's own
no-gradient choices (as every world-model part does here), so the body's keys may move a little (edition 1 seed 0: " body"
END 0.10 vs NEXT's 0.08) -- reported under BODY, not a reading of the device.
Expected (edition 2, before any edition-2 life): the bells with a branch answer every item right from the session the branch
is made (about their 8th event); the sparse bells (fewer than 8 events) stay near NEXT; pooled END about 0.5-0.6.

The test world: finding 173's "@d72next" (D72 subject 4, rule fixed 10-18, before any device): the bell moment [BELL,
picture, at(p)] is followed at once by the verbless move [picture, from(p), to(p + up)], up turned with the room; for every
bell pair three bell-less pairs move to the other neighbours; tests: the bell moment at a cell never heard with that bell in
the room -> to(?) among up / stay / two other neighbours (chance 0.25). The true rule ("a word moves the thing one moment
later") is not among the pre-made branches. Finding 173: the frozen D72 brain with the order device stayed at 0.079 (0:10
below chance), "설계에 기댐" (+0.916 against the designed control).

The brain: D72's frozen brain with the order device (finding 173's NEXT: +rediscover+chain+wm+wmctx+wmlast+epi) plus
"+branch". D72 principle 10 (one frozen brain across subjects) keeps the yardstick; this brain has no gated part beyond the
books, so the gate brain of Q25 (finding 178) does not arise here -- when the device joins the gate brain it is graded like
any part (not in this test).

Conditions (seeds):
  NB   = NEXT + "+branch"                0-9  NEW (main)
  NEXT = finding 173's lives             0-9  cached; CHAIN (finding 164) and BASE (run_d72.py) 0-9 cached
  NBS  = NEXT + "+branch+branchshuf"     0-2  NEW (shuffle reference: the residuals' moves permuted among them)
  BB   = BASE + "+branch"                0-2  NEW (a world with no verbless move: the device must make nothing)
Flag check (CLAUDE.md 실-6, machine): "+branch" is inside "+branchshuf" -- intended (the reference runs the device with
permuted moves); no other flag or world name contains either, nor is contained in them.

Readings (pre-registered):
  B1 (main) NB by run_d72d's rule: R1 curve by k (buckets 0 / 1 / 2 / 3-4 / 5-8 / 9-16 / 17+; "reaches the line" = the first
     bucket with mean >= 0.80 over >= 10 points); R2 per seed (a) END mean - 0.25, (b) END mean - the seed's own k = 0 mean,
     sign tests. "배움" when (a) and (b) are decided above AND the line is reached by k <= 16; "느린 배움" when (a) and (b) are
     decided but the line is not reached by 16; "아직" otherwise.
  B2 NB - NEXT at END, pooled over the bells and per bell word: lives won / lost, sign p, mean.
  B3 harm: NB - NEXT over every END key both carry except "d72 ..." and "branch ...": decided (10:0, |mean| >= 0.02) down /
     up. (The device answers only questions with no motion word and no "to" whose cause made a branch.)
  B4 design reliance (run_d72d R3): CHAIN - NB over the points with 1 <= k <= 8: "설계에 기댐" (decided, >= +0.10), "설계 밖이
     더 빠름" (decided, <= -0.10), else "차이 없음/판정 안 남".
  REF NBS (seeds 0-2): pooled "d72 next" END minus NEXT's -- expected <= +0.10 in each of the three seeds. If all three are
     above by more than 0.10, the finding does NOT say the branch reads cause -> effect.
  REF BB (seeds 0-2): "branch made" = 0 at every session and every key but "branch ..." equal to BASE's cached life.
  MECH (report): per seed at END -- residuals, candidates, branches made, bell branches (lag 1), other branches ("false");
     per bell word: the session its branch is first made and the bell's k there.
  BODY (report, 판-4): the " body" keys (world model silent) NB vs NEXT -- the device lives in the world model.
  COST: CPU and peak memory NB vs NEXT.
Expected before any life (from peek_d87b.out, seed 0 after session 15): 168 residuals all paired; 4 move clusters of 42 after
the room sign; bell branches made for the two denser bells at k = 8 (12/12 and 21/21), not for the sparse ones (6 and 3
events); no false branch. So: a jump to the right cell for a bell from about its 8th event on; "배움" if the denser bells'
points fill the 9-16 bucket enough to reach 0.80 there -- with the two sparse bells staying near NEXT's 0.08, the pooled END
may sit near 0.5 (still decided above chance and own start if 10:0); B3 nothing; REF NBS no branch; REF BB nothing.
DECISION (fixed here): B1 "배움" or "느린 배움", B3 no decided harm, REF as expected -> a finding, and a proposal to the user:
  the branch maker joins the general learning device (graded by the gate when it joins the gate brain), and the next step is
  D89 (self-chosen intervention vs equal passive experience, in this world). Else the finding says which step failed
  (pairing, room sign, the rule's threshold, the answer path) and nothing becomes a default.
What it assumes: lags 0 and 1 only; one token as the cause; a residual = exactly one from and one to and no motion word; "the
same thing" = the moment before holds one "at" whose cell (the learner's own positions) is the move's from; the room sign
from the context book; clusters at half a gap; alpha 0.01 / candidates (a sample-size price: about 8 consistent events
against a 1-in-4 base); answers only questions with no motion word and no "to"; the strongest branch when two apply.
Whether it helps in worlds unlike the test (D50, 실-1 (4)): the rule is "a token followed by a consistent move becomes a mover
with a lag" -- any world with delayed effects (a bell, a push felt a moment later); the test world is a D72 subject, not an
exam-form world. The five other worlds checked hold no residual (peek_d87b.out (4)), so there it makes nothing.
In-session decisions it enters (설-10): answering (measurement and question answers) -- and, in this brain without
"+wmmeasure", the learner's own no-gradient choices, as every world-model part does here (edition 2's correction).
    python3 run_d87b.py [N_SEEDS=10] [WORKERS=3]"""
import json
import os
import re
import sys

import numpy as np

import run_long as RL
from run_d72 import BASE, BUCKETS, sign
from run_d72b import CHAIN
from run_d72d import NEXT, end_mean, item_k, item_keys, k0_mean, points, curve

NB = NEXT + "+branch"
NBS = NEXT + "+branch+branchshuf"
BB = BASE + "+branch"


def flag_check():
    """CLAUDE.md 실-6: the two new flags against every flag literal and world name in the code (substring both ways)."""
    lits = set()
    for f in ("run_long.py", "integrated.py", "worldmodel.py", "data_ascii.py"):
        lits |= set(re.findall(r'"([+@\-][A-Za-z0-9_]+)"', open(f).read()))
    new = ("+branch", "+branchshuf")
    bad = [(a, b) for a in new for b in lits - set(new) if a in b or b in a]
    if "+branch" not in "+branchshuf":
        bad.append("expected inclusion missing")
    return bad


def key_k_at_first(r, j):
    """the session index and the bell's k when its branch is first made (None if never)."""
    for i, s in enumerate(r):
        if s.get(f"branch bell{j}", 0) > 0:
            return i + 1, s.get(f"d72 k{j}", np.nan)
    return None


if __name__ == "__main__":
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    bad = flag_check()
    if bad:
        sys.exit(f"FLAG CHECK FAILED: {bad}")
    seeds, ref = list(range(n_seeds)), list(range(min(3, n_seeds)))
    tasks = ([(sd, NB) for sd in seeds] + [(sd, c) for c in (NBS, BB) for sd in ref] +
             [(sd, c) for c in (NEXT, CHAIN, BASE) for sd in seeds])
    res = RL.map_lives(tasks, workers)
    if any(r is None for r in res):
        print(f"PIECE DEADLINE: {sum(r is not None for r in res)} of {len(res)} lives ready -- no table", flush=True)
        sys.exit(0)
    out = dict(zip(tasks, res))
    R = {c: [out[(sd, c)] for sd in seeds] for c in (NB, NEXT, CHAIN, BASE)}
    print(f"=== D87 section 6: branches made from the record (+branch) on @d72next, {n_seeds} seeds ===")
    print("flag check: no collision (\"+branch\" inside \"+branchshuf\" intended)")
    label = lambda lo, hi: f"{lo}" if lo == hi else f"{lo}+" if hi > 100 else f"{lo}-{hi}"
    for name, c in (("NB", NB), ("NEXT", NEXT)):
        rows, rch = curve(points(R[c], "next"))
        print(f"B1/R1 {name}: " + " | ".join(f"k {label(lo, hi)}: {m:.3f} ({n})" for lo, hi, m, n in rows) + " | " +
              (f"reaches 0.80 at k >= {rch}" if rch is not None else "does not reach 0.80"))
    rows, rch = curve(points(R[NB], "next"))
    ma, pa_, na_, pa = sign([end_mean(r, "next") - 0.25 for r in R[NB]])
    mb, pb_, nb_, pb = sign([end_mean(r, "next") - k0_mean(r, "next") for r in R[NB]])
    print(f"B1/R2 NB END {ma + 0.25:.3f}: (a) - chance {ma:+.3f} ({pa_}:{na_}, p = {pa:.4f}); (b) - own k = 0 {mb:+.3f} "
          f"({pb_}:{nb_}, p = {pb:.4f})")
    both = pa < 0.005 and ma > 0 and pb < 0.005 and mb > 0
    verdict = "배움" if both and rch is not None and rch <= 16 else "느린 배움" if both else "아직"
    m2, p2_, n2_, p2 = sign([end_mean(a, "next") - end_mean(b, "next") for a, b in zip(R[NB], R[NEXT])])
    print(f"B2 NB - NEXT pooled END {m2:+.3f} ({p2_}:{n2_}, p = {p2:.4f})")
    for j in range(4):
        k_ = f"d72 next {j}"
        mm, pp, nn, pv = sign([a[-1].get(k_, np.nan) - b[-1].get(k_, np.nan) for a, b in zip(R[NB], R[NEXT])])
        print(f"    bell{j}: NB {np.nanmean([a[-1].get(k_, np.nan) for a in R[NB]]):.3f} NEXT "
              f"{np.nanmean([b[-1].get(k_, np.nan) for b in R[NEXT]]):.3f} diff {mm:+.3f} ({pp}:{nn}, p = {pv:.4f}); "
              f"END k {np.nanmean([a[-1].get(f'd72 k{j}', np.nan) for a in R[NB]]):.1f}")
    keys = sorted(k for k in set(R[NB][0][-1]) & set(R[NEXT][0][-1]) if not k.startswith(("d72", "branch"))
                  and isinstance(R[NB][0][-1][k], (int, float)))
    down, up = [], []
    for k in keys:
        mm, pp, nn, pv = sign([R[NB][i][-1].get(k, np.nan) - R[NEXT][i][-1].get(k, np.nan) for i in range(n_seeds)])
        if pv < 0.005 and abs(mm) >= 0.02:
            (up if mm > 0 else down).append((k, round(mm, 3)))
    print(f"B3 NB - NEXT over {len(keys)} END keys: decided down {len(down)} {down[:8]}, up {len(up)} {up[:8]}")

    def mid(r, kind):
        v = [x for _, k, x in points([r], kind) if 1 <= k <= 8]
        return np.mean(v) if v else np.nan
    m4, p4_, n4_, p4 = sign([mid(rc, "chain") - mid(rn, "next") for rc, rn in zip(R[CHAIN], R[NB])])
    reliance = ("설계에 기댐" if p4 < 0.005 and m4 >= 0.10 else "설계 밖이 더 빠름" if p4 < 0.005 and m4 <= -0.10 else
                "차이 없음/판정 안 남")
    print(f"B4 CHAIN - NB over 1 <= k <= 8: {m4:+.3f} ({p4_}:{n4_}, p = {p4:.4f}) -> {reliance}")
    nbs = [end_mean(out[(sd, NBS)], "next") - end_mean(out[(sd, NEXT)], "next") for sd in ref]
    ref_ok = not all(d > 0.10 for d in nbs)
    print(f"REF NBS (seeds {ref}): pooled END - NEXT {[round(d, 3) for d in nbs]}; branches made at END "
          f"{[out[(sd, NBS)][-1].get('branch made', np.nan) for sd in ref]} -> "
          f"{'as expected (no cause -> effect without the true pairing)' if ref_ok else 'NBS learns too -- do not say cause -> effect'}")
    bb_diff = 0
    for sd in ref:
        for a, b in zip(out[(sd, BB)], out[(sd, BASE)]):
            for k in set(a) | set(b):
                if k.startswith("branch"):
                    continue
                x, y = a.get(k, "MISSING"), b.get(k, "MISSING")
                try:
                    eq = (np.isnan(x) and np.isnan(y)) or x == y
                except TypeError:
                    eq = repr(x) == repr(y)
                bb_diff += not eq
    bb_made = max(s.get("branch made", 0) for sd in ref for s in out[(sd, BB)])
    print(f"REF BB (seeds {ref}): values differing from BASE {bb_diff}; branches made (max over sessions) {bb_made:.0f}")
    print("MECH NB at END (per seed): " + "; ".join(
        f"s{sd} res {r[-1].get('branch residuals', np.nan):.0f} cand {r[-1].get('branch candidates', np.nan):.0f} made "
        f"{r[-1].get('branch made', np.nan):.0f} bell {r[-1].get('branch bell made', np.nan):.0f} false "
        f"{r[-1].get('branch false', np.nan):.0f}" for sd, r in enumerate(R[NB])))
    for j in range(4):
        fk = [key_k_at_first(r, j) for r in R[NB]]
        print(f"    bell{j} first made (session, k): {fk}")
    print(f"BODY END (world model silent): NB {np.nanmean([end_mean(r, 'next', ' body') for r in R[NB]]):.3f} vs NEXT "
          f"{np.nanmean([end_mean(r, 'next', ' body') for r in R[NEXT]]):.3f}")
    cpu = {}
    for c in (NB, NEXT):
        v = []
        for sd in seeds:
            f = os.path.join(RL.CACHE + "_cpu", f"seed{sd}_{c}.json")
            if os.path.exists(f):
                d = json.load(open(f))
                v.append((d.get("cpu_cum_s", [0])[-1] / 60, d.get("peak_rss_gb", np.nan)))
        cpu[c] = v
    if cpu[NB] and cpu[NEXT]:
        print(f"COST CPU per life NB {np.mean([a for a, _ in cpu[NB]]):.1f} min vs NEXT {np.mean([a for a, _ in cpu[NEXT]]):.1f}; "
              f"peak NB {np.nanmax([b for _, b in cpu[NB]]):.2f} GB vs NEXT {np.nanmax([b for _, b in cpu[NEXT]]):.2f}")
    adopt = verdict in ("배움", "느린 배움") and not down and ref_ok and bb_diff == 0
    print(f"DECISION: NB {verdict}, reliance {reliance}, harm {'none' if not down else down[:4]}, references "
          f"{'as expected' if ref_ok and bb_diff == 0 else 'NOT as expected'} -> "
          f"{'propose: the branch maker joins the learning device; next D89' if adopt else 'nothing becomes a default'}")
    print("exit 0")
