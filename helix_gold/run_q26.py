"""Q26 confirmation (2026-10-26; written and fixed BEFORE any life of this check): the gate brain with finding 179's branch
maker, in the bell world.

The user (10-26): "1.너가 말한 추천을 전부 그렇게 진행해줘." -> Q26 closed: the branch maker ("+branch", finding 179) joins
the learning device's base brain -- the gate brain of finding 178 (every part on, "+useful+usepair"; the partner world
"@askback" where it applies -- it asks only Korean particle stories, none in @d72next). Integration (worldmodel.py,
regression check_q26_reg.out): (a) "branch" in GATED, graded and quieted like every part; (b) the answering copies pass
their branch rows to the original (the kind gate lets them through, finding 179 edition 2); (c) the gate also grades every
part on the ordered record's next-moment questions (worldmodel.next_items) -- without them the gate, which grades one
moment at a time, could never see a rule that acts across moments.

Conditions (seeds 0-2 -- "a few seeds", the recommendation the user approved; not a 10-seed stage):
  GA = "both@ascii@d72next" + every part (run_w7pilot BASE + FIT["ten"] + EXTRA["ten"]) + "+epi+useful+usepair"
  GB = GA + "+branch"
  NB = finding 179's frozen brain + "+branch" (cached) -- what the branch maker makes outside the gate brain
Readings (pre-registered):
  C1 (main) GB - GA, pooled END "d72 next" (the mean of the four "d72 next j"): expected above in all three seeds (3:0) by
     >= +0.20 (finding 179: NB - NEXT +0.461 from the two denser bells' branches).
  C2 the gate lets the branch speak: at END "use branch says in" > 0 and "use branch net" > 0 in all three GB lives;
     "branch bell made" (the record's branches) >= 2 as in NB; the session of each bell's first right item vs NB's.
  C3 harm (report at three seeds, no decision): GB - GA over every END key both carry except "d72...", "branch ...",
     "use ...": keys 3:0 down by >= 0.05.
  C4 GB vs NB (report): pooled END; which other parts speak in GB.
  SIGN (CLAUDE.md 실-8 (4) "틀리는 결", its first use; the "d72pick" record keys): for the bell items of GA and GB at END,
     the share of items whose strictly highest candidate is each wrong candidate (stay / the two other neighbours) beside
     the right one (up), the abstain share, and chance 0.25 -- absent (spread near chance), illusion (gathered on one wrong
     candidate, below chance), blocked (abstain), slow (right only late). Written with the result; judged only where two
     signs agree.
Expected before any life (check_q26_reg.out R5 -- GB seed 0 cut after session 8; not a decision rule): the gate graded
the branch as soon as its first bell branch was made (session 8: net +7 over 7 changed questions, speaking in 2 of 2
forms) and that bell's items went to 1.000; the context part (wmctx) had no record yet (the first phase's rooms are not
turned). A risk written now: in the turned rooms (the last phase) the branch answers right only when the context part
speaks in the same form (by its all-forms decision); if it stays quiet there, those rooms' bell items come out wrong.
DECISION (fixed here): C1 and C2 as expected and no C3 key 3:0 down by >= 0.05 -> the adoption is complete: the learning
  device's base brain becomes the gate brain + "+branch" (recorded; later learning-device tests use it); else the finding
  says which step failed (the gate's grade, the rows' passage, the record's questions) and the user is asked.
What it assumes: the bell world (D72 subject 4) and the frozen world-model books; the gate's rules as in findings 176-178
(+1 / 0 / -1 per question, a form's decision where the part changed something, the all-forms decision otherwise); the
record's next-moment question = learn_branches' pairing (one "at" on the move's from cell), answered over the arrival
cells; three seeds. Whether it helps in worlds unlike the test (실-1 (4)): nothing changes in worlds without verbless moves
(check_q26_reg.out R1-R3); the bell world is a D72 subject, not an exam-form world.
In-session decisions it enters (설-10): the gate's grade (what speaks) reads heard material only, as before; answers as
before (the brain).
    python3 run_q26.py [WORKERS=1]"""
import json
import os
import sys

import numpy as np

import run_long as RL
import run_w7pilot as P
from run_d72 import sign
from run_d72d import end_mean
from run_d89 import NB

GA = "both@ascii@d72next" + P.BASE + P.FIT["ten"] + P.EXTRA["ten"] + "+epi+useful+usepair"
GB = GA + "+branch"
SEEDS = [0, 1, 2]


def first_right(r, j, line=0.99):
    for i, s in enumerate(r):
        if s.get(f"d72 next {j}", 0) >= line:
            return i + 1
    return None


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    tasks = [(sd, c) for sd in SEEDS for c in (GA, GB)] + [(sd, NB) for sd in SEEDS]
    res = RL.map_lives(tasks, workers)
    if any(r is None for r in res):
        print(f"PIECE DEADLINE: {sum(r is not None for r in res)} of {len(res)} lives ready -- no table", flush=True)
        sys.exit(0)
    out = dict(zip(tasks, res))
    A = {c: [out[(sd, c)] for sd in SEEDS] for c in (GA, GB, NB)}
    print("=== Q26 confirmation: the gate brain with the branch maker in @d72next, seeds 0-2 ===")
    print("END pooled: " + " | ".join(f"{n} {[round(end_mean(r, 'next'), 3) for r in A[c]]}" for n, c in
                                      (("GA", GA), ("GB", GB), ("NB", NB))))
    d1 = [end_mean(a, "next") - end_mean(b, "next") for a, b in zip(A[GB], A[GA])]
    m1, p1_, n1_, _ = sign(d1)
    c1 = p1_ == 3 and min(d1) >= 0.20
    print(f"C1 GB - GA pooled END {[round(d, 3) for d in d1]} ({p1_}:{n1_}) -> {'as expected' if c1 else 'NOT as expected'}")
    c2 = True
    for sd, r in zip(SEEDS, A[GB]):
        e = r[-1]
        says, net, made = e.get("use branch says in", 0), e.get("use branch net", 0), e.get("branch bell made", 0)
        c2 &= says > 0 and net > 0 and made >= 2
        fr = [first_right(r, j) for j in range(4)]
        frn = [first_right(A[NB][SEEDS.index(sd)], j) for j in range(4)]
        print(f"C2 seed {sd}: use branch says in {says:.0f}/{e.get('use branch forms', 0):.0f}, net {net:.0f}, changed "
              f"{e.get('use branch changed', 0):.0f}, said rows {e.get('use branch said rows', 0):.0f}; branch bell made "
              f"{made:.0f}; first right session per bell GB {fr} vs NB {frn}")
    print(f"C2 -> {'as expected' if c2 else 'NOT as expected'}")
    keys = sorted(k for k in set(A[GB][0][-1]) & set(A[GA][0][-1]) if not k.startswith(("d72", "branch", "use "))
                  and isinstance(A[GB][0][-1][k], (int, float)))
    down = []
    for k in keys:
        d = [a[-1].get(k, np.nan) - b[-1].get(k, np.nan) for a, b in zip(A[GB], A[GA])]
        mm, pp, nn, _ = sign(d)
        if nn == 3 and mm <= -0.05:
            down.append((k, round(mm, 3)))
    print(f"C3 GB - GA over {len(keys)} END keys: 3:0 down by >= 0.05: {len(down)} {down[:8]}")
    e = A[GB][0][-1]
    print("C4 parts speaking in GB seed 0 (says in / forms): " + ", ".join(
        f"{k[4:-8]} {e[k]:.0f}/{e.get(k[:-8] + ' forms', 0):.0f}" for k in sorted(e) if k.startswith("use ") and
        k.endswith(" says in")))
    for n, c in (("GA", GA), ("GB", GB)):
        rows = []
        for j in range(4):
            v = [[r[-1].get(f"d72pick next {j} c{q}", np.nan) for q in range(1, 4)] for r in A[c]]
            ab = [r[-1].get(f"d72 next {j} abstain", np.nan) for r in A[c]]
            acc = [r[-1].get(f"d72 next {j}", np.nan) for r in A[c]]
            rows.append(f"bell{j} right {np.nanmean(acc):.2f} stay {np.nanmean([x[0] for x in v]):.2f} others "
                        f"{np.nanmean([x[1] for x in v]):.2f}/{np.nanmean([x[2] for x in v]):.2f} abstain {np.nanmean(ab):.2f}")
        print(f"SIGN {n} (chance 0.25 each): " + " | ".join(rows))
    cpu = {}
    for c in (GA, GB):
        v = []
        for sd in SEEDS:
            f = os.path.join(RL.CACHE + "_cpu", f"seed{sd}_{c}.json")
            if os.path.exists(f):
                d = json.load(open(f))
                v.append(d.get("cpu_cum_s", [0])[-1] / 60)
        cpu[c] = v
    if cpu[GA] and cpu[GB]:
        print(f"COST CPU per life GA {np.mean(cpu[GA]):.1f} min, GB {np.mean(cpu[GB]):.1f} min")
    ok = c1 and c2 and not down
    print(f"DECISION: {'adoption complete -- the base brain becomes the gate brain + +branch' if ok else 'report and ask'}")
    print("exit 0")
