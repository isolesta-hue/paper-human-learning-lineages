"""D89 premise peek (2026-10-26; a check, never a result; records only -- no outcome key and no test item's answer is read).
The user (10-26): "응, 추천대로 D87 6절 다음에 D89로 진행해줘." -- after D87 section 6 (finding 179: the branch maker made the
two densest bells' branches from heard pairs alone; the two sparsest bells, heard 6 and 3 times in a life, stayed below the
pass count), D89: PLAY -- does Dami learn the new rule sooner by trying things in the world itself, choosing what to try,
than by hearing the same number of extra moments? Principle borrowed (CLAUDE.md 설-8; 설-11: principles only, no text) from
Cloos et al. 2026 ("Is this machine playing?", arXiv 2610.07130: agents left to play found a hidden rule by acting) and
from children's exploratory play, which rises when the evidence is confounded (Schulz & Bonawitz 2007).

The planned channel (the design's premises, checked here before the pre-registration is written): in each bell room met
(a room where the world's next-moment rule lives -- one with a "d72-heard" moment), after the room's heard material, Dami
makes N_ACT = 2 moments [token, thing, at(p)] -- the token chosen by Dami, the thing one of the room's pictures, p an inner
cell (all four neighbours on the grid) where none of the room's test items asks -- and the world answers with its own next
moment [thing, from(p), to(q)] + other pictures: q is one up (turned with the room) when the token is a bell, else one of
the three other neighbours (the world's contrast rule: no bell, no "up"). PLAY chooses the token = the branch maker's most
promising UNDECIDED lag-1 candidate (smallest binomial p among those not promoted; ties at random): "try the hunch that is
closest to a rule".

The peek (the NB life of finding 179 -- NEXT + "+branch" -- seed 0, cut after session 15 of 16; and world tables) reports:
  (1) world: play rooms per life; play cells per room; each bell's density, k at END and the session it is first heard;
  (2) the chooser's premise at every choice point of the NB record (the record right after each bell room's heard
      material, as PLAY would see it before any act of its own; the room signs from the books at the cut -- an
      approximation, the signs are majority votes over the room's motion words): the undecided lag-1 candidates; is the
      most promising one a heard bell? -- over all choice points, and over those where some undecided bell already has
      >= 2 residuals; and the bells' share among the undecided lag-1 candidates (what a uniform chooser would ring);
  (3) the pass count: the smallest number k of all-up residuals with p0^k < 0.01 / candidates, at the record's up share
      p0; and when the acts add A residuals (A = 23 x N_ACT) that are all up (every act a bell ring: p0 rises) or all
      another direction (every act a picture: p0 falls) -- the base share moves with the acts (a side effect of the
      device's rule, unchanged in D89);
  (4) HEAR's draw (world tables): the expected extra bell moments per bell when each bell room adds N_ACT natural pairs
      of its own kind (one of the room's recipes uniformly -- for each bell heard in the room, one bell pair and three
      contrast pairs, as the world built the room).
(Edition 2 of the peek, before any output of edition 1 beyond (1): edition 1 cut the life after its 16th session, but no
state is written after the last session (the life is cached at once), so the cut could not hold; cut after 15 sessions as
peek_d87b.py -- the choice points of the last session are not read.)
Stops the plan (written before it runs): (S1) a bell room with no play cell -- the world cannot answer without touching a
test; (S2) at the choice points where an undecided bell has >= 2 residuals, the most promising candidate is a bell in fewer
than half -- the chooser's ranking is noise there; either way the design is redone before any pre-registration. Reported,
not a stop: (S3) a bell first heard so late that N_ACT acts per room cannot bring it to the pass count by END.
    python3 peek_d89.py"""
import math
import os
import pickle
import subprocess
import sys
import time

import numpy as np

import run_long as RL
from integrated import build_world
from run_d72 import BASE_PARTS

N_ACT = 2
cond = "both@ascii@d72next" + BASE_PARTS + "+epi+branch"
w = build_world("ascii-d72next", 0)
bells = [int(t) for t in w.d72_words]
pos_at = {int(t): tuple(p) for p, t in w.pos_at.items()}
rooms = [c for c in range(1, w.n_cat) if any(k_ == "d72-heard" for k_, _, _ in w.categories[c]["heard"])]
inner = [p for p in w.pos_at if max(abs(p[0]), abs(p[1])) <= 1]
print(f"premise peek D89, {cond} seed 0")
print(f"(1) bell rooms per life {len(rooms)} of {w.n_cat - 1}; acts per life {len(rooms) * N_ACT}; heard moments in all rooms "
      f"{sum(len(w.categories[c]['heard']) for c in range(w.n_cat))}")
free, act_in = [], {}
for c in rooms:
    asked = {pos_at[x] for _, s_, _ in w.categories[c]["d72"] for x in s_ if x in pos_at}
    free.append(len([p for p in inner if p not in asked]))
    act_in[c] = [b for b in bells if any(b in s_ for k_, s_, _ in w.categories[c]["heard"] if k_ == "d72-heard")]
print(f"    play cells per room (inner {len(inner)}, none asked by a test of the room): min {min(free)}, median "
      f"{int(np.median(free))}, max {max(free)} -> S1 {'STOP' if min(free) == 0 else 'ok'}")

rp = RL.resume_path(cond, 0)
if os.path.exists(rp):
    os.remove(rp)
t0 = time.time()
r = subprocess.run([sys.executable, "-c", f"import run_long as RL, torch; torch.set_num_threads(1); RL.life({cond!r}, 0)"],
                   env=dict(os.environ, RIE_RESUME_STOP="15"), capture_output=True, text=True)
st = pickle.load(open(rp, "rb"))
os.remove(rp)
me, sessions, sents = st["vars"]["me"], st["vars"]["sessions"], st["vars"]["sents"]
wm = me.model.wm
log = list(me.order_log)
print(f"    the NB life cut after session {st['i'] + 1} (exit {r.returncode}, {time.time() - t0:.0f} s); ordered record "
      f"{len(log)} moments")
first = {}
for i, cs in enumerate(sessions):
    for c in cs:
        for j, b in enumerate(bells):
            if b in act_in.get(c, []) and j not in first:
                first[j] = i
for j, b in enumerate(bells):
    k_end = sum(b in s_ for c in rooms for k_, s_, _ in w.categories[c]["heard"] if k_ == "d72-heard")
    print(f"    bell{j}: density {w.d72_dens[j]}, k at END {k_end}, first heard in session {first.get(j)}")

# (2) the choice points: the record right after each bell room's heard material
points, t = [], 0
for i, cs in enumerate(sessions[:st["i"] + 1]):
    for c in cs:
        t += len(sents[c])
        if c in rooms:
            points.append((i, c, t))
assert t == len(log), (t, len(log))
keep = me.order_log
top_bell, n_pts, top_bell2, n_pts2, share = 0.0, 0, 0.0, 0, []
rows = []
try:
    for i, c, t in points:
        me.order_log = log[:t]
        wm.branch_key = None
        wm.learn_branches()
        und = {x: v for (lag, x), v in wm.branch_cand.items() if lag == "lag1" and (lag, x) not in wm.branch_books}
        if not und:
            rows.append((i, c, None))
            continue
        best = min(v[0] for v in und.values())
        tied = [x for x, v in und.items() if v[0] == best]
        hb = sum(x in bells for x in tied) / len(tied)
        top_bell += hb
        n_pts += 1
        share.append(sum(x in bells for x in und) / len(und))
        bells_und = {x: v for x, v in und.items() if x in bells}
        if any(v[2] >= 2 for v in bells_und.values()):
            top_bell2 += hb
            n_pts2 += 1
        made = [j for j, b in enumerate(bells) if ("lag1", b) in wm.branch_books]
        rows.append((i, c, f"best p {best:.2e} tied {len(tied)} bell share of top {hb:.2f}; undecided {len(und)} "
                           f"(bells {[(bells.index(x), v[2], f'{v[0]:.1e}') for x, v in bells_und.items()]}); made {made}"))
finally:
    me.order_log = keep
    wm.branch_key = None
print(f"(2) choice points {len(points)}; the most promising undecided lag-1 candidate is a bell at "
      f"{top_bell:.1f} of {n_pts} ({top_bell / max(n_pts, 1):.2f}); where an undecided bell has >= 2 residuals: "
      f"{top_bell2:.1f} of {n_pts2} ({top_bell2 / max(n_pts2, 1):.2f}) -> S2 "
      f"{'STOP' if n_pts2 and top_bell2 / n_pts2 < 0.5 else 'ok'}")
print(f"    bells' share among the undecided lag-1 candidates (a uniform chooser's bell rate): mean "
      f"{np.mean(share):.3f}, min {min(share):.3f}, max {max(share):.3f}")
for i, c, txt in rows:
    print(f"    session {i} room {c}: {txt}")

# (3) the pass count
wm.learn_branches()
R, ncand = wm.branch_stats["residuals"], wm.branch_stats["candidates"]
U = sum(1 for c in rooms for k_, s_, _ in w.categories[c]["heard"] if k_ == "d72-heard" and any(b in s_ for b in bells))
alpha = 0.01 / ncand


def pass_k(p0):
    return next(k for k in range(1, 200) if p0 ** k < alpha)


A = len(rooms) * N_ACT
print(f"(3) residuals {R}, up residuals (bell pairs) {U}, candidates {ncand}, alpha {alpha:.2e}: pass count at p0 {U / R:.3f} "
      f"= {pass_k(U / R)}; acts all up (p0 {(U + A) / (R + A):.3f}) = {pass_k((U + A) / (R + A))}; acts all another "
      f"direction (p0 {U / (R + A):.3f}) = {pass_k(U / (R + A))}")
for j in range(len(bells)):
    k_end = sum(bells[j] in s_ for c in rooms for k_, s_, _ in w.categories[c]["heard"] if k_ == "d72-heard")
    left = sum(N_ACT for i, cs in enumerate(sessions) for c in cs if c in rooms and first.get(j) is not None
               and i >= first[j])
    need = max(0, pass_k((U + A) / (R + A)) - k_end)
    print(f"    bell{j}: acts left after its first hearing {left}, rings needed by END at the all-up share {need} -> "
          f"{'reachable' if left >= need else 'NOT reachable (S3)'}")

# (4) HEAR's expected extra bell moments
for j, b in enumerate(bells):
    e = sum(N_ACT * 0.25 / len(act_in[c]) for c in rooms if b in act_in[c])
    print(f"(4) HEAR, bell{j} (density {w.d72_dens[j]}): expected extra bell moments {e:.2f} (over {A} extra pairs)")
