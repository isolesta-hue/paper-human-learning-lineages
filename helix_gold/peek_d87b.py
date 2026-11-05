"""D87 section 6 premise peek (2026-10-26; a check, never a result; records only -- no outcome key, no test item is read).
User decision Q25 (10-26) "너가 추천하는대로 진행해줘": the next learning-device step is D87 section 6 -- MAKE new rule
branches from the record (the board's game record, 기보) instead of only choosing between two branches a human made
(once / until, carried / not, light / heavy). First target: finding 173 ("@d72next": the bell moment [BELL, picture, at(p)]
is followed at once by the verbless move [picture, from(p), to(p + up)], up turned with the room; for every bell pair three
bell-less pairs move to each of the other neighbours; the frozen D72 brain with the order device stayed at 0.079).

The candidate device (D87 section 6 point 1: re-use the board first -- the world model's books, which say "a motion word
moves a thing by this much, per room"): a RESIDUAL is a heard moment with one from and one to and no motion word (a move no
book explains). A residual's candidate CAUSES are the tokens of the moment right before it in the ordered record (lag 1,
when that moment holds exactly one "at" whose cell is the move's from -- the same thing) and the residual's own non-position
tokens (lag 0). Each residual gives its move (to - from - shift, the books' measure) times the room's sign (the context
book's +1 / -1; "+wmctx" is in the brain). A candidate becomes a NEW BRANCH ("this token moves the thing by d, one moment
later" -- a book entry with a lag) when its most common move cluster is far above that cluster's share among all residuals:
binomial tail p < 0.01 / (number of candidates), Bonferroni (CLAUDE.md 실-4). Nothing here is about bells: any token, any
move, any of the two lags.

The peek (the finding-173 life NEXT, @d72next seed 0, cut after session K as peek_d85.py does) reports:
  (1) the record: residual moves, the share whose lag-1 moment holds the moved thing's "at" (world tables, and by the
      learner's own positions: mem[at] + shift_at within half a gap of mem[from]);
  (2) per bell word: residuals after it (k), the top cluster's share and base share, p, promoted or not, and the k at which
      it would first pass; the other candidates promoted (false branches);
  (3) whether the promoted branches explain the record: heard bell pairs whose next to-cell the branch lands on right;
  (4) residual moves in the heard material of other worlds (ascii, @d72chain, @ten, @sp, @d72cat; world tables only) --
      where a branch could be made at all.
Stops the plan (written before, as finding 176's rule): if the bell's residuals are not consistent after the room sign, or
the lag-1 pairing fails for most of them, or false branches outnumber the bells -- the device cannot measure what it means
to, and the design is redone before any pre-registration.
    python3 peek_d87b.py [K=15]"""
import math
import os
import pickle
import subprocess
import sys
import time

import torch

import run_long as RL
from integrated import build_world
from run_d72 import BASE_PARTS

K = int(sys.argv[1]) if len(sys.argv) > 1 else 15
cond = "both@ascii@d72next" + BASE_PARTS + "+epi"
rp = RL.resume_path(cond, 0)
if os.path.exists(rp):
    os.remove(rp)
t0 = time.time()
r = subprocess.run([sys.executable, "-c", f"import run_long as RL, torch; torch.set_num_threads(1); RL.life({cond!r}, 0)"],
                   env=dict(os.environ, RIE_RESUME_STOP=str(K)), capture_output=True, text=True)
st = pickle.load(open(rp, "rb"))
os.remove(rp)
me = st["vars"]["me"]
wm = me.model.wm
w = wm.learner.w
log = list(getattr(me, "order_log", []))
wm.refresh()
print(f"premise peek {cond} seed 0 after session {st['i'] + 1} (cut exit {r.returncode}, {time.time() - t0:.0f} s); "
      f"ordered record {len(log)} moments; context book on: {wm.context}")
kind = wm.kind_of
POS = {wm.k_at, wm.k_from, wm.k_to}
cell_of = {}
for tab in ("pos_at", "pos_from", "pos_to"):
    for p, t in getattr(w, tab).items():
        cell_of[int(t)] = tuple(p)
bells = [int(t) for t in getattr(w, "d72_words", [])]


def binom_tail(m, n, p0):
    p0 = min(max(p0, 1e-9), 1 - 1e-9)
    return sum(math.comb(n, i) * p0 ** i * (1 - p0) ** (n - i) for i in range(m, n + 1))


res = []
pair_true = pair_mem = 0
for t in range(1, len(log)):
    s = [int(x) for x in log[t]]
    ks = kind[s]
    fr = [x for x, k in zip(s, ks) if k == wm.k_from]
    to = [x for x, k in zip(s, ks) if k == wm.k_to]
    if len(fr) != 1 or len(to) != 1 or any(k == wm.k_verb for k in ks):
        continue
    prev = [int(x) for x in log[t - 1]]
    ats = [x for x in prev if kind[x] == wm.k_at]
    ok_true = len(ats) == 1 and cell_of.get(ats[0]) == cell_of.get(fr[0])
    ok_mem = len(ats) == 1 and float((wm.mem[ats[0]] + wm.shift_at - wm.mem[fr[0]]).norm()) < wm.half_gap
    pair_true += ok_true
    pair_mem += ok_mem
    rooms = {int(wm.place[x]) for x in s if wm.place[x] >= 0}
    d = (wm.mem[to[0]] - wm.mem[fr[0]] - wm.shift) * (wm.room_sign(rooms) if wm.context else 1.0)
    causes = [("lag0", x) for x in s if kind[x] not in POS] + ([("lag1", x) for x in prev if kind[x] not in POS] if ok_mem else [])
    res.append({"t": t, "d": d, "causes": causes, "prev": prev, "at": ats[0] if ats else None, "to": to[0], "rooms": rooms,
                "bell": next((b for b in bells if b in prev), None)})
print(f"(1) residual moves (one from, one to, no motion word): {len(res)}; lag-1 moment holds the thing's at: "
      f"{pair_true} by the world tables, {pair_mem} by the learner's own positions")
cl = []                                             # global move clusters (the books' half-gap rule)
for x in res:
    for j, c in enumerate(cl):
        if float((c[0] - x["d"]).norm()) < wm.half_gap:
            c[1] += 1
            x["cl"] = j
            break
    else:
        cl.append([x["d"].clone(), 1])
        x["cl"] = len(cl) - 1
tot = len(res)
print(f"    move clusters after the room sign: {[c[1] for c in cl]} (base shares {[round(c[1] / max(tot, 1), 3) for c in cl]})")
cand = {}
for x in res:
    for c in set(x["causes"]):
        cand.setdefault(c, []).append(x["cl"])
alpha = 0.01 / max(len(cand), 1)
promoted = {}
for c, cls in cand.items():
    top = max(set(cls), key=cls.count)
    m, n = cls.count(top), len(cls)
    p = binom_tail(m, n, cl[top][1] / tot)
    if p < alpha:
        promoted[c] = (top, m, n, p)
print(f"(2) candidates {len(cand)}, Bonferroni alpha {alpha:.2e}; promoted {len(promoted)}")
for j, b in enumerate(bells):
    for lag in ("lag1", "lag0"):
        cls = cand.get((lag, b), [])
        if not cls:
            print(f"    bell{j} {lag}: no residual")
            continue
        top = max(set(cls), key=cls.count)
        m, n = cls.count(top), len(cls)
        p0 = cl[top][1] / tot
        first = next((k for k in range(1, n + 1) if binom_tail(cls[:k].count(top), k, p0) < alpha), None)
        print(f"    bell{j} {lag}: k {n}, top cluster {top} {m}/{n} (base {p0:.3f}), p {binom_tail(m, n, p0):.2e}, "
              f"promoted {(lag, b) in promoted}, first passes at k = {first}")
false = [(c, v) for c, v in promoted.items() if c[1] not in bells]
print(f"    false branches (promoted, not a bell): {len(false)} " +
      str([(c[0], w.names[c[1]] if hasattr(w, 'names') else c[1], f'{v[1]}/{v[2]}') for c, v in false][:10]))
right = n_b = 0
for x in res:
    hit = [c for c in x["causes"] if c in promoted and c[0] == "lag1"]
    if not hit or x["at"] is None:
        continue
    top, m, n, p = max((promoted[c] for c in hit), key=lambda v: v[1])
    sign = wm.room_sign(x["rooms"]) if wm.context else 1.0
    j = wm.land(wm.mem[x["at"]] + wm.shift_at + cl[top][0] * sign)
    n_b += 1
    right += j == x["to"]
print(f"(3) residuals with a promoted lag-1 cause: {n_b}; the branch lands on the heard next cell: {right}")
print("(4) residual moves in the heard material of other worlds (seed 0, world tables)")
for name in ("ascii", "ascii-d72chain", "ascii-d72cat", "ascii-ten", "ascii-sp", "ascii-d72next"):
    w2 = build_world(name, 0)
    k2 = list(w2.kinds)
    kf, kt, kv = k2.index("from"), k2.index("to"), k2.index("verb")
    n = 0
    for cat in w2.categories:
        for _, s, _ in cat.get("heard", []):
            kk = [int(w2.kind_of[x]) for x in s]
            n += kk.count(kf) == 1 and kk.count(kt) == 1 and kv not in kk
    print(f"    {name}: {n}")
