"""D93 (a), the relation probe (2026-10-27; D93_DESIGN.md 10-1) -- a DIAGNOSIS part, never adopted by itself (the user's
conditional decision 10-27: if the time axis proves to be the missing piece, the structural change D18 / D47 comes
forward and its own design follows). It answers the relation world's items (data_ascii D72 subject 5) from the moves the
learner HEARD, read in one of two ways -- the same reader, two representations of time:
  "order"  the record as an order of moments (the lag between two moves = how many moments apart, 1..4): what a learner
           whose time is only the order of moments can see -- the same tick and the empty ticks are gone;
  "tick"   the record by the clock words heard with every moment ("@d72tick" only): the lag = the clock-reading
           difference, 0..3. The clock's order is itself learned from experience, not given: in every room the readings
           follow one another, so each clock word's most frequent next word is its successor; walking the successors from
           any word gives the circle.
The reader (the ideal reader of peek_d93.py made a part): every move heard is an event (thing word, its displacement in
the learner's own memory -- mem[to] - mem[from] - shift, the world model's convention -- and its time). For every
ordered pair of things (x, y) and lag, it counts the x moves followed by a y move at exactly that lag, and among them
the same way (cosine > 1/2) and the opposite way (cosine < -1/2), against y's base rate (per tick, or per moment) and,
for a way, a sixth of it (six unit directions); a relation is promoted when the binomial tail is below 0.01 / the number
of candidates (the branch maker's rule -- no new constant): "same", else "opposite", else "timing" (y moves then, any
way). An item (the asked thing y from cell r at a time, with the moves before it -- w.rel_prefix, heard or seen as the
test unfolds, Dami's acts marked) is answered by the promoted relation of smallest tail whose x moved exactly its lag
before: "same" -> the candidate cell most like r + x's way, "opposite" -> r - x's way, "timing" -> not "stay" (the first
moving candidate drawn at random -- the candidates' own order never chooses: the right cell is always the first, see
below); none -> the probe is silent and the brain's own answer stands. Records only: the probe never feeds the learner
(learning is the same with or without it), so both readings come from one life and are paired exactly.
  "tickshuf" the shuffle control (CLAUDE.md 실-2 (다)): "tick" with the clock words of every room permuted among the room's
           heard moments (one random permutation per room, the stream 93_000 + seed) before anything is learned from
           them -- the clock's order, the same tick and the gaps are all gone, the words and the reader stay.
The brain's answer (the D72 rule): the candidate scoring strictly highest, none (wrong) when the top ties -- an argmax
would hand a tie to the first candidate, which is always the right one. The simple baselines (실-2 (가)(나), on the same
items, from the heard moments' cells -- none reads a clock): "B0" the majority answer (the candidate cell that heard moves
from the asked cell went to most often, any thing), "B1" stay, "B2" the last move before the asked moment (its prefix)
copied from the asked thing's cell (the wall rule: a move out of the space goes the opposite way), "B3" its opposite,
"B4" the co-occurrence count (copied or opposed as the heard consecutive moments of that mover and the asked thing did
more often); no move in the prefix -> no answer (wrong).
(Fixed 10-27 before any judged life -- the premise look on seed 0 ran the first version: "timing" took the first moving
candidate, which in an observation item is the right one by construction, the brain's argmax took a tie's first, and the
shuffle permuted the readings once per life, which keeps "the same tick" -- itself time.)
    keys: "d93 <kind> brain|order|tick|tickshuf|B0..B4" (right share), "... <reading> speaks" (the probe),
          "d93pick <kind> <reading> c<q>" (the share answered with candidate q), "d93 rules <mode>" (+ " list")."""
import math
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn.functional as F

LAGS_ORDER = (1, 2, 3, 4)
LAGS_TICK = (0, 1, 2, 3)


def tail(k, n, p):
    """P(X >= k), X ~ Binomial(n, p)."""
    if k <= 0 or n <= 0:
        return 1.0
    p = min(max(p, 1e-12), 1 - 1e-12)
    return float(sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def clock_order(w, seqs):
    """the clock words' readings learned from the heard order (seqs: every room's clock words in hearing order):
    successor = the most frequent next distinct clock word."""
    if not getattr(w, "rel_ticks", None):
        return None
    nxt = defaultdict(Counter)
    for seq in seqs:
        seq = [k for k in seq if k is not None]
        for a, b in zip(seq, seq[1:]):
            if a != b:
                nxt[a][b] += 1
    if not nxt:
        return None
    start = w.rel_ticks[0]
    reading, cur = {}, start
    for i in range(len(w.rel_ticks)):
        if cur in reading or not nxt[cur]:
            break
        reading[cur] = i
        cur = nxt[cur].most_common(1)[0][0]
    return reading


class Probe:
    def __init__(self, w, memory, mode):
        self.w, self.mode = w, mode
        self.mem = memory
        self.things = set(w.d72_words)
        to3 = [t for (r, c), t in w.pos3.items() if r == "to"]
        fr3 = [t for (r, c), t in w.pos3.items() if r == "from"]
        self.shift = memory[to3].mean(0) - memory[fr3].mean(0)
        self.role = {t: r for (r, c), t in w.pos3.items()}
        self.ticks = set(w.rel_ticks or [])
        self.rules = {}

    def disp(self, f, q):
        return self.mem[q] - self.mem[f] - self.shift

    def parse(self, s_):
        """(thing, from, to, clock word) of a heard / asked moment (to None when asked)"""
        th = next((t for t in s_ if t in self.things), None)
        f = next((t for t in s_ if self.role.get(t) == "from"), None)
        q = next((t for t in s_ if self.role.get(t) == "to"), None)
        k = next((t for t in s_ if t in self.ticks), None)
        return th, f, q, k

    def fit(self, rooms, seed=0):
        rows = {}                                   # room -> its heard moments (thing, from, to, clock word)
        for c in rooms:
            rows[c] = [self.parse(s_) for k_, s_, _ in self.w.categories[c]["heard"] if k_ == "d72-heard"]
            rows[c] = [r_ for r_ in rows[c] if r_[0] is not None and r_[1] is not None and r_[2] is not None]
        if self.mode == "tickshuf":                 # the shuffle control: the clock words permuted among the moments
            rng = np.random.default_rng(93_000 + seed)
            for c in rooms:
                ks = [r_[3] for r_ in rows[c]]
                perm = rng.permutation(len(ks))
                rows[c] = [(th, f, q, ks[int(perm[i])]) for i, (th, f, q, _) in enumerate(rows[c])]
        self.reading = (clock_order(self.w, [[r_[3] for r_ in rows[c]] for c in rooms])
                        if self.mode in ("tick", "tickshuf") else None)
        if self.mode in ("tick", "tickshuf") and not self.reading:
            self.rules = {}
            return
        lags = LAGS_ORDER if self.mode == "order" else LAGS_TICK
        trials, hits = Counter(), Counter()
        moves, span = Counter(), 0
        for c in rooms:
            ev = []
            for th, f, q, k in rows[c]:
                if self.mode in ("tick", "tickshuf"):
                    if k not in self.reading:
                        continue
                    t = self.reading[k]
                else:
                    t = len(ev)
                ev.append((th, self.disp(f, q), t))
            if not ev:
                continue
            if self.mode in ("tick", "tickshuf"):   # unwrap the circle within the room (readings only go forward)
                un, last, off = [], ev[0][2], 0
                for th, d, t in ev:
                    if t < last:
                        off += len(self.w.rel_ticks)
                    last = t
                    un.append((th, d, t + off))
                ev = un
                span += ev[-1][2] - ev[0][2] + 1
            else:
                span += len(ev)
            for th, _, _ in ev:
                moves[th] += 1
            t_end = ev[-1][2]
            at = defaultdict(list)                  # (time, thing) -> the displacements of its moves then
            for th, d, t in ev:
                at[(t, th)].append(d)
            for i, (x, dx, tx) in enumerate(ev):
                for lag in lags:
                    if tx + lag > t_end:
                        continue
                    for y in self.things:
                        if y == x:
                            continue
                        trials[(x, y, lag)] += 1
                        if self.mode == "order":
                            later = [ev[i + lag][1]] if i + lag < len(ev) and ev[i + lag][0] == y else []
                        else:
                            later = at.get((tx + lag, y), [])
                        if later:
                            hits[(x, y, lag, "any")] += 1
                            cs = [float(F.cosine_similarity(dx, dy, dim=0)) for dy in later]
                            if max(cs) > 0.5:
                                hits[(x, y, lag, "same")] += 1
                            if min(cs) < -0.5:
                                hits[(x, y, lag, "opposite")] += 1
        n_cand = len(self.things) * (len(self.things) - 1) * len(lags) * 3
        thr = 0.01 / n_cand
        self.rules = {}
        for (x, y, lag), n in trials.items():
            p_any = moves[y] / max(span, 1)
            best = None
            for kind, p in (("same", p_any / 6), ("opposite", p_any / 6), ("timing", p_any)):
                key = (x, y, lag, "any" if kind == "timing" else kind)
                tl = tail(hits[key], n, p)
                if tl < thr:
                    best = (kind, tl)
                    break
            if best:
                self.rules[(x, y, lag)] = best

    def answer(self, item_s, cands, prefix, rng):
        """the chosen candidate index, or None (silent). prefix: (thing word, from, to, clock word, source); rng breaks
        ties and draws the moving candidate of a "timing" rule (the candidates' order never chooses)"""
        y, r, _, k = self.parse(item_s)
        if y is None or r is None or not self.rules:
            return None
        if self.mode in ("tick", "tickshuf"):
            if k not in self.reading:
                return None
            n_clock = len(self.w.rel_ticks)
            now = self.reading[k]
            timed = [(x, f, q, (now - self.reading[kk]) % n_clock) for x, f, q, kk, _ in prefix if kk in self.reading]
        else:
            timed = [(x, f, q, len(prefix) - i) for i, (x, f, q, kk, _) in enumerate(prefix)]
        fire = []
        for x, f, q, lag in timed:
            rule = self.rules.get((x, y, lag))
            if rule:
                fire.append((rule[1], rule[0], self.disp(f, q)))
        if not fire:
            return None
        _, kind, dx = min(fire, key=lambda z: z[0])
        stay = [i for i, c_ in enumerate(cands) if self.w.pos_of[c_] == self.w.pos_of[r]]
        moving = [i for i in range(len(cands)) if i not in stay and self.role.get(cands[i]) == "to"]
        if not moving:
            return None
        if kind == "timing":
            return int(rng.choice(moving))
        target = dx if kind == "same" else -dx
        sims = np.array([float(F.cosine_similarity(self.disp(r, cands[i]), target, dim=0)) for i in moving])
        best = [m for m, v in zip(moving, sims) if v >= sims.max() - 1e-9]
        return int(rng.choice(best))


def prefix_heard(w, c, item_idx):
    """the item's prefix as the learner had it: (thing word, from, to, clock word or None, source)"""
    cat = w.categories[c]
    out = []
    for t, x, f3, q3, why in w.rel_prefix.get((c, item_idx), []):
        k = w.rel_ticks[(cat["rel_clock0"] + t) % w.rel_clock] if w.rel_ticks else None
        out.append((w.rel_thing[x], w.pos3[("from", f3)], w.pos3[("to", q3)], k, "act" if why == "act" else "heard"))
    return out


def counts(w, rooms):
    """the simple baselines' statistics from the heard moments of the rooms met (cells, not the learner's memory):
    where moves from a cell went (any thing), and per ordered pair (x, y) of things heard in consecutive moments whether
    y's move copied x's way or opposed it"""
    to_of, pair = Counter(), Counter()
    for c in rooms:
        ev = w.categories[c]["rel_heard"]
        for t, x, f3, q3, _ in ev:
            to_of[(f3, q3)] += 1
        for (_, x, f1, q1, _), (_, y, f2, q2, _) in zip(ev, ev[1:]):
            d1 = tuple(b - a for a, b in zip(f1, q1))
            d2 = tuple(b - a for a, b in zip(f2, q2))
            if x != y and d1 == d2:
                pair[(x, y, "same")] += 1
            elif x != y and d1 == tuple(-a for a in d2):
                pair[(x, y, "opposite")] += 1
    return to_of, pair


def baseline(w, item_s, cands, pre, how, stats, rng):
    """the simple baselines' choice (index or -1): "B0" the cell moves from r went to most often (the majority answer;
    a tie drawn at random), "B1" stay, "B2" the prefix's last move copied, "B3" its opposite, "B4" copied or opposed as
    the heard consecutive moments of that mover and the asked thing did more often (copied on a tie)"""
    import rel3t as R3
    r = next((w.pos_of[t] for t in item_s if w.role_of.get(t) == "from"), None)
    cells = [w.pos_of[t] for t in cands]
    if how == "B0":
        n = np.array([stats[0][(r, q)] for q in cells], float)
        best = [i for i in range(len(cells)) if n[i] == n.max()]
        return int(rng.choice(best))
    if how == "B1":
        q = r
    else:
        if not pre:
            return -1
        _, x, f3, q3, _ = pre[-1]
        d = tuple(b - a for a, b in zip(f3, q3))
        if how == "B4":
            y = next(k for k, v in w.rel_thing.items() if v in item_s)
            how = "B2" if stats[1][(x, y, "same")] >= stats[1][(x, y, "opposite")] else "B3"
        d = d if how == "B2" else R3.neg(d)
        q = R3.add(r, d)
        if not R3.inside(q):                        # the world's wall rule
            q = R3.add(r, R3.neg(d))
    return cells.index(q) if q in cells else -1


def d93_keys(me, w, seen, seed=0):
    """records only: the brain's choice, the probe's readings and the simple baselines on every relation item of the
    rooms met."""
    import lab2 as L_
    rooms = [c for c in seen if w.categories[c].get("rel_heard") is not None]
    items = [(c, i, k_, s_, a_) for c in rooms for i, (k_, s_, a_) in enumerate(w.categories[c].get("d72", []))
             if k_.startswith("d72 rel ")]
    out = {}
    if not items:
        return out
    cx_, _ = L_.items_tensor([(s_, a_[0]) for _, _, _, s_, a_ in items])
    # the world model tallies every question it answers (D83's "use rows" records, Q26's branch rows): this extra
    # measurement must not show there (check_d93_records.out, first run: only those three tallies differed) -- kept, restored
    wm_ = getattr(me.model, "wm", None)
    saved = {a: getattr(wm_, a) for a in ("use_count", "branch_rows") if wm_ is not None and hasattr(wm_, a)}
    saved = {a: (dict(v) if isinstance(v, dict) else v) for a, v in saved.items()}
    with torch.no_grad():
        lp_ = F.log_softmax(me.model.complete(cx_), dim=1)
    for a, v in saved.items():
        setattr(wm_, a, v)
    sc = lp_.gather(1, torch.tensor([a_ for _, _, _, _, a_ in items]))
    top = sc.max(1).values
    brain = [int(sc[j].argmax()) if int((sc[j] == top[j]).sum()) == 1 else -1 for j in range(len(items))]
    readings = {"brain": brain}
    stats, rng0 = counts(w, rooms), np.random.default_rng(93_200 + seed)
    for how in ("B0", "B1", "B2", "B3", "B4"):
        readings[how] = [baseline(w, s_, a_, w.rel_prefix.get((c, i), []), how, stats, rng0)
                         for c, i, _, s_, a_ in items]
    mem = me.memory.detach()
    for mode in (("order", "tick", "tickshuf") if getattr(w, "rel_ticks", None) else ("order",)):
        pr = Probe(w, mem, mode)
        pr.fit(rooms, seed)
        rng = np.random.default_rng(93_100 + seed)
        ch, spoke = [], []
        for j, (c, i, k_, s_, a_) in enumerate(items):
            a = pr.answer(s_, a_, prefix_heard(w, c, i), rng)
            spoke.append(a is not None)
            ch.append(brain[j] if a is None else a)
        readings[mode] = ch
        readings[mode + " speaks"] = spoke
        out[f"d93 rules {mode}"] = float(len(pr.rules))
        out[f"d93 rules {mode} list"] = sorted([f"{w.names[x]}>{w.names[y]}@{lag}:{kind}"
                                                for (x, y, lag), (kind, _) in pr.rules.items()])
    kinds = sorted({k_ for _, _, k_, _, _ in items})
    for kind in kinds:
        sel = [j for j, it in enumerate(items) if it[2] == kind]
        short = kind[len("d72 rel "):]
        for name, ch in readings.items():
            if name.endswith(" speaks"):
                out[f"d93 {short} {name}"] = float(np.mean([ch[j] for j in sel]))
                continue
            out[f"d93 {short} {name}"] = float(np.mean([ch[j] == 0 for j in sel]))
            for q in (1, 2, 3):
                out[f"d93pick {short} {name} c{q}"] = float(np.mean([ch[j] == q for j in sel]))
        out[f"d93 {short} n"] = float(len(sel))
    return out
