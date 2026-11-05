"""D94 (a), the "when" probe (2026-10-27; LEDGER D94; the user's question 10-27 "물리적 상황 이외에도 언어를 다룰때 기억한 각
단어에 시간 변수 t를 삽입해 보는 것도 한번 시도해보는게 좋을까?" and decision "응, 추천대로 진행해줘.") -- a DIAGNOSIS part,
never adopted by itself, records only (it never feeds the learner): the language twin of D93 (a)'s relation probe, on the
"@when" world (W4, stage-1 criterion 7 "when", finding 152: the body at chance, no part answers EONJE).
The question "[X GA] to(p) EONJE" (when did X go to p?) after a story of n clauses joined by GO. The body's own tracking part
(worldmodel.track_state, "+track": it follows a multi-moment story moment by moment and answers EODI, "where") already holds
the story's STATE OVER TIME; it throws the moment number away. The probe keeps it -- the story time t (D47, the user's
temporary time axis of 10-13): for k = 1..n it asks the tracker where X stands after the first k clauses ("[X GA] EODI" on
the story cut there) and stamps the first k at which X stands on p -- the moment X arrived (X's start and its two arrival
cells differ, so the first is the arrival). The label is learned, not given: the table t -> moment word (CHEOTJJAE ..
NETJJAE) is the majority over the heard "when" sentences of the learner's own record (each heard story's t, its told word),
as the count part learns count -> number word (learn_numbers). An item is answered with table[t] among the story's moment
words; no t or no table entry -> the probe is silent and the brain's own answer stands. Readings:
  "brain"   the body's answer (the whole brain, as the W4 keys: the moment word scoring strictly highest; a tie = wrong);
  "tstamp"  the brain + the probe;
  "tshuf"   the shuffle control (CLAUDE.md 실-2 (다)): the same, with every story's moment numbers permuted (one random
            permutation of 1..n per story, the same in the table and in the answer -- seeded by the story's own tokens):
            the time order is gone, the tracker and the table stay.
Also recorded: "speaks" (the share answered by the probe), "t right" (the share of items whose stamped t is the true
moment -- the tracker's following plus the stamp; a diagnosis of the "where" side), "table right" (the share of t = 1..4
whose learned word is the true ordinal), "d94pick" (the shares answered with candidate q -- 실-8 (4)).
    keys: "d94 when to[ two| three| four] brain|tstamp|tshuf", "... speaks", "d94 t right", "d94 table right",
          "d94pick when to <reading> c<q>", "d94 n"."""
import numpy as np
import torch
import torch.nn.functional as F


def split(sent, go):
    """(the story's clauses, the question) of a sentence whose clauses are joined by GO"""
    moments, cur = [], []
    for x in sent:
        if x == go:
            moments.append(cur)
            cur = []
        else:
            cur.append(x)
    return moments, cur


def arrival_t(wm, w, sent):
    """the first moment k (1..n) after which the body's tracker puts the asked object on the asked cell; None if it cannot
    tell. sent: the story + "[X GA] to(p) EONJE" (no answer word)."""
    go = int(w.go)
    story, q = split([int(x) for x in sent], go)
    names = [x for x in q if wm.kind_of[x] == wm.k_name]
    cells = [x for x in q if wm.kind_of[x] == wm.k_to]
    if len(names) != 1 or len(cells) != 1 or not story:
        return None
    ga, eodi = int(w.particle_of["GA"]), int(w.eodi)
    rooms = {int(wm.place[x]) for x in sent if wm.place[x] >= 0}
    for k in range(1, len(story) + 1):
        ws = [x for m in story[:k] for x in m + [go]] + [names[0], ga, eodi]
        res = wm.track_state(ws, rooms)
        if res is None or isinstance(res[0], str):
            continue
        if wm.land(res[0]) == cells[0]:
            return k
    return None


def shuf_t(t, sent, n, seed):
    """the shuffle control's moment number: a permutation of 1..n drawn from the story's own tokens"""
    perm = np.random.default_rng([94_000 + seed] + [int(x) for x in sent]).permutation(n)
    return int(perm[t - 1]) + 1


def n_moments(w, sent):
    return len(split([int(x) for x in sent], int(w.go))[0])


def learn_table(wm, w, log, seed, shuf):
    """t -> moment word, the majority over the heard "when" sentences of the record (their told word last)"""
    eon, mws = int(w.when_q), [int(x) for x in w.moment_words]
    votes = {}
    for sent in log:
        sent = [int(x) for x in sent]
        if eon not in sent or sent[-1] not in mws:
            continue
        t = arrival_t(wm, w, sent[:-1])
        if t is None:
            continue
        if shuf:
            t = shuf_t(t, sent[:-1], n_moments(w, sent[:-1]), seed)
        d = votes.setdefault(t, {})
        d[sent[-1]] = d.get(sent[-1], 0) + 1
    return {t: max(d, key=d.get) for t, d in votes.items()}


def d94_keys(me, w, seen, seed=0):
    """records only: the brain's choice and the probe's two readings on every "when to" item of the rooms met."""
    import lab2 as L_
    items = [(k_, s_, a_) for c in seen for k_, s_, a_ in w.categories[c].get("when", []) if k_.startswith("when to ")]
    wm = getattr(me.model, "wm", None)
    out = {}
    if not items or wm is None or not hasattr(wm, "track_state"):
        return out
    # the world model tallies every question it answers (D83's records, Q26's branch rows): this measurement must not show
    saved = {a: getattr(wm, a) for a in ("use_count", "branch_rows") if hasattr(wm, a)}
    saved = {a: (dict(v) if isinstance(v, dict) else v) for a, v in saved.items()}
    cx_, _ = L_.items_tensor([(s_, a_[0]) for _, s_, a_ in items])
    with torch.no_grad():
        lp_ = F.log_softmax(me.model.complete(cx_), dim=1)
    for a, v in saved.items():
        setattr(wm, a, v)
    brain = []
    for r_, (_, _, a_) in enumerate(items):
        sc = lp_[r_, torch.tensor(a_)]
        brain.append(int(sc.argmax()) if int((sc == sc.max()).sum()) == 1 else -1)
    log = getattr(me, "order_log", [])
    mws = [int(x) for x in w.moment_words]
    ts = [arrival_t(wm, w, s_) for _, s_, _ in items]
    truth = [mws.index(int(a_[0])) + 1 for _, _, a_ in items]
    readings = {"brain": brain}
    for name, shuf in (("tstamp", False), ("tshuf", True)):
        tab = learn_table(wm, w, log, seed, shuf)
        ch, spoke = [], []
        for j, ((_, s_, a_), t) in enumerate(zip(items, ts)):
            a = None
            if t is not None:
                tt = shuf_t(t, s_, len(a_), seed) if shuf else t
                word = tab.get(tt)
                if word is not None and word in [int(x) for x in a_]:
                    a = [int(x) for x in a_].index(word)
            spoke.append(a is not None)
            ch.append(brain[j] if a is None else a)
        readings[name] = ch
        readings[name + " speaks"] = spoke
        if not shuf:
            out["d94 table right"] = float(np.mean([tab.get(k) == mws[k - 1] for k in range(1, 5)]))
            out["d94 table size"] = float(len(tab))
    out["d94 t right"] = float(np.mean([t == tr for t, tr in zip(ts, truth)]))
    out["d94 t found"] = float(np.mean([t is not None for t in ts]))
    for kind in ("when to", "when to two", "when to three", "when to four"):
        sel = [j for j, (k_, _, _) in enumerate(items) if k_ == kind or kind == "when to"]
        if not sel:
            continue
        for name, ch in readings.items():
            if name.endswith(" speaks"):
                out[f"d94 {kind} {name}"] = float(np.mean([ch[j] for j in sel]))
                continue
            out[f"d94 {kind} {name}"] = float(np.mean([ch[j] == 0 for j in sel]))
            if kind == "when to":
                for q in (1, 2, 3):
                    out[f"d94pick {kind} {name} c{q}"] = float(np.mean([ch[j] == q for j in sel]))
        out[f"d94 {kind} n"] = float(len(sel))
    return out
