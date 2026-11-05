"""D89 (2026-10-26; the user's decision 10-26 "응, 추천대로 D87 6절 다음에 D89로 진행해줘."; ledger D89; D89_DESIGN.md;
pre-registration run_d89.py): PLAY -- an action channel. Until now Dami only heard the world. Here, in each bell room it
meets (a room where the world's next-moment rule lives: one with a "d72-heard" moment of D72 subject 4), right after the
room's heard material, Dami makes N_ACT moments of its own and the world answers each with its true next moment. Principle
borrowed (CLAUDE.md 설-8; 설-11 -- principles only, no text): agents left to play found a hidden rule by acting (Cloos et al.
2026, "Is this machine playing?", arXiv 2610.07130); children's exploratory play rises when the evidence is confounded
(Schulz & Bonawitz 2007).

One act: Dami's moment [token, thing, at(p)] + 1-3 of the room's other pictures (the scene around it, drawn by the world as
it draws every moment's; never the token itself) -- the token chosen by Dami's chooser (below), the thing one of the room's
pictures (drawn at random), p the cell where the world has the thing: an inner cell (all four neighbours on the grid), and,
when the token is a bell, one where no test item of that bell asks in the room (the world keeps its tests unheard -- a
world-side choice, as the world built its tests on cells never heard with the bell). The world answers [thing, from(p),
to(q)] + 1-3 of the room's other pictures, the order shuffled as the world shuffles its own moments: q = one up (turned
with the room) when the token is a bell (the world's rule); otherwise one of the three other neighbours, uniformly (the
world's contrast: without a bell, no "up"). An act is thus of the same form as the world's own first moment of a pair. Both moments enter the room's material after its heard moments -- the life's
sentence list (heard and learned this session, reviewed later like any) and the room's list in the world, tagged
"d72-act" / "d72-answer", so the world's own count ("d72 k{j}", run_long.d72_keys) stays the world's.

The arms (the condition's flag; mode_of):
  "+play"      PLAY: the token = the branch maker's most promising UNDECIDED lag-1 candidate -- the smallest binomial p among
               the candidates not promoted (worldmodel.learn_branches, branch_cand), ties at random: "try the hunch that is
               closest to a rule". The chooser reads the record as it will be when the act enters it (the earlier
               sessions, this session's rooms so far, its own earlier acts); it reads no answer and no test.
  "+playrand"  acting without choosing: the token uniform among the same undecided lag-1 candidates.
  "+playshuf"  reference (CLAUDE.md 실-2 (다)): PLAY's chooser, but the world's answer ignores the token -- one up with the
               world's share of bell pairs (1/4), else one of the three other neighbours.
  "+hearmore"  equal passive experience: N_ACT more natural pairs of the room's own kind, drawn as the world draws its
               pairs -- one of the room's recipes uniformly (for each bell heard in the room: one bell pair and three
               contrast pairs, one to each other neighbour), a random picture, an inner cell (a bell pair's off the bell's
               test cells), tagged "d72-more".
  "+playnear"  Q29 (the user's decision 10-27: the play channel joins the general learning device as a METHOD-LAYER KNOB --
               how much to play -- moved by the branch maker's own candidate statistics, not by the body's answers): PLAY's
               chooser, but Dami acts only on a hunch NEAR the threshold -- an undecided lag-1 candidate whose binomial tail
               is below 1/2 (the evidence leans its way but has not crossed 0.01 / the number of candidates); with
               undecided candidates but none that near, the act is left idle ("play idle"). No new constant: the threshold
               is the branch maker's, 1/2 the point where the evidence leans neither way. D93_DESIGN.md 11.
Flag check (CLAUDE.md 실-6): "+play" is inside "+playrand", "+playshuf" and "+playnear" -- intended (all run the play
channel with another chooser / answer); mode_of tests the longer flags first.
Draws: the world's from default_rng([seed, session, room, act, 89_001]), Dami's from [..., 89_002] -- fixed per act, apart
from the life's own streams (rng, mrng, torch), so the arms differ only by what enters the record."""
import numpy as np

from data_ascii import FILL, HALF, N_FAMILY, VERBS

N_ACT = 2
UP, OTHER = 1, (0, 2, 3)                            # data_ascii subject 4: "rises" (one up) and the three other neighbours
UP_SHARE = 0.25                                     # "+playshuf": the world's share of bell pairs (one in four)


def mode_of(cond):
    """the D89 arm named in a condition, or None."""
    for flag, m in (("+hearmore", "hear"), ("+playrand", "rand"), ("+playshuf", "shuf"), ("+playnear", "near"),
                    ("+play", "play")):
        if flag in cond:
            return m
    return None


def move(p, k, flipped):
    """data_ascii's move (the motion word k's step, turned with the room)."""
    d = VERBS[k][1]
    r = 2 if flipped is True else 0 if flipped is False else int(flipped)
    for _ in range(r):
        d = (-d[1], d[0])
    return (p[0] + d[0], p[1] + d[1])


def inside(p):
    return max(abs(p[0]), abs(p[1])) <= HALF


def bell_rooms(w):
    """the rooms where the world's next-moment rule lives (a bell moment in the room's own material)."""
    return [c for c in range(1, w.n_cat) if any(k_ == "d72-heard" for k_, _, _ in w.categories[c]["heard"])]


def room_bells(w, c):
    """the bells the world says in room c (its own material, in the world's bell order)."""
    return [int(b) for b in w.d72_words
            if any(int(b) in s_ for k_, s_, _ in w.categories[c]["heard"] if k_ == "d72-heard")]


def cell(w, c, bell, g):
    """where the world has the thing: an inner cell; for a bell, one where no test item of that bell asks in the room."""
    pos_at = {int(t): tuple(p) for p, t in w.pos_at.items()}
    asked = set()
    if bell is not None:
        asked = {pos_at[x] for _, s_, _ in w.categories[c].get("d72", []) if bell in s_ for x in s_ if x in pos_at}
    cells = sorted(p for p in w.pos_at if all(inside(move(p, k, False)) for k in range(4)) and p not in asked)
    return cells[int(g.integers(len(cells)))] if cells else None


def others(objs_, o, g, not_=None):
    """1-3 of the room's other pictures (the world's fill; never not_)."""
    pool = [int(x) for i_, ob in enumerate(objs_) if i_ != o for x in ob[1:] if int(x) != not_]
    return [int(x) for x in g.choice(pool, int(g.integers(FILL[0], FILL[1] + 1)), replace=False)]


def shuffled(s_, g):
    return [int(s_[i]) for i in g.permutation(len(s_))]


def answer(w, c, token, o, p, g, shuf=False):
    """the world's next moment after [token, thing o, at(p)] in room c: (moment, the "to" token)."""
    cat = w.categories[c]
    fl, objs_ = cat["flipped"], cat["objects"]
    if shuf:
        k = UP if g.random() < UP_SHARE else OTHER[int(g.integers(len(OTHER)))]
    else:
        k = UP if token in {int(b) for b in w.d72_words} else OTHER[int(g.integers(len(OTHER)))]
    q = int(w.pos_to[move(p, k, fl)])
    return shuffled([int(objs_[o][1]), int(w.pos_from[p]), q] + others(objs_, o, g), g), q


def natural_pair(w, c, g):
    """"+hearmore": one more pair of the room's own kind, drawn as the world draws its pairs."""
    cat = w.categories[c]
    fl, objs_ = cat["flipped"], cat["objects"]
    bells = room_bells(w, c)
    recipes = [(b, UP) for b in bells] + [(None, k) for b in bells for k in OTHER]
    b, k = recipes[int(g.integers(len(recipes)))]
    o = int(g.integers(N_FAMILY))
    p = cell(w, c, b, g)
    q = int(w.pos_to[move(p, k, fl)])
    first = shuffled(([b] if b is not None else []) + [int(objs_[o][1]), int(w.pos_at[p])] + others(objs_, o, g), g)
    second = shuffled([int(objs_[o][1]), int(w.pos_from[p]), q] + others(objs_, o, g), g)
    return [("d72-more", first, []), ("d72-more", second, [q])], b


def choose(me, pending, mode, d):
    """Dami's token: the branch maker's undecided lag-1 candidates on the record as it will be (the life's record so far +
    this session's moments before the act); PLAY / "+playshuf" the smallest p (ties at random), "+playrand" uniform,
    "+playnear" the smallest p among those with p < 1/2 (none: (None, the number undecided) -- the act idles).
    The world model's own cache is cleared after (its key named the record with the pending moments)."""
    wm = me.model.wm
    keep = me.order_log
    me.order_log = keep + pending
    try:
        wm.branch_key = None
        wm.learn_branches()
        und = {x: v for (lag, x), v in wm.branch_cand.items() if lag == "lag1" and (lag, x) not in wm.branch_books}
    finally:
        me.order_log = keep
        wm.branch_key = None
    if not und:
        return None, 0
    n_all = len(und)
    if mode == "near":                              # Q29: only a hunch near the threshold (tail below 1/2); none -> idle
        und = {x: v for x, v in und.items() if v[0] < 0.5}
        if not und:
            return None, n_all
    toks = sorted(und)
    if mode == "rand":
        return toks[int(d.integers(len(toks)))], n_all
    best = min(und[x][0] for x in toks)
    tied = [x for x in toks if und[x][0] == best]
    return tied[int(d.integers(len(tied)))], n_all


def session(me, w, sents, new_cats, mode, seed, i):
    """D89: the acts (or the more heard pairs) of session i, appended after each bell room's heard material in the room's
    list in the world and in the life's sentence list; returns this session's record (counts, not cumulative)."""
    bells = [int(b) for b in w.d72_words]
    rooms = set(bell_rooms(w))
    rec = {"play acts": 0.0, "play skipped": 0.0, "play up answers": 0.0, "play undecided": 0.0}
    if mode == "near":
        rec["play idle"] = 0.0
    rec.update({f"play bell{j}": 0.0 for j in range(len(bells))})
    pending = []
    for c in new_cats:
        pending += [list(s_) for s_ in sents[c]]
        if c not in rooms:
            continue
        objs_ = w.categories[c]["objects"]
        for a in range(N_ACT):
            g = np.random.default_rng([seed, i, c, a, 89_001])     # the world's draws
            d = np.random.default_rng([seed, i, c, a, 89_002])     # Dami's draws
            if mode == "hear":
                pair, b = natural_pair(w, c, g)
                q = pair[1][2][0]
            else:
                b, n_und = choose(me, pending, mode, d)
                if b is None:
                    rec["play idle" if n_und else "play skipped"] += 1
                    continue
                rec["play undecided"] += n_und
                o = int(d.integers(N_FAMILY))
                p = cell(w, c, b if b in bells else None, g)
                act = shuffled([b, int(objs_[o][1]), int(w.pos_at[p])] + others(objs_, o, g, not_=b), g)
                ans, q = answer(w, c, b, o, p, g, shuf=mode == "shuf")
                pair = [("d72-act", act, []), ("d72-answer", ans, [q])]
            fl = w.categories[c]["flipped"]
            frm = next(x for x in pair[1][1] if x in {int(t) for t in w.pos_from.values()})
            p_ = next(pp for pp, t in w.pos_from.items() if int(t) == frm)
            rec["play up answers"] += float(q == int(w.pos_to[move(p_, UP, fl)]))
            rec["play acts"] += 1
            if b in bells:
                rec[f"play bell{bells.index(b)}"] += 1
            w.categories[c]["heard"] = w.categories[c]["heard"] + pair
            sents[c] = sents[c] + [list(s_) for _, s_, _ in pair]
            pending += [list(s_) for _, s_, _ in pair]
    return rec
