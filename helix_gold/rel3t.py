"""D93 (2026-10-27): the relation world's simulator -- the world side only (no body, no tokens). D93_DESIGN.md section 3.

A room is a 3 x 3 x 3 space (cells -1..1 on each axis) and T ticks. Eight things play four hidden relations at once (the
top-down world of the user's question 10-27): every pair's own moves are spontaneous with a small share per tick, and
  cause    A -> B   B moves in A's direction LAG ticks after A moves (any move of A: spontaneous or done by Dami);
  corr     C ~ D    a hidden driver (never shown) moves C and D the same way in the same tick; neither moves the other;
  mutual   E <-> F  a spontaneous move of either makes the other move the opposite way one tick later (one bounce only --
                    a move the partner caused does not cause another);
  seq      G -> J   a timetable: G moves every PERIOD ticks from a random phase and J moves SEQ_LAG ticks after each
                    timetabled G move -- both from the timetable; J does not answer G's other moves, and J keeps the
                    timetable when G's move is blocked.
A move that would leave the space goes the opposite way (the world's wall rule). Several things may move in one tick.
Interventions (Dami's acts, D89's channel widened): act(t, thing, direction) moves the thing at tick t (its spontaneous
move of that tick, if any, is replaced); the world's rules then answer as they answer any move of that thing.
What it assumes (실-1 (3), the world side): 3 cells per axis, unit moves along the six axis directions, discrete ticks,
one relation per pair, fixed lags per world (LAG for the cause, 1 for the mutual bounce, SEQ_LAG for the timetable).
    python3 rel3t.py   (prints one room)"""
import numpy as np

DIRS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
THINGS = "ABCDEFGJ"
ROLE = {"A": ("cause", "B"), "C": ("corr", "D"), "E": ("mutual", "F"), "G": ("seq", "J")}
PAIRS = [("A", "B", "cause"), ("C", "D", "corr"), ("E", "F", "mutual"), ("G", "J", "seq")]


def add(p, d):
    return tuple(a + b for a, b in zip(p, d))


def inside(p):
    return all(-1 <= a <= 1 for a in p)


def neg(d):
    return tuple(-a for a in d)


class Room:
    """one room's world: run(T) gives the ticks; acts = {t: (thing, d)} are Dami's interventions."""

    def __init__(self, rng, lag=2, seq_lag=2, period=4, p_self=0.12, p_driver=0.15):
        self.rng, self.lag, self.seq_lag, self.period = rng, lag, seq_lag, period
        self.p_self, self.p_driver = p_self, p_driver
        self.pos = {x: tuple(int(v) for v in rng.integers(-1, 2, 3)) for x in THINGS}
        self.phase = int(rng.integers(period))
        self.pending = {}                             # tick -> list of (thing, d, why)

    def rand_dir(self):
        return DIRS[int(self.rng.integers(6))]

    def step(self, t, act=None, blocked=False):
        """one tick: a dict thing -> (from, to, why); why in {"self", "driver", "cause", "bounce", "table", "act"} (the
        record keeps it for the analysis only -- the learner hears the moves, never the why). act = (thing, d): Dami's
        intervention at this tick; blocked: the timetabled G move of this tick is suppressed (the seq test)."""
        moves = {}
        for thing, d, why in self.pending.pop(t, []):
            moves.setdefault(thing, (d, why))
        if (t - self.phase) % self.period == 0 and not blocked:
            moves.setdefault("G", (self.rand_dir(), "table"))
            self.pending.setdefault(t + self.seq_lag, []).append(("J", self.rand_dir(), "table"))
        if self.rng.random() < self.p_driver:          # the hidden driver: C and D together, the same way
            d = self.rand_dir()
            moves.setdefault("C", (d, "driver"))
            moves.setdefault("D", (d, "driver"))
        for x in THINGS:
            if x not in moves and x not in "J" and self.rng.random() < self.p_self:
                moves[x] = (self.rand_dir(), "self")
        if act is not None:
            x, d = act
            moves[x] = (d, "act")
        out = {}
        for x, (d, why) in moves.items():
            q = add(self.pos[x], d)
            if not inside(q):
                d = neg(d)
                q = add(self.pos[x], d)
            out[x] = (self.pos[x], q, why)
            self.pos[x] = q
            if x == "A":                              # cause: any move of A, LAG ticks later B the same way
                self.pending.setdefault(t + self.lag, []).append(("B", d, "cause"))
            if x in "EF" and why != "bounce":         # mutual: one bounce the opposite way
                self.pending.setdefault(t + 1, []).append(("F" if x == "E" else "E", neg(d), "bounce"))
        return out

    def run(self, T, acts=None, block=None, t0=0):
        """ticks t0 .. t0 + T - 1 (see step); acts = {t: (thing, d)}, block = ticks whose timetabled G move is suppressed."""
        acts, block = acts or {}, block or set()
        return [self.step(t, acts.get(t), t in block) for t in range(t0, t0 + T)]


if __name__ == "__main__":
    room = Room(np.random.default_rng(0))
    for t, out in enumerate(room.run(12)):
        print(t, {x: (f, q, w) for x, (f, q, w) in sorted(out.items())})
