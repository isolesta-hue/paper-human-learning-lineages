"""D49 first prototype: relation events on the distance between two tracks (D99) make the readings that "+grav" and
"+contain" were given (2026-11-02; D49_DESIGN.md sections 4, 6.3 and 7.4). Written before sealed exam v2: no life runs on it
before v2's answers are made, and nothing here changes the 11 modules exam_fingerprint.py reads, base_brain.py,
worldmodel.py or run_long.py -- the hook in run_long.py comes after v2, with its regression (CLAUDE.md 실-3).

WHAT THE GIVEN PARTS DO (worldmodel.py, read 11-01 / 11-02)
  +grav     a motion word either moves once, or repeats its book move until the next state would leave the world or come
            within half a gap of another object (track_state's "until it rests" loop). Which words repeat is learned
            (learn_until): every heard story with one motion word and a heard end scene is rolled twice -- once / until --
            and where exactly one reading lands on the scene, that reading gets the story's vote; a word repeats when
            "until" has strictly more votes.
  +contain  a thing put in relation p to another ("[A ga] at(r) [C ane]": A the subject, C the relatum) moves with C
            whenever C moves (attach[A] = C), or not. Which particles carry is learned (learn_rel) by the same two-reading
            vote (carried / not; carried when strictly more votes).
  A person wrote both readings of each pair. The slot -- one reading per word or particle, learned from the heard stories
  by the vote -- is the structure; the readings are given content (사람 몫 표 1-1, "쥐여 준 내용").

WHAT THE DEVICE DOES
  The readings are made from the basic operations (D102's table, D49_DESIGN.md 6.3): the distance d between two tracks,
  contact (d below the contact radius -- the half gap the parts already use), the sign of d's change (the one operation the
  parts lacked), the world's end, repeating a move, and moving one thing by another's move.
  Motion-word readings (MOVE_READINGS) -- how the word's book move is applied:
    once      one move;
    until:S   repeat the move as long as the NEXT state makes none of the events in S true; S a non-empty subset of
                edge  the next state is off the world (no "to" cell within its half gap): contact with the world's end;
                meet  the next state is within half a gap of another thing: contact;
                near  the next state is farther from the nearest other thing than the present state: d stops shrinking
                      (the closest approach -- the slope sign of D99);
              7 subsets, so 8 readings; +grav's "until" = until:edge+meet.
  Relation-particle readings (REL_READINGS) -- for subject A put in relation p to relatum C, who keeps the distance to whom:
    none    nobody follows;            follow  A follows C's moves (+contain's "carried");
    lead    C follows A's moves;       rigid   both: d(A, C) is kept whoever moves ("together" as an event on d).
  Vote -- the parts' vote, made general: every heard story the word (particle) can be read in is rolled once per reading;
  when some readings land on the heard scene and some do not, every landing reading gets one vote (approval; with two
  readings this is exactly the parts' vote). A word's reading = the most votes; ties go to the SIMPLER reading, the listing
  order (fewer events, fewer followers first: once, then until with one event, two, three; none, follow, lead, rigid) -- so
  with two readings a tie keeps once / none, as the parts do. A declared representative choice (설-1).
  Composition: with carry on, the things that follow the mover move with every step of a repeated move as well
  (worldmodel's repeat loop skips carrying -- D49_DESIGN.md 4, "지금 부품이 못 하는 곳"), and they are part of the moving
  body, not obstacles of its stop events. When the subject is placed elsewhere ("out of its relation"), the relatum stops
  following it too (lead / rigid).

MODES (install(wm, mode), right after worldmodel.WorldBooks(me) and its flags)
  "degen"  MOVE_READINGS -> (once, until:edge+meet), REL_READINGS -> (none, follow), carry off: the device's own code with
           the parts' two readings. It must reproduce the given parts exactly (T0: check_d49_dev.py K1 on stub inputs now;
           the lives' regression after v2).
  "full"   every reading, carry on.
  The device rides on the parts' slots: it changes how +grav and +contain read a word, so it acts only where "+grav" /
  "+contain" are on, and the gate's views (worldmodel.GATED "grav", "contain") turn it on and off with them; "+gravall" /
  "+containall" (the controls) read every word as until:edge+meet / follow, as before. Branches (deepcopy), the
  usefulness views and the gate's shadows keep the device's class.
  The parts' tables keep their meaning for the records (run_long's "grav falls repeats", "contain table right"):
  until_of[v] = (the reading of v is not once), rel_effect[p] = (A follows C: follow or rigid). The device's own tables:
  move_of, move_votes, rel_read, rel_votes.

INNATE / LEARNED / TIMING (설-4, 실-1 (6)): the events and the composition are innate structure (D49_DESIGN.md 3 (가));
which reading each word and particle has is learned content (나); the timing is the parts' (from the first session, read
again whenever the record grows).
THE PARTS' ORDER IS KEPT: the vote rolls the readings in the parts' order (once first; follow = "carried" first), because a
table not yet cached is filled inside the first forced roll-out (learn_rel inside learn_until's "once" roll, learn_until
inside learn_rel's "carried" roll) -- the degenerate mode must fill them the same way.
"""
import itertools

import worldmodel as WM

EVENTS = ("edge", "meet", "near")
UNTIL = tuple("until:" + "+".join(s) for n in (1, 2, 3) for s in itertools.combinations(EVENTS, n))
MOVE_READINGS = ("once",) + UNTIL
REL_READINGS = ("none", "follow", "lead", "rigid")
GIVEN_UNTIL = "until:edge+meet"
STOPS = {r: frozenset(r.split(":")[1].split("+")) for r in UNTIL}
LISTING = MOVE_READINGS + REL_READINGS          # the tie order (simpler first)
MODES = {"degen": (("once", GIVEN_UNTIL), ("none", "follow"), False),
         "full": (MOVE_READINGS, REL_READINGS, True)}
NEAR_TOL = 1e-6                                 # (x the half gap) a distance that grows by less than this is not growing


def pick(votes):
    """the reading with the most votes; ties -> the simpler (earlier in LISTING)."""
    return max(votes, key=lambda r: (votes[r], -LISTING.index(r)))


def rel_roll_order(readings):
    """the vote's roll order for relation readings: follow (the parts' "carried") first, then the listing order."""
    return tuple(sorted(readings, key=lambda r: (r != "follow", LISTING.index(r))))


def install(wm, mode):
    """turn a worldmodel.WorldBooks into the device's world model (mode "degen" or "full"); returns it."""
    if mode not in MODES:
        raise ValueError(f"unknown device mode {mode!r}")
    moves, rels, carry = MODES[mode]
    wm.__class__ = DistBooks
    wm.dev_mode, wm.dev_moves, wm.dev_rels, wm.dev_carry = mode, moves, rels, carry
    wm.move_of, wm.move_votes, wm.rel_read, wm.rel_votes = {}, {}, {}, {}
    wm.until_key, wm.rel_key = None, None       # (read again through the device's vote)
    return wm


class DistBooks(WM.WorldBooks):
    """worldmodel.WorldBooks whose +grav / +contain readings come from the device (module docstring)."""

    # ---- the readings -----------------------------------------------------------------------------------------------
    def move_reading(self, v):
        """how motion word v's book move is applied (a MOVE_READINGS name)."""
        if self._until_force is not None:
            return self._until_force
        if self.grav_all:
            return GIVEN_UNTIL
        if not self.grav:
            return "once"
        self.learn_until()
        return self.move_of.get(v, "once")

    def repeats(self, v):
        return self.move_reading(v) != "once"

    def rel_reading(self, p):
        """who follows whom in relation p (a REL_READINGS name). As the part's carries(): the table is read as cached --
        track_state brings it up to date (relation_particles) before any relation is read."""
        if self._rel_force is not None:
            return self._rel_force
        if self.contain_all:
            return "follow"
        if not self.contain:
            return "none"
        return self.rel_read.get(p, "none")

    def carries(self, p):
        return self.rel_reading(p) in ("follow", "rigid")

    # ---- the votes ----------------------------------------------------------------------------------------------------
    def learn_until(self):
        """per motion word, its reading: the heard stories with one motion word, rolled once per reading (approval vote)."""
        log = getattr(self.learner, "order_log", [])
        key = (len(log), self.n_rows)
        if key == self.until_key:
            return
        self.until_key = key
        readings = self.dev_moves
        votes = {}
        for sent in log:
            if self.go_tok not in sent or self.kind_of[sent[-1]] != self.k_to:
                continue
            vs = [x for x in sent if self.kind_of[x] == self.k_verb]
            if len(vs) != 1:
                continue
            rooms = {int(self.place[x]) for x in sent if self.place[x] >= 0}
            got = {}
            for f in readings:
                self._until_force = f
                res = self.track_state(list(sent[:-1]), rooms)
                got[f] = res is not None and self.land(res[0]) == sent[-1]
            self._until_force = None
            if any(got.values()) and not all(got.values()):
                d = votes.setdefault(vs[0], dict.fromkeys(readings, 0))
                for f in readings:
                    d[f] += int(got[f])
        self.move_votes = votes
        self.move_of = {v: pick(d) for v, d in votes.items()}
        self.until_of = {v: r != "once" for v, r in self.move_of.items()}

    def learn_rel(self):
        """the relation particles (as the part) and, per particle, its reading (approval vote over REL readings)."""
        log = getattr(self.learner, "order_log", [])
        key = (len(log), self.n_rows)
        if key == self.rel_key:
            return
        self.rel_key = key
        if self.start_particle is None or self.go_tok is None:
            self.rel_parts, self.rel_effect = set(), {}
            self.rel_read, self.rel_votes = {}, {}
            return
        cnt = {}
        for sent in log:
            if self.go_tok not in sent:
                continue
            ks = self.kind_of[sent]
            for i in range(1, len(sent)):
                if ks[i] == self.k_particle and ks[i - 1] == self.k_name and sent[i] not in (self.start_particle,
                                                                                            self.go_tok, self.eodi_tok):
                    cnt[sent[i]] = cnt.get(sent[i], 0) + 1
        self.mover_particle = max(cnt, key=cnt.get) if cnt else None
        self.rel_parts = {p for p in cnt if p != self.mover_particle}
        readings = self.dev_rels
        roll = rel_roll_order(readings)
        votes = {}
        for sent in log:
            if self.go_tok not in sent or self.kind_of[sent[-1]] != self.k_to:
                continue
            ps = [p for p in self.rel_parts if p in sent]
            if len(ps) != 1:
                continue
            rooms = {int(self.place[x]) for x in sent if self.place[x] >= 0}
            got = {}
            for f in roll:
                self._rel_force = f
                res = self.track_state(list(sent[:-1]), rooms)
                got[f] = res is not None and self.land(res[0]) == sent[-1]
            self._rel_force = None
            if any(got.values()) and not all(got.values()):
                d = votes.setdefault(ps[0], dict.fromkeys(readings, 0))
                for f in readings:
                    d[f] += int(got[f])
        self.rel_votes = votes
        self.rel_read = {p: pick(d) for p, d in votes.items()}
        self.rel_effect = {p: r in ("follow", "rigid") for p, r in self.rel_read.items()}

    # ---- the roll-out -------------------------------------------------------------------------------------------------
    def _stops(self, S, nxt, cur, state, body):
        """does the next state make an event of S true? (body: the moving things -- not obstacles)"""
        if "edge" in S and self.land(nxt) is None:
            return True
        others = [o for o in state if o not in body]
        if "meet" in S and any(float((nxt - state[o]).norm()) < self.half_gap for o in others):
            return True
        if "near" in S and others:
            o = min(others, key=lambda o_: float((cur - state[o_]).norm()))
            return float((nxt - state[o]).norm()) > float((cur - state[o]).norm()) + NEAR_TOL * self.half_gap
        return False

    @staticmethod
    def _followers(mv, attach, led, state):
        """the things that follow mv's moves: those carried by it (the part's attach), then those it leads."""
        fs = [o for o, h in attach.items() if h == mv and o in state]
        return fs + [o for o, h in led.items() if h == mv and o in state and o not in fs]

    def track_state(self, ws, rooms):
        """worldmodel.WorldBooks.track_state with the device's readings (marked "device"); identical otherwise."""
        self.learn_particles()
        if self.start_particle is None:
            return None
        moments, cur = [], []
        for x in ws:
            if x == self.go_tok:
                moments.append(cur)
                cur = []
            else:
                cur.append(x)
        moments.append(cur)
        q = moments[-1]
        names_q = [x for x in q if self.kind_of[x] == self.k_name]
        rel_parts = self.relation_particles()
        count_q = None                              # step 4+: "[C REL] Q" -- how many in relation REL to C?
        if self.eodi_tok not in q and len(names_q) == 1 and len(q) == 3 and q[0] == names_q[0] \
                and q[1] in rel_parts and self.kind_of[q[2]] == self.k_particle:
            count_q = (q[0], q[1])
        elif self.eodi_tok not in q or len(names_q) != 1:
            return None
        asked, state, steps, one, placed = (None if count_q else names_q[0]), {}, 0, None, set()
        attach = {}                                 # step 4+: object -> the object it is carried by
        led = {}                                    # device: object -> the object it follows by that one's relation
        rel_of = {}                                 # step 4+: object -> its latest (relatum, relation particle)
        for m in moments[:-1]:
            ks = self.kind_of[m]
            bound = {m[i]: m[i - 1] for i in range(1, len(m)) if ks[i] == self.k_particle and ks[i - 1] == self.k_name}
            lm = bound.get(self.start_particle)
            movers = [n for p, n in bound.items() if p != self.start_particle and p not in rel_parts]
            if len(movers) == 1:
                rels = rel_parts & set(bound)
                for p in rels:
                    rel_of[movers[0]] = (bound[p], p)
                    r = self.rel_reading(p)         # device: who follows whom
                    if r in ("follow", "rigid"):
                        attach[movers[0]] = bound[p]
                    if r in ("lead", "rigid"):
                        led[bound[p]] = movers[0]
                if not rels and any(k in (self.k_at, self.k_from) for k in ks):
                    rel_of.pop(movers[0], None)     # placed elsewhere: out of its relation
                    attach.pop(movers[0], None)
                    for o in [o for o, h in led.items() if h == movers[0]]:   # device: nobody follows it by it any more
                        led.pop(o)
            if len(movers) != 1:
                return None
            mv = movers[0]
            if lm is not None:
                if lm not in self.noun_at:
                    return None
                if self.track_one:
                    one = self.mem[self.noun_at[lm]] + self.shift_at
                else:
                    state[mv] = self.mem[self.noun_at[lm]] + self.shift_at
            elif not self.track_one:            # step 4: a position token places the mover ("at" = where it is)
                fr = [x for x, k in zip(m, ks) if k == self.k_from]
                at = [x for x, k in zip(m, ks) if k == self.k_at]
                if fr:
                    state[mv] = self.mem[fr[0]].clone()
                    placed.add(mv)
                elif at:
                    state[mv] = self.mem[at[0]] + self.shift_at
                    placed.add(mv)
            for v in [x for x, k in zip(m, ks) if k == self.k_verb]:
                move = self.book_move(v, rooms)
                if move is None:
                    return None
                if self.track_one:
                    if one is None:
                        return None
                    one = one + move
                    steps += 1
                else:
                    if mv not in state:
                        return None
                    rd = self.move_reading(v)
                    if rd != "once":                    # step 4+: until an event of the reading (device)
                        body = [mv] + (self._followers(mv, attach, led, state) if self.dev_carry else [])
                        moved = False
                        for _ in range(4 * len(self.to_ids)):
                            nxt = state[mv] + move
                            if self._stops(STOPS[rd], nxt, state[mv], state, body):
                                break
                            state[mv] = nxt
                            for o in body[1:]:          # device: the followers move with every step
                                state[o] = state[o] + move
                            moved = True
                        steps += int(mv == asked)
                        if moved:
                            steps += sum(int(o == asked) for o in body[1:])
                        continue
                    state[mv] = state[mv] + move
                    steps += int(mv == asked)
                    for o in self._followers(mv, attach, led, state):   # step 4+: carried along (device: and led)
                        state[o] = state[o] + move
                        steps += int(o == asked)
                    if self.props or self._force is not None:   # step 4: did the mover land on another object?
                        for o in [o for o in state if o != mv]:
                            if float((state[mv] - state[o]).norm()) < self.half_gap:
                                h = self.prop_of(o)
                                if h is None:
                                    return None
                                if h == "heavy":
                                    state[mv] = state[mv] - move
                                else:
                                    state[o] = state[o] + move
                                    steps += int(o == asked)
        if count_q is not None:
            cq, cp = count_q
            if cq not in state:
                return None
            n = sum(1 for o, rc in rel_of.items() if rc == count_q and o in state and
                    float((state[o] - state[cq]).norm()) < self.half_gap)
            return "count", n
        end = one if self.track_one else state.get(asked)
        if end is None or (steps == 0 and asked not in placed):
            return None
        return end, max(steps, 1)

    # ---- copies keep the device ---------------------------------------------------------------------------------------
    def __deepcopy__(self, memo):
        c = super().__deepcopy__(memo)
        c.__class__ = type(self)
        c.move_of, c.move_votes, c.rel_read, c.rel_votes = {}, {}, {}, {}
        return c

    def _use_view(self, on):
        v = self.use_views.get(on)
        fresh = v is None
        v = super()._use_view(on)
        if fresh:
            v.__class__ = type(self)
            v.move_of, v.move_votes, v.rel_read, v.rel_votes = {}, {}, {}, {}
        return v

    def _shadow(self):
        c = super()._shadow()
        c.__class__ = type(self)
        return c
