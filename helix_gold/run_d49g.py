"""D49 gate test before adoption (2026-11-03; written and fixed BEFORE any of its lives). The user (11-03, to ledger Q39's
recommendation): "응, 셋 다 추천대로 진행해줘." -- Q39: put the distance-event device ("+evfull") in the base brain in place
of the given readings of "+grav" (until:edge+meet) and "+contain" (follow), adoption only after CLAUDE.md 실-10's gate test.
Finding 194 (T1, @grav, seeds 0-9): the device recovered the part's whole share and its lives equal the part's lives (but two
measurement keys of seed 4, session 2). This test asks the same of the base brain's other homes, and reads the device alone
(실-10: R read with A before an adoption).
WHAT THE DEVICE CHANGES (distev.py): the motion readings of "+grav"'s slot (8 readings by an approval vote; ties to the simpler
reading), the relation readings of "+contain"'s slot (none / follow / lead / rigid), and carry ON (things that follow a mover
move with every step of a repeated move too -- the given parts skip that). It acts only where "+grav" / "+contain" are on.
R -- THE DEVICE IN THE WHOLE BRAIN (judged; run_t3.py's form, its helpers reused unchanged):
  worlds BELL ("@d72next"), SP ("@sp" + "@askback"), TEN ("@ten" + "@askback"); B = base_brain.BASE(world) (T3's T lives,
  cached seeds 0-2), T = B with "+evfull" before the partner tail; seeds 0-2 (9 new lives). @grav is read from T1 (finding
  194, no new life): "해 없음" there already.
  H1 harm screen on the ABILITY keys (run_t3.ability: the world's main keys + the common ones; body keys, abstain shares and
  pick keys out): FLAG a key when T - B is below 0 in all three seeds and the mean <= -Δ (Δ = 0.05). No flag -> "해 없음
  (3시드 거르기)". PATH / GAIN as T3 (report). SAME (report): every END key of every life equal (repr) -> "같음"; and a
  whole-life check (every session, every key but the device's own "ev ..." keys) -> the number of (session, key) that differ.
  STAGE 2 (a flagged world only): seeds 3-9 of B and T; per flagged key "해" when run_d69.decided says worse (sign p < 0.005,
  |mean| >= 0.02), "해 없음" when the 95% interval's lower end > -Δ, else "판정 안 남".
A -- THE DEVICE ALONE (실-10; read with R, report unless it shows a harm): the bare core (run_d93b.EMPTY_FLAGS "+rediscover
  +chain+wm+wmlast", no gate) with the slot's part, in the full brain's flag order:
  AG  @grav: core + "+grav" (A0) vs core + "+grav" + "+evfull" (A1); score = T1's S (mean over sessions of the mean of "grav
      floor" / "grav stack").
  AS  @sp:   core + "+track" + "+contain" (A0 -- containment answers only with its partner, finding 192) vs the same +
      "+evfull" (A1); score = END mean of SP's ability keys taken from A0's life.
  seeds 0-2 (12 lives at most -- a cached life is reused). A_dev = S(A1) - S(A0) per seed. "A harm" = below 0 in all three
  seeds and mean <= -Δ. SAME as above.
DECISION (fixed here):
  (a) every R world "해 없음" (no flag, or stage 2 "해 없음") and no "A harm" -> the user's yes holds: the device joins the
      base brain (base_brain.py: a new edition "+evfull" after the time-axis edition; the old BASE strings stay for the runs
      registered on them, 실-3), with its regression check (base_brain.py's K-checks for the new edition, read-only) and the
      records (HUMAN_SHARE.md: the given readings "until:edge+meet" and "follow" become learned content -- the three stop
      events and the four relation readings stay innate structure, D49_DESIGN.md 3; README; ledger Q39 closed).
  (b) a key "해" in a world, or "A harm" -> stop: report the world, the keys, the first divergence, whether the device chose
      another reading there -> ask (any fix is a new pre-registration).
  (c) "판정 안 남" at stage 2 -> report and ask.
  실-10's count (ledger Q38): one line -- did R and A read differently?
WHAT IT ASSUMES (실-1 (3)): the three homes + T1's @grav; the base brain of base_brain.py; Δ = 0.05; three seeds catch only a
  harm >= Δ in every seed (a smaller harm in one world is left to later lives); the bare core of D93 (b).
NEW LOGIC (실-1 (6)): none new -- the device as in D49 (stop events = innate structure; which reading = learned content;
  timing = the parts'). SESSION DECISIONS (설-10): the device speaks where the parts speak; practice choices stay the body's.
  NOT THE EXAM'S SHAPE (실-1 (4)): none of these worlds is the exam's form. LATE EFFECT (실-1 (5)): a safety question -- END is
  read; a flagged key's per-session curve is reported at stage 2. FLAGS (실-6): no new flag ("+evfull" is in T0's check).
COST: R -- TEN 3 x ~64 min, SP 3 x ~45 min, BELL 3 x ~17 min; A -- 12 bare-core lives (shorter); ~10 CPU-hours, about 3.5 h
  on 3 workers (RIE_LIFE_GB=4.2: new conditions have no recorded peak).
    PYTHONDONTWRITEBYTECODE=1 RIE_LIFE_GB=4.2 RIE_DEADLINE=<epoch> python3 run_d49g.py [WORKERS=3] >> run_d49g.out
    PYTHONDONTWRITEBYTECODE=1 RIE_LIFE_GB=4.2 python3 run_d49g.py stage2 BELL|SP|TEN [WORKERS=3]
"""
import sys

import numpy as np

import base_brain as BB
import run_d49 as D
import run_d69 as D69
import run_d93b as B93
import run_t3 as T3
from run_d72 import sign
from run_d89 import ci95

DELTA = 0.05
S1, S2 = [0, 1, 2], list(range(10))
TAILW = "@askback"
DEV = "+evfull"
WORLDS = ("TEN", "SP", "BELL")                       # the longest lives first


def with_dev(c):
    return c[:-len(TAILW)] + DEV + TAILW if c.endswith(TAILW) else c + DEV


def keep_only(full, keep):
    """the full condition's world head, the flags in `keep` (in the full brain's order), and its tail"""
    tail = TAILW if full.endswith(TAILW) else ""
    body = full[:-len(tail)] if tail else full
    head, fl = B93.flags_of(body)
    return head + "".join(f for f in fl if f in keep) + tail


CORE = set(B93.EMPTY_FLAGS)
A = {"AG": (keep_only(D.GRAV, CORE | {"+grav"}), "grav"),
     "AS": (keep_only(BB.BASE_Q37("SP"), CORE | {"+track", "+contain"}), "SP")}


def whole_life_diff(lb, lt):
    """(session, key) pairs that differ over the whole life, the device's own "ev ..." keys left out"""
    out = []
    for i, (a, b) in enumerate(zip(lb, lt)):
        for k in set(a) | set(b):
            if str(k).startswith("ev "):
                continue
            if repr(a.get(k)) != repr(b.get(k)):
                out.append((i + 1, k))
    return out


def screen(E, b, t, world):
    keys = T3.keys_of(E[b][S1[0]], E[t][S1[0]])
    abil = T3.ability(world, keys)
    flag, gain, path = [], [], []
    for k in keys:
        d = [E[t][sd].get(k, np.nan) - E[b][sd].get(k, np.nan) for sd in S1]
        m, pos, neg, _ = sign(d)
        if k in abil:
            if neg == len(S1) and m <= -DELTA:
                flag.append((k, round(m, 3)))
            if pos == len(S1) and m >= DELTA:
                gain.append((k, round(m, 3)))
        elif max(pos, neg) == len(S1) and abs(m) >= DELTA:
            path.append((k, round(m, 3)))
    same = all(repr(E[t][sd].get(k)) == repr(E[b][sd].get(k)) for sd in S1 for k in keys)
    return abil, flag, gain, path, same


def a_score(name, life, keys=None):
    if name == "AG":
        return D.s_of(life)[0]
    v = [D69.end(life, k) for k in keys]
    return float(np.nanmean(v)) if v else np.nan


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    R = [(w, BB.BASE_Q37(w), with_dev(BB.BASE_Q37(w))) for w in WORLDS]
    tasks = [(sd, c) for sd in S1 for _, b, t in R for c in (t, b)]
    tasks += [(sd, c) for sd in S1 for a0, _ in A.values() for c in (with_dev(a0), a0)]
    tasks = list(dict.fromkeys(tasks))
    for w, b, t in R:
        print(f"R {w}: B = {b}\n        T = {t}", flush=True)
    for n, (a0, _) in A.items():
        print(f"A {n}: A0 = {a0}\n        A1 = {with_dev(a0)}", flush=True)
    out = T3.lives(tasks, workers)
    print("=== D49 gate test (Q39): the device in the base brain's homes (R) and alone (A), seeds 0-2 ===", flush=True)
    flagged, harm_a = [], []
    for w, b, t in R:
        E = {c: {sd: out[(sd, c)][-1] for sd in S1} for c in (b, t)}
        abil, flag, gain, path, same = screen(E, b, t, w)
        wl = [len(whole_life_diff(out[(sd, b)], out[(sd, t)])) for sd in S1]
        print(f"H1 {w}: {len(abil)} ability keys; flagged (3:0 down, mean <= -{DELTA}): {flag if flag else 'none'} -> "
              f"{'걸림 -> stage 2' if flag else '해 없음 (3시드 거르기)'}", flush=True)
        print(f"PATH {w}: {path if path else 'none'}; GAIN {w}: {gain if gain else 'none'}; SAME {w} (END keys): "
              f"{'같음' if same else 'not equal'}; whole life, (session, key) that differ per seed: {wl}", flush=True)
        for k, _ in flag:
            print(f"SIGN {w} {k}: B {[E[b][sd].get(k) for sd in S1]} T {[E[t][sd].get(k) for sd in S1]}; first divergence "
                  f"{[T3.first_divergence(out[(sd, b)], out[(sd, t)], k) for sd in S1]}", flush=True)
        print(f"COST {w}: CPU per life B {T3.cpu_min(b, S1):.1f} min, T {T3.cpu_min(t, S1):.1f} min", flush=True)
        if flag:
            flagged.append(w)
    if any(w == "BELL" for w, _, _ in R):
        b, t = BB.BASE_Q37("BELL"), with_dev(BB.BASE_Q37("BELL"))
        E = {c: {sd: out[(sd, c)][-1] for sd in S1} for c in (b, t)}
        print(f"SIGN BELL B: {T3.bell_sign(E, b, S1)}\nSIGN BELL T: {T3.bell_sign(E, t, S1)}", flush=True)
    for n, (a0, world) in A.items():
        a1 = with_dev(a0)
        keys = None
        if n == "AS":
            keys = T3.ability("SP", T3.keys_of(out[(S1[0], a0)][-1], out[(S1[0], a1)][-1]))
        s0 = [a_score(n, out[(sd, a0)], keys) for sd in S1]
        s1 = [a_score(n, out[(sd, a1)], keys) for sd in S1]
        d = [y - x for x, y in zip(s0, s1)]
        m, pos, neg, _ = sign(d)
        wl = [len(whole_life_diff(out[(sd, a0)], out[(sd, a1)])) for sd in S1]
        h = neg == len(S1) and m <= -DELTA
        print(f"A {n}: S(A0) {[round(x, 4) for x in s0]} S(A1) {[round(x, 4) for x in s1]}; A_dev per seed "
              f"{[round(x, 4) for x in d]} mean {m:+.4f} -> {'A harm' if h else 'no harm'}; whole life, (session, key) that "
              f"differ per seed: {wl}", flush=True)
        if h:
            harm_a.append(n)
    dec = (f"stage 2 in {flagged} (python3 run_d49g.py stage2 <WORLD>)" if flagged
           else f"(b) A harm in {harm_a} -- stop, report and ask" if harm_a
           else "(a) every world 해 없음 and no A harm -- the device joins the base brain (the user's yes, 11-03)")
    print(f"DECISION {dec}", flush=True)
    print("exit 0", flush=True)


def stage2(world, workers):
    b = BB.BASE_Q37(world)
    t = with_dev(b)
    out = T3.lives([(sd, c) for sd in S2 for c in (t, b)], workers)
    E = {c: {sd: out[(sd, c)][-1] for sd in S2} for c in (b, t)}
    E1 = {c: {sd: E[c][sd] for sd in S1} for c in (b, t)}
    _, flag, _, _, _ = screen(E1, b, t, world)
    print(f"=== D49 gate test stage 2: {world}, seeds 0-9, the keys flagged at stage 1: {flag} ===", flush=True)
    verdicts = []
    for k, _ in flag:
        d = [E[t][sd].get(k, np.nan) - E[b][sd].get(k, np.nan) for sd in S2]
        dec, m, p = D69.decided(d)
        _, lo, hi = ci95(d)
        v = "해" if dec < 0 else "해 없음" if lo > -DELTA else "판정 안 남"
        verdicts.append(v)
        print(f"{k}: T - B {m:+.3f} [{lo:+.3f}, {hi:+.3f}] (p = {p:.4f}) -> {v}", flush=True)
    dec = ("(b) harm -- report and ask" if "해" in verdicts else "(c) report and ask" if "판정 안 남" in verdicts
           else f"{world} 해 없음 -- with stage 1's other worlds and A: (a)")
    print(f"DECISION {dec}", flush=True)
    print("exit 0", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "stage2":
        stage2(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3)
    else:
        main()
