"""D113 gate test before adoption (2026-11-05; written and fixed BEFORE any of its lives). The user (11-05, to ledger Q46's
recommendation): "응, 모두 추천대로 진행해줘." -- Q46: put the bridge "+xsit" (D113, finding 199) in the base brain, adoption
only after CLAUDE.md 실-10's gate test; D112 next, D115 after it.
Finding 199 (D113 T1, @sp seeds 0-9 and @ten seeds 0-2): in a world that does not point, the bridge wins back 0.762 of what the
base brain loses (10:0). This test asks what the bridge does in the base brain's homes, which all point, and reads the bridge
alone (실-10: R is read together with A before an adoption).
WHAT THE BRIDGE CHANGES (worldmodel.xsit_places, read at worldmodel.py:494 only when "+xsit" is in the condition, run_long.py:
1343): a name heard only WITHOUT a place (no naming moment) gets the place of the picture present in more than half of its
moments (one best; a tie gives nothing), the picture's place taken from the [picture, at] moments. It never overrides a name
already placed from a naming moment (noun_at.setdefault). It writes no record of its own. check_d113 K3: on the pointing
@sp / @ten worlds it adds no name. The bell world (@d72next) was not part of K3 -- R reads it.
R -- THE BRIDGE IN THE WHOLE BRAIN (judged; run_d49g.py's form, run_t3.py's helpers reused unchanged):
  worlds TEN ("@ten" + "@askback"), SP ("@sp" + "@askback"), BELL ("@d72next"); B = base_brain.BASE(world) (the Q39 gate
  test's T lives = finding 198's base brain, cached seeds 0-2), T = B with "+xsit" before the partner tail (run_d113.with_xsit,
  the place the bridge had in D113's X arm); seeds 0-2 (9 new lives).
  H1 harm screen on the ABILITY keys (run_t3.ability): FLAG a key when T - B is below 0 in all three seeds and the mean <= -Δ
  (Δ = 0.05). No flag -> "해 없음 (3시드 거르기)". PATH / GAIN as T3 (report).
  SAME: every END key of every life equal (repr) -> "같음"; WHOLE: every session, every key (the bridge has no own keys) -> the
  number of (session, key) that differ per seed, and the first one.
  PRE-REGISTERED EXPECTATION: WHOLE = 0 in all nine lives (where every name has a naming moment the bridge is idle; the bell
  world may hold names without a naming moment -- if the bridge places one there, the lives differ and (c) below applies).
  STAGE 2 (a flagged world only, run_d49g.py's rule): seeds 3-9 of B and T; per flagged key "해" when run_d69.decided says
  worse (sign p < 0.005, |mean| >= 0.02), "해 없음" when the 95% interval's lower end > -Δ, else "판정 안 남".
A -- THE BRIDGE ALONE (실-10; read with R, report unless it shows a harm), in the world that does not point (D113's
  "@nopoint", where the bridge has work): the bare core (run_d93b.EMPTY_FLAGS "+rediscover+chain+wm+wmlast", no gate),
  in the full brain's flag order, with the partner tail:
  AC  core (A0) vs core + "+xsit" (A1) -- the world-model book reads noun_at (D113 P0);
  AP  core + "+track" + "+contain" (A0 -- containment answers only with its partner, finding 192) vs the same + "+xsit" (A1);
  score = END mean of SP's ability keys taken from A0's life (run_d49g.py's AS form); seeds 0-2 (12 new lives).
  A_x = S(A1) - S(A0) per seed. "A harm" = below 0 in all three seeds and mean <= -Δ. The gain is reported (expected >= 0 --
  finding 199 in the whole brain), not judged. WHOLE as above (reported).
DECISION (fixed here):
  (a) every R world "해 없음" (no flag, or stage 2 "해 없음"), WHOLE = 0 in all nine R lives, and no "A harm" -> the user's yes
      holds: the bridge joins the base brain -- base_brain.py: a new edition "+xsit" after "+evfull" and before "@askback"
      (BASE(world)); the Q39 strings stay as BASE_Q39(world) for the runs registered on them (실-3), with its K-checks
      (read-only); HUMAN_SHARE.md: the bridge row "후보, D113 판정 · 채택 전" -> adopted (date, finding); the pointing row
      stays "줄일 것" (Dami's worlds keep pointing); README finding 200; ledger Q46 closed.
  (b) a key "해" in a world, or "A harm" -> stop: report the world, the keys, the first divergence, which names the bridge
      placed -> ask (any fix is a new pre-registration).
  (c) no harm but WHOLE > 0 somewhere (Q46's "틀린 것이 되는 조건 (1)": the bridge is not idle in a pointing world) -> stop:
      report the world, the first (session, key), which names the bridge placed there and whether those names had a naming
      moment -> ask.
  "판정 안 남" at stage 2 -> report and ask.
  실-10's count (ledger Q38): one line -- did R and A read differently?
WHAT IT ASSUMES (실-1 (3)): the three homes; the base brain of base_brain.py (Q39 edition); Δ = 0.05; three seeds catch only a
  harm >= Δ in every seed; the bare core of D93 (b); @sp@nopoint as D113 made it (HEARD = 6 scene sightings per thing).
NEW LOGIC (실-1 (6)): none new -- the bridge as in D113 (counting what is in view when a name is heard = innate structure (가);
  which name is which thing = learned content (나); timing (다): from birth). SESSION DECISIONS (설-10): the bridge only fills
  noun_at where the parts read it; the learner's practice choices stay the body's own. NOT THE EXAM'S SHAPE (실-1 (4)): none
  of these worlds is the exam's form. LATE EFFECT (실-1 (5)): a safety question -- END is read and the whole life compared.
  FLAGS (실-6): no new flag ("+xsit" and "@nopoint" clean in check_d113 K4, 146 quoted names).
COST: R -- TEN 3 x ~72 min, SP 3 x ~50 min, BELL 3 x ~18 min; A -- 12 bare-core lives (shorter); ~10 CPU-hours, about 3.5-4 h
  on 3 workers, in 2-hour pieces (a piece's lives are cached; a killed life goes on from its D11 state).
    PYTHONDONTWRITEBYTECODE=1 RIE_LIFE_GB=4.6 RIE_DEADLINE=<epoch> python3 run_d113g.py [WORKERS=3] >> run_d113g.out
    PYTHONDONTWRITEBYTECODE=1 RIE_LIFE_GB=4.6 python3 run_d113g.py stage2 BELL|SP|TEN [WORKERS=3]
"""
import sys

import numpy as np

import base_brain as BB
import run_d69 as D69
import run_d93b as B93
import run_t3 as T3
from run_d113 import with_nopoint, with_xsit
from run_d72 import sign
from run_d89 import ci95

DELTA = 0.05
S1, S2 = [0, 1, 2], list(range(10))
TAILW = "@askback"
WORLDS = ("TEN", "SP", "BELL")                       # the longest lives first


def keep_only(full, keep):
    """the full condition's world head, the flags in `keep` (in the full brain's order), and its tail (run_d49g.py's)"""
    tail = TAILW if full.endswith(TAILW) else ""
    body = full[:-len(tail)] if tail else full
    head, fl = B93.flags_of(body)
    return head + "".join(f for f in fl if f in keep) + tail


CORE = set(B93.EMPTY_FLAGS)
A = {"AC": with_nopoint(keep_only(BB.BASE("SP"), CORE)),
     "AP": with_nopoint(keep_only(BB.BASE("SP"), CORE | {"+track", "+contain"}))}


def whole_life_diff(lb, lt):
    """(session, key) pairs that differ over the whole life (the bridge writes no key of its own)"""
    out = []
    for i, (a, b) in enumerate(zip(lb, lt)):
        for k in sorted(set(a) | set(b), key=str):
            if repr(a.get(k)) != repr(b.get(k)):
                out.append((i + 1, k))
    if len(lb) != len(lt):
        out.append(("sessions", f"{len(lb)} vs {len(lt)}"))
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


def a_score(life, keys):
    v = [D69.end(life, k) for k in keys]
    return float(np.nanmean(v)) if v else np.nan


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    R = [(w, BB.BASE(w), with_xsit(BB.BASE(w))) for w in WORLDS]
    tasks = [(sd, c) for sd in S1 for _, b, t in R for c in (t, b)]
    tasks += [(sd, c) for sd in S1 for a0 in A.values() for c in (with_xsit(a0), a0)]
    tasks = list(dict.fromkeys(tasks))
    for w, b, t in R:
        print(f"R {w}: B = {b}\n        T = {t}", flush=True)
    for n, a0 in A.items():
        print(f"A {n}: A0 = {a0}\n        A1 = {with_xsit(a0)}", flush=True)
    out = T3.lives(tasks, workers)
    print("=== D113 gate test (Q46): the bridge in the base brain's homes (R) and alone (A), seeds 0-2 ===", flush=True)
    flagged, harm_a, differ = [], [], []
    for w, b, t in R:
        E = {c: {sd: out[(sd, c)][-1] for sd in S1} for c in (b, t)}
        abil, flag, gain, path, same = screen(E, b, t, w)
        wl = [whole_life_diff(out[(sd, b)], out[(sd, t)]) for sd in S1]
        print(f"H1 {w}: {len(abil)} ability keys; flagged (3:0 down, mean <= -{DELTA}): {flag if flag else 'none'} -> "
              f"{'걸림 -> stage 2' if flag else '해 없음 (3시드 거르기)'}", flush=True)
        print(f"PATH {w}: {path if path else 'none'}; GAIN {w}: {gain if gain else 'none'}; SAME {w} (END keys): "
              f"{'같음' if same else 'not equal'}; WHOLE {w}, (session, key) that differ per seed: {[len(x) for x in wl]}; "
              f"first: {[x[0] if x else None for x in wl]}", flush=True)
        for k, _ in flag:
            print(f"SIGN {w} {k}: B {[E[b][sd].get(k) for sd in S1]} T {[E[t][sd].get(k) for sd in S1]}; first divergence "
                  f"{[T3.first_divergence(out[(sd, b)], out[(sd, t)], k) for sd in S1]}", flush=True)
        print(f"COST {w}: CPU per life B {T3.cpu_min(b, S1):.1f} min, T {T3.cpu_min(t, S1):.1f} min", flush=True)
        if flag:
            flagged.append(w)
        if any(wl):
            differ.append(w)
    b, t = BB.BASE("BELL"), with_xsit(BB.BASE("BELL"))
    E = {c: {sd: out[(sd, c)][-1] for sd in S1} for c in (b, t)}
    print(f"SIGN BELL B: {T3.bell_sign(E, b, S1)}\nSIGN BELL T: {T3.bell_sign(E, t, S1)}", flush=True)
    for n, a0 in A.items():
        a1 = with_xsit(a0)
        keys = T3.ability("SP", T3.keys_of(out[(S1[0], a0)][-1], out[(S1[0], a1)][-1]))
        s0 = [a_score(out[(sd, a0)], keys) for sd in S1]
        s1 = [a_score(out[(sd, a1)], keys) for sd in S1]
        d = [y - x for x, y in zip(s0, s1)]
        m, pos, neg, _ = sign(d)
        wl = [len(whole_life_diff(out[(sd, a0)], out[(sd, a1)])) for sd in S1]
        h = neg == len(S1) and m <= -DELTA
        print(f"A {n}: {len(keys)} ability keys; S(A0) {[round(x, 4) for x in s0]} S(A1) {[round(x, 4) for x in s1]}; "
              f"A_x per seed {[round(x, 4) for x in d]} mean {m:+.4f} ({pos}:{neg}) -> {'A harm' if h else 'no harm'}; "
              f"WHOLE, (session, key) that differ per seed: {wl}", flush=True)
        print(f"COST A {n}: CPU per life A0 {T3.cpu_min(a0, S1):.1f} min, A1 {T3.cpu_min(a1, S1):.1f} min", flush=True)
        if h:
            harm_a.append(n)
    dec = (f"stage 2 in {flagged} (python3 run_d113g.py stage2 <WORLD>)" if flagged
           else f"(b) A harm in {harm_a} -- stop, report and ask" if harm_a
           else f"(c) no harm, but whole lives differ in {differ} -- stop, report and ask" if differ
           else "(a) every world 해 없음, every whole life equal, no A harm -- the bridge joins the base brain "
                "(the user's yes, 11-05)")
    print(f"DECISION {dec}", flush=True)
    print("exit 0", flush=True)


def stage2(world, workers):
    b = BB.BASE(world)
    t = with_xsit(b)
    out = T3.lives([(sd, c) for sd in S2 for c in (t, b)], workers)
    E = {c: {sd: out[(sd, c)][-1] for sd in S2} for c in (b, t)}
    E1 = {c: {sd: E[c][sd] for sd in S1} for c in (b, t)}
    _, flag, _, _, _ = screen(E1, b, t, world)
    print(f"=== D113 gate test stage 2: {world}, seeds 0-9, the keys flagged at stage 1: {flag} ===", flush=True)
    verdicts = []
    for k, _ in flag:
        d = [E[t][sd].get(k, np.nan) - E[b][sd].get(k, np.nan) for sd in S2]
        dec, m, p = D69.decided(d)
        _, lo, hi = ci95(d)
        v = "해" if dec < 0 else "해 없음" if lo > -DELTA else "판정 안 남"
        verdicts.append(v)
        print(f"{k}: T - B {m:+.3f} [{lo:+.3f}, {hi:+.3f}] (p = {p:.4f}) -> {v}", flush=True)
    dec = ("(b) harm -- report and ask" if "해" in verdicts else "판정 안 남 -- report and ask" if "판정 안 남" in verdicts
           else f"{world} 해 없음 -- with stage 1's other worlds, WHOLE and A: (a) or (c)")
    print(f"DECISION {dec}", flush=True)
    print("exit 0", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "stage2":
        stage2(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3)
    else:
        main()
