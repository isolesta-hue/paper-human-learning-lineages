"""D113 T1 -- names -> things in a world that does not point (2026-11-04; written and committed BEFORE any of its lives).
The user (11-04, ledger Q40): "응, 추천대로 진행해줘." -- research the exam's gap (b) in Dami's own world first
(D113_DESIGN.md; the analogy given: a child who learned words from picture cards and can match words to things, taken to
a playground abroad where nobody points). Checks before any life: check_d113.py PASS (check_d113.out, 944b6692).
THE ARMS (each the base brain base_brain.BASE(world) -- Q39's edition with the device):
  P  pointing     = BASE(world) as it is -- Dami's world, where the generator points (a naming moment gives the name with
                    its thing's place); seeds 0-2 are the Q39 gate test's T lives (cached).
  N  no pointing  = BASE(world) with the world modifier "@nopoint" after the world (nopoint.py): every naming moment loses
                    its at ([picture, name] + other pictures), each named thing is seen as [picture, at] HEARD (6) times.
  X  the bridge   = N + "+xsit" (worldmodel.xsit_places): a name heard only without a place gets the place of the picture
                    present in most of its moments (> half, a single best) as seen in [picture, at] moments.
  Worlds SP ("@sp" + "@askback") and TEN ("@ten" + "@askback") -- D113 P0: their stories start from noun_at (769-842 name +
  particle moments); the bell world has none (not run). Seeds 0-2: 12 new lives (N, X x 2 worlds x 3 seeds).
THE SCORE (fixed here): for an ability key k of the world (run_t3.ability: the world's main keys + the common ones; body
  keys, abstain shares and pick keys out), S_k(life) = the mean over the sessions that carry k of its value (the curve's
  area, 판-1). The whole brain's keys (판-4); the body-only keys are reported, not judged.
JUDGEMENT (pre-registered; Delta = 0.05, D49 T1's):
  J(world) = the ability keys whose loss L_k = mean over seeds of S_k(P) - S_k(N) is >= Delta (where pointing matters).
    J empty -> "가리킴은 이 세상의 빈 곳이 아님" for that world (the design's wrong-if: the parts' silence on the exam lies
    elsewhere) -> report, no recovery reading there.
  Per seed: L = mean over J of S_k(P) - S_k(N); R = mean over J of S_k(X) - S_k(N). G = mean R / mean L (the share recovered).
  Per world: RECOVERED = R > 0 in all three seeds and G >= 0.5; PARTLY = R > 0 in all three seeds and 0.2 <= G < 0.5;
    NOT = otherwise.
  DECISION:
    (a) RECOVERED in both worlds -> stage 2 (실-4): SP to seeds 0-9 (P, N, X seeds 3-9: 21 lives) -- judged by the sign test on
        d = mean over J of S_k(X) - S_k(N) per seed (10:0, p = 0.002) with G >= 0.5 -> finding; then the adoption question to
        the user (D78) with 실-10's gate (the bridge is idle in a pointing world by construction: check_d113 K3).
    (b) PARTLY or NOT in a world -> stop; first divergence (실-8 (4)) on that world: per judged key the first session and the
        stories whose start the bridge got wrong or left empty (the name heard once -- check_d113 K2 found 23-27 names not
        placed and 0-4 placed wrongly, all heard once), and whether the gate quieted a part -> report and ask.
    (c) J empty in a world -> report; the plan is looked at again (D113_DESIGN.md 5).
  The mistakes' grain (실-8 (4), one line, reported): for the judged keys in X, the share of items answered by a part whose
  start came from the bridge, right / wrong / silent (from the life records where they carry it; else "not recorded").
BASELINES AND SHUFFLE (실-2): run_baselines3.life as it is on the no-pointing world with the partner (M / C / N, and N on the
  session's words permuted = the shuffle), reported for every judged key it produces (keys it does not produce are listed).
  A baseline at X's level on a judged key -> that key's recovery is not credited to the bridge (발견 140's rule).
WHAT IT ASSUMES (실-1 (3)): the @sp / @ten generators as they are; a thing stays at its naming place within its room;
  HEARD = 6 scene sightings per thing (a representative value); the name -> thing pairs only through the pictures in view
  (no gaze, no partner answer); Delta = 0.05; three seeds catch only a loss / recovery seen in every seed.
NEW LOGIC (실-1 (6)): the bridge = innate structure (a). Counting what is in view when a word is heard -- infants do it at
  12-14 months (Smith & Yu 2008), and bind a word to an object moving in synchrony at 7 months (Gogate & Bahrick 1998). Which
  name is which thing = learned content (b). Timing (c): from birth.
SESSION DECISIONS (설-10): the bridge only fills the parts' noun_at (the parts speak where they spoke); the learner's
  practice choices stay the body's own. NOT THE EXAM'S SHAPE (실-1 (4)): the worlds are Dami's own; the "no pointing" edition
  moves no exam form into them (no frame, no exam word, no exam event). LATE EFFECT (실-1 (5)): no -- the curve's area is read.
FLAGS (실-6): "+xsit" and "@nopoint" clean against 146 quoted names (check_d113 K4).
COST: SP ~65 min, TEN ~95 min a life (the base brain + 30% more heard moments); 12 lives ~16 CPU-hours, ~5.5 h on 3 workers
  (RIE_LIFE_GB=4.4: new conditions, the base brain's peak 3.4-4.0 GB plus the added moments).
    PYTHONDONTWRITEBYTECODE=1 RIE_LIFE_GB=4.4 RIE_DEADLINE=<epoch> python3 run_d113.py [WORKERS=3] >> run_d113.out
STAGE 2 ENTRY (added 2026-11-04 after stage 1 printed DECISION (a) -- RECOVERED in TEN, G 0.861, and in SP, G 0.749 -- and
  BEFORE any stage-2 life; (a)'s rule above written out, nothing chosen anew): SP, seeds 0-9 -- P, N, X at seeds 3-9 (21 new
  lives; seeds 0-2 cached). J = SP's stage-1 J (the stage-1 rule on seeds 0-2; 14 keys), fixed. Per seed: L = mean over J of
  S_k(P) - S_k(N); d = mean over J of S_k(X) - S_k(N). The sign test on d, its 95% t interval, G = mean d / mean L.
  STAGE 2 VERDICT: RECOVERED = p < 0.005 (10:0) and G >= 0.5 -> finding 199, then the adoption question (D78) with 실-10's
  gate; p < 0.005 and G < 0.5 -> PARTLY -> report and ask; p >= 0.005 -> NOT JUDGED AT 10 SEEDS (실-4 3: 100 seeds only if a
  decision still depends on it) -> report and ask. Reported, not judged: each J key's means over the ten seeds.
  Cost (stage 1's CPU per life: P 50, N 32, X 43 min): 21 lives ~15 CPU-hours, ~5 h on 3 workers, in 2-hour pieces.
    PYTHONDONTWRITEBYTECODE=1 RIE_LIFE_GB=4.6 RIE_DEADLINE=<epoch> python3 run_d113.py stage2 [WORKERS=3] >> run_d113.out
"""
import os
import sys

import numpy as np

import base_brain as BB
import run_long as RL
import run_t3 as T3
from run_d72 import sign
from run_d89 import ci95

DELTA = 0.05
S1 = [0, 1, 2]
S2 = list(range(10))                                 # stage 2 (SP only; the STAGE 2 ENTRY above)
TAILW = "@askback"
WORLDS = ("TEN", "SP")                               # the longest lives first


def with_nopoint(c):
    head, _, rest = c.partition("+")
    return head + "@nopoint+" + rest


def with_xsit(c):
    return c[:-len(TAILW)] + "+xsit" + TAILW if c.endswith(TAILW) else c + "+xsit"


def arms(world):
    p = BB.BASE(world)
    return {"P": p, "N": with_nopoint(p), "X": with_nopoint(with_xsit(p))}


def area(life, k):
    v = [s[k] for s in life if k in s and s[k] is not None and not (isinstance(s[k], float) and np.isnan(s[k]))]
    return float(np.mean(v)) if v else np.nan


def baselines(world, keys):
    """실-2: run_baselines3.life on the no-pointing world with the partner -> {key: {baseline: mean S over seeds}}"""
    import nopoint
    import partner
    import run_baselines3 as B3
    bw = RL.build_world

    def built(name, seed):
        w = bw(name, seed)
        partner.add(w, answer=True)
        nopoint.apply(w)
        return w
    name = {"SP": "ascii-sp", "TEN": "ascii-ten"}[world]
    acc = {}
    try:
        RL.build_world = built
        for sd in S1:
            for shuffle in (False, True):
                recs, _ = B3.life(name, sd, shuffle)
                for b in (("N",) if shuffle else ("M", "C", "N")):
                    for k in keys:
                        v = [r.get((b, k)) for r in recs if r.get((b, k)) is not None]
                        if v:
                            acc.setdefault(k, {}).setdefault(b + ("/shuf" if shuffle else ""), []).append(float(np.mean(v)))
    finally:
        RL.build_world = bw
    return {k: {b: float(np.mean(v)) for b, v in d.items()} for k, d in acc.items()}


def stage2(workers):
    """the STAGE 2 ENTRY of the docstring: SP, seeds 0-9; J fixed by the stage-1 rule on seeds 0-2."""
    a = arms("SP")
    for n, c in a.items():
        print(f"SP {n}: {c}", flush=True)
    tasks = [(sd, a[n]) for sd in S2 if sd not in S1 for n in ("P", "X", "N")]      # the longest lives first
    tasks += [(sd, a[n]) for sd in S1 for n in a]                                   # cached (stage 1)
    out = T3.lives(list(dict.fromkeys(tasks)), workers)
    print("=== D113 T1 stage 2: SP, seeds 0-9 -- pointing (P) / no pointing (N) / no pointing + the bridge (X) ===", flush=True)
    keys = T3.keys_of(out[(0, a["P"])][-1], out[(0, a["N"])][-1])
    abil = T3.ability("SP", keys)
    S = {n: {sd: {k: area(out[(sd, a[n])], k) for k in keys} for sd in S2} for n in a}
    Lk = {k: float(np.nanmean([S["P"][sd][k] - S["N"][sd][k] for sd in S1])) for k in abil}
    J = [k for k in abil if not np.isnan(Lk[k]) and Lk[k] >= DELTA]              # stage 1's J (seeds 0-2), fixed
    print(f"J (the stage-1 rule on seeds 0-2): {len(J)} keys", flush=True)
    for k in sorted(J, key=lambda k_: -Lk[k_]):
        m = {n: float(np.nanmean([S[n][sd][k] for sd in S2])) for n in a}
        print(f"   {k:44s} P {m['P']:.3f}  N {m['N']:.3f}  X {m['X']:.3f}  (L {m['P'] - m['N']:+.3f}, R {m['X'] - m['N']:+.3f}; "
              f"seeds 0-9)", flush=True)
    L = [float(np.nanmean([S["P"][sd][k] - S["N"][sd][k] for k in J])) for sd in S2]
    d = [float(np.nanmean([S["X"][sd][k] - S["N"][sd][k] for k in J])) for sd in S2]
    G = float(np.mean(d) / np.mean(L)) if np.mean(L) > 0 else float("nan")
    m, pos, neg, p = sign(d)
    _, lo, hi = ci95(d)
    v = "RECOVERED" if p < 0.005 and G >= 0.5 else "PARTLY" if p < 0.005 else "NOT JUDGED AT 10 SEEDS"
    print(f"SP stage 2: L per seed {[round(x, 4) for x in L]}", flush=True)
    print(f"SP stage 2: d per seed {[round(x, 4) for x in d]}", flush=True)
    print(f"STAGE 2 VERDICT {v}: d mean {m:+.4f} (95% {lo:+.4f} .. {hi:+.4f}), {pos}:{neg}, p = {p:.4f}; G = {G:.3f}",
          flush=True)
    print(f"COST SP stage 2: CPU per life P {T3.cpu_min(a['P'], S2):.1f} min, N {T3.cpu_min(a['N'], S2):.1f} min, "
          f"X {T3.cpu_min(a['X'], S2):.1f} min", flush=True)
    print("exit 0", flush=True)


def main():
    if "PASS" not in open("check_d113.out", encoding="utf-8").read():
        sys.exit("T1 runs only after check_d113's PASS -- stop")
    if len(sys.argv) > 1 and sys.argv[1] == "stage2":
        stage2(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
        return
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    tasks = []
    for w in WORLDS:
        a = arms(w)
        for n, c in a.items():
            print(f"{w} {n}: {c}", flush=True)
        tasks += [(sd, a[n]) for sd in S1 for n in ("X", "N")]
    tasks += [(sd, arms(w)["P"]) for w in WORLDS for sd in S1]          # cached (the Q39 gate test's T lives)
    out = T3.lives(list(dict.fromkeys(tasks)), workers)
    print("=== D113 T1: pointing (P) / no pointing (N) / no pointing + the bridge (X), seeds 0-2 ===", flush=True)
    verdict = {}
    for w in WORLDS:
        a = arms(w)
        keys = T3.keys_of(out[(0, a["P"])][-1], out[(0, a["N"])][-1])
        abil = T3.ability(w, keys)
        S = {n: {sd: {k: area(out[(sd, a[n])], k) for k in keys} for sd in S1} for n in a}
        Lk = {k: float(np.nanmean([S["P"][sd][k] - S["N"][sd][k] for sd in S1])) for k in abil}
        J = [k for k in abil if not np.isnan(Lk[k]) and Lk[k] >= DELTA]
        print(f"{w}: {len(abil)} ability keys; judged J (loss >= {DELTA}): {len(J)}", flush=True)
        for k in sorted(J, key=lambda k_: -Lk[k_]):
            m = {n: float(np.nanmean([S[n][sd][k] for sd in S1])) for n in a}
            print(f"   {k:44s} P {m['P']:.3f}  N {m['N']:.3f}  X {m['X']:.3f}  (L {m['P'] - m['N']:+.3f}, R {m['X'] - m['N']:+.3f})",
                  flush=True)
        other = [k for k in keys if k not in J and max(abs(np.nanmean([S["P"][sd][k] - S["N"][sd][k] for sd in S1])),
                                                      abs(np.nanmean([S["X"][sd][k] - S["N"][sd][k] for sd in S1]))) >= DELTA]
        print(f"   other keys moving >= {DELTA} (report): {sorted(other) if other else 'none'}", flush=True)
        if not J:
            verdict[w] = "J empty"
            print(f"VERDICT {w}: J empty -> 가리킴은 이 세상의 빈 곳이 아님", flush=True)
            continue
        L = [float(np.nanmean([S["P"][sd][k] - S["N"][sd][k] for k in J])) for sd in S1]
        R = [float(np.nanmean([S["X"][sd][k] - S["N"][sd][k] for k in J])) for sd in S1]
        G = float(np.mean(R) / np.mean(L)) if np.mean(L) > 0 else float("nan")
        m, pos, neg, _ = sign(R)
        v = ("RECOVERED" if pos == len(S1) and G >= 0.5 else "PARTLY" if pos == len(S1) and G >= 0.2 else "NOT")
        verdict[w] = v
        print(f"{w}: L per seed {[round(x, 4) for x in L]}; R per seed {[round(x, 4) for x in R]}; G = {G:.3f} -> {v}", flush=True)
        try:
            base = baselines(w, J)
            for k in J:
                print(f"   BASELINE {k}: {base.get(k, 'not produced by run_baselines3')}", flush=True)
        except Exception as e:                       # a baseline failure is reported, never hides the verdict
            print(f"   BASELINE {w}: not computed ({type(e).__name__}: {e})", flush=True)
        print(f"COST {w}: CPU per life P {T3.cpu_min(a['P'], S1):.1f} min, N {T3.cpu_min(a['N'], S1):.1f} min, "
              f"X {T3.cpu_min(a['X'], S1):.1f} min", flush=True)
    vs = set(verdict.values())
    dec = ("(a) RECOVERED in both worlds -> stage 2 (SP seeds 3-9)" if vs == {"RECOVERED"}
           else "(c) J empty in a world -> report; look at the plan again" if "J empty" in vs
           else "(b) PARTLY / NOT -> stop; first divergence; report and ask")
    print(f"DECISION {dec} {verdict}", flush=True)
    print("exit 0", flush=True)


if __name__ == "__main__":
    main()
    os._exit(0)
