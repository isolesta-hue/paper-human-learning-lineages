"""D93 (b) -- all parts on, then one off (and one alone): do some of Dami's parts work only together? (2026-10-27; written and
fixed BEFORE any life of this test.)

The user (10-27): "어떠한 복잡계는 처음 주어진 서로간의 연결과 구조가 그 복잡계가 작동하는데 아주 중요하게 작용해서 그 내부 구성품을
하나씩 만들어 테스트 할때는 의미가 없거나 잘못된 결과가 나오게 되다가 내부 구성품을 동시에 만들어 같이 테스트 해야 제대로된 결과가
나오는 경우가 있잖아. 뇌로 치면 호르몬을 하나씩 테스트하는게 아니라 동시에 호르몬이 작용해야 한 상태로 테스트 해야 하는것 처럼." -> D93;
then "1.만약 결과가 예상과는 달라도 탑다운 방식으로 일단 모든 기능을 만들어 붙여본 뒤에 하나씩 제거하는 실험 자체는 계속 해보는게
좋겠지?" -> answered yes (D93 (b) whatever (a) shows, where the full brain has something to lose) -> "응, 추천대로 진행해줘."
(the 1.5-2 day scale approved). D93_DESIGN.md 5 (b) and 13.
Already in the record: parts that work only together (findings 177 / 178: "contain" answers only with "track" -- each one's
marginal contribution alone is 0; the gate's pair rule recovered it), parts that harm when all are on (finding 159: counting
1.000 -> 0.216 with every part on). This test asks it of every part of the learning device's base brain at once.

Worlds (the base brain's homes -- it answers well there, so a part has something to lose; cost per life from the side
files: the bell world ~15 min, "@sp" ~39 min, "@ten" ~64 min -- "@ten" (named in the answer to the user) is replaced by
"@sp": the same known pair (contain + track, finding 178) at 0.6 of the cost, so the approved scale holds):
  BELL "@d72next" (D72 subject 4): FULL = run_q26.GB (cached seeds 0-2). Main score: END "d72 next" pooled (run_d72.end_mean).
  SP   "@sp" + the partner "@askback" (finding 178's world): FULL = the same flags in the "@sp" order (run_w7pilot.cond("sp",
       "ALL") + "+epi+useful+usepair+branch@askback"). Main score: END mean of the R1 keys (run_d69.r1_keys: the W3 keys "sp
       word4", "sp scene4" and the common "contain", "story", "never-heard", "chain", "multi", "describe" -- body keys out),
       the key set taken from FULL; every key also read alone.
Brains per world (flags removed or kept exactly -- no new flag, CLAUDE.md 실-6 untouched):
  FULL; EMPTY = "+rediscover+chain+wm+wmlast" (the world model's core, no gated part, no gate; "@askback" kept in SP);
  "-p" = FULL without part p; "+p" = EMPTY with part p alone (always speaking -- no gate); "-gate" = FULL without "+useful"
  and "+usepair" (every part always speaks); "-epi" / "+epi" (the order device, not gated).
  BELL: every gated part (worldmodel.GATED, 16) + the gate + epi -> 18 "-" and 17 "+" brains.
  SP: only the gated parts that SPEAK in FULL (END "use <p> said rows" > 0 in any of seeds 0-2 -- a part the gate keeps silent
      answers nothing, and the body's learning never uses the world model's answers (설-10 (1)), so its removal can change
      nothing: an INFERENCE, tested in BELL, where every part is removed) + the gate + epi. (The cached D85 brain without
      +epi/+branch spoke with wmrev, bind, track, contain in @sp -- the selection itself is read from FULL's own lives.)
Per part p and seed: R_p = S(FULL) - S(-p) (the removal effect), A_p = S(+p) - S(EMPTY) (the effect alone), I_p = R_p - A_p
(the interaction: > 0 the part does more in the whole than alone -- it needs others, the user's "hormone"; < 0 it does more
alone than in the whole -- others cover it). Δ = 0.05 (D89's size for these keys).
STAGE 1 -- SCREEN (seeds 0-2; direction, not a verdict -- the smallest sign-test p at 3 seeds is 0.25):
  PRE (precondition): mean S(FULL) - S(EMPTY) >= Δ; else the world is "floor" (nothing to lose) and is not judged.
  FLAG p when |mean R_p| >= Δ, |mean A_p| >= Δ, |mean I_p| >= Δ, or an R1 key moves 3:0 under "-p" by >= Δ.
  SILENT (the inference, BELL): every part silent in FULL has |mean R_p| < Δ/2; else SP's screen adds every gated part.
  Reported: per part R / A / I per seed and mean, rows spoken in FULL, the direction class; "-gate" against finding 159.
STAGE 2 -- CONFIRM (seeds 0-9) for the flagged parts only (FULL, EMPTY, -p, +p; seeds 3-9 new):
  "함께여야만(시너지)" when I_p is decided >= +Δ (sign test p < 0.005 -- 10:0 -- and mean >= Δ); "대신하는 부품 있음(중복)"
  when I_p is decided <= -Δ; "방해" when R_p is decided <= -Δ (removing it helps); "효과 없음" when the 95% interval of I_p
  lies within ±Δ; else "판정 안 남". R_p and A_p reported with their 95% intervals; SIGN (실-8 (4), all lives and items) for
  the bell items of FULL and of every confirmed "-p" (the shares on each wrong candidate and the abstain share).
DECISION (fixed here):
  (a) a "시너지" part in a world -> the user's point holds in Dami: parts that work only together exist -> (i) ask whether to
      make "all on, then one off, read with one alone" a standing rule at stage gates and before a part is adopted
      (CLAUDE.md rule -- the user's), (ii) a 2 x 2 (실-9) for each such part to name its partner.
  (b) a "방해" part -> reported; asked whether the gate should be examined (it should have kept a harmful part quiet).
  (c) neither -> "바텀업으로 충분했음 (이 크기, 두 세상)" -> the one-off test is kept for stage gates only (the refutation the
      recommendation named).
  (a) and (b) can hold together. The relation world (D93's own) is run when a brain answers there (after (a)'s time axis).
What it assumes (실-1 (3)): two worlds; parts on from the first session; the gate's rules (findings 176-178); EMPTY as above
(wm + wmlast are the core, not parts -- run_w7pilot's FIT puts them in every world); the add brain without a gate; the
silent-part inference (tested in BELL); 3 seeds catch effects >= Δ only. In-session decisions (설-10): none new (existing
flags only). Whether it helps outside the test (실-1 (4)): a method question -- it adopts nothing. Late effects (실-1 (5)): a
part's removal may only show late (END is read; the per-session curve is reported for the confirmed parts).
Cost: screen BELL 105 new lives x ~15 min + SP ~39 lives x ~39 min ~ 51 CPU-hours (~17 h on 3 workers); confirm ~70 BELL
+ ~70 SP lives at most (~20 h) -- 1.5 days in all.
    python3 run_d93b.py screen|confirm [WORKERS=3]"""
import os
import sys

import numpy as np

import run_d69 as D69
import run_long as RL
import run_q26 as Q26
import run_w7pilot as P
import worldmodel as WM
from run_d72 import end_mean, sign
from run_d89 import ci95

DELTA = 0.05
GATED = [p for p, _ in WM.GATED]
TAIL = "+epi+useful+usepair+branch"
WORLDS = {"BELL": ("both@ascii@d72next" + P.BASE + P.FIT["ten"] + P.EXTRA["ten"] + TAIL, ""),
          "SP": (P.cond("sp", "ALL") + TAIL, "@askback")}
EMPTY_FLAGS = ["+rediscover", "+chain", "+wm", "+wmlast"]
SCREEN, CONFIRM = [0, 1, 2], list(range(10))


def flags_of(cond):
    """the condition's world prefix and its flags in order"""
    head, rest = cond.split("+", 1)
    return head, ["+" + f for f in rest.split("+")]


def full(world):
    body, tail = WORLDS[world]
    return body + tail


def minus(world, part):
    body, tail = WORLDS[world]
    head, fl = flags_of(body)
    drop = {"gate": ["+useful", "+usepair"]}.get(part, ["+" + part])
    return head + "".join(f for f in fl if f not in drop) + tail


def empty(world):
    body, tail = WORLDS[world]
    head, _ = flags_of(body)
    return head + "".join(EMPTY_FLAGS) + tail


def plus(world, part):
    """EMPTY with the part, in FULL's flag order"""
    body, tail = WORLDS[world]
    head, fl = flags_of(body)
    keep = set(EMPTY_FLAGS) | {"+" + part}
    return head + "".join(f for f in fl if f in keep) + tail


def score(world, r, keys=None):
    if world == "BELL":
        return end_mean(r, "next")
    v = [D69.end(r, k) for k in keys]
    return float(np.nanmean(v)) if v else np.nan


def speaking(world, lives):
    """the gated parts with END "use <p> said rows" > 0 in any of FULL's lives"""
    return [p for p in GATED if any(r[-1].get(f"use {p} said rows", 0) > 0 for r in lives)]


def parts_of(world, sp_full_lives=None, silent_ok=True):
    if world == "BELL" or not silent_ok:
        return GATED + ["epi"]
    return speaking(world, sp_full_lives) + ["epi"]


def conds(world, parts):
    c = [full(world), empty(world), minus(world, "gate")]
    for p in parts:
        c += [minus(world, p), plus(world, p)]
    return list(dict.fromkeys(c))


def run(tasks, workers):
    res = RL.map_lives(tasks, workers)
    if any(r is None for r in res):
        print(f"PIECE DEADLINE: {sum(r is not None for r in res)} of {len(res)} lives ready -- no table", flush=True)
        sys.exit(0)
    return dict(zip(tasks, res))


def table(world, out, seeds, parts, keys):
    S = {c: [score(world, out[(sd, c)], keys) for sd in seeds] for c in {c_ for (_, c_) in out}}
    F, E = S[full(world)], S[empty(world)]
    pre = float(np.mean(np.subtract(F, E)))
    print(f"--- {world}: FULL {np.mean(F):.3f}, EMPTY {np.mean(E):.3f}, PRE FULL - EMPTY {pre:+.3f} -> "
          f"{'something to lose' if pre >= DELTA else 'FLOOR (not judged)'}")
    rows = {}
    for p in parts + ["gate"]:
        R = np.subtract(F, S[minus(world, p)])
        A = np.subtract(S[plus(world, p)], E) if p != "gate" else np.full(len(seeds), np.nan)
        I = R - A
        rows[p] = (R, A, I)
    return pre, rows, S


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "screen"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    seeds = SCREEN if stage == "screen" else CONFIRM
    # first the lives that do not depend on SP's speaking set (SP's FULL first: the longest)
    t1 = [(sd, full("SP")) for sd in SCREEN] + [(sd, c) for sd in SCREEN for c in conds("BELL", parts_of("BELL"))] + \
         [(sd, c) for sd in SCREEN for c in (empty("SP"), minus("SP", "gate"), minus("SP", "epi"), plus("SP", "epi"))]
    out = run(t1, workers)
    sp_parts = parts_of("SP", [out[(sd, full("SP"))] for sd in SCREEN])
    out.update(run([(sd, c) for sd in SCREEN for c in conds("SP", sp_parts)], workers))
    keys = D69.r1_keys("sp", out[(0, full("SP"))])
    print(f"=== D93 (b): all on, then one off / one alone -- {stage}, seeds {seeds[0]}-{seeds[-1]}, Δ = {DELTA} ===")
    print(f"SP speaking parts in FULL (seeds 0-2): {sp_parts[:-1]}; SP main keys: {keys}")
    flagged = {}
    for world, parts in (("BELL", parts_of("BELL")), ("SP", sp_parts)):
        pre, rows, S = table(world, {k: v for k, v in out.items() if k[0] in SCREEN and k[1] in conds(world, parts)},
                             SCREEN, parts, keys)
        fl = []
        F_rows = [out[(sd, full(world))] for sd in SCREEN]
        for p, (R, A, I) in rows.items():
            moved = []
            if world == "SP":
                for k in keys:
                    d = [D69.end(out[(sd, full(world))], k) - D69.end(out[(sd, minus(world, p))], k) for sd in SCREEN]
                    if all(x >= DELTA for x in d) or all(x <= -DELTA for x in d):
                        moved.append(k)
            spoke = int(np.mean([r[-1].get(f"use {p} said rows", 0) for r in F_rows])) if p in GATED else "-"
            m = lambda x: float(np.nanmean(x)) if not np.all(np.isnan(x)) else np.nan
            flag = pre >= DELTA and (abs(m(R)) >= DELTA or abs(m(A)) >= DELTA or abs(m(I)) >= DELTA or bool(moved))
            if flag:
                fl.append(p)
            print(f"  {world} {p:8s} spoke {spoke!s:>7} | R {m(R):+.3f} {np.round(R, 3).tolist()} | A {m(A):+.3f} | "
                  f"I {m(I):+.3f}" + (f" | keys 3:0 {moved}" if moved else "") + (" | FLAG" if flag else ""))
        if world == "BELL":
            silent = [p for p in GATED if not any(r[-1].get(f"use {p} said rows", 0) > 0 for r in F_rows)]
            worst = max((abs(float(np.mean(rows[p][0]))) for p in silent), default=0.0)
            ok_silent = worst < DELTA / 2
            print(f"  SILENT (the inference): {len(silent)} parts silent in BELL FULL, max |mean R| {worst:.3f} -> "
                  f"{'holds' if ok_silent else 'FAILS -- SP must remove every gated part (a new screen piece)'}")
        flagged[world] = fl
        print(f"  {world} flagged: {fl}")
    if stage == "screen":
        print("exit 0")
        sys.exit(0)
    # STAGE 2: the flagged parts at 10 seeds
    t2 = []
    for world in ("BELL", "SP"):
        for c in [full(world), empty(world)] + [x for p in flagged[world] for x in
                                                ([minus(world, p)] + ([plus(world, p)] if p != "gate" else []))]:
            t2 += [(sd, c) for sd in CONFIRM]
    out.update(run(t2, workers))
    for world in ("BELL", "SP"):
        print(f"--- {world} confirm (seeds 0-9)")
        Fv = [score(world, out[(sd, full(world))], keys) for sd in CONFIRM]
        Ev = [score(world, out[(sd, empty(world))], keys) for sd in CONFIRM]
        for p in flagged[world]:
            Mv = [score(world, out[(sd, minus(world, p))], keys) for sd in CONFIRM]
            R = np.subtract(Fv, Mv)
            if p == "gate":
                mR, a, b, pR = sign(R)
                print(f"  {p}: R {mR:+.3f} ({a}:{b}, p = {pR:.4f}) CI {ci95(R)[1]:+.3f} {ci95(R)[2]:+.3f}")
                continue
            Pv = [score(world, out[(sd, plus(world, p))], keys) for sd in CONFIRM]
            A = np.subtract(Pv, Ev)
            I = R - A
            mI, a, b, pI = sign(I)
            _, loI, hiI = ci95(I)
            mR, aR, bR, pR = sign(R)
            v = ("함께여야만(시너지)" if pI < 0.005 and mI >= DELTA else "대신하는 부품 있음(중복)" if pI < 0.005 and mI <= -DELTA
                 else "방해" if pR < 0.005 and mR <= -DELTA else "효과 없음" if -DELTA < loI and hiI < DELTA else "판정 안 남")
            print(f"  {p}: R {mR:+.3f} ({aR}:{bR}) | A {float(np.mean(A)):+.3f} | I {mI:+.3f} [{loI:+.3f}, {hiI:+.3f}] "
                  f"({a}:{b}, p = {pI:.4f}) -> {v}")
    print("exit 0")
