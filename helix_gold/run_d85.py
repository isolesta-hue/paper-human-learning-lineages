"""D85 (2026-10-24): the reactive partner and the pair rule -- can the parts learn WHERE to speak once the two roots of
finding 177 are met? Written and fixed BEFORE any life of this test (the premise peek peek_d85.py read heard material only:
no outcome key, no test item).

The user (10-24): "응, 추천대로 해줘." = (가) for D82 + D83 together: a small reactive-partner world (questions in question
forms, the answer given back) with a no-answer control. The premise peek (peek_d85_ten6.out, @ten ALL+useful seed 0 after
session 6) split finding 177's one root in two, so D85 meets both:
  FORM -- the particle binder changed 0 of 38 heard Korean stories (their scene gives the start) and is right in all 38 once
          the scene is taken away -> the world "@askback" (partner.py): every heard moment that tells its start in words is
          asked again from the words alone, and the end cell is given back. Control "@asknone": the question, no answer.
  PAIR -- in the heard contain stories the tracker alone is right beside (+10) and wrong inside (-10), the container alone
          changes nothing, the two together are right in 20 of 20 -> the gate rule "+usepair" (worldmodel.grade_use): a part
          that changes nothing alone in a form is graded once more together with each part that changed answers there
          but not enough to speak; the pair speaks when its net is > 0.

Conditions (run_w7pilot.py's FIT / ALL and part lists unchanged; worlds "@ten" and "@sp"; X@askback = the partner world):
  F     = FIT                                   seeds 0-9  cached (D69)
  AU    = ALL + "+useful"                       seeds 0-9  cached (D83, finding 177)
  FP    = FIT @askback                          seeds 0-9  NEW (the partner's effect on the human-picked brain; V1's comparator)
  AUPJ  = ALL + "+useful+usepair" @askback      seeds 0-9  NEW (both fixes)
  AUNJ  = ALL + "+useful+usepair" @asknone      seeds 0-2  NEW (reference: the question without the answer)
  SUPJ  = ALL + "+useful+usepair+useshuf" @askback  seeds 0-2  NEW (shuffle reference: each part reads another's record)
  AUP   = ALL + "+useful" @askback              @ten seeds 0-2  NEW (2x2 cell: the partner only; report only)
  AUJ   = ALL + "+useful+usepair"               @ten seeds 0-2  NEW (2x2 cell: the pair rule only; report only)
First stage = 10 seeds (CLAUDE.md 실-4: finding 177's story / contain keys sat at 1.000 vs 0.000-0.35 from early sessions;
10:0 gives p = 0.002). "Decided" = sign test p < 0.005 over the 10 seeds with |mean| >= 0.02 (run_d69.decided).
Readings (pre-registered):
  V1 (main) per world, the R1 keys (the pilot's MAIN + COMMON prefixes, body keys excluded): AUPJ - FP at the end.
     "회복" when no R1 key is decided worse; else "아직" with the keys. Keys decided better are listed too.
  V2 per world, the same keys: FP - F. "해 없음" when none is decided worse; else "손해" with the keys (the partner world's
     side effect on the human-picked brain). Keys decided better are listed (the body may learn the question form).
  V3 mechanism (AUPJ): per part -- forms recorded, forms it speaks in, all-forms net / changed, answer rows it spoke in;
     the pairs that earned a say (share of seeds with "use pair contain+track"); the share of answer decisions made by the
     all-forms record; the story keys ("story", "story wm fired", "story wm right") and "contain in" / "contain by": F / AU /
     FP / AUPJ side by side; the partner's exchanges per life ("partner added").
  V4 every numeric key both carry: decided moves AUPJ - FP and FP - F, each direction.
  V5 cost AUPJ / FP and FP / F (reference-job units, D51), peak memory.
  REF (CLAUDE.md 실-2; seeds 0-2, direction only): on the R1 keys AU harmed in finding 177 (story, contain) -- for AUPJ,
     AUNJ, SUPJ: how many sit 3:0 below FP with mean <= -0.02. Expected: AUNJ keeps the story keys down (no answer, no record
     for the binder in the question form) and recovers contain (the pair rule needs no partner); SUPJ stays down. If AUNJ also
     recovers the story keys, the finding does NOT say that the answer given back is what earned the binder its say. The
     "always quiet" floor is finding 177's QU (no partner; reported, not judged).
  2x2 (D70; @ten seeds 0-2, report only): AU / AUP / AUJ / AUPJ on the story and contain keys -- additive / overlap /
     synergy / interference. Expected: AUP lifts story only, AUJ contain only, AUPJ both. Interference (AUPJ 3:0 below the
     better single cell on a key) is reported and put to the user before anything becomes a default.
  BODY (report only, CLAUDE.md 판-4): "story body" (the stories with the world model silent; measured only in the partner
     worlds, so F and AU have none): FP's first and last session, and seeds 0-2 AUPJ vs AUNJ -- does the body itself learn
     the question form from the answers given back?
Decision (fixed here): V1 "회복" and V2 "해 없음" in both worlds -> written as a finding and proposed to the user: the learning-
device line (and D81's "brain that measures learning" in edition v2) lets the gate choose its parts (ALL+useful+usepair)
instead of the human FIT rule, which stays as the max brain (CLAUDE.md 설-7). Else the finding says which parts the gate keeps
or quiets wrongly and why; nothing becomes a default. A key with |mean| >= 0.02 but not decided is reported as undecided; 30
seeds only if such a key alone stands between the verdicts (실-4).
What decision it changes: whether Dami's own gate can replace the human FIT rule (설-7) in the learning-device line.
Which in-session decisions the new parts enter (설-10 (4)): the gate decides which parts speak whenever the world model answers
(measurement and the question answers); practice choices stay with the body alone (unchanged). The partner's exchanges are
heard material (practised like any heard sentence).
What this assumes: a question form = the set of element kinds a question holds (a human-given kind label, as D83); pairs only
(no triples); a "half part" = changed answers in the form with net <= 0; the partner rule meets only the Korean stories in
these two worlds (partner.py) and its question has the SAME kind set as the test story (the test adds a distractor phrase of
the same kinds) -- so the story reading says "a part earns its say once its form is met with an answer", not "transfer to
an unmet form"; two worlds, 10 seeds; the partner world changes the life's random draws (paired by seed, not by stream).
    python3 run_d85.py [N_SEEDS=10] [WORKERS=3]
"""
import os
import pickle
import re
import sys

import numpy as np

import run_d69 as D69
import run_long as RL
import run_w7pilot as P
import worldmodel as WM

COND = {"F": lambda w_: P.cond(w_, "FIT"), "AU": lambda w_: P.cond(w_, "ALL") + "+useful",
        "FP": lambda w_: P.cond(w_, "FIT") + "@askback",
        "AUPJ": lambda w_: P.cond(w_, "ALL") + "+useful+usepair@askback",
        "AUNJ": lambda w_: P.cond(w_, "ALL") + "+useful+usepair@asknone",
        "SUPJ": lambda w_: P.cond(w_, "ALL") + "+useful+usepair+useshuf@askback",
        "AUP": lambda w_: P.cond(w_, "ALL") + "+useful@askback",
        "AUJ": lambda w_: P.cond(w_, "ALL") + "+useful+usepair"}
STORY = ("story", "story wm fired", "story wm right")
CONTAIN = ("contain in", "contain by")
end, decided, r1_keys, units = D69.end, D69.decided, D69.r1_keys, D69.units


def flag_check():
    """CLAUDE.md 실-6: the new flags against every existing flag literal and against each other (substring both ways)."""
    lits = set()
    for f in ("run_long.py", "integrated.py", "worldmodel.py", "data_ascii.py"):
        lits |= set(re.findall(r'"([+@\-][A-Za-z0-9_]+)" in cond', open(f).read()))
    new = ("+usepair", "@askback", "@asknone")
    old = lits - set(new)
    return [(a, b) for a in new for b in old | set(new) if a != b and (a in b or b in a)] + P.flag_check()


def mean_end(S, k):
    return float(np.nanmean([end(s, k) for s in S])) if S else np.nan


if __name__ == "__main__":
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    bad = flag_check()
    assert not bad, f"flag collision: {bad}"
    seeds, ref_seeds = list(range(n_seeds)), [0, 1, 2]
    # the new main lives first (a "@ten" life next to a "@sp" life), then the references, then the 2x2 cells, then the cache
    tasks = ([(sd, COND[x](w_)) for sd in seeds for x in ("AUPJ", "FP") for w_ in P.FIT] +
             [(sd, COND[x](w_)) for sd in ref_seeds for x in ("AUNJ", "SUPJ") for w_ in P.FIT] +
             [(sd, COND[x]("ten")) for sd in ref_seeds for x in ("AUP", "AUJ")] +
             [(sd, COND[x](w_)) for x in ("F", "AU") for w_ in P.FIT for sd in seeds])
    res = RL.map_lives(tasks, workers)
    if any(r is None for r in res):            # a queue piece ended at its deadline: no table yet
        print(f"PIECE DEADLINE: {sum(r is not None for r in res)} of {len(res)} lives ready -- no table", flush=True)
        sys.exit(0)
    out = dict(zip(tasks, res))
    print(f"=== D85 reactive partner + pair rule: ALL+useful+usepair@askback vs FIT@askback, {n_seeds} seeds ===")
    print("flag check: no collision")
    for w_ in P.FIT:
        S = {x: [out[(sd, COND[x](w_))] for sd in seeds] for x in ("F", "AU", "FP", "AUPJ")}
        R = {x: {sd: out[(sd, COND[x](w_))] for sd in ref_seeds} for x in ("AUNJ", "SUPJ")}
        keys = r1_keys(w_, S["F"][0])
        fit = set(P.FIT[w_].strip("+").split("+"))
        print(f"--- @{w_}: FIT {P.FIT[w_]} | ALL adds {P.EXTRA[w_]} | partner exchanges per life "
              f"{np.nanmedian([end(s, 'partner added') for s in S['FP']]):.0f}")
        verdict = {}
        for x, base, name in (("AUPJ", "FP", "V1 AUPJ - FP"), ("FP", "F", "V2 FP - F")):
            worse, better, undecided = [], [], []
            print(f"  {name} (R1 keys, end; mean {base} / mean {x} / mean diff / sign p)")
            for k in keys:
                d = [end(S[x][i], k) - end(S[base][i], k) for i in range(n_seeds)]
                dec, m, p = decided(d)
                print(f"    {k:36s} {mean_end(S[base], k):.3f} {mean_end(S[x], k):.3f} {m:+.3f} p={p:.3f}" +
                      ("  WORSE" if dec < 0 else "  BETTER" if dec > 0 else ""))
                (worse if dec < 0 else better if dec > 0 else undecided if abs(m) >= 0.02 else []).append(k)
            ok = not worse
            verdict[x] = ok
            lab = ("회복" if ok else "아직") if x == "AUPJ" else ("해 없음" if ok else "손해")
            print(f"  {name}: {lab} -- decided worse {worse if worse else 'none'}; decided better {better if better else 'none'};"
                  f" undecided |mean| >= 0.02: {undecided if undecided else 'none'}")
        q_fit, s_non = [], []
        print("  V3 AUPJ: part  forms recorded | forms it speaks in | all-forms net / changed | answer rows spoken (medians)")
        for p_, _ in WM.GATED:
            if f"use {p_} net" not in S["AUPJ"][0][-1]:
                continue
            med = {f: np.nanmedian([s[-1].get(f"use {p_} {f}", np.nan) for s in S["AUPJ"]])
                   for f in ("forms", "says in", "net", "changed", "said rows")}
            spoke = float(np.mean([s[-1].get(f"use {p_} said rows", 0) > 0 for s in S["AUPJ"]]))
            print(f"    {p_:8s} {'FIT' if p_ in fit else 'non':3s} {med['forms']:.0f} | {med['says in']:.0f} | "
                  f"{med['net']:+.0f} / {med['changed']:.0f} | {med['said rows']:.0f} (spoke in {spoke:.0%} of seeds)")
            if p_ in fit and spoke < 0.5:
                q_fit.append(p_)
            if p_ not in fit and spoke >= 0.5:
                s_non.append(p_)
        pair_keys = sorted({k for s in S["AUPJ"] for st in s for k in st if isinstance(k, str) and k.startswith("use pair ")})
        for k in pair_keys:
            share = float(np.mean([any(st.get(k, 0) > 0 for st in s) for s in S["AUPJ"]]))
            print(f"    {k}: earned a say at some grading in {share:.0%} of seeds")
        bo = np.nanmedian([s[-1].get("use backoff share", np.nan) for s in S["AUPJ"]])
        print(f"  V3 AUPJ: FIT parts that never spoke (most seeds): {q_fit if q_fit else 'none'}; non-FIT parts that spoke: "
              f"{s_non if s_non else 'none'}; decisions by the all-forms record {bo:.3f}")
        print("  V3 keys (end, mean): " + "; ".join(
            f"{k}: F {mean_end(S['F'], k):.3f} AU {mean_end(S['AU'], k):.3f} FP {mean_end(S['FP'], k):.3f} "
            f"AUPJ {mean_end(S['AUPJ'], k):.3f}" for k in STORY + CONTAIN if k in S["F"][0][-1]))
        all_keys = sorted(k for k in S["F"][0][-1] if isinstance(k, str) and isinstance(S["F"][0][-1][k], D69.NUM)
                          and not k.startswith(("gate ", "use ", "partner ")))
        for x, base in (("AUPJ", "FP"), ("FP", "F")):
            mv = [decided([end(S[x][i], k) - end(S[base][i], k) for i in range(n_seeds)])[0] for k in all_keys]
            print(f"  V4 {x} - {base} over {len(all_keys)} keys: decided up {sum(1 for v in mv if v > 0)}, "
                  f"down {sum(1 for v in mv if v < 0)}")
        for x, base in (("AUPJ", "FP"), ("FP", "F")):
            ub = [units(COND[base](w_), sd) for sd in seeds]
            ux = [units(COND[x](w_), sd) for sd in seeds]
            print(f"  V5 cost {x} / {base} units {np.nanmean([u[0] for u in ux]) / np.nanmean([u[0] for u in ub]):.2f}; "
                  f"peak GB {base} {np.nanmax([u[1] for u in ub]):.2f}, {x} {np.nanmax([u[1] for u in ux]):.2f}")
        harmed = [k for k in STORY + CONTAIN if k in keys]
        cnt = {}
        for x, src in (("AUPJ", {sd: S["AUPJ"][sd] for sd in ref_seeds}), ("AUNJ", R["AUNJ"]), ("SUPJ", R["SUPJ"])):
            below = [k for k in harmed if all(end(src[sd], k) - end(S["FP"][sd], k) < 0 for sd in ref_seeds)
                     and np.mean([end(src[sd], k) - end(S["FP"][sd], k) for sd in ref_seeds]) <= -0.02]
            cnt[x] = below
            print(f"  REF {x} (seeds 0-2): of {len(harmed)} keys (story + contain), 3:0 below FP: {len(below)} {below}")
        story_from_answer = any(k in cnt["AUNJ"] for k in STORY if k in harmed)
        if w_ == "ten":
            print("  2x2 (@ten seeds 0-2, report only; end means): " + "; ".join(
                f"{k}: AU {mean_end([S['AU'][sd] for sd in ref_seeds], k):.3f} "
                f"AUP {mean_end([out[(sd, COND['AUP']('ten'))] for sd in ref_seeds], k):.3f} "
                f"AUJ {mean_end([out[(sd, COND['AUJ']('ten'))] for sd in ref_seeds], k):.3f} "
                f"AUPJ {mean_end([S['AUPJ'][sd] for sd in ref_seeds], k):.3f}" for k in STORY + CONTAIN if k in keys))
        print(f"  BODY story body (world model silent): FP first {np.nanmean([s[0].get('story body', np.nan) for s in S['FP']]):.3f}"
              f" -> end {mean_end(S['FP'], 'story body'):.3f} (whole brain {mean_end(S['FP'], 'story'):.3f}); seeds 0-2 AUPJ "
              f"{mean_end([S['AUPJ'][sd] for sd in ref_seeds], 'story body'):.3f} vs AUNJ (no answer) "
              f"{mean_end(list(R['AUNJ'].values()), 'story body'):.3f}")
        print(f"  DECISION @{w_}: V1 {'회복' if verdict['AUPJ'] else '아직'}, V2 {'해 없음' if verdict['FP'] else '손해'}; "
              f"reference AUNJ {'keeps the story keys down -- the answer given back earned the binder its say' if story_from_answer else 'recovers the story keys too -- do not say the answer given back did it'}")
