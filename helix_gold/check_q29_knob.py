"""Q29 knob check (2026-10-27; written and fixed BEFORE it is run): the play channel as a method-layer knob ("+playnear",
play.py) -- Dami plays only on a hunch near the threshold.

The user (10-27): "일단 내 질문에 대답하고 추천대로 진행을 해줘." -> Q29 closed as recommended: the play channel joins the
general learning device as a METHOD-LAYER KNOB (how much to play; CLAUDE.md 설-6 -- not a fixed default) moved by the
branch maker's own candidate statistics (설-10: the body-alone score never shows play's gain -- finding 180, P 0.081 vs NB
0.079 -- so the body's answers cannot move it). D93_DESIGN.md 11 fixed its form before this file: play only while an
undecided lag-1 candidate's binomial tail is below 1/2 (the evidence leans its way but has not crossed the branch
maker's threshold 0.01 / the number of candidates); with none that near, the act idles. No new constant.
(1) Regression (실-3): play.py's change leaves the other arms unchanged -- finding 180's P ("+play") on seed 0, its first
    3 sessions lived again (RIE_RESUME_STOP=3), every key equal (repr) to the cached life's first 3 sessions.
(2) Flag check (실-6): "+playnear" against every flag literal and world name in the code (substring both ways); "+play"
    inside it is intended (the play channel with another chooser); mode_of tests the longer flags first.
(3) The bell world (finding 180's brain and world), seeds 0-2 -- a few seeds, a direction check, not a judgment (Q29's
    recommendation: "손잡이 + 꼴이 다른 세상"; the judgment is D93 (c)): K = finding 180's NB + "+playnear" against the
    cached P (+play) and NB (no play) lives. Reported per seed and mean: END "next" pooled (run_d72d.end_mean, the D89
    main key), the acts, idle and skipped. HOLDS when mean(K - NB) > 0 and >= half of mean(P - NB), and K's acts <= P's.
DECISION: holds -> "+playnear" is the play channel's form in the general learning device (D93 (c) plays with it, the
relation world's act form widened there); fails -> reported, and the knob's signal asked again (Q29's "틀렸다는 신호": the
knob brain harmed or the gain gone).
What it assumes: the bell world (D72 subject 4, lag-1 rules), N_ACT 2 per bell room, the branch maker's threshold and
1/2. Cost: 3 lives (+ 3 sessions of one) in the bell world, one worker (the check job beside the queue piece).
    python3 check_q29_knob.py"""
import os
import pickle
import re
import subprocess
import sys

import numpy as np

import run_long as RL
from run_d72d import end_mean
from run_d89 import NB, P

HERE = os.path.dirname(os.path.abspath(__file__))
K = NB + "+playnear"
SEEDS = (0, 1, 2)


def total(r, key):
    return float(sum(s.get(key, 0.0) for s in r))


if __name__ == "__main__":
    lits = set()
    for f in ("run_long.py", "integrated.py", "worldmodel.py", "data_ascii.py", "play.py"):
        lits |= set(re.findall(r'"([+@\-][A-Za-z0-9_]+)"', open(os.path.join(HERE, f)).read()))
    bad = [b for b in lits - {"+playnear"} if ("+playnear" in b or b in "+playnear") and b != "+play"]
    print(f"FLAG CHECK \"+playnear\": {'clean' if not bad else 'COLLIDES ' + str(bad)} (\"+play\" inside it intended)")
    rp = RL.resume_path(P, 0)
    if os.path.exists(rp):
        os.remove(rp)
    subprocess.run([sys.executable, "-c", f"import run_long as RL, torch; torch.set_num_threads(1); RL.life({P!r}, 0)"],
                   env=dict(os.environ, RIE_RESUME_STOP="3"), cwd=HERE, capture_output=True)
    again = pickle.load(open(rp, "rb"))["vars"]["steps"]
    os.remove(rp)
    cached = pickle.load(open(os.path.join(RL.CACHE, f"seed0_{P}.pkl"), "rb"))[:3]
    diff = [(i + 1, k) for i, (a, b) in enumerate(zip(again, cached)) for k in set(a) | set(b) if repr(a.get(k)) != repr(b.get(k))]
    print(f"REGRESSION P seed 0, sessions 1-3 lived again vs cached: {len(again)} / {len(cached)} sessions, "
          f"{'every key equal' if not diff and len(again) == 3 else 'DIFFERS ' + str(diff[:8])}")
    res = RL.map_lives([(sd, K) for sd in SEEDS], 1)
    A = {c: [RL.one((sd, c)) for sd in SEEDS] for c in (P, NB)}
    A[K] = res
    for name, c in (("K +playnear", K), ("P +play", P), ("NB", NB)):
        print(f"{name}: END next " + " ".join(f"{end_mean(r, 'next'):.3f}" for r in A[c]) +
              f" (mean {np.mean([end_mean(r, 'next') for r in A[c]]):.3f}) | acts {[total(r, 'play acts') for r in A[c]]} "
              f"idle {[total(r, 'play idle') for r in A[c]]} skipped {[total(r, 'play skipped') for r in A[c]]}")
    dk = [end_mean(a, "next") - end_mean(b, "next") for a, b in zip(A[K], A[NB])]
    dp = [end_mean(a, "next") - end_mean(b, "next") for a, b in zip(A[P], A[NB])]
    acts_ok = all(total(a, "play acts") <= total(b, "play acts") for a, b in zip(A[K], A[P]))
    holds = np.mean(dk) > 0 and np.mean(dk) >= np.mean(dp) / 2 and acts_ok
    print(f"K - NB {[round(x, 3) for x in dk]} mean {np.mean(dk):+.3f} | P - NB {[round(x, 3) for x in dp]} mean "
          f"{np.mean(dp):+.3f} | K acts <= P acts {acts_ok}")
    print(f"CHECK {'HOLDS' if holds else 'FAILS'} -> DECISION "
          f"{'the knob is the play channel form for D93 (c)' if holds else 'report; ask about the knob signal again'}")
    print("exit 0")
