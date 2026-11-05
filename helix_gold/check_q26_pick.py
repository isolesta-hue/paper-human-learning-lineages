"""Q26 / Q28 mini-regression (2026-10-26, written before it is run): the "d72pick" record keys (run_long.d72_keys -- CLAUDE.md
실-8 (4) "틀리는 결": per wrong candidate, the share of items it wins) must add keys only. NB and P (finding 179 / D89) seed
0, cut after K sessions with this tree's code, against their cached lives: every key equal except the new "d72pick ..."
keys, which must be present. Fails otherwise.
    python3 check_q26_pick.py [K=2]"""
import os
import pickle
import subprocess
import sys

import numpy as np

import run_long as RL
from run_d89 import NB, P

K = int(sys.argv[1]) if len(sys.argv) > 1 else 2
ok_all = True
for name, cond in (("NB", NB), ("P", P)):
    rp = RL.resume_path(cond, 0)
    if os.path.exists(rp):
        os.remove(rp)
    r = subprocess.run([sys.executable, "-c", f"import run_long as RL, torch; torch.set_num_threads(1); RL.life({cond!r}, 0)"],
                       env=dict(os.environ, RIE_RESUME_STOP=str(K)), capture_output=True, text=True)
    st = pickle.load(open(rp, "rb"))
    os.remove(rp)
    new = st["vars"]["steps"]
    old = pickle.load(open(f"{RL.CACHE}/seed0_{cond}.pkl", "rb"))[:len(new)]
    bad, picks = {}, set()
    for i, (a, b) in enumerate(zip(new, old)):
        for k in sorted(set(a) | set(b)):
            if k.startswith("d72pick"):
                picks.add(k)
                continue
            x, y = a.get(k, "MISSING"), b.get(k, "MISSING")
            try:
                eq = (np.isnan(x) and np.isnan(y)) or x == y
            except TypeError:
                eq = repr(x) == repr(y)
            if not eq:
                bad.setdefault(k, []).append((i + 1, x, y))
    last = new[-1]
    ex = {k: round(last[k], 3) for k in sorted(picks)[:6]}
    print(f"{name} seed 0, sessions {len(new)} (cut exit {r.returncode}): {len(bad)} other keys differ; "
          f"d72pick keys {len(picks)}, e.g. {ex}")
    for k, v in list(bad.items())[:6]:
        print(f"    DIFF {k}: {v[:3]}")
    ok_all &= not bad and len(picks) > 0
print("REGRESSION", "PASS" if ok_all else "FAIL")
