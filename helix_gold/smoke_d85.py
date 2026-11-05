"""D85 seed-0 test (CLAUDE.md 실-4 step 1; the first stage is already registered at 10 seeds in run_d85.py): AUPJ seed 0 in
both worlds -- no error, the partner's exchanges (212 per life), the gate's pair records, and the story / contain keys next to
the cached F and AU seed-0 lives. The lives are cached and reused by run_d85.py."""
import os
import pickle

import numpy as np

import run_d85 as D
import run_long as RL
import run_w7pilot as P

tasks = [(0, D.COND["AUPJ"]("ten")), (0, D.COND["AUPJ"]("sp"))]
res = RL.map_lives(tasks, 2)
for (sd, c), r in zip(tasks, res):
    w_ = "ten" if "@ten" in c else "sp"
    if r is None:
        print(f"@{w_}: not ready (deadline)")
        continue
    F = pickle.load(open(os.path.join(RL.CACHE, f"seed0_{D.COND['F'](w_)}.pkl"), "rb"))
    AU = pickle.load(open(os.path.join(RL.CACHE, f"seed0_{D.COND['AU'](w_)}.pkl"), "rb"))
    print(f"--- @{w_} AUPJ seed 0: sessions {len(r)}, partner added {D.end(r, 'partner added'):.0f}, pairs at the end "
          f"{D.end(r, 'use pairs'):.0f}")
    pk = sorted({k for st in r for k in st if isinstance(k, str) and k.startswith("use pair ")})
    for k in pk:
        print(f"    {k}: sessions with it {sum(1 for st in r if st.get(k, 0) > 0)}")
    for k in D.STORY + D.CONTAIN + ("story body",):
        print(f"    {k:18s} F {D.end(F, k):.3f}  AU {D.end(AU, k):.3f}  AUPJ {D.end(r, k):.3f}")
    for p_ in ("bind", "track", "contain", "wmctx"):
        print(f"    use {p_}: net {D.end(r, f'use {p_} net'):+.0f} forms {D.end(r, f'use {p_} forms'):.0f} says in "
              f"{D.end(r, f'use {p_} says in'):.0f} said rows {D.end(r, f'use {p_} said rows'):.0f}")
    print(f"    all-forms share {D.end(r, 'use backoff share'):.3f} (AU {D.end(AU, 'use backoff share'):.3f})")
print("exit 0")
