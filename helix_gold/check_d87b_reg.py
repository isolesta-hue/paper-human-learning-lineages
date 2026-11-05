"""D87 section 6 regression (2026-10-26, before any D87-6 life; CLAUDE.md 실-3): the new code (worldmodel.learn_branches, the
"+branch" answer path, the copies' cache resets, run_long's flags and "branch ..." keys) must change nothing when its flags
are off. Finding 173's life NEXT (@d72next, the frozen D72 brain with the order device) seed 0 is run again with the new code
and compared key by key with its cached life (every session, every key; NaN equal to NaN). Pass = 0 keys differ.
Edition 1 passed (check_d87b_reg_ed1.out: 16 sessions, 0 keys differ). Edition 2 (2026-10-26) re-runs it after the branch
rows were added to worldmodel.term/_term and run_schema3's "+wmlast" block (D87 section 6 edition 2): with the flag off the
rows are None and nothing may change.
    python3 check_d87b_reg.py"""
import os
import pickle

import numpy as np
import torch

import run_long as RL
from run_d72d import NEXT

torch.set_num_threads(1)
sd = 0
rp = RL.resume_path(NEXT, sd)
if os.path.exists(rp):                     # a run cut by the background limit continues from its own resume file (D11)
    print(f"resuming the regression life from its own resume file (session {pickle.load(open(rp, 'rb'))['i'] + 1})")
old = pickle.load(open(f"{RL.CACHE}/seed{sd}_{NEXT}.pkl", "rb"))
new = RL.life(NEXT, sd)
bad = {}
for i, (a, b) in enumerate(zip(new, old)):
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k, "MISSING"), b.get(k, "MISSING")
        try:
            eq = (np.isnan(x) and np.isnan(y)) or x == y
        except TypeError:
            eq = repr(x) == repr(y)
        if not eq:
            bad.setdefault(k, []).append((i + 1, x, y))
print(f"life regression {NEXT} seed {sd}: sessions new {len(new)} old {len(old)}; {len(bad)} keys differ")
for k, v in bad.items():
    print(f"  {k}: sessions {[s for s, _, _ in v][:8]} first new {v[0][1]!r} old {v[0][2]!r}")
if os.path.exists(rp):
    os.remove(rp)
print("exit 0")
