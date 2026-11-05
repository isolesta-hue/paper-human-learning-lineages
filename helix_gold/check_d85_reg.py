"""D85 regression (before any D85 life): the new code (partner.py, "+usepair" in worldmodel.grade_use, the two "@ask..." world
flags) must change nothing when its flags are off. The finding-177 life @sp ALL+useful seed 0 is run again with the new code
and compared key by key with its cached life (every session, every key)."""
import os
import pickle
import sys

import numpy as np
import torch

import run_long as RL
import run_w7pilot as P

torch.set_num_threads(1)
c, sd = P.cond("sp", "ALL") + "+useful", 0
rp = RL.resume_path(c, sd)
# a run cut by the background time limit leaves its own resume file (written by THIS code): the life continues from it,
# which gives the same values as a straight run (D11, regress_o8.out)
if os.path.exists(rp):
    print(f"resuming the regression life from its own resume file (session {pickle.load(open(rp, 'rb'))['i'] + 1})")
old = pickle.load(open(f"{RL.CACHE}/seed{sd}_{c}.pkl", "rb"))
new = RL.life(c, sd)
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
print(f"life regression {c} seed {sd}: sessions new {len(new)} old {len(old)}; {len(bad)} keys differ")
for k, v in bad.items():
    print(f"  {k}: sessions {[s for s, _, _ in v][:8]} first new {v[0][1]!r} old {v[0][2]!r}")
if os.path.exists(rp):
    os.remove(rp)
print("exit 0")
