"""Q26 regression (2026-10-26, written before it is run; CLAUDE.md 실-3). The user (10-26): "1.너가 말한 추천을 전부 그렇게
진행해줘." -> Q26: finding 179's branch maker ("+branch") joins the learning device's base brain, the gate brain (finding
178: ALL parts + "+useful+usepair", the partner world "@askback" where it applies). Three code changes (worldmodel.py):
  (a) "branch" joins GATED -- graded and quieted like every part;
  (b) under "+useful" the copies that answer pass their branch rows to the original (run_schema3 lets those rows through
      the kind gate, finding 179 edition 2);
  (c) the gate also grades every part on the ordered record's NEXT-MOMENT questions (next_items: a verbless move and the
      moment before it holding the thing's "at"; context = that moment, answer = the arrival cell, scored over the arrival
      cells) -- without them the gate grades one moment at a time, the branch (which acts across moments) could never
      change a grade and would stay quiet. Worlds without verbless moves have no such question.
Checks (each life run with the new code from this worktree and cut after session K; compared key by key with its cached
life, NaN equal to NaN; in R1-R3 the two reading keys "contain table right" and "multi trust" are left out -- the Q25 fix
changed them on purpose after the caches were made, check_q25_reg.out):
  R1 AUPJ @ten seed 0 (the gate brain without "+branch") -> every key equal.
  R2 AUPJ @sp seed 0 -> every key equal.
  R3 AUPJB = AUPJ + "+branch" @ten seed 0 -> every key equal to AUPJ's cached life except the new records ("branch ...",
     "use branch ..."); "branch made" 0 in every session (no verbless move in @ten).
  R4 NB @d72next seed 0 (no "+useful": none of the three changes acts) -> every key equal (also guards the D89 extension,
     whose later pieces will run this code).
  R5 (mechanics, reported, not a decision): GB = the gate brain + "+branch" in @d72next seed 0, cut after session KB --
     per session: next-moment questions graded, "use branch net / changed / says in / said rows", "branch made", the bell
     items ("d72 next j"); and any error.
Fails if R1-R4 differ anywhere they must not; then the change is not used.
    python3 check_q26_reg.py [K=4] [KB=8]"""
import os
import pickle
import subprocess
import sys

import numpy as np

import run_long as RL
import run_w7pilot as P
from run_d89 import NB

K = int(sys.argv[1]) if len(sys.argv) > 1 else 4
KB = int(sys.argv[2]) if len(sys.argv) > 2 else 8
AUPJ = {w: P.cond(w, "ALL") + "+useful+usepair@askback" for w in ("ten", "sp")}
AUPJB = P.cond("ten", "ALL") + "+useful+usepair+branch@askback"
GA = "both@ascii@d72next" + P.BASE + P.FIT["ten"] + P.EXTRA["ten"] + "+epi+useful+usepair"
GB = GA + "+branch"


def run(cond, stop):
    rp = RL.resume_path(cond, 0)
    if os.path.exists(rp):
        os.remove(rp)
    r = subprocess.run([sys.executable, "-c", f"import run_long as RL, torch; torch.set_num_threads(1); RL.life({cond!r}, 0)"],
                       env=dict(os.environ, RIE_RESUME_STOP=str(stop)), capture_output=True, text=True)
    if not os.path.exists(rp):
        return None, r.returncode, r.stderr[-2000:]
    st = pickle.load(open(rp, "rb"))
    os.remove(rp)
    return st, r.returncode, r.stderr[-2000:]


def diff(new, old, skip=()):
    bad = {}
    for i, (a, b) in enumerate(zip(new, old)):
        for k in sorted(set(a) | set(b)):
            if k.startswith(skip):
                continue
            x, y = a.get(k, "MISSING"), b.get(k, "MISSING")
            try:
                eq = (np.isnan(x) and np.isnan(y)) or x == y
            except TypeError:
                eq = repr(x) == repr(y)
            if not eq:
                bad.setdefault(k, []).append((i + 1, x, y))
    return bad


ok_all = True
READING = ("contain table right", "multi trust")   # changed on purpose by the Q25 fix (check_q25_reg.out); caches older
for tag, cond, ref, skip in (("R1", AUPJ["ten"], AUPJ["ten"], READING), ("R2", AUPJ["sp"], AUPJ["sp"], READING),
                             ("R3", AUPJB, AUPJ["ten"], READING + ("branch", "use branch")), ("R4", NB, NB, ())):
    st, rc, err = run(cond, K)
    if st is None:
        print(f"{tag} {cond}: NO STATE (exit {rc}) {err}")
        ok_all = False
        continue
    new = st["vars"]["steps"]
    old = pickle.load(open(f"{RL.CACHE}/seed0_{ref}.pkl", "rb"))[:len(new)]
    bad = diff(new, old, skip)
    extra = ""
    if tag == "R3":
        made = [s.get("branch made", np.nan) for s in new]
        extra = f"; branch made per session {made}; use branch net {[s.get('use branch net', np.nan) for s in new]}"
        ok_all &= all(m == 0 for m in made)
    print(f"{tag} seed 0, sessions compared {len(new)} (cut exit {rc}): {len(bad)} keys differ{extra}")
    for k, v in list(bad.items())[:8]:
        print(f"    DIFF {k}: sessions {[s for s, _, _ in v][:8]} first new {v[0][1]!r} old {v[0][2]!r}")
    ok_all &= not bad
st, rc, err = run(GB, KB)
if st is None:
    print(f"R5 {GB}: NO STATE (exit {rc}) {err}")
    ok_all = False
else:
    wm = st["vars"]["me"].model.wm
    print(f"R5 GB @d72next seed 0 cut after session {KB} (exit {rc}); next-moment questions now {len(wm.next_items())}")
    for i, s in enumerate(st["vars"]["steps"]):
        print(f"    s{i + 1}: use branch net {s.get('use branch net', np.nan)} changed {s.get('use branch changed', np.nan)} "
              f"says in {s.get('use branch says in', np.nan)}/{s.get('use branch forms', np.nan)} said rows "
              f"{s.get('use branch said rows', np.nan)}; branch made {s.get('branch made', np.nan)} (bells "
              f"{s.get('branch bell made', np.nan)}); d72 next {[round(s.get(f'd72 next {j}', np.nan), 3) for j in range(4)]} "
              f"k {[s.get(f'd72 k{j}', np.nan) for j in range(4)]}")
    print("    gate's other parts speaking (says in / forms) at the cut: " + ", ".join(
        f"{p_} {st['vars']['steps'][-1].get(f'use {p_} says in', np.nan):.0f}/{st['vars']['steps'][-1].get(f'use {p_} forms', np.nan):.0f}"
        for p_, _ in __import__("worldmodel").GATED if f"use {p_} forms" in st["vars"]["steps"][-1]))
print("REGRESSION", "PASS" if ok_all else "FAIL")
