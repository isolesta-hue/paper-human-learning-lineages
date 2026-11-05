"""Q25 regression (2026-10-26, written before it is run): the reading-key fix of finding 178 (run_long.answering_view) must
change nothing but the two reading keys, and only under "+useful".
  F    = FIT @ten seed 0 (no "+useful": answering_view returns the world model itself) -> every key of every session equal
         to its cached life.
  AUPJ = ALL+useful+usepair@askback @ten seed 0 (D85's main condition) -> every key equal to its cached life EXCEPT
         "contain table right" and "multi trust", which now read the copy that answers and are expected at 1.000 in every
         session (FP's value; peek_d85_reading.out found the answering copy's table right and its trust 20/20 after session 1).
EDITION 2 (2026-10-26, after edition 1 FAILED its own expectation -- check_q25_reg_ed1.out): edition 1 found 0 other keys
differing in both lives (measuring moves no engine state), but "contain table right" stayed 0.0 in AUPJ: the fresh copy read
by answering_view had no start particle (learn_particles runs inside track_state, before the table; the fix called
learn_rel straight away), so its relation table was empty -- a bug of the fix. And "multi trust" read 0.8, 1, 1, 1, not 1
from the first session: the copy speaking in the multi form is not the contain form's copy that peek_d85_reading.out read
(expectation too strong). Edition 2: answering_view also runs learn_particles; expected now -- every other key equal (as
before), "contain table right" 1.0 in every AUPJ session; "multi trust" reported as read (no value fixed). And the side
remark of finding 178 is checked on the AUPJ state after session K: the ORIGINAL world model and a fresh copy of ALL parts,
each refreshed with learn_particles run first -- if their tables come out right, the remark ("a copy of all parts builds no
table") was the same missing step, and finding 178 is corrected.
Each life is run with the new code and cut after session K (RIE_RESUME_STOP, as peek_d85.py), and its first K sessions are
compared with the cached life, key by key (NaN equal to NaN). Fails if any other key differs: then measuring moved the
engine's state (CLAUDE.md 실-3) and the fix is not used.
    python3 check_q25_reg.py [K=4]"""
import os
import pickle
import subprocess
import sys

import numpy as np

import run_long as RL
import run_w7pilot as P

K = int(sys.argv[1]) if len(sys.argv) > 1 else 4
READING = {"contain table right", "multi trust"}
ok_all = True
for name, cond in (("F", P.cond("ten", "FIT")), ("AUPJ", P.cond("ten", "ALL") + "+useful+usepair@askback")):
    rp = RL.resume_path(cond, 0)
    if os.path.exists(rp):
        os.remove(rp)
    r = subprocess.run([sys.executable, "-c", f"import run_long as RL, torch; torch.set_num_threads(1); RL.life({cond!r}, 0)"],
                       env=dict(os.environ, RIE_RESUME_STOP=str(K)), capture_output=True, text=True)
    st = pickle.load(open(rp, "rb"))
    os.remove(rp)
    new = st["vars"]["steps"]
    old = pickle.load(open(f"{RL.CACHE}/seed0_{cond}.pkl", "rb"))[:len(new)]
    bad, reading = {}, {k: [] for k in READING}
    for i, (a, b) in enumerate(zip(new, old)):
        for k in sorted(set(a) | set(b)):
            x, y = a.get(k, "MISSING"), b.get(k, "MISSING")
            try:
                eq = (np.isnan(x) and np.isnan(y)) or x == y
            except TypeError:
                eq = repr(x) == repr(y)
            if k in READING:
                reading[k].append((i + 1, y, x))
            if not eq and not (name == "AUPJ" and k in READING):
                bad.setdefault(k, []).append((i + 1, x, y))
    print(f"{name} {cond} seed 0, sessions compared {len(new)} (cut exit {r.returncode}): {len(bad)} other keys differ")
    for k, v in bad.items():
        print(f"  DIFF {k}: sessions {[s for s, _, _ in v][:8]} first new {v[0][1]!r} old {v[0][2]!r}")
    for k, v in reading.items():
        print(f"  {k}: (session, old, new) {v}")
    expect = all(n_ == 1.0 for _, _, n_ in reading["contain table right"]) if name == "AUPJ" else \
        all(o_ == n_ for _, o_, n_ in sum(reading.values(), []))
    if name == "AUPJ":                              # finding 178's side remark, re-read with the particles learned first
        import worldmodel as WM
        wm = st["vars"]["me"].model.wm
        pof = wm.learner.w.particle_of
        on = frozenset(a for p, a in WM.GATED if getattr(wm, a, False))
        old_v = wm.use_views.pop(on, None)
        v_all = wm._use_view(on)
        for lab, obj in (("original", wm), ("copy of all parts", v_all)):
            obj.refresh()
            obj.learn_particles()
            obj.rel_key = None
            obj.learn_rel()
            obj.track_key = None
            obj.trusted()
            ane, yeo = obj.rel_effect.get(pof.get("ANE")), obj.rel_effect.get(pof.get("YEOPE"))
            print(f"  side remark, {lab}: ANE {ane} YEOPE {yeo} -> table right {ane is True and yeo is False}; "
                  f"trust {obj.track_trust[0]}/{obj.track_trust[1]}")
    ok_all &= not bad and expect
    print(f"  reading keys as expected: {expect}")
print("REGRESSION", "PASS" if ok_all else "FAIL")
