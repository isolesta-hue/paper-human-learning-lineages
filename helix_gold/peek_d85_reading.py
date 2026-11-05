"""D85 reading check (2026-10-25, a check, never a result; written before it is run): are the two keys that decide V1 "아직" --
"contain table right" and "multi trust", 1.000 in FP and 0.000 in every "+useful" condition from session 1 on -- reading
gaps, or a real loss? Finding 177 found "multi trust" a reading gap (confirmed) and left "contain table right" provisional.
Code reading (worldmodel.py): with "+useful" every answer goes through _use_term -> _use_view(parts that speak)._term, and
each view rebuilds its OWN books and tables; the original world model's refresh() is called only inside its own _term, which
"+useful" never calls -- so its books stay empty, its tracker trust stays (0, 0), and learn_rel() on it (what run_long's
"contain table right" calls) has no books to roll the stories out with.
Check, on the D85 AUPJ life (@ten, seed 0, ALL+useful+usepair@askback) cut after session K as peek_d85.py does (records and
tables only; no outcome key, no test item):
  (a) as the key reads it: the original's learn_rel() -> rel_effect[ANE], rel_effect[YEOPE]; its track_trust;
  (b) the original after refresh() (its books built from the same memory), learn_rel() and trusted() redone;
  (c) the view of the parts that speak in the heard contain stories' form, and the view of all parts that are on:
      learn_rel() and trusted() on each.
Reading fixed here: (a) empty / (0, 0) while (b) and (c) give ANE True, YEOPE False and a trust like FP's -> the two keys read
an object "+useful" never uses (a reading gap, confirmed); V1's two decided-worse keys are then not ability keys, and the
finding says so next to the registered verdict (which stays as registered). If (c) is wrong too, the table is really lost.
    python3 peek_d85_reading.py K [world=ten]"""
import os
import pickle
import subprocess
import sys
import time

import run_long as RL
import run_w7pilot as P
import worldmodel as WM

k = int(sys.argv[1])
world = sys.argv[2] if len(sys.argv) > 2 else "ten"
cond = P.cond(world, "ALL") + "+useful+usepair@askback"
rp = RL.resume_path(cond, 0)
if os.path.exists(rp):
    os.remove(rp)
t0 = time.time()
r = subprocess.run([sys.executable, "-c", f"import run_long as RL, torch; torch.set_num_threads(1); RL.life({cond!r}, 0)"],
                   env=dict(os.environ, RIE_RESUME_STOP=str(k)), capture_output=True, text=True)
st = pickle.load(open(rp, "rb"))
os.remove(rp)
wm = st["vars"]["me"].model.wm
w = wm.learner.w
pof = w.particle_of
print(f"reading check {cond} seed 0 after session {st['i'] + 1} (cut exit {r.returncode}, {time.time() - t0:.0f} s)")


def show(label, obj):
    obj.refresh()                                   # what a view does in its own _term before it answers
    obj.rel_key = None
    obj.learn_rel()
    ane, yeo = obj.rel_effect.get(pof.get("ANE")), obj.rel_effect.get(pof.get("YEOPE"))
    obj.track_key = None
    obj.trusted()
    hit, n = obj.track_trust
    right = ane is True and yeo is False
    print(f"  {label:44s} books {len(obj.books):3d} | rel_effect ANE {ane} YEOPE {yeo} -> table right {float(right):.0f}"
          f" | track_trust {hit}/{n} -> multi trust {hit / max(n, 1):.3f}")


on = [(p, a) for p, a in WM.GATED if getattr(wm, a, False)]
heard = set(tuple(x) for x in wm.use_heard)
cont = [list(s) for cat in w.categories[1:] for kd, s, _ in cat.get("heard", []) if kd == "contain-heard" and tuple(s) in heard]
sig = wm.use_sig(cont[0][:-1]) if cont else ()
speak = frozenset(a for p, a in on if wm.use_say(p, sig))
print(f"  as measured (a): original books {len(wm.books)}, rel_effect {dict(wm.rel_effect)}, track_trust {wm.track_trust}")
v_c = wm._use_view(speak)
v_all = wm._use_view(frozenset(a for _, a in on))
show("(b) original after refresh()", wm)
show(f"(c) view speaking in the contain form {sorted(speak)}", v_c)
show("(c) view of all parts that are on", v_all)
