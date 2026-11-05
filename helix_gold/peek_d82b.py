"""D82 second step, mechanism peek (a check, never a result): the NEG and CHAIN lives of seed 0 with "+unexpl" are cut after
session K (RIE_RESUME_STOP; own resume files, removed after); their written state is read for the predict-first record
only -- per element group (the four new words of the subject / everything else): moments recorded, the share answered
right (whole answer and body alone), and the Laplace "explained" value. No outcome key is read.
    python3 peek_d82b.py K"""
import os, pickle, subprocess, sys
import numpy as np
import run_long as RL
import run_d82 as D

k = int(sys.argv[1])
for name in ("neg", "chain"):
    cond = D.CONDS[name] + "+unexpl"
    rp = RL.resume_path(cond, 0)
    if os.path.exists(rp):
        os.remove(rp)
    r = subprocess.run([sys.executable, "-c", f"import run_long as RL, torch; torch.set_num_threads(1); RL.life({cond!r}, 0)"],
                       env=dict(os.environ, RIE_RESUME_STOP=str(k)), capture_output=True, text=True)
    st = pickle.load(open(rp, "rb"))
    me = st["vars"]["me"]
    w = me.w
    new = set(int(x) for x in getattr(w, "d72_words", []))
    print(f"peek {cond} seed 0 after session {st['i'] + 1} (cut exit {r.returncode}):")
    for which in ("whole", "body"):
        rec = getattr(me.model, f"unexpl_{which}", {})
        for grp, sel in (("the subject's new words", [e for e in rec if e in new]), ("all other elements", [e for e in rec if e not in new])):
            h = sum(rec[e][0] for e in sel); n = sum(rec[e][1] for e in sel)
            ex = [(rec[e][0] + 1) / (rec[e][1] + 2) for e in sel]
            print(f"  {which:5s} {grp:24s}: elements {len(sel):4d}, element-moments {n:6d}, right share {h / max(n, 1):.3f}, "
                  f"explained median {np.median(ex) if ex else float('nan'):.3f} min {min(ex) if ex else float('nan'):.3f}")
    os.remove(rp)
print("exit 0")
