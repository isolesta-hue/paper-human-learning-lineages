"""T2 regression (2026-10-28, CLAUDE.md 실-3 -- written before it is run): the "+tlwhen" / "+tlpred" code (worldmodel:
eonje_tok, tl_when_t / tl_when_table / tl_when_answer, the kind choice in tl_learn, the "when" block in _term, the view's
reset; run_long's two flags) must leave every brain without the two flags unchanged -- also T1's "+timeline" brain.
Five cached lives, their first 3 sessions lived again with the code now (RIE_RESUME_STOP=3) -- every key both carry equal
(repr); keys only the new life has must be records added after the cache (d72pick, d93, d94, tl, use timeline):
the bell world's base brain (run_q26.GB, seed 0), the relation world's GT0 (run_d93.GT0, seed 1), the "@sp" base brain of
D93 (b) (seed 0), the "@when" base brain of D94 (seed 1), and T1's GTS (run_timeline.GTS, seed 1).
(The not-chosen lives NW / NR of run_t2.py are the full-life checks of the flags where they are inert: N1, N2.)
    python3 check_t2_reg.py"""
import run_d93 as D93
import run_d93b as B
import run_d94 as D94
import run_q26 as Q26
import run_timeline as T1
from check_timeline_reg import compare, live
import os
import pickle
import run_long as RL

NEW_REC = ("d72pick ", "d93", "d94", "tl ", "use timeline")

if __name__ == "__main__":
    ok = True
    for name, cond, seed in (("bell GB", Q26.GB, 0), ("relation GT0", D93.GT0, 1), ("@sp FULL", B.full("SP"), 0),
                             ("@when W94", D94.W94, 1), ("T1 GTS (+timeline v1)", T1.GTS, 1)):
        cached = pickle.load(open(os.path.join(RL.CACHE, f"seed{seed}_{cond}.pkl"), "rb"))[:3]
        bad = compare(live(cond, seed), cached, NEW_REC)
        ok &= not bad
        print(f"OFF {name} seed {seed}: {'every common key equal' if not bad else 'DIFFERS ' + str(bad[:6])}", flush=True)
    print("REGRESSION", "PASS" if ok else "FAIL")
