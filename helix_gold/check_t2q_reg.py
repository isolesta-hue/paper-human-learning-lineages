"""Q33 regression (2026-10-28, CLAUDE.md 실-3 -- written before it is run): the "+tlquiet" code (worldmodel: tl_quiet /
tl_hush, tl_hushed(), the hush in term() and _use_term(); run_long: the flag, the switch at each session's start and before
its measurement, the record "use timeline hushed rows") must leave every brain without the flag unchanged -- also T2's
time-axis brains, which have the part but not the silence.
Five cached lives, their first 3 sessions lived again with the code now (RIE_RESUME_STOP=3) -- every key both carry equal
(repr); keys only the new life has must be records added after the cache (d72pick, d93, d94, tl, use timeline): T2's WT
(seed 1, the "when" world with the part), T2's GT2 (seed 1, the relation world with the part), the "@when" base brain W94
(seed 1), the bell world's base brain (run_q26.GB, seed 0), the "@sp" base brain of D93 (b) (seed 0).
    python3 check_t2q_reg.py"""
import os
import pickle

import run_d93b as B
import run_d94 as D94
import run_long as RL
import run_q26 as Q26
import run_t2 as T2
from check_timeline_reg import compare, live

NEW_REC = ("d72pick ", "d93", "d94", "tl ", "use timeline")

if __name__ == "__main__":
    ok = True
    for name, cond, seed in (("T2 WT (part, @when)", T2.WT, 1), ("T2 GT2 (part, relation world)", T2.GT2, 1),
                             ("@when W94", D94.W94, 1), ("bell GB", Q26.GB, 0), ("@sp FULL", B.full("SP"), 0)):
        cached = pickle.load(open(os.path.join(RL.CACHE, f"seed{seed}_{cond}.pkl"), "rb"))[:3]
        bad = compare(live(cond, seed), cached, NEW_REC)
        ok &= not bad
        print(f"OFF {name} seed {seed}: {'every common key equal' if not bad else 'DIFFERS ' + str(bad[:6])}", flush=True)
    print("REGRESSION", "PASS" if ok else "FAIL")
