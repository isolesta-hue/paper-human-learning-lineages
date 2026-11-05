"""Time-axis part regression (2026-10-27, CLAUDE.md 실-3 -- written before it is run): the "+timeline" code (worldmodel
GATED + tl_learn / tl_answer / timeline_items / tl_record, the story questions in grade_use, run_long's flag and record)
must leave every brain without the flag unchanged, and must change nothing in a world without the time axis's moments.
(1) OFF: four cached lives, their first 3 sessions lived again with the code now (RIE_RESUME_STOP=3) -- every key both carry
    equal (repr); keys only the new life has must be records added after the cache (d72pick ..., d93 ..., d94 ...):
    the bell world's base brain (run_q26.GB, seed 0), the relation world's GT0 (run_d93.GT0, seed 1), the "@sp" base brain
    of D93 (b) (seed 0), the "@when" base brain of D94 (seed 1).
(2) ON in worlds without move moments: the bell world's GB + "+timeline" (seed 0) and the "@sp" base brain + "+timeline"
    (seed 0), sessions 1-3, against the same brains without the flag lived again here -- every key equal but the part's own
    records ("tl ...", "use timeline ...").
    python3 check_timeline_reg.py"""
import os
import pickle
import subprocess
import sys

import run_d93 as D93
import run_d93b as B
import run_d94 as D94
import run_long as RL
import run_q26 as Q26

HERE = os.path.dirname(os.path.abspath(__file__))
NEW_REC = ("d72pick ", "d93", "d94", "tl ", "use timeline")


def live(cond, seed, n=3):
    rp = RL.resume_path(cond, seed)
    if os.path.exists(rp):
        os.remove(rp)
    subprocess.run([sys.executable, "-c", f"import run_long as RL, torch; torch.set_num_threads(1); RL.life({cond!r}, {seed})"],
                   env=dict(os.environ, RIE_RESUME_STOP=str(n)), cwd=HERE, capture_output=True)
    steps = pickle.load(open(rp, "rb"))["vars"]["steps"]
    os.remove(rp)
    return steps


def compare(a, b, allow):
    bad = []
    for i, (x, y) in enumerate(zip(a, b)):
        for k in set(x) | set(y):
            if k in x and k in y:
                if repr(x[k]) != repr(y[k]):
                    bad.append((i + 1, k))
            elif not k.startswith(allow):
                bad.append((i + 1, k, "only one side"))
    return bad


if __name__ == "__main__":                          # (the first run, 10-27, was started by an import -- the same code)
    ok = True
    for name, cond, seed in (("bell GB", Q26.GB, 0), ("relation GT0", D93.GT0, 1), ("@sp FULL", B.full("SP"), 0),
                             ("@when W94", D94.W94, 1)):
        cached = pickle.load(open(os.path.join(RL.CACHE, f"seed{seed}_{cond}.pkl"), "rb"))[:3]
        bad = compare(live(cond, seed), cached, NEW_REC)
        ok &= not bad
        print(f"OFF {name} seed {seed}: {'every common key equal' if not bad else 'DIFFERS ' + str(bad[:6])}", flush=True)
    for name, cond in (("bell GB", Q26.GB), ("@sp FULL", B.full("SP"))):
        on = cond.replace("@askback", "+timeline@askback") if "@askback" in cond else cond + "+timeline"
        bad = compare(live(on, 0), live(cond, 0), ("tl ", "use timeline"))
        ok &= not bad
        print(f"ON {name} seed 0 (no move moments): {'every key equal but the part records' if not bad else 'DIFFERS ' + str(bad[:6])}",
              flush=True)
    print("REGRESSION", "PASS" if ok else "FAIL")
