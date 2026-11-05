"""D93 (b) smoke (2026-10-27, written before it is run): every new brain of run_d93b.py's screen lives its first session
(RIE_RESUME_STOP=1) -- a removed or lone part must not crash the life (a dead worker would stop the queue piece). Reported:
per condition, the exit and whether the first session's record was saved; the resume state is removed after. Records only
-- no result is read. SP's removals and adds of the parts that speak are not known before SP's FULL lives; the four the
cached D85 brain spoke with (wmrev, bind, track, contain) are smoked here, and any other part SP's FULL speaks with is
smoked before its screen piece.
    python3 check_d93b_smoke.py"""
import os
import subprocess
import sys
import time

import run_d93b as B
import run_long as RL

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    cs = B.conds("BELL", B.parts_of("BELL")) + B.conds("SP", ["wmrev", "bind", "track", "contain", "epi"])
    bad = []
    for c in cs:
        if os.path.exists(os.path.join(RL.CACHE, f"seed0_{c}.pkl")):
            continue
        rp = RL.resume_path(c, 0)
        if os.path.exists(rp):
            os.remove(rp)
        t0 = time.time()
        r = subprocess.run([sys.executable, "-c", f"import run_long as RL, torch; torch.set_num_threads(1); RL.life({c!r}, 0)"],
                           env=dict(os.environ, RIE_RESUME_STOP="1"), cwd=HERE, capture_output=True, text=True)
        ok = os.path.exists(rp)
        if ok:
            os.remove(rp)
        else:
            bad.append(c)
        print(f"{'ok  ' if ok else 'FAIL'} {time.time() - t0:5.0f} s  {c}" + ("" if ok else "\n" + r.stderr[-1200:]), flush=True)
    print("SMOKE", "PASS" if not bad else f"FAIL ({len(bad)})")
