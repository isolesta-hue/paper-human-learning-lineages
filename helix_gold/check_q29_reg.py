"""Q29 knob regression, the keys both lives have (2026-10-27; written before it is run, after check_q29_knob.out's first
line read "DIFFERS"). check_q29_knob.py compared every key of P's first 3 sessions lived again with the cached life's,
the keys only one side has included -- and the cached P lives (finding 180, seed 0 cached 10-26 05:45Z) predate the
"d72pick" records (Q28, commit a0d11665, 10-26 16:44Z), so a life lived now has keys the cache lacks. The differing keys
it printed were all "d72pick"; that the learning is the same is an inference until this runs (CLAUDE.md 결-3).
Here: P ("+play") on seed 0, sessions 1-3 lived again (RIE_RESUME_STOP=3) against the cache -- (1) every key both have
must be equal (repr); (2) the keys only the new life has must all be records added after the cache ("d72pick ..."); (3)
no key may be only in the cache. PASS -> play.py's change ("+playnear") left the other arms unchanged.
    python3 check_q29_reg.py"""
import os
import pickle
import subprocess
import sys

import run_long as RL
from run_d89 import P

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    rp = RL.resume_path(P, 0)
    if os.path.exists(rp):
        os.remove(rp)
    subprocess.run([sys.executable, "-c", f"import run_long as RL, torch; torch.set_num_threads(1); RL.life({P!r}, 0)"],
                   env=dict(os.environ, RIE_RESUME_STOP="3"), cwd=HERE, capture_output=True)
    again = pickle.load(open(rp, "rb"))["vars"]["steps"]
    os.remove(rp)
    cached = pickle.load(open(os.path.join(RL.CACHE, f"seed0_{P}.pkl"), "rb"))[:3]
    ok = len(again) == len(cached) == 3
    for i, (a, b) in enumerate(zip(again, cached)):
        both = set(a) & set(b)
        diff = sorted(k for k in both if repr(a[k]) != repr(b[k]))
        new = sorted(set(a) - set(b))
        gone = sorted(set(b) - set(a))
        new_bad = [k for k in new if not k.startswith("d72pick ")]
        ok &= not diff and not new_bad and not gone
        print(f"session {i + 1}: keys both {len(both)}, differing {len(diff)} {diff[:6]}; only new {len(new)} "
              f"(not d72pick: {new_bad[:6]}); only cached {len(gone)} {gone[:6]}")
    print("REGRESSION (keys both have)", "PASS" if ok else "FAIL")
