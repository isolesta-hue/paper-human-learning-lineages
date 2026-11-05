"""T3 smoke check (2026-10-28; written before it is run, before T3's pre-registration is fixed -- not a judgment): the
time-axis part has only lived in its own worlds ("@d72..." and "@when"); switched on in the base brain's three other homes --
the bell world "@d72next", "@sp" + "@askback", "@ten" + "@askback" -- each edition (the general reader "+tlgen" and Q33's
hand-made "+tlwhen") must live without an error. Seed 99 (outside T3's seeds 0-9), the first 2 sessions only
(RIE_RESUME_STOP=2, nothing cached). Printed per life: sessions lived, the part's record count ("tl ..." keys), whether
the part spoke ("use timeline said rows"), and the general reader's binding record -- records, not results.
    python3 check_t3_smoke.py"""
import os
import pickle
import subprocess
import sys

import run_d93b as B
import run_long as RL
import run_q26 as Q26
import run_w7pilot as P

HERE = os.path.dirname(os.path.abspath(__file__))

GEN = "+timeline+tlpred+tlquiet+tlgen"
HAND = "+timeline+tlwhen+tlpred+tlquiet"


def live(cond, seed, n):
    """check_timeline_reg.live, keeping the child's error output"""
    rp = RL.resume_path(cond, seed)
    if os.path.exists(rp):
        os.remove(rp)
    r = subprocess.run([sys.executable, "-c", f"import run_long as RL, torch; torch.set_num_threads(1); RL.life({cond!r}, {seed})"],
                       env=dict(os.environ, RIE_RESUME_STOP=str(n)), cwd=HERE, capture_output=True, text=True)
    if not os.path.exists(rp):
        raise RuntimeError(f"no session state (exit {r.returncode}):\n" + "\n".join(r.stderr.splitlines()[-25:]))
    steps = pickle.load(open(rp, "rb"))["vars"]["steps"]
    os.remove(rp)
    return steps


def homes(ed):
    return (("bell", Q26.GB + ed), ("@sp", P.cond("sp", "ALL") + B.TAIL + ed + "@askback"),
            ("@ten", P.cond("ten", "ALL") + B.TAIL + ed + "@askback"))


if __name__ == "__main__":
    ok = True
    for en, ed in (("GEN", GEN), ("HAND", HAND)):
        for wn, cond in homes(ed):
            try:
                steps = live(cond, 99, n=2)
                e = steps[-1]
                tl = sorted(k for k in e if k.startswith("tl "))
                print(f"{en} {wn}: {len(steps)} sessions, {len(tl)} 'tl' keys, use timeline said rows "
                      f"{e.get('use timeline said rows', 0)}, says in {e.get('use timeline says in', 0)}; "
                      f"tl gen bind {e.get('tl gen bind', '-')!r}", flush=True)
                ok &= len(steps) == 2
            except Exception as x:
                ok = False
                print(f"{en} {wn}: ERROR {x}", flush=True)
    print("SMOKE PASS" if ok else "SMOKE FAIL")
