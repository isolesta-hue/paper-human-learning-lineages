"""D49 T0's regression is not empty (2026-11-03, after T0's PASS -- a check; nothing of T1 is judged or read here): the device
must really be on in the "+evdeg" lives. A "+evdeg" life whose hook did nothing would equal the old life trivially, and T0's
PASS would then say nothing about the device.

How: session 1 of the @grav seed 0 life of each T0 condition is run again in its own process with RIE_RESUME_STOP=1 (the life
writes its D11 state after session 1 and the process ends; the finished lives' caches are not touched -- a finished life is
never resumed, its cache comes first), the written state's world model is read (its class and the device's mode only), and
the state file is removed. T1's DEV ("+evfull") is read from the running life's own latest state (read only; not removed).
Nothing else is read from any state -- no record value.
PASS = old: worldmodel.WorldBooks (no device); "+evdeg": distev.DistBooks, mode "degen" with the parts' two readings
(once / until:edge+meet; none / follow) and carry off; "+evfull": distev.DistBooks, mode "full" with every reading, carry on.
    PYTHONDONTWRITEBYTECODE=1 python3 check_d49_on.py > check_d49_on.out
"""
import os
import pickle
import subprocess
import sys

import distev as DV
import run_d49 as D
import run_long as RL

SEED = 0


def state_of(cond, run):
    """the D11 state of (SEED, cond): made here after session 1 (run=True, then removed) or read as it is (run=False)"""
    p = RL.resume_path(cond, SEED)
    if run:
        if os.path.exists(p):
            sys.exit(f"a state file exists already -- not touched: {p}")
        env = dict(os.environ, RIE_RESUME_STOP="1", PYTHONDONTWRITEBYTECODE="1")
        env.pop("RIE_DEADLINE", None)
        r = subprocess.run([sys.executable, "-c", f"import run_long as RL; RL.life({cond!r}, {SEED})"], env=env)
        if r.returncode != 17:                      # run_long.resume_save ends the process with 17 after the given session
            sys.exit(f"the one-session run ended with {r.returncode} (expected 17)")
    with open(p, "rb") as f:
        st = pickle.load(f)
    if run:
        os.remove(p)
    return st


def describe(st):
    if "me" not in st["vars"]:
        return ("the learner was not written into the state", st.get("skipped"))
    wm = st["vars"]["me"].model.wm
    return (f"{type(wm).__module__}.{type(wm).__name__}", getattr(wm, "dev_mode", None), getattr(wm, "dev_moves", None),
            getattr(wm, "dev_rels", None), getattr(wm, "dev_carry", None), f"after session {st['i'] + 1} of {st['n']}")


def main():
    old, deg = D.GRAV, D.with_flag(D.GRAV, D.DEG)
    dev = dict(D.T1)["DEV"]
    want = {"old": ("worldmodel.WorldBooks", None, None, None, None),
            "+evdeg": ("distev.DistBooks", "degen") + DV.MODES["degen"],
            "+evfull": ("distev.DistBooks", "full") + DV.MODES["full"]}
    got = {"old": describe(state_of(old, True)), "+evdeg": describe(state_of(deg, True))}
    p = RL.resume_path(dev, SEED)
    got["+evfull"] = describe(state_of(dev, False)) if os.path.exists(p) else ("no state of the running DEV life yet",)
    ok = True
    for k in ("old", "+evdeg", "+evfull"):
        same = tuple(got[k][:5]) == want[k]
        ok &= same
        print(f"{k:8s} @grav seed {SEED}: {got[k]} -> {'as expected' if same else 'NOT AS EXPECTED'}", flush=True)
    print(f"CHECK: {'PASS -- the device is on in the device lives and off in the old ones' if ok else 'FAIL'}", flush=True)


if __name__ == "__main__":
    main()
