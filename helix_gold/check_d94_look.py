"""D94 seed-0 look and records regression (2026-10-27, written before it is run; CLAUDE.md 실-4 step 1 and 실-3): the base
brain in "@when" (run_d94.W94), seed 0, the first 3 sessions, lived twice -- with the "when" probe's records and with
when_probe.d94_keys replaced by a no-op. (1) Every key but the "d94" records must be equal (repr): the records must not
move the learner. (2) The look: the records' keys per session -- does the probe measure what it is meant to (t found,
t right, table right, speaks, tstamp against brain)? Seed 0 is then out of the judged seeds (1-10).
    python3 check_d94_look.py"""
import os
import pickle
import subprocess
import sys

import run_d94 as D
import run_long as RL

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    steps = {}
    for name, noop in (("records", False), ("no-op", True)):
        rp = RL.resume_path(D.W94, 0)
        if os.path.exists(rp):
            os.remove(rp)
        code = ("import run_long as RL, when_probe, torch; torch.set_num_threads(1)\n"
                + ("when_probe.d94_keys = lambda *a, **k: {}\n" if noop else "") + f"RL.life({D.W94!r}, 0)")
        r = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, RIE_RESUME_STOP="3"), cwd=HERE,
                           capture_output=True, text=True)
        if not os.path.exists(rp):
            print(f"{name}: no resume file (exit {r.returncode})\n{r.stderr[-2000:]}")
            sys.exit(1)
        steps[name] = pickle.load(open(rp, "rb"))["vars"]["steps"]
        os.remove(rp)
    a, b = steps["records"], steps["no-op"]
    diff = [(i + 1, k) for i, (x, y) in enumerate(zip(a, b)) for k in set(x) | set(y)
            if not k.startswith("d94") and repr(x.get(k)) != repr(y.get(k))]
    has = any(k.startswith("d94 ") for x in a for k in x) and not any(k.startswith("d94") for y in b for k in y)
    print(f"REGRESSION sessions {len(a)} / {len(b)}; every other key equal {not diff} {diff[:8]}; records present / absent {has}")
    print("RECORDS REGRESSION", "PASS" if not diff and has and len(a) == len(b) else "FAIL")
    for i, s in enumerate(a):
        keys = {k: round(v, 3) for k, v in s.items() if k.startswith("d94 ") and isinstance(v, float)}
        print(f"LOOK session {i + 1}: when to {s.get('when to')} | {keys}")
