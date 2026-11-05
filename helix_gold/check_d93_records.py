"""D93 records regression (2026-10-27, CLAUDE.md 실-3 -- written before it is run): the relation probe's records
(rel_probe.d93_keys, run_long's "@d72rel" / "@d72tick" hook) must not move the learner -- it calls the body's
model.complete once more and draws from its own random streams only. GB@d72rel and GT0@d72tick (run_d93.GB / GT0),
seed 0, the first 3 sessions (RIE_RESUME_STOP=3), each lived twice: with the records and with d93_keys replaced by a
no-op. Every session's every key that is not a "d93" record must be equal (repr); the records must be there in the first
and absent in the second. Also printed: the records' cost (wall seconds of the two runs).
First run (10-27): FAIL in both worlds -- diagnosed in @d72rel: in all 3 sessions only three keys differed, "use rows", "use wmrev said rows" and
"use backoff share" (the world model's tallies of the questions it answers -- D83's records, read by nothing else): the
records' extra model.complete was counted. Every learning key was equal. Fixed in rel_probe.d93_keys (the tallies and
the branch rows kept before the call and restored after); this file unchanged, run again.
    python3 check_d93_records.py"""
import os
import pickle
import subprocess
import sys
import time

import run_long as RL
import run_d93 as D

HERE = os.path.dirname(os.path.abspath(__file__))
ok = True
for cond in (D.GB, D.GT0):
    steps, wall = {}, {}
    for name, noop in (("records", False), ("no-op", True)):
        rp = RL.resume_path(cond, 0)
        if os.path.exists(rp):
            os.remove(rp)
        code = ("import run_long as RL, rel_probe, torch; torch.set_num_threads(1)\n"
                + ("rel_probe.d93_keys = lambda *a, **k: {}\n" if noop else "")
                + f"RL.life({cond!r}, 0)")
        t0 = time.time()
        r = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, RIE_RESUME_STOP="3"), cwd=HERE,
                           capture_output=True, text=True)
        wall[name] = time.time() - t0
        if not os.path.exists(rp):
            print(f"{cond[:40]}... {name}: no resume file (exit {r.returncode})\n{r.stderr[-1500:]}")
            sys.exit(1)
        steps[name] = pickle.load(open(rp, "rb"))["vars"]["steps"]
        os.remove(rp)
    a, b = steps["records"], steps["no-op"]
    same = len(a) == len(b) and all(
        {k: repr(v) for k, v in x.items() if not k.startswith("d93")} == {k: repr(v) for k, v in y.items()}
        for x, y in zip(a, b))
    has = all(any(k.startswith("d93 ") for k in x) for x in a) and not any(k.startswith("d93") for y in b for k in y)
    ok &= same and has
    tag = "@d72tick" if "@d72tick" in cond else "@d72rel"
    print(f"{tag}: sessions {len(a)} / {len(b)}; every other key equal {same}; records present / absent {has}; "
          f"wall {wall['records']:.0f} s with records, {wall['no-op']:.0f} s without")
print("RECORDS REGRESSION", "PASS" if ok else "FAIL")
