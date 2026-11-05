"""check (2026-10-29, D81 (나); written before it is run): run_exam.exam_life gained extra=None (a settings dict added on top
of the body's -- the max brain's second answer set) and run_exam_day.py a --max option. With extra=None the learning brain
must answer byte for byte as before: run_exam.exam_life on the v1 exam life_000, 2 sessions, with the code before (HEAD's
top-level modules, extracted to OLD_DIR) and with the code now -- the two answer files must be equal row for row; the
exam-code fingerprints of both are printed (the STAGE1 readiness line takes the new one, answers as before).
    python3 check_exam_extra.py OLD_DIR OUT_DIR"""
import json
import os
import subprocess
import sys

old, out = sys.argv[1], sys.argv[2]
life = "/home/user/shared-curriculum/exam/v1/lives/life_000"
os.makedirs(out, exist_ok=True)
code = ("import sys; sys.path.insert(0, {d!r}); import run_exam as RE; "
        "RE.exam_life({life!r}, {o!r}, seed=0, n_sessions=2)")
here = os.path.dirname(os.path.abspath(__file__))
fp = {}
for name, d in (("old", old), ("new", here)):
    fp[name] = subprocess.run([sys.executable, "exam_fingerprint.py"], cwd=d, capture_output=True, text=True,
                              check=True).stdout.split()[0]
    o = os.path.join(out, f"{name}_life_000.jsonl")
    subprocess.run([sys.executable, "-c", code.format(d=d, life=life, o=o)], cwd=d, check=True, capture_output=True)
a = [json.loads(l) for l in open(os.path.join(out, "old_life_000.jsonl"))]
b = [json.loads(l) for l in open(os.path.join(out, "new_life_000.jsonl"))]
print(f"fingerprints old {fp['old']} new {fp['new']}")
print("rows", len(a), len(b), f"new code ({fp['new']}) == code before ({fp['old']}):", a == b)
print("PASS" if a == b and len(a) > 0 else "FAIL")
