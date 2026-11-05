"""check (2026-10-24, before the next edition): D83 (1) (+useful) and D82 step 2 (+unexpl) added code to integrated.py, so
the exam-code fingerprint changed (09a331ed9c14 -> the one exam_fingerprint.py prints now); the exam answers must not.
run_exam.exam_life on the v1 exam life_000, 2 sessions, with the fingerprinted code (commit 438c96eb, extracted to
OLD_DIR) and with the code now -- the two answer files must be equal row for row.
    python3 check_exam_fp_d83.py OLD_DIR OUT_DIR"""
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
for name, d in (("old", old), ("new", here)):
    o = os.path.join(out, f"{name}_life_000.jsonl")
    subprocess.run([sys.executable, "-c", code.format(d=d, life=life, o=o)], cwd=d, check=True)
a = [json.loads(l) for l in open(os.path.join(out, "old_life_000.jsonl"))]
b = [json.loads(l) for l in open(os.path.join(out, "new_life_000.jsonl"))]
print("rows", len(a), len(b), "new code == fingerprinted code (09a331ed9c14):", a == b)
