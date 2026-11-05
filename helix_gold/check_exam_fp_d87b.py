"""check (2026-10-27, before the next edition; written before it is run): the 23rd sibling reading found Dami's exam-code
fingerprint changed since the v2 readiness line (e47ec429e243, commit 6dde1a54) -> b4decd12b071 now. One module that
run_exam.py loads changed: run_schema3.py (D87 section 6 edition 2, commit 23b1ef31 -- the rows a made branch answered
pass the kind gate; it acts only when the world model holds branch rows, i.e. under "+branch", which the exam body does
not use). The exam answers must not change: run_exam.exam_life on the v1 exam life_000, 2 sessions, with the
fingerprinted code (6dde1a54, extracted to OLD_DIR) and with the code now -- the two answer files must be equal row for
row. If they are, Dami's readiness line in the shared STAGE1.md gets the new fingerprint (answers as e47ec429e243 and
09a331ed9c14); if not, the change is not used for the exam until the difference is understood.
    python3 check_exam_fp_d87b.py OLD_DIR OUT_DIR"""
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
    subprocess.run([sys.executable, "-c", code.format(d=d, life=life, o=o)], cwd=d, check=True)
a = [json.loads(l) for l in open(os.path.join(out, "old_life_000.jsonl"))]
b = [json.loads(l) for l in open(os.path.join(out, "new_life_000.jsonl"))]
print(f"fingerprints old {fp['old']} new {fp['new']}")
print("rows", len(a), len(b), f"new code ({fp['new']}) == fingerprinted code ({fp['old']}):", a == b)
