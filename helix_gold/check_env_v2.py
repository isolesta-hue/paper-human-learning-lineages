"""Environment check before sealed exam v2 (2026-11-01; the form of Sia's 10-31 check -- sibling reading 28; written and
committed before it ran). The container restarted three times with nothing running (10-31 ~19:11Z and ~21:40Z, 11-01
~03:37Z), and a restart can wipe the Python packages (HANDOFF 6: reinstall numpy 2.4.6, torch 2.14.0). Does Dami's exam path
still give byte-identical answers here?

The check re-answers the committed smoke of the v2 brain: D81 (b)'s smoke, candidate S0 (the default settings = the one
answer set v2 gets, finding 190) -- `run_exam.exam_life` on the scrambled copy of the shared dev1000 life_000 (words
removed, nothing learnable), seed 0, 2 sessions, no extra settings -- into the git-ignored exam_dev_local/env_check/, and
compares it with exam_max_dev/smoke/S0/life_000.jsonl (committed 638c6f87; the fingerprinted modules last changed at
e927efc5, before that smoke).
PASS needs all three:
  E1 exam_fingerprint.py prints e94db3823e0b (the value in the shared STAGE1.md readiness line);
  E2 the re-answered file is byte-identical to the committed smoke answer (sha256);
  E3 the shared repository is unchanged afterwards (same HEAD, `git status --porcelain` empty).
Also printed: python, numpy and torch versions, the run's rows and CPU seconds.
What it changes: PASS -> the v2 opening-day steps stay as written (ledger "지금 할 일" 2); FAIL -> find the cause (package
versions, the scrambled copy) before v2 opens -- no answers on a changed environment.
    PYTHONDONTWRITEBYTECODE=1 python3 check_env_v2.py > check_env_v2.out"""
import hashlib
import os
import platform
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
import numpy as np
import torch

import conv_v1 as CV
import run_d81max as M
import run_exam as RE

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "exam_dev_local", "env_check")
REF = os.path.join(HERE, "exam_max_dev", "smoke", "S0", "life_000.jsonl")
FP = "e94db3823e0b"


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def shared_state():
    head = subprocess.run(["git", "-C", CV.EXAM_ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", CV.EXAM_ROOT, "status", "--porcelain"], capture_output=True, text=True).stdout
    return head, dirty


def main():
    head0, dirty0 = shared_state()
    print(f"=== environment check before v2 === python {platform.python_version()}, numpy {np.__version__}, "
          f"torch {torch.__version__}; shared HEAD {head0[:12]}, clean before: {dirty0 == ''}")
    fp = subprocess.run([sys.executable, os.path.join(HERE, "exam_fingerprint.py")], capture_output=True, text=True,
                        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1")).stdout.split("\n")[0].strip()
    e1 = fp == FP
    print(f"E1 fingerprint {fp} (registered {FP}) -> {e1}")
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    life = os.path.join(M.edition(1000), "lives", "life_000")
    src = RE.scrambled_copy(life, os.path.join(OUT, "smoke_input", "life_000"))
    got = os.path.join(OUT, "life_000.jsonl")
    r = RE.exam_life(src, got, seed=0, n_sessions=2, extra=None)
    e2 = sha(got) == sha(REF)
    print(f"E2 re-answered smoke S0: rows {r['rows']}/{r['due']}, cpu {r['cpu_s']}s; sha256 {sha(got)[:16]} vs committed "
          f"{sha(REF)[:16]} -> {e2}")
    head1, dirty1 = shared_state()
    e3 = head1 == head0 and dirty1 == "" and dirty0 == ""
    print(f"E3 shared HEAD {head1[:12]} (before {head0[:12]}), clean after: {dirty1 == ''} -> {e3}")
    ok = e1 and e2 and e3
    print(f"PASS: {ok} (E1 {e1}, E2 {e2}, E3 {e3})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
