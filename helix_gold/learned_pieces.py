"""Learned baselines (P, V, MLP, TF) for a sealed edition in queue pieces (2026-11-02, sealed exam v2; the v1 opening day
used the same kind of wrapper -- shared exam/v1/README.md, "같은 코드를 부르는 감싸개"). It calls the shared exam.learned code
unchanged -- its per-life worker _edition_life with the fixed CHOSEN settings (torch threads 1 inside) -- one life at a time,
each into a temporary folder that is moved into OUT/<baseline>/ only when the life is finished (a cut piece loses at most the
life in progress). Finished lives (OUT/done/life_XXX) are skipped; after RIE_DEADLINE (epoch seconds) no new life starts.
Nothing here can change an answer: the answers are exam.learned's own.
    cd <shared repo> && PYTHONDONTWRITEBYTECODE=1 RIE_DEADLINE=<epoch> python3 <voyager>/learned_pieces.py EDITION_DIR OUT_DIR"""
import os
import shutil
import sys
import time

SHARED = "/home/user/shared-curriculum"
sys.path.insert(0, SHARED)
sys.dont_write_bytecode = True
from exam import learned as LE  # noqa: E402


def main():
    ed, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    lives = sorted(d for d in os.listdir(os.path.join(ed, "lives")) if d.startswith("life_"))
    os.makedirs(os.path.join(out, "done"), exist_ok=True)
    dl = float(os.environ.get("RIE_DEADLINE", "inf"))
    for d in lives:
        if os.path.exists(os.path.join(out, "done", d)):
            continue
        if time.time() >= dl:
            print(f"PIECE DEADLINE: no new life after the deadline ({d})", flush=True)
            break
        tmp = os.path.join(out, "tmp", d)
        shutil.rmtree(tmp, ignore_errors=True)
        t0, c0 = time.time(), time.process_time()
        LE._edition_life((ed, d, tmp, LE.CHOSEN))
        for b in LE.LEARNED:
            src = os.path.join(tmp, b, f"{d}.jsonl")
            if os.path.exists(src):
                os.makedirs(os.path.join(out, b), exist_ok=True)
                os.replace(src, os.path.join(out, b, f"{d}.jsonl"))
        shutil.rmtree(tmp, ignore_errors=True)
        with open(os.path.join(out, "done", d), "w") as f:
            f.write(f"wall {time.time() - t0:.1f} cpu {time.process_time() - c0:.1f}\n")
        print(f"done {d}: wall {time.time() - t0:.0f}s cpu {time.process_time() - c0:.0f}s", flush=True)
    n = len(os.listdir(os.path.join(out, "done")))
    print(f"lives done {n}/{len(lives)}", flush=True)


if __name__ == "__main__":
    main()
