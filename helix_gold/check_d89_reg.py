"""D89 regression (2026-10-26, written before it is run; CLAUDE.md 실-3): the play channel (play.py, the run_long hooks), the
branch maker's candidate record (worldmodel branch_cand) and the episode stores now made before a resume (run_long) must
change nothing where no D89 flag is on, and the channel must touch nothing but what it adds.
  (1) NB = NEXT + "+branch" @d72next seed 0 (no D89 flag: play_mode None, learn_branches with the record) -> every key of
      its first K sessions equal to the cached life of finding 179.
  (2) P = NB + "+play" seed 0, unbroken, cut after K: the WORLD check -- "d72 k{j}" in every session equal to NB's (the
      world's own count untouched); acts + skipped = N_ACT x the bell rooms met so far; the ordered record longer than NB's
      by exactly 2 moments per act; every act's two moments in the room's list as "d72-act" / "d72-answer".
  (3) P seed 0 cut after 2 sessions, then resumed and cut after K: every key of its K sessions equal to (2)'s (D11 with the
      play channel: the world's lists and the life's sentence lists come back with the acts in them); "w", "sents", "epi"
      saved and none skipped. Before the fix of the episode stores (made after the resume) the " eq1" keys after the resume
      would differ.
  (4) H = NB + "+hearmore" seed 0 cut after K: the WORLD check as (2), the more pairs "d72-more"; reported: the bells'
      share among the more pairs.
Fails if (1) differs anywhere, or (2)-(4) fail; then the channel is not used.
    python3 check_d89_reg.py [K=4]"""
import os
import pickle
import subprocess
import sys

import numpy as np

import run_long as RL
from run_d89 import H, NB, P

K = int(sys.argv[1]) if len(sys.argv) > 1 else 4


def run(cond, stop, keep=False):
    """the life with the new code, cut after session `stop`; returns the saved state (the resume file is removed unless keep)."""
    rp = RL.resume_path(cond, 0)
    r = subprocess.run([sys.executable, "-c", f"import run_long as RL, torch; torch.set_num_threads(1); RL.life({cond!r}, 0)"],
                       env=dict(os.environ, RIE_RESUME_STOP=str(stop)), capture_output=True, text=True)
    st = pickle.load(open(rp, "rb"))
    if not keep:
        os.remove(rp)
    return st, r.returncode, r.stderr.count("D11 resume")


def diff(new, old, skip=()):
    bad = {}
    for i, (a, b) in enumerate(zip(new, old)):
        for k in sorted(set(a) | set(b)):
            if k.startswith(skip):
                continue
            x, y = a.get(k, "MISSING"), b.get(k, "MISSING")
            try:
                eq = (np.isnan(x) and np.isnan(y)) or x == y
            except TypeError:
                eq = repr(x) == repr(y)
            if not eq:
                bad.setdefault(k, []).append((i + 1, x, y))
    return bad


ok_all = True
for cond in (P, H, NB):
    rp = RL.resume_path(cond, 0)
    if os.path.exists(rp):
        os.remove(rp)
st_nb, rc, _ = run(NB, K)
new = st_nb["vars"]["steps"]
old = pickle.load(open(f"{RL.CACHE}/seed0_{NB}.pkl", "rb"))[:len(new)]
bad = diff(new, old)
print(f"(1) NB seed 0, sessions compared {len(new)} (cut exit {rc}): {len(bad)} keys differ")
for k, v in list(bad.items())[:8]:
    print(f"    DIFF {k}: sessions {[s for s, _, _ in v][:8]} first new {v[0][1]!r} old {v[0][2]!r}")
ok_all &= not bad
log_nb = len(st_nb["vars"]["me"].order_log)


def world_check(st, tag, kind_act):
    steps, w, me = st["vars"]["steps"], st["vars"]["w"], st["vars"]["me"]
    sessions = st["vars"]["sessions"]
    ok = True
    for i, (a, b) in enumerate(zip(steps, new)):
        if any(a.get(f"d72 k{j}") != b.get(f"d72 k{j}") for j in range(4)):
            print(f"    {tag}: d72 k differs from NB at session {i + 1}")
            ok = False
    import play as PL
    rooms = set(PL.bell_rooms(w))
    met = sum(1 for cs in sessions[:len(steps)] for c in cs if c in rooms)
    acts = sum(s.get("play acts", 0.0) for s in steps)
    skipped = sum(s.get("play skipped", 0.0) for s in steps)
    extra = sum(1 for c in range(1, w.n_cat) for k_, _, _ in w.categories[c]["heard"] if k_ in kind_act)
    print(f"({tag}) bell rooms met {met}, acts {acts:.0f}, skipped {skipped:.0f}, extra moments in the rooms' lists {extra}, "
          f"record {len(me.order_log)} vs NB {log_nb}; bell acts "
          f"{[sum(s.get(f'play bell{j}', 0.0) for s in steps) for j in range(4)]}, up answers "
          f"{sum(s.get('play up answers', 0.0) for s in steps):.0f}")
    ok &= acts + skipped == PL.N_ACT * met and extra == 2 * acts and len(me.order_log) == log_nb + 2 * acts
    return ok


st_p, rc, _ = run(P, K)
okp = world_check(st_p, "2", ("d72-act", "d72-answer"))
print(f"    (2) {'ok' if okp else 'FAILED'} (cut exit {rc})")
ok_all &= okp
run(P, 2, keep=True)
st_r, rc, nres = run(P, K)
bad = diff(st_r["vars"]["steps"], st_p["vars"]["steps"])
saved = [k for k in ("w", "sents", "epi") if k in st_r["vars"]]
print(f"(3) P resumed after session 2 ({nres} resume line(s), cut exit {rc}): {len(bad)} keys differ from the unbroken life; "
      f"saved {saved}; skipped {st_r.get('skipped')}")
for k, v in list(bad.items())[:8]:
    print(f"    DIFF {k}: sessions {[s for s, _, _ in v][:8]} first resumed {v[0][1]!r} unbroken {v[0][2]!r}")
ok_all &= not bad and nres == 1 and len(saved) == 3 and not st_r.get("skipped")
st_h, rc, _ = run(H, K)
okh = world_check(st_h, "4", ("d72-more",))
w_h = st_h["vars"]["w"]
more = [s_ for c in range(1, w_h.n_cat) for k_, s_, _ in w_h.categories[c]["heard"] if k_ == "d72-more"]
bells = {int(b) for b in w_h.d72_words}
print(f"    (4) {'ok' if okh else 'FAILED'} (cut exit {rc}); bell moments among the more moments "
      f"{sum(any(x in bells for x in s_) for s_ in more)} of {len(more)}")
ok_all &= okh
print("REGRESSION", "PASS" if ok_all else "FAIL")
