"""D95 regression (2026-10-28, CLAUDE.md 실-3 -- written before it is run): the "+tlgen" code (worldmodel: tl_gen, tlg_qwords /
tlg_story / tlg_graph / tlg_values / tlg_bind / tlg_answer, the general reader's block in _term, the view's reset, the record
"tl gen ..."; run_long: the flag, the world name "@d72swhen"; integrated: the name; data_ascii: d72 = "swhen") must leave
every world but "@d72swhen" and every brain without "+tlgen" unchanged.
(1) WORLDS: data_ascii.build with the code now against the code before D95 (data_ascii.py at commit 30f34f78, read with
    `git show`): "stick" (the relation story world -- "swhen" shares its streams), "next",
    and the "@when" world (W4), seed 0 -- the vectors, names, kinds and every category's items equal.
(2) LIVES: five cached lives, their first 3 sessions lived again with the code now (RIE_RESUME_STOP=3) -- every key both carry
    equal (repr); keys only the new life has must be records added after the cache: Q33's edition WQ (seed 5 -- the part,
    "@when"), T2's GT2 (seed 1, the relation world), the "@when" base brain W94 (seed 1), the bell world's base brain
    (run_q26.GB, seed 0), the "@sp" base brain of D93 (b) (seed 0).
    python3 check_d95_reg.py"""
import importlib.util
import os
import pickle
import sys

import numpy as np

import data_ascii as NEW
import run_d93b as B
import run_d94 as D94
import run_long as RL
import run_q26 as Q26
import run_t2 as T2
import run_t2q as T2Q
from check_timeline_reg import compare, live

HERE = os.path.dirname(os.path.abspath(__file__))
NEW_REC = ("d72pick ", "d93", "d94", "tl ", "use timeline")


def old_module(rev="30f34f78"):
    import subprocess
    import tempfile
    src = subprocess.run(["git", "show", f"{rev}:data_ascii.py"], cwd=HERE, capture_output=True, text=True, check=True).stdout
    path = os.path.join(tempfile.mkdtemp(), "old_data_ascii.py")
    open(path, "w").write(src)
    spec = importlib.util.spec_from_file_location("old_data_ascii", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def same_world(a, b):
    if a.V != b.V or not np.array_equal(a.vecs, b.vecs) or list(a.names) != list(b.names):
        return "vectors / names differ"
    if not np.array_equal(a.kind_of, b.kind_of):
        return "kinds differ"
    if len(a.categories) != len(b.categories):
        return "rooms differ"
    for i, (x, y) in enumerate(zip(a.categories, b.categories)):
        if set(x) != set(y):
            return f"room {i}: keys {sorted(set(x) ^ set(y))}"
        for k in x:
            if repr(x[k]) != repr(y[k]):
                return f"room {i}: {k}"
    return None


if __name__ == "__main__":
    ok = True
    OLD = old_module()
    for name, kw in (("stick", dict(d72="stick")), ("next", dict(d72="next")), ("@when", dict(when=True))):
        bad = same_world(NEW.build(0, **kw), OLD.build(0, **kw))
        ok &= bad is None
        print(f"WORLD {name} seed 0: {'equal' if bad is None else 'DIFFERS ' + bad}", flush=True)
    for name, cond, seed in (("Q33 WQ (part, @when)", T2Q.WQ, 5), ("T2 GT2 (part, relation world)", T2.GT2, 1),
                             ("@when W94", D94.W94, 1), ("bell GB", Q26.GB, 0), ("@sp FULL", B.full("SP"), 0)):
        cached = pickle.load(open(os.path.join(RL.CACHE, f"seed{seed}_{cond}.pkl"), "rb"))[:3]
        bad = compare(live(cond, seed), cached, NEW_REC)
        ok &= not bad
        print(f"OFF {name} seed {seed}: {'every common key equal' if not bad else 'DIFFERS ' + str(bad[:6])}", flush=True)
    print("REGRESSION", "PASS" if ok else "FAIL")
    sys.exit(0)
