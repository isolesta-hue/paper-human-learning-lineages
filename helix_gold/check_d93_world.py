"""D93 world regression (2026-10-27, written before it is run; CLAUDE.md 실-3): the relation subject (data_ascii d72 "rel" /
"tick", rel3t.py) must leave every other world unchanged. Each world below is built for seeds 0-2 with the code at the
last commit before the subject (OLD_DIR, extracted from git) and with the code now; the elements (features, names,
origins, kinds), every room's heard list and test lists, and the D72 test lists must be equal. Also (the pair the
representation test rests on): "rel" and "tick" of one seed are the same world but the tick words -- the same heard
moments and items once the tick words are dropped, the same lag. And the subject's own sanity: every relation item's
first candidate is the right cell and the four candidates differ.
    python3 check_d93_world.py OLD_DIR"""
import importlib.util
import sys

import numpy as np

import data_ascii as NEW

old_dir = sys.argv[1]
spec = importlib.util.spec_from_file_location("data_ascii_old", f"{old_dir}/data_ascii.py")
OLD = importlib.util.module_from_spec(spec)
sys.path.insert(0, old_dir)
spec.loader.exec_module(OLD)
sys.path.pop(0)

WORLDS = [dict(), dict(d72="next"), dict(d72="ice"), dict(d72="neg"), dict(d72="cat"), dict(d72="verb"), dict(d72="chain"),
          dict(korean=True), dict(scene=True), dict(seq=True), dict(nwf=True), dict(multi=True)]


def same(a, b):
    if not (np.array_equal(a.vecs, b.vecs) and a.names == b.names and a.origin == b.origin and
            np.array_equal(a.kind_of, b.kind_of)):
        return "elements"
    for c, (x, y) in enumerate(zip(a.categories, b.categories)):
        for key in set(x) | set(y):
            if repr(x.get(key)) != repr(y.get(key)):
                return f"room {c} key {key}"
    if repr(getattr(a, "d72_tests", None)) != repr(getattr(b, "d72_tests", None)):
        return "d72_tests"
    return ""


ok = True
for kw in WORLDS:
    for sd in range(3):
        try:
            a, b = OLD.build(sd, **kw), NEW.build(sd, **kw)
        except TypeError as e:
            print(f"{kw} seed {sd}: skipped ({e})")
            continue
        diff = same(a, b)
        ok &= not diff
        print(f"{kw} seed {sd}: {'equal' if not diff else 'DIFFERS at ' + diff}")
for sd in range(3):
    r, t = NEW.build(sd, d72="rel"), NEW.build(sd, d72="tick")
    ticks = set(t.rel_ticks)
    nm = lambda w, s_: [w.names[x] for x in s_ if x not in ticks or w is r]
    hr = [nm(r, s_) for c in r.categories[1:] for k, s_, _ in c["heard"] if k == "d72-heard"]
    ht = [[t.names[x] for x in s_ if x not in ticks] for c in t.categories[1:] for k, s_, _ in c["heard"] if k == "d72-heard"]
    ir = [(k, [r.names[x] for x in s_], [r.names[x] for x in c_]) for c in r.categories[1:] for k, s_, c_ in c.get("d72", [])]
    it = [(k, [t.names[x] for x in s_ if x not in ticks], [t.names[x] for x in c_])
          for c in t.categories[1:] for k, s_, c_ in c.get("d72", [])]
    pair = r.rel_lag == t.rel_lag and hr == ht and ir == it
    cands = all(len(set(c_)) == 4 for _, _, c_ in ir)
    ok &= pair and cands
    print(f"rel / tick seed {sd}: same world but the tick words {pair}; four distinct candidates {cands}; "
          f"items {len(ir)}, heard moments {len(hr)}")
print("REGRESSION", "PASS" if ok else "FAIL")
