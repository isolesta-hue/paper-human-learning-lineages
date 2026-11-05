"""Time-axis part, world side regression (2026-10-27, CLAUDE.md 실-3 -- written before it is run): the story editions of the
relation subject ("srel" / "stick", data_ascii) must leave every other world unchanged, and be "rel" / "tick" plus GO and
the story items only. (1) Every world of check_d93_world.py and "rel" / "tick", seeds 0-2: built with the code at the last
commit before the change (OLD_DIR, extracted from git) and with the code now -- elements, every room's lists and the D72
tests equal. (2) "srel" against "rel" and "stick" against "tick", seeds 0-2: the same elements but one more, the last,
named "go"; every room's heard list equal; the room's "d72" list = the first world's list followed by the story items;
every story item ends with its first item's asked moment, holds GO once per prefix moment, has the same candidates, and
its kind is "d72 relq <kind>" of that item. Also printed: items per world and the story lengths.
    python3 check_timeline_world.py OLD_DIR"""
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
          dict(d72="rel"), dict(d72="tick"), dict(korean=True), dict(scene=True), dict(seq=True), dict(nwf=True),
          dict(multi=True), dict(when=True)]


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
        diff = same(OLD.build(sd, **kw), NEW.build(sd, **kw))
        ok &= not diff
        print(f"{kw} seed {sd}: {'equal' if not diff else 'DIFFERS at ' + diff}")
for base, sname in (("rel", "srel"), ("tick", "stick")):
    for sd in range(3):
        a, b = NEW.build(sd, d72=base), NEW.build(sd, d72=sname)
        el = (np.array_equal(a.vecs, b.vecs[:-1]) and a.names == b.names[:-1] and b.names[-1] == "go" and
              int(b.go) == len(b.names) - 1)
        heard = all(repr(x["heard"]) == repr(y["heard"]) for x, y in zip(a.categories, b.categories))
        items_ok, n_story, lens = True, 0, []
        for x, y in zip(a.categories, b.categories):
            first = x.get("d72", [])
            if repr(y.get("d72", [])[:len(first)]) != repr(first):
                items_ok = False
                continue
            rel = [it for it in first if it[0].startswith("d72 rel ")]
            story = y.get("d72", [])[len(first):]
            if len(story) != len(rel):
                items_ok = False
                continue
            for (k1, s1, c1), (k2, s2, c2) in zip(rel, story):
                n_go = sum(1 for t in s2 if t == b.go)
                if k2 != "d72 relq " + k1[len("d72 rel "):] or list(c1) != list(c2) or list(s2[len(s2) - len(s1):]) != list(s1):
                    items_ok = False
                n_story += 1
                lens.append(n_go)
        good = el and heard and items_ok
        ok &= good
        print(f"{base} -> {sname} seed {sd}: elements +GO {el}; heard equal {heard}; items {items_ok} ({n_story} story items, "
              f"prefix moments mean {np.mean(lens):.1f}, max {max(lens) if lens else 0})")
print("REGRESSION", "PASS" if ok else "FAIL")
