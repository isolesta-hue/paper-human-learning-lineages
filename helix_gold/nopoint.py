"""D113 T1 (2026-11-04, D113_DESIGN.md 2): the "no pointing" edition of Dami's worlds -- the world modifier "@nopoint",
applied by run_long.life after the world is built (and after the partner, "@askback"), so every other heard moment, every
test item and the generator's random streams stay as they are (data_ascii.py is not touched: the exam code fingerprint
e94db3823e0b holds).

In Dami's worlds the generator POINTS: a naming moment gives the name together with its thing's place ([picture, name,
at(p)] + one to three of the room's other pictures, data_ascii.py). Here, in every room:
  - each naming moment ("name", "name-once", "name-conv"; the "@nw" kinds "name<k>") loses its at: [picture, name] + the
    other pictures -- which picture the name names is not marked (the named thing is in view; the others vary: the
    cross-situational ambiguity the body already meets, finding 149);
  - the room's named things are SEEN: one scene moment [picture, at(p)] per named thing (the picture it is named with, the
    place it is named at), HEARD (6) times each -- the naming moments' own repeat count, a representative value (설-1) --
    appended to the room's heard list (kind "nopoint-scene").
Tests are unchanged ("place" still asks a thing's place from its picture and name). What this assumes (실-1 (3)): a thing
stays at its naming place within its room (the generator's obj_at, as its naming moments say -- checked here).
"""
import data_ascii as DA

NAMING = ("name", "name-once", "name-conv")
SCENE = "nopoint-scene"


def is_naming(kind):
    return kind in NAMING or (kind.startswith("name") and kind[4:].isdigit())


def apply(w):
    """rewrite every room's heard list; returns (naming moments rewritten, scene moments added)."""
    k_at = list(w.kinds).index("at")
    n_named = n_scene = 0
    for cat in w.categories[1:]:
        things, out = {}, []                       # picture -> place, in the order first named
        for kind, toks, ans in cat.get("heard", []):
            if not is_naming(kind):
                out.append((kind, toks, ans))
                continue
            ats = [int(t) for t in toks if int(w.kind_of[t]) == k_at]
            assert len(ats) == 1 and len(ans) == 2, (kind, toks, ans)
            pic = int(ans[0])
            assert things.setdefault(pic, ats[0]) == ats[0], "a thing named at two places in one room"
            out.append((kind, [t for t in toks if int(w.kind_of[t]) != k_at], list(ans)))
            n_named += 1
        for _ in range(DA.HEARD):
            for pic, p in things.items():
                out.append((SCENE, [pic, p], []))
                n_scene += 1
        if things:
            cat["heard"] = out
    w.nopoint = (n_named, n_scene)
    return n_named, n_scene
