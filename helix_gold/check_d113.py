"""D113 T1 checks before any life (D113_DESIGN.md 2; 2026-11-04 -- the readings written and committed before it ran).
No life, no exam item. Worlds: SP ("ascii-sp" + the partner), TEN ("ascii-ten" + the partner), BELL ("ascii-d72next"),
seeds 0-2.
  K1 WORLD (실-3): "@nopoint" (nopoint.apply, after the partner) changes nothing but the naming moments and the added scene
     moments -- the elements (vectors, kinds) are the same; in every room the other heard moments are the same and in the
     same order; each naming moment is the old one minus its at; the scene moments = HEARD x the room's named things; the
     test items are the same. PASS = all of these in every world and seed.
  K2 CEILING of the bridge (the full heard record in order, nothing held aside): xsit_places on the no-pointing world vs the
     truth (each name's place in the pointing world's naming moments) -- names placed right / wrong / not placed. Expected
     before running: the names heard six times are placed right, the name heard once is not placed (one moment: every
     picture in it ties) -- about 3/4 placed, none wrong. A READING, not a gate: below 1/2 placed right, or any wrong, is
     reported and the design is looked at again before the pre-registration.
  K3 POINTING UNCHANGED: on the pointing world "+xsit" adds no name to the naming moments' table (xsit_places finds no
     name heard without a place) -> the base brain's lives are not changed by the flag there. PASS = no name added.
  K4 FLAGS (실-6): "+xsit" and "@nopoint" against every quoted "+..." / "@..." string in this repository's .py files:
     neither contains another nor is contained in one. PASS = no overlap.
  K5 ELEMENTS (실-8 2): "@nopoint" adds no element (K1's vectors) -> the element check of each home holds as it stands.
    PYTHONDONTWRITEBYTECODE=1 python3 check_d113.py > check_d113.out
"""
import copy
import glob
import os
import re

import numpy as np

import data_ascii as DA
import nopoint as NP
import run_long as RL
import worldmodel as WM

HOMES = (("SP", "ascii-sp", True), ("TEN", "ascii-ten", True), ("BELL", "ascii-d72next", False))
SEEDS = (0, 1, 2)
NEW = ("+xsit", "@nopoint")


def world(name, sd, partner):
    w = RL.build_world(name, sd)
    if partner:
        import partner as P
        P.add(w, answer=True)
    return w


def log_of(w):
    return [list(int(t) for t in toks) for c in range(1, w.n_cat) for _, toks, _ in w.categories[c]["heard"]]


def truth(w0):
    k_at = list(w0.kinds).index("at")
    out = {}
    for c in range(1, w0.n_cat):
        for kind, toks, ans in w0.categories[c]["heard"]:
            if NP.is_naming(kind):
                out[int(ans[1])] = next(int(t) for t in toks if int(w0.kind_of[t]) == k_at)
    return out


def k1(w0, w1):
    ok = np.array_equal(w0.vecs, w1.vecs) and list(w0.kinds) == list(w1.kinds) and \
        np.array_equal(np.asarray(w0.kind_of), np.asarray(w1.kind_of))
    k_at = list(w0.kinds).index("at")
    for c in range(1, w0.n_cat):
        h0, h1 = w0.categories[c]["heard"], w1.categories[c]["heard"]
        named = {int(a[0]) for k, _, a in h0 if NP.is_naming(k)}
        body, scene = h1[:len(h0)], h1[len(h0):]
        for (ka, ta, aa), (kb, tb, ab) in zip(h0, body):
            if NP.is_naming(ka):
                ok &= kb == ka and [int(t) for t in tb] == [int(t) for t in ta if int(w0.kind_of[t]) != k_at] and \
                    list(aa) == list(ab)
            else:
                ok &= (ka, [int(t) for t in ta], list(aa)) == (kb, [int(t) for t in tb], list(ab))
        ok &= len(scene) == DA.HEARD * len(named) and all(k == NP.SCENE for k, _, _ in scene)
        ok &= repr(w0.categories[c]["test"]) == repr(w1.categories[c]["test"])
    return ok


def flag_strings():
    out = set()
    for f in glob.glob("*.py"):
        for m in re.finditer(r"[\"']([+@][A-Za-z0-9_]+)[\"']", open(f, encoding="utf-8", errors="replace").read()):
            out.add(m.group(1))
    return out


def main():
    allok = True
    for home, name, partner in HOMES:
        for sd in SEEDS:
            w0 = world(name, sd, partner)
            w1 = copy.deepcopy(w0)
            n_named, n_scene = NP.apply(w1)
            ok1 = k1(w0, w1)
            kinds = list(w1.kinds)
            ko = np.asarray(w1.kind_of)
            k_name, k_at = kinds.index("name"), kinds.index("at")
            k_part = kinds.index("particle") if "particle" in kinds else None
            pk = [i for i, k in enumerate(kinds) if k in ("drawn", "converted", "picture")]
            tr = truth(w0)
            got = WM.xsit_places(log_of(w1), ko, k_name, k_at, k_part, pk)
            right = sum(1 for n, p in got.items() if tr.get(n) == p)
            wrong = sum(1 for n, p in got.items() if n in tr and tr[n] != p)
            extra = sum(1 for n in got if n not in tr)
            k3 = WM.xsit_places(log_of(w0), np.asarray(w0.kind_of), k_name, k_at, k_part, pk)
            ok3 = not k3
            print(f"{home:4s} seed {sd}: K1 world same but the naming / scene moments: {ok1} (naming moments rewritten "
                  f"{n_named}, scene moments added {n_scene}); K2 names {len(tr)}: placed right {right} ({right / max(len(tr), 1):.3f}), "
                  f"wrong {wrong}, not placed {len(tr) - right - wrong}, placed but not a named name {extra}; "
                  f"K3 pointing world: names added by +xsit {len(k3)} -> {ok3}", flush=True)
            allok &= ok1 and ok3
    fl = flag_strings()
    over = {n: sorted(f for f in fl if f != n and (n in f or f in n)) for n in NEW}
    ok4 = not any(over.values())
    print(f"K4 flags: {len(fl)} quoted +/@ strings; overlaps {over} -> {ok4}")
    print("K5 elements: no element added (K1 compares the vectors) -> each home's element check holds as it stands")
    allok &= ok4
    print("PASS" if allok else "FAIL")


if __name__ == "__main__":
    main()
    os._exit(0)
