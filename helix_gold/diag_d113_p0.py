"""D113 P0 (D113_DESIGN.md 2, read only; 2026-11-04 -- written before it ran): what leans on the generator's POINTING?
In Dami's worlds a naming moment gives a name together with its thing's place in ONE moment (data_ascii.py: [picture, name,
at(p)] + the room's other pictures). worldmodel.learn_particles reads exactly those moments (one "at", a "name", no
particle) into noun_at -- the parts' entry point (the place a story starts from). No life, no exam item.
  (1) STATIC: the WorldBooks methods that read noun_at, directly or through the self calls they make (as diag_q40_s0.py),
      grouped by the parts of diag_q40_s0.OWNER; and distev.py's methods that read it (the device of the base brain).
  (2) WORLDS: for the base brain's three homes (BELL "ascii-d72next", SP "ascii-sp" + the partner, TEN "ascii-ten" + the
      partner; seeds 0-2): how many heard moments learn_particles counts as naming moments, how many names they cover, and
      how many heard moments put a name right before a particle (the moments whose start a story takes from noun_at).
What it changes (D113 P1's pre-registration): which parts and which homes the "no pointing" edition is read on (a home
with no naming moment, or a part that never reads noun_at, is left out of P1's judged keys -- reported only).
    PYTHONDONTWRITEBYTECODE=1 python3 diag_d113_p0.py > diag_d113_p0.out
"""
import ast
import os

import numpy as np

import diag_q40_s0 as S0

HOMES = (("BELL", "ascii-d72next", False), ("SP", "ascii-sp", True), ("TEN", "ascii-ten", True))
SEEDS = (0, 1, 2)


def static():
    tree = ast.parse(open("worldmodel.py", encoding="utf-8").read())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "WorldBooks")
    meths = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    reads = {m: any(isinstance(x, ast.Attribute) and x.attr == "noun_at" for x in ast.walk(n)) for m, n in meths.items()}
    calls = {m: S0.self_calls(n) & set(meths) for m, n in meths.items()}
    trans = {}
    for m in meths:
        seen, stack = set(), [m]
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            stack += list(calls[x])
        trans[m] = any(reads[x] for x in seen if x != "__init__")
    print("== (1) WorldBooks methods reading noun_at (directly / through self calls)")
    for m in sorted(meths, key=lambda x: meths[x].lineno):
        if trans[m]:
            print(f"   {m:18s} line {meths[m].lineno:4d}: {'direct' if reads[m] else 'through calls'}")
    print("   per part (diag_q40_s0.OWNER):")
    for part, ms in S0.OWNER.items():
        hit = [m for m in ms if trans.get(m)]
        print(f"   {part:42s} {'reads noun_at via ' + ', '.join(hit) if hit else '-'}")
    dtree = ast.parse(open("distev.py", encoding="utf-8").read())
    dl = [n.name for n in ast.walk(dtree) if isinstance(n, ast.FunctionDef)
          and any(isinstance(x, ast.Attribute) and x.attr in ("noun_at", "learn_particles") for x in ast.walk(n))]
    print(f"   distev.py (the device, base brain since Q39) functions reading noun_at / learn_particles: {dl or 'none'}")


def worlds():
    import run_long as RL
    print("\n== (2) the base brain's homes: naming moments (learn_particles' form) in the heard record")
    for home, name, partner in HOMES:
        for sd in SEEDS:
            w = RL.build_world(name, sd)
            if partner:
                import partner as P
                P.add(w, answer=True)
            kinds = list(w.kinds)
            ko = np.asarray(w.kind_of)
            k_at, k_name = kinds.index("at"), kinds.index("name")
            k_part = kinds.index("particle") if "particle" in kinds else None
            n_mom = n_naming = n_bound = 0
            named = set()
            for c in range(w.n_cat):
                for _, toks, _ in w.categories[c]["heard"]:
                    toks = [int(t) for t in toks]
                    ks = ko[toks]
                    n_mom += 1
                    ats = [t for t, k in zip(toks, ks) if k == k_at]
                    if len(ats) == 1 and (k_part is None or k_part not in ks):
                        names = [t for t, k in zip(toks, ks) if k == k_name]
                        if names:
                            n_naming += 1
                            named.update(names)
                    if k_part is not None and any(ks[i] == k_part and ks[i - 1] == k_name for i in range(1, len(ks))):
                        n_bound += 1
            all_names = int((ko == k_name).sum())
            print(f"   {home:4s} seed {sd}: heard moments {n_mom:6d}; naming moments {n_naming:5d} ({n_naming / max(n_mom, 1):.3f});"
                  f" names named {len(named):4d} of {all_names:4d}; moments with a name right before a particle {n_bound:5d}",
                  flush=True)


if __name__ == "__main__":
    static()
    worlds()
    os._exit(0)
