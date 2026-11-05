"""D113 reading aid (2026-11-04; written and committed BEFORE it ran; no life is run and no life result is read):
how much experience each of the bridge's learned choices had -- the 31st sibling read (README "다른 계열에서 배울 것":
Sia NH 168, a confident wrong key learned from thin experience -> record, for every learned choice, how much it saw).
The bridge's learned choices = name -> thing (then the thing's seen place). For every name of the no-pointing world (SP and
TEN with the partner, seeds 0-2; the full heard record in order = the life's last state, check_d113 K2's ceiling):
  n      = the moments with the name and no place and no particle (what the bridge counts), split by the moments' kinds --
           the rewritten naming moments ("name", "name-once", ...) and every other kind ("noise" for the bridge);
  share  = the count of the picture most often present / n;
  result = right (the truth's place) / wrong / not placed (a tie, or a share <= 1/2) -- WM.xsit_places, the life's own code.
Printed per world and seed: a table by n (names, right, wrong, not placed); each wrong choice with its n, its share, the true
picture's count and the kinds of its moments; the kinds of the not placed names. A reading aid for D113 T1's report (실-8 (4):
the mistakes' grain), not a gate. Per session it is not recorded (the life records do not carry the bridge's table).
    PYTHONDONTWRITEBYTECODE=1 python3 diag_d113_exp.py > diag_d113_exp.out
"""
import copy
import os
from collections import Counter

import numpy as np

import check_d113 as C
import nopoint as NP
import worldmodel as WM

HOMES = (("SP", "ascii-sp"), ("TEN", "ascii-ten"))


def main():
    for home, name in HOMES:
        for sd in C.SEEDS:
            w0 = C.world(name, sd, True)
            w1 = copy.deepcopy(w0)
            NP.apply(w1)
            kinds = list(w1.kinds)
            ko = np.asarray(w1.kind_of)
            k_name, k_at = kinds.index("name"), kinds.index("at")
            k_part = kinds.index("particle") if "particle" in kinds else None
            pk = set(i for i, k in enumerate(kinds) if k in ("drawn", "converted", "picture"))
            place = C.truth(w0)
            thing = {}
            for c in range(1, w0.n_cat):
                for kind, toks, ans in w0.categories[c]["heard"]:
                    if NP.is_naming(kind):
                        thing[int(ans[1])] = int(ans[0])
            seen, src, co = Counter(), {}, {}
            for c in range(1, w1.n_cat):
                for kind, toks, _ in w1.categories[c]["heard"]:
                    sent = [int(t) for t in toks]
                    ks = [int(ko[t]) for t in sent]
                    if k_part is not None and k_part in ks:
                        continue
                    names = {x for x, k in zip(sent, ks) if k == k_name}
                    if not names or k_at in ks:
                        continue
                    pics = {x for x, k in zip(sent, ks) if k in pk}
                    for n in names:
                        seen[n] += 1
                        src.setdefault(n, Counter())[kind if NP.is_naming(kind) else "other:" + kind] += 1
                        co.setdefault(n, Counter()).update(pics)
            got = WM.xsit_places(C.log_of(w1), ko, k_name, k_at, k_part, sorted(pk))
            table, wrong, empty_kinds = {}, [], Counter()
            for n in sorted(place):
                res = "right" if got.get(n) == place[n] else "wrong" if n in got else "not placed"
                row = table.setdefault(seen[n], Counter())
                row["names"] += 1
                row[res] += 1
                top = max(co[n].values()) if co.get(n) else 0
                if res == "wrong":
                    wrong.append((n, seen[n], top / max(seen[n], 1), co[n].get(thing.get(n), 0), dict(src[n])))
                elif res == "not placed":
                    empty_kinds[" + ".join(f"{k} x{v}" for k, v in sorted(src[n].items()))] += 1
            print(f"{home} seed {sd}: {len(place)} names; by n (moments the bridge counts) -> names / right / wrong / not placed")
            for nn in sorted(table):
                r = table[nn]
                print(f"   n = {nn:3d}: {r['names']:3d} / {r['right']:3d} / {r['wrong']:2d} / {r['not placed']:3d}")
            for n, nn, sh, tc, s in wrong:
                print(f"   WRONG name {n}: n {nn}, share {sh:.2f}, the true picture present {tc} of {nn}; moments {s}")
            for k, v in empty_kinds.most_common():
                print(f"   not placed: {v} names heard as {k}")
    print("exit 0", flush=True)


if __name__ == "__main__":
    main()
    os._exit(0)
