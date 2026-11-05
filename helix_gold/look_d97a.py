"""D97 (a) -- the part x key effect map from D93 (b)'s saved lives (D97_DESIGN.md, written before this ran; observation only,
no new life, no verdict). Per world: rows = parts, columns = keys; cell = seed mean of R = END(FULL) - END(-p) and of
A = END(+p) - END(EMPTY); a cell is marked when every seed has the same sign and |mean| >= Δ. Per part: "speaks" (FULL's END
"use <p> said rows" > 0 in any seed) next to "effect" (the screen's removal rule: |mean R| on the main score >= Δ, or in
"@sp" an R1 key moved by >= Δ in every seed) and their agreement share.
Also writes the rows the effect-map page reads: d97a_cells.json (world, part, key, R, A, marks), d97a_parts.json (per part:
speaks, effect, main R / A / I) and d97a_worlds.json (per world: FULL, EMPTY, agreement).
"pairs" (2026-10-31, finding 192 -- run_d93b2.py's pre-registered "what it changes": the map's pair edges): d97a_pairs.json,
one row per partner 2 x 2 -- the seed means of S on FULL / -A / -B / -A-B, D_A, D_B, X (each also per seed), the readings
recomputed from the saved lives exactly as run_d93b2.py reads them, and A's largest "use <A> changed" in FULL - B.
    python3 look_d97a.py [screen|confirm]   -> d97a_map.json, d97a_map.out, d97a_{cells,parts,worlds}.json
    python3 look_d97a.py pairs              -> d97a_pairs.json, d97a_pairs.out"""
import json
import os
import pickle
import sys

import numpy as np

import run_d69 as D69
import run_d93b as B
import run_long as RL
from run_d72 import end_mean

DELTA = B.DELTA
NAMES = {"wmctx": "맥락 책", "wmrev": "거꾸로 읽기", "bind": "조사 묶기", "track": "따라가기", "props": "물체 성질",
         "grav": "중력 · 받침", "wmframe": "방의 틀", "contain": "담김", "count": "세기", "succ": "세는 노래의 차례",
         "scale": "축척", "views": "시점", "vturn": "시점 돌리기", "goal": "목표", "self": "나", "branch": "갈래",
         "timeline": "시간 축", "epi": "순서 장치", "gate": "문지기"}
WORLD_NAMES = {"BELL": "종소리 세상", "SP": "공간 세상 @sp"}
KEY_NAMES = {"d72 next 0": "종 0", "d72 next 1": "종 1", "d72 next 2": "종 2", "d72 next 3": "종 3"}
BELL_KEYS = ["d72 next 0", "d72 next 1", "d72 next 2", "d72 next 3", "chain", "chain flipped", "describe",
             "describe flipped", "never-heard", "story"]


def life(sd, c):
    f = os.path.join(RL.CACHE, f"seed{sd}_{c}.pkl")
    return pickle.load(open(f, "rb")) if os.path.exists(f) else None


def values(world, r, keys):
    """the main score first, then every column key (NaN when the life did not record it)"""
    main = B.score(world, r, keys if world == "SP" else None)
    return [main] + [D69.end(r, k) for k in keys]


def world_map(world, seeds, parts, keys):
    F = {sd: values(world, life(sd, B.full(world)), keys) for sd in seeds}
    E = {sd: values(world, life(sd, B.empty(world)), keys) for sd in seeds}
    cols = ["주 점수"] + keys
    clean = lambda v: [None if np.isnan(x) else round(float(x), 4) for x in v]
    with np.errstate(all="ignore"):
        out = {"columns": cols, "full": clean(np.nanmean([F[sd] for sd in seeds], axis=0)),
               "empty": clean(np.nanmean([E[sd] for sd in seeds], axis=0)), "parts": {}}
    # the parts this stage actually ran (the screen: all; the confirm: the flagged ones, seeds 0-9 -- D97_DESIGN 8)
    ran = lambda q: all(os.path.exists(os.path.join(RL.CACHE, f"seed{sd}_{c}.pkl")) for sd in seeds
                        for c in [B.minus(world, q)] + ([B.plus(world, q)] if q != "gate" else []))
    # (the confirm edition also drops a part FULL does not carry -- its "-p" brain is FULL itself, e.g. the bell world's
    # timeline; the screen edition keeps such rows as they were, R = 0)
    for p in [q for q in parts + ["gate"] if ran(q) and (seeds == B.SCREEN or B.minus(world, q) != B.full(world))]:
        M = {sd: values(world, life(sd, B.minus(world, p)), keys) for sd in seeds}
        R = np.array([np.subtract(F[sd], M[sd]) for sd in seeds])
        A = None
        if p != "gate":
            P_ = {sd: values(world, life(sd, B.plus(world, p)), keys) for sd in seeds}
            A = np.array([np.subtract(P_[sd], E[sd]) for sd in seeds])

        def cells(X):
            with np.errstate(all="ignore"):
                m = np.nanmean(X, axis=0)
            same = [bool((np.all(X[:, j] > 0) or np.all(X[:, j] < 0)) and abs(m[j]) >= DELTA) for j in range(X.shape[1])]
            return [None if np.isnan(v) else round(float(v), 4) for v in m], same

        Rm, Rs = cells(R)
        row = {"R": Rm, "R_marked": Rs}
        if A is not None:
            Am, As = cells(A)
            row.update({"A": Am, "A_marked": As})
        # the screen's removal rule (run_d93b.py): main |mean R| >= Δ, or (SP) a key moved by >= Δ in every seed
        moved = [cols[j] for j in range(1, len(cols)) if world == "SP" and
                 (np.all(R[:, j] >= DELTA) or np.all(R[:, j] <= -DELTA))]
        effect = bool(abs(np.nanmean(R[:, 0])) >= DELTA or moved)
        said = [life(sd, B.full(world))[-1].get(f"use {p} said rows", 0) for sd in seeds] if p in B.GATED else None
        row.update({"moved": moved, "effect": effect,
                    "speaks": None if said is None else bool(any(s > 0 for s in said)),
                    "said_rows": None if said is None else int(np.mean(said))})
        out["parts"][p] = row
    judged = [p for p, r in out["parts"].items() if r["speaks"] is not None]
    agree = [p for p in judged if out["parts"][p]["speaks"] == out["parts"][p]["effect"]]
    out["agreement"] = {"parts": len(judged), "agree": len(agree), "share": round(len(agree) / len(judged), 3) if judged else None,
                        "disagree": [p for p in judged if p not in agree]}
    return out


def pair_rows():
    """finding 192: one row per partner 2 x 2 (run_d93b2.PAIRS), read as run_d93b2.py reads it"""
    import run_d93b2 as P
    keys = D69.r1_keys("sp", life(0, B.full("SP")))
    txt = lambda v: " · ".join(f"{t:.3f}" for t in v)
    rows = []
    for w, (a, b) in P.PAIRS.items():
        S = lambda c: np.array([P.s_at(w, life(sd, c), -1, keys) for sd in P.SEEDS])
        f, ma, mb, mab = S(B.full(w)), S(B.minus(w, a)), S(B.minus(w, b)), S(P.minus2(w, a, b))
        da, db, x = mb - mab, ma - mab, f - ma - mb + mab
        alone = S(B.plus(w, b)) - S(B.empty(w)) if w == "BELL" else None
        needs_a = bool(np.all(da <= P.HALF))
        needs_b = bool(np.all(db <= alone + P.HALF)) if alone is not None else None
        changed = max(s.get(f"use {a} changed", 0) for sd in P.SEEDS for s in life(sd, B.minus(w, b)))
        r4 = lambda v: round(float(v), 4)
        rows.append({"id": f"{w}:{a}+{b}", "world": w, "world_name": WORLD_NAMES[w], "a": a, "a_name": NAMES.get(a, a),
                     "b": b, "b_name": NAMES.get(b, b), "s_full": r4(f.mean()), "s_minus_a": r4(ma.mean()),
                     "s_minus_b": r4(mb.mean()), "s_minus_both": r4(mab.mean()), "d_a": r4(da.mean()), "d_a_seeds": txt(da),
                     "d_b": r4(db.mean()), "d_b_seeds": txt(db), "x": r4(x.mean()), "x_seeds": txt(x),
                     "b_alone_seeds": txt(alone) if alone is not None else "",
                     "a_needs_b": needs_a, "a_needs_b_text": "참" if needs_a else "거짓",
                     "b_needs_a": needs_b,
                     "b_needs_a_text": "읽지 않음(보고만)" if needs_b is None else ("참(혼자 몫을 넘는 부분)" if needs_b else "거짓"),
                     "kind_text": "서로 짝" if needs_a and needs_b else (f"한쪽({NAMES.get(a, a)} → {NAMES.get(b, b)})"
                                                                     if needs_a else "이름 없음"),
                     "a_changed_without_b": float(changed), "half": P.HALF, "seeds": f"{P.SEEDS[0]}~{P.SEEDS[-1]}",
                     "n_seeds": len(P.SEEDS), "finding": "발견 192"})
    return rows


if __name__ == "__main__" and sys.argv[1:2] == ["pairs"]:
    rows = pair_rows()
    json.dump(rows, open("d97a_pairs.json", "w"), ensure_ascii=False)
    for r in rows:
        print(f"{r['id']}: S FULL {r['s_full']:.3f} -A {r['s_minus_a']:.3f} -B {r['s_minus_b']:.3f} -both {r['s_minus_both']:.3f} | "
              f"D_A {r['d_a']:+.3f} [{r['d_a_seeds']}] D_B {r['d_b']:+.3f} [{r['d_b_seeds']}] X {r['x']:+.3f} [{r['x_seeds']}] | "
              f"A needs B {r['a_needs_b']}, B needs A {r['b_needs_a']} -> {r['kind_text']}; A changed without B "
              f"{r['a_changed_without_b']:.0f}")
    print(f"rows: pairs {len(rows)}")
    sys.exit(0)

if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "screen"
    seeds = B.SCREEN if stage == "screen" else B.CONFIRM
    sp_full = [life(sd, B.full("SP")) for sd in B.SCREEN]
    sp_parts = B.parts_of("SP", sp_full)
    keys_sp = D69.r1_keys("sp", sp_full[0])
    data = {"stage": stage, "seeds": seeds, "delta": DELTA,
            "BELL": world_map("BELL", seeds, B.parts_of("BELL"), BELL_KEYS),
            "SP": world_map("SP", seeds, sp_parts, keys_sp)}
    json.dump(data, open("d97a_map.json", "w"), ensure_ascii=False, indent=1)
    for w in ("BELL", "SP"):
        d = data[w]
        print(f"=== {w} ({stage}, seeds {seeds[0]}-{seeds[-1]}): FULL main {d['full'][0]:.3f}, EMPTY main {d['empty'][0]:.3f}")
        for p, r in d["parts"].items():
            marked = [d["columns"][j] for j, m in enumerate(r["R_marked"]) if m]
            print(f"  {p:9s} speaks {r['speaks']!s:5s} said {r['said_rows']!s:>7s} | R main {r['R'][0]:+.3f} | effect {r['effect']!s:5s}"
                  f" | R marked {marked}")
        a = d["agreement"]
        print(f"  speaks vs effect: {a['agree']} of {a['parts']} agree (share {a['share']}); disagree {a['disagree']}")

    cells, parts, worlds = [], [], []
    for w in ("BELL", "SP"):
        d = data[w]
        for p, r in d["parts"].items():
            for j, k in enumerate(d["columns"]):
                cells.append({"world": w, "part": p, "key": KEY_NAMES.get(k, k), "col": j, "R": r["R"][j],
                              "A": r["A"][j] if "A" in r else None, "R_marked": r["R_marked"][j],
                              "A_marked": r["A_marked"][j] if "A" in r else False})
            a = r["A"][0] if "A" in r else None
            parts.append({"id": f"{w}:{p}", "world": w, "world_name": WORLD_NAMES[w], "part": p, "name": NAMES.get(p, p),
                          "speaks": r["speaks"], "said_rows": r["said_rows"], "effect": r["effect"],
                          "speaks_text": "—" if r["speaks"] is None else ("말함" if r["speaks"] else "조용함"),
                          "effect_text": "있음" if r["effect"] else "없음",
                          "agree_text": "—" if r["speaks"] is None else ("맞음" if r["speaks"] == r["effect"] else "어긋남"),
                          "R_main": r["R"][0], "A_main": a,
                          "I_main": None if a is None or r["R"][0] is None else round(r["R"][0] - a, 4),
                          "moved_keys": len(r["moved"]), "stage": stage})
        g = d["agreement"]
        worlds.append({"world": w, "name": WORLD_NAMES[w], "full_main": d["full"][0], "empty_main": d["empty"][0],
                       "pre": round(d["full"][0] - d["empty"][0], 4), "judged": g["parts"], "agree": g["agree"],
                       "share": g["share"], "disagree": ", ".join(NAMES.get(p, p) for p in g["disagree"]) or "없음",
                       "seeds": f"{seeds[0]}~{seeds[-1]}", "n_seeds": len(seeds), "delta": DELTA,
                       "stage": "1단계 거르기" if stage == "screen" else "2단계 확인"})
    for name, rows in (("cells", cells), ("parts", parts), ("worlds", worlds)):
        json.dump(rows, open(f"d97a_{name}.json", "w"), ensure_ascii=False)
    print(f"rows: cells {len(cells)}, parts {len(parts)}, worlds {len(worlds)}")
