"""D113 T1 reading aid (2026-11-04; written and committed BEFORE run_d113.py printed its table; run only after its DECISION).
It reads the cached lives only (no life is run) and judges nothing -- the judgement is run_d113.py's, by its docstring.
(1) PARTS: per world, each gated part's use at the last session, mean over seeds 0-2, in P / N / X -- the rows where it
    spoke ("use <p> said rows"), the question forms where it speaks of those graded ("says in" / "forms"), and its usefulness
    record ("net") -- whether the no-pointing world quieted a part and whether the bridge brought it back (run_d113 (b)'s
    "whether the gate quieted a part"; 실-8 (4)).
(2) CURVES: per judged key (J by run_d113's own rule: the ability keys whose loss P - N is >= Delta), the value per session,
    mean over seeds, of P / N / X; the first session where N is below P by >= Delta (the first divergence on the session
    axis) and X there.
    PYTHONDONTWRITEBYTECODE=1 python3 read_d113_parts.py > read_d113_parts.out
"""
import os
import pickle

import numpy as np

import run_d113 as D
import run_long as RL
import run_t3 as T3
import worldmodel as WM


def life(sd, c):
    with open(os.path.join(RL.CACHE, f"seed{sd}_{c}.pkl"), "rb") as fh:
        return pickle.load(fh)


def val(s, k):
    v = s.get(k)
    return np.nan if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)


def main():
    for w in D.WORLDS:
        a = D.arms(w)
        out = {n: {sd: life(sd, c) for sd in D.S1} for n, c in a.items()}
        print(f"=== {w}: parts at the last session (mean over seeds {D.S1}) -- said rows / speaks in forms of graded / net",
              flush=True)
        for p, _ in WM.GATED:
            cells = []
            for n in a:
                last = [out[n][sd][-1] for sd in D.S1]
                if f"use {p} said rows" not in last[0]:
                    cells.append(f"{n} -")
                    continue
                m = {x: float(np.nanmean([val(s, f"use {p} {x}") for s in last])) for x in ("said rows", "says in", "forms", "net")}
                cells.append(f"{n} {m['said rows']:7.1f} / {m['says in']:4.1f} of {m['forms']:4.1f} / {m['net']:+6.1f}")
            print(f"   {p:9s} " + "   ".join(cells), flush=True)
        keys = T3.keys_of(out["P"][0][-1], out["N"][0][-1])
        abil = T3.ability(w, keys)
        S = {n: {sd: {k: D.area(out[n][sd], k) for k in keys} for sd in D.S1} for n in a}
        Lk = {k: float(np.nanmean([S["P"][sd][k] - S["N"][sd][k] for sd in D.S1])) for k in abil}
        J = sorted((k for k in abil if not np.isnan(Lk[k]) and Lk[k] >= D.DELTA), key=lambda k_: -Lk[k_])
        print(f"=== {w}: curves of the judged keys (J = {len(J)}), mean over seeds per session: P / N / X", flush=True)
        n_s = min(len(out[n][sd]) for n in a for sd in D.S1)
        for k in J:
            cur = {n: [float(np.nanmean([val(out[n][sd][i], k) for sd in D.S1])) for i in range(n_s)] for n in a}
            first = next((i for i in range(n_s) if cur["P"][i] - cur["N"][i] >= D.DELTA), None)
            where = (f"first session N <= P - {D.DELTA}: {first + 1} (P {cur['P'][first]:.3f}, N {cur['N'][first]:.3f}, "
                     f"X {cur['X'][first]:.3f})" if first is not None else f"N never {D.DELTA} below P in a session")
            print(f"   {k}: {where}", flush=True)
            for n in a:
                print(f"      {n} " + " ".join("  .  " if np.isnan(x) else f"{x:.2f}" for x in cur[n]), flush=True)
    print("exit 0", flush=True)


if __name__ == "__main__":
    main()
    os._exit(0)
