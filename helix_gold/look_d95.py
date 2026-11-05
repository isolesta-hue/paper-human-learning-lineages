"""D95 look (2026-10-28; records only, seed 0 -- not a judged seed; before the pre-registration is fixed): the general
reader's first sessions in the two worlds -- does the binding form, to what, how soon, at what cost.
  WG  = W94 + "+timeline+tlpred+tlquiet+tlgen" in "@when" (sessions 1-4)
  GGW = the relation story world with "when" ("@d72swhen") base brain + "+timeline+tlpred+tlquiet+tlgen" (sessions 1-4)
Prints per session: the bindings ("tl gen bind"), the part's "when" keys, the gate's say, the CPU.
    python3 look_d95.py"""
import json
import os

import run_d94 as D94
import run_timeline as T1
from check_timeline_reg import live

GEN = "+timeline+tlpred+tlquiet+tlgen"
WG = D94.W94 + GEN
GBSW = T1.GBS.replace("@d72stick", "@d72swhen")
GGW = GBSW + GEN

if __name__ == "__main__":
    for name, cond, keys in (("WG @when", WG, ("when to", "when echo")),
                             ("GGW @d72swhen", GGW, ("d72 when to", "d72 when echo", "d72 relq ocause"))):
        steps = live(cond, 0, n=4)
        for i, s in enumerate(steps):
            print(f"{name} session {i + 1}: bind {s.get('tl gen bind')} | " +
                  " | ".join(f"{k} {s.get(k, float('nan')):.3f}" for k in keys) +
                  f" | says in {s.get('use timeline says in')} | tl things {s.get('tl things')} clocks {s.get('tl clock words')}",
                  flush=True)
    print("exit 0")
