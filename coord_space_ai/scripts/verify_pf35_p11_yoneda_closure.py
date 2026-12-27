r"""Track 3 `P11` 요네다 자기사상(Endomorphism) 폐쇄 법칙 (`T_op : S -> S` 가중치 결속) 15초 GPU 재검증.

동일한 가중치 결속(`logits = x_out @ state_emb.T`) 조건에서
기준선(FFT) vs `PF30` vs **`P11` 요네다 직교 `O(4)` 연산자**의
미학습 2단계 쌍 · 미학습 3단계 · 미학습 4단계 · **미학습 8단계** 제로샷 일반화를 1:1 공정 대조한다.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from coord_space.encoder.spatial_geometry_torch import BaselineOTRWaveLayer
from coord_space.encoder.spatial_geometry_track3_torch import FiberBundleSU2GaugeLayer, YonedaOperatorLayer


def _seed(s: int) -> None:
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _apply_d4(state: int, op: int) -> int:
    r, f = state % 4, state // 4
    if op == 0: r = (r + 1) % 4
    elif op == 1: r, f = (-r) % 4, 1 - f
    elif op == 2: r, f = (2 - r) % 4, 1 - f
    elif op == 3: r = (r - 1) % 4
    return f * 4 + r


def gen_d4(seed: int = 1101):
    rng = random.Random(seed)
    held_out_2 = {(0, 1), (1, 0), (1, 2), (2, 1)}

    def build(n: int, mode: str, max_len: int = 8):
        s0 = torch.zeros((n,), dtype=torch.long)
        ops = torch.zeros((n, max_len), dtype=torch.long)
        msk = torch.zeros((n, max_len), dtype=torch.float32)
        y = torch.zeros((n,), dtype=torch.long)
        for i in range(n):
            st = rng.randrange(8)
            if mode == "train":
                if rng.random() < 0.40:
                    chain = [rng.randrange(4)]
                else:
                    while True:
                        pair = (rng.randrange(4), rng.randrange(4))
                        if pair not in held_out_2:
                            chain = list(pair)
                            break
            elif mode == "ood_pair2":
                chain = list(rng.choice(list(held_out_2)))
            elif mode == "ood_len3":
                chain = [rng.randrange(4) for _ in range(3)]
            elif mode == "ood_len4":
                chain = [rng.randrange(4) for _ in range(4)]
            else:
                chain = [rng.randrange(4) for _ in range(8)]
            cur = st
            for k, op in enumerate(chain):
                ops[i, k] = op; msk[i, k] = 1.0
                cur = _apply_d4(cur, op)
            s0[i] = st; y[i] = cur
        return s0, ops, msk, y

    return (
        build(2400, "train"),
        build(400, "ood_pair2"),
        build(500, "ood_len3"),
        build(500, "ood_len4"),
        build(500, "ood_len8"),
    )


class TiedBaselineWaveNet(nn.Module):
    def __init__(self, d: int = 64) -> None:
        super().__init__()
        self.state_emb = nn.Embedding(8, d)
        self.op_emb = nn.Embedding(5, d)
        self.base = nn.ModuleList([BaselineOTRWaveLayer(d // 2, 3) for _ in range(3)])
        self.scale = nn.Parameter(torch.tensor(4.0))

    def forward(self, s0: torch.Tensor, ops: torch.Tensor, msk: torch.Tensor) -> torch.Tensor:
        op_in = torch.where(msk > 0.5, ops, torch.full_like(ops, 4))
        seq = torch.cat([self.state_emb(s0).unsqueeze(1), self.op_emb(op_in)], dim=1)
        h = seq.shape[-1] // 2
        re, im = seq[..., :h], seq[..., h:]
        for ly in self.base:
            re, im = ly(re, im)
        out = torch.cat([re.mean(1), im.mean(1)], dim=-1)
        out_n = F.normalize(out, dim=-1)
        emb_n = F.normalize(self.state_emb.weight, dim=-1)
        return torch.matmul(out_n, emb_n.t()) * torch.clamp(self.scale, 1.0, 20.0)


class TiedYonedaO4Net(nn.Module):
    r"""요네다 자기사상(Endomorphism) 폐쇄: 연산자 $T_{op}: S \to S$ 가 동일 상태 공간으로 정확히 귀환!"""

    def __init__(self, d: int = 64) -> None:
        super().__init__()
        self.state_emb = nn.Embedding(8, d)
        self.yoneda = YonedaOperatorLayer(d, n_ops=4)
        self.scale = nn.Parameter(torch.tensor(6.0))

    def forward(self, s0: torch.Tensor, ops: torch.Tensor, msk: torch.Tensor) -> torch.Tensor:
        x = F.normalize(self.state_emb(s0), dim=-1)
        x_out = self.yoneda.apply_chain(x, ops, msk)  # 정확 직교 O(4) → 노름 1.0000 영구 보존!
        emb_n = F.normalize(self.state_emb.weight, dim=-1)
        return torch.matmul(x_out, emb_n.t()) * torch.clamp(self.scale, 1.0, 20.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=Path, default=Path("/home/samsung/dami_pf35_track3_p11_closure_eval.json"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = 202635
    _seed(seed)

    # 1. Exact L2 unitarity check for P9 + STE O(4) ortho check for P11
    p9 = FiberBundleSU2GaugeLayer(64, n_frames=8).to(device).eval()
    p11 = YonedaOperatorLayer(32, n_ops=4).to(device).eval()
    with torch.no_grad():
        re = torch.randn(4, 16, 64, device=device)
        im = torch.randn(4, 16, 64, device=device)
        a1 = torch.tensor([1.3, 0.0, 0.0], device=device).view(1, 1, 1, 3).expand(4, 16, 32, 3)
        a2 = torch.tensor([0.0, 1.3, 0.0], device=device).view(1, 1, 1, 3).expand(4, 16, 32, 3)
        u12 = p9.compose_su2_two_frames(a1, a2)
        tr, ti = p9.apply_su2_mat(re, im, u12)
        l2_in = float(torch.sqrt((re.pow(2) + im.pow(2)).mean()).item())
        l2_tr = float(torch.sqrt((tr.pow(2) + ti.pow(2)).mean()).item())
        p9_l2_drift = abs(l2_tr - l2_in)

        Q0 = p11.get_op_matrices(torch.tensor([0], device=device))[0]
        p11_ortho_err = float((torch.matmul(Q0.transpose(-1, -2), Q0) - torch.eye(4, device=device)).abs().max().item())

    # 2. Tied-Endomorphism D4 Zero-Shot Generalization (seen 1~2 -> unseen 2, 3, 4, 8-step!)
    tr, ood2, ood3, ood4, ood8 = gen_d4(seed)
    tr = [t.to(device) for t in tr]
    ood2 = [t.to(device) for t in ood2]
    ood3 = [t.to(device) for t in ood3]
    ood4 = [t.to(device) for t in ood4]
    ood8 = [t.to(device) for t in ood8]

    rows = []
    for name, cls in [("G0_Tied_Base_FFT", TiedBaselineWaveNet), ("G11_Yoneda_Tied_O4", TiedYonedaO4Net)]:
        _seed(seed)
        m = cls(64).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=8.0e-3, weight_decay=0.0)
        rng = random.Random(seed + 11)
        t0 = time.perf_counter()
        m.train()
        for _ in range(500):
            idx = torch.tensor([rng.randrange(len(tr[3])) for _ in range(64)], device=device)
            loss = F.cross_entropy(m(tr[0][idx], tr[1][idx], tr[2][idx]), tr[3][idx])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        m.eval()
        with torch.no_grad():
            a_tr = float((m(tr[0][:400], tr[1][:400], tr[2][:400]).argmax(-1) == tr[3][:400]).float().mean().item())
            a2 = float((m(ood2[0], ood2[1], ood2[2]).argmax(-1) == ood2[3]).float().mean().item())
            a3 = float((m(ood3[0], ood3[1], ood3[2]).argmax(-1) == ood3[3]).float().mean().item())
            a4 = float((m(ood4[0], ood4[1], ood4[2]).argmax(-1) == ood4[3]).float().mean().item())
            a8 = float((m(ood8[0], ood8[1], ood8[2]).argmax(-1) == ood8[3]).float().mean().item())
        row = {
            "name": name,
            "seen_1_2step": round(a_tr, 4),
            "ood_unseen_pair2": round(a2, 4),
            "ood_unseen_len3": round(a3, 4),
            "ood_unseen_len4": round(a4, 4),
            "ood_unseen_len8": round(a8, 4),
            "sec": round(time.perf_counter() - t0, 2),
        }
        rows.append(row)
        print(
            f"[T11 Closure | {name:18s}] seen={a_tr*100:5.1f}% | unseen_2={a2*100:5.1f}% | "
            f"unseen_3={a3*100:5.1f}% | unseen_4={a4*100:5.1f}% | unseen_8={a8*100:5.1f}% | {row['sec']:4.1f}s",
            flush=True,
        )

    out = {
        "p9_l2_unitary_drift_exact": round(p9_l2_drift, 9),
        "p11_ste_o4_ortho_err_exact": round(p11_ortho_err, 8),
        "T11_yoneda_closure_zeroshot": rows,
    }
    args.out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
