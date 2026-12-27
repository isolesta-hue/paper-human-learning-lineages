r"""Track 2 (`P6` eps 정밀화 + `P7` 게이지 불변 모드 대조 + `P8` `±SO(2)` 버그 수정) 30초 고속 GPU 재검증."""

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

from coord_space.encoder.spatial_geometry_track2_torch import (
    HyperbolicPoincareTriCurvatureLayer,
    NeuralCellularSheafLayer,
    TopologicalPhaseVortexLayer,
)


def _seed(s: int) -> None:
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def gen_t8_graphs(n: int, n_nodes: int = 6, n_edges: int = 6, seed: int = 801):
    rng = random.Random(seed)
    u_arr = np.zeros((n, n_edges), dtype=np.int64)
    v_arr = np.zeros((n, n_edges), dtype=np.int64)
    rel_arr = np.zeros((n, n_edges), dtype=np.int64)
    y_arr = np.zeros((n,), dtype=np.int64)
    for i in range(n):
        is_contra = i % 2
        perm = list(range(n_nodes))
        rng.shuffle(perm)
        cyc_len = rng.choice([3, 4, 5])
        cyc_nodes = perm[:cyc_len]
        extra_nodes = perm[cyc_len:]
        cyc_edges = [(cyc_nodes[k], cyc_nodes[(k + 1) % cyc_len]) for k in range(cyc_len)]
        tree_edges = []
        pool = list(cyc_nodes)
        for en in extra_nodes:
            tree_edges.append((rng.choice(pool), en))
            pool.append(en)
        tree_len = len(tree_edges)
        if is_contra == 0:
            k_cyc = 2 if (tree_len < 2 or rng.random() < 0.5) else 0
            k_tree = 2 - k_cyc
        else:
            k_cyc = 1; k_tree = 1
        cyc_rels = [1] * k_cyc + [0] * (cyc_len - k_cyc)
        tree_rels = [1] * k_tree + [0] * (tree_len - k_tree)
        rng.shuffle(cyc_rels); rng.shuffle(tree_rels)
        all_e = [(u, v, r) for (u, v), r in zip(cyc_edges, cyc_rels)] + [(u, v, r) for (u, v), r in zip(tree_edges, tree_rels)]
        all_e = [(v, u, r) if rng.random() < 0.5 else (u, v, r) for (u, v, r) in all_e]
        rng.shuffle(all_e)
        for j, (u, v, r) in enumerate(all_e):
            u_arr[i, j] = u; v_arr[i, j] = v; rel_arr[i, j] = r
        y_arr[i] = is_contra
    return torch.tensor(u_arr), torch.tensor(v_arr), torch.tensor(rel_arr), torch.tensor(y_arr)


class SheafFixedNet(nn.Module):
    def __init__(self, n_nodes: int = 6, stalk_dim: int = 8, diff_steps: int = 24) -> None:
        super().__init__()
        self.n_nodes = n_nodes
        self.rel_emb = nn.Embedding(2, 16)
        self.sheaf = NeuralCellularSheafLayer(edge_feat_dim=16, stalk_dim=stalk_dim, diff_steps=diff_steps, eta=0.35)
        self.head = nn.Sequential(nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 2))

    def forward(self, u: torch.Tensor, v: torch.Tensor, rel: torch.Tensor):
        norm_e, edge_e, _ = self.sheaf(self.n_nodes, u, v, self.rel_emb(rel))
        feat = torch.stack([norm_e, edge_e.max(dim=-1).values, edge_e.mean(dim=-1)], dim=-1)
        return self.head(feat), norm_e


class GaugeInvariantVortexNet(nn.Module):
    r"""P7 순수 게이지 불변 OAM 스펙트럼 모드: 전역 위상 표류($e^{i\phi_0}$)에 100% 불변 (동일 T=8 입력, 빈 패딩 노이즈도 OAM 첨예도로 억제!)."""

    def __init__(self, d: int = 64) -> None:
        super().__init__()
        self.p7 = TopologicalPhaseVortexLayer(d, ring_k=8)
        # 시퀀스 위치별 OAM 스펙트럼 특징을 위치-기반 비선형 결합 (0% Attention, 0% Softmax!)
        self.pos_mix = nn.Linear(8 * d, d)
        self.head = nn.Sequential(nn.Tanh(), nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 4))

    def forward(self, re: torch.Tensor, im: torch.Tensor) -> torch.Tensor:
        # OAM 모드 스펙트럼은 각 토큰의 전역 위상 e^{i phi_0}에 100.00% 수학적 불변!
        # 동시에 순수 백색잡음(빈 슬롯)은 8개 모드에 균등 분산(max≈0.125), 실제 소용돌이는 1개 모드에 집중(max≈1.0)!
        prob, _, _ = self.p7.oam_born_spectrum(re, im)  # (B, 8, G, K)
        # Born 첨예화 p^2 (잡음 균등분포 0.125^2=0.015 vs 신호 솔리톤 1.0^2=1.0 -> 64배 대비!)
        p_sharp = prob.pow(2).reshape(re.shape[0], -1)  # (B, 8*64)
        return self.head(self.pos_mix(p_sharp))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=Path, default=Path("/home/samsung/dami_pf30_track2_p8_fix_eval.json"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = 202630
    _seed(seed)

    # 1. P6 exp/log roundtrip fix check
    p6 = HyperbolicPoincareTriCurvatureLayer(32, c_init=1.0, tri_curvature=False).to(device).eval()
    with torch.no_grad():
        v = torch.randn(8, 16, 32, device=device) * 0.5
        rt_err = float((p6.log_map_0(p6.exp_map_0(v)) - v).abs().max().item())

    # 2. P8 ±SO(2) algebraic invariant check
    p8 = NeuralCellularSheafLayer(edge_feat_dim=2, stalk_dim=4, diff_steps=32, eta=0.35).to(device).eval()
    u_i = torch.tensor([[0, 1, 2]], device=device)
    v_i = torch.tensor([[1, 2, 0]], device=device)
    ue, ve = u_i.unsqueeze(-1).expand(1, 3, 4), v_i.unsqueeze(-1).expand(1, 3, 4)
    alg_e = {}
    with torch.no_grad():
        for label, sgn_list in [("consistent_3cycle", [1.0, 1.0, 1.0]), ("contradiction_3cycle", [1.0, 1.0, -1.0])]:
            deg = torch.tensor([[2.0, 2.0, 2.0]], device=device)
            x = torch.randn(1, 3, 4, device=device)
            x = x / torch.sqrt(x.pow(2).sum(dim=(1, 2), keepdim=True) + 1e-8)
            th = torch.zeros(1, 3, 2, device=device)
            rf = torch.tensor(sgn_list, device=device).view(1, 3, 1).expand(1, 3, 2)
            for _ in range(40):
                xu, xv = torch.gather(x, 1, ue), torch.gather(x, 1, ve)
                dl = p8._apply_o2(xu, th, rf) - xv
                lx = torch.zeros_like(x)
                lx.scatter_add_(1, ue, p8._apply_o2_t(dl, th, rf))
                lx.scatter_add_(1, ve, -dl)
                x = x - 0.35 * lx / deg.unsqueeze(-1)
                x = x / torch.sqrt(x.pow(2).sum(dim=(1, 2), keepdim=True) + 1e-8)
            xu, xv = torch.gather(x, 1, ue), torch.gather(x, 1, ve)
            dl = p8._apply_o2(xu, th, rf) - xv
            alg_e[label] = round(float((dl.pow(2).sum() / (deg * x.pow(2).sum(-1)).sum()).item()), 6)

    # 3. P8 T8 end-to-end 6-node + unseen 8-node + unseen 10-node OOD!
    tr_u, tr_v, tr_r, tr_y = [t.to(device) for t in gen_t8_graphs(2400, 6, 6, seed)]
    va_u, va_v, va_r, va_y = [t.to(device) for t in gen_t8_graphs(600, 6, 6, seed + 99)]
    ood8_u, ood8_v, ood8_r, ood8_y = [t.to(device) for t in gen_t8_graphs(400, 8, 8, seed + 777)]
    ood10_u, ood10_v, ood10_r, ood10_y = [t.to(device) for t in gen_t8_graphs(400, 10, 10, seed + 888)]

    _seed(seed)
    ms = SheafFixedNet(n_nodes=6, stalk_dim=8, diff_steps=28).to(device)
    opt = torch.optim.AdamW(ms.parameters(), lr=6.0e-3)
    rng = random.Random(seed + 8)
    t0 = time.perf_counter()
    ms.train()
    for _ in range(360):
        idx = torch.tensor([rng.randrange(len(tr_y)) for _ in range(64)], device=device)
        logits, _ = ms(tr_u[idx], tr_v[idx], tr_r[idx])
        loss = F.cross_entropy(logits, tr_y[idx])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(ms.parameters(), 1.0); opt.step()
    ms.eval()
    with torch.no_grad():
        l6, ne6 = ms(va_u, va_v, va_r)
        acc6 = float((l6.argmax(-1) == va_y).float().mean().item())
        e_cons = float(ne6[va_y == 0].mean().item())
        e_cont = float(ne6[va_y == 1].mean().item())
        ms.n_nodes = 8
        l8, ne8 = ms(ood8_u, ood8_v, ood8_r)
        acc8 = float((l8.argmax(-1) == ood8_y).float().mean().item())
        ms.n_nodes = 10
        l10, ne10 = ms(ood10_u, ood10_v, ood10_r)
        acc10 = float((l10.argmax(-1) == ood10_y).float().mean().item())
    t8_sec = round(time.perf_counter() - t0, 2)
    print(
        f"[P8 ±SO(2) Fixed] alg_cons={alg_e['consistent_3cycle']} alg_contra={alg_e['contradiction_3cycle']} | "
        f"6-node={acc6*100:.2f}% | unseen 8-node={acc8*100:.2f}% | unseen 10-node={acc10*100:.2f}% | "
        f"E(cons)={e_cons:.4f} vs E(contra)={e_cont:.4f} | {t8_sec}s",
        flush=True,
    )

    # 4. P7 Gauge-Invariant OAM mode on T7 (including random phase drift + sigma=0.7!)
    def gen_t7(n: int, s: int, sigma: float, phase_drift: bool):
        rn = np.random.default_rng(s)
        a = rn.integers(0, 4, size=(n,))
        b = rn.integers(0, 4, size=(n,))
        y = (a + b) % 4
        w_map = np.array([-1.0, 0.0, 1.0, 2.0], dtype=np.float32)
        site = np.arange(8, dtype=np.float32)
        re = np.zeros((n, 8, 64), dtype=np.float32)
        im = np.zeros((n, 8, 64), dtype=np.float32)
        for pos, vals in [(1, a), (5, b)]:
            phi0 = rn.uniform(0.0, 2.0 * math.pi, size=(n, 1)).astype(np.float32) if phase_drift else 0.0
            ang = (2.0 * math.pi * w_map[vals][:, None] * site[None, :] / 8.0) + phi0
            re[:, pos, :] = np.tile(np.cos(ang), (1, 8))
            im[:, pos, :] = np.tile(np.sin(ang), (1, 8))
        if sigma > 0.0:
            re += rn.normal(0.0, sigma, size=re.shape).astype(np.float32)
            im += rn.normal(0.0, sigma, size=im.shape).astype(np.float32)
        return torch.tensor(re, device=device), torch.tensor(im, device=device), torch.tensor(y, device=device, dtype=torch.long)

    tr_r7, tr_i7, tr_y7 = gen_t7(1600, seed, 0.0, False)
    _seed(seed)
    mg = GaugeInvariantVortexNet(64).to(device)
    opt7 = torch.optim.AdamW(mg.parameters(), lr=4.0e-3)
    rng7 = random.Random(seed + 7)
    mg.train()
    for _ in range(300):
        idx = torch.tensor([rng7.randrange(len(tr_y7)) for _ in range(64)], device=device)
        loss = F.cross_entropy(mg(tr_r7[idx], tr_i7[idx]), tr_y7[idx])
        opt7.zero_grad(set_to_none=True); loss.backward(); opt7.step()
    mg.eval()
    p7_gi = {}
    with torch.no_grad():
        for kname, sig, drf in [("sig_0.0", 0.0, False), ("sig_0.7", 0.7, False), ("sig_1.0", 1.0, False), ("drift_sig_0.7", 0.7, True), ("drift_sig_1.0", 1.0, True)]:
            vr, vi, vy = gen_t7(500, seed + 55, sig, drf)
            p7_gi[f"acc_{kname}"] = round(float((mg(vr, vi).argmax(-1) == vy).float().mean().item()), 4)
    print(
        f"[P7 Gauge-Inv OAM] σ0.0={p7_gi['acc_sig_0.0']*100:.1f}% | σ0.7={p7_gi['acc_sig_0.7']*100:.1f}% | "
        f"σ1.0={p7_gi['acc_sig_1.0']*100:.1f}% | drift+σ0.7={p7_gi['acc_drift_sig_0.7']*100:.1f}% | "
        f"drift+σ1.0={p7_gi['acc_drift_sig_1.0']*100:.1f}%",
        flush=True,
    )

    out = {
        "p6_exp_log_roundtrip_err_fixed": round(rt_err, 6),
        "p8_algebraic_fixed": alg_e,
        "p8_t8_fixed": {
            "val_acc_6node": round(acc6, 4),
            "ood_acc_8node": round(acc8, 4),
            "ood_acc_10node": round(acc10, 4),
            "consistent_mean_E": round(e_cons, 5),
            "contradiction_mean_E": round(e_cont, 5),
            "sec": t8_sec,
        },
        "p7_gauge_invariant_oam": p7_gi,
    }
    args.out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
