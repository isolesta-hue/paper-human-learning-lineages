r"""Sia 2.1 (`Sia-Next`) 배치 병렬 GPU/CPU 뉴로모픽 가변 반도체 3D 멤리스터 두뇌 (`0% Attention · 0% Softmax · 0% Backprop`).

전체 학습·추론·평가 전 구간이 `@torch.no_grad()` 내부에서 **역전파 `0%` · 어텐션 `0%` · Softmax `0%`** 로 동작한다!

핵심 3계층 생체 가변 반도체 구조 (`SIA_POWER_TIERS` `tier1 512N → tier2 4,096N → tier3 21,952N → tier4 64,000N` 완전 지원):
  1. **감각 피질 (`0-BP` 3인자 헤비안 어휘 시냅스 `V × S` + 국소 부정 억제 개재뉴런)**:
     - 고정 시드 희소 양극성(Kanerva SDM) 감각 기저 위에서, `D139_clean` 언어 경험만으로
       `ΔW = η · DA · (pre ⊗ post)` 국소 3인자 헤비안 가소성으로 단어·동의어·부정 극성을 체화한다.
     - 부정어(`ROLE_NEG`)·예외어(`ROLE_EXCEPTION`) 감지 시 국소 창 극성 반전 + 무선 `NE` 경보 자동 발동!
  2. **공유 3D 입체 멤리스터 격자 (`N = gx×gy×gz`, `2×2×2` Dale 타일 `75% E / 25% I`, 꿀벌 `k-WTA`)**:
     - 배치 `B`개의 입력을 단일 공유 멤리스터 지형(`conductance[N, 6]`) 위에서 병렬 시뮬레이션.
     - **3대 완전 분리 국소 규칙**: ① 화학물질 가변 논리 게이트(`AND/OR/XOR`) · ② 입력 무관 콘웨이 자발 항상성 CA(`σ ≈ 1.0`) · ③ 독립 랭턴 개미 신호 보행자(Softmax `0%` 거듭제곱 탐색).
     - **실시간 무영향 2채널 장노출 필름** + 망막 측면 억제 대비 정규화(`φ ∈ ℝ^{2N}`) → **사후 도파민 3인자 흙바닥 지형 침식**.
  3. **피질-운동 판독기 (`0-BP` 3인자 Oja/헤비안 연상 `W_sem` + 도파민 판정 시냅스 `w_judge`)**:
     - `Bi-Associative` 공명(질문 지문 vs 선지 지문) + `Cross-Circuit` 3D 격자 일치/대조 판독 + 정직 기권 마진 산출.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from coord_space.power_tiers import SIA_POWER_TIER_MAP, SiaPowerTierSpec

# 3D 6방향 직교 회전 및 반대 방향 테이블 (+x, -x, +y, -y, +z, -z)
_OFFSETS_3D = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
_TURN_RIGHT = (2, 3, 4, 5, 0, 1)
_TURN_LEFT = (5, 4, 1, 0, 3, 2)
_OPP_DIR = (1, 0, 3, 2, 5, 4)


@dataclass
class Sia21BuildConfig:
    tier_id: str = "tier1_standard"
    grid_shape: Tuple[int, int, int] = (8, 8, 8)
    sensory_dim: int = 64
    sem_dim: int = 128
    vocab_size: int = 32768
    n_walkers: int = 24
    kwta_ratio: float = 0.08
    n_ticks: int = 12
    inject_ticks: int = 4
    exposure_cap: float = 24.0
    seed: int = 202635

    @property
    def neurons(self) -> int:
        return int(self.grid_shape[0] * self.grid_shape[1] * self.grid_shape[2])

    @classmethod
    def from_tier(cls, tier_id: str, *, vocab_size: int = 32768, seed: int = 202635) -> "Sia21BuildConfig":
        spec: SiaPowerTierSpec = SIA_POWER_TIER_MAP.get(tier_id, SIA_POWER_TIER_MAP["tier1_standard"])
        if spec.level == 1:
            return cls(
                tier_id=spec.tier_id, grid_shape=spec.grid_shape,
                sensory_dim=64, sem_dim=128, vocab_size=vocab_size,
                n_walkers=24, n_ticks=12, seed=seed,
            )
        if spec.level == 2:
            return cls(
                tier_id=spec.tier_id, grid_shape=spec.grid_shape,
                sensory_dim=128, sem_dim=256, vocab_size=vocab_size,
                n_walkers=96, n_ticks=12, seed=seed,
            )
        if spec.level == 3:
            return cls(
                tier_id=spec.tier_id, grid_shape=spec.grid_shape,
                sensory_dim=256, sem_dim=384, vocab_size=vocab_size,
                n_walkers=256, n_ticks=10, seed=seed,
            )
        return cls(
            tier_id=spec.tier_id, grid_shape=spec.grid_shape,
            sensory_dim=min(512, spec.sensory_dim), sem_dim=512, vocab_size=vocab_size,
            n_walkers=512, n_ticks=10, seed=seed,
        )


def build_sia21_gpu_brain(cfg: Sia21BuildConfig, device: Any):
    r"""PyTorch GPU/CPU 배치 병렬 `Sia 2.1` 뉴로모픽 두뇌 인스턴스 생성 (`0% Backprop · 0% Softmax · 0% Attention`)."""
    import torch

    class Sia21GPUNeuromorphicBrain:
        def __init__(self, build_cfg: Sia21BuildConfig, dev: Any) -> None:
            self.cfg = build_cfg
            self.device = dev
            gx, gy, gz = build_cfg.grid_shape
            self.N = int(gx * gy * gz)
            self.S = int(build_cfg.sensory_dim)
            self.D_sem = int(build_cfg.sem_dim)
            self.V = int(build_cfg.vocab_size)
            self.exposure_cap = float(build_cfg.exposure_cap)
            self.base_thr = 1.22
            self.cond_min = 0.10
            self.cond_max = 2.80

            g = torch.Generator(device="cpu").manual_seed(build_cfg.seed)

            # 1) 3D 토러스 6방향 이웃 테이블 + 포유류 2×2×2 Dale 법칙(75% 흥분 / 25% 억제)
            nbr = np.zeros((self.N, 6), dtype=np.int64)
            inh = np.zeros((self.N,), dtype=bool)
            for x in range(gx):
                for y in range(gy):
                    for z in range(gz):
                        idx = (x * gy + y) * gz + z
                        inh[idx] = (y % 2 == 1) and (z % 2 == 1)
                        for di, (dx, dy, dz) in enumerate(_OFFSETS_3D):
                            nx, ny, nz = (x + dx) % gx, (y + dy) % gy, (z + dz) % gz
                            nbr[idx, di] = (nx * gy + ny) * gz + nz
            self.neighbors = torch.tensor(nbr, dtype=torch.long, device=dev)         # (N, 6)
            self.inh_mask = torch.tensor(inh, dtype=torch.bool, device=dev)          # (N,)
            self.exc_mask = ~self.inh_mask
            self.nbr_exc_mask = self.exc_mask[self.neighbors]                        # (N, 6)
            self.nbr_inh_mask = self.inh_mask[self.neighbors]                        # (N, 6)
            self.opp = torch.tensor(_OPP_DIR, dtype=torch.long, device=dev)
            self.tr = torch.tensor(_TURN_RIGHT, dtype=torch.long, device=dev)
            self.tl = torch.tensor(_TURN_LEFT, dtype=torch.long, device=dev)

            # 2) 느린 공유 멤리스터 전도도 지형 (N, 6) & 기저 스핀
            self.conductance = torch.clamp(
                1.0 + 0.14 * torch.randn((self.N, 6), generator=g), self.cond_min, self.cond_max
            ).to(dev)
            self.init_conductance = self.conductance.clone()
            self.base_spin = (torch.randint(0, 2, (self.N,), generator=g) * 2 - 1).to(torch.int8).to(dev)

            # 3) 감각 피질: 고정 Kanerva SDM 희소 기저 + 0-BP 3인자 헤비안 어휘 시냅스 (V, S)
            raw_lex = torch.randn((self.V, self.S), generator=g)
            raw_lex[0].zero_()
            raw_lex = raw_lex / (raw_lex.norm(dim=-1, keepdim=True) + 1e-6)
            self.lex_anchor = raw_lex.to(dev)          # 영구 불변 감각 앵커 (파괴적 망각 방지!)
            self.lex_hebb = raw_lex.clone().to(dev)    # 0-BP 헤비안 가소성 어휘 피질!

            # 4) 꿀벌 버섯체 고정 희소 감각 확장 투영 (S → N, 학습 파라미터 0!)
            ws = torch.randn((self.S, self.N), generator=g) * (torch.rand((self.S, self.N), generator=g) < 0.50).float()
            ws = ws / (ws.norm(dim=0, keepdim=True) + 1e-6)
            self.W_sensory = ws.to(dev)
            self.sensory_bias = (torch.rand((self.N,), generator=g) * 0.36 - 0.18).to(dev)

            # 5) 0-BP 피질-운동 연상 시냅스 (2N → D_sem) & 교차 판정 운동 시냅스 (2N,)
            #    초기값: 고정 직교 해시 투영 시드 + 3인자 도파민/Oja 국소 갱신만 적용!
            w_sem = torch.randn((2 * self.N, self.D_sem), generator=g) / math.sqrt(float(2 * self.N))
            self.W_sem = w_sem.to(dev)
            self.w_judge = torch.zeros((2 * self.N,), dtype=torch.float32, device=dev)

            # 통계
            self.total_sculpt_steps: int = 0
            self.total_hebb_updates: int = 0

        def count_plastic_synapses(self) -> Dict[str, int]:
            mem = int(self.conductance.numel())
            lex = int(self.lex_hebb.numel())
            sem = int(self.W_sem.numel())
            jdg = int(self.w_judge.numel())
            return {
                "neurons": self.N,
                "memristor_synapses": mem,
                "hebbian_lex_synapses": lex,
                "cortical_readout_synapses": sem + jdg,
                "total_plastic_synapses": mem + lex + sem + jdg,
            }

        @staticmethod
        def _gate_params(ach: float, ne: float, sht: float) -> Dict[str, float]:
            return {
                "thr_bias": 0.60 * (ach - 0.50) - 0.55 * (ne - 0.25) + 0.40 * (sht - 0.20),
                "and_gain": max(0.0, min(1.3, 0.15 + 0.95 * ach - 0.35 * ne)),
                "and_pen": max(0.0, min(0.75, 0.85 * max(0.0, ach - 0.45) - 0.30 * ne)),
                "xor_gain": max(0.0, min(0.95, 0.95 * max(0.0, ne - 0.30) - 0.40 * max(0.0, ach - 0.50))),
                "explore": max(0.02, min(0.72, 0.06 + 0.58 * ne - 0.22 * ach)),
                "beta": max(0.4, min(5.0, 2.4 + 2.2 * ach - 1.6 * ne)),
                "decay": max(0.001, min(0.05, 0.0015 + 0.045 * max(0.0, sht - 0.25))),
            }

        @torch.no_grad()
        def encode_text_sensory(
            self,
            ids: torch.Tensor,
            roles: torch.Tensor,
            valid: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            r"""토큰 열 `(B, T)` → 감각 피질 벡터 `u ∈ ℝ^{B×S}` + 부정/예외 감지 기반 자동 무선 `NE` 수준 `(B,)`.
            국소 부정어(`role==1`)는 인접 3토큰 창을 생체 억제 개재뉴런으로 위상 반전(`-1`)한다.
            """
            v_tok = self.lex_hebb[ids]  # (B, T, S)
            vm = valid.float().unsqueeze(-1)
            # 국소 부정 억제 개재뉴런 창 (role == 1 자신 + 좌우 1토큰 극성 반전!)
            is_neg = (roles == 1).float() * valid.float()
            neg_win = is_neg.clone()
            if ids.shape[1] > 1:
                neg_win[:, :-1] = torch.clamp(neg_win[:, :-1] + is_neg[:, 1:], max=1.0)
                neg_win[:, 1:] = torch.clamp(neg_win[:, 1:] + is_neg[:, :-1], max=1.0)
            pol = (1.0 - 1.85 * neg_win).unsqueeze(-1)  # 부정 창은 -0.85 반전!

            # 2-그램 순차 결합(인접 토큰 순환 곱으로 어순 정보 보존, 0% Attention!)
            v_pol = v_tok * pol * vm
            if ids.shape[1] > 1:
                v_prev = torch.roll(v_pol, shifts=1, dims=1)
                v_prev[:, 0, :] = 0.0
                v_bind = torch.roll(v_prev, shifts=1, dims=-1) * v_pol
                v_comb = v_pol + 0.35 * v_bind
            else:
                v_comb = v_pol

            # 중요 역할(부정/예외/숫자/규칙) 가중치 (0% Softmax!)
            role_w = torch.ones_like(valid.float())
            role_w = torch.where((roles == 1) | (roles == 2) | (roles == 3) | (roles == 4), role_w * 1.45, role_w)
            u = (v_comb * (role_w * valid.float()).unsqueeze(-1)).sum(dim=1)
            u = u / (u.norm(dim=-1, keepdim=True) + 1e-6)

            # 부정/예외 비율에 따라 무선 노르에피네프린(NE) 자동 변조
            has_neg_exc = (((roles == 1) | (roles == 2)).float() * valid.float()).sum(dim=1)
            auto_ne = torch.clamp(0.25 + 0.20 * torch.clamp(has_neg_exc, max=3.0), 0.15, 0.85)
            return u, auto_ne

        @torch.no_grad()
        def run_cycle_batch(
            self,
            u_vecs: Optional[torch.Tensor],
            *,
            n_ticks: Optional[int] = None,
            n_walkers: Optional[int] = None,
            ach: float = 0.50,
            ne: float = 0.25,
            sht: float = 0.20,
            autonomous: bool = False,
            return_elig: bool = False,
            batch_size: int = 1,
        ) -> Dict[str, Any]:
            r"""배치 `B`개의 입력을 단일 공유 3D 멤리스터 기판 위에서 완전 벡터화 병렬 실행 (`0% Softmax · 0% Backprop`)."""
            gp = self._gate_params(ach, ne, sht)
            ticks = int(self.cfg.n_ticks if n_ticks is None else n_ticks)
            W = int(self.cfg.n_walkers if n_walkers is None else n_walkers)
            B = int(u_vecs.shape[0]) if u_vecs is not None else int(batch_size)
            N = self.N
            dev = self.device

            state = torch.zeros((B, N), dtype=torch.int8, device=dev)
            node_thr = torch.full((B, N), self.base_thr, dtype=torch.float32, device=dev)
            node_spin = self.base_spin.unsqueeze(0).expand(B, N).clone()
            act_cnt = torch.zeros((B, N), dtype=torch.float32, device=dev)
            walk_cnt = torch.zeros((B, N, 6), dtype=torch.float32, device=dev)
            coact_cnt = torch.zeros((B, N, 6), dtype=torch.float32, device=dev) if return_elig else None

            ext_drive: Optional[torch.Tensor] = None
            b_idx = torch.arange(B, device=dev)

            if autonomous:
                k_init = max(8, int(N * 0.10))
                rand_s = torch.rand((B, N), device=dev)
                seeds = rand_s.topk(k_init, dim=-1).indices  # (B, k_init)
                state.scatter_(1, seeds, torch.ones_like(seeds, dtype=torch.int8))
            elif u_vecs is not None:
                # 꿀벌 버섯체 k-WTA 희소 감각 확장 (0 params!)
                proj = torch.matmul(u_vecs.to(dev), self.W_sensory) + self.sensory_bias.unsqueeze(0)  # (B, N)
                k = max(8, min(N // 2, int(round(N * self.cfg.kwta_ratio))))
                vals, seeds = torch.topk(proj, k=k, dim=-1)  # (B, k)
                v_min = vals.min(dim=-1, keepdim=True).values
                v_span = vals.max(dim=-1, keepdim=True).values - v_min + 1e-6
                drive_vals = 2.4 * (0.65 + 0.35 * (vals - v_min) / v_span)
                ext_drive = torch.zeros((B, N), dtype=torch.float32, device=dev)
                ext_drive.scatter_(1, seeds, drive_vals)
            else:
                seeds = torch.randint(0, N, (B, max(8, N // 16)), device=dev)

            # 랭턴 개미 신호 패킷 발사 (B, W)
            pick = torch.randint(0, seeds.shape[1], (B, W), device=dev)
            w_pos = torch.gather(seeds, 1, pick)
            w_dir = torch.randint(0, 6, (B, W), device=dev)
            bw_flat_b = b_idx.unsqueeze(1).expand(B, W)

            # 이웃 수신 전도도 (N, 6) 사전 캐시
            inc_g = self.conductance[self.neighbors, self.opp.unsqueeze(0)]  # (N, 6)
            log_g = torch.log(self.conductance + 0.05)                       # (N, 6)

            ratios: List[float] = []
            sigmas: List[float] = []
            prev_cnt = float((state == 1).float().sum(dim=-1).mean().item())
            ones_bw = torch.ones((B, W), dtype=torch.float32, device=dev)
            ping_val = torch.full((B, W), 0.45, dtype=torch.float32, device=dev)

            for t in range(ticks):
                # ── 규칙 3: 랭턴 개미 독립 신호 보행자 (Softmax 0% 거듭제곱 확률 탐색!) ──
                spins = torch.gather(node_spin, 1, w_pos)  # (B, W)
                pref = torch.where(spins > 0, self.tr[w_dir], self.tl[w_dir])
                opp = self.opp[w_dir]
                scores = gp["beta"] * log_g[w_pos]  # (B, W, 6)
                scores.scatter_add_(2, pref.unsqueeze(-1), torch.full((B, W, 1), 1.15, device=dev))
                scores.scatter_add_(2, w_dir.unsqueeze(-1), torch.full((B, W, 1), 0.25, device=dev))
                scores.scatter_add_(2, opp.unsqueeze(-1), torch.full((B, W, 1), -0.85, device=dev))
                chosen = scores.argmax(dim=-1)  # (B, W)

                if gp["explore"] > 0.01:
                    exp_m = torch.rand((B, W), device=dev) < gp["explore"]
                    if exp_m.any():
                        # 0% Softmax: 거듭제곱 양수 정규화 확률 (ReLU(s - s_min) + 0.1)^2 / sum
                        sub = scores[exp_m]
                        pos_s = (sub - sub.min(dim=-1, keepdim=True).values + 0.10).pow(2)
                        probs = pos_s / (pos_s.sum(dim=-1, keepdim=True) + 1e-8)
                        chosen[exp_m] = torch.multinomial(probs, 1).squeeze(-1)

                # 지나간 교차점 스핀 반전 (유일한 스핀 토글)
                spin_flip = torch.ones((B, N), dtype=torch.int8, device=dev)
                spin_flip.scatter_(1, w_pos, torch.full((B, W), -1, dtype=torch.int8, device=dev))
                node_spin = node_spin * spin_flip

                # 채널 B 장노출 기록 (실시간 행동 규칙에 0% 간섭!)
                flat_edge = w_pos * 6 + chosen  # (B, W) in [0, 6N)
                walk_cnt.view(B, 6 * N).scatter_add_(1, flat_edge, ones_bw)
                walk_cnt.clamp_(max=self.exposure_cap)

                w_pos = self.neighbors[w_pos, chosen]
                w_dir = chosen
                ping = torch.zeros((B, N), dtype=torch.float32, device=dev)
                ping.scatter_add_(1, w_pos, ping_val)
                ping.clamp_(max=1.35)

                # ── 규칙 1: 화학물질 가변 논리 게이트 뉴런 (75% E / 25% I Dale 타일) ──
                prev_fire = (state == 1)  # (B, N)
                nbr_fire = prev_fire[:, self.neighbors]  # (B, N, 6)
                nbr_exc = (nbr_fire & self.nbr_exc_mask.unsqueeze(0)).float()
                nbr_inh = (nbr_fire & self.nbr_inh_mask.unsqueeze(0)).float()
                exc_sum = (nbr_exc * inc_g.unsqueeze(0)).sum(dim=-1)
                inh_sum = (nbr_inh * inc_g.unsqueeze(0)).sum(dim=-1)
                exc_cnt = nbr_exc.sum(dim=-1)

                drive = (
                    exc_sum
                    - 1.65 * inh_sum
                    + gp["and_gain"] * (exc_cnt >= 2.0).float()
                    - gp["and_pen"] * (exc_cnt == 1.0).float()
                    + gp["xor_gain"] * ((exc_cnt == 1.0) | ((exc_cnt >= 1.0) & (inh_sum > 0.05))).float()
                    + ping
                )
                if (not autonomous) and (ext_drive is not None) and (t < self.cfg.inject_ticks):
                    drive = drive + ext_drive

                eff_thr = torch.clamp(node_thr + gp["thr_bias"], 0.30, 3.80)
                nxt = torch.zeros_like(state)
                nxt[prev_fire] = -1
                ignite = (state == 0) & (drive >= eff_thr)
                nxt[ignite] = 1

                # 채널 A 장노출 + 인과적 STDP 흔적 기록 (실시간 규칙 무간섭!)
                act_cnt = torch.clamp(act_cnt + ignite.float(), max=self.exposure_cap)
                if coact_cnt is not None:
                    post_nbr = ignite[:, self.neighbors].float()
                    coact_cnt = torch.clamp(coact_cnt + prev_fire.float().unsqueeze(-1) * post_nbr, max=self.exposure_cap)
                state = nxt

                # ── 규칙 2: 외부 입력 무관 콘웨이 자발 항상성 CA ──
                alive_n = (state[:, self.neighbors] == 1).sum(dim=-1)
                node_thr = torch.clamp(
                    node_thr
                    + 0.18 * (alive_n >= 3).float()
                    - 0.065 * ((alive_n == 0) & (state == 0)).float()
                    + 0.035 * ((alive_n >= 1) & (alive_n <= 2)).float() * (self.base_thr - node_thr),
                    0.55, 3.20,
                )
                if autonomous:
                    starved = (state == 0) & (node_thr <= 0.59)
                    spont = starved & (torch.rand((B, N), device=dev) < 0.09)
                    if spont.any():
                        state[spont] = 1
                        node_thr[spont] = self.base_thr

                cur_cnt = float((state == 1).float().sum(dim=-1).mean().item())
                ratios.append(cur_cnt / float(N))
                if prev_cnt > 1e-6:
                    sigmas.append(cur_cnt / prev_cnt)
                prev_cnt = cur_cnt

            # 2채널 장노출 지문 + 망막 측면 억제(Center-Surround) 대비 정규화
            ca = act_cnt / self.exposure_cap
            cb = torch.clamp(walk_cnt.sum(dim=-1) / (2.0 * self.exposure_cap), max=1.0)
            ca = torch.clamp(ca - (ca.mean(dim=-1, keepdim=True) + 0.45 * ca.std(dim=-1, keepdim=True)), min=0.0)
            cb = torch.clamp(cb - (cb.mean(dim=-1, keepdim=True) + 0.45 * cb.std(dim=-1, keepdim=True)), min=0.0)
            fp = torch.cat([ca, cb], dim=-1)  # (B, 2N)
            fp_unit = fp / (fp.norm(dim=-1, keepdim=True) + 1e-6)

            tail_s = min(20, len(ratios) // 3)
            out: Dict[str, Any] = {
                "fp": fp,
                "fp_unit": fp_unit,
                "mean_active_ratio": float(np.mean(ratios[tail_s:])) if ratios else 0.0,
                "branching_sigma": float(np.mean(sigmas[tail_s:])) if sigmas else 1.0,
                "extinction_ticks": int(sum(1 for r in ratios if r <= 0.0)),
                "explosion_ticks": int(sum(1 for r in ratios if r > 0.45)),
                "ch_a_active_frac": float((ca > 0.0).float().mean().item()),
                "ch_b_visited_frac": float((cb > 0.0).float().mean().item()),
                "decay_rate": gp["decay"],
            }
            if return_elig:
                elig_w = walk_cnt / self.exposure_cap
                elig_s = (coact_cnt / self.exposure_cap) if coact_cnt is not None else torch.zeros_like(elig_w)
                out["elig"] = 0.60 * elig_w + 0.40 * elig_s  # (B, N, 6)
            return out

        @torch.no_grad()
        def sculpt_terrain_batch(self, elig: torch.Tensor, da_vec: torch.Tensor, *, lr: float = 0.035, decay_rate: float = 0.0015) -> None:
            r"""사후 흙바닥 지형 침식 (`0% Backprop` 배치 평균 3인자 도파민 가소성)."""
            # elig: (B, N, 6), da_vec: (B,) ∈ [-1, +1]
            signed_elig = (elig * da_vec.view(-1, 1, 1)).mean(dim=0)  # (N, 6)
            pos_part = torch.clamp(signed_elig, min=0.0)
            neg_part = torch.clamp(-signed_elig, min=0.0)
            headroom = torch.clamp((self.cond_max - self.conductance) / (self.cond_max - self.cond_min), 0.05, 1.0)
            floorroom = torch.clamp((self.conductance - self.cond_min) / (self.cond_max - self.cond_min), 0.05, 1.0)
            delta = lr * (pos_part * headroom - neg_part * floorroom)
            self.conductance = torch.clamp(self.conductance + delta, self.cond_min, self.cond_max)
            if decay_rate > 0.0:
                unused = (elig.mean(dim=0) < 0.02).float()
                self.conductance = torch.clamp(
                    self.conductance + (decay_rate * unused) * (1.0 - self.conductance),
                    self.cond_min, self.cond_max,
                )
            self.total_sculpt_steps += 1

        @torch.no_grad()
        def encode_semantic_batch(self, ids: torch.Tensor, roles: torch.Tensor, valid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            r"""텍스트 배치 → 감각 벡터 `u` → 3D 멤리스터 격자 `φ_unit` → 피질 연상 의미 벡터 `z_unit` (`0% Backprop`)."""
            u, auto_ne = self.encode_text_sensory(ids, roles, valid)
            ne_m = float(auto_ne.mean().item())
            cyc = self.run_cycle_batch(u, ne=ne_m, ach=0.55)
            z = torch.matmul(cyc["fp_unit"], self.W_sem)  # (B, D_sem)
            z_unit = z / (z.norm(dim=-1, keepdim=True) + 1e-6)
            return z_unit, cyc["fp_unit"], u

        @torch.no_grad()
        def pair_sensory_drive(self, u_q: torch.Tensor, u_c: torch.Tensor) -> torch.Tensor:
            r"""질문-선지 일치(AND 곱) + 대조(XOR 차) 감각 구동력 생성 (0% Attention · 0% Softmax)."""
            coinc = u_q * u_c * math.sqrt(float(self.S))
            diff = 0.35 * (u_q + u_c) - 0.25 * torch.abs(u_q - u_c)
            u_pair = coinc + diff
            return u_pair / (u_pair.norm(dim=-1, keepdim=True) + 1e-6)

        @torch.no_grad()
        def score_cross_batch(self, u_q: torch.Tensor, u_c: torch.Tensor, *, ne: float = 0.30, return_elig: bool = False) -> Tuple[torch.Tensor, Dict[str, Any]]:
            r"""`(질문, 선지)` 쌍을 3D 멤리스터 격자에 직접 주입 → 3대 규칙 틱 → 운동 판정 전위 산출 (`0% Backprop`)."""
            u_pair = self.pair_sensory_drive(u_q, u_c)
            cyc = self.run_cycle_batch(u_pair, ach=0.65, ne=ne, return_elig=return_elig)
            pot = torch.matmul(cyc["fp_unit"], self.w_judge)  # (B,)
            return pot, cyc

        @torch.no_grad()
        def learn_hebbian_lexicon_step(
            self,
            q_ids: torch.Tensor,
            q_valid: torch.Tensor,
            target_u: torch.Tensor,
            da_sign: float,
            *,
            lr_lex: float = 0.04,
            anchor_pull: float = 0.02,
        ) -> None:
            r"""0-BP 국소 3인자 헤비안 어휘 피질 학습: `Δlex[tok] = η · DA · target_u + anchor_pull · (anchor - lex)`."""
            B, T = q_ids.shape
            flat_ids = q_ids.reshape(-1)
            flat_v = q_valid.reshape(-1) > 0.5
            valid_pos = flat_v & (flat_ids >= 16)
            if not valid_pos.any():
                return
            sel_ids = flat_ids[valid_pos]
            tgt_exp = target_u.unsqueeze(1).expand(B, T, self.S).reshape(-1, self.S)[valid_pos]
            # 고유 토큰별 평균 타깃 산출 후 국소 갱신 + 앵커 복원(망각 방지) + L2 단위 정규화
            uniq_ids, inv = torch.unique(sel_ids, return_inverse=True)
            acc = torch.zeros((uniq_ids.shape[0], self.S), device=self.device)
            cnt = torch.zeros((uniq_ids.shape[0], 1), device=self.device)
            acc.index_add_(0, inv, tgt_exp)
            cnt.index_add_(0, inv, torch.ones((sel_ids.shape[0], 1), device=self.device))
            mean_tgt = acc / torch.clamp(cnt, min=1.0)

            cur = self.lex_hebb[uniq_ids]
            anc = self.lex_anchor[uniq_ids]
            upd = cur + (lr_lex * float(da_sign)) * mean_tgt + anchor_pull * (anc - cur)
            upd = upd / (upd.norm(dim=-1, keepdim=True) + 1e-6)
            self.lex_hebb[uniq_ids] = upd
            self.total_hebb_updates += 1

        @torch.no_grad()
        def learn_0bp_contrastive_batch(
            self,
            q_pack: Tuple[torch.Tensor, ...],
            pos_pack: Tuple[torch.Tensor, ...],
            neg_pack: Tuple[torch.Tensor, ...],
            *,
            lr_lex: float = 0.035,
            lr_sem: float = 0.045,
            lr_judge: float = 0.14,
            lr_terrain: float = 0.035,
        ) -> Dict[str, float]:
            r"""`0% Backprop` 3인자 도파민 통합 학습 1스텝 (`감각 어휘 + 3D 멤리스터 지형 + 피질 연상 + 운동 판정` 동시 가소성!)."""
            # 1) 감각 → 3D 격자 → 연상 의미 벡터 추출 (전량 @torch.no_grad()!)
            zq, fp_q, u_q = self.encode_semantic_batch(q_pack[0], q_pack[1], q_pack[3])
            zp, fp_p, u_p = self.encode_semantic_batch(pos_pack[0], pos_pack[1], pos_pack[3])
            zn, fp_n, u_n = self.encode_semantic_batch(neg_pack[0], neg_pack[1], neg_pack[3])

            # 2) 감각 어휘 피질 0-BP 3인자 헤비안 갱신 (질문↔정답 당김 +1, 질문↔오답 밀어냄 -0.6)
            self.learn_hebbian_lexicon_step(q_pack[0], q_pack[3], u_p, +1.0, lr_lex=lr_lex)
            self.learn_hebbian_lexicon_step(pos_pack[0], pos_pack[3], u_q, +1.0, lr_lex=lr_lex)
            self.learn_hebbian_lexicon_step(q_pack[0], q_pack[3], u_n, -0.55, lr_lex=lr_lex)

            # 3) 피질 연상 시냅스 W_sem 0-BP 3인자 Oja/헤비안 갱신 (오차/마진 부족 쌍만 도파민 발동!)
            cos_pos = (zq * zp).sum(dim=-1)
            cos_neg = (zq * zn).sum(dim=-1)
            bi_margin = cos_pos - cos_neg
            need_bi = (bi_margin < 0.35).float().unsqueeze(-1)  # 도파민 게이트!
            if need_bi.sum().item() > 0:
                B_f = float(max(1.0, need_bi.sum().item()))
                # ΔW_sem = η * [ φ_q ⊗ (zp - zn) + φ_p ⊗ zq - 0.65 * φ_n ⊗ zq ] - Oja 감쇠
                dW = (
                    torch.matmul((fp_q * need_bi).T, (zp - 0.85 * zn))
                    + torch.matmul((fp_p * need_bi).T, zq)
                    - 0.65 * torch.matmul((fp_n * need_bi).T, zq)
                ) / B_f
                self.W_sem = self.W_sem + lr_sem * dW
                # Oja 열 단위 항상성 정규화 (발산 원천 방지!)
                col_n = self.W_sem.norm(dim=0, keepdim=True)
                self.W_sem = torch.where(col_n > 2.5, self.W_sem * (2.5 / (col_n + 1e-8)), self.W_sem)

            # 4) 교차 회로 3D 멤리스터 판정 (pos vs neg) + 사후 흙바닥 지형 침식!
            sc_pos, cyc_pos = self.score_cross_batch(u_q, u_p, ne=0.25, return_elig=True)
            sc_neg, cyc_neg = self.score_cross_batch(u_q, u_n, ne=0.35, return_elig=True)
            cr_ok = (sc_pos > sc_neg)
            need_cr = ((sc_pos - sc_neg) < 0.35).float()
            da_pos = torch.where(need_cr > 0.5, torch.ones_like(sc_pos), torch.full_like(sc_pos, 0.25))
            da_neg = torch.where(need_cr > 0.5, -torch.ones_like(sc_neg), torch.full_like(sc_neg, -0.20))

            # 사후 흙바닥 멤리스터 지형 침식 (도파민 +1 계곡 파기 / -1 오답 길 가지치기)
            self.sculpt_terrain_batch(cyc_pos["elig"], da_pos, lr=lr_terrain, decay_rate=0.001)
            self.sculpt_terrain_batch(cyc_neg["elig"], da_neg, lr=lr_terrain * 0.8, decay_rate=0.001)

            # 국소 3인자 운동 판정 시냅스 w_judge 갱신 (0% Backprop!)
            if need_cr.sum().item() > 0:
                cnt_c = float(max(1.0, need_cr.sum().item()))
                dw_j = ((cyc_pos["fp_unit"] - 0.90 * cyc_neg["fp_unit"]) * need_cr.unsqueeze(-1)).sum(dim=0) / cnt_c
                self.w_judge = self.w_judge + lr_judge * dw_j
                jn = float(self.w_judge.norm().item())
                if jn > 8.0:
                    self.w_judge = self.w_judge * (8.0 / jn)

            return {
                "bi_pair_acc": float((cos_pos > cos_neg).float().mean().item()),
                "cross_pair_acc": float(cr_ok.float().mean().item()),
                "mean_active_pct": round(0.5 * (cyc_pos["mean_active_ratio"] + cyc_neg["mean_active_ratio"]) * 100.0, 2),
                "branching_sigma": round(0.5 * (cyc_pos["branching_sigma"] + cyc_neg["branching_sigma"]), 4),
            }

        @torch.no_grad()
        def sleep_consolidate(self, steps: int = 3) -> None:
            r"""세로토닌(`5-HT=0.95`) 수면 정리: 안 쓰는 약한 잡음 흔적만 평탄화하고 강한 기억 고속도로 보존."""
            dummy_elig = torch.zeros((1, self.N, 6), device=self.device)
            zero_da = torch.zeros((1,), device=self.device)
            for _ in range(steps):
                self.sculpt_terrain_batch(dummy_elig, zero_da, lr=0.0, decay_rate=0.03)

        @torch.no_grad()
        def run_neuromorphic_xray(
            self,
            probe_packs: List[Tuple[torch.Tensor, ...]],
            nli_anc_pairs: List[Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]],
        ) -> Dict[str, Any]:
            r"""시아 2.1 전구간 뉴로모픽 X-Ray 정밀 진단:
            1) 자발 임계성(외부 입력 0, 120틱) 2) 무선 ACh×NE 위상 전환(배선 변경 0%)
            3) 0-BP 10-클래스 연속 학습 망각 테스트 4) 멤리스터 지형 침식 & 지문 다양성 & 부정 감도
            """
            # 1) 자발 임계성 (외부 입력 0, 120틱)
            auto = self.run_cycle_batch(None, n_ticks=120, autonomous=True, batch_size=2)

            # 2) 무선 화학물질 위상 전환 (배선 변경 0.000000!)
            cond_before = self.conductance.clone()
            probe_u = torch.randn((4, self.S), device=self.device)
            probe_u = probe_u / (probe_u.norm(dim=-1, keepdim=True) + 1e-6)
            m_focus = self.run_cycle_batch(probe_u, n_ticks=16, ach=0.92, ne=0.08, sht=0.25)
            m_bal = self.run_cycle_batch(probe_u, n_ticks=16, ach=0.50, ne=0.25, sht=0.20)
            m_exp = self.run_cycle_batch(probe_u, n_ticks=16, ach=0.12, ne=0.92, sht=0.10)
            wire_delta = float((self.conductance - cond_before).abs().max().item())

            # 3) 0-BP 10-클래스 순차 연속 학습 (리플레이 0% — 별도 헤드에서 현재 학습된 지형 위 가소성 확인!)
            g_c = torch.Generator(device="cpu").manual_seed(self.cfg.seed + 999)
            protos = torch.randn((10, self.S), generator=g_c).to(self.device)
            protos = protos / (protos.norm(dim=-1, keepdim=True) + 1e-6)
            w_cl = torch.zeros((10, 2 * self.N), device=self.device)
            # Group A (0..4) 학습
            for _ in range(18):
                cyc_a = self.run_cycle_batch(protos[:5], n_ticks=10)
                fp_a = cyc_a["fp_unit"]
                preds = (fp_a @ w_cl.T).argmax(dim=-1)
                for c_i in range(5):
                    if int(preds[c_i].item()) != c_i:
                        w_cl[c_i] += 0.25 * fp_a[c_i]
                        w_cl[int(preds[c_i].item())] -= 0.18 * fp_a[c_i]
            # Group B (5..9) 학습 (Group A 리플레이 0%!)
            for _ in range(18):
                cyc_b = self.run_cycle_batch(protos[5:], n_ticks=10)
                fp_b = cyc_b["fp_unit"]
                preds = (fp_b @ w_cl.T).argmax(dim=-1)
                for j in range(5):
                    c_i = 5 + j
                    if int(preds[j].item()) != c_i:
                        w_cl[c_i] += 0.25 * fp_b[j]
                        if (fp_b[j] @ w_cl[int(preds[j].item())]).item() > 0.0:
                            w_cl[int(preds[j].item())] -= 0.15 * fp_b[j]
            # 최종 A 보존 & B 습득 평가
            fp_all = self.run_cycle_batch(protos, n_ticks=10)["fp_unit"]
            pred_all = (fp_all @ w_cl.T).argmax(dim=-1)
            cl_a_ret = float((pred_all[:5] == torch.arange(5, device=self.device)).float().mean().item())
            cl_b_lrn = float((pred_all[5:] == torch.arange(5, 10, device=self.device)).float().mean().item())

            # 4) 실전 언어 지문 다양성 & 멤리스터 지형 침식량 & 부정 5쌍 감도
            fps_real = []
            for pk in probe_packs:
                _, fp_u, _ = self.encode_semantic_batch(pk[0], pk[1], pk[3])
                fps_real.append(fp_u[0])
            fp_mat = torch.stack(fps_real, dim=0)
            sim_m = torch.matmul(fp_mat, fp_mat.T)
            off_diag = sim_m[~torch.eye(len(fps_real), dtype=torch.bool, device=self.device)]
            fp_off_cos = float(off_diag.mean().item()) if off_diag.numel() > 0 else 0.0

            bi_wins = cr_wins = 0
            bi_gaps, cr_gaps = [], []
            for qp, pp, npk in nli_anc_pairs:
                zq, _, uq = self.encode_semantic_batch(qp[0], qp[1], qp[3])
                zp, _, up = self.encode_semantic_batch(pp[0], pp[1], pp[3])
                zn, _, un = self.encode_semantic_batch(npk[0], npk[1], npk[3])
                bg = float(((zq * zp).sum() - (zq * zn).sum()).item())
                bi_gaps.append(round(bg, 4))
                if bg > 0: bi_wins += 1
                sp, _ = self.score_cross_batch(uq, up)
                sn, _ = self.score_cross_batch(uq, un)
                cg = float((sp - sn).mean().item())
                cr_gaps.append(round(cg, 4))
                if cg > 0: cr_wins += 1

            terrain_diff = (self.conductance - self.init_conductance).abs()
            return {
                "autonomous_criticality_120t": {
                    "extinctions": auto["extinction_ticks"],
                    "explosions_gt45pct": auto["explosion_ticks"],
                    "mean_active_pct": round(auto["mean_active_ratio"] * 100.0, 2),
                    "branching_sigma": round(auto["branching_sigma"], 4),
                },
                "wireless_mode_switch_0wire": {
                    "wire_change_max": wire_delta,
                    "focus_STRICT_AND_pct": round(m_focus["mean_active_ratio"] * 100.0, 2),
                    "balanced_pct": round(m_bal["mean_active_ratio"] * 100.0, 2),
                    "explore_XOR_NOVELTY_pct": round(m_exp["mean_active_ratio"] * 100.0, 2),
                    "dynamic_contrast_ratio": round(
                        m_exp["mean_active_ratio"] / max(m_focus["mean_active_ratio"], 1e-4), 2
                    ),
                },
                "continual_10class_0bp_0replay": {
                    "group_A_retained": round(cl_a_ret, 4),
                    "group_B_learned": round(cl_b_lrn, 4),
                    "overall_10class": round(0.5 * (cl_a_ret + cl_b_lrn), 4),
                },
                "terrain_and_fingerprint": {
                    "conductance_mean": round(float(self.conductance.mean().item()), 4),
                    "conductance_std": round(float(self.conductance.std().item()), 4),
                    "terrain_sculpted_mean_delta": round(float(terrain_diff.mean().item()), 5),
                    "terrain_sculpted_edge_pct": round(float((terrain_diff > 0.01).float().mean().item()) * 100.0, 2),
                    "real_passage_fp_offdiag_cos": round(fp_off_cos, 4),
                    "total_sculpt_steps": self.total_sculpt_steps,
                    "total_hebb_updates": self.total_hebb_updates,
                },
                "negation_anc_5pairs": {
                    "bi_wins": f"{bi_wins}/5",
                    "bi_mean_gap": round(float(np.mean(bi_gaps)), 4),
                    "cross_wins": f"{cr_wins}/5",
                    "cross_mean_gap": round(float(np.mean(cr_gaps)), 4),
                },
            }

        def save_npz(self, path: Path) -> Path:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                path,
                tier_id=np.array([self.cfg.tier_id]),
                grid_shape=np.array(self.cfg.grid_shape, dtype=np.int32),
                conductance=self.conductance.cpu().numpy().astype(np.float16),
                lex_hebb=self.lex_hebb.cpu().numpy().astype(np.float16),
                W_sem=self.W_sem.cpu().numpy().astype(np.float16),
                w_judge=self.w_judge.cpu().numpy().astype(np.float32),
            )
            return path

    return Sia21GPUNeuromorphicBrain(cfg, device)
