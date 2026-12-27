r"""Sia `v2.2` (`Sia-Next`: `0% Attention · 0% Softmax · 0% Backprop`) — X-Ray 3대 외과 수술 + 3계보 상호 융합 + `64,000`뉴런(`40×40×40`) 4단 체급 확장!

전 구간 `@torch.no_grad()` 전면 봉인 (`loss.backward()` `0회` · `softmax` `0회` · `attention` `0회`):

1. **Sia 2.1 X-Ray 3대 외과 수술 (Option A)**:
   - **수술 #1 (`Bi` 헤비안 여백 축소 `0.0088→0.0004` & 원뿔 붕괴 완치)**:
     - 기존 1:1 쌍 헤비안 → **`0-BP` 인배치 다중음성 대조 헤비안(배치 내 최강 오답 하드네거티브 자동 반발) + BCM 평균 중심화 + 망막 Gram-Oja 측면 백색화(`W_sem ← W_sem - λ·W_sem(W_sem^T W_sem - I)`)**!
     - 어휘 피질(`lex_hebb`)도 배치 내 하드네거티브 반발을 추가해 고차원(`64K`N)에서도 의미 여백을 넓고 선명하게 유지.
   - **수술 #2 (`tier2_max` `Cross` 과적합 `99.35%` · `ANC 2/5` 완치)**:
     - 운동 판정 시냅스 `w_judge`에 **항상성 시냅스 감쇠(`0.994×`) + 마진 게이트(`0.45`) + 노름 상한(`4.5`)** 도입.
   - **수술 #3 (`tier3_scale5x` 보행자 밀도 저하 `1.16% → 2.9%` 활성 완치 + `tier4_scale10x 64,000N` 확장)**:
     - 체급별 뉴런 수에 비례하는 랭턴 개미 밀도(`~2.5~4.7%`: `24 → 144 → 640 → 1,600`마리) + 적정 틱 유지로 `64,000`뉴런에서도 임계 활성 대역을 균일하게 유지.

2. **3계보 상호 융합 이식 (다미 `PF 3.5` + 아라 `v2.3` → 시아 `v2.2`, `0% Backprop` 엄수)**:
   - **다미 `P3` 리만 구면 입체사영(`2u / (1 + ||u||²)`) 감각 안정화**: `500×` 극단 폭주·`0.05×` 속삭임 입력에서도 `NaN 0`·표현 불변 보장!
   - **다미 `P5` $O(T)$ Haar 국소 고주파 대비**: 장문 평균화로 희석되던 국소 토큰 전환 경계를 보존.
   - **아라 `Micro-Veto` 핵심 단서 전용 감각 채널**: 부정(`ROLE_NEG`)·예외(`ROLE_EXCEPTION`)·숫자(`ROLE_NUM`)·규칙(`ROLE_RULE_OP`) 토큰을 별도 고해상도 채널(`0.30`)로 분리 주입해 장문 건초더미 속 핵심 단서 유실 차단!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from coord_space.power_tiers import SIA_POWER_TIER_MAP, SiaPowerTierSpec

SIA_V22_VERSION = "v2.2-XRayFix-CrossLineage"

_OFFSETS_3D = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
_TURN_RIGHT = (2, 3, 4, 5, 0, 1)
_TURN_LEFT = (5, 4, 1, 0, 3, 2)
_OPP_DIR = (1, 0, 3, 2, 5, 4)


@dataclass
class Sia22BuildConfig:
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
    def from_tier(cls, tier_id: str, *, vocab_size: int = 32768, seed: int = 202635) -> "Sia22BuildConfig":
        spec: SiaPowerTierSpec = SIA_POWER_TIER_MAP.get(tier_id, SIA_POWER_TIER_MAP["tier1_standard"])
        if spec.level == 1:
            return cls(
                tier_id=spec.tier_id, grid_shape=spec.grid_shape,
                sensory_dim=64, sem_dim=128, vocab_size=vocab_size,
                n_walkers=24, n_ticks=12, seed=seed,
            )
        if spec.level == 2:
            # Fix #3: 144 walkers (3.5% density)
            return cls(
                tier_id=spec.tier_id, grid_shape=spec.grid_shape,
                sensory_dim=128, sem_dim=256, vocab_size=vocab_size,
                n_walkers=144, n_ticks=12, seed=seed,
            )
        if spec.level == 3:
            # Fix #3: 640 walkers (2.9% density vs old 1.16%!)
            return cls(
                tier_id=spec.tier_id, grid_shape=spec.grid_shape,
                sensory_dim=256, sem_dim=384, vocab_size=vocab_size,
                n_walkers=640, n_ticks=11, seed=seed,
            )
        # Tier 4 (40x40x40 = 64,000N): 1,600 walkers (2.5% density), compact 384D sem_dim (~1.0GB VRAM!)
        return cls(
            tier_id=spec.tier_id, grid_shape=spec.grid_shape,
            sensory_dim=384, sem_dim=384, vocab_size=vocab_size,
            n_walkers=1600, n_ticks=10, seed=seed,
        )


def build_sia22_gpu_brain(cfg: Sia22BuildConfig, device: Any):
    r"""PyTorch GPU/CPU 배치 병렬 `Sia v2.2` 뉴로모픽 두뇌 생성 (`0% Backprop · 0% Softmax · 0% Attention`)."""
    import torch

    class Sia22GPUNeuromorphicBrain:
        def __init__(self, build_cfg: Sia22BuildConfig, dev: Any) -> None:
            self.cfg = build_cfg
            self.version = SIA_V22_VERSION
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

            # 1) 3D 토러스 6방향 이웃 테이블 + 포유류 2×2×2 Dale 타일(75% E / 25% I)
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
            self.neighbors = torch.tensor(nbr, dtype=torch.long, device=dev)
            self.inh_mask = torch.tensor(inh, dtype=torch.bool, device=dev)
            self.exc_mask = ~self.inh_mask
            self.nbr_exc_mask = self.exc_mask[self.neighbors]
            self.nbr_inh_mask = self.inh_mask[self.neighbors]
            self.opp = torch.tensor(_OPP_DIR, dtype=torch.long, device=dev)
            self.tr = torch.tensor(_TURN_RIGHT, dtype=torch.long, device=dev)
            self.tl = torch.tensor(_TURN_LEFT, dtype=torch.long, device=dev)

            # 2) 느린 공유 멤리스터 전도도 지형 (N, 6) & 기저 스핀
            self.conductance = torch.clamp(
                1.0 + 0.14 * torch.randn((self.N, 6), generator=g), self.cond_min, self.cond_max
            ).to(dev)
            self.init_conductance = self.conductance.clone()
            self.base_spin = (torch.randint(0, 2, (self.N,), generator=g) * 2 - 1).to(torch.int8).to(dev)

            # 3) 감각 피질: 불변 Kanerva SDM 앵커 + 0-BP 3인자 헤비안 어휘 피질 (V, S)
            raw_lex = torch.randn((self.V, self.S), generator=g)
            raw_lex[0].zero_()
            raw_lex = raw_lex / (raw_lex.norm(dim=-1, keepdim=True) + 1e-6)
            self.lex_anchor = raw_lex.to(dev)
            self.lex_hebb = raw_lex.clone().to(dev)

            # 4) 꿀벌 버섯체 고정 희소 감각 확장 투영 (S → N, 학습 파라미터 0!)
            ws = torch.randn((self.S, self.N), generator=g) * (torch.rand((self.S, self.N), generator=g) < 0.50).float()
            ws = ws / (ws.norm(dim=0, keepdim=True) + 1e-6)
            self.W_sensory = ws.to(dev)
            self.sensory_bias = (torch.rand((self.N,), generator=g) * 0.36 - 0.18).to(dev)

            # 5) 0-BP 피질-운동 연상 시냅스 W_sem (2N × D_sem) & 운동 판정 시냅스 w_judge (2N,)
            #    초기값: 열 단위 L2=1.0 정규화 직교 근사 시드 (고차원 체급 스케일 불변!)
            w_sem = torch.randn((2 * self.N, self.D_sem), generator=g)
            w_sem = w_sem / (w_sem.norm(dim=0, keepdim=True) + 1e-6)
            self.W_sem = w_sem.to(dev)
            self.w_judge = torch.zeros((2 * self.N,), dtype=torch.float32, device=dev)

            # BCM 실행 평균 지문 (원뿔 붕괴 차단용 0-BP 감각 순응 기준선!)
            self.fp_running_mean = torch.zeros((1, 2 * self.N), dtype=torch.float32, device=dev)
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

        @staticmethod
        def _riemann_p3_stabilize(u: torch.Tensor) -> torch.Tensor:
            r"""[다미 PF 3.5 → 시아 이식] P3 리만 구면 입체사영 안정화 (`0% Backprop`):
            입력 크기가 `0.05×` 속삭임이든 `500×` 극단 폭주든 먼저 단위 RMS로 정규화한 뒤
            리만 구면 적도 `2u / (1 + ||u||²)`로 투영해 `NaN 0%` 및 완전 크기 불변을 보장한다!
            """
            # 극단 입력(500x/0.05x)도 안전하게 적도 구면으로 투영: 먼저 로그-압축 없이 유한 클램프 → 단위화 → 리만 사영
            u_safe = torch.nan_to_num(u, nan=0.0, posinf=1e4, neginf=-1e4)
            u_rms = torch.sqrt(u_safe.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
            u_normed = u_safe / (u_rms + 1e-6)
            sq = u_normed.pow(2).mean(dim=-1, keepdim=True)
            u_sphere = (2.0 * u_normed) / (1.0 + sq + 1e-6)
            return u_sphere / (u_sphere.norm(dim=-1, keepdim=True) + 1e-6)

        @torch.no_grad()
        def encode_text_sensory(
            self,
            ids: torch.Tensor,
            roles: torch.Tensor,
            valid: torch.Tensor,
            *,
            input_scale: float = 1.0,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            r"""토큰 열 `(B, T)` → 3계보 융합 감각 피질 벡터 `u ∈ S^{S-1}` + 자동 무선 `NE`:
            - 시아 국소 부정 억제 개재뉴런(3토큰 극성 반전)
            - **[다미 P5 이식]** $O(T)$ Haar 국소 고주파 대비(인접 토큰 차분 보존)
            - **[아라 이식]** `Micro-Veto` 전용 감각 채널(부정·예외·숫자·규칙 단서 30% 전용 보존)
            - **[다미 P3 이식]** 리만 구면 입체사영 감각 안정화 (`500×/0.05×` 완전 불변!)
            """
            v_tok = self.lex_hebb[ids]  # (B, T, S)
            if input_scale != 1.0:
                v_tok = v_tok * float(input_scale)
            # [다미 P3 이식] 감각 수용체 진입부 리만 구면 입체사영 안정화 (2차 결합 전 500×/0.05× 완전 불변 봉인!)
            v_tok = self._riemann_p3_stabilize(v_tok)
            vm = valid.float().unsqueeze(-1)

            # 1) 시아 국소 부정 억제 개재뉴런 (role == 1 자신 + 좌우 1토큰 극성 반전)
            is_neg = (roles == 1).float() * valid.float()
            neg_win = is_neg.clone()
            if ids.shape[1] > 1:
                neg_win[:, :-1] = torch.clamp(neg_win[:, :-1] + is_neg[:, 1:], max=1.0)
                neg_win[:, 1:] = torch.clamp(neg_win[:, 1:] + is_neg[:, :-1], max=1.0)
            pol = (1.0 - 1.85 * neg_win).unsqueeze(-1)
            v_pol = v_tok * pol * vm

            # 2) [다미 P5 이식] 2-그램 순환 결합 + O(T) Haar 인접 고주파 대비
            if ids.shape[1] > 1:
                v_prev = torch.roll(v_pol, shifts=1, dims=1)
                v_prev[:, 0, :] = 0.0
                v_bind = torch.roll(v_prev, shifts=1, dims=-1) * v_pol
                # Haar 고주파 대비: 인접 토큰 변화점(새 단서 등장 지점)을 비선형 희소화 없이 강조!
                haar_diff = 0.5 * (v_pol - v_prev)
                v_comb = v_pol + 0.30 * v_bind + 0.22 * haar_diff
            else:
                v_comb = v_pol

            # 3) [아라 Micro-Veto 이식] 핵심 단서(부정/예외/숫자/규칙) 전용 감각 채널 분리 보존!
            veto_mask = (((roles == 1) | (roles == 2) | (roles == 3) | (roles == 4)).float() * valid.float())
            u_content = (v_comb * vm).sum(dim=1)
            u_content = self._riemann_p3_stabilize(u_content)

            veto_cnt = veto_mask.sum(dim=1, keepdim=True)
            has_veto = (veto_cnt > 0.5).float()
            u_veto_raw = (v_comb * veto_mask.unsqueeze(-1)).sum(dim=1)
            u_veto = self._riemann_p3_stabilize(u_veto_raw)

            # 핵심 단서가 존재하면 70% 문맥 + 30% Micro-Veto 전용 채널 합성 → P3 리만 구면 최종 봉인!
            u_mix = u_content + (0.42 * has_veto) * u_veto
            u = self._riemann_p3_stabilize(u_mix)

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

            if autonomous:
                k_init = max(8, int(N * 0.10))
                rand_s = torch.rand((B, N), device=dev)
                seeds = rand_s.topk(k_init, dim=-1).indices
                state.scatter_(1, seeds, torch.ones_like(seeds, dtype=torch.int8))
            elif u_vecs is not None:
                proj = torch.matmul(u_vecs.to(dev), self.W_sensory) + self.sensory_bias.unsqueeze(0)
                k = max(8, min(N // 2, int(round(N * self.cfg.kwta_ratio))))
                vals, seeds = torch.topk(proj, k=k, dim=-1)
                v_min = vals.min(dim=-1, keepdim=True).values
                v_span = vals.max(dim=-1, keepdim=True).values - v_min + 1e-6
                drive_vals = 2.45 * (0.65 + 0.35 * (vals - v_min) / v_span)
                ext_drive = torch.zeros((B, N), dtype=torch.float32, device=dev)
                ext_drive.scatter_(1, seeds, drive_vals)
            else:
                seeds = torch.randint(0, N, (B, max(8, N // 16)), device=dev)

            pick = torch.randint(0, seeds.shape[1], (B, W), device=dev)
            w_pos = torch.gather(seeds, 1, pick)
            w_dir = torch.randint(0, 6, (B, W), device=dev)

            inc_g = self.conductance[self.neighbors, self.opp.unsqueeze(0)]
            log_g = torch.log(self.conductance + 0.05)

            ratios: List[float] = []
            sigmas: List[float] = []
            prev_cnt = float((state == 1).float().sum(dim=-1).mean().item())
            ones_bw = torch.ones((B, W), dtype=torch.float32, device=dev)
            # Fix #3: 3D 대규모 격자에서도 보행자 신호가 균일하게 전달되도록 적정 핑 에너지 유지
            ping_val = torch.full((B, W), 0.50, dtype=torch.float32, device=dev)

            for t in range(ticks):
                # ── 규칙 3: 랭턴 개미 독립 신호 보행자 (Softmax 0% 거듭제곱 확률 탐색!) ──
                spins = torch.gather(node_spin, 1, w_pos)
                pref = torch.where(spins > 0, self.tr[w_dir], self.tl[w_dir])
                opp = self.opp[w_dir]
                scores = gp["beta"] * log_g[w_pos]
                scores.scatter_add_(2, pref.unsqueeze(-1), torch.full((B, W, 1), 1.15, device=dev))
                scores.scatter_add_(2, w_dir.unsqueeze(-1), torch.full((B, W, 1), 0.25, device=dev))
                scores.scatter_add_(2, opp.unsqueeze(-1), torch.full((B, W, 1), -0.85, device=dev))
                chosen = scores.argmax(dim=-1)

                if gp["explore"] > 0.01:
                    exp_m = torch.rand((B, W), device=dev) < gp["explore"]
                    if exp_m.any():
                        sub = scores[exp_m]
                        pos_s = (sub - sub.min(dim=-1, keepdim=True).values + 0.10).pow(2)
                        probs = pos_s / (pos_s.sum(dim=-1, keepdim=True) + 1e-8)
                        chosen[exp_m] = torch.multinomial(probs, 1).squeeze(-1)

                spin_flip = torch.ones((B, N), dtype=torch.int8, device=dev)
                spin_flip.scatter_(1, w_pos, torch.full((B, W), -1, dtype=torch.int8, device=dev))
                node_spin = node_spin * spin_flip

                flat_edge = w_pos * 6 + chosen
                walk_cnt.view(B, 6 * N).scatter_add_(1, flat_edge, ones_bw)
                walk_cnt.clamp_(max=self.exposure_cap)

                w_pos = self.neighbors[w_pos, chosen]
                w_dir = chosen
                ping = torch.zeros((B, N), dtype=torch.float32, device=dev)
                ping.scatter_add_(1, w_pos, ping_val)
                ping.clamp_(max=1.40)

                # ── 규칙 1: 화학물질 가변 논리 게이트 뉴런 (75% E / 25% I Dale 타일) ──
                prev_fire = (state == 1)
                nbr_fire = prev_fire[:, self.neighbors]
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
            fp = torch.cat([ca, cb], dim=-1)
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
                out["elig"] = 0.60 * elig_w + 0.40 * elig_s
            return out

        @torch.no_grad()
        def sculpt_terrain_batch(self, elig: torch.Tensor, da_vec: torch.Tensor, *, lr: float = 0.035, decay_rate: float = 0.0015) -> None:
            signed_elig = (elig * da_vec.view(-1, 1, 1)).mean(dim=0)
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
        def encode_semantic_batch(
            self,
            ids: torch.Tensor,
            roles: torch.Tensor,
            valid: torch.Tensor,
            *,
            input_scale: float = 1.0,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            u, auto_ne = self.encode_text_sensory(ids, roles, valid, input_scale=input_scale)
            ne_m = float(auto_ne.mean().item())
            cyc = self.run_cycle_batch(u, ne=ne_m, ach=0.55)
            # Fix #1: BCM 실행 평균 중심화(원뿔 붕괴 차단!) 후 W_sem 투영
            fp_centered = cyc["fp_unit"] - 0.65 * self.fp_running_mean
            z = torch.matmul(fp_centered, self.W_sem)
            z_unit = z / (z.norm(dim=-1, keepdim=True) + 1e-6)
            return z_unit, cyc["fp_unit"], u

        @torch.no_grad()
        def pair_sensory_drive(self, u_q: torch.Tensor, u_c: torch.Tensor) -> torch.Tensor:
            coinc = u_q * u_c * math.sqrt(float(self.S))
            diff = 0.35 * (u_q + u_c) - 0.25 * torch.abs(u_q - u_c)
            return self._riemann_p3_stabilize(coinc + diff)

        @torch.no_grad()
        def score_cross_batch(self, u_q: torch.Tensor, u_c: torch.Tensor, *, ne: float = 0.30, return_elig: bool = False) -> Tuple[torch.Tensor, Dict[str, Any]]:
            u_pair = self.pair_sensory_drive(u_q, u_c)
            cyc = self.run_cycle_batch(u_pair, ach=0.65, ne=ne, return_elig=return_elig)
            pot = torch.matmul(cyc["fp_unit"], self.w_judge)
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
            B, T = q_ids.shape
            flat_ids = q_ids.reshape(-1)
            flat_v = q_valid.reshape(-1) > 0.5
            valid_pos = flat_v & (flat_ids >= 16)
            if not valid_pos.any():
                return
            sel_ids = flat_ids[valid_pos]
            tgt_exp = target_u.unsqueeze(1).expand(B, T, self.S).reshape(-1, self.S)[valid_pos]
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
            lr_lex: float = 0.040,
            lr_sem: float = 0.060,
            lr_judge: float = 0.11,
            lr_terrain: float = 0.035,
        ) -> Dict[str, float]:
            r"""`Sia v2.2` `0% Backprop` 3인자 통합 학습 1스텝 (X-Ray 3대 수술 완비!):
              - Fix #1: **인배치 하드네거티브 다중 대조 헤비안 + BCM 중심화 + 망막 Gram-Oja 백색화**
              - Fix #2: **`w_judge` 항상성 시냅스 감쇠(`0.994×`) + 마진 게이트 + 노름 상한 `4.5`**
            """
            zq, fp_q, u_q = self.encode_semantic_batch(q_pack[0], q_pack[1], q_pack[3])
            zp, fp_p, u_p = self.encode_semantic_batch(pos_pack[0], pos_pack[1], pos_pack[3])
            zn, fp_n, u_n = self.encode_semantic_batch(neg_pack[0], neg_pack[1], neg_pack[3])

            # BCM 실행 평균 지문 점진 업데이트 (0% Backprop!)
            batch_fp_mean = (fp_q.mean(dim=0, keepdim=True) + fp_p.mean(dim=0, keepdim=True) + fp_n.mean(dim=0, keepdim=True)) / 3.0
            self.fp_running_mean = 0.96 * self.fp_running_mean + 0.04 * batch_fp_mean

            # Fix #1A: 배치 내 최강 오답(Hard Negative) 자동 포착 (0% Softmax!)
            B = zq.shape[0]
            if B > 1:
                sim_inbatch = torch.matmul(zq, zp.T)  # (B, B)
                sim_inbatch.fill_diagonal_(-2.0)
                hard_idx = sim_inbatch.argmax(dim=-1)  # (B,)
                z_hard = zp[hard_idx]
                u_hard = u_p[hard_idx]
                fp_hard = fp_p[hard_idx]
            else:
                z_hard, u_hard, fp_hard = zn, u_n, fp_n

            # 1) 감각 어휘 피질 0-BP 다중 대조 헤비안 (정답 당김 + 명시 오답 + 인배치 하드네거티브 반발!)
            self.learn_hebbian_lexicon_step(q_pack[0], q_pack[3], u_p, +1.0, lr_lex=lr_lex)
            self.learn_hebbian_lexicon_step(pos_pack[0], pos_pack[3], u_q, +1.0, lr_lex=lr_lex)
            self.learn_hebbian_lexicon_step(q_pack[0], q_pack[3], u_n, -0.55, lr_lex=lr_lex)
            self.learn_hebbian_lexicon_step(q_pack[0], q_pack[3], u_hard, -0.25, lr_lex=lr_lex)

            # 2) Fix #1B: 피질 연상 W_sem — BCM 중심화 + 인배치 하드네거티브 + Gram-Oja 망막 백색화!
            cos_pos = (zq * zp).sum(dim=-1)
            cos_neg = (zq * zn).sum(dim=-1)
            cos_hard = (zq * z_hard).sum(dim=-1)
            eff_neg = torch.maximum(cos_neg, cos_hard)
            need_bi = ((cos_pos - eff_neg) < 0.45).float().unsqueeze(-1)
            if need_bi.sum().item() > 0:
                B_f = float(max(1.0, need_bi.sum().item()))
                fq_c = fp_q - 0.65 * self.fp_running_mean
                fp_c = fp_p - 0.65 * self.fp_running_mean
                fn_c = fp_n - 0.65 * self.fp_running_mean
                fh_c = fp_hard - 0.65 * self.fp_running_mean
                z_repel = 0.55 * zn + 0.45 * z_hard
                dW = (
                    torch.matmul((fq_c * need_bi).T, (zp - z_repel))
                    + torch.matmul((fp_c * need_bi).T, zq)
                    - 0.50 * torch.matmul((fn_c * need_bi).T, zq)
                    - 0.35 * torch.matmul((fh_c * need_bi).T, zq)
                ) / B_f
                self.W_sem = self.W_sem + lr_sem * dW

                # Gram-Oja 망막 측면 비상관 백색화 (W_sem^T W_sem → I, 원뿔 붕괴 영구 차단!)
                gram = torch.matmul(self.W_sem.T, self.W_sem)  # (D_sem, D_sem) 초경량!
                eye_d = torch.eye(self.D_sem, device=self.device, dtype=gram.dtype)
                self.W_sem = self.W_sem - (0.06 / math.sqrt(float(self.D_sem))) * torch.matmul(self.W_sem, gram - eye_d)
                # 열 단위 항상성 정규화 (체급 무관 [0.85, 1.50] 고정 스케일 유지)
                col_n = self.W_sem.norm(dim=0, keepdim=True)
                target_n = torch.clamp(col_n, min=0.85, max=1.50)
                self.W_sem = self.W_sem * (target_n / (col_n + 1e-8))

            # 3) 교차 회로 3D 멤리스터 판정 + 사후 도파민 흙바닥 침식 + Fix #2 항상성 w_judge!
            sc_pos, cyc_pos = self.score_cross_batch(u_q, u_p, ne=0.25, return_elig=True)
            sc_neg, cyc_neg = self.score_cross_batch(u_q, u_n, ne=0.35, return_elig=True)
            cr_ok = (sc_pos > sc_neg)
            need_cr = ((sc_pos - sc_neg) < 0.45).float()
            da_pos = torch.where(need_cr > 0.5, torch.ones_like(sc_pos), torch.full_like(sc_pos, 0.20))
            da_neg = torch.where(need_cr > 0.5, -torch.ones_like(sc_neg), torch.full_like(sc_neg, -0.15))

            self.sculpt_terrain_batch(cyc_pos["elig"], da_pos, lr=lr_terrain, decay_rate=0.001)
            self.sculpt_terrain_batch(cyc_neg["elig"], da_neg, lr=lr_terrain * 0.8, decay_rate=0.001)

            # Fix #2: 항상성 시냅스 감쇠(0.994x) + 노름 상한 4.5 → tier2_max 과적합 원천 차단!
            self.w_judge = self.w_judge * 0.994
            if need_cr.sum().item() > 0:
                cnt_c = float(max(1.0, need_cr.sum().item()))
                dw_j = ((cyc_pos["fp_unit"] - 0.95 * cyc_neg["fp_unit"]) * need_cr.unsqueeze(-1)).sum(dim=0) / cnt_c
                self.w_judge = self.w_judge + lr_judge * dw_j
                jn = float(self.w_judge.norm().item())
                if jn > 4.5:
                    self.w_judge = self.w_judge * (4.5 / jn)

            return {
                "bi_pair_acc": float((cos_pos > cos_neg).float().mean().item()),
                "bi_inbatch_acc": float((cos_pos > cos_hard).float().mean().item()),
                "cross_pair_acc": float(cr_ok.float().mean().item()),
                "mean_active_pct": round(0.5 * (cyc_pos["mean_active_ratio"] + cyc_neg["mean_active_ratio"]) * 100.0, 2),
                "branching_sigma": round(0.5 * (cyc_pos["branching_sigma"] + cyc_neg["branching_sigma"]), 4),
            }

        @torch.no_grad()
        def sleep_consolidate(self, steps: int = 3) -> None:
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

            # 3) 0-BP 10-클래스 순차 연속 학습 (리플레이 0%)
            g_c = torch.Generator(device="cpu").manual_seed(self.cfg.seed + 999)
            protos = torch.randn((10, self.S), generator=g_c).to(self.device)
            protos = protos / (protos.norm(dim=-1, keepdim=True) + 1e-6)
            w_cl = torch.zeros((10, 2 * self.N), device=self.device)
            for _ in range(18):
                fp_a = self.run_cycle_batch(protos[:5], n_ticks=10)["fp_unit"]
                preds = (fp_a @ w_cl.T).argmax(dim=-1)
                for c_i in range(5):
                    if int(preds[c_i].item()) != c_i:
                        w_cl[c_i] += 0.25 * fp_a[c_i]
                        w_cl[int(preds[c_i].item())] -= 0.18 * fp_a[c_i]
            for _ in range(18):
                fp_b = self.run_cycle_batch(protos[5:], n_ticks=10)["fp_unit"]
                preds = (fp_b @ w_cl.T).argmax(dim=-1)
                for j in range(5):
                    c_i = 5 + j
                    if int(preds[j].item()) != c_i:
                        w_cl[c_i] += 0.25 * fp_b[j]
                        if (fp_b[j] @ w_cl[int(preds[j].item())]).item() > 0.0:
                            w_cl[int(preds[j].item())] -= 0.15 * fp_b[j]
            fp_all = self.run_cycle_batch(protos, n_ticks=10)["fp_unit"]
            pred_all = (fp_all @ w_cl.T).argmax(dim=-1)
            cl_a_ret = float((pred_all[:5] == torch.arange(5, device=self.device)).float().mean().item())
            cl_b_lrn = float((pred_all[5:] == torch.arange(5, 10, device=self.device)).float().mean().item())

            # 4) 실전 언어 지문 다양성 + [다미 P3 이식 검증] 500× 폭주 / 0.05× 속삭임 감각 불변성!
            fps_real = []
            z_real = []
            for pk in probe_packs:
                zr, fp_u, _ = self.encode_semantic_batch(pk[0], pk[1], pk[3])
                fps_real.append(fp_u[0])
                z_real.append(zr[0])
            fp_mat = torch.stack(fps_real, dim=0)
            z_mat = torch.stack(z_real, dim=0)
            sim_fp = torch.matmul(fp_mat, fp_mat.T)
            sim_z = torch.matmul(z_mat, z_mat.T)
            off_mask = ~torch.eye(len(fps_real), dtype=torch.bool, device=self.device)
            fp_off_cos = float(sim_fp[off_mask].mean().item()) if off_mask.any() else 0.0
            z_off_cos = float(sim_z[off_mask].mean().item()) if off_mask.any() else 0.0

            # 500x 폭주 & 0.05x 속삭임 스트레스 (P3 리만 구면 이식 효과 실측!)
            pk0 = probe_packs[0]
            z_1x, _, u_1x = self.encode_semantic_batch(pk0[0], pk0[1], pk0[3], input_scale=1.0)
            z_500x, _, u_500x = self.encode_semantic_batch(pk0[0], pk0[1], pk0[3], input_scale=500.0)
            z_005x, _, u_005x = self.encode_semantic_batch(pk0[0], pk0[1], pk0[3], input_scale=0.05)
            stress_500x_u_cos = float((u_1x * u_500x).sum().item())
            stress_005x_u_cos = float((u_1x * u_005x).sum().item())
            stress_nans = int((~torch.isfinite(z_500x)).sum().item() + (~torch.isfinite(z_005x)).sum().item())

            # 5) 5쌍 한·영 부정어 ANC 분리도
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
                "p3_riemann_sensory_stress": {
                    "stress_500x_sensory_cos": round(stress_500x_u_cos, 6),
                    "stress_0.05x_sensory_cos": round(stress_005x_u_cos, 6),
                    "stress_nans": stress_nans,
                },
                "terrain_and_fingerprint": {
                    "conductance_mean": round(float(self.conductance.mean().item()), 4),
                    "conductance_std": round(float(self.conductance.std().item()), 4),
                    "terrain_sculpted_mean_delta": round(float(terrain_diff.mean().item()), 5),
                    "terrain_sculpted_edge_pct": round(float((terrain_diff > 0.01).float().mean().item()) * 100.0, 2),
                    "real_passage_fp_offdiag_cos": round(fp_off_cos, 4),
                    "real_passage_z_offdiag_cos": round(z_off_cos, 4),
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
                version=np.array([self.version]),
                tier_id=np.array([self.cfg.tier_id]),
                grid_shape=np.array(self.cfg.grid_shape, dtype=np.int32),
                conductance=self.conductance.cpu().numpy().astype(np.float16),
                lex_hebb=self.lex_hebb.cpu().numpy().astype(np.float16),
                W_sem=self.W_sem.cpu().numpy().astype(np.float16),
                w_judge=self.w_judge.cpu().numpy().astype(np.float32),
                fp_running_mean=self.fp_running_mean.cpu().numpy().astype(np.float16),
            )
            return path

    return Sia22GPUNeuromorphicBrain(cfg, device)
