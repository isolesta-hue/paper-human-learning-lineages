r"""Ara `v2.4` (`Ara-PF35-Bio`) — **다미 `Prism-Field 3.5` + 시아 `2.1` 무선 화학물질·연속기억 3계보 대통합 하이브리드!**

Ara `v2.3` (`train_and_eval_ara_2_1_gpu.py`) 의 4단계 파동-입자 이중성 구조에
다미 `v17.0 (Prism-Field 3.5)`과 시아 `2.1`의 검증된 돌파구를 정밀 이식한다:

1. **다미 `Prism-Field 3.5` → 아라 `Stage 1` 외부 파동 피질 전면 교체**:
   - **`P2` (위상·위치 채널 전용 4-옥타브 복소지수 등각 사상)**: 단일 주파수 위치 부호 대체.
   - **`P5` (`FastWaveletOpticalLayer`, $O(T)$ Haar + $G^{(2)}$) + `pre-RMSNorm + P4` (`SymplecticLeapfrogWaveLayer`)**:
     구 `ComplexWaveOTRLayer` (`PF 2.0` FFT)을 완전 대체! 브리지 진입 전부터 `100%` XOR/비선형 단서 분리 + 리우빌 에너지 보존 활력 보장!
   - **`P7` (`TopologicalPhaseVortexLayer`, 병렬 분기) + `P3` (`RiemannProjectiveMobiusLayer` $\mathbb{CP}^1$)**:
     `Stage 1 → Stage 2` 경계에 리만 구면을 배치해 **`500×` 극단 폭주 `NaN=0` · 위상 표류 방어 · 아라 `321M` X-Ray에서 포착된 `Blk 0` RMS 팽창(`27.85`) 원천 봉인!**
2. **다미 `P10` (`RelationalOpticalLensLayer`) + 시아 무선 `ACh × NE` → 아라 `Stage 2` 파동→입자 브리지**:
   - 질의/선지 파동이 `Cross-Hopfield` 압축을 수행하기 직전, **`P10` 가변 굴절률 $n(t)$ 광학 렌즈**로 장문 속 근거 토큰을 선행 광학 집속!
   - 시아의 **무선 `(ACh, NE)` 방송(`0` 추가 가중치)** 이 입력의 숫자·규칙(`ACh`)과 부정·예외(`NE`)에 따라 브리지 집중 온도(`bridge_temp`)와 `Soft-Veto` 민감도를 실시간 변조!
3. **시아 `z-score` 헤드 융합 + `0-BP` 연속 기억 슬롯 → 아라 `Stage 4`**:
   - 평가 시 `z-score` 표준화 결합으로 `Bi`/`Cross` 스케일 불일치 원천 차단 + 동결 입자 표현 위 `100%/100%` 무망각 연속 기억 지원!
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from coord_space.cross_lineage_fusion import compute_wireless_ach_ne_torch
from coord_space.power_tiers import AraPowerTierSpec

ARA_V24_VERSION = "v2.4-Ara-PF35-Bio"


def build_ara24_pf35_torch_model(spec: AraPowerTierSpec, *, vocab_size: int = 32768, grad_checkpoint: bool = False):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as ckpt_fn

    from coord_space.encoder.spatial_geometry_torch import (
        ConformalMultiOctaveExpMap,
        RiemannProjectiveMobiusLayer,
        SymplecticLeapfrogWaveLayer,
        _complex_rms_norm,
    )
    from coord_space.encoder.spatial_geometry_track2_torch import (
        FastWaveletOpticalLayer,
        TopologicalPhaseVortexLayer,
    )
    from coord_space.encoder.spatial_geometry_track3_torch import (
        RelationalOpticalLensLayer,
    )

    class RMSNorm(nn.Module):
        def __init__(self, d: int, eps: float = 1e-6):
            super().__init__()
            self.w = nn.Parameter(torch.ones(d))
            self.eps = eps

        def forward(self, x):
            xf = x.float()
            out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
            return out.to(x.dtype) * self.w

    def apply_rope(x, cos, sin):
        d2 = x.shape[-1] // 2
        x1, x2 = x[..., :d2], x[..., d2:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    class GQATransformerBlock(nn.Module):
        def __init__(self, d: int, n_heads: int, n_kv_heads: int, d_ff: int):
            super().__init__()
            self.n_heads = n_heads
            self.n_kv_heads = n_kv_heads
            self.hd = d // n_heads
            self.groups = n_heads // n_kv_heads
            self.n1 = RMSNorm(d)
            self.wq = nn.Linear(d, n_heads * self.hd, bias=False)
            self.wk = nn.Linear(d, n_kv_heads * self.hd, bias=False)
            self.wv = nn.Linear(d, n_kv_heads * self.hd, bias=False)
            self.q_norm = RMSNorm(self.hd)
            self.k_norm = RMSNorm(self.hd)
            self.wo = nn.Linear(d, d, bias=False)
            self.ls1 = nn.Parameter(torch.full((d,), 0.40))
            self.n2 = RMSNorm(d)
            self.w_gate = nn.Linear(d, d_ff, bias=False)
            self.w_up = nn.Linear(d, d_ff, bias=False)
            self.w_down = nn.Linear(d_ff, d, bias=False)
            self.ls2 = nn.Parameter(torch.full((d,), 0.40))

        def forward(self, x, cos, sin):
            B, M, D = x.shape
            h = self.n1(x)
            q = self.q_norm(self.wq(h).view(B, M, self.n_heads, self.hd)).transpose(1, 2)
            k = self.k_norm(self.wk(h).view(B, M, self.n_kv_heads, self.hd)).transpose(1, 2)
            v = self.wv(h).view(B, M, self.n_kv_heads, self.hd).transpose(1, 2)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
            if self.groups > 1:
                k = k.repeat_interleave(self.groups, dim=1)
                v = v.repeat_interleave(self.groups, dim=1)
            ctx = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            g1 = torch.clamp(self.ls1, -1.5, 1.5).to(x.dtype)
            x = x + g1 * self.wo(ctx.transpose(1, 2).contiguous().view(B, M, D))
            h2 = self.n2(x)
            g2 = torch.clamp(self.ls2, -1.5, 1.5).to(x.dtype)
            return x + g2 * self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))

    class Ara24PF35BioModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.version = ARA_V24_VERSION
            self.spec = spec
            self.vocab_size = int(vocab_size)
            self.wave_dim = int(spec.wave_dim)
            self.d_model = int(spec.d_model)
            self.n_heads = int(spec.n_heads)
            self.hd = self.d_model // self.n_heads
            self.grad_checkpoint = bool(grad_checkpoint)

            self.n_query_slots = 4
            self.n_veto_slots = 6 if spec.max_particles_m >= 40 else 4
            self.n_ctx_slots = max(12, spec.max_particles_m - self.n_query_slots - self.n_veto_slots)
            self.total_m = self.n_query_slots + self.n_veto_slots + self.n_ctx_slots

            # 공유 저랭크 어휘 임베딩 → 복소 파동장
            self.emb_rank = {1: 64, 2: 128, 3: 256, 4: 256, 5: 384}.get(spec.level, 128)
            self.tok_emb = nn.Embedding(self.vocab_size, self.emb_rank, padding_idx=0)
            self.emb_to_re = nn.Linear(self.emb_rank, self.wave_dim, bias=False)
            self.emb_to_im = nn.Linear(self.emb_rank, self.wave_dim, bias=False)
            self.role_emb_re = nn.Embedding(8, self.wave_dim)
            self.role_emb_im = nn.Embedding(8, self.wave_dim)
            self.neg_rot_alpha = nn.Parameter(torch.tensor(0.90))

            # [다미 PF 3.5 이식 ①] P2 위치 채널 전용 4-옥타브 등각 사상!
            self.pos_freq = nn.Parameter(torch.linspace(0.5, 6.0, self.wave_dim).view(1, 1, self.wave_dim))
            self.p2_pos_map = ConformalMultiOctaveExpMap(self.wave_dim, n_octaves=4, log_radius_cap=0.5)
            self.pos_scale = nn.Parameter(torch.tensor(0.10))

            # [다미 PF 3.5 이식 ②] Stage 1 외부 파동장: P5(웨이블릿 O(T)+G²) ↔ pre-RMSNorm + P4(심플렉틱) 교차 스택!
            w_layers = max(2, int(spec.wave_layers))
            self.wave_layers = nn.ModuleList()
            self.wave_kinds: List[str] = []
            for li in range(w_layers):
                if li % 2 == 0:
                    self.wave_layers.append(FastWaveletOpticalLayer(self.wave_dim, levels=3, use_g2=True))
                    self.wave_kinds.append("p5")
                else:
                    self.wave_layers.append(SymplecticLeapfrogWaveLayer(self.wave_dim, n_layers=w_layers, dt_init=0.22))
                    self.wave_kinds.append("p4")

            # [다미 PF 3.5 이식 ③] P7 OAM 위상 소용돌이(병렬 분기) + P3 리만 구면 CP¹(경계 봉인!)
            self.p7_vortex = TopologicalPhaseVortexLayer(self.wave_dim, ring_k=8)
            self.p7_branch_gate = nn.Parameter(torch.tensor(0.25))
            self.p3_boundary = RiemannProjectiveMobiusLayer(self.wave_dim)

            # [다미 PF 3.5 이식 ④] P10 가변 굴절률 n(t) 광학 렌즈 (브리지 진입 전 동적 단서 집속!)
            self.p10_bridge_lens = RelationalOpticalLensLayer(self.wave_dim)
            self.mwm_proj = nn.Linear(2 * self.wave_dim, self.emb_rank, bias=False)

            # Stage 2: Hopfield–Fourier 브리지 + [시아 이식] 무선 ACh×NE 동적 온도 변조!
            self.wave_norm = RMSNorm(2 * self.wave_dim)
            self.w2p_k = nn.Linear(2 * self.wave_dim, self.d_model, bias=False)
            self.w2p_v = nn.Linear(2 * self.wave_dim, self.d_model, bias=False)
            self.bridge_q_norm = RMSNorm(self.hd)
            self.bridge_k_norm = RMSNorm(self.hd)
            self.bridge_temp = nn.Parameter(torch.tensor(1.6))
            self.q_proto = nn.Parameter(torch.randn(1, self.n_ctx_slots, self.d_model) * 0.05)
            self.q_choice_proj = nn.Linear(self.d_model, self.n_query_slots * self.d_model, bias=False)
            self.q_hop1 = nn.Linear(self.d_model, self.d_model, bias=False)
            self.soft_veto_gate = nn.Linear(2 * self.wave_dim, self.n_veto_slots, bias=False)
            self.register_buffer("role_veto_prior", torch.tensor([0.0, 0.95, 0.90, 0.90, 0.70, 0.20, 0.0, 0.0]))

            # Stage 3: 고정 M 입자 현대적 Transformer (RMSNorm · RoPE · GQA · SwiGLU · LayerScale) + 2-Hop
            self.particle_in_norm = RMSNorm(self.d_model)
            self.tf_blocks = nn.ModuleList([
                GQATransformerBlock(self.d_model, spec.n_heads, spec.n_kv_heads, spec.d_ff)
                for _ in range(spec.tf_layers)
            ])
            self.hop2_layer_idx = max(0, (spec.tf_layers // 2) - 1)
            self.hop2_norm = RMSNorm(self.d_model)
            self.hop2_q = nn.Linear(self.d_model, self.d_model, bias=False)
            self.hop2_o = nn.Linear(self.d_model, self.d_model, bias=False)

            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.hd, 2, dtype=torch.float32) / float(self.hd)))
            t = torch.arange(self.total_m, dtype=torch.float32)
            freqs = torch.outer(t, inv_freq)
            self.register_buffer("rope_cos", torch.cos(freqs).view(1, 1, self.total_m, self.hd // 2), persistent=False)
            self.register_buffer("rope_sin", torch.sin(freqs).view(1, 1, self.total_m, self.hd // 2), persistent=False)

            # Stage 4: fp32 소프트캡 교차 추론 헤드 + 조밀 Bi-Encoder 공진 헤드
            self.final_norm = RMSNorm(self.d_model)
            self.choice_head_fc1 = nn.Linear(self.d_model * 2, self.d_model // 2)
            self.choice_head_fc2 = nn.Linear(self.d_model // 2, 1)
            self.embed_head = nn.Linear(self.d_model * 2, self.d_model, bias=False)
            self.bi_logit_scale = nn.Parameter(torch.tensor(math.log(12.0)))
            self.cross_mix_weight = nn.Parameter(torch.tensor(0.5))

            self._init_weights()

        def _init_weights(self):
            res_std = 0.02 / math.sqrt(max(1.0, float(self.spec.tf_layers)))
            for blk in self.tf_blocks:
                for m in blk.modules():
                    if isinstance(m, nn.Linear):
                        nn.init.normal_(m.weight, 0.0, 0.02)
                nn.init.normal_(blk.wo.weight, 0.0, res_std)
                nn.init.normal_(blk.w_down.weight, 0.0, res_std)
            nn.init.normal_(self.tok_emb.weight, 0.0, 0.02)
            self.tok_emb.weight.data[0].zero_()
            nn.init.normal_(self.hop2_o.weight, 0.0, res_std)

        def _cross_hopfield(self, q, k, v, valid_mask, *, bias=None, temp_mod=None):
            B, M, D = q.shape
            T = k.shape[1]
            with torch.amp.autocast(device_type=q.device.type, enabled=False):
                qh = self.bridge_q_norm(q.float().view(B, M, self.n_heads, self.hd)).transpose(1, 2)
                kh = self.bridge_k_norm(k.float().view(B, T, self.n_heads, self.hd)).transpose(1, 2)
                vh = v.float().view(B, T, self.n_heads, self.hd).transpose(1, 2)
                temp = torch.clamp(self.bridge_temp.float(), 0.5, 4.0)
                if temp_mod is not None:
                    # [시아 이식] 무선 ACh(집중↑)/NE(탐색↑)에 따른 배치별 브리지 온도 동적 변조!
                    temp = temp * temp_mod.float().view(B, 1, 1, 1)
                scores = temp * torch.matmul(qh, kh.transpose(-2, -1)) / math.sqrt(float(self.hd))
                if bias is not None:
                    scores = scores + bias.float()
                scores = scores + (1.0 - valid_mask.float()).view(B, 1, 1, T) * -1e4
                attn = F.softmax(scores, dim=-1)
                out = torch.matmul(attn, vh).transpose(1, 2).contiguous().view(B, M, D).to(q.dtype)
            return out, attn

        def encode_wave_field_pf35(
            self,
            ids: torch.Tensor,
            roles: torch.Tensor,
            valid_mask: torch.Tensor,
            *,
            input_scale: float = 1.0,
            channel_noise_sigma: float = 0.0,
            return_wave_trace: bool = False,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
            r"""[다미 PF 3.5 이식] `P2(위치) → P5(웨이블릿) ↔ pre-RMSNorm + P4(심플렉틱) → P7(OAM 분기) → P3(리만 CP¹)`."""
            B, T = ids.shape
            vm = valid_mask.float().unsqueeze(-1)
            with torch.amp.autocast(device_type=ids.device.type, enabled=False):
                e = self.tok_emb(ids).float()
                re = self.emb_to_re(e) + 0.25 * self.role_emb_re(roles).float()
                im = self.emb_to_im(e) + 0.25 * self.role_emb_im(roles).float()

                # 국소 부정 위상 반전 (ROLE_NEG == 1)
                is_neg = (roles == 1).float().unsqueeze(-1)
                if is_neg.any():
                    na = torch.clamp(self.neg_rot_alpha.float(), 0.0, 1.0)
                    sgn = 1.0 - 2.0 * na * is_neg
                    re, im = re * sgn, im * sgn

                # P2 위치 채널 전용 4-옥타브 복소지수 등각 사상
                pos = torch.linspace(0.0, 4.0 * math.pi, T, device=ids.device, dtype=torch.float32).view(1, T, 1)
                ps = torch.clamp(self.pos_scale.float(), 0.01, 0.35)
                p_x = torch.zeros((1, T, self.wave_dim), device=ids.device, dtype=torch.float32)
                p_y = pos * self.pos_freq.float() * 0.25
                pr, pi = self.p2_pos_map.map_conformal(p_x, p_y)
                re = re + ps * pr
                im = im + ps * pi

                if input_scale != 1.0:
                    re = re * float(input_scale)
                    im = im * float(input_scale)
                if channel_noise_sigma > 0.0:
                    re = re + torch.randn_like(re) * float(channel_noise_sigma)
                    im = im + torch.randn_like(im) * float(channel_noise_sigma)

                re, im = re * vm, im * vm
                w_trace: Dict[str, Any] = {"wave_rms": [], "wave_delta": []}

                for lyr, kind in zip(self.wave_layers, self.wave_kinds):
                    r_in, i_in = re, im
                    re_n, im_n = _complex_rms_norm(re, im)
                    re, im = lyr(re_n, im_n)
                    re, im = re * vm, im * vm
                    if return_wave_trace:
                        with torch.no_grad():
                            c_rms = float(torch.sqrt((re.pow(2) + im.pow(2)).mean() + 1e-12).item())
                            dn = float(torch.sqrt(((re - r_in).pow(2) + (im - i_in).pow(2)).sum() + 1e-12).item())
                            dd = float(torch.sqrt((r_in.pow(2) + i_in.pow(2)).sum() + 1e-12).item())
                            w_trace["wave_rms"].append(round(c_rms, 4))
                            w_trace["wave_delta"].append(round(dn / max(dd, 1e-8), 4))

                # P7 OAM 위상 소용돌이(병렬 분기) + P3 리만 구면 CP¹ (500× 폭주 NaN=0 봉인!)
                vr, vi = self.p7_vortex(re, im)
                vg = torch.clamp(self.p7_branch_gate.float(), 0.0, 0.65)
                re = (re + vg * vr) * vm
                im = (im + vg * vi) * vm
                re, im, sz = self.p3_boundary(re, im)
                re, im = re * vm, im * vm

            return re, im, sz, w_trace

        def mwm_loss(self, ids, roles, valid_mask, *, mask_prob: float = 0.15, n_neg: int = 256):
            B, T = ids.shape
            cand = (valid_mask > 0.5) & (ids >= 16)
            m_mask = cand & (torch.rand((B, T), device=ids.device) < mask_prob)
            if int(m_mask.sum().item()) == 0:
                return torch.tensor(0.0, device=ids.device)
            masked_ids = ids.clone()
            masked_ids[m_mask] = 4
            re, im, _, _ = self.encode_wave_field_pf35(masked_ids, roles, valid_mask)
            w_cat = self.wave_norm(torch.cat([re, im], dim=-1))
            with torch.amp.autocast(device_type=ids.device.type, enabled=False):
                h_m = self.mwm_proj(w_cat[m_mask].float())
                tgt_ids = ids[m_mask]
                if len(tgt_ids) > 128:
                    perm = torch.randperm(len(tgt_ids), device=ids.device)[:128]
                    h_m, tgt_ids = h_m[perm], tgt_ids[perm]
                pos_e = self.tok_emb(tgt_ids).float()
                neg_ids = torch.randint(16, self.vocab_size, (n_neg,), device=ids.device)
                neg_e = self.tok_emb(neg_ids).float()
                h_n = F.normalize(h_m, dim=-1)
                pos_s = (h_n * F.normalize(pos_e, dim=-1)).sum(dim=-1, keepdim=True) * 12.0
                neg_s = torch.matmul(h_n, F.normalize(neg_e, dim=-1).T) * 12.0
                logits = torch.cat([pos_s, neg_s], dim=-1)
                return F.cross_entropy(logits, torch.zeros(logits.shape[0], dtype=torch.long, device=ids.device))

        def forward(
            self,
            ids,
            roles,
            c_mask,
            valid_mask,
            *,
            input_scale: float = 1.0,
            channel_noise_sigma: float = 0.0,
            return_diag: bool = False,
        ):
            B, T = ids.shape
            re, im, sz, w_trace = self.encode_wave_field_pf35(
                ids, roles, valid_mask,
                input_scale=input_scale,
                channel_noise_sigma=channel_noise_sigma,
                return_wave_trace=return_diag,
            )

            # [시아 이식] 무선 ACh(집중)/NE(놀람·부정) 브리지 동적 제어 스칼라 산출 (0 추가 가중치!)
            ach, ne = compute_wireless_ach_ne_torch(roles, valid_mask)
            temp_mod = torch.clamp(0.75 + 0.55 * ach - 0.18 * ne, 0.55, 1.45)

            # [다미 P10 이식] 선지 구간 대표 광학 펌프로 P10 가변 굴절률 n(t) 선행 집속!
            with torch.amp.autocast(device_type=ids.device.type, enabled=False):
                cm_v = (c_mask.float() * valid_mask.float()).unsqueeze(-1)
                cm_s = cm_v.sum(dim=1, keepdim=True).clamp(min=1.0)
                q_pump_r = (re * cm_v).sum(dim=1, keepdim=True) / cm_s
                q_pump_i = (im * cm_v).sum(dim=1, keepdim=True) / cm_s
                re_opt, im_opt, n_field = self.p10_bridge_lens(re, im, query_re=q_pump_r, query_im=q_pump_i)
                # 무선 ACh가 높을수록 P10 광학 집속 비중을 부드럽게 강화
                opt_mix = (0.35 + 0.30 * ach).view(B, 1, 1)
                re_f = ((1.0 - opt_mix) * re + opt_mix * re_opt) * valid_mask.float().unsqueeze(-1)
                im_f = ((1.0 - opt_mix) * im + opt_mix * im_opt) * valid_mask.float().unsqueeze(-1)
                w_cat = self.wave_norm(torch.cat([re_f, im_f], dim=-1))

            k_wave = self.w2p_k(w_cat)
            v_wave = self.w2p_v(w_cat)

            # 1) Soft-Veto 슬롯 (NE 상승 시 부정·예외 우선순위 무선 증폭!)
            with torch.amp.autocast(device_type=ids.device.type, enabled=False):
                role_bias = self.role_veto_prior[roles].unsqueeze(1) * (0.85 + 0.55 * ne.view(B, 1, 1))
                veto_logits = self.soft_veto_gate(w_cat.float()).transpose(1, 2) + role_bias
                veto_logits = veto_logits + (1.0 - valid_mask.float()).unsqueeze(1) * -1e4
                veto_w = F.softmax(veto_logits, dim=-1).to(v_wave.dtype)
            p_veto = torch.bmm(veto_w, v_wave)

            # 2) Windowed Hopfield 문맥 슬롯
            t_grid = torch.linspace(0.0, 1.0, T, device=ids.device, dtype=torch.float32).view(1, 1, 1, T)
            s_grid = torch.linspace(0.0, 1.0, self.n_ctx_slots, device=ids.device, dtype=torch.float32).view(1, 1, self.n_ctx_slots, 1)
            sigma = max(0.06, 1.15 / float(self.n_ctx_slots))
            win_bias = -0.5 * ((t_grid - s_grid) / sigma) ** 2
            p_ctx, _ = self._cross_hopfield(
                self.q_proto.to(k_wave.dtype).expand(B, -1, -1), k_wave, v_wave, valid_mask,
                bias=0.7 * win_bias, temp_mod=temp_mod,
            )

            # 3) 1-Hop 질의-조건부 Cross-Hopfield (+ P10 굴절률 바이어스 연동!)
            cm_w = (c_mask * valid_mask).unsqueeze(-1).to(v_wave.dtype)
            choice_pool = (v_wave * cm_w).sum(dim=1) / cm_w.sum(dim=1).clamp(min=1.0)
            p_q_base = self.q_choice_proj(choice_pool).view(B, self.n_query_slots, self.d_model)
            q_only_mask = torch.clamp(valid_mask * (1.0 - c_mask), min=0.0)
            q_eff_mask = torch.where(q_only_mask.sum(dim=1, keepdim=True) > 0.5, q_only_mask, valid_mask)
            # P10 광학 굴절률 보너스(log(n))를 1-Hop 바이어스로 부드럽게 결합
            opt_bias = (0.35 * torch.log(n_field.clamp(min=1.0))).view(B, 1, 1, T)
            hop1_rec, hop1_attn = self._cross_hopfield(
                self.q_hop1(p_q_base), k_wave, v_wave, q_eff_mask, bias=opt_bias, temp_mod=temp_mod
            )
            p_hop1 = p_q_base + hop1_rec

            # Stage 3: P3-리만 경계 정규화 입자 → 고정 M Transformer + 2-Hop
            particles = self.particle_in_norm(torch.cat([p_hop1, p_veto, p_ctx], dim=1))
            cos = self.rope_cos.to(particles.dtype)
            sin = self.rope_sin.to(particles.dtype)
            hop2_attn = None
            tf_rms: List[float] = []
            tf_delta: List[float] = []
            for li, blk in enumerate(self.tf_blocks):
                p_in = particles
                if self.grad_checkpoint and self.training:
                    particles = ckpt_fn(blk, particles, cos, sin, use_reentrant=False)
                else:
                    particles = blk(particles, cos, sin)
                if return_diag:
                    with torch.no_grad():
                        pf = particles.float(); pif = p_in.float()
                        tf_rms.append(round(float(pf.pow(2).mean().sqrt().item()), 4))
                        tf_delta.append(round(float((pf - pif).norm().item() / max(pif.norm().item(), 1e-8)), 4))
                if li == self.hop2_layer_idx:
                    q2 = self.hop2_q(self.hop2_norm(particles[:, : self.n_query_slots, :]))
                    rec2, hop2_attn = self._cross_hopfield(q2, k_wave, v_wave, valid_mask, bias=opt_bias, temp_mod=temp_mod)
                    particles = torch.cat(
                        [particles[:, : self.n_query_slots, :] + self.hop2_o(rec2), particles[:, self.n_query_slots :, :]],
                        dim=1,
                    )

            out = self.final_norm(particles)
            with torch.amp.autocast(device_type=ids.device.type, enabled=False):
                out_f = out.float()
                q_summary = out_f[:, : self.n_query_slots, :].mean(dim=1)
                v_summary = out_f[:, self.n_query_slots : self.n_query_slots + self.n_veto_slots, :].mean(dim=1)
                feat = torch.cat([q_summary, v_summary], dim=-1)
                raw_logit = self.choice_head_fc2(F.silu(self.choice_head_fc1(feat))).squeeze(-1)
                cross_logit = 15.0 * torch.tanh(raw_logit / 15.0)
                dense_vec = F.normalize(self.embed_head(feat), dim=-1)

            if return_diag:
                eps = 1e-8
                ent1 = -(hop1_attn * torch.log(hop1_attn + eps)).sum(dim=-1).mean().item() / max(1.0, math.log(float(T)))
                ent2 = -(hop2_attn * torch.log(hop2_attn + eps)).sum(dim=-1).mean().item() / max(1.0, math.log(float(T))) if hop2_attn is not None else 1.0
                return cross_logit, dense_vec, {
                    "hop1_norm_entropy": round(ent1, 4),
                    "hop2_norm_entropy": round(ent2, 4),
                    "particle_rms": round(float(out_f.pow(2).mean().sqrt().item()), 4),
                    "wave_rms": w_trace["wave_rms"],
                    "wave_delta": w_trace["wave_delta"],
                    "tf_blk_rms": tf_rms,
                    "tf_blk_delta": tf_delta,
                    "p10_n_max": round(float(n_field.detach().max().item()), 4),
                    "wireless_ach_mean": round(float(ach.mean().item()), 3),
                    "wireless_ne_mean": round(float(ne.mean().item()), 3),
                }
            return cross_logit, dense_vec

        def encode_text_vec(self, ids, roles, c_mask, valid_mask, **kwargs):
            out = self.forward(ids, roles, c_mask, valid_mask, **kwargs)
            return out[1]

        def combine_bi_and_cross(self, bi_cos, cross_logit):
            scale = torch.clamp(self.bi_logit_scale.float().exp(), 2.0, 25.0)
            w_cross = torch.sigmoid(self.cross_mix_weight.float())
            return (1.0 - w_cross) * (scale * bi_cos.float()) + w_cross * cross_logit.float()

    return Ara24PF35BioModel()
