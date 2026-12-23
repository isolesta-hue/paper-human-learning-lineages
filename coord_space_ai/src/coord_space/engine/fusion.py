"""v2.2 상위 층위 통합 규칙 (MetaFusionRule): 기판별 독립 판단(로짓·확신도·마진) 기반 5종 통합.

v2.1 대비 핵심 개선:
  - 두 기판(4D 시공간 물리 || 임베딩 차분)이 먼저 각자 독립적인 판단 로짓(logits_phys, logits_emb)을 내고,
    실제 확률 분포에서 계산한 객관적 확신도(1 - 정규화 엔트로피)와 top1-top2 마진을 상위 통합기에 제공한다.
  - 5가지 상위 통합 규칙:
      1) sum            : 학습 가중 합산
      2) mul            : PoE(Product of Experts, 공통 로짓 공간 합산 = 확률 곱연산 AND 교차) + 정렬 잔차
      3) concat_pattern : 두 기판 출력·차이·과정 지문·실제 확신도를 한 줄로 나열해 패턴 인식
      4) verify_gate    : 진정한 Lean식 검증 통과 게이트 (실제 확신도·마진·일관성으로 검증된 기판 우선 통과)
      5) meta_wave_rule : 상위 층위 파동 공명·간섭 + 검증 가중 PoE 로짓 공명 통합
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _logit_confidence_stats(logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """독립 출력 로짓에서 확률 분포, 정규화 확신도(1 - H/log C), top1-top2 마진을 계산한다."""
    C = logits.size(-1)
    probs = torch.softmax(logits, dim=-1)
    log_p = torch.log(probs.clamp(min=1e-8))
    ent = -(probs * log_p).sum(dim=-1, keepdim=True)
    max_ent = max(1e-4, math.log(max(2, C)))
    conf = (1.0 - ent / max_ent).clamp(0.0, 1.0)
    if C >= 2:
        top2 = torch.topk(probs, k=2, dim=-1).values
        margin = (top2[:, 0:1] - top2[:, 1:2]).clamp(0.0, 1.0)
    else:
        margin = torch.ones_like(conf)
    return probs, conf, margin


class MetaFusionRule(nn.Module):
    """6종 상위 층위 통합 규칙 (Helix v3.1 기본값: 블로그 #156 응답 곡선 기반 초경량 Utility-PoE)."""

    VALID_MODES = ("sum", "mul", "concat_pattern", "verify_gate", "utility_poe", "meta_wave_rule")

    def __init__(
        self,
        d_h: int = 64,
        fp_phys_dim: int = 14,
        fp_emb_dim: int = 4,
        ver_dim: int = 4,
        mode: str = "utility_poe",
    ) -> None:
        super().__init__()
        if mode not in self.VALID_MODES:
            raise ValueError(f"fusion mode는 {self.VALID_MODES} 중 하나여야 합니다: {mode}")
        self.d_h = d_h
        self.mode = mode

        self.sum_logits = nn.Parameter(torch.zeros(2))
        self.out_norm = nn.LayerNorm(d_h)

        if mode == "utility_poe":
            # 블로그 #156 유틸리티 AI (Dave Mark & Kevin Dill):
            # 무거운 17k MLP를 삭제하고, 객관적 확신도(conf)·마진(margin)의 단조 응답 곡선(총 7개 스칼라!)만 사용
            self.util_a = nn.Parameter(torch.tensor([1.5, 1.5]))   # conf 기울기 (softplus > 0)
            self.util_b = nn.Parameter(torch.tensor([1.5, 1.5]))   # margin 기울기 (softplus > 0)
            self.util_c = nn.Parameter(torch.tensor([0.0, 0.0]))   # 기판별 기본 오프셋
            self.util_temp = nn.Parameter(torch.tensor(1.0))       # 경쟁 온도

        if mode == "mul":
            self.mul_proj = nn.Sequential(
                nn.Linear(d_h, d_h),
                nn.GELU(),
                nn.LayerNorm(d_h),
            )

        if mode == "concat_pattern":
            # [z_phys, z_emb, |diff|, prod, fp_phys, fp_emb, conf_p, marg_p, conf_e, marg_e, prob_agree]
            in_cat = d_h * 4 + fp_phys_dim + fp_emb_dim + 5
            self.pattern_net = nn.Sequential(
                nn.Linear(in_cat, d_h * 2),
                nn.GELU(),
                nn.LayerNorm(d_h * 2),
                nn.Linear(d_h * 2, d_h),
            )

        if mode in ("verify_gate", "meta_wave_rule"):
            # 각 기판 검증기: [z_k, fp_k, v_k, conf_k, margin_k] -> 실제 출력 확신도까지 직접 검사!
            self.ver_phys = nn.Sequential(
                nn.Linear(d_h + fp_phys_dim + ver_dim + 2, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )
            self.ver_emb = nn.Sequential(
                nn.Linear(d_h + fp_emb_dim + ver_dim + 2, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )
            self.conflict_proj = nn.Linear(d_h * 2, d_h)

        if mode == "meta_wave_rule":
            self.d_w = 16
            self.phase_phys = nn.Linear(d_h + fp_phys_dim + 2, self.d_w)
            self.phase_emb = nn.Linear(d_h + fp_emb_dim + 2, self.d_w)
            self.meta_refine = nn.Sequential(
                nn.Linear(d_h * 2 + fp_phys_dim + fp_emb_dim + 5, d_h),
                nn.GELU(),
                nn.LayerNorm(d_h),
                nn.Linear(d_h, d_h),
            )

    def forward(
        self,
        z_phys: Optional[torch.Tensor],
        fp_phys: Optional[torch.Tensor],
        v_phys: Optional[torch.Tensor],
        logits_phys: Optional[torch.Tensor],
        z_emb: Optional[torch.Tensor],
        fp_emb: Optional[torch.Tensor],
        v_emb: Optional[torch.Tensor],
        logits_emb: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], float, Dict[str, torch.Tensor]]:
        """반환: (fused_valence, poe_logits_or_None, poe_weight, diag)."""
        if z_phys is not None and z_emb is None:
            zero = z_phys.new_zeros(z_phys.size(0), 1)
            return (
                self.out_norm(z_phys),
                logits_phys,
                0.0,
                {"trust_phys": torch.ones_like(zero), "trust_emb": zero, "wave_agree": zero},
            )
        if z_emb is not None and z_phys is None:
            zero = z_emb.new_zeros(z_emb.size(0), 1)
            return (
                self.out_norm(z_emb),
                logits_emb,
                0.0,
                {"trust_phys": zero, "trust_emb": torch.ones_like(zero), "wave_agree": zero},
            )

        assert z_phys is not None and z_emb is not None
        assert fp_phys is not None and fp_emb is not None
        assert v_phys is not None and v_emb is not None
        assert logits_phys is not None and logits_emb is not None

        B = z_phys.size(0)
        cos_agree = F.cosine_similarity(z_phys, z_emb, dim=-1).unsqueeze(-1)

        # 두 기판 실제 독립 판단의 확률·확신도·마진·판단 일치도 계산
        p_phys, conf_p, marg_p = _logit_confidence_stats(logits_phys)
        p_emb, conf_e, marg_e = _logit_confidence_stats(logits_emb)
        prob_agree = (p_phys * p_emb).sum(dim=-1, keepdim=True)  # (B, 1) in [0, 1]

        if self.mode == "sum":
            w = torch.softmax(self.sum_logits, dim=0)
            fused = self.out_norm(w[0] * z_phys + w[1] * z_emb)
            poe = w[0] * logits_phys + w[1] * logits_emb
            return fused, poe, 0.50, {
                "trust_phys": w[0].expand(B, 1),
                "trust_emb": w[1].expand(B, 1),
                "wave_agree": cos_agree,
            }

        if self.mode == "utility_poe":
            # 블로그 #156 Utility AI: 두 기판의 내부 벡터를 억지로 섞지 않고(Spore 분리 원칙),
            # 객관적 확신도·마진의 단조 응답 곡선(0~1 효용)으로 독립 로짓을 직접 가중 통합 -> D91 막힘 급감!
            a = F.softplus(self.util_a)
            b = F.softplus(self.util_b)
            u_phys = a[0] * conf_p + b[0] * marg_p + self.util_c[0]
            u_emb = a[1] * conf_e + b[1] * marg_e + self.util_c[1]
            temp = self.util_temp.clamp(0.4, 2.5)
            raw_w = torch.softmax(torch.cat([u_phys, u_emb], dim=-1) / temp, dim=-1)
            # 비굶주림 하한 [0.15, 0.85]: 초반 한쪽 쏠림 차단 + 확실한 기판에 최대 85% 권한 부여
            t_phys = 0.15 + 0.70 * raw_w[:, 0:1]
            t_emb = 1.0 - t_phys
            poe = t_phys * logits_phys + t_emb * logits_emb
            fused = self.out_norm(t_phys * z_phys + t_emb * z_emb)
            return fused, poe, 0.85, {
                "trust_phys": t_phys,
                "trust_emb": t_emb,
                "wave_agree": prob_agree,
            }

        if self.mode == "mul":
            # PoE (Product of Experts): 공통 클래스 로그 확률 합산 = 확률 곱연산 AND 교차 검증!
            inter = self.mul_proj(z_phys * z_emb)
            fused = self.out_norm(0.5 * (z_phys + z_emb) + 0.5 * inter)
            poe = 0.5 * (logits_phys + logits_emb)
            half = z_phys.new_full((B, 1), 0.5)
            return fused, poe, 0.5, {"trust_phys": half, "trust_emb": half, "wave_agree": prob_agree}

        if self.mode == "concat_pattern":
            row = torch.cat(
                [
                    z_phys,
                    z_emb,
                    (z_phys - z_emb).abs(),
                    z_phys * z_emb,
                    fp_phys,
                    fp_emb,
                    conf_p,
                    marg_p,
                    conf_e,
                    marg_e,
                    prob_agree,
                ],
                dim=-1,
            )
            fused = self.out_norm(self.pattern_net(row) + 0.5 * (z_phys + z_emb))
            half = z_phys.new_full((B, 1), 0.5)
            return fused, None, 0.0, {"trust_phys": half, "trust_emb": half, "wave_agree": prob_agree}

        # 실제 출력 확신도·마진 + 과정 지문 + 내부 일관성을 함께 검사하는 Lean식 검증기
        s_phys = self.ver_phys(torch.cat([z_phys, fp_phys, v_phys, conf_p, marg_p], dim=-1))
        s_emb = self.ver_emb(torch.cat([z_emb, fp_emb, v_emb, conf_e, marg_e], dim=-1))
        # 부드러운 온도(1.5)로 극단적 조기 쏠림 완화 + 객관적 확신도 직접 반영
        s_phys_cal = s_phys + 1.0 * (conf_p + marg_p)
        s_emb_cal = s_emb + 1.0 * (conf_e + marg_e)

        a_phys = torch.sigmoid(s_phys_cal)
        a_emb = torch.sigmoid(s_emb_cal)
        raw_trust = torch.softmax(torch.cat([s_phys_cal, s_emb_cal], dim=-1) / 1.5, dim=-1)
        # Helix v3.0 신뢰 하한 (0.12 ~ 0.88): 저학습/초반 구간에서 한 기판이 0.008로 굶주리는 현상 원천 차단!
        t_phys = 0.12 + 0.76 * raw_trust[:, 0:1]
        t_emb = 1.0 - t_phys
        verified_poe = t_phys * logits_phys + t_emb * logits_emb

        if self.mode == "verify_gate":
            passed = t_phys * z_phys + t_emb * z_emb
            conflict = self.conflict_proj(torch.cat([z_phys - z_emb, z_phys * z_emb], dim=-1))
            disagree = (1.0 - prob_agree).clamp(0.0, 1.0)
            fused = self.out_norm(passed + 0.35 * disagree * conflict)
            return fused, verified_poe, 0.45, {
                "trust_phys": t_phys,
                "trust_emb": t_emb,
                "wave_agree": prob_agree,
            }

        # 5) meta_wave_rule: 상위 층위 파동 공명·간섭 + 검증 가중 PoE 로짓 통합
        th_phys = torch.tanh(self.phase_phys(torch.cat([z_phys, fp_phys, conf_p, marg_p], dim=-1))) * 3.14159265
        th_emb = torch.tanh(self.phase_emb(torch.cat([z_emb, fp_emb, conf_e, marg_e], dim=-1))) * 3.14159265
        wave_agree = torch.cos(th_phys - th_emb).mean(dim=-1, keepdim=True)

        constructive = F.relu(wave_agree)
        destructive = F.relu(-wave_agree)

        amp_sum = (a_phys + a_emb).clamp(min=1e-4)
        base_wave = (a_phys * z_phys + a_emb * z_emb) / amp_sum
        resolved_wave = base_wave * (1.0 + 0.35 * constructive) + destructive * (
            t_phys * z_phys + t_emb * z_emb - base_wave
        )

        conflict_vec = self.conflict_proj(torch.cat([z_phys - z_emb, z_phys * z_emb], dim=-1))
        meta_stats = torch.cat([a_phys, a_emb, wave_agree, cos_agree, prob_agree], dim=-1)  # (B, 5)
        meta_delta = self.meta_refine(
            torch.cat([resolved_wave, conflict_vec, fp_phys, fp_emb, meta_stats], dim=-1)
        )
        fused = self.out_norm(resolved_wave + 0.45 * meta_delta)
        return fused, verified_poe, 0.40, {
            "trust_phys": t_phys,
            "trust_emb": t_emb,
            "wave_agree": wave_agree,
        }
