"""Stage M0a(자모 쿼크 기억 지도) + Stage M0b(조합 단어 자기복원 기억 지도) + Layer 1 Micro 조립기.

v2.1 핵심 개선 (v2.0 실험에서 드러난 '북쪽/남쪽 초반 뭉개짐' 근본 해결):
  - Stage M0a: 100종 낱개 자모·기호 쿼크를 100% 자기복원 학습 후 동결(파국적 망각 차단).
  - Stage M0b (정답 라벨 0% 사용, 순수 자기지도 기억 지도):
      학습 코퍼스의 고유 단어(예: '북쪽', '남쪽', '고양이가', '고양이를')를 JamoQuarkComposer에 통과시켜
      만든 단어 원자 h_atom에서 다시 원래 각 음절의 (초·중·종) 자모 슬롯을 100% 복원하도록
      사전 지도 학습 + 단어 간 직교 분리를 부여한다.
      -> 에포크 1부터 모든 단어가 또렷이 분리되면서도 미경험 한국어 단어 일반화 능력을 그대로 유지!
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..jamo import NUM_QUARKS, build_topographic_quark_coords


class JamoQuarkMemory(nn.Module):
    """Stage M0a: 비랜덤 감각 지형(훈민정음 조음·수직선) 기반 한국어 자모 쿼크 영구 기억 사전."""

    def __init__(
        self,
        num_quarks: int = NUM_QUARKS,
        d_q: int = 24,
        topographic_init: bool = True,
    ) -> None:
        super().__init__()
        self.num_quarks = num_quarks
        self.d_q = d_q
        self.topographic_init = topographic_init
        self.quark_emb = nn.Embedding(num_quarks, d_q, padding_idx=0)
        self.recall_head = nn.Linear(d_q, num_quarks)
        self.stage_m0_done: bool = False
        self.last_m0_recall: float = 0.0

        if topographic_init and num_quarks == NUM_QUARKS and d_q >= 20:
            topo = torch.tensor(build_topographic_quark_coords(d_q), dtype=torch.float32)
            self.register_buffer("topo_anchor", topo)
            with torch.no_grad():
                self.quark_emb.weight.copy_(topo)
                self.quark_emb.weight[0].zero_()
        else:
            self.register_buffer("topo_anchor", torch.zeros(num_quarks, d_q))
            with torch.no_grad():
                nn.init.normal_(self.quark_emb.weight, mean=0.0, std=1.0 / math.sqrt(d_q))
                self.quark_emb.weight[0].zero_()
                norms = self.quark_emb.weight[1:].norm(dim=-1, keepdim=True).clamp(min=1e-6)
                self.quark_emb.weight[1:].div_(norms)

    def forward(self, quark_ids: torch.Tensor) -> torch.Tensor:
        return self.quark_emb(quark_ids)

    def run_stage_m0(
        self,
        device: torch.device,
        steps: int = 250,
        lr: float = 3e-2,
        freeze_after: bool = True,
    ) -> Dict[str, float]:
        """Stage M0a 기억 지도: 모든 활성 쿼크(1..num_quarks-1)의 100% 자기복원 학습."""
        self.to(device)
        self.quark_emb.weight.requires_grad_(True)
        for p in self.recall_head.parameters():
            p.requires_grad_(True)

        active_ids = torch.arange(1, self.num_quarks, device=device, dtype=torch.long)
        opt = torch.optim.Adam([self.quark_emb.weight, *self.recall_head.parameters()], lr=lr)

        final_loss = 0.0
        final_acc = 0.0
        for _ in range(steps):
            opt.zero_grad()
            emb = self.quark_emb(active_ids)
            logits = self.recall_head(emb)
            ce_loss = F.cross_entropy(logits, active_ids)

            emb_norm = F.normalize(emb, dim=-1, eps=1e-6)
            gram = torch.matmul(emb_norm, emb_norm.t())
            eye = torch.eye(gram.size(0), device=device)
            sep_loss = ((gram - eye) ** 2).mean()
            norm_loss = ((emb.norm(dim=-1) - 1.0) ** 2).mean()
            # Helix v3.1 (병목 ② 해결): 훈민정음/수직선 좌표는 Step-0 초기 지형으로만 부여하고
            # Stage M0a 중에는 피질 측면 억제(sep_loss)가 자음을 날카롭게 직교 분리하도록 구속 해제!
            loss = ce_loss + 0.35 * sep_loss + 0.1 * norm_loss
            loss.backward()
            opt.step()

            with torch.no_grad():
                self.quark_emb.weight[0].zero_()
                preds = logits.argmax(dim=-1)
                final_acc = float((preds == active_ids).float().mean().item())
                final_loss = float(loss.item())

            if final_acc >= 1.0 and ce_loss.item() < 0.02:
                break

        if freeze_after:
            self.quark_emb.weight.requires_grad_(False)
            for p in self.recall_head.parameters():
                p.requires_grad_(False)

        self.stage_m0_done = True
        self.last_m0_recall = final_acc
        return {"m0a_quark_recall": round(final_acc, 4), "m0a_loss": round(final_loss, 4)}


class JamoQuarkComposer(nn.Module):
    """Layer 1 Micro 좌표계: 방향성 3-쿼크(초·중·종) -> 음절 강입자 -> 단어 원자 조립기 + Stage M0b."""

    def __init__(
        self,
        quark_memory: JamoQuarkMemory,
        d_h: int = 64,
        d_micro: int = 32,
        max_syllables: int = 6,
        micro_steps: int = 2,
    ) -> None:
        super().__init__()
        self.quark_memory = quark_memory
        self.d_q = quark_memory.d_q
        self.d_micro = d_micro
        self.d_h = d_h
        self.max_syllables = max_syllables
        self.micro_steps = micro_steps

        self.hadron_fuse = nn.Sequential(
            nn.Linear(self.d_q * 3 + 3, d_micro),
            nn.GELU(),
            nn.LayerNorm(d_micro),
            nn.Linear(d_micro, d_micro),
        )
        self.syl_pos_emb = nn.Embedding(max_syllables, d_micro)

        self.micro_q = nn.Linear(d_micro, d_micro)
        self.micro_k = nn.Linear(d_micro, d_micro)
        self.micro_v = nn.Linear(d_micro, d_micro)
        self.dir_bias = nn.Parameter(torch.tensor([0.35, -0.15]))
        self.log_strong_range = nn.Parameter(torch.tensor(math.log(1.8)))
        self.micro_norm = nn.LayerNorm(d_micro)
        self.micro_ffn = nn.Sequential(
            nn.Linear(d_micro, d_micro * 2),
            nn.GELU(),
            nn.Linear(d_micro * 2, d_micro),
        )

        self.pool_score = nn.Linear(d_micro, 1)
        self.to_atom = nn.Sequential(
            nn.Linear(d_micro * 3 + 1, d_h),
            nn.GELU(),
            nn.LayerNorm(d_h),
        )

        # Stage M0b 전용 보조 자모 슬롯 복원기 (M0b 종료 후 즉시 동결 -> 본 과제 학습 파라미터 0!)
        self._m0b_slot_emb = nn.Parameter(torch.randn(max_syllables * 3, d_h) * (1.0 / math.sqrt(d_h)))
        self._m0b_slot_head = nn.Linear(d_h, quark_memory.num_quarks)
        self._m0b_slot_emb.requires_grad_(False)
        for p in self._m0b_slot_head.parameters():
            p.requires_grad_(False)

    def forward(self, jamo_ids: torch.Tensor) -> torch.Tensor:
        """jamo_ids: (B, N, S, 3) -> word_atoms: (B, N, d_h)."""
        B, N, S, _ = jamo_ids.shape
        device = jamo_ids.device

        syl_valid = (jamo_ids != 0).any(dim=-1)
        word_valid = syl_valid.any(dim=-1)

        q_cho = self.quark_memory(jamo_ids[..., 0])
        q_jung = self.quark_memory(jamo_ids[..., 1])
        q_jong = self.quark_memory(jamo_ids[..., 2])
        slot_flags = (jamo_ids != 0).float()

        hadron_in = torch.cat([q_cho, q_jung, q_jong, slot_flags], dim=-1)
        pos_idx = torch.arange(S, device=device).view(1, 1, S)
        x = self.hadron_fuse(hadron_in) + self.syl_pos_emb(pos_idx)
        x = x * syl_valid.unsqueeze(-1).float()

        BN = B * N
        xm = x.view(BN, S, self.d_micro)
        sm = syl_valid.view(BN, S)
        sm_f = sm.unsqueeze(-1).float()

        s_coords = torch.arange(S, device=device, dtype=torch.float32)
        diff = s_coords.unsqueeze(1) - s_coords.unsqueeze(0)
        abs_dist = diff.abs()
        r_strong = torch.exp(self.log_strong_range).clamp(0.5, 6.0)
        strong_kernel = torch.exp(-abs_dist / r_strong)
        dir_mod = (
            self.dir_bias[0] * (diff > 0).float()
            + self.dir_bias[1] * (diff < 0).float()
        )
        pair_m = sm.unsqueeze(2) & sm.unsqueeze(1)

        for _ in range(self.micro_steps):
            q = self.micro_q(xm)
            k = self.micro_k(xm)
            v = self.micro_v(xm)
            scores = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.d_micro)
            scores = scores * strong_kernel.unsqueeze(0) + dir_mod.unsqueeze(0)
            scores = scores.masked_fill(~pair_m, -1e4)
            attn = torch.softmax(scores, dim=-1) * pair_m.float()
            msg = torch.bmm(attn, v)
            xm = self.micro_norm(xm + 0.5 * msg * sm_f)
            xm = self.micro_norm(xm + 0.35 * self.micro_ffn(xm) * sm_f)

        pool_logits = self.pool_score(xm).squeeze(-1).masked_fill(~sm, -1e4)
        pool_w = torch.softmax(pool_logits, dim=-1) * sm.float()
        attn_pool = torch.bmm(pool_w.unsqueeze(1), xm).squeeze(1)

        first_syl = xm[:, 0, :]
        n_syl = sm.long().sum(dim=1)
        last_idx = (n_syl - 1).clamp(min=0)
        last_syl = xm[torch.arange(BN, device=device), last_idx]
        len_feat = (n_syl.float() / float(self.max_syllables)).unsqueeze(-1)

        atom = self.to_atom(torch.cat([attn_pool, first_syl, last_syl, len_feat], dim=-1))
        atom = atom.view(B, N, self.d_h) * word_valid.unsqueeze(-1).float()
        return atom

    def run_stage_m0b_words(
        self,
        unique_jamo_ids: torch.Tensor,
        device: torch.device,
        steps: int = 220,
        lr: float = 1e-2,
        n_babble: int = 64,
        freeze_after: bool = False,
    ) -> Dict[str, float]:
        """Stage M0b: 조합 단어 + 한국어 음절 옹알이(Babbling) 자기지도 직교 기억 지도 (정답 라벨 0%).

        unique_jamo_ids: (W, S, 3) 학습 어휘의 고유 단어 자모 슬롯 텐서.
        n_babble: 매 스텝 한글 자모 알파벳(초성 1..19, 중성 31..51, 종성 0/1..19)에서 무작위 생성하는
                  2~3음절 옹알이 단어 수 -> 학습에 한 번도 안 나온 신조어 전체 공간까지 등방 직교화!
        """
        self.to(device)
        jamo_w = unique_jamo_ids.to(device)  # (W, S, 3)
        W, S, _ = jamo_w.shape
        if W == 0:
            return {"m0b_word_recall": 1.0, "m0b_word_exact": 1.0, "m0b_n_words": 0}

        # 보조 슬롯 복원기 일시 활성화
        self._m0b_slot_emb.requires_grad_(True)
        for p in self._m0b_slot_head.parameters():
            p.requires_grad_(True)

        composer_params = [
            p for name, p in self.named_parameters()
            if p.requires_grad and not name.startswith("quark_memory.")
        ]
        opt = torch.optim.Adam(composer_params, lr=lr)
        corpus_targets = jamo_w.view(W, S * 3)  # (W, 18)

        gen = torch.Generator(device=device)
        gen.manual_seed(2026051)

        def _sample_korean_babble(n_b: int) -> torch.Tensor:
            """순수 한글 음절 알파벳 기반 2~3음절 옹알이 자모 텐서 생성 (테스트 어휘 0% 참조!)."""
            bab = torch.zeros((n_b, S, 3), device=device, dtype=torch.long)
            n_syl = torch.randint(2, min(4, S + 1), (n_b,), generator=gen, device=device)
            cho = torch.randint(1, 20, (n_b, S), generator=gen, device=device)
            jung = torch.randint(31, 52, (n_b, S), generator=gen, device=device)
            has_coda = torch.rand((n_b, S), generator=gen, device=device) < 0.35
            coda = torch.randint(1, 20, (n_b, S), generator=gen, device=device) * has_coda.long()
            pos = torch.arange(S, device=device).unsqueeze(0)
            m = pos < n_syl.unsqueeze(1)
            bab[..., 0] = cho * m.long()
            bab[..., 1] = jung * m.long()
            bab[..., 2] = coda * m.long()
            return bab

        slot_acc = 0.0
        exact_acc = 0.0
        babble_acc = 0.0
        for step_i in range(steps):
            opt.zero_grad()
            if n_babble > 0:
                bab_j = _sample_korean_babble(n_babble)
                all_j = torch.cat([jamo_w, bab_j], dim=0)
            else:
                all_j = jamo_w
            N_tot = all_j.size(0)
            targets = all_j.view(N_tot, S * 3)

            atoms = self.forward(all_j.unsqueeze(0)).squeeze(0)  # (N_tot, d_h)
            slot_h = F.gelu(atoms.unsqueeze(1) + self._m0b_slot_emb.unsqueeze(0))
            logits = self._m0b_slot_head(slot_h)
            recon_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

            # 전체 한국어 음절 공간의 등방 직교 분산 + 공통 평균 방향(Anisotropy) 제거!
            a_norm = F.normalize(atoms, dim=-1, eps=1e-6)
            gram = torch.matmul(a_norm, a_norm.t())
            eye = torch.eye(N_tot, device=device)
            sep_loss = ((gram - eye) ** 2).mean()
            iso_mean_loss = a_norm.mean(dim=0).pow(2).mean()

            loss = recon_loss + 0.65 * sep_loss + 0.35 * iso_mean_loss
            loss.backward()
            opt.step()

            with torch.no_grad():
                preds = logits.argmax(dim=-1)  # (N_tot, 18)
                c_preds = preds[:W]
                slot_acc = float((c_preds == corpus_targets).float().mean().item())
                exact_acc = float((c_preds == corpus_targets).all(dim=-1).float().mean().item())
                if n_babble > 0:
                    babble_acc = float((preds[W:] == targets[W:]).float().mean().item())
            min_steps = 140 if n_babble > 0 else 40
            if step_i >= min_steps and exact_acc >= 0.999 and (n_babble == 0 or babble_acc >= 0.97) and recon_loss.item() < 0.04:
                break

        # 보조 슬롯 복원기 즉시 동결 (본 과제 학습 파라미터·연산량 0)
        self._m0b_slot_emb.requires_grad_(False)
        for p in self._m0b_slot_head.parameters():
            p.requires_grad_(False)

        if freeze_after:
            for p in composer_params:
                p.requires_grad_(False)

        return {
            "m0b_word_recall": round(slot_acc, 4),
            "m0b_word_exact": round(exact_acc, 4),
            "m0b_babble_recall": round(babble_acc, 4),
            "m0b_n_words": W,
        }
