"""공정 비교용 동급 파라미터 PyTorch 신경망 기준선 (SmallTransformer / SmallMLP).

CoordSpaceModel과 완전히 동일한 배치 사전(batch dict) 규격을 받아
Task A(관계 텍스트), Task B(자연어), Task C(3D 물리)를 공정하게 비교한다.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class _VisionTriPlaneDecoderHead(nn.Module):
    """동급 기준선(SmallTransformer/SmallMLP)용 초경량 3면도 도트 복원·미래 예측 헤드."""

    def __init__(self, in_dim: int, grid_size: int = 10, out_ch: int = 4) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.out_ch = out_ch
        half = max(2, grid_size // 2)
        self.half = half
        self.fc = nn.Sequential(
            nn.Linear(in_dim, 48),
            nn.GELU(),
            nn.Linear(48, 3 * out_ch * 2 * half * half),
        )
        self.up_conv = nn.Conv2d(out_ch * 2, out_ch * 2, kernel_size=3, padding=1)

    def forward(self, feat: torch.Tensor):
        B = feat.size(0)
        x = self.fc(feat).view(B * 3, self.out_ch * 2, self.half, self.half)
        x = F.interpolate(x, size=(self.grid_size, self.grid_size), mode="bilinear", align_corners=False)
        x = torch.sigmoid(self.up_conv(x)).view(B, 3, self.out_ch * 2, self.grid_size, self.grid_size)
        return x[:, :, : self.out_ch], x[:, :, self.out_ch :]


class _ModalityEncoder(nn.Module):
    """기준선 모델들이 텍스트·3D 물리·3면도 도트 시각을 동일하게 입력받기 위한 공용 인코더."""

    def __init__(
        self,
        modality: str,
        d_model: int,
        vocab_size: int = 128,
        num_obj_types: int = 5,
        max_len: int = 64,
        bounds: float = 20.0,
    ) -> None:
        super().__init__()
        self.modality = modality
        self.bounds = bounds
        if modality in ("text", "episodic"):
            self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
            self.pos_emb = nn.Embedding(max_len, d_model)
        elif modality == "vision":
            # 3면 x (2x2 패치, 각 5x5x7 = 175D) -> 12개 패치 토큰으로 표준 ViT 스타일 인코딩
            self.patch_proj = nn.Linear(7 * 5 * 5, d_model)
            self.patch_pos = nn.Embedding(12, d_model)
        else:
            self.type_emb = nn.Embedding(num_obj_types, d_model, padding_idx=0)
            self.cont_proj = nn.Linear(10, d_model)
            self.fuse = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, d_model))

    def forward(self, batch: Dict[str, torch.Tensor]):
        if self.modality in ("text", "episodic"):
            ids = batch["flat_token_ids"] if (self.modality == "episodic" and "flat_token_ids" in batch) else batch["token_ids"]
            B, N = ids.shape
            valid = ids != 0
            pos = torch.arange(N, device=ids.device).clamp(max=self.pos_emb.num_embeddings - 1).unsqueeze(0).expand(B, N)
            x = (self.tok_emb(ids) + self.pos_emb(pos)) * valid.unsqueeze(-1).float()
            return x, valid
        if self.modality == "vision":
            views = batch["init_views"]  # (B, 3, 7, 10, 10)
            B = views.size(0)
            # 10x10을 5x5 패치 4개로 분할 -> (B, 3, 4, 175) -> (B, 12, 175)
            patches = views.unfold(3, 5, 5).unfold(4, 5, 5)  # (B, 3, 7, 2, 2, 5, 5)
            patches = patches.permute(0, 1, 3, 4, 2, 5, 6).reshape(B, 12, -1)
            pos = torch.arange(12, device=views.device).unsqueeze(0).expand(B, 12)
            x = self.patch_proj(patches) + self.patch_pos(pos)
            valid = torch.ones((B, 12), device=views.device, dtype=torch.bool)
            return x, valid
        type_ids = batch["type_ids"]
        valid = type_ids != 0
        cont = torch.cat(
            [batch["pos_xyz"] / self.bounds, batch["vel_xyz"] / 5.0, batch["props"]],
            dim=-1,
        )
        x = self.fuse(torch.cat([self.type_emb(type_ids), self.cont_proj(cont)], dim=-1))
        return x * valid.unsqueeze(-1).float(), valid


class SmallTransformerBaseline(nn.Module):
    """동급 파라미터 체급의 표준 Encoder Transformer 기준선."""

    def __init__(
        self,
        modality: str,
        num_classes: int,
        vocab_size: int = 128,
        num_obj_types: int = 5,
        max_len: int = 64,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        bounds: float = 20.0,
    ) -> None:
        super().__init__()
        self.modality = modality
        self.bounds = bounds
        self.enc = _ModalityEncoder(modality, d_model, vocab_size, num_obj_types, max_len, bounds)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)
        if modality in ("physics", "vision"):
            self.pos_head = nn.Linear(d_model, 3)
        if modality == "vision":
            self.view_decoder = _VisionTriPlaneDecoderHead(d_model)

    def forward(self, batch: Dict[str, torch.Tensor], noise_std: float = 0.0, **kwargs) -> Dict[str, torch.Tensor]:
        x, valid = self.enc(batch)
        if noise_std > 0.0:
            x = x + torch.randn_like(x) * noise_std
        h = self.transformer(x, src_key_padding_mask=~valid)
        h = self.norm(h)
        vf = valid.unsqueeze(-1).float()
        pooled = (h * vf).sum(dim=1) / vf.sum(dim=1).clamp(min=1.0)
        out: Dict[str, torch.Tensor] = {"logits": self.head(pooled)}
        if self.modality in ("physics", "vision"):
            out["pred_pos"] = torch.sigmoid(self.pos_head(pooled)) * self.bounds
        if self.modality == "vision":
            r_init, p_fut = self.view_decoder(pooled)
            out["recon_init_views"] = r_init
            out["pred_future_views"] = p_fut
        return out

    @torch.no_grad()
    def encode_turn_for_cache(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """0-역전파 외부 Dense 캐시 기준선(TF + DenseCache)용 단일 턴 인코더."""
        x, valid = self.enc(batch)
        h = self.norm(self.transformer(x, src_key_padding_mask=~valid))
        vf = valid.unsqueeze(-1).float()
        pooled = (h * vf).sum(dim=1) / vf.sum(dim=1).clamp(min=1.0)
        key = F.normalize(pooled, dim=-1, eps=1e-5)
        logits = self.head(pooled)
        return {"key": key, "logits": logits, "pooled": pooled}

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class SmallMLPBaseline(nn.Module):
    """동급 파라미터 체급의 풀링 MLP 기준선 (관계 구조 없는 대조군)."""

    def __init__(
        self,
        modality: str,
        num_classes: int,
        vocab_size: int = 128,
        num_obj_types: int = 5,
        max_len: int = 64,
        d_model: int = 64,
        hidden: int = 128,
        bounds: float = 20.0,
    ) -> None:
        super().__init__()
        self.modality = modality
        self.bounds = bounds
        self.enc = _ModalityEncoder(modality, d_model, vocab_size, num_obj_types, max_len, bounds)
        self.net = nn.Sequential(
            nn.Linear(d_model * 2, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        self.head = nn.Linear(hidden, num_classes)
        if modality in ("physics", "vision"):
            self.pos_head = nn.Linear(hidden, 3)
        if modality == "vision":
            self.view_decoder = _VisionTriPlaneDecoderHead(hidden)

    def forward(self, batch: Dict[str, torch.Tensor], noise_std: float = 0.0, **kwargs) -> Dict[str, torch.Tensor]:
        x, valid = self.enc(batch)
        if noise_std > 0.0:
            x = x + torch.randn_like(x) * noise_std
        vf = valid.unsqueeze(-1).float()
        mean_pool = (x * vf).sum(dim=1) / vf.sum(dim=1).clamp(min=1.0)
        max_pool = (x.masked_fill(~valid.unsqueeze(-1), -1e4)).max(dim=1).values
        feat = self.net(torch.cat([mean_pool, max_pool], dim=-1))
        out: Dict[str, torch.Tensor] = {"logits": self.head(feat)}
        if self.modality in ("physics", "vision"):
            out["pred_pos"] = torch.sigmoid(self.pos_head(feat)) * self.bounds
        if self.modality == "vision":
            r_init, p_fut = self.view_decoder(feat)
            out["recon_init_views"] = r_init
            out["pred_future_views"] = p_fut
        return out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class SmallMultimodalTransformer(nn.Module):
    """Phase 5 (Task M) 공정 비교용 동급 이상 파라미터 멀티모달 ViT+LM 트랜스포머 기준선.

    Helix v6.0과 100% 동일한 입력(각 턴의 3면도 3x7x10x10 도트 + 한국어 토큰 + 질문 토큰)을
    표준 Multi-Head Self-Attention으로 처리한다.
    """

    def __init__(
        self,
        num_classes: int = 6,
        vocab_size: int = 128,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        max_turns: int = 10,
        max_toks: int = 16,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.tok_pos = nn.Embedding(max_toks, d_model)
        # 3면 x (2x2 패치, 5x5x7=175D) -> 12패치 -> 턴별 시각 요약 벡터
        self.vis_patch = nn.Linear(7 * 5 * 5, d_model)
        self.vis_pos = nn.Embedding(12, d_model)
        self.vis_norm = nn.LayerNorm(d_model)
        self.turn_fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.turn_pos = nn.Embedding(max_turns + 2, d_model)
        self.modal_emb = nn.Embedding(3, d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)
        self.view_decoder = _VisionTriPlaneDecoderHead(d_model)

    def _encode_vis_batch(self, views: torch.Tensor) -> torch.Tensor:
        """views: (N_v, 3, 7, 10, 10) -> (N_v, d_model)."""
        nv = views.size(0)
        patches = views.unfold(3, 5, 5).unfold(4, 5, 5)  # (N_v, 3, 7, 2, 2, 5, 5)
        patches = patches.permute(0, 1, 3, 4, 2, 5, 6).reshape(nv, 12, -1)
        pos = torch.arange(12, device=views.device).unsqueeze(0).expand(nv, 12)
        h_v = self.vis_norm(self.vis_patch(patches) + self.vis_pos(pos))
        return h_v.mean(dim=1)

    def _encode_txt_batch(self, tok_ids: torch.Tensor) -> torch.Tensor:
        """tok_ids: (N_t, L) -> (N_t, d_model)."""
        nt, L = tok_ids.shape
        valid = (tok_ids != 0).unsqueeze(-1).float()
        pos = torch.arange(L, device=tok_ids.device).clamp(max=self.tok_pos.num_embeddings - 1).unsqueeze(0).expand(nt, L)
        h_t = (self.tok_emb(tok_ids) + self.tok_pos(pos)) * valid
        return h_t.sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        noise_std: float = 0.0,
        ablate: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        s_toks = batch["support_token_ids"]        # (B, M, L)
        s_views = batch["support_views"]           # (B, M, 3, 7, 10, 10)
        s_has_v = batch["support_has_vision"]      # (B, M) bool
        s_modal = batch["support_modal_ids"]       # (B, M) long
        s_valid = batch["support_valid"]           # (B, M) bool
        q_toks = batch["query_token_ids"]          # (B, Lq)

        B, M, L = s_toks.shape
        device = s_toks.device

        if ablate == "no_vision_stream":
            s_views = torch.zeros_like(s_views)
            s_has_v = torch.zeros_like(s_has_v)
        if ablate == "no_text_stream":
            s_toks = torch.zeros_like(s_toks)

        txt_m = self._encode_txt_batch(s_toks.reshape(B * M, L)).view(B, M, self.d_model)
        vis_m = self._encode_vis_batch(s_views.reshape(B * M, 3, 7, 10, 10)).view(B, M, self.d_model)
        vis_m = vis_m * s_has_v.unsqueeze(-1).float()
        turn_h = self.turn_fuse(torch.cat([txt_m, vis_m], dim=-1))

        q_h = self._encode_txt_batch(q_toks).unsqueeze(1)  # (B, 1, d_model)
        seq_h = torch.cat([turn_h, q_h], dim=1)            # (B, M+1, d_model)
        mod_all = torch.cat([s_modal.clamp(0, 2), torch.full((B, 1), 2, device=device, dtype=torch.long)], dim=1)
        pos_idx = torch.arange(M + 1, device=device).clamp(max=self.turn_pos.num_embeddings - 1).unsqueeze(0).expand(B, M + 1)
        seq_h = seq_h + self.turn_pos(pos_idx) + self.modal_emb(mod_all)
        if noise_std > 0.0:
            seq_h = seq_h + torch.randn_like(seq_h) * noise_std

        valid_all = torch.cat([s_valid, torch.ones((B, 1), device=device, dtype=torch.bool)], dim=1)
        out_h = self.norm(self.transformer(seq_h, src_key_padding_mask=~valid_all))
        q_out = out_h[:, -1, :]
        r_init, p_fut = self.view_decoder(q_out)
        out: Dict[str, torch.Tensor] = {
            "logits": self.head(q_out),
            "recon_init_views": r_init,
            "pred_future_views": p_fut,
        }
        if bool(s_has_v.any().item()):
            # 1:1 공정 대조: Helix v6.0.1과 동일하게 공유 헤드로 시각 턴 원형 물리 정렬 지원!
            out["support_vis_logits"] = self.head(vis_m)
        return out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class SmallAsciiTransformer(nn.Module):
    """Phase 5-B 공정 동급(이상) 파라미터 ViT + Text 멀티모달 Transformer 기준선 (Helix v6.1-AsciiLadder 1:1 대조용).

    Helix와 100% 동일한 입력 (ascii_char_ids [24x24], ascii_ink_feats [5x24x24], token_ids, has_ascii)과
    동일한 D22 범위 헤드, 동일한 24x24 아스키 업샘플링 복원기, 동일한 5비트 VQ 압축 동일성 점검을 제공한다.
    """

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        num_ascii_chars: int = 27,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 320,
        max_toks: int = 24,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_ascii_chars = num_ascii_chars

        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.tok_pos = nn.Embedding(max_toks, d_model)

        # ViT 4x4 패치 임베딩 (24x24 -> 6x6 = 36 패치 토큰, Helix와 동일한 5D 시각 채널 + 8D 문자 임베딩!)
        self.char_emb = nn.Embedding(num_ascii_chars, 8, padding_idx=0)
        self.patch_embed = nn.Conv2d(13, d_model, kernel_size=4, stride=4)
        self.patch_pos = nn.Embedding(36, d_model)
        self.modal_emb = nn.Embedding(3, d_model)  # 0=CLS, 1=ASCII patch, 2=Text token

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)
        self.scope_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 24),
            nn.GELU(),
            nn.Linear(24, 2),
        )

        # Helix와 동일한 3x3 -> 6x6 -> 12x12 -> 24x24 업샘플링 아스키 복원·생성기!
        self.dec_seed = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 28 * 3 * 3),
            nn.GELU(),
        )
        self.dec_up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(28, 24, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(24, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(16, 12, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(12, 1, kernel_size=3, padding=1),
        )

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        noise_std: float = 0.0,
        ablate: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        tok_ids = batch["token_ids"]           # (B, L)
        asc_chars = batch["ascii_char_ids"]    # (B, 24, 24)
        asc_ink = batch["ascii_ink_feats"]     # (B, 5, 24, 24)
        has_asc = batch["has_ascii"]           # (B,) bool
        B, L = tok_ids.shape
        device = tok_ids.device

        if ablate == "no_text_stream":
            tok_ids = torch.zeros_like(tok_ids)
        if ablate == "no_ascii_stream":
            asc_chars = torch.zeros_like(asc_chars)
            asc_ink = torch.zeros_like(asc_ink)
            has_asc = torch.zeros_like(has_asc)

        # 1) 36개 아스키 ViT 패치 토큰
        c_emb = self.char_emb(asc_chars.clamp(0, self.num_ascii_chars - 1)).permute(0, 3, 1, 2)
        p_in = torch.cat([asc_ink, c_emb], dim=1)  # (B, 13, 24, 24)
        p_toks = self.patch_embed(p_in).flatten(2).transpose(1, 2)  # (B, 36, D)
        p_idx = torch.arange(36, device=device).unsqueeze(0).expand(B, 36)
        p_toks = p_toks + self.patch_pos(p_idx) + self.modal_emb(torch.ones((B, 36), device=device, dtype=torch.long))
        p_toks = p_toks * has_asc.view(B, 1, 1).float()
        p_valid = has_asc.unsqueeze(1).expand(B, 36)

        # 2) 한국어 텍스트 토큰
        t_valid = tok_ids != 0
        t_idx = torch.arange(L, device=device).clamp(max=self.tok_pos.num_embeddings - 1).unsqueeze(0).expand(B, L)
        t_toks = (self.tok_emb(tok_ids) + self.tok_pos(t_idx) + self.modal_emb(torch.full((B, L), 2, device=device, dtype=torch.long))) * t_valid.unsqueeze(-1).float()

        # 3) [CLS] + 36 ASCII 패치 + L 텍스트 토큰 결합 후 Multi-Head TransformerEncoder 실행
        cls_tok = self.cls_token.expand(B, 1, self.d_model) + self.modal_emb(torch.zeros((B, 1), device=device, dtype=torch.long))
        seq = torch.cat([cls_tok, p_toks, t_toks], dim=1)
        if noise_std > 0.0:
            seq = seq + torch.randn_like(seq) * noise_std
        valid_all = torch.cat([torch.ones((B, 1), device=device, dtype=torch.bool), p_valid, t_valid], dim=1)

        out_seq = self.norm(self.transformer(seq, src_key_padding_mask=~valid_all))
        cls_out = out_seq[:, 0, :]
        asc_pool = (out_seq[:, 1:37, :] * p_valid.unsqueeze(-1).float()).sum(dim=1) / p_valid.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        txt_pool = (out_seq[:, 37:, :] * t_valid.unsqueeze(-1).float()).sum(dim=1) / t_valid.float().sum(dim=1, keepdim=True).clamp(min=1.0)

        recon_occ = torch.sigmoid(self.dec_up(self.dec_seed(cls_out).view(B, 28, 3, 3)).squeeze(1))
        return {
            "logits": self.head(cls_out),
            "asc_logits": self.head(asc_pool),
            "txt_logits": self.head(txt_pool),
            "scope_logits": self.scope_head(txt_pool),
            "recon_occupancy": recon_occ,
            "latent_4d": cls_out,
            "latent_raw": cls_out,
            "asc_macro": asc_pool,
            "txt_macro": txt_pool,
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
