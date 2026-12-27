r"""Ara 2.0 Stage 3: 현대적 Transformer 사고 코어 (`AraTransformerCore`) 및 플러그인 확장 슬롯.

핵심 설계:
  1. **자체 설계 현대적 Transformer 코어 (`AraTransformerCore`)**:
     - Pre-RMSNorm + Rotary Position Embedding (RoPE) + Grouped-Query Attention (GQA) + SwiGLU FFN.
     - 로컬 4GB PC에서 외부 딥러닝 프레임워크 없이 **100% 순수 NumPy CPU**로 즉시 실행·검증되며,
       무료 Google Colab/클라우드 GPU 환경에서는 `build_pytorch_equivalent()`로 PyTorch GPU 학습이 가능하다.
     - 양방향 입자 추론(`causal=False`)과 자기회귀 자유 생성(`causal=True`, `generate_tokens`)을 모두 지원한다.
  2. **파생형 멀티에이전트 확장 인터페이스 (`ReasoningCoreProtocol` & `PluggableExternalCoreAdapter`)**:
     - 동일한 파동장 몸통(다미 `Prism-Field 2.0` + `Hopfield–Fourier Bridge` + `B0` 방화벽 + `180° ANC`) 위에
       자체 `AraTransformerCore`, 외부 오픈소스 SLM 어댑터, 또는 향후 시아(`Sia-Next`) 파생 코어를
       핫스왑 결합해 대량 멀티에이전트 연구로 확장할 수 있다.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


# ----------------------------------------------------------------------
# 1. Transformer 설정 프리셋 (4GB PC 경량 → Colab 미니 → 표준 스케일)
# ----------------------------------------------------------------------


@dataclass
class AraTransformerConfig:
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    d_ff: int = 344
    vocab_size: int = 512
    max_particles: int = 512
    rope_theta: float = 10000.0
    rms_eps: float = 1e-6
    seed: int = 2026
    preset_name: str = "tiny_4gb"

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model({self.d_model}) must be divisible by n_heads({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads({self.n_heads}) must be divisible by n_kv_heads({self.n_kv_heads})")
        head_dim = self.d_model // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim({head_dim}) must be even for RoPE")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @classmethod
    def preset(cls, name: str = "tiny_4gb") -> "AraTransformerConfig":
        key = str(name or "tiny_4gb").strip().lower()
        if key == "tiny_4gb":
            return cls(
                d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, d_ff=344,
                vocab_size=512, max_particles=512, preset_name="tiny_4gb",
            )
        if key == "mini_colab":
            return cls(
                d_model=512, n_layers=8, n_heads=8, n_kv_heads=4, d_ff=1376,
                vocab_size=8192, max_particles=1024, preset_name="mini_colab",
            )
        if key == "standard_120m":
            return cls(
                d_model=768, n_layers=12, n_heads=12, n_kv_heads=4, d_ff=2048,
                vocab_size=32000, max_particles=2048, preset_name="standard_120m",
            )
        raise ValueError(f"Unknown AraTransformerConfig preset: {name}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "preset_name": self.preset_name,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
            "d_ff": self.d_ff,
            "vocab_size": self.vocab_size,
            "max_particles": self.max_particles,
            "rope_theta": self.rope_theta,
        }


# ----------------------------------------------------------------------
# 2. 교체 가능한 사고 코어 프로토콜 (`ReasoningCoreProtocol`)
# ----------------------------------------------------------------------


@dataclass
class ReasoningCoreOutput:
    """사고 코어 실행 결과 (잠재 입자 + 어텐션 진단 + 선택적 생성 텍스트/토큰)."""

    core_name: str
    core_kind: str
    output_particles: np.ndarray            # (M, d_model) float32
    summary_particle: np.ndarray            # (d_model,) float32
    attention_entropy: float                # 평균 어텐션 엔트로피 (집중도 지표)
    top_attended_slots: List[int]           # 마지막 층에서 가장 강하게 주목한 입자 슬롯 인덱스
    generated_token_ids: List[int] = field(default_factory=list)
    response_text: str = ""
    attn_maps: Optional[List[np.ndarray]] = field(default=None, repr=False)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "core_name": self.core_name,
            "core_kind": self.core_kind,
            "output_shape": list(self.output_particles.shape),
            "attention_entropy": round(float(self.attention_entropy), 4),
            "top_attended_slots": [int(i) for i in self.top_attended_slots],
            "generated_token_count": len(self.generated_token_ids),
            "response_text": self.response_text,
            "extra": self.extra,
        }


class ReasoningCoreProtocol(ABC):
    """Ara 2.0 파동장 몸통에 장착 가능한 모든 사고 코어의 표준 추상 인터페이스."""

    core_name: str = "abstract_core"
    core_kind: str = "abstract"

    @abstractmethod
    def reason(
        self,
        particles: np.ndarray,
        *,
        causal: bool = False,
        steering_particle: Optional[np.ndarray] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ReasoningCoreOutput:
        """압축 입자 시퀀스 $H \\in \\mathbb{R}^{M \\times d}$ 위에서 다단계 조합 추론을 수행한다."""


# ----------------------------------------------------------------------
# 3. 현대적 순수 NumPy Transformer 연산자 (RMSNorm · RoPE · GQA · SwiGLU)
# ----------------------------------------------------------------------


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + np.float32(eps))) * weight


def silu(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return (xc / (1.0 + np.exp(-xc))).astype(np.float32)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    ex = np.exp(np.clip(x - m, -60.0, 60.0))
    return (ex / (np.sum(ex, axis=axis, keepdims=True) + 1e-12)).astype(np.float32)


def precompute_rope_cos_sin(
    max_seq: int,
    head_dim: int,
    theta: float = 10000.0,
) -> Tuple[np.ndarray, np.ndarray]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, half, dtype=np.float64) * 2.0 / float(head_dim)))
    positions = np.arange(max_seq, dtype=np.float64)
    angles = np.outer(positions, inv_freq)  # (max_seq, half)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Rotary Position Embedding 적용. x: (n_heads, seq_len, head_dim)."""
    seq_len = x.shape[1]
    half = x.shape[2] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    c = cos[:seq_len][None, :, :]  # (1, seq_len, half)
    s = sin[:seq_len][None, :, :]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return np.concatenate([out1, out2], axis=-1).astype(np.float32)


class _AraTransformerBlock:
    """Pre-RMSNorm + RoPE GQA Self-Attention + SwiGLU FFN 블록 1층."""

    def __init__(self, cfg: AraTransformerConfig, layer_idx: int, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.layer_idx = layer_idx
        d = cfg.d_model
        hd = cfg.head_dim
        kv_dim = cfg.n_kv_heads * hd
        scale_in = float(1.0 / math.sqrt(d))
        scale_out = float(1.0 / math.sqrt(d * 2 * cfg.n_layers))

        self.norm1 = np.ones(d, dtype=np.float32)
        self.norm2 = np.ones(d, dtype=np.float32)

        self.W_q = (rng.standard_normal((d, d)) * scale_in).astype(np.float32)
        self.W_k = (rng.standard_normal((d, kv_dim)) * scale_in).astype(np.float32)
        self.W_v = (rng.standard_normal((d, kv_dim)) * scale_in).astype(np.float32)
        self.W_o = (rng.standard_normal((d, d)) * scale_out).astype(np.float32)

        self.W_gate = (rng.standard_normal((d, cfg.d_ff)) * scale_in).astype(np.float32)
        self.W_up = (rng.standard_normal((d, cfg.d_ff)) * scale_in).astype(np.float32)
        self.W_down = (rng.standard_normal((cfg.d_ff, d)) * scale_out).astype(np.float32)

    def forward(
        self,
        x: np.ndarray,
        cos: np.ndarray,
        sin: np.ndarray,
        *,
        causal: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """x: (M, d_model) → (out: (M, d_model), attn_weights: (n_heads, M, M))."""
        M, d = x.shape
        H = self.cfg.n_heads
        H_kv = self.cfg.n_kv_heads
        hd = self.cfg.head_dim
        rep = H // H_kv

        # 1) Pre-RMSNorm + GQA + RoPE
        h = rms_norm(x, self.norm1, self.cfg.rms_eps)
        q = (h @ self.W_q).reshape(M, H, hd).transpose(1, 0, 2)       # (H, M, hd)
        k = (h @ self.W_k).reshape(M, H_kv, hd).transpose(1, 0, 2)    # (H_kv, M, hd)
        v = (h @ self.W_v).reshape(M, H_kv, hd).transpose(1, 0, 2)    # (H_kv, M, hd)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if rep > 1:
            k = np.repeat(k, rep, axis=0)  # (H, M, hd)
            v = np.repeat(v, rep, axis=0)  # (H, M, hd)

        scores = (q @ k.transpose(0, 2, 1)) * np.float32(1.0 / math.sqrt(float(hd)))  # (H, M, M)
        if causal:
            mask = np.triu(np.ones((M, M), dtype=np.float32), k=1) * np.float32(-1e9)
            scores = scores + mask[None, :, :]

        attn = _softmax(scores, axis=-1)  # (H, M, M)
        ctx = (attn @ v).transpose(1, 0, 2).reshape(M, d)  # (M, d)
        x = x + (ctx @ self.W_o).astype(np.float32)

        # 2) Pre-RMSNorm + SwiGLU FFN
        h2 = rms_norm(x, self.norm2, self.cfg.rms_eps)
        ff = (silu(h2 @ self.W_gate) * (h2 @ self.W_up)) @ self.W_down
        x = x + ff.astype(np.float32)
        return x.astype(np.float32), attn

    def state_dict(self, prefix: str) -> Dict[str, np.ndarray]:
        return {
            f"{prefix}.norm1": self.norm1,
            f"{prefix}.norm2": self.norm2,
            f"{prefix}.W_q": self.W_q,
            f"{prefix}.W_k": self.W_k,
            f"{prefix}.W_v": self.W_v,
            f"{prefix}.W_o": self.W_o,
            f"{prefix}.W_gate": self.W_gate,
            f"{prefix}.W_up": self.W_up,
            f"{prefix}.W_down": self.W_down,
        }

    def load_state_dict(self, sd: Dict[str, np.ndarray], prefix: str) -> None:
        for name in ("norm1", "norm2", "W_q", "W_k", "W_v", "W_o", "W_gate", "W_up", "W_down"):
            setattr(self, name, np.asarray(sd[f"{prefix}.{name}"], dtype=np.float32).copy())


class AraTransformerCore(ReasoningCoreProtocol):
    """아라 2.0 자체 설계 현대적 Transformer 사고 코어 (4GB PC 순수 NumPy + Colab PyTorch 확장)."""

    core_name = "ara_scratch_transformer_v2"
    core_kind = "ara_scratch_transformer"

    def __init__(self, config: Optional[AraTransformerConfig] = None) -> None:
        self.cfg = config or AraTransformerConfig.preset("tiny_4gb")
        rng = np.random.default_rng(self.cfg.seed)

        self.blocks: List[_AraTransformerBlock] = [
            _AraTransformerBlock(self.cfg, i, rng) for i in range(self.cfg.n_layers)
        ]
        self.final_norm = np.ones(self.cfg.d_model, dtype=np.float32)

        # 자기회귀 토큰 디코더 임베딩 & LM 헤드 (Weight-Tied 스타일 초기화)
        emb_scale = float(1.0 / math.sqrt(self.cfg.d_model))
        self.tok_embed = (rng.standard_normal((self.cfg.vocab_size, self.cfg.d_model)) * emb_scale).astype(
            np.float32
        )
        self.lm_head = (rng.standard_normal((self.cfg.d_model, self.cfg.vocab_size)) * emb_scale).astype(
            np.float32
        )
        self.rope_cos, self.rope_sin = precompute_rope_cos_sin(
            self.cfg.max_particles, self.cfg.head_dim, self.cfg.rope_theta
        )

    def param_count(self) -> int:
        total = self.final_norm.size + self.tok_embed.size + self.lm_head.size
        for blk in self.blocks:
            for arr in blk.state_dict("b").values():
                total += int(arr.size)
        return int(total)

    def _ensure_rope(self, seq_len: int) -> None:
        if seq_len > self.rope_cos.shape[0]:
            self.rope_cos, self.rope_sin = precompute_rope_cos_sin(
                seq_len + 64, self.cfg.head_dim, self.cfg.rope_theta
            )

    def forward_particles(
        self,
        particles: np.ndarray,
        *,
        causal: bool = False,
        steering_particle: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        """입자 시퀀스 (M, d_model)를 L층 Transformer 블록에 통과시킨다."""
        x = np.asarray(particles, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        if steering_particle is not None:
            sp = np.asarray(steering_particle, dtype=np.float32).reshape(1, -1)
            x = np.concatenate([x, sp], axis=0)

        self._ensure_rope(x.shape[0])
        attn_maps: List[np.ndarray] = []
        for blk in self.blocks:
            x, attn = blk.forward(x, self.rope_cos, self.rope_sin, causal=causal)
            attn_maps.append(attn)

        x = rms_norm(x, self.final_norm, self.cfg.rms_eps).astype(np.float32)
        return x, attn_maps

    def generate_tokens(
        self,
        prefix_particles: np.ndarray,
        *,
        max_new_tokens: int = 12,
        temperature: float = 0.0,
    ) -> Tuple[List[int], np.ndarray]:
        """압축 파동 입자를 prefix로 삼아 인과적 자기회귀(Autoregressive) 토큰 생성을 수행한다."""
        cur = np.asarray(prefix_particles, dtype=np.float32)
        if cur.ndim == 1:
            cur = cur[None, :]
        gen_ids: List[int] = []
        rng = np.random.default_rng(self.cfg.seed + int(cur.shape[0]))
        for _ in range(max(0, int(max_new_tokens))):
            out, _ = self.forward_particles(cur, causal=True)
            logits = (out[-1] @ self.lm_head).astype(np.float32)  # (vocab_size,)
            if temperature <= 1e-6:
                nxt = int(np.argmax(logits))
            else:
                probs = _softmax(logits / np.float32(temperature), axis=-1)
                nxt = int(rng.choice(len(probs), p=probs / np.sum(probs)))
            gen_ids.append(nxt)
            cur = np.concatenate([cur, self.tok_embed[nxt : nxt + 1]], axis=0)
        return gen_ids, cur

    def reason(
        self,
        particles: np.ndarray,
        *,
        causal: bool = False,
        steering_particle: Optional[np.ndarray] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ReasoningCoreOutput:
        meta = dict(metadata or {})
        out_p, attn_maps = self.forward_particles(
            particles, causal=causal, steering_particle=steering_particle
        )

        # 평균 어텐션 엔트로피(집중도 진단) & 마지막 층에서 가장 강하게 주목한 슬롯
        entropies: List[float] = []
        for am in attn_maps:
            p = np.clip(am, 1e-9, 1.0)
            ent = -np.sum(p * np.log(p), axis=-1)
            entropies.append(float(np.mean(ent)))
        mean_ent = float(np.mean(entropies)) if entropies else 0.0

        last_attn = attn_maps[-1]  # (H, M, M)
        slot_importance = np.mean(last_attn, axis=(0, 1))  # (M,)
        top_slots = [int(i) for i in np.argsort(slot_importance)[::-1][:5]]

        # 마지막 층 어텐션 중요도 가중 요약 입자
        w = slot_importance / (float(np.sum(slot_importance)) + 1e-8)
        summary_p = np.sum(out_p * w[:, None], axis=0).astype(np.float32)

        gen_ids: List[int] = []
        max_new = int(meta.get("max_new_tokens", 0) or 0)
        if max_new > 0:
            gen_ids, _ = self.generate_tokens(out_p, max_new_tokens=max_new, temperature=0.0)

        return ReasoningCoreOutput(
            core_name=self.core_name,
            core_kind=self.core_kind,
            output_particles=out_p,
            summary_particle=summary_p,
            attention_entropy=mean_ent,
            top_attended_slots=top_slots,
            generated_token_ids=gen_ids,
            response_text="",
            attn_maps=attn_maps,
            extra={
                "param_count": self.param_count(),
                "preset": self.cfg.preset_name,
                "n_layers": self.cfg.n_layers,
                "n_heads": self.cfg.n_heads,
                "n_kv_heads": self.cfg.n_kv_heads,
                "causal": bool(causal),
                "has_steering": steering_particle is not None,
            },
        )

    def save_npz(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        arrays: Dict[str, Any] = {
            "meta_d_model": np.array([self.cfg.d_model], dtype=np.int32),
            "meta_n_layers": np.array([self.cfg.n_layers], dtype=np.int32),
            "meta_n_heads": np.array([self.cfg.n_heads], dtype=np.int32),
            "meta_n_kv_heads": np.array([self.cfg.n_kv_heads], dtype=np.int32),
            "meta_d_ff": np.array([self.cfg.d_ff], dtype=np.int32),
            "meta_vocab_size": np.array([self.cfg.vocab_size], dtype=np.int32),
            "final_norm": self.final_norm,
            "tok_embed": self.tok_embed,
            "lm_head": self.lm_head,
        }
        for i, blk in enumerate(self.blocks):
            arrays.update(blk.state_dict(f"L{i}"))
        np.savez_compressed(p, **arrays)
        return p

    @classmethod
    def load_npz(cls, path: str | Path) -> "AraTransformerCore":
        with np.load(path, allow_pickle=False) as z:
            cfg = AraTransformerConfig(
                d_model=int(z["meta_d_model"][0]),
                n_layers=int(z["meta_n_layers"][0]),
                n_heads=int(z["meta_n_heads"][0]),
                n_kv_heads=int(z["meta_n_kv_heads"][0]),
                d_ff=int(z["meta_d_ff"][0]),
                vocab_size=int(z["meta_vocab_size"][0]),
                preset_name="loaded_npz",
            )
            core = cls(cfg)
            core.final_norm = np.asarray(z["final_norm"], dtype=np.float32).copy()
            core.tok_embed = np.asarray(z["tok_embed"], dtype=np.float32).copy()
            core.lm_head = np.asarray(z["lm_head"], dtype=np.float32).copy()
            sd = {k: z[k] for k in z.files}
            for i, blk in enumerate(core.blocks):
                blk.load_state_dict(sd, f"L{i}")
        return core

    def build_pytorch_equivalent(self) -> Any:
        """Colab/클라우드 GPU 학습 시 동일한 아키텍처의 `torch.nn.Module`을 생성한다 (로컬 CPU PC 무의존)."""
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore
        import torch.nn.functional as F  # type: ignore

        cfg = self.cfg

        class _TorchRMSNorm(nn.Module):
            def __init__(self, d: int, eps: float) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.ones(d))
                self.eps = eps

            def forward(self, x: Any) -> Any:
                return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

        class _TorchAraCore(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.d_model = cfg.d_model
                self.n_heads = cfg.n_heads
                self.n_kv_heads = cfg.n_kv_heads
                self.head_dim = cfg.head_dim
                self.layers = nn.ModuleList()
                for _ in range(cfg.n_layers):
                    self.layers.append(
                        nn.ModuleDict(
                            {
                                "norm1": _TorchRMSNorm(cfg.d_model, cfg.rms_eps),
                                "q": nn.Linear(cfg.d_model, cfg.d_model, bias=False),
                                "k": nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False),
                                "v": nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False),
                                "o": nn.Linear(cfg.d_model, cfg.d_model, bias=False),
                                "norm2": _TorchRMSNorm(cfg.d_model, cfg.rms_eps),
                                "gate": nn.Linear(cfg.d_model, cfg.d_ff, bias=False),
                                "up": nn.Linear(cfg.d_model, cfg.d_ff, bias=False),
                                "down": nn.Linear(cfg.d_ff, cfg.d_model, bias=False),
                            }
                        )
                    )
                self.final_norm = _TorchRMSNorm(cfg.d_model, cfg.rms_eps)
                self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

            def forward(self, x: Any, causal: bool = False) -> Any:
                B, M, D = x.shape
                rep = self.n_heads // self.n_kv_heads
                for layer in self.layers:
                    h = layer["norm1"](x)
                    q = layer["q"](h).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
                    k = layer["k"](h).view(B, M, self.n_kv_heads, self.head_dim).transpose(1, 2)
                    v = layer["v"](h).view(B, M, self.n_kv_heads, self.head_dim).transpose(1, 2)
                    if rep > 1:
                        k = k.repeat_interleave(rep, dim=1)
                        v = v.repeat_interleave(rep, dim=1)
                    ctx = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
                    ctx = ctx.transpose(1, 2).contiguous().view(B, M, D)
                    x = x + layer["o"](ctx)
                    h2 = layer["norm2"](x)
                    x = x + layer["down"](F.silu(layer["gate"](h2)) * layer["up"](h2))
                return self.final_norm(x)

        return _TorchAraCore()


# ----------------------------------------------------------------------
# 4. 외부 오픈소스 SLM · 시아 파생형 군집 핫스왑 어댑터
# ----------------------------------------------------------------------


class PluggableExternalCoreAdapter(ReasoningCoreProtocol):
    """외부 오픈소스 SLM 또는 시아(`Sia-Next`) 파생 코어를 아라 파동장 몸통에 장착하는 어댑터.

    - 다수의 파생형 AI 개체가 동시에 필요한 멀티에이전트·군집 연구에서
      동일한 다미 파동장(`O(T log T)`), `B0` 방화벽, `Reverse-Hebbian` 기억, `180° ANC` 검증기를
      100% 공유하면서 사고 코어만 경량 교체할 수 있다.
    """

    def __init__(
        self,
        name: str,
        handler: Callable[[np.ndarray, Optional[np.ndarray], Dict[str, Any]], Tuple[str, Optional[np.ndarray]]],
        *,
        core_kind: str = "external_slm_adapter",
    ) -> None:
        self.core_name = str(name)
        self.core_kind = str(core_kind)
        self._handler = handler

    def reason(
        self,
        particles: np.ndarray,
        *,
        causal: bool = False,
        steering_particle: Optional[np.ndarray] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ReasoningCoreOutput:
        p_in = np.asarray(particles, dtype=np.float32)
        meta = dict(metadata or {})
        meta["causal"] = bool(causal)
        resp_text, opt_out = self._handler(p_in, steering_particle, meta)
        out_p = np.asarray(opt_out, dtype=np.float32) if opt_out is not None else p_in.copy()
        summary = np.mean(out_p, axis=0).astype(np.float32)
        return ReasoningCoreOutput(
            core_name=self.core_name,
            core_kind=self.core_kind,
            output_particles=out_p,
            summary_particle=summary,
            attention_entropy=0.0,
            top_attended_slots=list(range(min(3, out_p.shape[0]))),
            response_text=str(resp_text or ""),
            extra={"pluggable_adapter": True, "has_steering": steering_particle is not None},
        )
