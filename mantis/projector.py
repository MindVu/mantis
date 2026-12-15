"""Mantis dynamic block-grouped weight projector, prompt token builder, and zero-dependency LoRA."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_START_TOK = "<|model_start|>"
MODEL_PAD_TOK = "<|model_pad|>"
MODEL_END_TOK = "<|model_end|>"

LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

_NORM_KEYS = ("norm", "ln_", ".ln.", "bn", "gamma", "beta")
_ATTN_KEYS = ("attn", "query", "key", "value", "q_proj", "k_proj", "v_proj", "o_proj", "qkv", "c_attn")


def register_model_special_tokens(tokenizer: Any) -> dict[str, int]:
    """Register <|model_start|>, <|model_pad|>, <|model_end|> on tokenizer without resizing LLM."""
    to_add = [
        tok
        for tok in (MODEL_START_TOK, MODEL_PAD_TOK, MODEL_END_TOK)
        if tok not in tokenizer.get_vocab()
    ]
    if to_add:
        tokenizer.add_special_tokens({"additional_special_tokens": to_add})
    return {
        "start_id": int(tokenizer.convert_tokens_to_ids(MODEL_START_TOK)),
        "pad_id": int(tokenizer.convert_tokens_to_ids(MODEL_PAD_TOK)),
        "end_id": int(tokenizer.convert_tokens_to_ids(MODEL_END_TOK)),
    }


def _unit_and_lognorm(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    zf = z.float()
    norm = zf.norm(dim=-1, keepdim=True)
    unit = torch.where(norm > 1e-8, zf / norm.clamp_min(1e-8), torch.zeros_like(zf))
    return unit, torch.log1p(norm)


def sinusoidal_depth_encoding(n_pos: int, dim: int, device: torch.device) -> torch.Tensor:
    """Normalized [0, 1] sinusoidal depth positional embedding [n_pos, dim]."""
    if n_pos <= 1:
        pos = torch.zeros((1, 1), device=device, dtype=torch.float32)
    else:
        pos = torch.linspace(0.0, 1.0, steps=n_pos, device=device, dtype=torch.float32).unsqueeze(-1)
    half = dim // 2
    div_term = torch.exp(
        torch.arange(half, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(1, half))
    )
    angles = (pos * 100.0) * div_term.unsqueeze(0)
    pe = torch.zeros((n_pos, dim), device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(angles)[:, : pe[:, 0::2].shape[1]]
    pe[:, 1::2] = torch.cos(angles)[:, : pe[:, 1::2].shape[1]]
    return pe


def fourier_encode_scalars(vals: torch.Tensor, n_freq: int = 8) -> torch.Tensor:
    """Encode each scalar u as [u, sin(2^0*pi*u), cos(2^0*pi*u), ..., cos(2^(F-1)*pi*u)]."""
    freqs = (2.0 ** torch.arange(n_freq, device=vals.device, dtype=vals.dtype)) * math.pi
    angles = vals.unsqueeze(-1) * freqs
    enc = torch.cat([vals.unsqueeze(-1), torch.sin(angles), torch.cos(angles)], dim=-1)
    return enc.flatten(start_dim=-2) if vals.ndim > 1 else enc.reshape(-1)


def precompute_entry_features(entry: dict[str, Any]) -> dict[str, Any]:
    """Compute and attach tensor_extra [L, 10] and block_extra [B, 4] fp16 features idempotently."""
    if "tensor_extra" in entry and "block_extra" in entry:
        return entry

    layer_names: list[str] = entry["layer_names"]
    layer_shapes: list[list[int]] = entry["layer_shapes"]
    block_idx_t = entry["block_indices"]
    block_idx_list = block_idx_t.tolist() if torch.is_tensor(block_idx_t) else list(block_idx_t)
    n_tensors = len(layer_names)
    n_blocks = (max(block_idx_list) + 1) if block_idx_list else 1
    total_params = max(1.0, float(entry.get("num_params", 0)))

    tensor_rows: list[list[float]] = []
    block_params = [0.0] * n_blocks
    block_tensors = [0] * n_blocks
    block_max_dim = [0] * n_blocks

    log1p = math.log1p

    for idx in range(n_tensors):
        nl = layer_names[idx].lower()
        sh = layer_shapes[idx]
        ndim = len(sh)

        if ndim == 0:
            d0 = d1 = d2 = d3 = 0
            numel = 1
            max_d = 1
        elif ndim == 1:
            d0, d1, d2, d3 = sh[0], 0, 0, 0
            numel = max(1, int(sh[0]))
            max_d = int(sh[0])
        elif ndim == 2:
            d0, d1, d2, d3 = sh[0], sh[1], 0, 0
            numel = int(sh[0]) * int(sh[1])
            max_d = max(sh[0], sh[1])
        elif ndim == 3:
            d0, d1, d2, d3 = sh[0], sh[1], sh[2], 0
            numel = int(sh[0]) * int(sh[1]) * int(sh[2])
            max_d = max(sh[0], sh[1], sh[2])
        elif ndim == 4:
            d0, d1, d2, d3 = sh[0], sh[1], sh[2], sh[3]
            numel = int(sh[0]) * int(sh[1]) * int(sh[2]) * int(sh[3])
            max_d = max(sh)
        else:
            tail = 1
            for d in sh[3:]:
                tail *= int(d)
            d0, d1, d2, d3 = sh[0], sh[1], sh[2], tail
            numel = int(sh[0]) * int(sh[1]) * int(sh[2]) * tail
            max_d = max(max(sh), tail)

        is_bias = 1.0 if (nl.endswith(".bias") or nl == "bias") else 0.0
        is_norm = 1.0 if any(k in nl for k in _NORM_KEYS) else 0.0
        is_attn = 1.0 if any(k in nl for k in _ATTN_KEYS) else 0.0
        is_conv = 1.0 if ("conv" in nl or ndim == 4) else 0.0

        tensor_rows.append(
            [
                log1p(max(0, d0)) / 12.0,
                log1p(max(0, d1)) / 12.0,
                log1p(max(0, d2)) / 12.0,
                log1p(max(0, d3)) / 12.0,
                log1p(max(0, numel)) / 22.0,
                min(ndim, 4) / 4.0,
                is_bias,
                is_norm,
                is_attn,
                is_conv,
            ]
        )

        bi = int(block_idx_list[idx])
        block_params[bi] += float(numel)
        block_tensors[bi] += 1
        if max_d > block_max_dim[bi]:
            block_max_dim[bi] = int(max_d)

    block_rows = [
        [
            log1p(block_params[b]) / 22.0,
            log1p(block_tensors[b]) / 6.0,
            block_params[b] / total_params,
            log1p(block_max_dim[b]) / 12.0,
        ]
        for b in range(n_blocks)
    ]

    entry["tensor_extra"] = torch.tensor(tensor_rows, dtype=torch.float16)
    entry["block_extra"] = torch.tensor(block_rows, dtype=torch.float16)
    return entry


class OptionABlockProjector(nn.Module):
    """Dynamic block-grouped weight projector with Fourier scale token and cross-block Transformer."""

    def __init__(
        self,
        d_llm: int = 4096,
        d_hidden: int = 512,
        n_global_tokens: int = 5,
        max_blocks: int = 91,
        n_transformer_layers: int = 2,
        nhead: int = 8,
        n_fourier_freq: int = 8,
        embed_norm: float = 1.0,
    ):
        super().__init__()
        if n_global_tokens < 2:
            raise ValueError("n_global_tokens must be >= 2 (1 dedicated scale token + >=1 semantic token)")
        self.d_llm = int(d_llm)
        self.d_hidden = int(d_hidden)
        self.n_global_tokens = int(n_global_tokens)
        self.max_blocks = int(max_blocks)
        self.n_transformer_layers = int(n_transformer_layers)
        self.nhead = int(nhead)
        self.n_fourier_freq = int(n_fourier_freq)

        scale_dim = 3 * (1 + 2 * self.n_fourier_freq) + 2
        sem_in_dim = 128 + 1 + 128 + 1 + scale_dim

        self.global_scale_mlp = nn.Sequential(
            nn.Linear(scale_dim, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Linear(512, self.d_llm),
        )
        self.scale_tok_norm = nn.Parameter(torch.tensor(float(embed_norm), dtype=torch.float32))

        self.global_sem_mlp = nn.Sequential(
            nn.Linear(sem_in_dim, 1024),
            nn.GELU(),
            nn.LayerNorm(1024),
            nn.Linear(1024, (self.n_global_tokens - 1) * self.d_llm),
        )
        self.global_scale = nn.Parameter(torch.tensor(float(embed_norm), dtype=torch.float32))

        self.tensor_mlp = nn.Sequential(
            nn.Linear(266, self.d_hidden),
            nn.GELU(),
            nn.LayerNorm(self.d_hidden),
            nn.Linear(self.d_hidden, self.d_hidden),
            nn.GELU(),
            nn.LayerNorm(self.d_hidden),
        )
        self.q_pool = nn.Parameter(torch.randn(self.d_hidden) * (1.0 / math.sqrt(self.d_hidden)))
        self.block_extra_mlp = nn.Sequential(
            nn.Linear(4, self.d_hidden),
            nn.GELU(),
            nn.Linear(self.d_hidden, self.d_hidden),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_hidden,
            nhead=self.nhead,
            dim_feedforward=self.d_hidden * 4,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.block_transformer = nn.TransformerEncoder(
            enc_layer,
            num_layers=self.n_transformer_layers,
            enable_nested_tensor=False,
        )
        self.block_out_norm = nn.LayerNorm(self.d_hidden)
        self.block_out_proj = nn.Linear(self.d_hidden, self.d_llm)
        self.block_scale = nn.Parameter(torch.tensor(float(embed_norm), dtype=torch.float32))

        self.model_start_emb = nn.Parameter(torch.randn(1, self.d_llm, dtype=torch.float32) * 0.02)
        self.model_end_emb = nn.Parameter(torch.randn(1, self.d_llm, dtype=torch.float32) * 0.02)
        self.boundary_scale = nn.Parameter(torch.tensor(float(embed_norm), dtype=torch.float32))

    def soft_token_count(self, entry: dict[str, Any]) -> int:
        n_blocks = len(entry["block_names"]) if "block_names" in entry else (int(entry["block_indices"].max()) + 1)
        return self.n_global_tokens + min(n_blocks, self.max_blocks)

    def get_boundary_embs(self) -> tuple[torch.Tensor, torch.Tensor]:
        start_emb = F.normalize(self.model_start_emb, dim=-1) * self.boundary_scale
        end_emb = F.normalize(self.model_end_emb, dim=-1) * self.boundary_scale
        return start_emb, end_emb

    def forward_single(self, entry: dict[str, Any]) -> torch.Tensor:
        """Encode one encoded model entry into [K, d_llm] float32 dynamic soft tokens."""
        if "tensor_extra" not in entry or "block_extra" not in entry:
            precompute_entry_features(entry)

        dev = self.global_scale.device
        layer_feats = entry["layer_feats"].to(dev, non_blocking=True).float()
        tensor_extra = entry["tensor_extra"].to(dev, non_blocking=True).float()
        block_extra = entry["block_extra"].to(dev, non_blocking=True).float()
        block_idx = entry["block_indices"].to(dev, non_blocking=True).long()
        global_mean = entry["global_mean"].to(dev, non_blocking=True).float()
        global_std = entry["global_std"].to(dev, non_blocking=True).float()

        n_tensors = int(layer_feats.shape[0])
        n_blocks = int(block_extra.shape[0])
        num_params = max(0.0, float(entry["num_params"]))

        gm_u, gm_n = _unit_and_lognorm(global_mean)
        gs_u, gs_n = _unit_and_lognorm(global_std)

        base_scalars = torch.tensor(
            [
                math.log1p(num_params) / 25.0,
                math.log1p(n_tensors) / 10.0,
                math.log1p(n_blocks) / 6.0,
            ],
            device=dev,
            dtype=torch.float32,
        )
        fourier_part = fourier_encode_scalars(base_scalars, n_freq=self.n_fourier_freq)
        ratio_part = torch.tensor(
            [
                math.log1p(num_params / max(1, n_blocks)) / 25.0,
                math.log1p(num_params / max(1, n_tensors)) / 25.0,
            ],
            device=dev,
            dtype=torch.float32,
        )
        scale_vec = torch.cat([fourier_part, ratio_part], dim=0)

        scale_tok = self.global_scale_mlp(scale_vec.unsqueeze(0))
        scale_tok = F.normalize(scale_tok, dim=-1) * self.scale_tok_norm

        sem_in = torch.cat([gm_u, gm_n, gs_u, gs_n, scale_vec], dim=0).unsqueeze(0)
        sem_tok = self.global_sem_mlp(sem_in).view(self.n_global_tokens - 1, self.d_llm)
        sem_tok = F.normalize(sem_tok, dim=-1) * self.global_scale
        g_tok = torch.cat([scale_tok, sem_tok], dim=0)

        x_t = torch.cat([layer_feats, tensor_extra], dim=-1)
        h_t = self.tensor_mlp(x_t)
        logits = (h_t @ self.q_pool) / math.sqrt(self.d_hidden)

        max_b = torch.empty((n_blocks,), device=dev, dtype=logits.dtype)
        max_b.scatter_reduce_(0, block_idx, logits, reduce="amax", include_self=False)
        exp_w = torch.exp(logits - max_b[block_idx])
        denom_b = torch.zeros((n_blocks,), device=dev, dtype=logits.dtype)
        denom_b.scatter_add_(0, block_idx, exp_w)
        alpha = exp_w / denom_b[block_idx].clamp_min(1e-8)

        h_block = torch.zeros((n_blocks, self.d_hidden), device=dev, dtype=h_t.dtype)
        h_block.scatter_add_(0, block_idx.unsqueeze(-1).expand(-1, self.d_hidden), alpha.unsqueeze(-1) * h_t)
        h_block = h_block + self.block_extra_mlp(block_extra)

        if n_blocks > self.max_blocks:
            h_block = (
                F.adaptive_avg_pool1d(h_block.transpose(0, 1).unsqueeze(0), self.max_blocks)
                .squeeze(0)
                .transpose(0, 1)
            )
        b_eff = int(h_block.shape[0])

        pe = sinusoidal_depth_encoding(b_eff, self.d_hidden, dev)
        h_ctx = self.block_transformer((h_block + pe).unsqueeze(0)).squeeze(0)
        b_tok = self.block_out_proj(self.block_out_norm(h_ctx))
        b_tok = F.normalize(b_tok, dim=-1) * self.block_scale

        return torch.cat([g_tok, b_tok], dim=0)


class LoRALinear(nn.Module):
    """Inference-time low-rank adapter wrapping a frozen nn.Linear layer."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        dev = base.weight.device
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        self.lora_A = nn.Parameter(
            torch.zeros((self.r, int(base.in_features)), device=dev, dtype=torch.float32),
            requires_grad=False,
        )
        self.lora_B = nn.Parameter(
            torch.zeros((int(base.out_features), self.r), device=dev, dtype=torch.float32),
            requires_grad=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return out + delta * self.scaling


def attach_lora(
    llm: nn.Module,
    r: int = 16,
    alpha: float = 32.0,
    target_modules: tuple[str, ...] | list[str] = LORA_TARGET_MODULES,
) -> None:
    """Wrap matching nn.Linear submodules inside llm with inference LoRALinear adapters."""
    target_set = set(target_modules)
    replaced = 0
    for name, mod in list(llm.named_modules()):
        if not isinstance(mod, nn.Linear) or isinstance(mod, LoRALinear):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in target_set or leaf == "lm_head":
            continue
        if "." in name:
            parent_name, child_name = name.rsplit(".", 1)
            parent = llm.get_submodule(parent_name)
        else:
            parent, child_name = llm, name
        if isinstance(parent, LoRALinear):
            continue
        setattr(parent, child_name, LoRALinear(mod, r=r, alpha=alpha))
        replaced += 1
    if replaced == 0:
        raise RuntimeError(f"attach_lora found 0 matching Linear modules for targets={target_set}")


@torch.no_grad()
def load_lora_state_dict(llm: nn.Module, sd: dict[str, torch.Tensor]) -> None:
    """Load saved LoRA A/B tensors into attached LoRALinear modules strictly."""
    loaded = 0
    for name, mod in llm.named_modules():
        if isinstance(mod, LoRALinear):
            ka, kb = f"{name}.lora_A", f"{name}.lora_B"
            if ka not in sd or kb not in sd:
                raise KeyError(f"Missing LoRA keys for {name} in state dict")
            mod.lora_A.copy_(sd[ka].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            mod.lora_B.copy_(sd[kb].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
            loaded += 1
    if loaded == 0:
        raise RuntimeError("No LoRALinear layers found in llm during load_lora_state_dict")


def format_model_placeholder(k: int) -> str:
    return f"{MODEL_START_TOK}{MODEL_PAD_TOK * k}{MODEL_END_TOK}"


def build_chat_token_ids(
    tokenizer: Any,
    question: str,
    k1: int,
    k2: int | None = None,
) -> tuple[list[int], int]:
    """Tokenize non-thinking Qwen3 chat prompt with dynamic model placeholder tokens."""
    m1_str = format_model_placeholder(k1)
    if k2 is None:
        user_content = f"{m1_str}\n{question}"
    else:
        m2_str = format_model_placeholder(k2)
        user_content = f"Model 1: {m1_str}\nModel 2: {m2_str}\n{question}"

    prompt_str = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    return prompt_ids, len(prompt_ids)


def scatter_batch_embeds(
    input_ids: torch.Tensor,
    embed_layer: nn.Module,
    projector: OptionABlockProjector,
    m1_entries: list[dict[str, Any]],
    m2_entries: list[dict[str, Any] | None],
    special_ids: dict[str, int],
    llm_dtype: torch.dtype,
    pad_token_id: int,
) -> torch.Tensor:
    """Embed text tokens and splice projected model soft tokens into placeholder spans."""
    start_id = special_ids["start_id"]
    pad_id = special_ids["pad_id"]
    end_id = special_ids["end_id"]
    max_valid_id = embed_layer.weight.shape[0] - 1

    safe_ids = input_ids.clone()
    is_special = (safe_ids == start_id) | (safe_ids == pad_id) | (safe_ids == end_id)
    safe_ids[is_special] = min(int(pad_token_id), max_valid_id)
    safe_ids = safe_ids.clamp(0, max_valid_id)

    with torch.no_grad():
        out = embed_layer(safe_ids).to(llm_dtype).clone()

    start_emb_f, end_emb_f = projector.get_boundary_embs()
    start_emb = start_emb_f[0].to(llm_dtype)
    end_emb = end_emb_f[0].to(llm_dtype)

    proj_cache: dict[int, torch.Tensor] = {}

    def get_proj(entry: dict[str, Any]) -> torch.Tensor:
        key = id(entry)
        if key not in proj_cache:
            proj_cache[key] = projector.forward_single(entry).to(llm_dtype)
        return proj_cache[key]

    for b in range(input_ids.shape[0]):
        row_ids = input_ids[b]
        start_positions = torch.nonzero(row_ids == start_id, as_tuple=True)[0].tolist()
        end_positions = torch.nonzero(row_ids == end_id, as_tuple=True)[0].tolist()

        entries_here = [m1_entries[b]]
        if m2_entries[b] is not None:
            entries_here.append(m2_entries[b])  # type: ignore[arg-type]

        if len(start_positions) != len(entries_here) or len(end_positions) != len(entries_here):
            raise ValueError(
                f"Span count mismatch at batch row {b}: starts={start_positions}, ends={end_positions}, "
                f"expected {len(entries_here)}"
            )

        for entry_i, sp, ep in zip(entries_here, start_positions, end_positions, strict=True):
            soft = get_proj(entry_i)
            k = soft.shape[0]
            if ep - sp - 1 != k:
                raise ValueError(f"Expected {k} pad tokens between {sp}..{ep}, found {ep - sp - 1}")
            out[b, sp] = start_emb
            out[b, sp + 1 : ep] = soft
            out[b, ep] = end_emb

    return out
