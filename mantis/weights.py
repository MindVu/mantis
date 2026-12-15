"""Weight loading, architectural depth sorting, block grouping, and layer-wise Theta encoding."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file as load_safetensors

BLOCK_RE = re.compile(
    r"^(.*?(?:single_transformer_blocks|transformer_blocks|down_blocks|up_blocks|"
    r"encoder\.layers?|decoder\.layers?|layers?|blocks?|stages?|resnets?|attentions?|h)\.\d+)"
)

_INPUT_HEAD_PAT = re.compile(
    r"(^|\.)("
    r"embed|embeddings|embed_tokens|word_embeddings|position_embeddings|token_type_embeddings|"
    r"wte|wpe|patch_embed|pos_embed|conv_in|stem|time_embed|t_embedder|y_embedder|x_embedder|"
    r"context_embedder|caption_projection|proj_in"
    r")(\.|$)"
)
_OUTPUT_HEAD_PAT = re.compile(
    r"(^|\.)("
    r"lm_head|classifier|score|norm_out|conv_out|proj_out|final_layer|pooler|"
    r"post_layernorm|ln_f|final_layernorm"
    r")(\.|$)"
)
_BODY_IDX_PAT = re.compile(r"(^|\.)(layers?|blocks?|h|stages?|down_blocks|up_blocks|mid_block)\.\d+(\.|$)")
_NUM_SPLIT_RE = re.compile(r"(\d+)")

_LFS_HEADER = b"version https://git-lfs.github.com/spec/v1"


def logical_block_id(tensor_name: str) -> str:
    """Map a parameter name to its logical residual/layer block identifier."""
    m = BLOCK_RE.match(tensor_name)
    if m:
        return m.group(1)
    parts = tensor_name.split(".")
    return ".".join(parts[:2]) if len(parts) >= 2 else parts[0]


def natural_depth_sort_key(key: str) -> tuple:
    """Order tensors from input embeddings -> backbone blocks -> output heads in natural numerical order."""
    kl = key.lower()
    in_body = bool(_BODY_IDX_PAT.search(kl))

    if not in_body and _OUTPUT_HEAD_PAT.search(kl):
        stage = 2
    elif not in_body and (
        kl in ("norm.weight", "norm.bias", "model.norm.weight", "model.norm.bias")
        or kl.startswith(("head.", "fc."))
    ):
        stage = 2
    elif not in_body and (
        _INPUT_HEAD_PAT.search(kl) or kl.startswith(("conv1.", "patch_conv."))
    ):
        stage = 0
    else:
        stage = 1

    if any(k in kl for k in ("down_blocks", "vision_tower", "vision_model", "visual", "audio_encoder", "encoder.")):
        sub_stage = 0
    elif any(k in kl for k in ("mid_block", "multi_modal_projector", "mm_projector", "connector")):
        sub_stage = 1
    elif any(k in kl for k in ("up_blocks", "decoder.", "language_model")):
        sub_stage = 2
    else:
        sub_stage = 0

    parts: list[tuple[int, Any]] = []
    for tok in _NUM_SPLIT_RE.split(kl):
        if not tok:
            continue
        if tok.isdigit():
            parts.append((0, int(tok)))
        else:
            parts.append((1, tok))
    return (stage, sub_stage, tuple(parts))


def order_and_group_state_dict(
    state_dict: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], list[str], list[list[int]], list[str], torch.Tensor, torch.Tensor]:
    """Filter floating-point tensors, sort by depth, and group into logical blocks."""
    float_keys = [
        k
        for k, v in state_dict.items()
        if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0
    ]
    if not float_keys:
        raise ValueError("No non-empty floating-point tensor weights found in state_dict.")
    float_keys.sort(key=natural_depth_sort_key)

    ordered_sd: dict[str, torch.Tensor] = {}
    layer_names: list[str] = []
    layer_shapes: list[list[int]] = []
    block_name_to_idx: dict[str, int] = {}
    block_names: list[str] = []
    block_indices_list: list[int] = []
    meta_rows: list[list[float]] = []

    for k in float_keys:
        t = state_dict[k].detach().cpu().contiguous()
        ordered_sd[k] = t
        layer_names.append(k)
        layer_shapes.append([int(d) for d in t.shape])

        bname = logical_block_id(k)
        bidx = block_name_to_idx.get(bname)
        if bidx is None:
            bidx = len(block_names)
            block_name_to_idx[bname] = bidx
            block_names.append(bname)
        block_indices_list.append(bidx)

        is_bias = 1.0 if (k.endswith(".bias") or k == "bias") else 0.0
        meta_rows.append([math.log1p(float(t.numel())), float(t.ndim), is_bias])

    block_indices = torch.tensor(block_indices_list, dtype=torch.int16)
    layer_meta = torch.tensor(meta_rows, dtype=torch.float16)
    return ordered_sd, layer_names, layer_shapes, block_names, block_indices, layer_meta


@torch.no_grad()
def encode_state_dict_layerwise(
    pipeline: Any,
    ordered_sd: dict[str, torch.Tensor],
    batch_size: int = 32,
    device: str = "cpu",
) -> dict[str, Any]:
    """Encode depth-ordered weights with Theta and aggregate per-layer mean/std latents."""
    windows = pipeline.prepare_state(ordered_sd)
    cur_bs = batch_size
    use_amp = str(device).startswith("cuda")
    while True:
        try:
            with torch.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                latents = pipeline.model.encode(
                    [w.tokens for w in windows],
                    [w.pos for w in windows],
                    signals=[w.signals for w in windows],
                    batch_size=cur_bs,
                )
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if cur_bs > 4:
                cur_bs = max(4, cur_bs // 2)
            else:
                raise

    layer_col = pipeline.tokenizer.position_column("layer")
    z_parts = []
    lid_parts = []
    for z_w, w in zip(latents, windows, strict=True):
        valid = w.mask.any(dim=-1)
        z_parts.append(z_w[valid].float())
        lid_parts.append(w.pos[valid, layer_col].long())

    z_valid = torch.cat(z_parts, dim=0)
    layer_ids = torch.cat(lid_parts, dim=0)
    n_layers = int(layer_ids.max().item()) + 1

    sum_l = torch.zeros((n_layers, 128), dtype=torch.float32)
    sum_sq_l = torch.zeros((n_layers, 128), dtype=torch.float32)
    cnt_l = torch.zeros((n_layers, 1), dtype=torch.float32)

    idx_exp = layer_ids.unsqueeze(-1).expand(-1, 128)
    sum_l.scatter_add_(0, idx_exp, z_valid)
    sum_sq_l.scatter_add_(0, idx_exp, z_valid * z_valid)
    cnt_l.scatter_add_(0, layer_ids.unsqueeze(-1), torch.ones((len(layer_ids), 1), dtype=torch.float32))

    cnt_safe = cnt_l.clamp_min(1.0)
    mean_l = sum_l / cnt_safe
    var_l = (sum_sq_l / cnt_safe - mean_l * mean_l).clamp_min(0.0)
    std_l = torch.sqrt(var_l)

    layer_feats = torch.cat([mean_l, std_l], dim=-1).half()
    global_mean = z_valid.mean(dim=0).float()
    global_std = z_valid.std(dim=0, unbiased=False).float()
    return {
        "layer_feats": layer_feats,
        "global_mean": global_mean,
        "global_std": global_std,
        "n_layers": n_layers,
        "n_valid_tokens": int(z_valid.shape[0]),
        "n_windows": len(windows),
    }


def _check_not_lfs_pointer(path: Path) -> None:
    if path.stat().st_size < 1024:
        with open(path, "rb") as f:
            head = f.read(len(_LFS_HEADER))
        if head.startswith(_LFS_HEADER):
            raise RuntimeError(
                f"File {path} is a Git LFS pointer, not real model weights. "
                "Fetch LFS objects or point to a Hugging Face repo ID."
            )


def _unwrap_state_dict(obj: object) -> dict[str, torch.Tensor]:
    if isinstance(obj, nn.Module):
        return obj.state_dict()
    if not isinstance(obj, dict):
        raise ValueError(f"Unsupported checkpoint type: {type(obj).__name__}")
    for k in ("state_dict", "model_state_dict", "model", "module"):
        cand = obj.get(k)
        if isinstance(cand, dict) and any(torch.is_tensor(v) for v in cand.values()):
            obj = cand
            break
    sd = {k: v for k, v in obj.items() if torch.is_tensor(v)}
    if not sd:
        raise ValueError("No tensor weights found.")
    return sd


def _load_local_file(path: Path) -> dict[str, torch.Tensor]:
    _check_not_lfs_pointer(path)
    if path.suffix.lower() == ".safetensors":
        return load_safetensors(str(path), device="cpu")
    return _unwrap_state_dict(torch.load(str(path), map_location="cpu", weights_only=False))


def _load_local_sharded_index(index_path: Path) -> dict[str, torch.Tensor]:
    wm = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
    merged: dict[str, torch.Tensor] = {}
    for shard in sorted(set(wm.values())):
        merged.update(_load_local_file(index_path.parent / shard))
    return merged


def _load_hf_safetensors_index(repo_id: str, index_filename: str, revision: str | None = None) -> dict[str, torch.Tensor]:
    idx_path = Path(hf_hub_download(repo_id=repo_id, filename=index_filename, revision=revision))
    wm = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
    prefix = index_filename.rsplit("/", 1)[0] + "/" if "/" in index_filename else ""
    merged: dict[str, torch.Tensor] = {}
    for shard in sorted(set(wm.values())):
        sp = Path(hf_hub_download(repo_id=repo_id, filename=prefix + shard, revision=revision))
        merged.update(_load_local_file(sp))
    return merged


def load_state_dict_from_spec(spec: str, revision: str | None = None) -> dict[str, torch.Tensor]:
    """Load a CPU state_dict from a timm spec, local path/directory, or Hugging Face repo spec."""
    if spec.startswith("timm:"):
        import timm

        parts = spec.split(":")
        pretrained = not (len(parts) >= 3 and parts[2].lower() == "random")
        return timm.create_model(parts[1], pretrained=pretrained).state_dict()

    p = Path(spec)
    if p.exists():
        if p.is_file():
            return _load_local_file(p)
        if (p / "model.safetensors").exists():
            return _load_local_file(p / "model.safetensors")
        if (p / "model.safetensors.index.json").exists():
            return _load_local_sharded_index(p / "model.safetensors.index.json")
        st_local = sorted(p.glob("*.safetensors"))
        if st_local:
            return _load_local_file(st_local[0])
        if (p / "pytorch_model.bin").exists():
            return _load_local_file(p / "pytorch_model.bin")
        raise FileNotFoundError(f"No recognized weight files found inside directory {p}")

    repo_spec = spec[3:] if spec.startswith("hf:") else spec
    if "::" in repo_spec:
        repo_id, filename = repo_spec.split("::", 1)
        return _load_local_file(Path(hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)))

    files = list(HfApi().list_repo_files(repo_id=repo_spec, revision=revision))
    fset = set(files)
    if "model.safetensors" in fset:
        return _load_local_file(Path(hf_hub_download(repo_id=repo_spec, filename="model.safetensors", revision=revision)))
    if "model.safetensors.index.json" in fset:
        return _load_hf_safetensors_index(repo_spec, "model.safetensors.index.json", revision=revision)

    for fn in (
        "transformer/diffusion_pytorch_model.safetensors",
        "transformer/diffusion_pytorch_model.fp16.safetensors",
        "unet/diffusion_pytorch_model.safetensors",
        "unet/diffusion_pytorch_model.fp16.safetensors",
        "diffusion_pytorch_model.safetensors",
    ):
        if fn in fset:
            return _load_local_file(Path(hf_hub_download(repo_id=repo_spec, filename=fn, revision=revision)))

    for idx_fn in (
        "transformer/diffusion_pytorch_model.safetensors.index.json",
        "unet/diffusion_pytorch_model.safetensors.index.json",
    ):
        if idx_fn in fset:
            return _load_hf_safetensors_index(repo_spec, idx_fn, revision=revision)

    st_files = sorted(
        [f for f in files if f.endswith(".safetensors") and "optimizer" not in f.lower()],
        key=lambda f: (f.count("/"), len(f)),
    )
    if st_files:
        return _load_local_file(Path(hf_hub_download(repo_id=repo_spec, filename=st_files[0], revision=revision)))
    if "pytorch_model.bin" in fset:
        return _load_local_file(Path(hf_hub_download(repo_id=repo_spec, filename="pytorch_model.bin", revision=revision)))

    raise FileNotFoundError(f"Could not find weights for spec={spec!r}")
