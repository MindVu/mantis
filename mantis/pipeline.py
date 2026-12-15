"""High-level Mantis inference pipeline."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as load_safetensors
from theta import WeightSpacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer

from mantis.projector import (
    OptionABlockProjector,
    attach_lora,
    build_chat_token_ids,
    load_lora_state_dict,
    precompute_entry_features,
    register_model_special_tokens,
    scatter_batch_embeds,
)
from mantis.weights import encode_state_dict_layerwise, load_state_dict_from_spec, order_and_group_state_dict

DEFAULT_REPO_ID = "mindvu/Mantis"
DEFAULT_THETA_ID = "weightspacelabs/theta-200M"
DEFAULT_LLM_ID = "Qwen/Qwen3-8B"

PRESET_SINGLE: list[tuple[str, str]] = [
    (
        "domain",
        "Identify the primary domain of this model. Reply with one word only: text, vision, audio, multimodal, tabular, or other.",
    ),
    (
        "task_group",
        "Identify the task group of this model. Reply with one word only: generative, discriminative, or other.",
    ),
    (
        "network_type",
        "Identify the high-level network family of this model. Reply with one label only: transformer, diffusion_unet, diffusion_transformer, cnn, ssm, hybrid, or mlp.",
    ),
    (
        "model_type",
        "Identify the canonical architecture family (model_type) of this model. Reply with only the short canonical identifier.",
    ),
    (
        "depth_and_scale",
        "State this model's parameter count, logical block count, and weight tensor count in the exact format: 'Approximately <P> parameters across <B> logical blocks (<T> weight tensors).'",
    ),
]

PRESET_PAIR: list[tuple[str, str]] = [
    (
        "pairwise_network_type",
        "Compare the network families of Model 1 and Model 2. Reply in the exact format: 'Model 1: <net1>; Model 2: <net2>; match: <yes|no>.'",
    ),
    (
        "pairwise_depth_scale",
        "Compare Model 1 and Model 2. Which model is deeper and larger in parameter scale? Reply with only 'Model 1' or 'Model 2'.",
    ),
]


def _load_bundle(
    repo_or_path: str | Path,
    revision: str | None = None,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], dict[str, torch.Tensor] | None]:
    p = Path(repo_or_path)
    if p.exists():
        if p.is_file() and p.suffix.lower() in (".pt", ".pth", ".bin"):
            ck = torch.load(str(p), map_location="cpu", weights_only=False)
            cfg = {
                "base_llm": ck.get("llm_id", DEFAULT_LLM_ID),
                "weight_encoder": DEFAULT_THETA_ID,
                "projector_config": ck.get("projector_config") or ck["config"],
                "lora_config": ck.get("lora_config"),
            }
            proj_sd = ck.get("projector_state_dict") or ck["state_dict"]
            lora_sd = ck.get("lora_state_dict")
            return cfg, proj_sd, lora_sd

        if p.is_dir():
            cfg_path = p / "config.json"
            if not cfg_path.exists():
                raise FileNotFoundError(f"Missing config.json in {p}")
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            weights_file = cfg.get("weights_file", "model.safetensors")
            raw_sd = load_safetensors(str(p / weights_file), device="cpu")
        else:
            raise ValueError(f"Unsupported local path for Mantis weights: {p}")
    else:
        repo_id = str(repo_or_path)
        cfg_path = Path(hf_hub_download(repo_id=repo_id, filename="config.json", revision=revision))
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        weights_file = cfg.get("weights_file", "model.safetensors")
        st_path = Path(hf_hub_download(repo_id=repo_id, filename=weights_file, revision=revision))
        raw_sd = load_safetensors(str(st_path), device="cpu")

    proj_sd = {k[len("projector.") :]: v for k, v in raw_sd.items() if k.startswith("projector.")}
    lora_sd_raw = {k[len("lora.") :]: v for k, v in raw_sd.items() if k.startswith("lora.")}
    if not proj_sd:
        raise RuntimeError("No 'projector.*' tensors found in Mantis weights bundle.")
    return cfg, proj_sd, (lora_sd_raw if lora_sd_raw else None)


class MantisPipeline:
    """End-to-end Mantis weight encoding and weight-to-language inference pipeline."""

    def __init__(
        self,
        llm: AutoModelForCausalLM,
        tokenizer: Any,
        projector: OptionABlockProjector,
        theta_pipeline: WeightSpacePipeline | None,
        special_ids: dict[str, int],
        im_end_id: int,
        device: str,
    ) -> None:
        self.llm = llm
        self.tokenizer = tokenizer
        self.embed_layer = llm.get_input_embeddings()
        self.projector = projector
        self.theta_pipeline = theta_pipeline
        self.special_ids = special_ids
        self.im_end_id = im_end_id
        self.device = device

    @classmethod
    def from_pretrained(
        cls,
        repo_or_path: str | Path = DEFAULT_REPO_ID,
        device: str | None = None,
        revision: str | None = None,
        load_theta: bool = True,
    ) -> "MantisPipeline":
        """Load Mantis from a Hugging Face repo ID or local release bundle / checkpoint."""
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        cfg, proj_sd, lora_sd = _load_bundle(repo_or_path, revision=revision)

        theta_id = cfg.get("weight_encoder", DEFAULT_THETA_ID)
        llm_id = cfg.get("base_llm", DEFAULT_LLM_ID)

        theta_pipeline: WeightSpacePipeline | None = None
        if load_theta:
            theta_pipeline = WeightSpacePipeline.from_pretrained(theta_id)
            theta_pipeline.model.eval()
            theta_pipeline.model.requires_grad_(False)

        tokenizer = AutoTokenizer.from_pretrained(llm_id)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        special_ids = register_model_special_tokens(tokenizer)
        im_end_id = int(tokenizer.convert_tokens_to_ids("<|im_end|>"))

        llm_dtype = torch.bfloat16 if str(dev).startswith("cuda") else torch.float32
        llm = AutoModelForCausalLM.from_pretrained(llm_id, torch_dtype=llm_dtype).to(dev).eval()
        llm.requires_grad_(False)
        llm.config.use_cache = True

        lcfg = cfg.get("lora_config")
        if lora_sd and lcfg:
            attach_lora(
                llm,
                r=int(lcfg["r"]),
                alpha=float(lcfg["alpha"]),
                target_modules=lcfg["target_modules"],
            )
            load_lora_state_dict(llm, lora_sd)

        projector = OptionABlockProjector(**cfg["projector_config"]).to(dev).eval()
        projector.load_state_dict(proj_sd, strict=True)
        projector.requires_grad_(False)

        return cls(
            llm=llm,
            tokenizer=tokenizer,
            projector=projector,
            theta_pipeline=theta_pipeline,
            special_ids=special_ids,
            im_end_id=im_end_id,
            device=dev,
        )

    def encode_state_dict(
        self,
        state_dict: dict[str, torch.Tensor] | nn.Module,
        name: str = "model",
        batch_size: int = 32,
    ) -> dict[str, Any]:
        """Encode an in-memory PyTorch state_dict or nn.Module into Mantis weight representations."""
        if self.theta_pipeline is None:
            raise RuntimeError("Theta encoder was not loaded (load_theta=False).")
        sd = state_dict.state_dict() if isinstance(state_dict, nn.Module) else state_dict
        ordered_sd, layer_names, layer_shapes, block_names, block_indices, layer_meta = (
            order_and_group_state_dict(sd)
        )
        num_params = sum(int(v.numel()) for v in ordered_sd.values())

        self.theta_pipeline.model.to(self.device)
        try:
            enc = encode_state_dict_layerwise(
                self.theta_pipeline,
                ordered_sd,
                batch_size=batch_size,
                device=self.device,
            )
        finally:
            self.theta_pipeline.model.to("cpu")
            if str(self.device).startswith("cuda"):
                torch.cuda.empty_cache()

        del ordered_sd
        gc.collect()

        entry: dict[str, Any] = {
            "repo_id": name,
            "layer_feats": enc["layer_feats"],
            "global_mean": enc["global_mean"],
            "global_std": enc["global_std"],
            "layer_names": layer_names,
            "layer_shapes": layer_shapes,
            "block_names": block_names,
            "block_indices": block_indices,
            "layer_meta": layer_meta,
            "num_params": num_params,
            "n_windows": enc["n_windows"],
            "n_valid_tokens": enc["n_valid_tokens"],
        }
        precompute_entry_features(entry)
        return entry

    def encode_model(
        self,
        spec: str,
        batch_size: int = 32,
        revision: str | None = None,
    ) -> dict[str, Any]:
        """Load weights from HF Hub, local path, or timm:<name> and encode for Mantis."""
        sd = load_state_dict_from_spec(spec, revision=revision)
        try:
            return self.encode_state_dict(sd, name=spec, batch_size=batch_size)
        finally:
            del sd
            gc.collect()

    @torch.no_grad()
    def ask(
        self,
        question: str,
        model1: dict[str, Any],
        model2: dict[str, Any] | None = None,
        max_new_tokens: int = 180,
    ) -> str:
        """Ask a question about one encoded model or compare two encoded models."""
        clean_q = question.encode("utf-8", errors="ignore").decode("utf-8")
        k1 = self.projector.soft_token_count(model1)
        k2 = self.projector.soft_token_count(model2) if model2 is not None else None
        pids, _ = build_chat_token_ids(self.tokenizer, clean_q, k1, k2=k2)

        input_ids = torch.tensor([pids], dtype=torch.long, device=self.device)
        attention_mask = torch.ones_like(input_ids)
        inp = scatter_batch_embeds(
            input_ids,
            self.embed_layer,
            self.projector,
            [model1],
            [model2],
            self.special_ids,
            self.llm.dtype,
            self.tokenizer.pad_token_id,
        )
        out = self.llm.generate(
            inputs_embeds=inp,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=[self.im_end_id, self.tokenizer.eos_token_id],
            pad_token_id=self.tokenizer.pad_token_id,
        )
        if out.shape[1] > max_new_tokens and out.shape[1] >= inp.shape[1]:
            out = out[:, inp.shape[1] :]
        return self.tokenizer.decode(out[0], skip_special_tokens=True).strip()

    def run_presets(
        self,
        model1: dict[str, Any],
        model2: dict[str, Any] | None = None,
        max_new_tokens: int = 180,
    ) -> dict[str, str]:
        """Run the supported high-accuracy preset queries for 1 or 2 models."""
        suite = PRESET_PAIR if model2 is not None else PRESET_SINGLE
        return {
            task: self.ask(prompt, model1, model2, max_new_tokens=max_new_tokens)
            for task, prompt in suite
        }
