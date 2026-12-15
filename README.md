# Mantis

![Mantis](assets/cover.jpg)

**Mantis** is a weight-to-language model ([`mindvu/Mantis`](https://huggingface.co/mindvu/Mantis)) built on [`weightspacelabs/theta-200M`](https://huggingface.co/weightspacelabs/theta-200M) and [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B). It reads raw PyTorch neural network checkpoints directly—without executing forward passes on task data—and answers questions about a model's domain, task group, architecture family, parameter scale, and pairwise comparisons.

## Architecture

1. **Weight Encoder ([`weightspacelabs/theta-200M`](https://huggingface.co/weightspacelabs/theta-200M))**: Frozen layer-wise weight-space encoder that maps depth-ordered tensors to per-layer latents and global distribution statistics.
2. **Dynamic Block-Grouped Projector (`28.3M` params)**: Combines Fourier parameter/tensor/block scale embeddings, tensor geometry descriptors, and intra-block attention pooling processed by a 2-layer cross-block Transformer into `<|model_start|>...<|model_end|>` soft tokens.
3. **Language Backbone ([`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) + LoRA `r=16`, `43.6M` adapter params)**: Reasons over the projected soft tokens for single-model inspection and two-model comparison.

## Evaluation Results

| Task | Accuracy | Notes |
|---|---:|---|
| `domain` | **86.8%** | 6 classes (`text`, `vision`, `audio`, `multimodal`, `tabular`, `other`) |
| `task_group` | **80.0%** | 3 classes (`generative`, `discriminative`, `other`) |
| `network_type` | **88.4%** | 7 families (macro 73.0%) |
| `model_type` | **88.8%** | Open-vocabulary canonical identifier |
| `depth_and_scale` (blocks ±15%) | **100.0%** | Block count MAE: `0.26` |
| `depth_and_scale` (params ±25%) | **98.8%** | Parameter scale estimation |
| `depth_and_scale` (tensors ±25%) | **99.2%** | Weight tensor count estimation |
| `pairwise_network_type` | **84.8%** | Two-model architecture family comparison |
| `pairwise_depth_scale` | **100.0%** | Two-model depth & parameter scale comparison |

### Breakdown by Parameter Scale

| Task | `<=100M` | `100M-500M` | `500M-1B` | `1B-2B` |
|---|---:|---:|---:|---:|
| `domain` | 98.4% | 88.7% | 82.3% | 77.4% |
| `task_group` | 92.1% | 79.4% | 75.8% | 72.6% |
| `network_type` | 85.0% | 85.4% | 96.7% | 87.8% |
| `model_type` | 85.9% | 85.7% | 92.1% | 91.7% |
| `depth_and_scale` (blocks ±15%) | 100.0% | 100.0% | 100.0% | 100.0% |
| `depth_and_scale` (params ±25%) | 99.0% | 97.9% | 98.3% | 100.0% |
| `depth_and_scale` (tensors ±25%) | 100.0% | 100.0% | 98.3% | 97.8% |

## Task Examples

Example outputs from live on-the-fly inference on [`distilbert/distilbert-base-uncased`](https://huggingface.co/distilbert/distilbert-base-uncased) and [`microsoft/resnet-18`](https://huggingface.co/microsoft/resnet-18):

### Single-Model Tasks

| Task | Prompt | Example Input (`distilbert/distilbert-base-uncased` / `microsoft/resnet-18`) | Mantis Output |
|---|---|---|---|
| `domain` | `Identify the primary domain of this model. Reply with one word only: text, vision, audio, multimodal, tabular, or other.` | `distilbert/distilbert-base-uncased`<br>`microsoft/resnet-18` | `text`<br>`vision` |
| `task_group` | `Identify the task group of this model. Reply with one word only: generative, discriminative, or other.` | `distilbert/distilbert-base-uncased`<br>`microsoft/resnet-18` | `generative`<br>`discriminative` |
| `network_type` | `Identify the high-level network family of this model. Reply with one label only: transformer, diffusion_unet, diffusion_transformer, cnn, ssm, hybrid, or mlp.` | `distilbert/distilbert-base-uncased`<br>`microsoft/resnet-18` | `transformer`<br>`cnn` |
| `model_type` | `Identify the canonical architecture family (model_type) of this model. Reply with only the short canonical identifier.` | `distilbert/distilbert-base-uncased`<br>`microsoft/resnet-18` | `distilbert`<br>`resnet` |
| `depth_and_scale` | `State this model's parameter count, logical block count, and weight tensor count in the exact format: 'Approximately <P> parameters across <B> logical blocks (<T> weight tensors).'` | `distilbert/distilbert-base-uncased`<br>`microsoft/resnet-18` | `Approximately 67.0M parameters across 12 logical blocks (105 weight tensors).`<br>`Approximately 11.2M parameters across 6 logical blocks (102 weight tensors).` |

### Two-Model Pairwise Tasks (`Model 1`: `distilbert/distilbert-base-uncased`, `Model 2`: `microsoft/resnet-18`)

| Task | Prompt | Mantis Output |
|---|---|---|
| `pairwise_network_type` | `Compare the network families of Model 1 and Model 2. Reply in the exact format: 'Model 1: <net1>; Model 2: <net2>; match: <yes\|no>.'` | `Model 1: transformer; Model 2: cnn; match: no.` |
| `pairwise_depth_scale` | `Compare Model 1 and Model 2. Which model is deeper and larger in parameter scale? Reply with only 'Model 1' or 'Model 2'.` | `Model 1` |

## Installation

```bash
git clone https://github.com/MindVu/mantis.git
cd mantis
pip install -r requirements.txt
pip install -e .
```

Optional (`timm:` model specs):

```bash
pip install timm
```

## Usage

### Single-Model Inference

```bash
python infer.py \
  --model-repo mindvu/Mantis \
  --model distilbert/distilbert-base-uncased \
  --preset
```

Ask a specific question:

```bash
python infer.py \
  --model-repo mindvu/Mantis \
  --model microsoft/resnet-18 \
  --question "Identify the high-level network family of this model. Reply with one label only: transformer, diffusion_unet, diffusion_transformer, cnn, ssm, hybrid, or mlp."
```

### Two-Model Pairwise Comparison

```bash
python infer.py \
  --model-repo mindvu/Mantis \
  --model distilbert/distilbert-base-uncased \
  --model2 microsoft/resnet-18 \
  --preset
```

### Interactive Mode

```bash
python infer.py --model-repo mindvu/Mantis --interactive
```

REPL commands: `:model <spec>`, `:model2 <spec>`, `:preset`, `:swap`, `:clear2`, `:quit`.

Supported model specs:
- Hugging Face repo ID: `org/repo`, `hf:org/repo`, or `org/repo::filename.safetensors`
- Local file or directory: `/path/to/model.safetensors`, `/path/to/model_dir`, or `/path/to/checkpoint.pt`
- `timm` models: `timm:resnet18` or `timm:resnet18:random`

### Python API

```python
from mantis import MantisPipeline

pipe = MantisPipeline.from_pretrained("mindvu/Mantis")

m1 = pipe.encode_model("distilbert/distilbert-base-uncased")
print(pipe.run_presets(m1))

m2 = pipe.encode_model("microsoft/resnet-18")
print(pipe.run_presets(m1, m2))
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
