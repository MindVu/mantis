"""Command-line interface and interactive REPL for Mantis inference."""

from __future__ import annotations

import argparse
import time
from typing import Any

from mantis.pipeline import DEFAULT_REPO_ID, PRESET_PAIR, PRESET_SINGLE, MantisPipeline


def _encode_with_log(
    pipe: MantisPipeline,
    spec: str,
    batch_size: int,
    revision: str | None,
) -> dict[str, Any]:
    t0 = time.time()
    print(f"[Encode] Loading and encoding {spec!r}...")
    entry = pipe.encode_model(spec, batch_size=batch_size, revision=revision)
    print(
        f"  Done in {time.time() - t0:.2f}s | tensors={len(entry['layer_names'])} | "
        f"blocks={len(entry['block_names'])} | params={entry['num_params'] / 1e6:.2f}M | "
        f"windows={entry['n_windows']} | valid_tokens={entry['n_valid_tokens']}"
    )
    return entry


def _run_interactive(pipe: MantisPipeline, args: argparse.Namespace) -> None:
    try:
        import readline  # noqa: F401
    except ImportError:
        pass

    m1 = _encode_with_log(pipe, args.model, args.batch_size, args.revision) if args.model else None
    m2 = _encode_with_log(pipe, args.model2, args.batch_size, args.revision) if args.model2 else None

    print("\nInteractive Mantis REPL. Commands:")
    print("  :model <hf_or_timm_or_path>   :model2 <spec>   :preset   :swap   :clear2   :quit")
    while True:
        label = f"[{m1['repo_id']}" + (f" vs {m2['repo_id']}]" if m2 else "]") if m1 else "[no model]"
        try:
            cmd = input(f"{label} > ").strip()
        except EOFError:
            break
        if not cmd:
            continue
        if cmd in (":q", ":quit", ":exit"):
            break
        if cmd.startswith(":model "):
            spec = cmd[7:].strip()
            try:
                m1 = _encode_with_log(pipe, spec, args.batch_size, args.revision)
            except Exception as e:
                print(f"[Error] Failed to load {spec!r}: {type(e).__name__}: {e}")
            continue
        if cmd.startswith(":model2 "):
            spec = cmd[8:].strip()
            try:
                m2 = _encode_with_log(pipe, spec, args.batch_size, args.revision)
            except Exception as e:
                print(f"[Error] Failed to load {spec!r}: {type(e).__name__}: {e}")
            continue
        if cmd == ":clear2":
            m2 = None
            continue
        if cmd == ":swap":
            m1, m2 = m2, m1
            continue
        if cmd == ":preset":
            if m1 is None:
                print("Load :model first.")
                continue
            suite = PRESET_PAIR if m2 is not None else PRESET_SINGLE
            for tname, q in suite:
                ans = pipe.ask(q, m1, m2, max_new_tokens=args.max_new_tokens)
                print(f"[{tname}] {ans}")
            continue
        if m1 is None:
            print("Load :model first.")
            continue
        print(pipe.ask(cmd, m1, m2, max_new_tokens=args.max_new_tokens))


def main() -> None:
    ap = argparse.ArgumentParser(description="Mantis: On-the-Fly Weight-to-Language Inference")
    ap.add_argument(
        "--model-repo",
        "--ckpt",
        dest="model_repo",
        type=str,
        default=DEFAULT_REPO_ID,
        help="Hugging Face repo ID or local path to Mantis weights (default: mindvu/Mantis).",
    )
    ap.add_argument("--model", type=str, default=None, help="Target model spec (HF repo, local path, or timm:<name>).")
    ap.add_argument("--model2", type=str, default=None, help="Optional second model spec for pairwise comparison.")
    ap.add_argument("--revision", type=str, default=None, help="Optional Hugging Face git revision.")
    ap.add_argument("--question", type=str, default=None, help="Custom question to ask about the encoded model(s).")
    ap.add_argument("--batch-size", type=int, default=32, help="Batch size for Theta weight window encoding.")
    ap.add_argument("--max-new-tokens", type=int, default=180, help="Maximum generation length.")
    ap.add_argument("--device", type=str, default=None, help="Target device (e.g. cuda or cpu).")
    ap.add_argument("--preset", action="store_true", help="Run the preset suite instead of a custom question.")
    ap.add_argument("--interactive", action="store_true", help="Launch interactive REPL mode.")
    args = ap.parse_args()

    if not args.interactive and not args.model:
        ap.error("--model is required unless --interactive is set.")

    print(f"Loading Mantis from {args.model_repo}...")
    pipe = MantisPipeline.from_pretrained(args.model_repo, device=args.device)

    if args.interactive:
        _run_interactive(pipe, args)
        return

    m1 = _encode_with_log(pipe, args.model, args.batch_size, args.revision)
    m2 = _encode_with_log(pipe, args.model2, args.batch_size, args.revision) if args.model2 else None

    if args.preset or not args.question:
        suite = PRESET_PAIR if m2 is not None else PRESET_SINGLE
        for tname, q in suite:
            ans = pipe.ask(q, m1, m2, max_new_tokens=args.max_new_tokens)
            print(f"\n[{tname}] {q}\n  -> {ans}")
    else:
        ans = pipe.ask(args.question, m1, m2, max_new_tokens=args.max_new_tokens)
        print(f"\nQ: {args.question}\nA: {ans}")


if __name__ == "__main__":
    main()
