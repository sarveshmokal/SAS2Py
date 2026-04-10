"""
download_models.py — Download Fine-Tuned Models
================================================
Downloads the pre-trained base models from Hugging Face.

The SAS2Py project uses three fine-tuned models. Since the fine-tuned
weights are too large for GitHub (~31GB total), stakeholders need to
obtain them separately.

Options:
    1. University server (JupyterHub / Nextcloud) — ask the project team
    2. Hugging Face Hub — if models are published (see MODEL_CARD.md)
    3. Download base models below and apply LoRA adapters (if available)

Usage:
    python scripts/download_models.py [--model MODEL_KEY]
"""

import os
import sys
import argparse

# Base models on Hugging Face (public)
BASE_MODELS = {
    "qwen-1.5b": {
        "hf_id": "Qwen/Qwen2.5-Coder-1.5B",
        "local_dir": "models/qwen_v6_merged",
        "description": "Qwen2.5-Coder 1.5B (base model for fine-tuning)",
        "size_gb": 2.9,
    },
    "deepseek-6.7b": {
        "hf_id": "deepseek-ai/deepseek-coder-6.7b-base",
        "local_dir": "models/deepseek_merged",
        "description": "DeepSeek Coder 6.7B (base model for fine-tuning)",
        "size_gb": 13.0,
    },
    "llama-8b": {
        "hf_id": "meta-llama/Llama-3.1-8B-Instruct",
        "local_dir": "models/llama_8b_merged",
        "description": "Llama 3.1 8B Instruct (base model for fine-tuning)",
        "size_gb": 15.0,
    },
}


def download_model(model_key: str):
    """Download a base model from Hugging Face."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Install huggingface_hub: pip install huggingface_hub")
        sys.exit(1)

    if model_key not in BASE_MODELS:
        print(f"Unknown model: {model_key}")
        print(f"Available: {', '.join(BASE_MODELS.keys())}")
        sys.exit(1)

    config = BASE_MODELS[model_key]
    local_dir = config["local_dir"]

    if os.path.exists(local_dir) and os.listdir(local_dir):
        print(f"Model already exists at: {local_dir}")
        return

    print(f"Downloading {config['description']}...")
    print(f"  From: {config['hf_id']}")
    print(f"  To: {local_dir}")
    print(f"  Size: ~{config['size_gb']}GB")
    print()

    snapshot_download(
        repo_id=config["hf_id"],
        local_dir=local_dir,
        local_dir_use_symlinks=False,
    )
    print(f"Download complete: {local_dir}")


def main():
    parser = argparse.ArgumentParser(description="Download SAS2Py base models")
    parser.add_argument(
        "--model",
        choices=list(BASE_MODELS.keys()) + ["all"],
        default="qwen-1.5b",
        help="Model to download (default: qwen-1.5b, smallest)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("SAS2Py — Model Download")
    print("=" * 60)
    print()
    print("NOTE: These are BASE models from Hugging Face.")
    print("For the FINE-TUNED models used in the project,")
    print("contact the project team or check MODEL_CARD.md.")
    print()

    if args.model == "all":
        for key in BASE_MODELS:
            download_model(key)
            print()
    else:
        download_model(args.model)


if __name__ == "__main__":
    main()
