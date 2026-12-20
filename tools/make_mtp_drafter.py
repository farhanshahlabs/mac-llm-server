#!/usr/bin/env python3
"""Make an MTP drafter for speculative decoding (about 2x faster writing) and turn it on in config.json.

Qwen3.5/3.6/3.8 models ship a small Multi-Token-Prediction head that can guess the next few tokens, but the MLX
conversions on Hugging Face leave it out. This tool downloads only the file(s) of the ORIGINAL model that hold
the MTP tensors (a few GB, not the whole model), extracts them into a standalone MLX drafter with mlx-vlm, and
adds it under "draft_models" in config.json for the MLX model you serve. Restart the server afterwards.

Run it with mlx-vlm's Python (it has huggingface_hub and mlx_vlm):

  ~/.local/share/uv/tools/mlx-vlm/bin/python tools/make_mtp_drafter.py \\
      --source Qwen/Qwen3.8-27B --for-model mlx-community/Qwen3.8-27B-8bit

  launchctl kickstart -k gui/$(id -u)/com.localllm.server

The drafter works with any quantization of the same model (8-bit, 4-bit, ...): one drafter can serve both.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DIR = os.path.expanduser("~/Library/Application Support/LocalLLMServer/drafters")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="original (non-MLX) Hugging Face model, e.g. Qwen/Qwen3.8-27B")
    ap.add_argument("--for-model", help="served MLX model to attach the drafter to in config.json")
    ap.add_argument("--output", help=f"drafter folder (default: {DEFAULT_DIR}/<name>-MTP)")
    ap.add_argument("--config", default=os.path.join(HERE, "config.json"))
    a = ap.parse_args()
    out = os.path.expanduser(a.output or os.path.join(DEFAULT_DIR, a.source.split("/")[-1] + "-MTP"))

    from huggingface_hub import snapshot_download

    print(f">> Looking for MTP tensors in {a.source}")
    url = f"https://huggingface.co/{a.source}/resolve/main/model.safetensors.index.json"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "localllmserver"}), timeout=60) as r:
        weight_map = json.load(r)["weight_map"]
    shards = sorted({f for k, f in weight_map.items() if k.startswith("mtp.")})
    if not shards:
        sys.exit(f"!! {a.source} has no mtp.* tensors: this model has no built-in drafter.")
    print(f"   {sum(1 for k in weight_map if k.startswith('mtp.'))} MTP tensors in {', '.join(shards)}")

    print(">> Downloading only those file(s) plus configs and tokenizer")
    src = snapshot_download(a.source, allow_patterns=["*.json", "*.jinja", "*.txt"] + shards)

    print(f">> Extracting the drafter into {out}")
    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    subprocess.run([sys.executable, "-m", "mlx_vlm.split_mtp", "--source", src, "--output", tmp], check=True)
    if os.path.isdir(out):  # re-run: replace the previous drafter only once the new one is complete
        for root, dirs, files in os.walk(out):
            for name in files:
                os.chmod(os.path.join(root, name), 0o644)  # copied tokenizer files can be read-only
        shutil.rmtree(out)
    os.replace(tmp, out)

    if a.for_model:
        cfg = {}
        if os.path.exists(a.config):
            with open(a.config) as f:
                cfg = json.load(f)
        cfg.setdefault("draft_models", {})[a.for_model] = out
        with open(a.config, "w") as f:
            json.dump(cfg, f, indent=2)
        print(f">> config.json: {a.for_model} now uses this drafter")
    print(">> Done. Restart the server:  launchctl kickstart -k gui/$(id -u)/com.localllm.server")


if __name__ == "__main__":
    main()
