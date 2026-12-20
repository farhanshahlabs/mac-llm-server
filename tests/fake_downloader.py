#!/usr/bin/env python3
"""Stand-in for the Hugging Face download used by the proxy tests: creates the HF cache layout.
A repo id containing "missing" fails like a 404; "notmlx" downloads files MLX can't load."""
import json
import os
import sys
import time

repo = sys.argv[1]
if "missing" in repo:
    sys.stderr.write(f"huggingface_hub.errors.RepositoryNotFoundError: 404 Client Error for {repo}\n")
    sys.exit(1)
time.sleep(0.5)
snap = os.path.join(os.environ["HF_HOME"], "hub", "models--" + repo.replace("/", "--"), "snapshots", "abc123")
os.makedirs(snap, exist_ok=True)
with open(os.path.join(snap, "README.md"), "w") as f:
    f.write("fake")
if "notmlx" not in repo:
    with open(os.path.join(snap, "config.json"), "w") as f:
        json.dump({"model_type": "qwen3", **({"vision_config": {"patch_size": 16}} if "vl" in repo.lower() else {})}, f)
    with open(os.path.join(snap, "model.safetensors"), "wb") as f:
        f.write(b"\0" * 1024)
print(snap)
