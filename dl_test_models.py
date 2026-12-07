# test models for the oQe CUDA port check; a single-file checkpoint gets a model.safetensors.index.json
# (oMLX's Qwen4 PLE mmap loader reads the index; real multi-shard checkpoints ship one)
import json, os
from huggingface_hub import snapshot_download
from safetensors import safe_open
M = {"tiny-qwen38fn": "optimum-intel-internal-testing/tiny-random-qwen38-flash-next",
     "tiny-qwen4moe": "optimum-intel-internal-testing/tiny-random-qwen4-moe",
     "Qwen3.5-0.8B": "Qwen/Qwen3.5-0.8B"}
for d, r in M.items():
    p = snapshot_download(r, local_dir=f"src/{d}", allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.py"])
    idx = f"{p}/model.safetensors.index.json"
    if not os.path.exists(idx) and os.path.exists(f"{p}/model.safetensors"):
        with safe_open(f"{p}/model.safetensors", "np") as f: keys = list(f.keys())
        json.dump({"metadata": {}, "weight_map": {k: "model.safetensors" for k in keys}}, open(idx, "w"))
    c = json.load(open(f"{p}/config.json")); print(d, r, c.get("model_type"), sorted(os.listdir(p)))
