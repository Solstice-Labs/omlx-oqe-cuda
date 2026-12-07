# Completeness check of a Qwen4-35B-A3B oQ<L>e build against the Mac-made reference layout
# (mlx-community/Qwen4-35B-A3B-oQ4e-mtp, oMLX v0.8.5, 3260 tensors) and the BF16 source.
# Compares module sets (quantized modules carry weight+scales+biases, so the tensor count can move with the level),
# MTP / n-gram / vision coverage, safetensors headers vs index, config quantization entries, sidecar files.
# usage: python oq_check.py <out_dir> <level> <src_dir>   -> prints CHECK_OK or CHECK_FAIL
import sys, json, struct, glob, os, re, collections
from huggingface_hub import hf_hub_download
out, level, src = sys.argv[1], float(sys.argv[2]), sys.argv[3]
REF = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
ref_idx = json.load(open(hf_hub_download(REF, "model.safetensors.index.json")))["weight_map"]
ref_cfg = json.load(open(hf_hub_download(REF, "config.json")))
idx = json.load(open(f"{out}/model.safetensors.index.json"))["weight_map"]
cfg = json.load(open(f"{out}/config.json"))
def hdr(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
    h.pop("__metadata__", None); return h
fail = []
# 1) every index key exists in the named shard, every shard key is indexed
inshards = {}
for p in sorted(glob.glob(f"{out}/*.safetensors")):
    for k in hdr(p): inshards[k] = os.path.basename(p)
miss = [k for k, f in idx.items() if inshards.get(k) != f]
extra = [k for k in inshards if k not in idx]
if miss: fail.append(f"{len(miss)} index keys not in their shard e.g. {miss[:3]}")
if extra: fail.append(f"{len(extra)} shard keys not indexed e.g. {extra[:3]}")
# 2) module-level layout vs the reference
def base(k): return re.sub(r"\.(weight|scales|biases)$", "", k)
mo, mr = {base(k) for k in idx}, {base(k) for k in ref_idx}
if mo != mr:
    fail.append(f"module set differs from reference: missing {sorted(mr - mo)[:5]} ({len(mr - mo)}) extra {sorted(mo - mr)[:5]} ({len(mo - mr)})")
def cat(k):
    if k.startswith("mtp."): return "mtp"
    if "ngram_embedding" in k: return "ngram"
    if "vision" in k or "visual" in k: return "vision"
    if ".experts." in k or "switch_mlp" in k: return "experts"
    return "other"
co, cr = collections.Counter(cat(k) for k in idx), collections.Counter(cat(k) for k in ref_idx)
for c in cr:
    if not co[c]: fail.append(f"category {c} missing")
# quantized modules must carry scales (+biases for affine)
q = cfg.get("quantization", {}); qr = ref_cfg.get("quantization", {})
for m in mo:
    if m + ".scales" in idx and m + ".weight" not in idx: fail.append(f"{m}: scales without weight")
qdicts = {k: v for k, v in q.items() if isinstance(v, dict)}
for k, v in qdicts.items():
    if v.get("mode", "affine") == "affine" and (k + ".scales" not in idx or k + ".biases" not in idx):
        fail.append(f"quant entry {k} lacks scales/biases in weights"); break
# 3) MTP kept, matching the reference MTP module set
mtp_o, mtp_r = {m for m in mo if m.startswith("mtp.")}, {m for m in mr if m.startswith("mtp.")}
if mtp_o != mtp_r: fail.append(f"MTP modules differ ({len(mtp_o)} vs {len(mtp_r)})")
tc = cfg.get("text_config", {})
for key in ("mtp_num_hidden_layers", "num_nextn_predict_layers"):
    if key in ref_cfg.get("text_config", {}) and tc.get(key) != ref_cfg["text_config"][key]:
        fail.append(f"text_config.{key}={tc.get(key)} vs ref {ref_cfg['text_config'][key]}")
# 4) layers present
lay = lambda ks: {int(m.group(1)) for k in ks for m in [re.search(r"\.layers\.(\d+)\.", k)] if m and not k.startswith("mtp.") and "vision" not in k}
if lay(idx) != lay(ref_idx): fail.append("decoder layer indices differ")
# 5) sidecars the reference ships
for f in ("config.json", "generation_config.json", "tokenizer_config.json", "tiktoken.model", "tokenization_qwen4.py",
          "encoding_qwen4.py", "processing_qwen4.py", "qwen4_detector.py", "preprocessor_config.json", "processor_config.json",
          "video_preprocessor_config.json"):
    if not os.path.exists(f"{out}/{f}"): fail.append(f"{f} missing")
# summary
bits = collections.Counter(json.dumps(v, sort_keys=True) for v in qdicts.values())
size = sum(os.path.getsize(p) for p in glob.glob(f"{out}/*.safetensors"))
print(f"tensors {len(idx)} (reference oQ4e {len(ref_idx)}); modules {len(mo)} (ref {len(mr)}); shards {len(glob.glob(out + '/*.safetensors'))}; weights {size/1e9:.2f} GB")
print("categories", dict(co), "| ref", dict(cr))
print("quantization default", {k: v for k, v in q.items() if not isinstance(v, dict)}, "| per-module specs:", bits.most_common())
hc = {json.dumps(v, sort_keys=True) for k, v in qdicts.items() if "hyper_connection" in k}
print("hyper_connection specs", hc)
print("CHECK_OK" if not fail else "CHECK_FAIL: " + " | ".join(fail[:12]))
