import sys, json, time
import numpy as np
import mlx.core as mx
import omlx
try:
    import omlx.patches.mlx_vlm_qwen4_exp_compat as c; c.apply_mlx_vlm_qwen4_exp_compat_patch()
except Exception as e: print("patch", e)
from mlx_vlm import load
ref_p, quants = sys.argv[1], sys.argv[2:]
N, L = 8, 256
def logits_for(model, ids):
    out = model.language_model(mx.array(ids)[None])
    lg = out.logits if hasattr(out,"logits") else out
    return lg[0].astype(mx.float32)
rm, rp = load(ref_p, trust_remote_code=True)
tok = rp.tokenizer if hasattr(rp,"tokenizer") else rp
text = open("wikitext2_test.txt").read()
ids = tok.encode(text[:200000])
chunks = [ids[i*L:(i+1)*L] for i in range(N)]
ref = []
for ch in chunks:
    lg = logits_for(rm, ch); lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True); mx.eval(lp); ref.append(np.array(lp))
del rm
res = {}
for q in quants:
    qm, _ = load(q, trust_remote_code=True)
    kls, agree, n = [], 0, 0
    for ch, rlp in zip(chunks, ref):
        lg = logits_for(qm, ch); qlp = np.array(lg - mx.logsumexp(lg, axis=-1, keepdims=True))
        kl = (np.exp(rlp) * (rlp - qlp)).sum(-1)       # KL(ref || quant) per token
        kls.append(kl); agree += (rlp.argmax(-1) == qlp.argmax(-1)).sum(); n += kl.size
    kls = np.concatenate(kls)
    res[q] = dict(mean_kld=float(kls.mean()), median_kld=float(np.median(kls)), p99_kld=float(np.percentile(kls,99)), top1_agree=float(agree/n), tokens=int(n))
    print(q, res[q], flush=True)
    del qm
json.dump(res, open("kld_"+ref_p.strip("/").split("/")[-1]+".json","w"), indent=1)
