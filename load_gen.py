import sys, json
import omlx
import mlx.core as mx
from omlx.utils.model_loading import lm_load_compat
p=sys.argv[1]
try:
    from mlx_vlm import load, generate
    from mlx_vlm.utils import load as vload
except Exception as e: print("imp",e)
import omlx.patches.mlx_vlm_qwen4_exp_compat as c
try: c.apply_mlx_vlm_qwen4_exp_compat_patch()
except Exception as e: print("patch",e)
from mlx_vlm.utils import load_model, get_model_path
from mlx_vlm.generate import generate
from mlx_vlm import load as ml
model, proc = ml(p, trust_remote_code=True)
tok = proc.tokenizer if hasattr(proc,"tokenizer") else proc
r = generate(model, proc, "The capital of France is", max_tokens=12, verbose=False)
print("GEN:", repr(getattr(r,"text",r))[:200])
