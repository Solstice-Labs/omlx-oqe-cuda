# Load + generate smoke test of a Qwen4 oQ checkpoint with mlx-vlm + oMLX's vendored Qwen4 runtime, off-Mac.
# usage: python smoke_qwen4.py <model_dir> <gpu|cpu> [nowindow]
# nowindow: route the n-gram (PLE) lookup to its portable gather path instead of the Metal-only windowed kernel.
import sys, time
import mlx.core as mx
from omlx._torch_stub import install as _torch_stub; _torch_stub()  # as the oMLX app does: xgrammar imports torch, never uses it
p, dev = sys.argv[1], sys.argv[2]
if dev == "gpu":
    import gpu_gate; gpu_gate.wait(gpu_gate.dir_gb(p) + 6, "smoke " + p)
mx.set_default_device(mx.gpu if dev == "gpu" else mx.cpu)
import omlx.patches.mlx_vlm_qwen4_exp_compat as c
c.apply_mlx_vlm_qwen4_exp_compat_patch()
if "nowindow" in sys.argv[3:]:
    import mlx_vlm.models.qwen4_exp.language as L
    for n in dir(L):
        k = getattr(L, n)
        if isinstance(k, type) and hasattr(k, "_windowed_lookup"):
            k._windowed_lookup = lambda self, *a, **kw: None; print("portable PLE lookup:", n, flush=True)
from mlx_vlm import load
from mlx_vlm.generate import generate
t = time.time()
model, proc = load(p, trust_remote_code=True)
print("loaded in", round(time.time() - t, 1), "s on", mx.default_device(), "active_gb", round(mx.get_active_memory() / 1e9, 2), flush=True)
for prompt in ["The capital of France is", "def fibonacci(n):"]:
    t = time.time()
    r = generate(model, proc, prompt, max_tokens=24, verbose=False, temperature=0.0)
    print("GEN:", repr(prompt), "->", repr(getattr(r, "text", r))[:300], "|", round(time.time() - t, 1), "s", flush=True)
