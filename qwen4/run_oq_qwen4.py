# Qwen4 oQ<level>e on Linux/NVIDIA: oMLX main (see setup_oqmain.sh) quantize_oq_streaming with the oqe_cuda runtime port
# (oQe refine kernel -> mx.fast.cuda_kernel; weighted LSQ refit -> oMLX's own pure-MLX _weighted_lsq_refit).
# Settings = oMLX app defaults (imatrix 128 samples x 512, adaptive) + enhanced=True, preserve_mtp=True,
# trust_remote_code=True, stream_calibration=True (one decoder layer resident; real weights, no proxy).
# usage: python run_oq_qwen4.py <src> <out> <level> <imatrix_cache.npz> [mem_limit_gb]
# One imatrix cache shared by all levels, like the oMLX app (it names the cache after the source, not the level).
import sys, time, traceback, logging, json
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
import mlx.core as mx
from omlx._torch_stub import install as _torch_stub; _torch_stub()  # as the oMLX app does: xgrammar imports torch, never uses it
src, out, level, imcache = sys.argv[1:5]
lim = float(sys.argv[5]) if len(sys.argv) > 5 else 0
mx.set_default_device(mx.gpu)
if lim:  # keep headroom for the other GPU jobs (EXL3) on the same card
    mx.set_memory_limit(int(lim * 1e9)); mx.set_cache_limit(int(4e9))
import oqe_cuda
oqe_cuda.install("cuda")
from omlx.oq import quantize_oq_streaming
from importlib.metadata import version
level = float(level); level = int(level) if level.is_integer() else level
print("omlx", version("omlx"), "mlx", version("mlx"), "| device:", mx.default_device(), "| metal:", mx.metal.is_available(), "| mem_limit_gb", lim, flush=True)
t = time.time()
def prog(*a):
    print("PROGRESS", *[str(x)[:120] for x in a], flush=True)
try:
    quantize_oq_streaming(src, out, level, progress_callback=prog, trust_remote_code=True, enhanced=True,
        preserve_mtp=True, stream_calibration=True, imatrix_cache_path=imcache)
    print("DONE", out, round(time.time() - t, 1), "s", "peak_gb", round(mx.get_peak_memory() / 1e9, 2), flush=True)
except Exception:
    traceback.print_exc(); print("FAILED", flush=True); sys.exit(1)
