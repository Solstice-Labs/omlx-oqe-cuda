# oMLX v0.8.5 quantize_oq_streaming with the oqe_cuda runtime port installed.
# usage: python run_oq_cuda.py <src> <out> <level> <e|p> <cuda|numpy|off> <gpu|cpu> [imatrix_samples] [seq_len]
import sys, time, traceback, logging
logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
import mlx.core as mx
src, out, level, mode, refine, dev = sys.argv[1:7]
nsamp = int(sys.argv[7]) if len(sys.argv) > 7 else 128; seql = int(sys.argv[8]) if len(sys.argv) > 8 else 512
mx.set_default_device(mx.gpu if dev == "gpu" else mx.cpu)
import oqe_cuda
oqe_cuda.install("cuda" if refine == "off" else refine)
if refine == "off":  # A/B only: oQe with the output refine step skipped (what a pre-refine release produces)
    import omlx.oq as _oq
    _oq._refine_oqe_output = lambda *a, **k: (print("[oqe_cuda] refine step disabled for A/B", flush=True), {"status": "skipped", "reason": "disabled for A/B"})[1]
from omlx.oq import quantize_oq_streaming
from importlib.metadata import version
level = float(level); level = int(level) if level.is_integer() else level
print("omlx", version("omlx"), "mlx", version("mlx"), "| device:", mx.default_device(), "| metal:", mx.metal.is_available(), flush=True)
enh = mode == "e"; t = time.time()
try:
    quantize_oq_streaming(src, out, level, progress_callback=lambda p, x: None, trust_remote_code=True, enhanced=enh,
        preserve_mtp=True, imatrix_cache_path=(out + ".imatrix.npz") if enh else "", imatrix_num_samples=nsamp, imatrix_seq_length=seql)
    print("DONE", out, round(time.time() - t, 1), "s", flush=True)
except Exception:
    traceback.print_exc(); print("FAILED", flush=True); sys.exit(1)
