"""Runtime port of oMLX oQe's two Metal kernels for Linux, without editing oMLX's source.

install("cuda"):  omlx.oq._code_refine_kernel -> mx.fast.cuda_kernel with the same body as oMLX's
                  _CODE_REFINE_SOURCE (one thread per (row, group); only the thread index and the
                  clamp/rint spellings change from Metal to CUDA).
install("numpy"): the same refine loop in numpy (vectorized over threads) -- the reference.
Both modes route the weighted LSQ refit to oMLX's own pure-MLX _weighted_lsq_refit (the reference that
upstream's test_metal_lsq_refit_matches_reference checks the Metal kernel against).
"""
import numpy as np
import mlx.core as mx
import omlx.oq as oq

CUDA_REFINE_SOURCE = """
    const unsigned int t = cg::this_grid().thread_rank();
    if (t >= T) return;
    const float* h = hbb + (size_t)(t / ROWS) * GS * GS;
    const float s = scales[t];
    const float qmax = float(QMAX);
    float r[GS];
    float q[GS];
    for (int k = 0; k < GS; ++k) {
        r[k] = res[(size_t)t * GS + k];
        q[k] = codes[(size_t)t * GS + k];
    }
    if (s != 0.0f) {
        for (int p = 0; p < PASSES; ++p) {
            bool moved = false;
            for (int j = 0; j < GS; ++j) {
                float den = s * h[j * GS + j];
                float target = q[j] - r[j] / den;
                if (den == 0.0f || !isfinite(target)) continue;
                float qn = fminf(fmaxf(rintf(target), 0.0f), qmax);
                float dq = qn - q[j];
                if (dq != 0.0f) {
                    for (int k = 0; k < GS; ++k) r[k] += s * dq * h[j * GS + k];
                    q[j] = qn;
                    moved = true;
                }
            }
            if (!moved) break;
        }
    }
    for (int k = 0; k < GS; ++k) {
        out_delta[(size_t)t * GS + k] = s * (q[k] - codes[(size_t)t * GS + k]);
        out_codes[(size_t)t * GS + k] = q[k];
    }
"""

_CUDA_K = None


def cuda_refine_kernel():
    global _CUDA_K
    if _CUDA_K is None:
        _CUDA_K = mx.fast.cuda_kernel(
            name="oqe_code_refine_cuda",
            input_names=["codes", "scales", "res", "hbb"],
            output_names=["out_codes", "out_delta"],
            source=CUDA_REFINE_SOURCE,
        )
    return _CUDA_K


def refine_reference(codes, scales, res, hbb, T, GS, ROWS, QMAX, PASSES):
    """numpy float32 transcription of _CODE_REFINE_SOURCE, vectorized over the T threads."""
    codes = np.asarray(codes, np.float32).reshape(T, GS); res = np.asarray(res, np.float32).reshape(T, GS)
    s = np.asarray(scales, np.float32).reshape(T); h = np.asarray(hbb, np.float32).reshape(-1, GS, GS)
    e = np.arange(T) // ROWS
    q, r = codes.copy(), res.copy()
    active = s != 0
    qmax = np.float32(QMAX)
    for _ in range(PASSES):
        moved = np.zeros(T, bool)
        for j in range(GS):
            hj = h[e, j, :]                       # (T, GS) row j of each thread's block
            den = s * hj[:, j]
            with np.errstate(all="ignore"):
                target = q[:, j] - r[:, j] / den
            ok = active & (den != 0) & np.isfinite(target)
            qn = np.clip(np.rint(target), np.float32(0), qmax).astype(np.float32)
            dq = np.where(ok, qn - q[:, j], np.float32(0)).astype(np.float32)
            chg = dq != 0
            if chg.any():
                r[chg] += (s[chg] * dq[chg])[:, None] * hj[chg]
                q[chg, j] = qn[chg]
            moved |= chg
        active &= moved
        if not active.any():
            break
    delta = s[:, None] * (q - codes)
    return q, delta.astype(np.float32)


class NumpyRefineKernel:
    def __call__(self, inputs, template, output_shapes, output_dtypes, **_):
        t = dict(template)
        mx.eval(*inputs)
        q, d = refine_reference(*[np.array(x) for x in inputs], t["T"], t["GS"], t["ROWS"], t["QMAX"], t["PASSES"])
        return [mx.array(q).reshape(output_shapes[0]), mx.array(d).reshape(output_shapes[1])]


def install(mode: str):
    assert mode in ("cuda", "numpy")
    oq._weighted_lsq_refit_metal = oq._weighted_lsq_refit
    if mode == "cuda":
        oq._code_refine_kernel = cuda_refine_kernel
    else:
        _np_k = NumpyRefineKernel()
        oq._code_refine_kernel = lambda: _np_k
    print(f"[oqe_cuda] installed refine={mode}, lsq_refit=pure-MLX reference, device={mx.default_device()}", flush=True)
