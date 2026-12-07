# (a) CUDA refine kernel vs the numpy reference on identical inputs; (b) oMLX's own _refine_affine_codes host loop
# run once with each kernel. Prints code agreement and the Hessian objective before/after.
import time, numpy as np, mlx.core as mx, omlx.oq as oq
import oqe_cuda as oc
rng = np.random.default_rng(0)
def direct(T, GS, ROWS, NE, bits):
    X = rng.standard_normal((4 * GS, GS)).astype(np.float32)
    H = np.stack([(X.T @ X) / len(X) * (1 + 0.1 * i) for i in range(NE)]).astype(np.float32)
    H += np.eye(GS, dtype=np.float32) * 3 * np.diagonal(H, axis1=1, axis2=2)[:, :, None] * np.eye(GS, dtype=np.float32)
    codes = rng.integers(0, (1 << bits), (T, GS)).astype(np.float32)
    s = rng.uniform(0.005, 0.05, T).astype(np.float32); s[::97] = 0
    res = (rng.standard_normal((T, GS)) * 0.02).astype(np.float32)
    tmpl = [("T", T), ("GS", GS), ("ROWS", ROWS), ("QMAX", (1 << bits) - 1), ("PASSES", 2)]
    t0 = time.time()
    qc, dc = oc.cuda_refine_kernel()(inputs=[mx.array(codes), mx.array(s), mx.array(res), mx.array(H)], template=tmpl,
        grid=(T, 1, 1), threadgroup=(min(256, T), 1, 1), output_shapes=[(T, GS)] * 2, output_dtypes=[mx.float32] * 2)
    mx.eval(qc, dc); tc = time.time() - t0
    t0 = time.time(); qn, dn = oc.refine_reference(codes, s, res, H, T, GS, ROWS, (1 << bits) - 1, 2); tn = time.time() - t0
    qc = np.array(qc); dc = np.array(dc)
    print(f"direct T={T} GS={GS} bits={bits}: codes equal {np.mean(qc == qn):.6f}, rows identical {np.mean((qc == qn).all(1)):.6f}, "
          f"codes moved {np.mean(qn != codes):.3f}, max|delta diff| {np.abs(dc - dn).max():.3e}, cuda {tc:.2f}s numpy {tn:.2f}s", flush=True)
for bits in (3, 4, 5, 8):
    direct(4 * 512, 64, 512, 4, bits)
direct(8 * 256, 32, 256, 8, 4); direct(2 * 256, 128, 256, 2, 4)

# (b) through oMLX's host code (_refine_affine_codes -> _refine_code_block), expert-shaped tensor
NE, R, IN, GS = 4, 256, 512, 64
w = mx.array((rng.standard_normal((NE, R, IN)) * 0.02).astype(np.float32))
X = mx.array(rng.standard_normal((NE, 2048, IN)).astype(np.float32))
gram = oq._shrunk_gram(mx.matmul(X.transpose(0, 2, 1), X) / 2048)
for bits in (3, 4):
    packed, scales, biases = mx.quantize(w.reshape(-1, IN), group_size=GS, bits=bits)
    packed = packed.reshape(NE, R, -1); scales = scales.reshape(NE, R, -1); biases = biases.reshape(NE, R, -1)
    outs = {}
    for mode in ("cuda", "numpy"):
        oc.install(mode); t0 = time.time()
        r = oq._refine_affine_codes(w, packed, scales, biases, gram, bits, GS)
        outs[mode] = r; print(f"  host loop {mode} bits={bits}: before {r[1]:.6e} after {r[2]:.6e} (-{100*(1-r[2]/r[1]):.2f}%) {time.time()-t0:.1f}s", flush=True)
    a, b = np.array(outs["cuda"][0]), np.array(outs["numpy"][0])
    print(f"host loop bits={bits}: packed words equal {np.mean(a == b):.6f}", flush=True)
print("TEST_REFINE_DONE")
