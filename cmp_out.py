# byte-exact tensor-by-tensor comparison of two oQ output dirs (raw safetensors bytes; no dtype conversion)
import sys, glob, json, struct, numpy as np
a, b = sys.argv[1], sys.argv[2]
def load(d):
    t = {}
    for p in glob.glob(f"{d}/*.safetensors"):
        with open(p, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); base = 8 + n
        for k, v in h.items():
            if k != "__metadata__": t[k] = (p, base, v)
    return t
def raw(e):
    p, base, v = e; s, t = v["data_offsets"]
    return np.fromfile(p, np.uint8, count=t - s, offset=base + s), v["dtype"], v["shape"]
ta, tb = load(a), load(b)
print("tensors", len(ta), len(tb), "same names", set(ta) == set(tb))
eq = ne = 0; worst = []; by = {}
for k in sorted(set(ta) & set(tb)):
    x, dx, sx = raw(ta[k]); y, dy, sy = raw(tb[k])
    if dx == dy and sx == sy and np.array_equal(x, y): eq += 1
    else:
        ne += 1; frac = float(np.mean(x != y)) if x.shape == y.shape else 1.0; worst.append((frac, k, dx))
print(f"identical tensors {eq}, different {ne}")
for f, k, d in sorted(worst, reverse=True)[:12]: print(f"  {k} [{d}]: {100*f:.3f}% bytes differ")
