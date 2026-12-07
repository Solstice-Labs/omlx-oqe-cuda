# omlx-oqe-cuda
## DISCLAIMER : WIP still, PRs, issues and discussions welcome
Runtime wrapper that runs current oMLX oQe on NVIDIA GPUs (Linux) without editing oMLX's source.

`install("cuda")` routes:

- `omlx.oq._code_refine_kernel` to `mx.fast.cuda_kernel`, with a 1:1 CUDA transcription of oMLX's `_CODE_REFINE_SOURCE` (one thread per `(row, group)`; only the thread index and the clamp/rint spellings change from Metal to CUDA)
- the weighted LSQ scale refit to oMLX's own pure-MLX `_weighted_lsq_refit` (the reference that upstream's `test_metal_lsq_refit_matches_reference` checks the Metal kernel against)

`install("numpy")` uses a numpy transcription of the same refine loop, for validation.

## Versions

Tested with:

- oMLX **v0.8.5** (first release with `qwen4_moe`)
- **mlx[cuda13] 0.32.5** (the mlx pin of that oMLX tag)
- NVIDIA **RTX PRO 6000**

See `logs/setup.log` and `logs/pip-freeze-venv-oq.txt`.

## Setup and run

The scripts expect the tree under `$WORK/oqcuda`.

```bash
export WORK=/path/to/workdir
mkdir -p "$WORK"
cp -a . "$WORK/oqcuda"
cd "$WORK/oqcuda"
./setup_oq085cuda.sh
```

Check the refine kernel against the numpy reference:

```bash
venv-oq/bin/python -u test_refine_kernel.py
```

Quantize a model with full oQe (MTP kept) on CUDA:

```bash
# python run_oq_cuda.py <src> <out> <level> <e|p> <cuda|numpy|off> <gpu|cpu> [imatrix_samples] [seq_len]
venv-oq/bin/python -u run_oq_cuda.py src/Qwen3.5-0.8B out/q08-oQ3.5e 3.5 e cuda gpu
```

`e` is oQe, `p` is plain oQ, `off` is oQe with the output refine step skipped (A/B only).

The original validation runs:

```bash
./run_tiny.sh    # tiny models, CUDA vs numpy
./run_08b.sh     # Qwen3.5-0.8B oQ / oQe-no-refine / full oQe at 3.5 and 5, then KLD
venv-oq/bin/python -u cmp_out.py out/dir-a out/dir-b
```

## Results

All of the following used oMLX v0.8.5 + mlx 0.32.5 on an RTX PRO 6000. Raw logs are in `logs/`.

### Kernel vs numpy reference

`test_refine_kernel.py` (`logs/test_refine_kernel.log`): the CUDA kernel is byte-identical to the numpy reference at **3 / 4 / 5 / 8 bits** and group sizes **32 / 64 / 128** (codes equal 1.000000, `max|delta diff|` 0). The host-loop path through oMLX's `_refine_affine_codes` also produced identical packed words at 3 and 4 bits.

### End-to-end on a tiny `qwen4_moe`

Full current oQe, refine step included, finished on `optimum-intel-internal-testing/tiny-random-qwen4-moe` on CUDA in 46.2 s (`logs/tiny4moe_fa_oQ4e_cuda.log`; 122 tensors refined).

On the tiny Qwen3.8 flash-next model, CUDA vs numpy-on-GPU was also byte-identical end-to-end (572 / 572 tensors, `logs/cmp_tinyfn_gpu.log`).

### Qwen3.5-0.8B KLD vs BF16

wikitext-2 test (Salesforce/wikitext), 2,048 tokens (8 × 256, full vocab). Lower is better. Numbers from `logs/kld_q08.log` and `results/kld_q08.json`.

| level | plain oQ | oQe, no refine | full oQe |
| --- | ---: | ---: | ---: |
| oQ3.5 | 0.3641 | 0.2290 | **0.1643** |
| oQ5 | 0.02495 | 0.01865 | **0.01404** |

## Caveats

- The KLD table is one small model. Do not treat it as a 35B result; the gain may be smaller there.
- There is no Mac / Metal comparison in this repo.
- CPU vs CUDA end-to-end outputs are not byte-identical, because of bf16 calibration numerics (`logs/cmp_tinyfn.log`, `logs/cmp_tinyfn_cpu_sharedimat.log`). CUDA vs numpy-on-the-same-GPU is byte-identical.

## License

Apache License 2.0. The refine-kernel body is transcribed from [oMLX](https://github.com/jundot/omlx) (also Apache-2.0). See `LICENSE` and `NOTICE`.

## Qwen4-35B-A3B scripts (`qwen4/`)

The exact scripts used to build the SolsticeAI Qwen4-35B-A3B oQ3.5e/5e/6e/8e MLX quants on an NVIDIA RTX PRO 6000 (Dec 2026):
`setup_oqmain.sh` (oMLX main @4fb81c92 + pinned deps), `run_oq_qwen4.py` (oQe build with the CUDA refine port),
`oq_check.py` (completeness check vs the source), `smoke_qwen4.py` (load + generate), `run_oq6.sh` (the oQ6e pipeline; its upload
step calls a separate HF upload helper not included here), `gpu_gate.py` (waits for GPU room). Set `WORK` to your working directory.
