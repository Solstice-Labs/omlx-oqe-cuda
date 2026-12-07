#!/bin/bash
# tiny-model end-to-end runs of oMLX v0.8.5 oQ4e with the runtime port: CUDA (GPU) vs numpy reference (CPU), plus qwen4_moe
cd "${WORK:?}/oqcuda"; P=venv-oq/bin/python; mkdir -p out logs
$P -u dl_test_models.py > logs/dl_test_models.log 2>&1
$P -u run_oq_cuda.py src/tiny-qwen38fn out/tinyfn-oQ4e-cuda 4 e cuda gpu 16 128 > logs/tinyfn_oQ4e_cuda.log 2>&1
$P -u run_oq_cuda.py src/tiny-qwen38fn out/tinyfn-oQ4e-npcpu 4 e numpy cpu 16 128 > logs/tinyfn_oQ4e_npcpu.log 2>&1
$P -u cmp_out.py out/tinyfn-oQ4e-cuda out/tinyfn-oQ4e-npcpu > logs/cmp_tinyfn.log 2>&1
$P -u run_oq_cuda.py src/tiny-qwen4moe out/tiny4moe-oQ4e-cuda 4 e cuda gpu 16 128 > logs/tiny4moe_oQ4e_cuda.log 2>&1
echo TINY_DONE > logs/tiny.done
