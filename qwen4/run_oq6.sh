#!/bin/bash
# oQ6e fresh build (2026-12-07), same recipe as oQ3.5e/5e/8e: oMLX main @4fb81c92 + CUDA refine-kernel port
# (run_oq_qwen4.py: app-default imatrix 128x512 adaptive to 1024, enhanced, preserve_mtp, streamed calibration),
# imatrix collected fresh. -> completeness check (oq_check.py) -> only if CHECK_OK: upload straight to the PUBLIC
# SolsticeAI/Qwen4-35B-A3B-MLX/oQ6e/ + verify (hfpub.py; on failure immediately to Solstice-AI/Qwen4-35B-A3B-MLX)
# -> load + generate smoke test (waits for GPU room). Never deletes anything.
export WORK=${WORK:?}; cd $WORK/oqcuda; mkdir -p logs out
P=$WORK/oqcuda/venv-oqm/bin/python; SRC=$WORK/src/Qwen4-35B-A3B
IMC=$WORK/oqcuda/out/Qwen4-35B-A3B-oqe-imatrix-s128-l512.npz
ts(){ date -u +%FT%TZ; }; step(){ echo "$(ts) $*" | tee -a logs/OQ_PROGRESS.log; }
gpu_free(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
L=6; name=Qwen4-35B-A3B-oQ${L}e-mtp; o=out/$name
if ! grep -q '^DONE' logs/oq_$L.log 2>/dev/null; then
  [ -e $o ] && { step "BLOCKED $name: $o exists from an unfinished run"; exit 1; }
  until [ "$(gpu_free)" -ge $((40*1024)) ]; do sleep 60; done
  step "build $name start (gpu free $(gpu_free) MiB, mem limit 36 GB)"
  $P -u run_oq_qwen4.py $SRC $o $L $IMC 36 > logs/oq_$L.log 2>&1 || { step "BUILD_FAIL $name: $(grep -v '^PROGRESS' logs/oq_$L.log | tail -2 | tr '\n' ' ')"; exit 1; }
  step "build $name done: $(grep '^DONE' logs/oq_$L.log)"
fi
$P oq_check.py $o $L $SRC > logs/oq_${L}_check.txt 2>&1
step "check $name: $(tail -1 logs/oq_${L}_check.txt) | $(head -1 logs/oq_${L}_check.txt)"
grep -q CHECK_OK logs/oq_${L}_check.txt || { step "NO_UPLOAD $name (check failed)"; exit 1; }
if ! grep -q UPLOAD_VERIFIED logs/pub_oq_$L.log 2>/dev/null; then
  $P -u $WORK/hfpub.py $o SolsticeAI/Qwen4-35B-A3B-MLX oQ${L}e > logs/pub_oq_$L.log 2>&1
  step "upload SolsticeAI/Qwen4-35B-A3B-MLX/oQ${L}e (public): $(tail -1 logs/pub_oq_$L.log)"
  if ! grep -q UPLOAD_VERIFIED logs/pub_oq_$L.log; then
    $P -u $WORK/hfpub.py $o Solstice-AI/Qwen4-35B-A3B-MLX oQ${L}e > logs/pub2_oq_$L.log 2>&1
    step "FALLBACK upload Solstice-AI/Qwen4-35B-A3B-MLX/oQ${L}e: $(tail -1 logs/pub2_oq_$L.log)"
  fi
fi
grep -q '^GEN:' logs/smoke_oq_$L.log 2>/dev/null || $P -u smoke_qwen4.py $o gpu nowindow > logs/smoke_oq_$L.log 2>&1
step "smoke $name: $(grep '^GEN:' logs/smoke_oq_$L.log | tr '\n' ' ' || tail -2 logs/smoke_oq_$L.log | tr '\n' ' ')"
step OQ6_DONE
