#!/bin/bash
# Qwen3.5-0.8B (real weights): oMLX v0.8.5 plain oQ vs oQe without the refine step vs full oQe (CUDA refine port),
# at oQ3.5 and oQ5, then KLD vs the BF16 model on wikitext-2 test (8 x 256 tokens, full vocab).
cd "${WORK:?}/oqcuda"; P=venv-oq/bin/python; mkdir -p out logs
[ -s wikitext2_test.txt ] || $P - <<'PY'
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
p = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
open("wikitext2_test.txt", "w").write("".join(pq.read_table(p).column("text").to_pylist()))
PY
S=src/Qwen3.5-0.8B
for L in 3.5 5; do
  $P -u run_oq_cuda.py $S out/q08-oQ$L  $L p cuda gpu > logs/q08_oQ${L}.log 2>&1
  $P -u run_oq_cuda.py $S out/q08-oQ${L}e-norefine $L e off  gpu > logs/q08_oQ${L}e_norefine.log 2>&1
  $P -u run_oq_cuda.py $S out/q08-oQ${L}e  $L e cuda gpu > logs/q08_oQ${L}e.log 2>&1
done
$P -u kld.py $S out/q08-oQ3.5 out/q08-oQ3.5e-norefine out/q08-oQ3.5e out/q08-oQ5 out/q08-oQ5e-norefine out/q08-oQ5e > logs/kld_q08.log 2>&1
du -sb out/q08-* > logs/q08_sizes.txt
echo Q08_DONE > logs/q08.done
