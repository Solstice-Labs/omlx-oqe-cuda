#!/bin/bash
# oMLX main @4fb81c92 (2026-12-06, after v0.8.5): adds the Qwen4 oQ fixes merged after v0.8.5:
#   #5930 trust_remote_code for the streamed oQe refine tokenizer load (Qwen4 oQe failed at the refine step without it)
#   #5938 read source shards from the safetensors index
#   #6000 pin Qwen4 hyper-connection projections to 8-bit g64 (fused HC path; lower KL)
# Same dependency pins as v0.8.5 (pyproject unchanged): mlx[cuda13]==0.32.5, mlx-lm/mlx-vlm commits below. Own venv.
set -e
export WORK=${WORK:?}; cd $WORK/oqcuda; mkdir -p logs
SHA=4fb81c921ea520b6187284792a60370288ccfaa2
[ -x venv-oqm/bin/python ] || uv venv -q --python 3.13 venv-oqm
P=venv-oqm/bin/python
uv pip install -q --python $P "mlx[cuda13]==0.32.5"
uv pip install -q --python $P "transformers>=5.25.0,<5.26" "huggingface-hub>=1.19.0" "numpy>=1.24.0,<2.4" tqdm pyyaml "jinja2>=3.1.6" rich sentencepiece tiktoken protobuf requests pillow regex "tokenizers>=0.19.0" safetensors psutil "mistral-common>=1.10" pyarrow
uv pip install -q --python $P --no-deps "mlx-lm @ git+https://github.com/ml-explore/mlx-lm@0d4d3d04f8ab7ce4a51e7209e8615755a48ba94d"
uv pip install -q --python $P --no-deps "mlx-vlm @ git+https://github.com/Neywa-Labs/mlx-vlm@36494b42c7676081aa3c14878b3175b90c2fedf4"
[ -d omlx-main-$SHA ] || { curl -sSL https://github.com/jundot/omlx/archive/$SHA.tar.gz | tar xz; mv omlx-$SHA omlx-main-$SHA; }
uv pip install -q --python $P --no-deps ./omlx-main-$SHA
# Qwen4's tokenization_qwen4.py imports xgrammar. oMLX ships it as its "grammar" extra (bundled in the app) with
# torch replaced by omlx._torch_stub; same pins, no torch:
uv pip install -q --python $P --no-deps "xgrammar==0.2.9" "apache-tvm-ffi==0.1.11"
uv pip freeze --python $P > logs/pip-freeze-venv-oqm.txt
$P - <<'PY'
import mlx.core as mx, omlx.oq as oq, inspect
from importlib.metadata import version
print("mlx", version("mlx"), "omlx", version("omlx"), "device", mx.default_device(), "cuda", mx.cuda.is_available(), "metal", mx.metal.is_available())
src = inspect.getsource(oq)
print("fix5930", '{"trust_remote_code": trust_remote_code}' in inspect.getsource(oq._refine_oqe_streamed))
print("fix5938", "model.safetensors.index.json" in inspect.getsource(oq._source_weight_files))
print("fix6000", '"hyper_connection" in path' in src)
print("port targets", all(hasattr(oq, n) for n in ("_code_refine_kernel", "_weighted_lsq_refit", "_weighted_lsq_refit_metal", "_refine_oqe_output")))
PY
echo SETUP_OQM_OK
