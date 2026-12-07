#!/bin/bash
# oMLX v0.8.5 (first release with qwen4_moe) on Linux + NVIDIA via mlx[cuda13]==0.32.5 (the mlx pin of that tag),
# in its own venv (the EXL3 env is not touched). Dependency pins copied from the v0.8.5 pyproject; server-only extras skipped.
set -e
export WORK=${WORK:?}; mkdir -p $WORK/oqcuda/logs; cd $WORK/oqcuda
TAG=v0.8.5
[ -x venv-oq/bin/python ] || uv venv -q --python 3.13 venv-oq
P=venv-oq/bin/python
uv pip install -q --python $P "mlx[cuda13]==0.32.5"
uv pip install -q --python $P "transformers>=5.25.0,<5.26" "huggingface-hub>=1.19.0" "numpy>=1.24.0,<2.4" tqdm pyyaml "jinja2>=3.1.6" rich sentencepiece tiktoken protobuf requests pillow regex "tokenizers>=0.19.0" safetensors psutil "mistral-common>=1.10" pyarrow
uv pip install -q --python $P --no-deps "mlx-lm @ git+https://github.com/ml-explore/mlx-lm@0d4d3d04f8ab7ce4a51e7209e8615755a48ba94d"
uv pip install -q --python $P --no-deps "mlx-vlm @ git+https://github.com/Neywa-Labs/mlx-vlm@36494b42c7676081aa3c14878b3175b90c2fedf4"
[ -d omlx-$TAG ] || { curl -sSL https://github.com/jundot/omlx/archive/refs/tags/$TAG.tar.gz | tar xz; mv omlx-${TAG#v} omlx-$TAG 2>/dev/null || true; }
uv pip install -q --python $P --no-deps ./omlx-$TAG
uv pip freeze --python $P > logs/pip-freeze-venv-oq.txt
$P - <<'PY'
import mlx.core as mx, omlx.oq as oq
from importlib.metadata import version
print("mlx", version("mlx"), "omlx", version("omlx"), "default device", mx.default_device(), "cuda", mx.cuda.is_available(), "metal", mx.metal.is_available())
print("cuda_kernel", hasattr(mx.fast, "cuda_kernel"), "HAS_MLX", oq.HAS_MLX)
PY
echo SETUP_OQ_OK
