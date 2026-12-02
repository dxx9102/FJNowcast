#!/usr/bin/env bash
set -eo pipefail

cd /HOME/cmafj_klli/cmafj_klli_1/HDD_POOL/dx/FJNowcast
source /HOME/cmafj_klli/cmafj_klli_1/HDD_POOL/dx/envs/fjnowcast/bin/activate
set -u

export FJNOWCAST_RUN_RELEASE_INTEGRATION=1
export FJNOWCAST_ARTIFACT_DIR="outputs/release_sample_rollout/${SLURM_JOB_ID:-manual}"

python - <<'PY'
import onnxruntime as ort
import torch
from fjnowcast.release_sample import DEFAULT_ONNX_PATH, DEFAULT_SAMPLE_PATH

assert torch.cuda.is_available(), "未获得 CUDA GPU"
assert "CUDAExecutionProvider" in ort.get_available_providers(), (
    f"ONNX Runtime 未提供 CUDA provider: {ort.get_available_providers()}"
)
assert DEFAULT_SAMPLE_PATH.is_file(), f"官方 v2 sample 不存在: {DEFAULT_SAMPLE_PATH}"
assert DEFAULT_ONNX_PATH.is_file(), f"官方 v2 ONNX 不存在: {DEFAULT_ONNX_PATH}"
assert DEFAULT_ONNX_PATH.with_name("model.data").is_file(), "model.data 必须与 model.onnx 同目录"
print(torch.cuda.get_device_name(0))
print(ort.get_available_providers())
PY

pytest -q -m release_integration
