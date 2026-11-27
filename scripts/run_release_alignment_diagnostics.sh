#!/usr/bin/env bash
set -eo pipefail

cd /HOME/cmafj_klli/cmafj_klli_1/HDD_POOL/dx/FJNowcast
source /HOME/cmafj_klli/cmafj_klli_1/HDD_POOL/dx/envs/fjnowcast/bin/activate
set -u

artifact_dir="outputs/release_alignment/${SLURM_JOB_ID:-manual}"
mkdir -p "$artifact_dir/tmp"
export TMPDIR="$PWD/$artifact_dir/tmp"

python - <<'PY'
import onnxruntime as ort
import torch

assert torch.cuda.is_available(), "release alignment requires CUDA"
providers = ort.get_available_providers()
assert "CUDAExecutionProvider" in providers, f"missing CUDAExecutionProvider: {providers}"
print(f"CUDA device: {torch.cuda.get_device_name(0)}")
print(f"ONNX Runtime providers: {providers}")
PY

python -m fjnowcast.release_alignment \
  --artifact-dir "$artifact_dir" \
  --device cuda
