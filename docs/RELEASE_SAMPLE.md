# Official Release Sample

The opt-in `release_integration` test validates the full PyTorch model against
the published FuXi-Nowcast v2 ONNX graph. It loads
`references/FuXi_Nowcast_v2/running_data/sample_data/input.nc` and
`model.onnx` (with sibling `model.data`), extracts the graph's named
`v96583`/`v96585` 78-channel statistics, imports the model weights, and runs
six autoregressive leads.

The ONNX graph receives the raw physical 78 channels and performs
normalization, NaN handling, and clipping internally. Environmental TP at
channel 69 is in millimetres and follows `log(1 + max(TP, 0))`. The PyTorch
adapter applies the same transformation and standardization to environmental
channels 0--69; local channels 70--77 remain physical at the public model
boundary. Every ONNX call requests outputs by name (`forecast`, `history`),
uses returned `history` for the next call, and advances the three-frame
environment window.

## Prerequisites

- A CUDA-enabled PyTorch installation and a working NVIDIA driver.
- `onnxruntime-gpu` with `CUDAExecutionProvider` available.
- `xarray`, `netCDF4`, `matplotlib`, and ONNX dependencies used by the project.
- The v2 sample, `model.onnx`, and sibling `model.data` under
  `references/FuXi_Nowcast_v2/running_data/`.

The ordinary CPU test suite does not require these resources. The release test
is skipped unless explicitly enabled.

## Run

Activate the project's packed environment, then run the CPU suite:

```sh
source /HOME/cmafj_klli/cmafj_klli_1/HDD_POOL/dx/envs/fjnowcast/bin/activate
pytest -q
```

The release integration requires one CUDA GPU and `onnxruntime-gpu`. Prepare
the output directory and submit manually:

```sh
mkdir -p outputs
yhbatch -p a800x_595 -G 1 -o outputs/release_sample_%j.log scripts/run_release_sample.sh
```

The integration writes
`outputs/release_sample_rollout/<job-id>/cr_onnx_vs_pytorch_t1_t6.png` by default
(`manual` when run outside Slurm).

The layerwise CUDA diagnostic also requires one GPU and writes into a
job-specific directory. Submit it manually with:

```sh
mkdir -p outputs
yhbatch -p a800x_595 -G 1 -o outputs/release_alignment_%j.log scripts/run_release_alignment_diagnostics.sh
```
