# Official Release Sample

The opt-in `release_integration` test validates the full PyTorch model against
the published FuXi-Nowcast ONNX graph. It loads the read-only files under
`references/FuXi_Nowcast_model`, runs the ONNX first step with
`CUDAExecutionProvider`, releases that session, imports all 311 published
initializers into the PyTorch model, and then runs six autoregressive leads.

The sample adapter preserves the two inference contracts. ONNX receives the
raw 78 channels. PyTorch receives normalized atmosphere channels 0--69 and
physical local channels 70--77; atmosphere channel 69 is transformed as
`log1p(1000 * tp)` before its published mean/std normalization. Future
atmosphere guidance may remain on CPU and is copied one frame at a time during
rollout.

## Prerequisites

- A CUDA-enabled PyTorch installation and a working NVIDIA driver.
- `onnxruntime-gpu` with `CUDAExecutionProvider` available.
- `xarray`, `netCDF4`, and `matplotlib`.
- The official sample, statistics, and ONNX model in `references/`.

The ordinary CPU test suite does not require these resources. The release test
is skipped unless explicitly enabled.

## PowerShell

Run the default suite with the Conda environment:

```powershell
& 'C:\Users\50162\miniconda3\Scripts\conda.exe' run -n fjnowcast pytest -q
```

Run only the release test and save the 2x6 CR comparison figure:

```powershell
$env:FJNOWCAST_RUN_RELEASE_INTEGRATION = '1'
$env:FJNOWCAST_ARTIFACT_DIR = 'outputs/release_sample_rollout'
& 'C:\Users\50162\miniconda3\Scripts\conda.exe' run -n fjnowcast pytest -q -m release_integration
```

The default artifact is
`outputs/release_sample_rollout/cr_obs_vs_prediction_t1_t6.png`. Set
`FJNOWCAST_ARTIFACT_DIR` to choose another output directory; existing files are
not removed.
