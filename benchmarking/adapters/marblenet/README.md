# marblenet

NVIDIA Frame-VAD MarbleNet v2.0 (multilingual, 91,378 parameters) through NeMo, one row `marblenet`. **Non-causal in
this benchmark**: it runs on the whole file.

## Upstream

| | |
|---|---|
| Project | https://huggingface.co/nvidia/Frame_VAD_Multilingual_MarbleNet_v2.0 (the capitals matter in the API id) |
| Pin | `nemo_toolkit[asr]==2.3.0`, `torch==2.11.0` (CPU wheels on Linux), `pyarrow<26` |
| Code licence | Apache-2.0 (NeMo) |
| Weights | revision `9d25eb877d9edab5101ccc843edd04787a6c72c4`, not gated: `frame_vad_multilingual_marblenet_v2.0.nemo`, 501,760 bytes, SHA-256 `84bda37e925ac6fd740c2ced55642cb79f94f81348e1fa0db992ca50d4b09706` |
| Weights licence | NVIDIA Open Model License (Hugging Face `license: other`); used for benchmarking only, never redistributed |

A `.nemo` file is a tar with a pickled checkpoint; the adapter checks the SHA-256 before `restore_from`.

`pyproject.toml` drops three of NeMo's dependencies with `override-dependencies` (owner, 2026-12-08): `texterrors`, which
needs `Levenshtein` (GPL), `g2p-en`, which needs `Distance` (GPL), and `kaldiio`, whose licence file allows evaluation of
one paper's methods only. The adapter imports none of them. NeMo features that do, such as text-to-phoneme conversion or
Kaldi file input, will not work in this environment.

## What a pair means

The preprocessor is a 25 ms window, 10 ms stride, 80-bin mel front end without normalisation; the first convolution has
stride 2, so there is one output frame per 20 ms (T = n // 320 + 1 for n samples). The probability is
`softmax(logits)[..., 1]`. Output frame i describes samples `[320 i, 320 (i + 1))`, which is where upstream's
`vad_utils.binarization` places it, and `end_sample` is that hop end, clipped to the file length.

The driver's hold gives a 10 ms frame the last pair whose `end_sample` is not past the frame end. On the 10 ms grid every
probability therefore arrives one frame (10 ms) later than in upstream's placement, and the first frame is 0.0. When n is
a multiple of 320 the last two pairs share `end_sample` = n, so the final 10 ms frame takes the extra output frame T - 1
and the one before it never reaches the grid.

NeMo 2.3.0 offers no streaming mode for this model, and the receptive field reaches about 1.45 s into the future and 1.44 s
into the past (measured on a 12 s signal by changing audio far from one frame and watching the output). So the system is
whole-file and labelled non-causal, as the [harness spec](../../../docs/project/spec/benchmark-harness.md) records. A
block-wise emulation with a fixed 1.5 s margin would be causal with about 1.5 s of latency; it is not built (owner, 2026-12-08).
`push` only collects; `flush` runs the model once. Inputs shorter than 512 samples are zero-padded, because the STFT reflect
padding rejects them.

## Default threshold

0.5: the model card classifies "frames above 0.5 as speech" and `PostProcessingParams` in
`nemo/collections/asr/parts/utils/vad_utils.py` defaults `onset` and `offset` to 0.5.

The harness scores the raw probability at 0.5. Upstream's `examples/asr/conf/vad/frame_vad_infer_postprocess.yaml` (v2.3.0,
the config named in the model card's RTTM command) builds segments with `onset` and `offset` 0.3, `pad_onset` and
`pad_offset` 0.2 s, `min_duration_on` and `min_duration_off` 0.2 s, and no smoothing; its comment says these parameters
are not tuned on large datasets. None of this is applied here. On the four parity files below the speech share on the 10 ms
grid is 0.843 for the raw probability above 0.5, 0.899 above 0.3 and 0.930 for upstream's segments.

## Parity with upstream

Checked on 2026-12-08 with `nemo_toolkit` 2.3.0 and `torch` 2.11.0+cpu against upstream's own
`examples/asr/speech_classification/frame_vad_infer.py` from the v2.3.0 tag, run with the yaml above, `num_workers=1`,
`vad.model_path` set to the pinned `.nemo` file and no GPU, on four real `librivad-small` files (34,560 to 647,300
samples, 3,102 output frames). The adapter got each file read-only and whole through the driver's `stream_file`.

The script wraps the model call in `torch.amp.autocast`, which is bfloat16 on CPU. With that switched off (a wrapper
replaces `torch.amp.autocast` with a no-op before running the script), every frame equals the adapter's at the four
decimals the script writes, with the same frame count on every file. As shipped, 48 of the 3,102 frames are equal at four
decimals, the largest difference is 0.018 and two decisions at 0.5 differ. The adapter runs float32, as the model card's
PyTorch snippet does.

## Setup and checks

Run everything from the repository root. The driver refuses to start unless the single-thread variables are set.

```sh
export OPENVAD_DATA_DIR=<the data directory, absolute>
# NixOS only: uv's Python does not see the system certificates, so downloads fail without
# export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
uv sync --project benchmarking/adapters/marblenet --locked
uv run --project benchmarking/adapters/marblenet python -m openvad_bench_driver fetch --adapter openvad_adapter_marblenet --weights-dir "$OPENVAD_DATA_DIR/models/marblenet"
uv run --project benchmarking/adapters/marblenet pytest benchmarking/adapters/marblenet
uv run --project benchmarking/adapters/marblenet ruff check benchmarking/adapters/marblenet
uv run --project benchmarking/adapters/marblenet ruff format --check benchmarking/adapters/marblenet
```

`just bench-verify marblenet` loads the real weights and prints `marblenet is non-causal: nothing to verify`: the driver has no check for
whole-file systems.

## Measured

Peak resident memory on 2026-12-08 (`measure_rss.sh marblenet marblenet none`, whole-file `predict` on 11 files of
`librivad-small` including the longest): 592.1 MB. `peak_rss_mb = 720` in `system.toml` is that peak plus 20 percent,
rounded up to 10 MB.

## Notes

A non-causal system gets no speed figure, so there is no timing for this row.

The model card lists LibriSpeech among both its training and its testing data without naming the splits;
`librivad-small` is built from LibriSpeech test-clean.

### Dependency licences

These packages of the locked set are not permissively licensed. uv fetches them into this adapter's own environment;
nothing is redistributed. "Loaded" means imported while the adapter builds its detector and runs a file.

| Package | Licence | Required by | Loaded |
|---|---|---|---|
| `text-unidecode` 1.3 | Artistic or GPL, at the user's choice | `nemo_toolkit` | yes |
| `soxr` 1.2.0 | LGPL-2.1-or-later | `librosa` | no |
| `num2words` 0.5.14 | LGPL | `nemo_toolkit[asr]` | no |

`certifi` and `tqdm` are under MPL-2.0, the licence of this repository.
