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
stride 2, so there is one output frame per 20 ms. The probability is `softmax(logits)[..., 1]`.

**Placement.** Output frame i describes samples `[320 i, 320 (i + 1))`, the interval NeMo's own timestamps give it:
`vad_utils.binarization` turns a run of speech frames a to b into the segment from `20 a` to `20 (b + 1)` ms, and
`align_labels_to_frames` pairs frame i with the 10 ms labels `2 i` and `2 i + 1`. `end_sample` is that hop end, clipped to
the file length, so on the 10 ms grid each probability covers the grid frames of its own hop (one for a clipped last hop).
NeMo's other code reads a frame as an instant: its default evaluation labels (`frame_vad_infer_load_manifest`, 20 ms
labels) and `convert_labels_to_speech_segments` take frame i as the state at sample `320 i`, which is also the middle of
the receptive field. Where upstream's readings differ, the placement follows the interval its own timestamps give the
frame. The instant reading would stamp `min(n, 320 i + 240)`; it differs from the shipped placement on every odd grid frame.

The model returns n // 320 + 1 frames for n samples (2 for inputs under 512 samples, which are zero-padded). The adapter
emits the ceil(n / 320) frames whose hop starts inside the file, so it drops upstream's last frame when n is a multiple of
320, and it raises if the model returns fewer.

NeMo 2.3.0 offers no streaming mode for this model, and the receptive field is symmetric: output frame i depends on audio
from 1.45 s before to 1.45 s after sample `320 i` (feature frames `2 i - 145` to `2 i + 145` of the 10 ms front end, plus
its 25 ms window), measured as the gradient support of one frame on the real model, with symmetric padding in all 20
convolutions. So the system is whole-file and labelled non-causal, as the
[harness spec](../../../docs/project/spec/benchmark-harness.md) records. A block-wise emulation with a fixed 1.5 s margin
would be causal with about 1.5 s of latency; it is not built (owner, 2026-12-08).
`push` only collects; `flush` runs the model once. Inputs shorter than 512 samples are zero-padded, because the STFT reflect
padding rejects them.

## Default threshold

0.3: `onset` and `offset` under `vad.parameters.postprocessing` in upstream's
`examples/asr/conf/vad/frame_vad_infer_postprocess.yaml` at NeMo v2.3.0 (commit
`2b03b748bb7d28e4e382df3d085078c6146d174e`), the config the model card's RTTM command names (owner, 2026-12-08). The
model card itself gives 0.5 only as an example: "(e.g., classifying frames above 0.5 as speech and others as silence or
noise)".

The harness scores the raw probability at 0.3. The same yaml also pads every segment by 0.2 s (`pad_onset`,
`pad_offset`) and applies minimum durations of 0.2 s to speech and silence (`min_duration_on`, `min_duration_off`); its
comment says these parameters are not tuned on large datasets. The padding and the minimum durations are not applied
here. On the four parity files below the speech share on the 10 ms grid is 0.899 for the harness and 0.930 for upstream's
segments.

## Parity with upstream

Checked on 2026-12-08 with `nemo_toolkit` 2.3.0 and `torch` 2.11.0+cpu against upstream's own
`examples/asr/speech_classification/frame_vad_infer.py` from the v2.3.0 tag, run with the yaml above, `num_workers=1`,
`vad.model_path` set to the pinned `.nemo` file and no GPU, on four real `librivad-small` files (34,560 to 647,300
samples). The adapter got each file read-only and whole through the driver's `stream_file`. It emits 3,101 frames where
the script writes 3,102: the 34,560-sample file is a multiple of 320.

The script wraps the model call in `torch.amp.autocast`, which is bfloat16 on CPU. With that switched off (a wrapper
replaces `torch.amp.autocast` with a no-op before running the script), all 3,101 frames equal the adapter's at the four
decimals the script writes. As shipped, 48 of them are equal at four decimals, the largest difference is 0.018 and two
decisions at 0.3 differ. The adapter runs float32, as the model card's PyTorch snippet does. On the 10 ms grid the
driver's placement equals upstream's on all 6,201 frames of these files.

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

pytest reports `DeprecationWarning`s from NeMo's tar extraction (`save_restore_connector.py`).

`just bench-verify marblenet` loads the real weights and prints `marblenet is non-causal: nothing to verify`: the driver has no check for
whole-file systems.

## Measured

Peak resident memory on 2026-12-08 (`measure_rss.sh marblenet marblenet none`, whole-file `predict` on 11 files of
`librivad-small` including the longest): 592.1 MB.
`peak_rss_mb` is 980 MB. The baseline runs on phobos (`docs/project/notes/baseline-results.md`) peak at 937 MB
(`librivad-medium`), 927 MB (`openvad-medium`) and 970 MB (8 kHz and telephone conditions).

## Notes

A non-causal system gets no speed figure, so there is no timing for this row.

Upstream's script splits files longer than `prepare_manifest.split_duration` (400 s in the yaml); the adapter never
splits. Memory grows with file length, and `peak_rss_mb` comes from the first baseline runs on `librivad-medium` and
`openvad-medium`. On longer files the adapter alone peaks at 754 MB for 300 s, 1,164 MB for 900 s and 1,792 MB for 1,800 s,
about 0.7 MB per second (measured on 2026-12-22): the scheduler adds that for the dataset's longest file
(`GROWTH_MB_PER_S` in the front's `schedule.py`) and leaves the row out of `picovoice`, whose one file lasts 19.9 h. Check
the split rule before running a dataset with files longer than 400 s.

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

The bundled runtime libraries of the wheels are listed in [../README.md](../README.md).
