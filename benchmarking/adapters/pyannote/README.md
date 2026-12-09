# pyannote

pyannote `segmentation-3.0` through pyannote.audio 4.2.0, one row `pyannote`. It is the labelled **non-causal upper
bound**: it runs on the whole file and gets no speed figure.

## Upstream

| | |
|---|---|
| Project | https://huggingface.co/pyannote/segmentation-3.0 and https://github.com/pyannote/pyannote-audio |
| Pin | `pyannote.audio==4.2.0` (wheel SHA-256 `8ad0b9e4d7dacbe2d9bc20871d0435379edd0a8a6f257e7bb92bebf3e0f47fc3`), `huggingface-hub>=2.6`, `torch==2.11.0`, `torchaudio==2.11.0` (CPU wheels on Linux); `torchcodec` is excluded, see Dependency licences |
| Code licence | MIT |
| Weights | Hugging Face `pyannote/segmentation-3.0` at revision `e66f3d3b9eb0873085418a7b813d3b369bf160bb`, **gated**: `pytorch_model.bin`, 5,905,440 bytes, SHA-256 `da85c29829d4002daedd676e012936488234d9255e65e86dfab9bec6b1729298` |
| Weights licence | MIT, behind a Hugging Face access form |

Downloading needs the login of an account that accepted the model's conditions: `HF_TOKEN` (a read token) in `.env`, which
`just` loads, or in the environment, or the login `hf auth login` stored. `fetch` calls `huggingface_hub.hf_hub_download`
without a token argument, so it takes the environment first and the stored login second, and it raises a message naming
both when Hugging Face answers 401 or 403. It downloads into a temporary directory next to the weights and moves the file
into place only after the SHA-256 matched. On an NFS share it prints a harmless "Could not set the permissions" line. The
weights are never redistributed. `pytorch_model.bin` is a pickle: the adapter checks the SHA-256 before
`Model.from_pretrained` reads it. pyannote.audio 4 can export usage telemetry; the adapter sets
`PYANNOTE_METRICS_ENABLED=0` before importing it.

## What a pair means

The model outputs log-probabilities over seven powerset classes (up to two of three speakers); class 0 is the empty set, so
speech is `1 - exp(logp[0])`. `Inference(skip_conversion=True, pre_aggregation_hook=...)` applies that to every 10 s window
(1 s step) before the Hamming overlap-add, so the output is one speech probability per frame of the model's receptive field
(991 samples wide, 270 samples = 16.875 ms apart, starting at sample 0). Every frame depends on audio on both sides, so
`push` only collects and `flush` runs the model once.

**Placement.** The criterion, for every non-causal row, is that each 10 ms grid frame gets the output upstream itself would
assign to that frame's time. pyannote stamps output frame i at the middle of its receptive field,
`sliding_window[i].middle`, which is sample `270 i + 495.5` (`Binarize` builds its timestamps from it, and
`SlidingWindow.closest_frame` looks a time up by the nearest frame middle). The grid labels are per-frame majorities, so a
grid frame's time is its centre, `160 f + 80`: it gets the model frame whose middle is nearest that centre. Frames i and i + 1
swap at the point halfway between their middles, `270 i + 630.5`; grid centres are whole samples, so there is no tie. The
driver's non-causal hold keys a grid frame by its end, which is its centre plus 80 samples, and takes the first pair whose
`end_sample` reaches it. So frame i must carry `end_sample = min(270 i + 630 + 80, n_samples) = min(270 i + 710, n_samples)`,
and frame i serves the grid ends in `(270 i + 440, 270 i + 710]`. The plan's `270 (i + 1)` puts every frame 440 samples
(27.5 ms) before that, and the first round's `270 i + 630` (the same lookup keyed by the grid frame's end) 80 samples (5 ms);
neither was kept. See "Parity with upstream" for the counts.

Frames that serve no grid end inside the file describe padding only and are dropped: the adapter emits
`max(1, ceil((n - 440) / 270))` pairs, only the last of which is clipped to the file length. The model returns `ceil(n / 270)`
frames, and one more at some lengths (seen at n = 27,000, 160,000 and 176,000); the adapter raises if it returns fewer than
it needs. Limit: the driver keys the short last grid frame of a file by the file end, so when that frame's own centre lies
past the swap point of the last pair, upstream's lookup would pick the next model frame, which the hold cannot reach; this
costs at most one grid frame per file (4 of the 29 lengths below).

## Default threshold

0.5. `VoiceActivityDetection.__init__` in `pyannote/audio/pipelines/voice_activity_detection.py` (pyannote.audio 4.2.0)
sets `onset = offset = 0.5` for a powerset model. Its `default_parameters` name `min_duration_on = min_duration_off = 0.0`
only under the id `pyannote/segmentation-3.0.0` and raise `NotImplementedError` for any other id, so no minimum durations
are documented for the pipeline's own defaults for this model; the model card's voice activity detection example sets both
to 0.0 and no minimum durations are applied here. The score differs: the pipeline takes the hard argmax of the powerset,
reduces it to "any speaker" with `np.max` and Hamming-averages that over the overlapping windows (a vote share), while this
adapter averages the soft `1 - P(non-speech)`, as the harness specification asks.

## Parity with upstream

Checked on 2026-12-09 with `pyannote.audio` 4.2.0 and `torch` 2.11.0+cpu (one thread, no `torchcodec`) on three real
`librivad-small` files: 71,280 samples (a multiple of 270), 142,720 and 381,100 samples, 3,720 grid frames in all. The
check runs the adapter through the driver's `stream_file` on each file read-only and whole, and compares it with pyannote's
own objects: a separately built `Inference` with the same hook, and the `Inference` the `VoiceActivityDetection` pipeline
builds (hard argmax, `np.max` over speakers). Each grid frame `[160 f, min(160 (f + 1), n))` is matched to the model frame
`SlidingWindow.closest_frame` picks for its centre (the criterion) and, as a second line, for its end (what the driver's hold
keys on).

- **Values.** The adapter's probabilities equal the separately built `Inference`'s on every frame (maximum difference 0),
  so the dict input, the batching and the frame dropping change nothing.
- **Frame counts.** The model returns 265, 529 and 1,412 frames; the adapter emits 263, 527 and 1,410 (`ceil((n - 440) /
  270)`). On the real weights 29 lengths from 1 to 176,001 samples (including 159 to 161, 359 to 361, 440, 441, 629 to 631, 710,
  711, 980, 981, 991, 27,000, 71,280, 159,840, 160,000, 160,001, 160,270, 175,770, 176,000 and 176,001) give the expected pair
  count, strictly increasing ends, a first end of `min(n, 710)` and a last end of exactly `n`; the centre lookup agrees on
  every grid frame except the short last one at n = 710, 980, 160,001 and 160,270 (the limit above).
- **Placement.** Grid frames whose probability differs from upstream's, and decisions at 0.5 that differ, out of 3,720:

| `end_sample` rule | frames, by centre | decisions, by centre | frames, by end | decisions, by end |
|---|---|---|---|---|
| `270 i + 710` (shipped) | 0 | 0 | 1,100 | 3 |
| `270 i + 630` (first round: the lookup keyed by the grid end) | 1,098 | 3 | 2 | 0 |
| `270 (i + 1)` (the plan's) | 3,706 | 20 | 3,707 | 17 |
| `270 i + 765` (Binarize holds frame i from its middle to the next one) | 686 | 2 | 1,786 | 5 |

  The shipped rule is the exact counterpart of upstream's lookup at the grid frame's centre. The 1,100 frames by end are
  the other natural reading, not an error of the adapter: a grid frame's end often lies in the next model frame's range.
  The two frames of the `270 i + 630` row by end are the tail of the file, where that row reuses the shipped rule's pairs.
- **Score.** Upstream's pipeline score is a vote share of hard decisions, the harness uses the soft probability, so values
  are not comparable; decisions at 0.5 differ in 68 of 3,720 frames (1.8 percent) for the shipped rule (by centre), 84 for
  the plan's rule and 68 for the Binarize rule. That is the score definition, not the placement.

## Setup and checks

Run everything from the repository root. The driver refuses to start unless the single-thread variables are set.

```sh
export OPENVAD_DATA_DIR=<the data directory, absolute>
# NixOS only: uv's Python does not see the system certificates, so downloads fail without
# export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
# a Hugging Face login for the gated model: HF_TOKEN=<read token> (`just` loads it from .env) or `hf auth login`
uv sync --project benchmarking/adapters/pyannote --locked
uv run --project benchmarking/adapters/pyannote python -m openvad_bench_driver fetch --adapter openvad_adapter_pyannote --weights-dir "$OPENVAD_DATA_DIR/models/pyannote"
uv run --project benchmarking/adapters/pyannote pytest benchmarking/adapters/pyannote
uv run --project benchmarking/adapters/pyannote ruff check benchmarking/adapters/pyannote
uv run --project benchmarking/adapters/pyannote ruff format --check benchmarking/adapters/pyannote
```

`just bench-verify pyannote` loads the real weights and prints `pyannote is non-causal: nothing to verify`: the driver has no
check for whole-file systems.

pytest and every import of `pyannote.audio` print a `torchcodec` warning ("No module named 'torchcodec'"); it is harmless
because the adapter passes waveforms, not file names.

## Measured

Peak resident memory on 2026-12-09 (`measure_rss.sh pyannote pyannote none`, whole-file `predict` on 11 files of
`librivad-small` including the longest, 647,300 samples): 557.0 MB. `peak_rss_mb = 670` in `system.toml` is that peak plus 20
percent, rounded up to 10 MB. `Inference` runs 10 s windows in batches of 8, so memory grows only slowly with the file
(the waveform, the aggregation arrays and the output): on synthetic noise, one thread, the peak was 542 MB for 40 s, 584 MB
for 5 min and 656 MB for 15 min, against 429 MB after loading the model. Plan 07b checks the figure against the longest
medium file.

## Notes

A non-causal system gets no speed figure, so there is no timing for this row.

Files shorter than 10 s are zero-padded by `Inference`; the adapter accepts any length from one sample up.

### Dependency licences

All 104 distinct packages of the previous lock were listed with their licences; none is GPL, AGPL, evaluation-only or
unlicensed. One needed a ruling: `torchcodec` 1.0.0 (BSD-3-Clause) bundles NVIDIA's `libnvjpeg` under the CUDA EULA in its
Linux wheel, so `pyproject.toml` excludes it with `override-dependencies` (controller, 2026-12-09). pyannote.audio imports it
only for audio decoding, which the adapter never uses, and tolerates its absence (it warns, see above). The lock now has
105 entries, 103 distinct packages (`torch` and `torchaudio` appear once per platform). uv fetches the packages into this
adapter's own environment; nothing is redistributed. "Loaded" means imported by `import openvad_adapter_pyannote`.

| Package | Licence | Required by | Loaded |
|---|---|---|---|
| `certifi` 2026.11.20 | MPL-2.0 | `requests` | yes |
| `tqdm` 4.70.1 | MPL-2.0 AND MIT | `pyannote.audio` | yes |
| `primePy` 1.3 | MIT (PyPI classifier and GitHub; the wheel has no licence file) | `torch-pitch-shift` | yes |
| `numpy` 2.5.5 | BSD-3-Clause; bundles OpenBLAS (BSD-3-Clause) | `pyannote.audio` and others | yes |
| `scipy` 1.18.1 | BSD-3-Clause; bundles `libgfortran` (GPL-3.0 with the GCC Runtime Library Exception) and `libquadmath` (LGPL-2.1-or-later) | `pyannote.audio` and others | yes |
| `scikit-learn` 1.9.1 | BSD-3-Clause; bundles `libgomp` (GPL-3.0 with the GCC Runtime Library Exception) | `pyannote.audio` | no |
| `torch` 2.11.0+cpu | BSD-3-Clause; ships `libgomp` (same exception) | adapter | yes |

`soundfile` 0.14.0, a dependency of the driver, is BSD-3-Clause and its wheel bundles libsndfile (LGPL-2.1). `pillow`'s
wheel bundles libraries such as libjpeg-turbo, libpng and libwebp under their own permissive licences.
