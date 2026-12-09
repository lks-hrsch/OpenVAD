# pyannote

pyannote `segmentation-3.0` through pyannote.audio 4.2.0, one row `pyannote`. It is the labelled **non-causal upper
bound**: it runs on the whole file and gets no speed figure.

## Upstream

| | |
|---|---|
| Project | https://huggingface.co/pyannote/segmentation-3.0 and https://github.com/pyannote/pyannote-audio |
| Pin | `pyannote.audio==4.2.0`, `torch==2.11.0`, `torchaudio==2.11.0` (CPU wheels on Linux) |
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

**Placement.** pyannote stamps output frame i at the middle of its receptive field, `sliding_window[i].middle`, which is
sample `270 i + 495.5` (`Binarize` builds its timestamps from it, and `SlidingWindow.closest_frame` looks a time up by the
frame middle). The hop that frame i describes is therefore the 270 samples around that middle, `[270 i + 360, 270 i + 630)`
(the half sample is dropped), and `end_sample` is its end, `min(270 i + 630, n_samples)`. The plan's rule, `270 (i + 1)`,
treats frame i as the hop `[270 i, 270 (i + 1))`, which is 360 samples (22.5 ms, two grid frames) earlier than where
upstream puts it; it was not used. See "Parity with upstream" for the counts of both.

Frames whose hop starts after the end of the file describe padding only and are dropped: the adapter emits
`max(1, ceil((n - 360) / 270))` pairs, only the last of which is clipped to the file length. The model returns `ceil(n / 270)`
frames, and one more at some lengths (seen at n = 27,000, 160,000 and 176,000); the adapter raises if it returns fewer than
it needs.

## Default threshold

0.5. `VoiceActivityDetection.__init__` in `pyannote/audio/pipelines/voice_activity_detection.py` (pyannote.audio 4.2.0)
sets `onset = offset = 0.5` for a powerset model. Its `default_parameters` name `min_duration_on = min_duration_off = 0.0`
only under the id `pyannote/segmentation-3.0.0` and raise `NotImplementedError` for any other id, so no minimum durations
are documented for this model and none are applied. The score differs: the pipeline takes the hard argmax of the powerset,
reduces it to "any speaker" with `np.max` and Hamming-averages that over the overlapping windows (a vote share), while this
adapter averages the soft `1 - P(non-speech)`, as the harness specification asks.

## Parity with upstream

Checked on 2026-12-09 with `pyannote.audio` 4.2.0 and `torch` 2.11.0+cpu (one thread) on three real `librivad-small` files:
71,280 samples (a multiple of 270), 142,720 and 381,100 samples, 3,720 grid frames in all. `pyannote-parity.py` (kept with
the lane report, not in the repository) runs the adapter through the driver's `stream_file` on each file read-only and whole,
and compares it with pyannote's own objects: a separately built `Inference` with the same hook, and the `Inference` the
`VoiceActivityDetection` pipeline builds (hard argmax, `np.max` over speakers).

- **Values.** The adapter's probabilities equal the separately built `Inference`'s on every frame (maximum difference 0),
  so the dict input, the batching and the frame dropping change nothing.
- **Frame counts.** The model returns 265, 529 and 1,412 frames; the adapter emits 263, 528 and 1,411 (`ceil((n - 360) /
  270)`). On the real weights `n` = 1, 100, 360, 361, 630, 631, 991, 1,000, 27,000, 52,345, 160,000, 160,001 and 176,000 give
  the expected pair count, strictly increasing ends, a first end of `min(n, 630)` and a last end of exactly `n`.
- **Placement.** Each 10 ms grid frame is matched to the model frame upstream's own `SlidingWindow.closest_frame` picks. The
  driver's hold looks at the end of each grid frame ("end"); a lookup by the grid frame's middle ("middle") is the other
  natural reading. Grid frames whose probability differs from upstream's, and decisions at 0.5 that differ:

| `end_sample` rule | frames, by end | decisions, by end | frames, by middle | decisions, by middle |
|---|---|---|---|---|
| `270 i + 630` (shipped) | 0 | 0 | 1,100 | 3 |
| `270 (i + 1)` (the plan's) | 3,709 | 17 | 3,710 | 20 |
| `270 i + 765` (Binarize holds frame i from its middle to the next one) | 1,786 | 5 | 686 | 2 |

  The shipped rule is the exact counterpart of upstream's lookup at the grid frame's end. The 1,100 frames by middle are the
  driver's end-based rule (owner, 2026-12-08), not the adapter: a 10 ms grid frame ends inside one 16.875 ms hop and its
  middle often inside the neighbouring one. The plan's rule puts every frame 360 samples (22.5 ms) earlier than upstream.
- **Score.** Upstream's pipeline score is a vote share of hard decisions, the harness uses the soft probability, so values
  are not comparable; decisions at 0.5 differ in 65 of 3,720 frames (1.7 percent) for the shipped rule (by end), 80 for the
  plan's rule and 68 for the Binarize rule. That is the score definition, not the placement.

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

pytest and every import of `pyannote.audio` print a `torchcodec` warning (its native library is not found); it is harmless
because the adapter passes waveforms, not file names.

## Measured

Peak resident memory on 2026-12-09 (`measure_rss.sh pyannote pyannote none`, whole-file `predict` on 11 files of
`librivad-small` including the longest, 647,300 samples): 557.8 MB. `peak_rss_mb = 670` in `system.toml` is that peak plus 20
percent, rounded up to 10 MB. `Inference` runs 10 s windows in batches of 8, so memory grows only slowly with the file
(the waveform, the aggregation arrays and the output): on synthetic noise, one thread, the peak was 542 MB for 40 s, 584 MB
for 5 min and 656 MB for 15 min, against 429 MB after loading the model. Plan 07b checks the figure against the longest
medium file.

## Notes

A non-causal system gets no speed figure, so there is no timing for this row.

Files shorter than 10 s are zero-padded by `Inference`; the adapter accepts any length from one sample up.

### Dependency licences

All 104 distinct packages of the lock (106 entries: `torch` and `torchaudio` appear once per platform) were listed with
their licences; none is GPL, AGPL, evaluation-only or unlicensed, so `pyproject.toml` has no `override-dependencies`. uv fetches the packages into this adapter's own environment; nothing is
redistributed. "Loaded" means imported by `import openvad_adapter_pyannote`.

| Package | Licence | Required by | Loaded |
|---|---|---|---|
| `certifi` 2026.11.20 | MPL-2.0 | `requests` | yes |
| `tqdm` 4.70.1 | MPL-2.0 AND MIT | `pyannote.audio` | yes |
| `primePy` 1.3 | MIT (PyPI classifier and GitHub; the wheel has no licence file) | `torch-pitch-shift` | yes |
| `scikit-learn` 1.9.1 | BSD-3-Clause (its `COPYING` also quotes LGPL text for bundled code) | `pyannote.audio` | no |

`soundfile` 0.14.0, a dependency of the driver, is BSD-3-Clause and its wheel bundles libsndfile (LGPL-2.1).
