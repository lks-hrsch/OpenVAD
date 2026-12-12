# librivad-vit

The ViT-MFCC detector of the LibriVAD paper (arXiv 2512.17281), three rows. It is a **non-causal** upper bound:
the features are normalised per file, so it runs on the whole file and gets no speed figure.

| Row | Checkpoint | Score | Part of the comparison |
|---|---|---|---|
| `librivad-vit` | the released medium checkpoint trained on LibriSpeech | softmax probability of class 1 | yes |
| `librivad-vit-concat` | the released medium checkpoint trained on LibriSpeechConcat | softmax probability of class 1 | yes |
| `librivad-vit-logit` | the same file as `librivad-vit` | `sigmoid(l1 / 8)` of the class-1 logit | no: a check variant, `default = false` in `system.toml`, run only with `--system librivad-vit-logit` |

## Upstream

| | |
|---|---|
| Project | https://github.com/zhenghuatan/LibriVAD (`Eval-ViT-MFCC/`), commit `29234bb66e04cd98281dfa7d4667edb3ed39bbc7` |
| Code | `_kwt.py` and `_mfcc.py` are vendored and adapted from `KWT3_vad.py`, `mfcc.py` and `auc_bdnn.py` (`enframe`) (MIT, see `NOTICE`); the model code goes back to https://github.com/wdjose/keyword-transformer (MIT), which adapts the Vision Transformer of https://github.com/lucidrains/vit-pytorch (MIT, Copyright (c) 2020 Phil Wang). The files stay under this repository's MPL-2.0 header with the upstream notices kept (owner, 2026-12-08) |
| Weights | Hugging Face dataset `LibriVAD/LibriVAD` at revision `bc641946f7df3a9515eb87d4ea194374f03a2dd3`, not gated. `Eval-ViT-MFCC/medium-models/LibriSpeech_vit_MFCC/model_epoch_50.model`, 21,492,764 bytes, SHA-256 `a2f086ae049af95d34ddd1124811cebb7ecfde5c06566628c81c907074365555`, stored locally as `medium-LibriSpeech.model` (rows `librivad-vit` and `librivad-vit-logit`). `Eval-ViT-MFCC/medium-models/LibriSpeechConcat_vit_MFCC/model_epoch_50.model`, 21,492,764 bytes, SHA-256 `df0e3763dea838bc6c791dd3e20c7ff3cdddbd3783331a32cdc0c3efc36a866d`, stored locally as `medium-LibriSpeechConcat.model` (row `librivad-vit-concat`). Both hashes are those of the downloaded files; the Concat one equals the LFS object id the repository tree lists for it |
| Weights licence | CC BY-NC-SA 4.0 for both checkpoints (the licence field of the repository card covers the whole repository): benchmarking only, never committed, never redistributed; `bench-fetch` downloads them |

The dataset fetcher (`just fetch librivad`) leaves `Eval-ViT-MFCC/` out; `bench-fetch` of any of the three rows downloads both
checkpoints listed in `CHECKPOINTS` (`fetch` takes every checkpoint the rows use), each once. The paper does not say which of the
six released ViT-MFCC checkpoints (small, medium, large, each trained on LibriSpeech or LibriSpeechConcat) its tables use;
the adapter runs the two medium ones. Run `just bench-fetch librivad-vit-concat` before a run: a weights directory that holds
only `medium-LibriSpeech.model` is not skipped by the scheduler, so the Concat job fails loudly and names that command.

Each checkpoint is loaded with `torch.load(..., weights_only=True)` and `strict=True`. Both files load into the one
`build_model()`, which shows identical parameter names and tensor shapes and no more (the number of heads and the norm order
carry no parameters). The configuration comes from upstream: `KWT3_vad.py` at the pinned commit sets one configuration at
module level (lines 336 to 348: depth 12, 3 heads, width 192, MLP width 768, `pre_norm = 'False'`), with no branch on the
model size or the training set (the model directory comes from `dir.txt`). `main_vit.sh` (same commit) names the
medium directory `medium-models/${trndatabase}_vit_MFCC` and sets 50 epochs, but its loop runs `for size in small` (line 111), so it
does not show how the released medium checkpoints were produced.

## What a pair means

Features (`_mfcc.py`): peak normalisation of the whole file, 25 ms Hamming window, 10 ms shift, pre-emphasis 0.97, 24 mel
triangles, 512-point FFT, log, DCT, c0 dropped, 12 coefficients plus log energy, deltas and delta-deltas (39 dimensions),
then per-file mean and variance normalisation over all frames. The model (`_kwt.py`): 12 transformer layers, 3 heads of 64,
width 192, MLP 768, on windows of 100 frames; the last window is zero-padded after the normalisation and its logits cut back,
as upstream's `auc_Vit.auc_acc` does. For the two softmax rows `softmax(logits)[1]` is the speech probability (upstream decides by
the argmax, the same as above 0.5); the logit row publishes `sigmoid(l1 / 8)` instead ("The logit row").

Frame i covers samples `[160 i, 160 i + 400)`, the 25 ms window whose majority label upstream trains and scores the
frame on. Its pair is stamped with that window's end, `end_sample = min(n_samples, 160 i + 400)`, so the driver's
non-causal hold (first pair whose `end_sample` is at least the grid frame's end) puts MFCC frame i on 10 ms grid frame i + 1,
the grid frame that holds the window's centre (12.5 ms after its start). The number of frames is `floor((n - 240) / 160)`,
one pair per frame; every window end lies inside the file (the `min` is a guard that never binds), the first grid frame
takes the first pair, and the last grid frames take the last pair.

Derivation. On the real per-sample labels of 24 `librivad-small` files (146 speech/non-speech transitions, 16,785 frames; a
one-off check, not part of the committed code), upstream's own `mfcc` majority label of MFCC frame i equals the benchmark's
10 ms grid label (speech if more than half of the frame's 160 samples are) of frame i + 1 in all 16,785 frames, and differs
from that of frame i at every one of the 146 transitions. On 200 random step-label sequences (1,950 transitions, random
phase) it differs from the grid label of frame i + 1 in 493 of 199,600 frames, from that of frame i in 1,455, of frame i + 2
in 2,443 and of frame i - 1 in 3,401. Stamping the hop end `160 (i + 1)` instead (grid frame i) would put each probability
about 10 ms before the labels the model was trained on; the two placements differ in 28 of the 3,549 decisions at 0.5 on the
three parity files below.

The trained model uses `PreNorm`: upstream passes `pre_norm='False'`, a non-empty string, so the switch is truthy. The state
dictionary loads either way, only the output differs, so `build_model` fixes `PreNorm`.

Two inputs have no upstream behaviour and are handled like this. Fewer than 100 frames (under 16,240 samples, 1.0 s): upstream's
`split_data_into_sequences` raises on them, so its own evaluation cannot score such a file; the adapter zero-pads the one
window as it does the remainder window of a longer file. Digital silence and files of 400 to 559 samples (one frame, whose
standard deviation is NaN upstream): the features are zeros. Files under 400 samples (not one frame) give no pairs.

## Default threshold

0.5 on the softmax probability: upstream scores the class-1 logit and decides by `argmax`; no other threshold is documented.

The harness ranks by the probability, upstream's own AUC by the raw class-1 logit, so AUC and AP of the softmax rows are not
the paper's figures computed the same way; the decision at 0.5 is the same. On the 24 labelled files above the pooled AUC
against upstream's own labels is the same to six digits for both scores (0.981094).

The logit row keeps the shared `default_threshold = 0.5`. For `sigmoid(l1 / 8)` that means `l1 > 0`, whereas upstream decides by
`l1 > l0`, a softmax probability above 0.5. So the logit row's binary metrics use `l1 > 0`, not upstream's decision, and are
not comparable with the other two rows (owner decision, 2026-12-12). AUC, AP and EER do not depend on the threshold. The
results table marks the row "(check variant)".

## The logit row

`librivad-vit-logit` ranks by the score upstream's own AUC uses, the class-1 logit `l1`, mapped into [0, 1] by
`sigmoid(l1 / 8)` (`_score.py`) because the harness stores probabilities. The map is non-decreasing within each of torch's two
sigmoid loops (the vector loop for the full blocks of a call, the scalar loop for its tail); at the seam between them
near-tied logits can swap by at most 1.2e-7 (`_score.py`). The scale 8 keeps the map from saturating inside the
range the checkpoint produces: in float32 the output is exactly 1.0 from `l1` = 133.084, and it ties more as `l1` grows (the
module docstring of `_score.py` has the widths). It is strictly increasing on integer logits from -100 to 100 and valid only
below about 100 in magnitude.

Measured range of the real logits: on five `librivad-small` files of different noise type, SNR and utterance (Babble at
-5 dB, SSN at 0 dB, Street at 5 dB, Office at 10 dB, Nature at 20 dB, 247 to 1,197 frames each; a one-off check with the
`medium-LibriSpeech` checkpoint, not part of the committed code), the largest `|l1|` is 4.24 (class-1 logits from -2.9 to 4.2),
far below 100. The committed test `test_real_logits_stay_below_the_saturation_range` repeats the bound on synthetic audio
when the weights are present.

## Parity with upstream

The checks below use the `medium-LibriSpeech` checkpoint only; the Concat one is covered by the strict load and the template's
tests.

Checked on 2026-12-09 with `torch` 2.11.0+cpu, `numpy` 2.5.5 and `scipy` 1.18.1 against upstream's own functions at the
pinned commit (`mfcc`, `cmvn`, `enframe`, the model classes with `pre_norm='False'` and `auc_Vit.split_data_into_sequences`,
extracted with `ast`; upstream's scripts are never imported or run), by a scratch script that is not committed (no
committed test pins the port or the placement, so re-run the script after any change of `uv.lock`):

- Features: bitwise equal on synthetic signals of 1.234, 3.7 and 12 s (121, 368 and 1,198 frames), on 14 lengths around
  the frame and window boundaries (560, 561, 719, 720, 16,239, 16,240, 16,241, 16,399, 16,400, 16,480, 32,239, 32,240,
  32,241 and 32,400 samples) and on the three real files below. At 400 and 559 samples (one frame) upstream's standard
  deviation is NaN and the adapter gives zeros, with the same frame count.
- Model: `torch.equal` on the logits of upstream's `KWT` and the vendored one with the real checkpoint.
- Pair count: the adapter emits as many pairs as upstream has frames at every one of those lengths, none ends past the
  file, and a 399-sample file gives none.
- Scores: on three real `librivad-small` files (166,960, 166,960 and 233,800 samples) all 3,543 probabilities equal the
  scores of upstream's window loop bit for bit, so 0 decisions differ at 0.5.
- Placement: the driver's hold puts the 3,549 grid frames of those files exactly where upstream's label window puts
  them (MFCC frame f - 1 on grid frame f): 0 differing frames and 0 differing decisions. That 0 holds by construction (the
  reference is the arithmetic of the rule), so it checks the hold, not the rule. The rule is checked by the label counts of
  "What a pair means" (shift +1 agrees best, and the script fails if another shift does); the hop-end placement would
  differ from the reference in 3,538 grid frames and 28 decisions.

Two limits of "bitwise equal". It holds for upstream reading the dataset's 16-bit wav, which is what the script feeds it.
The benchmark's cache holds float WAVs (exactly 16-bit samples / 32768); upstream's own code fed those computes partly in
float32 and differs in the low digits (26 of 26 files, 4,841 of 22,541 probabilities, 0 decisions; a one-off check). And
upstream's `speech_wave` takes `numpy.abs` of the 16-bit samples, so a sample of -32768 wraps and its peak ignores it, while
the adapter's peak does not: features differ by up to 1.5e-3 and probabilities by 3e-4, 0 decisions of 671 in a probe. No
`librivad-small` file holds -32768 (0 of 2,160); a `librivad-medium` file should be checked once before its run.

## Setup and checks

Run everything from the repository root. The driver refuses to start unless the single-thread variables are set.

```sh
export OPENVAD_DATA_DIR=<the data directory, absolute>
# NixOS only: uv's Python does not see the system certificates, so downloads fail without
# export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
uv sync --project benchmarking/adapters/librivad-vit --locked
uv run --project benchmarking/adapters/librivad-vit python -m openvad_bench_driver fetch --adapter openvad_adapter_librivad_vit --weights-dir "$OPENVAD_DATA_DIR/models/librivad-vit"
uv run --project benchmarking/adapters/librivad-vit pytest benchmarking/adapters/librivad-vit
uv run --project benchmarking/adapters/librivad-vit ruff check benchmarking/adapters/librivad-vit
uv run --project benchmarking/adapters/librivad-vit ruff format --check benchmarking/adapters/librivad-vit
```

`just bench-verify librivad-vit` loads the real weights and prints `librivad-vit is non-causal: nothing to verify`: the driver has no check for
whole-file systems. The end-sample and cut-file standard tests are skipped for a non-causal system, so pytest reports six skipped tests (two per row).

## Measured

Peak resident memory of the row `librivad-vit` (the `medium-LibriSpeech` checkpoint) on 2026-12-09 (`measure_rss.sh librivad-vit
librivad-vit none`, whole-file `predict` on 11 files of `librivad-small` including the longest): 358.1 MB. The other two rows
share the architecture and the features; their peak is not measured separately.
On 2026-12-12 `peak_rss_mb` was raised from 430 to 710 MB: the largest `peak_rss_mb` in the `meta.json` of the first
baseline runs of the row `librivad-vit` was 703 MB on the workstation (`librivad-medium`) and 536 MB on phobos
(`openvad-medium`) (`docs/project/notes/baseline-results.md`), rounded up to 10 MB.
The budget is per adapter, so `librivad-vit-concat` and `librivad-vit-logit` use it too, assumed equal to the measured peak
of `librivad-vit`.

Memory grows with file length, because the features of the whole file are computed in one piece: 252 MB after loading the
model, then about 2 MB per second of audio (peak 320 MB for 40 s, 486 MB for 120 s, 836 MB for 300 s of noise).
The budget rests on the baseline runs above, which cover `librivad-medium` and `openvad-medium` only. By the growth
figures a 900 s clip of `ava` needs about 2 GB (252 MB + 900 s * 2 MB per second, extrapolated, not measured), more than
the budget, and the scheduler admits jobs by the budget alone.

## Notes

A non-causal system gets no speed figure, so there is no timing for any of the three rows.

Upstream's `mfcc` prints `Mismatch Label and feature frames` when run by a parity check; it is harmless: with SciPy 1.11 or
later `stats.mode` returns a 1-D array, so upstream's label check compares 1 with the frame count. The features are not
affected.

### Dependency licences

Every package of the locked set is permissively licensed (MIT, BSD, Apache-2.0, PSF-2.0, MIT-0); nothing is excluded.
The bundled runtime libraries of the wheels are listed in [../README.md](../README.md).
