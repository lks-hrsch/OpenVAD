# Data

Nothing in this directory is committed, except this file.

Code finds the data root through `OPENVAD_DATA_DIR` (default `./data`), so it can also point to a NAS mount.

## Fetching

`just fetch <dataset>` with `<dataset>` one of `librispeech`, `alignments`, `ava`, `librivad`, `demand`, `voices`, `callhome`, `swc`, `musan`, `librivad-small`, `librivad-val`, `picovoice`, `common-voice`, `simsamu`, `wham`, `rirs`, `mls`, `fleurs`, `voxpopuli`, `voxcommunis`, `ami`, `speech-commands`.
Each run writes into `$OPENVAD_DATA_DIR/datasets/raw/<dataset>/` (except `alignments`, which writes into `librispeech-alignments/`, and `ava`, which writes into `ava-speech/`; `RAW_NAMES` in `raw.py`) and ends with a `manifest.json` with the keys `dataset`, `licence`, `use`, `sources` (URL and message-digest algorithm 5, SHA-256 or git blob hash per download; see Integrity below), `files`, `bytes`, `tree_sha256` and `retrieved`, plus fetcher-specific ones.
`tree_sha256` is the SHA-256 of the sorted list of `<path>\t<size>` lines of the files counted in `files` (paths relative to the dataset directory), so the same tree fetched on another day has the same digest. `index` records the digest from the manifest, and `publish` refuses a source whose manifest now holds another digest than its index recorded; `verify` reports (does not refuse) a published source whose raw manifests now hold other digests than it recorded. Both compare recorded digests and do not walk the tree. So a re-fetch that changes a path or a size is caught, a re-fetch with the same paths and sizes keeps the digest, and a file changed in place to the same size is caught by nothing here (`just fetch` checks counts and bytes only).
A raw manifest without `tree_sha256` is not accepted: `index` and `publish` refuse the tree, `ready-compare` refuses the VoxCommunis tree, and `verify` reports it as a problem. Fetch the tree again (delete its `manifest.json`, or the whole directory for `ava` and `picovoice`, then run `just fetch <dataset>`).
**Integrity.** One rule: every download is checked against a hash that the code fixes, either written in the code or listed by the host for a pinned revision (Hugging Face), never one that the live server states for whatever file it serves now (a changed upstream file must not change its own check).
Where the publisher gives a hash it is copied into the fetcher: MD5 for `librispeech` (OpenSLR `md5sum.txt`), `alignments` and `demand` (the Zenodo records), `swc`, `wham` and `mls`; SHA-256 for `speech-commands`, the `ava` label and file lists and `common-voice`.
Where it gives none, the hash of the first fetch is pinned in the fetcher: the SHA-256 for `rirs`, an MD5 for `musan`; new pins are SHA-256.
The Hugging Face fetchers (`callhome`, `fleurs`, `simsamu`, `librivad`, `voxcommunis`) pin a revision, which fixes every file; a file in LFS is checked against the SHA-256 of the listing, a file outside LFS against its git blob hash (`oid` of the listing: the SHA-1 of `blob <size>` and a NUL byte followed by the bytes), which the manifest records as `git_blob`.
`picovoice` fetches its pinned commit with `git` (a codeload tarball is not byte-stable); the commit hash covers every file.
The cut audio of `ava` is pinned: `AVA_AUDIO_SHA256` holds the SHA-256 of all 151 cut FLAC files, taken from the manifest of the first fetch (2026-10-31, ffmpeg 9.0.1). The pins hold only for the ffmpeg version that wrote the bytes, because another may encode other bytes and then fails the check (see the re-pin instruction in `sources/ava/fetch.py`). The Nix dev shell ships ffmpeg 8.1.3, so a re-cut there may fail the pins. A re-run whose manifest verifies skips the dataset, so the pins act only on a real re-cut.
`voices`, `voxpopuli` and `ami` have no pins: their pin tables (`VOICES_SHA256`, `VOXPOPULI_SHA256`, `AMI_SHA256`) are empty. The archives are deleted after extraction (the VOiCES devkit, the 12 VoxPopuli tars, the AMI headset archive); the VoxPopuli `annotations/asr_<lang>.tsv.gz` tables and the AMI annotations zip stay on disk. A fetch prints the SHA-256 of every download and records it in the `sources` of the manifest (a run resumed after a kill takes it from the extraction marker); committing that hash to the pin table of the fetcher makes every later fetch check against it.
`librivad`, `librivad-small` and `librivad-val` also check the wav count of every split against `LIBRIVAD_COUNTS`, because the upstream generator prints a failure and goes on.
A tree already on the share is not hashed again by a re-run, which compares file count and bytes only (next paragraph).

A re-run skips a dataset whose manifest verifies (file count and bytes match) and stops with an error if the manifest exists but does not verify (delete `manifest.json` to refetch); `librivad` regenerates the whole set unless its generation finished (marker `.generate-done`), because the upstream generator cannot resume. A fetch holds a lock file `cache/<name>.fetching` in the data dir (and a local lock under `~/.cache/openvad`) so two machines on one share cannot fetch the same dataset; it is removed when the run ends. A run killed on another machine leaves the file behind: delete it by hand once no fetch is running there. The same machine recovers a stale lock on its own.

- `ava` needs `ffmpeg` and `ffprobe` on the PATH (in the Nix dev shell; otherwise install them yourself). It checks the label and file lists and every cut FLAC against pinned SHA-256 hashes.
- `librivad` runs the pinned upstream scripts with `uv`, downloads about 61 GB for setup and writes about 210 GB.
  It takes hours.
- `callhome` takes all five languages of the mirror (`eng`, `deu`, `jpn`, `spa`, `zho`, about 11.2 GB). It is gated: accept its terms at <https://huggingface.co/datasets/talkbank/callhome>, then run `hf auth login` (or set `HF_TOKEN`).
- `voices` downloads the devkit only (about 29.5 GB, 19,200 wavs) over 8 parallel range connections, because its mirror caps each connection.
  The mirror publishes no checksum and `VOICES_SHA256` is empty, so the manifest records the SHA-256 of the download without a pin to check it against (see Integrity); the gzip CRC and the end of the archive are checked as well.
  The full release (about 448.8 GB) only re-records the same 3,903 utterances 256 times, so it is not fetched.
- `swc` downloads the whole 37.6 GB release (checked against its message-digest algorithm 5 checksum) and extracts English, German and Dutch; the manifest records each article's audio licence.
- `musan` extracts every file; the manifest records each file's licence from the committed table `training/src/openvad_train/sources/musan/musan_licences.tsv` (public domain, CC BY, CC BY-SA, CC BY-ND or no statement) and fails if a file has no entry.
- `librivad-small` runs the upstream generator at size `small` from the `librivad` setup (run `librivad` first); it is the size the LibriVAD paper reports on. It is in no OpenVAD tier ([ADR 0018](../docs/project/adr/0018-datasets.md)); its test split is an independent benchmark row, never trained on ([ADR 0020](../docs/project/adr/0020-evaluation-benchmarks.md)), and its train split is unused.
- `picovoice` fetches the Picovoice voice-activity-benchmark at a pinned commit with `git` (needed on the `PATH`) and runs its own mixer on our `test-clean` and DEMAND (fetch `librispeech` and `demand` first): one 16 kHz wav (0 dB) and one label per 512-sample frame (0 silence, 1 unknown, 2 voice).
  The mixer holds the whole mix in memory (about 10 GB).
- `common-voice` needs a Mozilla Data Collective account: accept the terms on each dataset page (the 53 locales in `CV_LOCALES` of `sources/commonvoice/fetch.py`), create an API key and put `MDC_API_KEY=...` in `.env` (git-ignored; `just` loads it). Who accepted which terms is in [ADR 0024](../docs/project/adr/0024-training-data-licence-policy.md).
  The page itself shows no terms: click the arrow next to Download and select "API / Python Access". If the terms are not yet accepted, this opens a four-checkbox agreement (CC0-1.0, no speaker identification, no re-hosting or re-sharing); tick all four and submit with the dialog's "API / Python Access" button, which needs no download. If they are accepted, the same menu item opens the API snippet directly.
  It downloads Scripted Speech 27.0 through the official API over parallel range connections (about 670 GB for the 53 locales with an MFA model). MDC allows 7 dataset downloads per organisation and day, so the download link is saved next to the archive and reused while it is valid, and when the limit is hit the run waits for the reset (midnight UTC plus 10 minutes) and continues with the same locale, which takes several days for all 53. It checks each archive against the SHA-256 published in `common-voice/cv-dataset`, extracts the metadata and the validated clips only and deletes each archive and its saved link after extraction (millions of small files, which takes days on the SMB share).
  The manifest records the official splits with clips and speakers, and the train pool (validated clips of speakers in neither dev nor test) with its hours, the ten largest speakers and the hours left under the 8 h per-speaker cap; the generator applies the cap, not the fetcher.
- `simsamu` downloads the Hugging Face repo at a pinned revision (57 MB); the audio is verified by SHA-256.
- `wham` downloads the WHAM! noise zip (18.2 GB, 18,194,930,748 bytes, message-digest algorithm 5 checksum published on <http://wham.whisper.ai/>, which answers over plain HTTP only; the Google Storage URL `whisper-public/wham_noise.zip` returns 404) over 8 parallel range connections and unpacks it (37.6 GB, 28,000 32-bit float stereo wavs at 16 kHz); the manifest records the audio format and the files and hours of `tr`, `cv` and `tt`.
- `mls` downloads Multilingual LibriSpeech as FLAC for German, French, Spanish, Italian, Dutch, Polish and Portuguese (377.2 GB extracted in 1,473,361 files, from its manifest; message-digest algorithm 5 checksums from the publisher) over 8 range connections, one language at a time, extracting and deleting each archive before the next.
- `fleurs` downloads the Hugging Face repo `google/fleurs` at a pinned revision for the 42 languages with an MFA model (129.4 GB extracted in 166,248 files, from its manifest; SHA-256 checked), extracts each audio archive and records utterances and hours per split.
- `voxpopuli` downloads the transcribed-data annotation tables for 13 languages and the 12 yearly session-audio tars (77 GB; no checksums are published and `VOXPOPULI_SHA256` is empty, so the manifest records the SHA-256 of each file without a pin to check it against, see Integrity; the end of each tar is checked as well, which finds an early end and a hole at a member boundary); segments are cut by the generator.
- `voxcommunis` downloads, from the Hugging Face dataset `pacscilab/VoxCommunis` at the revision our MFA models come from, the zips of word and phone TextGrids of Common Voice for the 35 languages of `VOXCOMMUNIS_ARCHIVES` (about 3.5 GB; SHA-256 from the listing, checked; Catalan left out, its VoxCommunis model is defective). The zips are kept as zips, not unpacked, because the share is limited by its operations per second and `zipfile` reads a member without it. They are read only by the `ready-compare` stage, which scores them against our own MFA labels (owner ruling Q39, 2026-11-21); no label, release or training example is made from them.
- `ami` downloads the manual annotations from Edinburgh and the OpenSLR 16 `headset.tar.gz` (24.4 GB, the same files as Edinburgh, which answers 403 to per-file requests from Python; no checksum published and `AMI_SHA256` is empty, so the manifest records the SHA-256 of the archive and of the annotations without a pin to check them against, see Integrity; the gzip CRC and the end of the archive are checked as well) over 8 range connections, then extracts only the individual headsets of the full-corpus-ASR partition (about 46 GB) and deletes the archive; headsets absent from the archive are listed as `missing`.
- `speech-commands` downloads Speech Commands v0.02 (2.4 GB, SHA-256 from TensorFlow Datasets) and records the official splits; the test split is `testing_list.txt` (11,005 clips). The separate 4,890-clip test set is not fetched. A tree that also holds `speech_commands_test_set_v0.02/` has another `tree_sha256` than one without it, and `just fetch` leaves it as it is. After fetching such a tree anew (delete the directory first), run `just dataset index` and then `just dataset publish` again (`--config full --source speech-commands`): `publish` refuses the source until `index` has run, and `verify` reports a published set as stale until `publish` has.
- The 2022 PLC Challenge training archive has no fetcher: download <https://crowdsourcedatapub.blob.core.windows.net/crowdsource-data/plc_challenge_data_downloads/plc2022/test_train.tar.gz> (10,890,052,924 bytes, SHA-256 `85792d1a3895c72c8ab264720945f1dfe46a8b58358c0b9dd4f4c43194583d32`, pinned from the first download) by hand; the owner's copy is under `datasets/raw/plc-challenge-2022/`. Its only reader is `openvad_train.dataset.packet_loss_fit`, which takes the loss flags ([ADR 0021](../docs/project/adr/0021-telephone-channel-simulation.md)).
- Fearless Steps has no fetcher: the corpus needs registration and acceptance of the challenge terms ([datasets note](../docs/project/notes/datasets.md#per-source-facts)).
- TalkBank's CallHome transcripts (`https://talkbank.org/data/ca/CallHome/<lang>?f=zip`) need a TalkBank login; no fetcher takes them.
- `demand` takes the 16 kHz zips; SCAFE exists only at 48 kHz, so its 48 kHz zip is downsampled to 16 kHz with ffmpeg (needed on `PATH`, ADR 0009) and the manifest's `resampled` records the zip, the ffmpeg and libswresample versions and the arguments. `just fetch demand` skips a tree that its manifest matches, so a tree fetched without SCAFE prints "already complete" and does nothing. To add SCAFE without downloading the 17 16 kHz zips (2.6 GB) and extracting 272 files again on the share, mark their scenes as extracted first, then remove the manifest, then fetch:
  ```sh
  # one marker per scene on disk, as an interrupted fetch leaves; the manifest goes only after all markers exist
  (cd "${OPENVAD_DATA_DIR:-data}/datasets/raw/demand" && for d in */; do touch ".${d%/}_16k.zip-extracted"; done && rm manifest.json)
  just fetch demand  # from the repository: downloads and downsamples SCAFE_48k.zip only, rewrites the manifest and removes the markers
  ```
  The fetch skips a 16 kHz zip whose marker exists, so only SCAFE's 48 kHz zip is downloaded; the new manifest lists all 18 sources and the frame counts of all 288 files (288 header reads on the share).
- The manifests of `demand`, `wham` and `musan` also record the exact frame count of every noise file (`frames`, by path under the dataset), which the plan reads instead of every header over the share. A manifest without `frames` makes the plan read the headers; `python -m openvad_train.sources.noise_frames demand wham musan` reads them once and adds the counts to the manifests (about 28,000 reads for `wham`, so run it while the share is quiet).
- Our splits ([ADR 0018](../docs/project/adr/0018-datasets.md#splits)): official dev and test where a source has them, otherwise about 10% each by speaker, reader or call; at most 8 h per speaker in each dataset (applied by the generator). LibriSpeech is not trained on directly (LibriVAD covers `train-clean-100`).
- `dev-clean` and `test-clean` are never read directly: LibriVAD builds its test split from `test-clean` and its validation split from `dev-clean`, and they reach validation and test through LibriVAD only.
- LibriVAD at the pinned revision has no validation split: upstream converts only `train-clean-100` and `test-clean` to wav, so `generated/` holds those two; the manifest lists them as `splits`. `just fetch librivad-val` (run `librivad` and `librispeech` first) generates the `medium` val split from `dev-clean` into `datasets/raw/librivad-val/` with its own manifest, so the unmodified train and test build stays as it is: audio under `generated/{LibriSpeech,LibriSpeechConcat}/dev-clean/` and labels under `labels/<dataset>/dev-clean/<speaker>/<chapter>/`, where the label of a concatenated pair sits in the folder of its second utterance, as upstream writes it.
  It calls upstream's own functions on `dev-clean` alone in a working copy of its scripts in a local temporary directory (`openvad-librivad-val-*` under `$TMPDIR`, removed at the end even on failure, because symlinks cannot be read back on the SMB share; the noises, alignments and silence are linked, never written), so the `librivad` tree and its manifest are not touched. The run of 2026-11-08 generated 14,634 non-concatenated clips (27.4 h, as in the LibriVAD paper's Table 5) and 7,344 concatenated ones (35.2 h in the paper), 7.2 GB of audio.
  The directory ends at 8.6 GB: that audio plus the labels of every `dev-clean` utterance (1.4 GB, although the generator uses one utterance in ten), which are all moved so that no needed label can be filtered out. While it runs the local temporary directory holds the working copy and the generated audio and labels, about 10 GB, which are then copied to the share.
  Upstream labels a concatenated pair across chapters or speakers wrongly (it looks for the first utterance in the folder of the second), as on `train-clean-100` and `test-clean`; the adapter drops those clips and counts them under `label_length_mismatch`.
- LibriVAD `medium` takes every 10th utterance of `train-clean-100` with 54 mixtures each, so 10.1 h of unique utterances (2,854) appear 54 times by design.
- `rirs` downloads the room impulse responses of BUT ReverbDB (release 19_06, `RIR-Only` archive, 9.3 GB, over `https://merlin.fit.vutbr.cz/ReverbDB/`) and OpenSLR 28 (`rirs_noises.zip`, 1.3 GB) over 8 parallel range connections ([ADR 0021](../docs/project/adr/0021-telephone-channel-simulation.md)). Neither publisher gives a checksum, so the SHA-256 pinned in the fetcher is that of the file downloaded on 2026-11-08 and only detects a later change. It keeps the RIR wavs only: the 2,325 of BUT ReverbDB as `but/<place>/<mic>/<speaker>/<position>/RIR/*.wav` (the 60 s room-noise recordings that make up most of the archive are not kept) and the 325 real RIRs of `openslr28/RIRS_NOISES/real_rirs_isotropic_noises/` (AIR, REVERB 2014 and RWCP; the simulated RIRs and the noises are not kept; several files have more than one channel and the first is used). It writes `index.tsv`, one line per RIR with its room: the place for BUT ReverbDB (9 rooms), and for OpenSLR 28 the physical room from the committed table `training/src/openvad_train/sources/rirs/openslr28_rooms.tsv` (16 rooms, e.g. `air-booth`, `rvb2014`, `rwcp-echo`). The table maps each file name pattern to a room and cites its source on every line; it merges the variants of one room that the sources describe (RWCP E1A to E2B are one echo room with different reverberation settings, REVERB 2014 is one id, AIR's `lecture1` joins `lecture`, and `stairway1` and `stairway2` join `stairway`), because two parts of one room in different splits would leak. Before it writes the manifest the fetcher checks that the tree holds exactly the pinned set, 2,325 RIRs in 9 BUT rooms and 325 RIRs in 16 OpenSLR rooms, and fails otherwise. The manifest records both licences.

## ffmpeg for dataset construction

The dataset builder runs ffmpeg and ffprobe as tools: it spawns one per decoded clip and per stored codec leg, and checks the encoders it needs at start-up (`preflight`).
Every Nix dev shell provides one custom ffmpeg 8.1.3 (`ffmpegFor` in `flake.nix`): the nixpkgs ffmpeg with all optional dependencies off and these on, so it loads 28 shared libraries where `ffmpeg-full` loads 291 (a spawn takes about 3 ms instead of 84 ms).
The MP3, Vorbis, FLAC, Opus, AAC and PCM decoders, `g722`, the demuxers and the resampler are part of ffmpeg itself.
These libraries are linked in:

- `libopencore_amrnb` (AMR-NB encoder), `libvo_amrwbenc` (AMR-WB encoder) and `libopus` (Opus encoder), the stored codec legs; the two AMR libraries need `--enable-version3`, and GPL stays off;
- `libvorbis`, which the codec tests use to encode Ogg Vorbis;
- `gnutls`, which `just fetch ava` needs to read the AVA S3 mirror over HTTPS, and `zlib`, which Matroska (the AVA videos) may use for compressed headers.

Elsewhere, build ffmpeg 8.1.3 from source and put its `ffmpeg` and `ffprobe` on `PATH`.
With the development packages of the libraries installed, configure it with the flags below (the Nix build passes the same, plus `--disable-<library>` for every other external library, which `--disable-autodetect` replaces; the `config.h` and `config_components.h` of both are identical):

```text
./configure --disable-autodetect --disable-gpl --enable-version3 --disable-nonfree \
  --enable-shared --disable-static --enable-pic --enable-runtime-cpudetect \
  --enable-hardcoded-tables --enable-safe-bitstream-reader --enable-network --enable-pixelutils \
  --disable-ffplay --disable-doc --disable-htmlpages --disable-manpages --disable-podpages --disable-txtpages \
  --disable-iconv --disable-debug --disable-stripping \
  --enable-libopus --enable-libvorbis --enable-libopencore-amrnb --enable-libvo-amrwbenc --enable-gnutls --enable-zlib
```

`ffmpeg -encoders | grep -E "amr|opus|g722"` lists the encoders.
An encoder's bytes depend on its library as well as on the flags, so match the versions of the Nix build for a bitwise repeat: libopus 1.6.1, opencore-amr 0.1.6, vo-amrwbenc 0.1.3, libvorbis 1.3.7 (with libogg 1.3.6), GnuTLS 3.8.13 and zlib 1.3.2.
ffmpeg stays a separate process, so none of its version-3 code is linked into the release.
`dataset/codec_delays.json` records the ffmpeg version its delays were measured with and names this build; `construct` refuses an ffmpeg of another version, and the codec tests re-measure every committed delay on the ffmpeg at hand.
The builder records the ffmpeg version and build flags per run, so a build made under a different ffmpeg build is refused until its shards and manifest are deleted, even where the audio would be identical.

## Layout

```text
$OPENVAD_DATA_DIR/
  datasets/raw/
    librispeech/              LibriSpeech/<split>/<speaker>/<chapter>/
    librispeech-alignments/
    ava-speech/
      ava_speech_labels_v1.csv
      audio/<video_id>.flac
      missing.txt
    librivad/
      repo/                   pinned upstream snapshot, setup outputs under Files/
      generated/
    demand/                   <scene>/ch01.wav ... ch16.wav
    voices/                   VOiCES_devkit/
    callhome/                 eng/, deu/, jpn/, spa/, zho/   parquet shards
    swc/                      english/, german/, dutch/   <article>/audio.ogg, aligned.swc, audiometa.txt, ...
    musan/                    musan/{music,noise,speech}/<source>/*.wav, LICENSE, ANNOTATIONS
    librivad-small/           generated/ (labels in librivad/)
    librivad-val/             generated/{LibriSpeech,LibriSpeechConcat}/dev-clean/, labels/
    picovoice/                benchmark_speech.wav, benchmark_labels.txt, repo/
    common-voice/             <locale>/ (53 locales)   <release>/<locale>/{train,dev,test,validated,...}.tsv, clips/*.mp3
    simsamu/                  <recording>/<recording>.{m4a,rttm,srt,json}, metadata.csv
    wham/                     wham_noise/{tr,cv,tt}/*.wav, wham_noise/metadata/
    rirs/                     index.tsv, but/<place>/.../RIR/*.wav, openslr28/RIRS_NOISES/real_rirs_isotropic_noises/*.wav
    mls/                      mls_<language>/{train,dev,test}/{transcripts.txt,audio/<speaker>/<book>/*.flac}
    fleurs/                   <lang>/{train,dev,test}.tsv, <lang>/audio/<split>/*.wav
    voxpopuli/                annotations/asr_<lang>.tsv.gz, raw_audios/   session .ogg files
    voxcommunis/              textgrids/<archive>.zip   one zip of <clip_id>.TextGrid per language, kept packed
    ami/                      annotations/, audio/<meeting>/<meeting>.Headset-<n>.wav
    plc-challenge-2022/       test_train.tar.gz, test_train.tar.gz.sha256   placed by hand, kept packed
    speech-commands/          speech_commands_v0.02/<word>/*.wav
  datasets/manual/            hand labels (ADR 0025): README.md, index.json, clips/hNNNN.wav, <USER>/hNNNN.{wav,TextGrid}
  datasets/processed/
    openvad-v1/               one build (`openvad-slice` is the other)
      README.md               Hugging Face configs: one per published source, and `all`
      manifest.json           build level: versions per source, flags, merged licence table
      manifests/<source>.json per source
      <source>-{index,train,validation,test}.parquet
      data/<source>/<split>/<tier>/<n>.tar   constructed audio only
      g0/<source>-test.parquet   G = 0 labels of one test parquet (`sample_id`, `labels_g0`, `test_sha256` in the metadata), read by `just bench-prepare openvad-medium`; no `just dataset` stage writes them
    work/<build>/             stage state, per source: index/, words/, plan/, fragments/; handcheck/{report.json,ready-report.{json,md}} once the hand labels were scored against the build (`handcheck-score`) and `ready-compare` ran, and an optional `key.json`
  notebooks/                  HTML of the executed concept notebooks (`just notebooks`); holds dataset audio
  models/checkpoints
  models/<adapter>/           weights of a benchmarked system: a reference system's are fetched by `just bench-fetch <system>`, OpenVAD's are copied there from a training run
  benchmarks/                 the benchmark harness (`just bench-*`)
    prepared/<dataset>/       manifest.parquet, labels.parquet and, for `openvad-medium` with sidecars, labels-g0.parquet
    runs/.bench.lock          held by every running bench command; names the holder
    runs/<system>/<run_id>/   predictions/part-NNNN.parquet, events/part-NNNN.parquet, predict.log, meta.json
    timing/<system>/<chunk_samples>/<run_id>/   timing.json, time.log, and timing.raw.json until the front has written timing.json
    results/                  <dataset>.parquet and .md, speed.parquet and .md, picovoice-roc.parquet
  runs/<name>/                one training run (`just train`): config.json, metrics.jsonl, last.pt (the checkpoint for `--resume`), model.safetensors (the weights with the best validation AUC) and, after `--allow-dirty`, uncommitted-<step>.patch
  cache/                      partial downloads, deletable
```

LibriVAD frame labels are produced by its `setup.py` somewhere under `repo/Files/`; the manifest records the directory as `labels_dir`.
AVA-Speech audio starts at video time 900 s, so a label time maps to audio time as `t_audio = t_label - 900`.

The benchmark harness keeps its audio off the share: `just bench-prepare <dataset>` fills a local cache of float32 WAV files (RF64 above 4 GiB) under `$OPENVAD_BENCH_CACHE` (default `/tmp/openvad-bench`), about 30 GB for the three base benchmark datasets (`librivad-medium`, `openvad-medium` and `librivad-small`) and about 15 GB (`librivad-medium-8k`, `-tel`, `-tel5`) or 13 GB (`openvad-medium-8k`, `-tel`, `-tel5`) for each condition dataset and half of that for each of their versions stored at 8 kHz (`-8k-native`, `-tel-native`), and refills it after a reboot; `ava`, `simsamu` and `picovoice` are built from their fetched trees the same way, and `simsamu-8k-native` is cut from the prepared `simsamu`. After a rebuild of `openvad-v1`, delete `benchmarks/prepared/<dataset>` and `$OPENVAD_BENCH_CACHE/<dataset>` of both accuracy datasets and of their condition datasets by hand: `bench-prepare` never deletes and refuses sources that differ from those of the manifest or cache ([benchmark harness spec](../docs/project/spec/benchmark-harness.md#datasets)).
A refill after an ffmpeg bump is refused for `ava` and `simsamu`, whose source digest holds the ffmpeg version, with "built from other source files". A refill of a condition dataset, `ava`, `simsamu`, `simsamu-8k-native` or `picovoice` that rebuilds other samples than the manifest's is refused with "the rebuilt samples differ from the manifest; to rebuild, delete <prepared directory> and <cache directory>". Following that advice for the prepared directory on the share gives the dataset a new manifest, so the runs finished against the old one no longer match it and are predicted again.

`just bench-meta` backfills the static keys of the `meta.json` of finished runs; what it adds, skips and refuses is in the [benchmark harness spec](../docs/project/spec/benchmark-harness.md#command-line).

## Building the dataset

`just dataset <stage> --config <slice|full> [--source <name>]...` runs one stage of the [dataset construction spec](../docs/project/spec/dataset-construction.md): `index`, `align`, `align-release`, `train-g2p`, `handcheck-sample`, `handcheck-add-user`, `handcheck-assign`, `handcheck-score`, `ready-compare`, `plan`, `construct`, `publish`, `verify`, `report`, `train-model` and `train-model-check` (`handcheck-add-user` and `handcheck-assign` take no `--config`; `align-release` takes only `full`; `--source` is for `index`, `align`, `plan`, `construct`, `publish`, `verify` and `report` only; `train-g2p` takes `--language` and trains that language's `<language>_openvad` G2P model on its placed lexicon, once; `train-model` and `train-model-check` take `--language` too and train, and check, a self-trained acoustic model).
Each of these stages takes `--source` (repeatable) to run one dataset on its own, so two datasets can build at once in two shells, and with none it runs every source of the configuration, one after another.
`align` also splits by language: it holds the share lock `cache/align-<build>-<source>-<language>.fetching` while it aligns a language and skips, with a warning naming the holder (and a last warning listing every language it left), a language another live process aligns, so the same command on two hosts takes the languages from a shared queue and `--languages` lets two hosts take one each. The lock `cache/align-<build>-<source>.fetching` guards the writes of the drop table, the timing and `words/<source>/manifest.json`, and a run also takes it once before it aligns a source, waiting up to 10 minutes for a holder of that name and then stopping instead of aligning beside it. The manifest merges: a run replaces the entries of the languages it aligned and keeps the others (a held-out language's entry is dropped), so partial runs add up to one manifest and `plan` accepts a source once every language with words tables or a `state.json` has an entry (aligning an abandoned language, or deleting its directory under `words/<source>/`, clears it); deleting `manifest.json` resets it. A lock left by a run killed on another host is deleted by hand once no align runs there; the same host recovers a stale lock on its own, including one whose pid a newer process has reused (on Linux; this compares the local clock with the share's file time, so the hosts must keep NTP time: a host more than 60 s ahead of the share could take over a live lock of its own host).
A build publishes `<source>-<split>.parquet` per dataset and split, and the README has one Hugging Face config per source plus `all`: `load_dataset("<build dir>", "<source>")` loads one dataset, `"all"` the mix.
A configuration can hold languages out (`held_out` in `config.py`, a language in every source, and `held_out_pairs`, one source and language; the full build holds Abkhaz and six pairs, listed in the spec, and the slice holds nothing): `align` and `plan` leave them out, though their clips still donate talkers. The full build carries the quality bar (more than 1% failed alignments fails a language; the fixed-rule drop share is only reported, owner 2026-11-21).
Every third-party `external` row of `training/src/openvad_train/dataset/mfa_models.tsv` (the VoxCommunis models and lexicons on Hugging Face, and the HKCantonese ones on GitHub for Cantonese) is placed by hand: no fetcher downloads them, so place the files under `$OPENVAD_DATA_DIR/models/mfa/<kind>/<name>/<release>/` as the rows say (URL, size, checksum); train Catalan's self-trained `ca_openvad` acoustic model with `just dataset train-model --config full --language ca` and each `<language>_openvad` G2P model with `just dataset train-g2p --config <build> --language <language>`; `align` names every missing one before it starts.
Everything built from training data stays on the share ([ADR 0024](../docs/project/adr/0024-training-data-licence-policy.md)).

## The training cache

Training reads no audio from the share: `just train-cache [--tier small|medium] [split ...]` (`train`, `validation` or, by default, both) copies the published rows of a split to a local folder, `$OPENVAD_TRAIN_CACHE` (default `/tmp/openvad-train`), as one pair of files.
`--tier` picks the `train` rows: Small (30,948 rows, 91.8 h; the default) or Medium (153,958 rows, 459.7 h, all of Small's among them). `validation` always holds the Small rows, so that every run is judged on the same clips.
A folder holds one tier, and a build stops where it finds the `train` split of the other: set `OPENVAD_TRAIN_CACHE` to another local folder for the second tier, for the build and for the training. A copy of the three `validation.*` files of the first folder saves building them again.
A run records the tier of its cache as `cache.tier` in its `config.json`; a run without the entry trained on Small.
It validates on whole clips and records that as `validation`; a run without that entry validated on the first 4 s of each clip, so its scores do not compare with those of a newer run, and it does not resume.
`<split>.pcm` is the raw little-endian int16 audio at 16 kHz of all rows one after another, and `<split>.parquet` has one row per sample with its place in that file (`start`, `samples`) and its 10 ms `labels`; that of Medium also has the column `tier`.
The pair takes about 11 GB for `train` (53 GB for Medium) and 1.3 GB for `validation`, and twice that while it is built.
The Parquet file is written last, so where it exists the pair is complete; a cache that no longer matches the published rows is rebuilt. What a killed build leaves, samples without that file, counts as no cache, and the next build of that split removes it, also one of the other tier. `<split>.pointers.sha256`, a hash of where the audio of each row is published, tells a cache of older audio.
Most of a build is an integrity check: ffmpeg decodes every long VoxPopuli recording once in full before a sample is cut from it.
For `validation` that is 177 recordings (9.0 GB, about 1,300 CPU seconds), and the build took 11 minutes, 9 of them in this part, on the workstation with a benchmark running beside it; `train` has 753 recordings (25 GB) and took 29 minutes. Medium's has 2,112 recordings and is estimated at 75 minutes.
The cache is a temporary local copy in the sense of [ADR 0024](../docs/project/adr/0024-training-data-licence-policy.md): keep it off the share, and build it again after a reboot has wiped `/tmp`.

## Datasets and licences

Licences are recorded, not filtered on ([ADR 0024](../docs/project/adr/0024-training-data-licence-policy.md)); the Use column says which of our splits a source feeds.
Benchmark data and every dev and test pool never enter training.
Every training dataset and anything rendered from them stay on the owner's network share; ADR 0024 says what else may hold them.

| Dataset | Licence | Use |
| --- | --- | --- |
| LibriSpeech (`train-clean-100`, `dev-clean`, `test-clean`) | CC BY 4.0 | source of LibriVAD and Picovoice only; `dev-clean` and `test-clean` reach validation and test through LibriVAD, never directly, and `test-clean` is also benchmark audio (ADR 0020, ADR 0018) |
| LibriSpeech alignments (Zenodo 2619474) | CC BY 4.0 | labels for VOiCES ([spec](../docs/project/spec/dataset-construction.md#labels)) and the `test-clean` benchmark only; keeps the `train-clean-360` alignments for VOiCES speakers |
| AVA-Speech | labels CC BY 4.0; audio belongs to the YouTube uploaders, never redistributed | benchmark |
| LibriVAD `medium` | CC BY-NC-SA 4.0 | train split: pool source as generated (NonConcat and Concat), reaching training only through the OpenVAD tiers (ADR 0028, ADR 0029); val split (from `dev-clean`, generated by `librivad-val`): validation only; test split: test and benchmark (ADR 0020); val and test are never trained on (ADR 0018, ADR 0024) |
| DEMAND (Zenodo 1227121; SCAFE downsampled from 48 kHz) | CC BY-SA 3.0 assumed (record metadata says CC BY 4.0) | noise: six scenes each to train, dev and test, all 16 channels with the scene ([spec](../docs/project/spec/dataset-construction.md#acoustic-mix-augmented-sources)) |
| VOiCES devkit | CC BY 4.0 | train, dev, test, unmodified (ADR 0018): the 12 `dev-clean` speakers are dropped, the 64 `train-clean-100` speakers are train only, the rest split 80/10/10 by speaker |
| SWC English, German and Dutch (Hamburg FDR record 1875) | CC BY-SA 4.0 corpus and alignments; audio per article (mostly CC BY-SA, some public domain, CC BY, GFDL-only or unknown), recorded in the manifest | train, dev, test by reader (augmented, ADR 0018) |
| MUSAN (OpenSLR 17) | per file, recorded in the manifest: public domain, CC BY, CC BY-SA; 32 music files CC BY-ND 3.0, 14 without a licence statement | train, dev, test (noise only, one shared pool; music is not used) |
| LibriVAD `small` | CC BY-NC-SA 4.0 | test split: an independent benchmark row (ADR 0020), never trained on; train split: unused, in no OpenVAD tier (ADR 0018) |
| Picovoice voice-activity-benchmark | Apache-2.0 code; LibriSpeech `test-clean` (CC BY 4.0) mixed with DEMAND | benchmark |
| CallHome `eng`, `deu`, `jpn`, `spa`, `zho` (HF `talkbank/callhome`) | CC BY-NC-SA 4.0 (TalkBank: CC BY-NC-SA 3.0) | train, dev, test by call, unmodified at 16 kHz with 8 kHz content, ±0.25 s masked around each turn boundary ([spec](../docs/project/spec/dataset-construction.md#labels)) |
| Common Voice Scripted Speech 27.0, 53 locales (Mozilla Data Collective) | CC0-1.0; the platform terms forbid re-hosting or re-sharing the audio, also modified, and any attempt to identify speakers | train (validated clips of speakers outside dev and test, augmented), dev, test (official) |
| Simsamu (HF `medkit/simsamu`) | MIT, audio and annotations | benchmark (8 kHz condition, see ADR 0020) |
| WHAM! noise (`tr`, `cv`, `tt`) | CC BY-NC 4.0 | noise (City): `tr` train, `cv` dev, `tt` test only (ADR 0018) |
| BUT ReverbDB, release 19_06 (RIR-Only) | CC BY 4.0 on the project page; the `read_me.txt` of the release says Apache-2.0. We attribute under CC BY 4.0, the stricter reading (Szoke et al., BUT Speech@FIT, arXiv 1811.06795); published rows that use a room list `rirs/but` with it | room impulse responses, the 25 physical rooms split 21/2/2 by a hash of the room (ADR 0021) |
| OpenSLR 28, RIRS_NOISES (real RIRs only) | Recorded as "research and development use only" (OpenSLR 13, RWCP), the stricter of two statements (the OpenSLR 28 page says Apache-2.0); the RIRs come from AIR, REVERB 2014 and RWCP, which have terms of their own. Not checked further; the owner decides whether that matters for the release (owner, 2026-11-10) | room impulse responses, as BUT ReverbDB (ADR 0021) |
| MLS (DE, FR, ES, IT, NL, PL, PT; FLAC) | CC BY 4.0 | train (augmented), dev, test (official) |
| FLEURS (42 languages, HF `google/fleurs`) | CC BY 4.0 | train (augmented), dev, test (official) |
| VoxCommunis TextGrids (35 languages, HF `pacscilab/VoxCommunis`) | CC0-1.0 | read only, by `ready-compare`: compared with our MFA labels, never a label source or part of a release (owner ruling Q39, 2026-11-21) |
| VoxPopuli transcribed (13 languages) | CC0 data; code CC BY-NC 4.0, not used | train, dev, test by speaker, unmodified; rows without a speaker ID train only |
| AMI Meeting Corpus, individual headsets | CC BY 4.0 (Edinburgh release); OpenSLR 16 states CC BY-NC-SA 2.0 (modified); the stricter of the two statements, CC BY-NC-SA 2.0, is kept | train, dev, test (full-corpus-ASR), unmodified |
| Speech Commands v0.02 | CC BY 4.0 | train, dev, test (`testing_list.txt`), unmodified |
| 2022 PLC Challenge, training archive (loss flags) | the repository `microsoft/PLC-Challenge` names an MIT licence; its page states none for the data | no audio used: only the burst lengths of the train-time packet loss are fitted to it, the `test` folder is skipped |

Datasets and third-party weights are never redistributed; the scripts fetch them.
See [ADR 0018](../docs/project/adr/0018-datasets.md), [ADR 0024](../docs/project/adr/0024-training-data-licence-policy.md) and the [datasets note](../docs/project/notes/datasets.md).
