# MFA model coverage of the index languages

Third-party facts are as checked on 2026-11-20 unless a line gives another date.
Research behind the model rows of `training/src/openvad_train/dataset/mfa_models.tsv` for 31 languages, plus Italian and Catalan.
It is a survey of what exists and of how well the pieces fit together on paper, not an alignment run: the figures are estimates from model files and transcripts. The alignment results are in [ADR 0025](../adr/0025-alignment-labelling.md) and [ADR 0018](../adr/0018-datasets.md#speech-sources).
Everything below was checked on the source page, the model files or the transcripts on the share unless it says "not verified".

## How this was checked

- Model cards, release lists and trees: `MontrealCorpusTools/mfa-models` (GitHub API, 348 releases, tree of `main`), `huggingface.co/MontrealCorpusTools` (20 models, all `*_mfa`), the `mfa-models` docs source, `pacscilab/VoxCommunis` (dataset revision `54d61df1ca273798563e1a48ef9d781ad2a04bc9`, which is the head of 2026-07-19 and the one `mfa_models.tsv` pins).
- Model internals: `meta.json` of 32 VoxCommunis acoustic zips and of the official release zips, read with HTTP range requests (central directory plus one file, no full download). From it: MFA version of the trainer, phone inventory, training hours and speakers, `position_dependent_phones`, zip layout.
- Phone-set match: the set of phones in each lexicon or dictionary against the `phones` of its acoustic model (and of its G2P model for the official trios).
- Lexicon coverage: share of word tokens (and types) of the first 20,000 rows of `validated.tsv` of Common Voice 27.0, of FLEURS `train.tsv` and of the VoxPopuli `normed_text` that a lexicon holds, after lower-casing, stripping punctuation at word edges, skipping sentences with a digit (the `numeral` rule) and MFA's lookup rule (whole word, else all parts after splitting at `-`, `/` and `'`). Read-only, one sequential read per file. It is not MFA's own normaliser, so read it as an estimate. Common Voice figures are optimistic for lexicons that VoxCommunis built from Common Voice text; FLEURS and VoxPopuli are the honest test.
- G2P fallback: Epitran 1.35.3 and `xpfcorpus` 0.1.1 (isolated `uv run --no-project`, nothing installed in the repo) run on the lexicon words ("identical" = share of lexicon entries the tool reproduces exactly) and on the out-of-vocabulary words ("fit" = share of those tokens whose phones all lie in the model's inventory).
- Scripts were kept in the session scratchpad and are not committed.

Confidence, as defined in the task:

- **high**: official MFA model plus dictionary (plus G2P) of one release, phone sets verified equal.
- **medium**: external (VoxCommunis, other), documented, phone sets verified equal, and either the lexicon covers at least about 90% of tokens in every index source or a fallback G2P reproduces the lexicon.
- **low**: external with a gap that is likely to break the quality bar: a large out-of-vocabulary share in an index source with no matching fallback, or a tiny training set.
- It rates availability and consistency on paper. Only an alignment run against the bar measures alignment quality: a language fails in a source when more than 1% of the clips sent to MFA fail alignment ([ADR 0025](../adr/0025-alignment-labelling.md#quality-bar-and-hand-check)).

## Findings in short

1. All 31 languages have at least one candidate. Counting by the weakest index source: 6 high, 17 medium, 8 low, none with no candidate. Italian is medium. Catalan has no usable external model, so OpenVAD trains `ca_openvad` ([note](forced-alignment.md#catalan-self-trained-model-owner-2026-11-20)).
2. Official `*_mfa` models exist for 6 of the 31 (bg, cs, uk, hr, sr, zh-TW through `mandarin_mfa`), with `bs` served by the same Serbo-Croatian model. Every other language needs VoxCommunis (CC0, `pacscilab/VoxCommunis`), which MFA's own 2026 paper names as the way MFA covers 34 further languages.
3. The VoxCommunis lexicon of every candidate has exactly the phone set of its acoustic model (checked for all 30 lexicons). What differs is coverage: lexicons built from Common Voice text cover 85% to 100% of Common Voice tokens but only 52% to 91% of FLEURS tokens and 64% to 90% of VoxPopuli tokens. Out-of-vocabulary words become `spn`.
4. A fallback G2P that matches a lexicon's conventions exists for many languages (XPF reproduces 100% of the lexicons of el, hy, ka, ro, uk, eu, ab, ba, gn and hsb and 98.5% of bg; Epitran 100% for ky and uz, 98% for bn, 97% for mn). It does not for cy, et, fi (`cvu` lexicons), hu, lg, cs (xpf lexicon), kmr and ug. For those, a G2P model trained with `mfa train_g2p` on the lexicon is the route the build takes (`<language>_openvad`, [note](forced-alignment.md#models-without-a-ready-mfa-release-owner-2026-11-20)).
5. Cantonese: no official MFA model, no MFA Cantonese tokeniser. Two usable sets exist: the MIT-licensed HKCantonese models (character-level lexicon, MFA 3.2.0, Common Voice 19 `zh-HK` plus `yue`, 305.6 h) and the VoxCommunis `yue_*` models (word-level lexicon). The first covers 99.5% to 99.8% of Han characters in all three Cantonese sources, the second only 93% to 94% of `zh-HK` and FLEURS characters.
6. Taiwan Mandarin: `mandarin_mfa` can align `zh-TW`. Its training data includes Common Voice zh-TW (72.75 h), the `mandarin_taiwan_mfa` dictionary and G2P are traditional-character, and MFA's Chinese tokeniser converts traditional text to simplified for `pkuseg` and back.
7. Catalan: `ca_vxc_acoustic16` is defective, not just unlucky. Its `meta.json` lists 2,880 "phones", among them whole word forms (`_alemany`, `_avold`) and glued pairs (`d_k`, `i_b`), so no ordinary phone lexicon can fit it. That is consistent with its failed calibration in the [MFA calibration run](forced-alignment.md#mfa-calibration-run-2026-11-08). A better external model exists (Vargo's Catalan bundle) but its licence and files could not be verified.
8. Italian: `it_vxc_acoustic17` (Common Voice 17, 344.5 h, 6,805 speakers), the model of the build, has a shipped lexicon `lexicons/italian.dict` whose 60 phones equal the model's 60. An official Italian MFA model is in training (commit of 2026-10-22 in `mfa-models`) but not released.
9. Held out of the build, measured against the bar: Abkhaz (owner ruling) and six pairs of source and language, VoxPopuli Italian and FLEURS Bulgarian, Bengali, Welsh, Hungarian and Cantonese. [ADR 0025](../adr/0025-alignment-labelling.md#quality-bar-and-hand-check) has the holds and [ADR 0018](../adr/0018-datasets.md#speech-sources) their failure rates.

## Licence concerns (ADR 0024, open question on output of NC or GlobalPhone models)

- The official `*_mfa` models are CC BY 4.0 themselves but were trained on corpora under other terms. From the model cards:
  - `czech_mfa`: GlobalPhone Czech (ELRA) and the "Czech Parliament Meetings" corpus under **CC BY-NC-ND 3.0** (80.59 h), besides Common Voice (CC0) and a CC BY 4.0 parliament corpus.
  - `bulgarian_mfa`: GlobalPhone Bulgarian (ELRA) 21.38 h of 35.1 h.
  - `ukrainian_mfa`: GlobalPhone Ukrainian (ELRA) and M-AILABS Ukrainian (M-AILABS licence, attribution style, text not read here).
  - `croatian_mfa` 2.0.0a: GlobalPhone Croatian 3.1 (ELRA) and Common Voice Serbian (CC0).
  - `serbocroatian_mfa` 3.3.0: the card lists no corpora. The `mfa-models` repo holds corpus cards for Common Voice Serbian (CC0), GlobalPhone Croatian (ELRA), ParlaSpeech (CC BY-SA 4.0) and VoxPopuli Croatian (CC0); which of them went into the model is not verified. Treat as GlobalPhone-trained until shown otherwise.
  - `mandarin_mfa` (already used for `zh`): AI-DataTang under **CC BY-NC-ND 4.0** and GlobalPhone Mandarin (ELRA), besides Common Voice, AISHELL-3 and THCHS-30 (Apache-2.0).
- So the languages with an official model (bg, cs, uk, hr, sr, bs, zh-TW) all fall under the open legal question. A CC0 alternative exists for bg, cs, uk, sr and zh-TW (below), none for hr and bs.
- VoxCommunis acoustic models and lexicons: dataset card `license: cc0-1.0`; trained on Common Voice only (CC0). The tools that wrote the lexicons are not shipped: Epitran (MIT), Charsiu G2P (MIT), XPF (no licence file and no licence text in its README, not verified), `commonvoice-utils` (AGPL-3.0, behind the `cvu` lexicons of cy, et, fi; used by VoxCommunis, not by us). The VoxCommunis code repo is MPL-2.0.
- HKCantonese models: repository licence MIT; trained on Common Voice 19 (CC0).
- Not recommended: `jhdeov/armenianMFA` (GPL-3.0, trained on FLEURS Armenian, in progress since 2022); Vargo's Romanian bundle (trained on RSC, whose distribution is by request and whose licence is not stated).

## Summary table

URL shorthand: **HF** = `https://huggingface.co/MontrealCorpusTools/<name>`; **REL** = `https://github.com/MontrealCorpusTools/mfa-models/releases/tag/<tag>`; **VXC** = `https://huggingface.co/datasets/pacscilab/VoxCommunis/resolve/54d61df1ca273798563e1a48ef9d781ad2a04bc9/<path>`.
"Lex" is the VoxCommunis lexicon of the same name stem (`acoustic_models/<x>_acoustic<N>.zip` pairs with `lexicons/<x>_lexicon<N>.txt`); the lexicon of a toned model has `_toned` in its name.
Sources: CV = Common Voice 27.0, FL = FLEURS, VP = VoxPopuli.

| Language | Sources | Best candidate (acoustic) | Pronunciation | Licence | Confidence | URL |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| bg | CV, FL | `bulgarian_mfa` 3.0.0 | dictionary `bulgarian_mfa` 3.0.0 (16k words) and G2P `bulgarian_mfa` 2.0.0a (same 46 phones) | CC BY 4.0; trained on CV and GlobalPhone | high | REL `acoustic-bulgarian_mfa-v3.0.0`, `dictionary-bulgarian_mfa-v3.0.0`, `g2p-bulgarian_mfa-v2.0.0a`; HF `bulgarian_mfa` |
| cs | CV, FL, VP | `czech_mfa` 3.3.0 | dictionary 3.3.0 (69k words) and G2P 3.3.0 | CC BY 4.0; trained on CV, GlobalPhone and a CC BY-NC-ND 3.0 corpus | high | REL `acoustic-czech_mfa-v3.3.0`, `dictionary-czech_mfa-v3.3.0`, `g2p-czech_mfa-v3.3.0`; HF `czech_mfa` |
| uk | CV, FL | `ukrainian_mfa` 3.0.0 | dictionary 3.0.0 (56k words) and G2P 3.0.0 | CC BY 4.0; trained on CV, GlobalPhone, M-AILABS | high | REL `acoustic-ukrainian_mfa-v3.0.0`, `dictionary-ukrainian_mfa-v3.0.0`, `g2p-ukrainian_mfa-v3.0.0`; HF `ukrainian_mfa` |
| hr | FL, VP | `serbocroatian_mfa` 3.3.0 (alternative: `croatian_mfa` 2.0.0a) | dictionary `serbocroatian_mfa` 3.3.0 (69k words) and Latin G2P `serbocroatian_croatian_mfa` 3.3.0 | CC BY 4.0; corpora undocumented, GlobalPhone likely | high | REL `acoustic-serbocroatian_mfa-v3.3.0`, `dictionary-serbocroatian_mfa-v3.3.0`, `g2p-serbocroatian_croatian_mfa-v3.3.0` |
| sr | CV, FL | `serbocroatian_mfa` 3.3.0 | same dictionary and Cyrillic G2P `serbocroatian_serbian_mfa` 3.3.0 | as hr | high | REL `g2p-serbocroatian_serbian_mfa-v3.3.0` and the two above |
| bs | FL | `serbocroatian_mfa` 3.3.0 | same dictionary and the Croatian (Latin) G2P; no Bosnian-specific model exists | as hr | medium | as hr |
| zh-TW | CV | `mandarin_mfa` 3.0.0 | dictionary `mandarin_taiwan_mfa` 3.0.0 and G2P `mandarin_taiwan_mfa` 3.0.0 (traditional characters) | CC BY 4.0; trained on CV zh-TW (CC0), AI-DataTang (CC BY-NC-ND 4.0), GlobalPhone | high | REL `acoustic-mandarin_mfa-v3.0.0`, `dictionary-mandarin_taiwan_mfa-v3.0.0`, `g2p-mandarin_taiwan_mfa-v3.0.0`; HF `mandarin_mfa` |
| yue | CV (yue, zh-HK), FL | HKCantonese `acoustic_model_cv19_v3.zip` (MFA 3.2.0) | `cv19_val_lexicon_v3.dict`, 4.3k entries, character-level; no G2P | MIT repo; CC0 data | medium | `https://github.com/chenchenzi/HKCantonese_models` (`pretrained_models/`) |
| ab | CV | `ab_xpf_acoustic16` (59.1 h) | Lex `ab_xpf_lexicon17` (32k words); covers 42% of CV tokens; XPF `ab` fits only 24% of the rest | CC0 | low | VXC `acoustic_models/ab_xpf_acoustic16.zip` |
| ba | CV | `ba_xpf_acoustic16` (250.6 h) | Lex (71k words); 85% of CV tokens; XPF `ba` reproduces it but emits `ð`, `θ` the model lacks | CC0 | low | VXC `acoustic_models/ba_xpf_acoustic16.zip` |
| bn | CV, FL | `bn_epi_acoustic17` (72.3 h) | Lex (36k words); Epitran `ben-Beng` reproduces 98.3% | CC0 | medium | VXC `acoustic_models/bn_epi_acoustic17.zip` |
| cv | CV | `cv_xpf_acoustic17` (23.5 h) | Lex (6.8k words); 68% of CV tokens; XPF `cv` reproduces 84.6%, fits 93% of the rest | CC0 | medium | VXC `acoustic_models/cv_xpf_acoustic17.zip` |
| cy | CV, FL | `cy_cvu_acoustic20` (117.9 h) | Lex (19k words); 91% of FL tokens; no matching fallback | CC0 | medium | VXC `acoustic_models/cy_cvu_acoustic20.zip` |
| el | CV, FL | `el_xpf_acoustic16` (17.8 h) | Lex (6k words); 60% of FL tokens; XPF `el` reproduces 100% | CC0 | medium | VXC `acoustic_models/el_xpf_acoustic16.zip` |
| et | CV, FL, VP | `et_cvu_acoustic20` (47.0 h) | Lex (35k words); 73% of FL, 81% of VP tokens; Epitran `est-Latn` fits 4% | CC0 | low | VXC `acoustic_models/et_cvu_acoustic20.zip` |
| eu | CV | `eu_xpf_acoustic17` (265.7 h) | Lex (63k words); 98% of CV tokens; XPF `eu` reproduces 100% | CC0 | medium | VXC `acoustic_models/eu_xpf_acoustic17.zip` |
| fi | CV, FL, VP | `fi_cvu_acoustic20` (13.8 h) | Lex (13k words); 52% of FL, 64% of VP tokens; Epitran `fin-Latn` fits 77% | CC0 | low | VXC `acoustic_models/fi_cvu_acoustic20.zip` |
| gn | CV | `gn_xpf_acoustic17` (3.4 h) | Lex (4.3k words); XPF `gn` reproduces 100% | CC0 | low (tiny model) | VXC `acoustic_models/gn_xpf_acoustic17.zip` |
| hsb | CV | `hsb_xpf_acoustic17` (2.6 h, 20 speakers) | Lex (5.8k words); XPF `hsb` reproduces 100% | CC0 | low (tiny model) | VXC `acoustic_models/hsb_xpf_acoustic17.zip` |
| hu | CV, FL, VP | `hu_xpf_acoustic17` (86.7 h) | Lex (75k words); 81% of FL and VP tokens; neither XPF `hu` (29%) nor Epitran `hun-Latn` (49%) reproduces it | CC0 | low | VXC `acoustic_models/hu_xpf_acoustic17.zip` |
| hy | CV, FL | `hy-AM_xpf_acoustic17` (21.8 h) | Lex (31k words); XPF `hy` reproduces 100% | CC0 | medium | VXC `acoustic_models/hy-AM_xpf_acoustic17.zip` |
| ka | CV, FL | `ka_xpf_acoustic16` (116.6 h, MFA 3.0.0a8 format) | Lex (80k words); XPF `ka` reproduces 100% | CC0 | medium | VXC `acoustic_models/ka_xpf_acoustic16.zip` |
| kmr | CV | `kmr_epi_acoustic17` (67.4 h) | Lex (12k words); 99.5% of CV tokens | CC0 | medium | VXC `acoustic_models/kmr_epi_acoustic17.zip` |
| ky | CV, FL | `ky_epi_acoustic17` (36.7 h) | Lex (10.6k words); 65% of FL tokens; Epitran `kir-Cyrl` reproduces 100% | CC0 | medium | VXC `acoustic_models/ky_epi_acoustic17.zip` |
| lg | CV, FL | `lg_vxc_acoustic20` (427.2 h) | Lex (108k words, custom); 73% of FL tokens; Epitran `lug-Latn` fits 36% | CC0 | low | VXC `acoustic_models/lg_vxc_acoustic20.zip` |
| mn | CV, FL | `mn_epi_acoustic19` (45.7 h) | Lex (15.6k words); Epitran `mon-Cyrl-bab` reproduces 96.7% | CC0 | medium | VXC `acoustic_models/mn_epi_acoustic19.zip` |
| ro | CV, FL, VP | `ro_xpf_acoustic17` (19.3 h) | Lex (10.7k words); 77% of FL, 87% of VP tokens; XPF `ro` reproduces 100% | CC0 | medium | VXC `acoustic_models/ro_xpf_acoustic17.zip` |
| ta | CV, FL | `ta_epi_acoustic17` (227.7 h) | Lex (136k words); Epitran `tam-Taml` reproduces 83.8%, fits 95% | CC0 | medium | VXC `acoustic_models/ta_epi_acoustic17.zip` |
| tt | CV | `tt_xpf_acoustic20` (30.0 h) | Lex (22k words); 99.6% of CV tokens | CC0 | medium | VXC `acoustic_models/tt_xpf_acoustic20.zip` |
| ug | CV | `ug_xpf_acoustic17` (195.0 h) | Lex (40.5k words); 95.6% of CV tokens; no usable fallback (XPF Uyghur is Cyrillic only) | CC0 | medium | VXC `acoustic_models/ug_xpf_acoustic17.zip` |
| uz | CV, FL | `uz_epi_acoustic17` (103.1 h) | Lex (78k words); 75% of FL tokens; Epitran `uzb-Latn` reproduces 100% | CC0 | medium | VXC `acoustic_models/uz_epi_acoustic17.zip` |
| it | CV, FL, VP | `it_vxc_acoustic17` (344.5 h) | `lexicons/italian.dict` (94k words) plus Epitran `ita-Latn` for the rest | CC0 | medium | VXC `acoustic_models/it_vxc_acoustic17.zip`, `lexicons/italian.dict` |
| ca | CV | none usable externally: `ca_vxc_acoustic16` is defective, Vargo's Catalan bundle is unverified; OpenVAD trains `ca_openvad` | Epitran `cat-Latn` lexicon of the training words; the bundle has a 155,595-word dictionary and a G2P model | `ca_openvad`: trained on Common Voice (CC0); bundle: not stated (data: ParlamentParla, cc-by-4.0 tag) | low (external candidates) | `https://sites.google.com/berkeley.edu/julian-vargo/linguistics-software` |

Counts over the 31 languages: high 6 (bg, cs, uk, hr, sr, zh-TW), medium 17 (bs, yue, bn, cv, cy, el, eu, hy, ka, kmr, ky, mn, ro, ta, tt, ug, uz), low 8 (ab, ba, et, fi, gn, hsb, hu, lg), none 0.

## Cross-cutting facts

### Model families and versions

- `*_mfa` official: GitHub releases of `mfa-models` (what `mfa model download` fetches, MFA 3.4 deprecates it, removal in 5.0) and a Hugging Face bundle per language (acoustic, dictionary, G2P in one repo, used by `mfa align_hf`). Only 20 languages are on Hugging Face; bg, cs and uk are there, `serbocroatian_mfa`, `croatian_mfa` and the `*_cv` models are not (`hf://models/MontrealCorpusTools/serbocroatian_mfa` does not exist).
- The Hugging Face bg, cs and uk bundles are retrains by MFA 3.4.3 (`train_date` 2026-10-09 to 2026-10-12, same phone counts 46, 48 and 87) of the GitHub releases (`bulgarian_mfa` 3.0.0 of 2024-02-26, `czech_mfa` 3.3.0 of 2025-05-05 with `meta.json` version 3.2.0, `ukrainian_mfa` 3.0.0 of 2024-03-21). Their cards cite "v3.3.0". The dictionaries differ slightly in size (bg 16,043 against 15,980 lines, cs 69,163 against 69,211). Pick one family per language and do not mix a GitHub acoustic model with a Hugging Face dictionary.
- `*_cv` (MFA 2.0, "compatible MFA version v2.0.0") are VoxCommunis models trained on Common Voice 7.0 and re-hosted by mfa-models: CC0, `meta.yaml` format, 2.0.0b trainer. Hours are small (Czech 49 h, Ukrainian 56 h, Greek 13 h, Bulgarian 5 h). The newer VoxCommunis models are larger and use Common Voice 16 to 20; prefer them.
- VoxCommunis models are MFA 2.2.17 format (`ka_xpf_acoustic16` is 3.0.0a8, `HKCantonese` cv19 is 3.2.0). MFA 3.4.3 ran `italian_cv`, `ca_vxc_acoustic16`, `kab_vxc_acoustic20` and `nl_epi_acoustic16` in the [calibration runs](forced-alignment.md#mfa-calibration-run-2026-11-08); the `full` build aligns every row of `mfa_models.tsv` except the held-out Abkhaz, `it_vxc_acoustic17` and `ca_openvad` among them, with the MFA pinned in `tools/`.
- Zip layout checked for all 32 candidate VoxCommunis zips: one top-level folder, `meta.json`, no `__MACOSX/` entry (the Kabyle zip has one). No `align` workaround is needed for these.
- `position_dependent_phones` is `false` in every VoxCommunis candidate and in `bulgarian_mfa` 3.0.0, `czech_mfa` 3.3.0 and `ukrainian_mfa` 3.0.0. It is `true` in `croatian_mfa` 2.0.0a (the `spn_B` case behind the export desync in `forced-alignment.md`; `--no_textgrid_cleanup` already handles it).
- The VoxCommunis head the repo pins contains `lexicons/rw_epi_lexicon17.txt` (11,194,188 bytes, LFS), which the `rw` row does not use: it names no dictionary, and Epitran builds the Kinyarwanda lexicon.

### Official dictionary and G2P agree with their acoustic models

| Trio | Acoustic phones | Dictionary phones | G2P phones |
| :-- | --: | --: | --: |
| `bulgarian_mfa` 3.0.0 / 3.0.0 / 2.0.0a | 46 | 46 | 46 |
| `czech_mfa` 3.3.0 | 48 | 48 | 47 |
| `ukrainian_mfa` 3.0.0 | 87 | 84 | 87 |
| `serbocroatian_mfa` 3.3.0 | 61 | 61 | 61 (Serbian) and 61 (Croatian) |
| `croatian_mfa` 2.0.0a | 65 | 65 | 65 |
| `mandarin_mfa` HF bundle | 142 | 130 (Taiwan) | not checked |

No G2P emits a phone outside its acoustic model, so the `PronunciationG2PMismatchError` of the Russian 3.1.0 trio is not expected here.

### Lexicon coverage on the index sources (token share, %)

Official dictionaries, with the G2P of the same trio closing the rest through `--g2p_model_path`:

| Language | Dictionary | CV | FL | VP |
| :-- | :-- | --: | --: | --: |
| bg | `bulgarian_mfa` | 87.4 | 78.0 | |
| cs | `czech_mfa` | 97.3 | 87.8 | 94.6 |
| uk | `ukrainian_mfa` | 97.1 | 79.1 | |
| sr (Cyrillic) | `serbocroatian_mfa` | 95.8 | 65.5 | |
| hr | `serbocroatian_mfa` | | 80.1 | 84.4 |
| hr | `croatian_mfa` 2.0.0a | | 83.0 | 98.3 |
| bs | `serbocroatian_mfa` | | 80.1 | |

VoxCommunis lexicons (CC0), with the fallback G2P measured against the model's phone inventory ("identical" is over lexicon entries, "fit" over the out-of-vocabulary tokens of all the language's sources pooled):

| Language | Lex words | CV | FL | VP | Fallback | Identical | Fit |
| :-- | --: | --: | --: | --: | :-- | --: | --: |
| ab | 32,198 | 41.9 | | | XPF `ab` | 100 | 24.4 |
| ba | 70,635 | 85.1 | | | XPF `ba` | 100 | 0.4 |
| bg | 18,458 | 97.1 | 67.0 | | XPF `bg` | 98.5 | 96.3 |
| bn | 36,371 | 99.5 | 88.2 | | Epitran `ben-Beng` | 98.3 | 94.7 |
| cs | 44,155 | 98.9 | 84.9 | 90.0 | XPF `cs` | 47.2 | 53.4 |
| cv | 6,779 | 68.1 | | | XPF `cv` | 84.6 | 93.2 |
| cy | 18,929 | 100.0 | 91.3 | | Epitran `cym-Latn` | 38.5 | 45.1 |
| el | 5,984 | 99.3 | 59.7 | | XPF `el` | 100 | 97.2 |
| et | 35,340 | 99.4 | 73.3 | 81.1 | Epitran `est-Latn` | 1.8 | 4.1 |
| eu | 63,438 | 98.1 | | | XPF `eu` | 100 | 99.9 |
| fi | 13,339 | 99.6 | 51.8 | 63.8 | Epitran `fin-Latn` | 17.6 | 76.8 |
| gn | 4,298 | 90.4 | | | XPF `gn` | 100 | 100 |
| hsb | 5,803 | 90.5 | | | XPF `hsb` | 100 | 100 |
| hu | 74,593 | 95.8 | 81.8 | 80.7 | Epitran `hun-Latn` (XPF `hu` 29.2 / 30.5) | 49.5 | 51.9 |
| hy | 30,783 | 90.6 | 78.0 | | XPF `hy` | 100 | 99.8 |
| ka | 79,938 | 97.4 | 84.5 | | XPF `ka` | 100 | 98.2 |
| kmr | 11,763 | 99.5 | | | Epitran `kmr-Latn` | 46.5 | 41.1 |
| ky | 10,612 | 100.0 | 64.7 | | Epitran `kir-Cyrl` | 100 | 98.1 |
| lg | 108,083 | 99.9 | 73.0 | | Epitran `lug-Latn` | 20.5 | 35.6 |
| mn | 15,595 | 99.9 | 77.7 | | Epitran `mon-Cyrl-bab` | 96.7 | 99.1 |
| ro | 10,679 | 93.6 | 77.2 | 86.5 | XPF `ro` | 100 | 100 |
| sr | 3,616 | 89.6 | 55.7 | | Epitran `srp-Cyrl` | 4.7 | 44.5 |
| ta | 136,227 | 99.6 | 80.0 | | Epitran `tam-Taml` | 83.8 | 95.3 |
| tt | 22,222 | 99.6 | | | XPF `tt` (needs a script argument; not run) | | |
| ug | 40,514 | 95.6 | | | Epitran `uig-Arab` | 17.4 | 14.8 |
| uk | 52,167 | 98.7 | 78.2 | | XPF `uk` | 100 | 98.3 |
| uz | 78,401 | 87.0 | 75.3 | | Epitran `uzb-Latn` | 100 | 97.1 |
| it | 94,290 | 85.9 | 88.0 | 89.8 | Epitran `ita-Latn` | 42.3 | 86.5 |

- Wherever "identical" is 100%, the lexicon was written by that exact tool, so the fallback shares the lexicon's phone convention and is the clean way to close the gap. The language's fit then says how many unseen words the tool can pronounce with the model's phones.
- The missing phones behind low "fit" values are few and systematic (token-weighted): ba `ð` and `θ`; cs `ː` as a separate symbol; hu `ː`, `a`, `e`; et `ɑ`, `tː`, `kː`, `v`; fi `n̪`, `ɦ`, `x`, `l̪`, `ç`, `g`; cy `ɨː`, `ʒ`, `e`; lg `ɾ`, `ɡ`, prenasalised stops; ug `a`, `ɛ`, `ʁ`; ab `p`, labialised consonants. Each would need a documented phone remap, which is an owner decision.
- Epitran's code list (v1.35.3, MIT) checked file by file: it has `ces-Latn`, `ukr-Cyrl`, `srp-Cyrl`, `srp-Latn`, `hrv-Latn`, `ron-Latn`, `hun-Latn`, `fin-Latn`, `est-Latn`, `cym-Latn`, `ben-Beng`, `kat-Geor`, `tam-Taml`, `uzb-Latn`, `uzb-Cyrl`, `kir-Cyrl`, `mon-Cyrl-bab`, `kmr-Latn`, `lug-Latn`, `uig-Arab`, `ita-Latn`, `cat-Latn`, `yue-Latn` and `cmn-Latn` (romanisations, not characters). It has no Armenian, Greek, Bulgarian, Basque, Bashkir, Abkhaz, Chuvash, Guarani, Tatar, Upper Sorbian, Bosnian or Han-script code.
- XPF (`CohenPr-XPF/XPF`, `Data/`) has `ab`, `ba`, `be`, `bg`, `cs`, `cv`, `el`, `eu`, `gn`, `hsb`, `hu`, `hy`, `ka`, `ky`, `ro`, `ta`, `tt`, `ug` (Cyrillic only), `uk`, `uz`, `tr`, `mk`, `sq`, and none of sr, hr, bs, et, fi, cy, bn, mn, lg, kmr, yue, zh.

## Notes per language

### Bulgarian (bg; CV, FLEURS)

- Best: `bulgarian_mfa` 3.0.0 acoustic (35.1 h, 172 speakers, 46 phones, MFA 3.0.0, `position_dependent_phones` false), dictionary 3.0.0 (wikipron source) and G2P `bulgarian_mfa` 2.0.0a (46 phones, no 3.0.0 G2P release exists; the Hugging Face bundle has a newer one). Training data: Common Voice Bulgarian 16.1 (13.72 h, CC0) and GlobalPhone Bulgarian 3.1 (21.38 h, ELRA).
- CC0 alternative: `bg_xpf_acoustic16` (Common Voice 16, 13.6 h, 95 speakers, 40 phones) with `bg_xpf_lexicon16` (18.5k words; 97% of CV, 67% of FL tokens). XPF `bg` reproduces 98.5% of the lexicon, so XPF can close the gap (96% of the remaining tokens fit). Older: `bulgarian_cv` 2.0.0 (5 h).
- Confidence high. The official model is trained on little more speech than the CC0 one, so the licence trade can be measured against the bar: both are cheap to run.

### Czech (cs; CV, FLEURS, VoxPopuli)

- Best: `czech_mfa` 3.3.0, dictionary 3.3.0 and G2P 3.3.0 (48, 48 and 47 phones). 621.6 h, 1,597 speakers. Training data: Common Voice Czech 9.0 (71.36 h), a CC BY-NC-ND 3.0 parliament corpus (80.59 h), GlobalPhone Czech (31.65 h) and the CC BY 4.0 Large Corpus of Czech Parliament Plenary Hearings (438.35 h). The Common Voice and parliament material matches the VoxPopuli domain well.
- CC0 alternative: `cs_xpf_acoustic17` (70.3 h, 37 phones) with `cs_xpf_lexicon17` (44k words; CV 98.9%, FL 84.9%, VP 90.0% of tokens). XPF `cs` reproduces only 47% of that lexicon and emits a loose `ː`, so there is no clean fallback; use `mfa train_g2p` on the lexicon or take the official model. Older: `czech_cv` 2.0.0 (49 h).
- Confidence high; licence flag as above (the NC-ND corpus is the one training source that could matter beyond the GlobalPhone question).

### Ukrainian (uk; CV, FLEURS)

- Best: `ukrainian_mfa` 3.0.0 (191.4 h, 1,151 speakers, 87 phones), dictionary and G2P 3.0.0. Training data: Common Voice Ukrainian 16.1 (94.8 h), GlobalPhone Ukrainian (14.11 h), M-AILABS Ukrainian (83.22 h, 6 speakers, M-AILABS licence).
- CC0 alternative: `uk_xpf_acoustic17` (95.7 h, 1,044 speakers, 38 phones) with `uk_xpf_lexicon17` (52k words; CV 98.7%, FL 78.2%). XPF `uk` reproduces 100% and fits 98% of the rest, so this is a complete CC0 route. Older: `ukrainian_cv` 2.0.0 (56 h).
- Confidence high.

### Croatian, Serbian, Bosnian (hr: FLEURS, VoxPopuli; sr: CV, FLEURS; bs: FLEURS)

- `serbocroatian_mfa` 3.3.0 (GitHub only, trained 2025-05-08): 22.5 h, 256 speakers, 12,430 utterances, 61 phones including pitch-accent variants (`aː˦˨`), `use_pitch` true, `meta.json` language `unknown`. Dictionary 3.3.0 (69,307 words, same 61 phones, Cyrillic and Latin keys). Two G2P models: `serbocroatian_serbian_mfa` (299 Cyrillic graphemes, no Latin) and `serbocroatian_croatian_mfa` (Latin including `ž č š ć đ`). So Serbian text goes through the Serbian G2P and Croatian or Bosnian text through the Croatian one. Common Voice Serbian and FLEURS `sr_rs` are 99.6% to 99.9% Cyrillic; FLEURS `hr_hr` and `bs_ba` are 100% Latin.
- Training corpora of this model are not on its card (the `Training corpora` block is empty) and its `README.md` is empty. The training config names `common_voice_serbian` as a sub-corpus. Treat the GlobalPhone question as open.
- `croatian_mfa` 2.0.0a (MFA 2.0 trainer, 54.9 h, 170 speakers, 65 phones, `position_dependent_phones` true) with dictionary and G2P 2.0.0a: Common Voice Serbian 9.0 (CC0) and GlobalPhone Croatian 3.1 (ELRA). Its dictionary covers 98.3% of VoxPopuli Croatian tokens (the `serbocroatian_mfa` dictionary 84.4%) and 83.0% of FLEURS (80.1%).
- Which of the two labels Croatian best is not decidable on paper; both are a complete official trio. The build uses `serbocroatian_mfa`, which has the advantage of one model for hr, sr and bs and no position-dependent phones; with it VoxPopuli `hr` is over the 1% bar ([ADR 0018](../adr/0018-datasets.md#speech-sources)), and `croatian_mfa`, whose dictionary covers 98.3% of VoxPopuli Croatian tokens, is the untested alternative.
- Serbian CC0 option: `sr_chr_acoustic17` is weak. Only 4.5 h, a 3.6k-word lexicon made by Charsiu G2P, and 699 vowel-initial words of which 99% start with a spurious voiced sibilant (`а` becomes `z a`, `авантура` becomes `ʒ a v ɐ n t ʊ r ɐ`). Do not use it. `serbocroatian_mfa` is the only sound route for Serbian.
- Bosnian: no model of its own anywhere (mfa-models, VoxCommunis). The Croatian G2P plus the Serbo-Croatian model is the closest; Bosnian ijekavian forms are covered by the Latin G2P but any Bosnian-specific orthography effects are not verified. Confidence medium.

### Taiwan Mandarin (zh-TW; Common Voice)

- `mandarin_mfa` 3.0.0 can align `zh-TW`. The HF bundle's card (retrained 2026-10-14 by MFA 3.4.3, 734.4 h, 7,272 speakers, 142 phones, `language` `chinese`) lists Common Voice Chinese (Taiwan) with 72.75 h among its training data; the existing notes say the same for the 3.0.0 release.
- Dictionary `mandarin_taiwan_mfa` 3.0.0 (about 17k entries, traditional characters, 130 phones all inside the acoustic model) with G2P `mandarin_taiwan_mfa` 3.0.0 for unknown words. Character coverage of the Common Voice zh-TW sample by max-match: 98.1% of Han characters, 87.6% of sentences fully covered. The simplified `mandarin_china_mfa` dictionary gets 90.0% and 48.3%, so use the Taiwan one.
- MFA's tokeniser (`montreal_forced_aligner/tokenization/chinese.py`, `main`): `spacy-pkuseg` is trained on simplified text, so it converts the input with `hanziconv`, segments, and converts the words back to traditional when the input was traditional. The repo's `tools/mfa` already carries `spacy-pkuseg`; `hanziconv` and `dragonmapper` are imports of the same tokeniser (not checked whether `tools/mfa` has them).
- CC0 alternative: VoxCommunis `zh-TW_mfa_acoustic21_toned` (Common Voice 21, 72.1 h, 1,761 speakers, 122 toned phones, MFA 2.2.17) with `zh-TW_mfa_lexicon21_toned` (14.3k words made with MFA G2P, 96.1% of characters, 73.7% of sentences covered). It needs the same pre-segmentation of the transcripts.
- Confidence high (official trio). Licence flag as for `zh` today.

### Cantonese (yue; Common Voice `yue` and `zh-HK`, FLEURS `yue_hant_hk`)

- There is no MFA Cantonese acoustic model, dictionary or G2P in mfa-models or on the MFA Hugging Face organisation, and MFA's tokeniser has none (`tokenization/spacy.py` selects English, Japanese, Korean, Chinese (Mandarin) and Thai tokenisers, otherwise a plain space splitter). `mandarin_mfa` must not be used for Cantonese: the Taiwan dictionary covers only 80.9% of the characters of Common Voice `zh-HK` and the phone inventory and tones are Mandarin.
- Best: HKCantonese models by Chenzi Xu (`https://github.com/chenchenzi/HKCantonese_models`, MIT, last push 2024-11-14). `acoustic_model_cv19_v1/v2/v3.zip`: MFA 3.2.0, trained on the validated Common Voice 19 `zh-HK` plus `yue` sets, 305.6 h, 3,400 speakers, phones 83, 82 and 63 (v1 keeps pronunciation variants, v2 drops them, v3 also splits checked syllables). Each has a matching lexicon (`cv19_val_lexicon_v1.dict` and so on; 6.4k, 5.2k and 5.2k lines, with pronunciation and silence probabilities) and every lexicon phone is in its model. The lexicons are character-level (one entry per Han character plus English words), so the transcript must be split into one word per character (Latin words stay whole). v3 is the simplest. An Interspeech 2025 study by the same group (Xu et al.) found decent alignment accuracy for these models on Hong Kong spontaneous speech (abstract only read).
- Coverage by max-match: HKCantonese lexicon 99.7%, 99.8% and 99.5% of Han characters on Common Voice `yue`, `zh-HK` and FLEURS; 97.1%, 98.6% and 86.4% of the sentences fully covered. The remaining characters would become `spn` one by one.
- Alternative (CC0, VoxCommunis): `yue_epi_acoustic19` (197.7 h, 68 phones) and `yue_vxc_acoustic21_toned` (198.1 h, 169 toned phones) with 12.8k-word lexicons (mostly two-character words). They cover 99.8% of `yue` characters but only 93.6% of `zh-HK` and 92.9% of FLEURS characters (62.8% and 17.3% of sentences fully covered), and need a Cantonese word segmenter that MFA does not ship; how VoxCommunis segmented is not documented in the files read. The two lexicons hold the same words.
- Pronunciation fallback for unseen characters: none verified. Epitran has `yue-Latn` for Jyutping romanisation only, XPF has no Cantonese.
- Confidence medium. The HKCantonese route needs a tiny preprocessing step (character split) but no tokeniser.

### Greek, Hungarian, Romanian, Armenian, Georgian, Basque (el, hu, ro, hy, ka, eu)

- All VoxCommunis `xpf` models: `el_xpf_acoustic16` (17.8 h, 23 phones), `hu_xpf_acoustic17` (86.7 h, 62 phones), `ro_xpf_acoustic17` (19.3 h, 29 phones), `hy-AM_xpf_acoustic17` (21.8 h, 36 phones), `ka_xpf_acoustic16` (116.6 h, 33 phones, 3.0.0a8 format), `eu_xpf_acoustic17` (265.7 h, 35 phones). The older `greek_cv` (13 h), `hungarian_cv`, `romanian_cv`, `armenian_cv`, `georgian_cv`, `basque_cv` (CC0, Common Voice 7.0) are the MFA-hosted equivalents.
- Fallback: XPF reproduces 100% of the el, hy, ka, ro and eu lexicons and fits 97% to 100% of the unseen tokens, so these are closed routes (medium). Greek needs it most (FLEURS 60% of tokens in the 6k-word lexicon).
- Hungarian is the exception (low): the lexicon covers 81% of FLEURS and VoxPopuli tokens and neither XPF `hu` (29% identical) nor Epitran `hun-Latn` (49%) matches its conventions; the tools emit a separate `ː` and plain `a` and `e`, which are not phones of the model as such.
- Romanian: Vargo's Romanian MFA bundle (about 100 h of the RSC corpus, MFA 3.3.8, 18,252-word dictionary and a G2P trained on the Romanian CV dictionary, hosted on Berkeley Box) is a larger-data alternative, but the RSC corpus is available on request only and the bundle has no stated licence. Not recommended.

### Welsh, Estonian, Finnish (cy, et, fi)

- `cy_cvu_acoustic20` (117.9 h), `et_cvu_acoustic20` (47.0 h), `fi_cvu_acoustic20` (13.8 h); lexicons from `commonvoice-utils` (`cvu`). No official model, no `*_cv` model, no other MFA-format model found.
- Welsh is usable (CV tokens 100%, FLEURS 91%). Estonian and Finnish are not without a G2P: FLEURS and VoxPopuli tokens are only 52% to 81% covered, and Epitran's `est-Latn` reproduces 1.8% of the Estonian lexicon (it emits `ɑ`, long stops and palatalised consonants that the model lacks as such), `fin-Latn` 17.6% (fits 77% of the rest). The practical route for all three is `mfa train_g2p` on the shipped lexicon (regular orthographies, 13k to 35k words), which the build takes (`cy_openvad`, `et_openvad`, `fi_openvad`); this survey does not measure its fit. The Finnish model is also the smallest of the three (13.8 h).

### Bengali, Mongolian, Kyrgyz, Uzbek, Tamil (bn, mn, ky, uz, ta)

- `epi` models, so Epitran is the matching fallback: `bn_epi_acoustic17` (72.3 h; `ben-Beng` reproduces 98.3%), `mn_epi_acoustic19` (45.7 h; `mon-Cyrl-bab` 96.7%), `ky_epi_acoustic17` (36.7 h; `kir-Cyrl` 100%), `uz_epi_acoustic17` (103.1 h; `uzb-Latn` 100%), `ta_epi_acoustic17` (227.7 h; `tam-Taml` 83.8%, 99.7% of its output inside the model's phones). Unseen-token fit 95% to 99%.
- Older MFA-hosted: `kyrgyz_cv`, `uzbek_cv` (0.24 h, 5 speakers, unusable), `tamil_cv` (198 h, Common Voice 7.0). A `tamil_mfa` dictionary and G2P are in the `mfa-models` tree (2,482 words) but have no release and no acoustic model.
- `bn_epi_acoustic17` lists 11,799 speakers for 72 h in its `meta.json` (the reason is not verified); it does not matter for alignment.

### Kurmanji, Luganda, Uyghur, Tatar (kmr, lg, ug, tt)

- `kmr_epi_acoustic17` (67.4 h, 68 phones, 99.5% of CV tokens), `lg_vxc_acoustic20` (427.2 h, 64 phones, 108k-word custom lexicon), `ug_xpf_acoustic17` (195.0 h, 32 phones, 95.6% of CV tokens), `tt_xpf_acoustic20` (30.0 h, 99.6%).
- Luganda is low because FLEURS leaves 27% of tokens unknown and Epitran `lug-Latn` fits only 36% (prenasalised stops, `ɾ`, `ɡ`). Uyghur: Common Voice is Arabic script, XPF Uyghur is Cyrillic only, Epitran `uig-Arab` fits 15% (`a`, `ɛ` missing); fine for Common Voice alone since only 4.4% of tokens are unknown. Tatar: XPF `tt` needs a script argument (`cyrillic` or `latin`) and was not run.

### Abkhaz, Bashkir, Chuvash, Guarani, Upper Sorbian (ab, ba, cv, gn, hsb)

- `ab_xpf_acoustic16` (59.1 h): the lexicon covers only 42% of Common Voice tokens (20% of types), and XPF `ab`, which reproduces the lexicon exactly, emits phones the model lacks (`p`, `kʷ`, `ħʷ`, `dz`, `ʃʷ`, `ʡ`): only 24% of the rest fits. Low.
- `ba_xpf_acoustic16` (250.6 h): 85% of tokens; XPF emits `ð` and `θ` which the model lacks, so the fallback fits 0.4%. A two-phone remap would close it; the build uses a trained G2P (`ba_openvad`) instead. Low.
- `cv_xpf_acoustic17` (23.5 h): 68% of tokens in a 6.8k-word lexicon; XPF `cv` reproduces 84.6% and fits 93%. Medium.
- `gn_xpf_acoustic17` (3.4 h, 81 speakers) and `hsb_xpf_acoustic17` (2.6 h, 20 speakers): lexicon and XPF fallback are fine but the models are tiny. Low. MFA-hosted older `guarani_cv` and `sorbian_upper_cv` have the same data limits.

## Italian and Catalan

### Italian

- Better candidate than `italian_cv`: `it_vxc_acoustic17` (Common Voice 17, 344.5 h, 6,805 speakers, 236,459 utterances, 60 phones, MFA 2.2.17, `position_dependent_phones` false) plus `lexicons/italian.dict` (94,356 lines, last uploaded 2026-07-19, its 60 phones equal the model's). Both CC0. `italian_cv` is 288 h of Common Voice 7.0 with a 132-phone inventory in its `meta.yaml`; its 66.8% fixed-rule drops in the [MFA calibration run](forced-alignment.md#mfa-calibration-run-2026-11-08) came from phones stretching over pauses.
- Coverage of `italian.dict`: CV 85.9%, FLEURS 88.0%, VoxPopuli 89.8% of tokens. The older `italian_cv.dict` covers more (98.3%, 96.3%, 95.5%) but belongs to the other model. For the unseen tokens (about 11%), Epitran `ita-Latn` gives phones inside the new model for 86.5% of the tokens (it reproduces 42.3% of the lexicon exactly, so the convention is close but not identical). Italian is an `external` row of `mfa_models.tsv`, like `nl`, `kab` and `be`, so the shipped lexicon travels with the model.
- Official model in preparation: the `mfa-models` commit of 2026-10-22, "Updates for WIP Italian model training", adds an `italian_mfa` phone-group file and corpus-preparation scripts for Emozionalmente, M-AILABS Italian, MagicData Italian (scripted and spontaneous), ML-TED, MLS Italian and VoxForge. No `italian_mfa` release exists on GitHub or Hugging Face on 2026-11-20. When released, expect NC-licensed training data (MagicData and Emozionalmente licences not checked).
- Confidence medium; Epitran `ita-Latn` is the fallback for the words the lexicon lacks.

### Catalan

- `ca_vxc_acoustic16` cannot be rescued by a better lexicon. Its 2,880 "phones" contain 213 symbols that start with `_` (`_alemany`, `_cloud`, `_avold`) and many glued pairs (`d_k`, `g_p`, `i_b`); its dictionary is named `ca_lexicon-IPA` and is not shipped. The model was trained on 2,650 h of Common Voice 16 with a lexicon whose phone field was mis-parsed. This is consistent with the 46% word fit of the Epitran lexicon and the failed calibration in [`forced-alignment.md`](forced-alignment.md#mfa-calibration-run-2026-11-08).
- No other Catalan model exists in mfa-models (no directory, no config), on the MFA Hugging Face organisation, or in VoxCommunis (textgrids only, no lexicon file, and the defective model).
- External option: Julian Vargo's Catalan MFA bundle (2025): acoustic model, dictionary (155,595 words, WikiPron Catalan broad transcription plus G2P-generated entries, with and without probabilities) and a G2P model; trained on 90 h of clean ParlamentParla (Hugging Face tag `cc-by-4.0`, data "released conforming the terms of use" of the Catalan Parliament) with MFA 3.2.3; hosted on `berkeley.box.com`. The Box files could not be fetched here, so phone-set consistency, licence and file integrity are not verified. It is read parliamentary speech, a different domain from Common Voice. Confidence low.
- OpenVAD trains `ca_openvad` with `mfa train` on Common Voice Catalan train speakers and an Epitran `cat-Latn` lexicon ([note](forced-alignment.md#catalan-self-trained-model-owner-2026-11-20)). A WikiPron-based dictionary is a route not researched further (the MFA 3.x dictionaries were built from WikiPron and `mfa-models` has scrape scripts).

## Not verified and not done

- This survey measures no alignment quality; the quality-bar figures are in [ADR 0018](../adr/0018-datasets.md#speech-sources) and the [forced-alignment note](forced-alignment.md).
- `serbocroatian_mfa` training corpora; the M-AILABS licence text; the licences of Emozionalmente and MagicData; the XPF licence; whether `hanziconv` and `dragonmapper` are in `tools/mfa`.
- The Box-hosted Catalan, Romanian and Ladino bundles of Vargo (not downloaded).
- Coverage numbers are estimates on a 20,000-row prefix of each file with a simplified normaliser; MFA's own normalisation (abbreviations, clitic handling, Unicode folding) may move them by a few points.
- How VoxCommunis segmented Cantonese text.

## Sources

- mfa-models repository, releases, tree, model cards and docs source: <https://github.com/MontrealCorpusTools/mfa-models> (`acoustic/`, `dictionary/`, `g2p/`, `config/acoustic/serbocroatian.yaml`, `config/metadata/serbocroatian.json`, `docs/source/acoustic/*/*.md`, `docs/source/corpus/Croatian/*.md`, commit "Updates for WIP Italian model training", 2026-10-22).
- mfa-models documentation site: <https://mfa-models.readthedocs.io/en/latest/acoustic/index.html>, <https://mfa-models.readthedocs.io/en/latest/acoustic/Czech/Czech%20CV%20acoustic%20model%20v2_0_0.html>.
- MFA models on Hugging Face: <https://huggingface.co/MontrealCorpusTools>; `bulgarian_mfa`, `czech_mfa`, `ukrainian_mfa`, `mandarin_mfa` model cards and `acoustic/meta.json`.
- VoxCommunis dataset: <https://huggingface.co/datasets/pacscilab/VoxCommunis> (card, `acoustic_models/`, `lexicons/`, revision `54d61df1ca273798563e1a48ef9d781ad2a04bc9`); code and per-language documentation: <https://github.com/pacscilab/voxcommunis> (`vxc-documentation/yue_epi_CantoneseYue.html`, `vxc-documentation/sr_chr_Serbian.html`); Ahn and Chodroff 2022, LREC: <https://aclanthology.org/2022.lrec-1.566/>.
- Montreal Forced Aligner repository and source: <https://github.com/MontrealCorpusTools/Montreal-Forced-Aligner> (`montreal_forced_aligner/tokenization/chinese.py`, `spacy.py`; latest release v3.4.4, 2026-11-16).
- McAuliffe et al. 2026, "Montreal Forced Aligner and the state of speech-to-text alignment in 2026" (VoxCommunis dictionaries for 34 further languages, WikiPron dictionaries): <https://arxiv.org/html/2606.18466v1>.
- HKCantonese models: <https://github.com/chenchenzi/HKCantonese_models>; Xu et al., "Performance of Montreal Forced Aligner on Cantonese Spontaneous Speech", Interspeech 2025: <https://chenzixu.netlify.app/project/interspeech25>.
- Vargo MFA bundles (Catalan, Romanian, Ladino): <https://sites.google.com/berkeley.edu/julian-vargo/linguistics-software>.
- ParlamentParla: <https://huggingface.co/datasets/projecte-aina/parlament_parla>, <https://github.com/CollectivaT-dev/ParlamentParla>.
- Epitran: <https://github.com/dmort27/epitran> (v1.35.3, 2026-10-08, MIT; `epitran/data/map/`).
- XPF Corpus: <https://github.com/CohenPr-XPF/XPF> (`Data/`).
- `commonvoice-utils`: <https://github.com/ftyers/commonvoice-utils> (AGPL-3.0); CharsiuG2P: <https://github.com/lingjzhu/CharsiuG2P> (MIT).
- Armenian MFA (GPL-3.0): <https://github.com/jhdeov/armenianMFA>.
- RSC corpus access: <https://speed.pub.ro/downloads/speech-datasets>.
- Repo files read: `training/src/openvad_train/dataset/mfa_models.tsv`, `training/src/openvad_train/dataset/lexicon.py`, `docs/project/notes/forced-alignment.md`, `docs/project/adr/0024-training-data-licence-policy.md`, `docs/project/adr/0025-alignment-labelling.md`.
