# SubInPhon

SubInPhon is a research codebase for learning phonological patterns with sequence-to-sequence neural networks. It supports three experiment modalities:

- `text`: UR-to-SR prediction from symbolic strings
- `feature`: UR-to-SR prediction with phonological feature embeddings
- `audio_t1` and `audio_t2`: speech-to-text-and-spectrogram modeling with Translatotron 1 or 2

The project currently centers on generated datasets for two pattern families:

- backness harmony
- final devoicing (under-construction)

## What The Pipeline Does

For each run, the project:

1. builds a language object from `src/languages_config.json`
2. generates harmony/disharmony annotation files under `dataset/`
3. loads one generated CSV for the selected condition
4. splits the dataset into train/validation/test subsets
5. trains or inspects a seq2seq model
6. writes checkpoints, prediction logs, accuracy files, attention plots, and embedding plots under `output/`

The same high-level loop is used across text, feature, and audio experiments, with modality-specific datasets, models, and recorders.

## Repository Layout

- `src/main.py`: CLI entry point
- `src/experiment_runner.py`: experiment orchestration for text, feature, and audio runs
- `src/hyper_params.py`: default experiment settings and output conventions
- `src/language_registry.py`: language construction from config
- `src/languages_config.json`: language inventory and syllable/word-structure specifications
- `src/language_generator.py`: language/pattern generation logic
- `src/text_dataset.py`, `src/feature_dataset.py`, `src/audio_dataset.py`: dataset loaders
- `src/text_network.py`, `src/feature_network.py`: Bahdanau seq2seq models for text and feature experiments
- `src/audio_network_t1.py`: audio seq2seq model based on Google Translatotron 1
- `src/audio_network_t2.py`: audio seq2seq model based on Google Translatotron 2
- `src/text_trainer.py`, `src/audio_trainer.py`: training, evaluation, checkpoint loading, inspection, and audio interpretability
- `src/text_recorder.py`, `src/audio_recorder.py`: accuracy/prediction logging and plot bookkeeping
- `src/utils.py`: plotting and file-saving helpers
- `misc/`: helper scripts outside the main experiment pipeline

## Installation

Use Python `3.10`.

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Quick Start

Run commands from the repository root. The defaults are `audio_t1` and `EnglishBH_shortened`.

For text and feature experiments, set `directionality = ["l2r", "r2l"]` in `src/hyper_params.py`. Run the EnglishBH configuration used in the papers with:

```bash
python3 src/main.py --modality text --lang-name EnglishBH --property "" --data-proportion 0.1
python3 src/main.py --modality feature --lang-name EnglishBH --property "" --data-proportion 0.1
```

For the other text and feature configurations, use the language, property, and sampling proportion in the table below. Add `--device cpu` to use CPU instead of CUDA.

For the audio experiment, first set `directionality = ["l2r"]` and configure `audio_root` in `src/hyper_params.py`. Supply the WAV files and TextGrids described under Data Expectations, then run:

```bash
python3 src/main.py --modality audio_t1 --lang-name EnglishBH_shortened --property "" --data-proportion 1.0
```

Use `--modality audio_t2` for Translatotron 2. These commands use the default two runs. Set `--runs` and `--trial-num` as needed.

## Current Language Entries

The language registry currently includes:

- `EnglishBH`
- `EnglishBH_shortened`
- `EnglishBH_expanded`
- `EnglishFD`: under-construction

These entries are defined in `src/languages_config.json`.

`EnglishBH_shortened` includes the `aud_vowel` variant (`e` → `eɪ`, `o` → `oʊ`). Generation adds `ur_var` and `sr_var` for audio file references; text and feature experiments use the unchanged base strings.

## Configurations Used in the Papers

The text, feature, and audio experiments used the following settings:

| Experiment | `lang_name` | `property` | `data_proportion` | `directionality` |
| --- | --- | --- | --- | --- |
| text and feature | `EnglishBH` | `""` (none) | `0.1` | `["l2r", "r2l"]` |
| text and feature | `EnglishBH_expanded` | `""` (none) | `0.0001` | `["l2r", "r2l"]` |
| text and feature | `EnglishBH` | `"nonidentical"` | `0.2` | `["l2r", "r2l"]` |
| audio | `EnglishBH_shortened` | `""` (none) | `1.0` | `["l2r"]` |

## Run Modes and Checkpoints

- `train and evaluate`: train on the train split and evaluate on the test split each epoch.
- `tuning`: train on the train split and evaluate on the validation split each epoch.
- `inspection`: skip training and inspect existing checkpoints.
- `interpretability` (audio only): skip training and other inspection; compare vowel-feature classification in raw acoustic input and saved epoch −1/final models.

Interpretability automatically looks for the legacy `aud` checkpoint pair if the selected run's `aud_t1` or `aud_t2` checkpoint directory is absent. If the model-specific directory exists, both checkpoints must be there. The selected modality must match the architecture of any legacy checkpoints.

Training is followed by attention and embedding inspection. Inspection and interpretability modes require the original trial ID, matching settings, and saved checkpoints in the expected output directories.

Use `--resume-model-file PATH` to continue training from a saved model. It restores weights and the next epoch number, but not optimizer state; `--n-epochs` is the total epoch limit.

## Command-Line Options

`src/main.py` supports:

- `--modality {text,feature,audio_t1,audio_t2}`
- `--trial-num TRIAL_ID`
- `--runs N | START:STOP[:STEP]`
- `--data-proportion FLOAT`
- `--n-epochs INT`
- `--save-epochs INT`
- `--base-seed INT`
- `--lang-name LANGUAGE_KEY`
- `--property PROPERTY_LABEL`
- `--run-mode {"train and evaluate","tuning","inspection","interpretability"}` (interpretability: audio only)
- `--pred-log {vowel_only_error,consonant_vowel_error,all_correct_syll}`
- `--device {cpu,cuda}`
- `--resume-model-file PATH`
- `--run-mode interpretability` (audio only): extract top-layer vowel representations from saved epoch −1 and final T1/T2 models and compare them with raw dB mel input. Regression uses five representations: encoder layer 2 with forward/backward outputs concatenated, decoder context, decoder LSTM, synthesizer context/upsampling, and synthesizer LSTM layer 2. RSA uses those five neural representations plus model-generated acoustics. `hp.neural_repr_report` sets the shared HTML, with separate language/property/direction settings and three parallel analysis pages: vowel-interval regression, word-timeline regression, and RSA – Euclidean. Vowel-interval regression overlays initial and final models in each of its four figures; RSA line figures also overlay initial and final models; word-timeline figures and neural-to-neural heatmaps retain independent before/after-training tabs. Condition colors and T1/T2 line styles distinguish models; backness and height have separate panels. Vowel-interval initial-model lines use 35% opacity and final-model lines full opacity, with the same condition colors and T1 solid/T2 dashed styles; the raw-input baseline is gray dotted. Conditions are never averaged together. Discrete representation curves show mean ±1 run SD as error bars. Word-timeline figures have five rows × six columns (backness/height × raw/V1/V2); gray equal-slot grids are schematic and do not realign acoustic inputs. Both saved models are required. Vector archives are stored in the `<report-stem>_data` folder. Two report-wide CSVs beside the HTML—`<report-stem>_regression.csv` and `<report-stem>_rsa.csv`—store plot identifiers and individual-run scores only. They cover both regression analyses and all RSA comparison types and stages, including per-vowel and within-run vowel-average scores. Across-run means/SDs are computed for HTML only. Timeline CSV coordinates use word progress (%) for every representation, including decoder slot centers. CSVs contain no cache bookkeeping or diagnostic counts. `utils.rebuild_neural_repr_report(recorder, report_file)` recalculates scores from the saved `.npz` vectors and replaces both CSVs and the HTML; it does not rerun neural models. Compact synthetic examples are available in `misc/neural_repr_examples/`. The audio runner passes `AudioDataset.get_eval_dataloader()` to both acoustic and neural evaluation to retain every item in fixed-size batches; duplicated fill items are excluded from recording. Epoch-loss evaluation and one-batch attention inspection retain their existing loader behavior. The trainer manages model loading, extraction stages, the analysis call, recording, report writing and console messages; `audio_interpretability.py` returns extracted vectors and analysis results, `AudioRecorder` handles archives and dedicated `neural_regression_store`/`neural_rsa_store` column stores, and `utils.py` writes the CSVs and plots. Acoustic comparison columns are `euclidean_distance` and `cosine_similarity`. Existing archives retain their numerical format and can be reused after moving them into the renamed `<report-stem>_data` directory. Rebuild without model inference using `utils.rebuild_neural_repr_report(recorder, report_file)` with an existing recorder. All `AudioRecorder` constructor arguments remain required.
- Euclidean RSA uses six representations: the five neural components plus generated postnet acoustics. Joint token RDMs put all V1 vectors first, then all V2 vectors in matched word order. References are underlying backness/height, input acoustics and gold target acoustics. Reference target and generated acoustic vectors use target vowel intervals, while input acoustics use source intervals. Gold reference data are shared across corresponding models within each condition/run.
  Nine RSA line figures show four within-position source/reference combinations (V1→V1, V1→V2, V2→V1, V2→V2), faithful and alternating cross-position comparisons, one six-panel within-phoneme figure, and across-phoneme V1/V2 comparisons. Each within-position figure uses four references from its reference vowel position. Cross-position figures each have underlying-backness and underlying-height panels. Faithful V2 has the same gold target-surface and underlying backness; alternating V2 differs. Cross-position comparisons use matching word subsets on both sides, including matching-word and same/different-phoneme pairs. The within-phoneme figure has V1, faithful V2 and alternating V2 rows, each compared with input/target acoustics.
  Per-vowel within-phoneme correlations are averaged equally across estimable vowels within each run, then across runs. All RSA line figures overlay initial models at 35% opacity and final models at full opacity with mean ±1 run SD; individual-vowel curves use an additional 20% opacity. Across-phoneme backness RSA pools only different-height pairs, while height RSA pools only different-backness pairs. The feature being compared can match or differ. Models and conditions remain separate. The RSA CSV identifies faithful/alternating subsets in `v2_status`; surface backness is used only to assign these subsets, never as an RSA reference.
  Neural-to-neural heatmaps compare all 6×6 representation pairs within T1, within T2 and across models for V1 and V2 only. Values retain two-decimal labels. No RDMs are displayed or cached as matrices. The `<report-stem>_data` folder stores the extracted vectors.
  Both vowels of an invalid/incomplete word are excluded consistently across matched stages/models/conditions; zero vectors remain included. Inclusion and estimable-vowel counts are reported. Existing caches lack gold target spectra and surface labels: rerun interpretability mode for each original trial/model/run using epoch −1 and final weights. Extraction records the additional gold references during the normal passes; rebuilding HTML alone cannot supply them.

Notes:

- `--runs 2` means `range(2)`, i.e. runs `0` and `1`
- `--runs 0:2` and `--runs 1:5:2` follow Python range-style semantics
- `--trial-num` defaults to a timestamp in `YYYYMMDDHHMM` format

## Configuration and Defaults

CLI options override settings in `src/hyper_params.py`. Edit that file directly for `directionality`, `conditions`, `audio_root`, split ratios, batch size, and model dimensions.

Current defaults in `src/hyper_params.py` include:

- `lang_name = "EnglishBH_shortened"`
- `property = ""`
- `data_proportion = 1.0`
- `directionality = ["l2r", "r2l"]`
- `conditions = ["harmony", "disharmony"]`
- `run_mode = "train and evaluate"`
- `pred_log = "vowel_only_error"`
- `device = "cuda"`

Use the configurations above to reproduce the dataset settings used in the papers.

## Data Expectations

### Generated annotation files

Each run writes generated annotation files under:

```text
dataset/{trial_num}_{lang_name}[_{property}]_generated_data/
```

Here and in the output path below, `[_{property}]` is included only when the property is nonempty; the brackets are not literal. Each direction and run produces:

- `*_harmony.csv`
- `*_disharmony.csv`
- `*_template_counts.xlsx`

Text and feature experiments read `ur_string` and `sr_string` from these generated CSVs.

### Feature experiments

All three backness harmony entries use the base language name `EnglishBH` to locate the feature spreadsheet:

```text
dataset/EnglishBH_features.xlsx
```

### Audio experiments

Audio experiments expect a local audio directory shaped like:

```text
{audio_root}/{lang_name}/
```

with `<ur_var>.wav` and `<sr_var>.wav` files referenced by the generated CSVs. Use `EnglishBH_shortened` for the current audio experiment; the other registry entries do not generate the variant columns required by the audio loader.

The audio embedding inspection path also expects TextGrid segmentations under:

```text
{audio_root}/{lang_name}_segmented/
```

## Outputs

Each experiment writes to:

```text
output/{trial_num}_{lang_name}[_{property}]_{modality_suffix}/
```

The suffix is `txt`, `fea`, `aud_t1`, or `aud_t2`. The same suffix identifies the modality in run filenames and accuracy/prediction CSV rows.

Typical outputs include:

- `run_config.txt`: resolved run arguments plus hyperparameters after CLI overrides
- `*_acc.csv`: epoch-level accuracy/loss logs
- `*_pred.csv`: prediction-level logs
- `*_model_files/`: saved checkpoints
- `*_acc_plots/`: training curves
- `*_att_plots/`: attention visualizations
- `*_embed_plots/`: phoneme embedding plots

Audio runs additionally produce:

- `*_acous_repr.csv`
- `*_acous_vowel_distance.csv`
- `*_predicted_acous_repr.png`
- `*_acous_repr.html`
- `*_acous_vowel_distance.html`

## Reproducibility

Each run is seeded with:

```text
base_seed + run_num
```

The runner seeds Python, NumPy, and PyTorch, including CUDA when available.
