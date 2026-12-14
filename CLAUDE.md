# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A thesis research project: participants read Japanese texts while a Tobii eye tracker (60 Hz, Tobii Pro Lab) records gaze, answer a 4-choice comprehension question, and rate their confidence *before* answering. The goal is to classify each trial's comprehension state from **reading-screen gaze only** into 3 classes: 適正 (`appropriate_understanding`), 過信 (`overconfidence`), 未理解 (`non_understanding`). `low_confidence_correct` / `other` are excluded from analysis.

All code, comments, docstrings, CLI help, and docs are in Japanese; keep that convention. Scripts are standalone (no package, no test suite, no linter). Run on Windows with `python` (or `py`). There is no git CLI on PATH in this environment.

## Layout

- `reading_experiment_tobii/` — **the active pipeline** (experiment app + sync + features + models). Nearly all current work happens here.
- `corpus/livedoor/` — stimulus generation from the livedoor news corpus: readability scoring (`jreadability`), Gemini-generated quizzes (`livedoor_quiz.py`), AI quiz review (`quiz_auto_reviewer.py`), per-participant split question sets `questions_240_final_utf8_split/P0xx_day{1,2}.csv`.
- `stimulis/` — final stimulus CSVs (`stimuli_with_quiz_240_v6_split/P0xx_day{1,2}.csv`, `practice_stimuli.csv`).
- `experiments/` and root-level scripts (`reading_experiment_FINAL.py`, `Tkinter.py`, `quiz*.py`, `make_sentence*.py`, `test.py`) — **older iterations** (single-session 4-phase sync/analysis, early Gemini sentence generation). Don't modify unless asked.
- `trush/` — discarded files.
- Gemini scripts read `GEMINI_API_KEY` from `.env` via `python-dotenv`.

Stale docs: `reading_experiment_tobii/README.md` references `reading_experiment_two_days.py`, `sync_tobii.py`, `analyze_gaze.py`, which no longer exist — the current equivalents are `reading_experiment.py`, `sync_tobii_multi.py`, `make_features.py`. `gaze_merged/README.md` describes the current `reading_experiment_tobii/` pipeline; `FEATURES_GUIDE.md` lists all gaze features.

## Pipeline (`reading_experiment_tobii/`)

Run commands from inside `reading_experiment_tobii/`; scripts resolve paths relative to their own directory and import each other (`import train_eval as T`). Data lives in `results/` (gitignored).

1. **`reading_experiment.py`** — Tkinter experiment app. 2 days × 120 questions per participant, 45 s reading limit, short breaks (recording continues) and a long break (new Tobii recording → `RESUME_SYNC`). Logs Windows QPC time (µs) on every event for syncing. Writes to `results/<PID>/two_day/day{1,2}/` (`<PID>_day1.csv`, `<PID>_day1_events.csv`, `<PID>_day1_selected_stimuli.csv`). Phases per trial: `text` → `preconfidence` → `question` → `questionnaire`. Layout constants (32px font, 60px line pitch, 1720px width, 52 full-width chars/line) are duplicated in `gaze_features.py` / `measure_text_layout.py` — keep them in sync if changed.
2. **`sync_tobii_multi.py`** — aligns the Pro Lab export (multiple recordings = segments) with the event log via QPC ↔ `Computer timestamp`; `--anchor` for manual sync, `--exclude RecordingN` to drop recordings. Outputs `<day>/sync/{synced_gaze_samples,phase_windows,aligned_events,sync_report}.csv`. Defines `KEY`, `PHASES`, `csv_rows`, etc., which `make_features.py` imports.
   ```powershell
   python sync_tobii_multi.py --session "results/P001/two_day/day1" --combined "results/P001/two_day/day1/Data export.xlsx"
   python check_gaze_quality.py results/P001/two_day/day1   # QC → <day>/sync/quality/
   ```
3. **`make_features.py`** (no args → processes every synced day under `results/`; or `--session ...`) → `results/features/{trial_features,phase_summary,label_summary,features_catalog}.csv`. Feature computation itself lives in **`gaze_features.py`** (stdlib only): groups A–F toggled by `ENABLED`, thresholds in its settings block, descriptions in `CATALOG`. To add a feature: add it to the computing function + one `CATALOG` line; `z_` (per participant×day) and `zc_` (per participant×day×difficulty) standardized columns are generated automatically. Line-based features (D, E) estimate line index from fixation y; check `text_line_estimate_ok`.
   - Labels: `state_label` (confidence vs. participant×day mean), `state_label_fixed` (4–5 high / 1–2 low / 3 excluded), `state_label_fixed13`, `state_label_hybrid`. Compare counts with `compare_labels.py`.
4. **`train_eval.py`** — Leave-One-Participant-Out CV (both days of a person stay in the same fold). Config at top of file: `LABEL_COLUMN` (currently `state_label_hybrid`), `Z_PREFIX` (`zc_`), `FEATURES` (raw `text_` names; prefix added automatically), `EXCLUDE_TIMEOUT`, `MIN_OK_TRIALS_PER_DAY = 60`, `EXCLUDE_SESSIONS`. Uses only `text_quality_flag == ok` trials. Baselines include a "difficulty + text length only" model — gaze models must beat that to claim anything. LightGBM is optional (skipped if not installed). Model names are Japanese strings (e.g. `--model ランダムフォレスト`, `--perm-model ロジスティック回帰`).
   ```powershell
   python train_eval.py
   python train_eval.py --list-sets ; python train_eval.py --feature-set "D. 読み戻し・行の動き"
   python train_eval.py --permutations 1000   # slow
   ```
   Other analyses reuse `train_eval.py`'s settings: `compare_feature_sets.py`, `analyze_by_class.py`, `within_cv.py` (within-person CV), `personal_adaptation.py` (cross/within/adapted).

**Methodological rule:** feature/label selection is done on **day 1 only** (`compare_feature_sets.py`, `analyze_by_class.py` without `--all-days`); day 2 and later participants are held out for the final evaluation. Never feed correctness, pre-confidence, or post-question questionnaire values into `FEATURES` — they define the label (leakage).

## Verifying changes without real data

- `python sanity_check_models.py` — models/CV on Wine + synthetic data (expect ~100% / ~33% chance).
- `python make_wine_features.py` then `python train_eval.py --features results/wine/trial_features.csv --out results/wine/model --min-ok-trials 0`.
- `python make_dummy_from_real.py` — label-shuffled (`dummy_random`) and injected-signal (`dummy_signal`) copies of real features for `train_eval.py --features ...`.
- `dummy/make_dummy_data.py --mode signal|random` — fake synced data for testing `make_features.py` end-to-end.

## Dependencies

`requirements.txt` (pandas, numpy, matplotlib, openpyxl, google-genai, python-dotenv, …) does **not** include `scikit-learn`, `jreadability`, or optional `lightgbm`, which the analysis/stimulus scripts need. `openpyxl` is required only for reading `.xlsx` Tobii exports.
