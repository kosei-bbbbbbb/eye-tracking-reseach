# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 概要

日本語文章の読解実験（Tkinter アプリ + Tobii Pro Lab、60 Hz）で記録した視線から、読解中の状態を「適正理解・過信・未理解」の3クラスに分類する研究（卒論）。コード・コメント・出力はすべて日本語。

**現在の作業対象は `reading_experiment_tobii/`**。ルート直下の `*.py`、`experiments/`、`trush/`、`新しいフォルダー/` は古い版や試作なので、指示がなければ触らない。`corpus/`（livedoor ニュースコーパス、2万件以上）は検索・Glob の対象から外す。

## 実行環境

- Windows・PowerShell。Python はリポジトリ直下の `.venv`（Python 3.14）: `.venv\Scripts\python.exe`
- `git` は PATH に入っていない
- `requirements.txt` は不完全（scikit-learn が入っていない）。解析には `pandas numpy scikit-learn matplotlib` が必要
- `sync_tobii_multi.py`・`make_features.py`・`gaze_features.py` は**標準ライブラリだけで動くようにしてある**。この3つに pandas などを持ち込まない
- テスト・リンターはない。動作確認はダミーデータや答えが分かっているデータで行う（後述）

各スクリプトは `reading_experiment_tobii/` で実行する前提。パスは `Path(__file__).resolve().parent` 基準で、引数なしで実行するとそれぞれの既定のフォルダ（`results/...`）を使う。

## パイプライン（`reading_experiment_tobii/`）

```
reading_experiment.py（実験アプリ。QPC 時刻をイベントログに記録）
  → results/<PID>/two_day/day<N>/  行動ログ・イベント・selected_stimuli と Pro Lab の書き出し
sync_tobii_multi.py --session results/P001/two_day/day1   （日ごとに実行）
  → <日フォルダ>/sync/phase_windows.csv, synced_gaze_samples.csv, aligned_events.csv, sync_report.csv
check_gaze_quality.py results/P001/two_day/day1         （品質の確認。sync/quality/ に出力）
make_features.py        （引数なしで results 以下の同期済みの日をすべて集める）
  → results/features/trial_features.csv, phase_summary.csv, label_summary.csv, features_catalog.csv
train_eval.py           → results/model/
```

`trial_features.csv` を読む解析スクリプト（`train_eval.py` の設定を `import train_eval as T` で共有する）:
- `compare_feature_sets.py` — 特徴量セットの比較（既定は1日目だけなので `--all-days` を付ける。`feature_sets_history.csv` は追記していくもので消さない）
- `analyze_by_class.py` — 過信・未理解それぞれに効く特徴量
- `compare_labels.py` — ラベル定義ごとの件数比較
- `within_cv.py` — 個人内10分割 CV（`--blocked` で時間順ブロック）
- `personal_adaptation.py` — 個人間 / 個人内 / 適応の比較

よく使うコマンド:
```powershell
python train_eval.py --list-sets
python train_eval.py --feature-set "D. 読み戻し・行の動き"
python train_eval.py --permutations 1000          # 並べ替え検定（時間がかかる）
python compare_feature_sets.py --all-days --model ランダムフォレスト
python analyze_by_class.py --all-days
```

## 重要な設計・約束ごと

- **特徴量の計算は `gaze_features.py` に集約**。まとまり A〜F の ON/OFF は `ENABLED`、しきい値は「設定」の欄、一覧と説明は `CATALOG`。新しい特徴量は計算関数と `CATALOG` に1行ずつ足せば、`z_`/`zc_` の標準化と `compare_feature_sets.py` のセットに自動で入る。詳しくは `FEATURES_GUIDE.md`
- `make_features.py` は `sync_tobii_multi.py` から `KEY, PHASES, csv_rows, finite, identity, writer` を import している。これらを変えるときは両方を確認する
- 標準化: `z_` は参加者×日ごと、`zc_` は参加者×日×難易度ごと。`train_eval.py` の `FEATURES` には `text_` の列名を書けば `Z_PREFIX` が自動で付く
- ラベル: 正誤 × 問題前自信度。`state_label`（平均基準）、`state_label_fixed`、`state_label_fixed13`、`state_label_hybrid`（現在の `LABEL_COLUMN`）。`low_confidence_correct` と `other` は分類から外す
- **データ漏れを防ぐ**: 入力に使うのは読書画面の視線特徴量（`text_`）だけ。正誤・問題前自信度・回答後アンケートは入れない。交差検証は参加者単位（Leave-One-Participant-Out）で、同じ人の1日目と2日目は同じ側に入れる
- **特徴量を選ぶ段階では1日目と2日目の両方を使う**。`compare_feature_sets.py` と `analyze_by_class.py` は既定で1日目だけを使うので、`--all-days` を付けて実行する（スクリプト内のコメントには「1日目だけ」とあるが、方針は変わった）
- 除外のルール: `text_quality_flag == ok`（有効率 0.8 以上）の読書画面だけを使い、品質 OK が `MIN_OK_TRIALS_PER_DAY`（60）未満の参加者×日はまるごと外す。ルールは結果を見る前に決め、全員に同じように当てはめる
- 「行」を推定する特徴量（D の一部と E）は注視点の y 座標から推定しており、縦方向の精度が低い参加者（例: P005）では信用できない。`text_line_estimate_ok` と `text_line_top_px` を確認する。現在の `FEATURES` は行番号を使わない「相対的な動き」の版を使っている
- 画面レイアウトは実験アプリと特徴量計算で一致させている（文字 32px、行の間隔 60px、本文幅 1720px、全角52文字/行）。片方を変えるならもう片方も変える
- 読解時間の上限は45秒（`TEXT_<n>_TIMEOUT` イベント）

## 動作確認のしかた

- `make_wine_features.py` → `train_eval.py --features results/wine/trial_features.csv --out results/wine/model --min-ok-trials 0`: モデルはほぼ100%、ベースラインは約0.33になるはず
- `sanity_check_models.py`: モデルと1人抜き CV の確認
- `make_dummy_from_real.py`: 実データのラベルをシャッフルした random / signal 版を作る（random はチャンスレベル付近になるはず）
- `dummy/make_dummy_data.py --mode signal|random`: 同期済みと同じ形式のデータを一から作る

## データ

- `results/`（参加者データ・解析結果）は `.gitignore` で除外。参加者データを書き換えない（`check_gaze_quality.py` などは読むだけ）
- `reading_experiment_tobii/README.md` は古い名前（`sync_tobii.py`、`analyze_gaze.py`）で書かれている。今の名前は `sync_tobii_multi.py`、`make_features.py`。Pro Lab の書き出し列・同期の手順（QPC / `--anchor` による手動同期）の説明は今も正しい。今のパイプラインの説明は `gaze_merged/README.md` にある
- 刺激: `stimulis/stimuli_with_quiz_240_v6.csv`（難易度 easy / medium / hard）
