# 視線特徴による「適正・過信・未理解」分類（統合版）

既存の `sync_tobii_multi.py` → `make_features.py` の流れはそのままに、
ラベル・行の特徴量・難易度ごとの標準化を追加し、評価用の `train_eval.py` をつなげたもの。

```
実験アプリ（results/）＋ Pro Lab の書き出し
   ↓ sync_tobii_multi.py（既存のまま）
results/P001/two_day/day1/sync/phase_windows.csv, synced_gaze_samples.csv
   ↓ make_features.py（改修版）
results/features/trial_features.csv ほか
   ↓ train_eval.py（新規）
results/model/ に交差検証の結果・図
```

## ファイル

| ファイル | 内容 |
|---|---|
| `make_features.py` | 既存の `make_features.py` を差し替える改修版。`sync_tobii_multi.py` と同じフォルダに置く |
| `train_eval.py` | 参加者単位の交差検証・ベースライン比較・並べ替え検定・図の出力 |
| `dummy/make_dummy_data.py` | 同期済みと同じ形式のダミーデータを `dummy/results/` に作る（動作確認用） |

必要なライブラリ: `make_features.py` は標準ライブラリのみ（元と同じ）。
`train_eval.py` は `pandas numpy scikit-learn matplotlib`。

## 使い方

```bash
# 本データ
python sync_tobii_multi.py        # 既存の手順どおり
python make_features.py
python train_eval.py
python train_eval.py --permutations 1000   # 卒論用（並べ替え検定。時間がかかる）

# ダミーデータで動作確認
cd dummy
python make_dummy_data.py --mode signal    # random にすると視線とラベルが無関係
cd ..
python make_features.py --session dummy/results/P001/two_day/day1 ...（全日分を指定）
python train_eval.py --features dummy/results/features/trial_features.csv --out dummy/results/model
```

ダミーデータは `--session` で全日分を指定する（PowerShell なら
`python make_features.py (Get-ChildItem dummy\results\P*\two_day\day* | % { "--session"; $_.FullName })`）。

## make_features.py の変更点

既存の同期の確認・品質チェック・画面ごとの特徴量は**そのまま**。追加・変更は次の3つ。

### 1. 状態ラベル（`state_label`）を平均基準に変更
- 問題前の自信度が **参加者×日ごとの平均より大きい** → 高い（平均ちょうどは低い側）
- 高い×正答 = `appropriate_understanding`、高い×誤答 = `overconfidence`、
  低い×誤答 = `non_understanding`、低い×正答 = `low_confidence_correct`（分析では除外）
- その日の自信度が全部同じ値なら `other`
- 閾値に使った平均は `confidence_threshold` 列に出る
- 元の固定閾値（4以上/2以下、3は other）のラベルは `state_label_fixed` として残した。
  `train_eval.py` の `LABEL_COLUMN` を変えれば、こちらでも比べられる

### 2. 読書画面に「行」の特徴量を追加
行の位置はログに無いので、注視点の y 座標から推定する。
1. 行の高さは60px固定なので、注視点の y には60pxごとに山ができる。
   **録画区間（＝キャリブレーション）ごと**に、その周期の位相から行の境界を求める
2. 各試行の最初の注視はほぼ1行目なので、その中央値で「どこが1行目か」を決める
3. 行数は `length ÷ 52`（全角52文字/行）で推定（刺激は全部6行か7行）

推定した1行目の上端は、実行時に録画区間ごとに表示され、`text_line_top_px` 列にも出る。
**本データで最初に実行したら、この値が録画区間の間で大きく（30px以上）飛んでいないか確認する。**

| 列 | 意味 |
|---|---|
| `text_time_per_char_ms` | 1文字あたりの読み時間 |
| `text_fixations_per_char` | 1文字あたりの本文上の注視回数 |
| `text_line_regressions_per_line` | 前の行に戻った回数（行数あたり） |
| `text_line_coverage` | 注視があった行の割合 |
| `text_reached_last_line` | 最後の行まで注視したか（0/1） |
| `text_reread_fixation_ratio` | すでに読んだ行への注視の割合 |
| `text_first_pass_ratio` | 最後の行に初めて着くまでの注視時間の割合 |
| `text_off_text_fixation_ratio` | 本文の外への注視の割合 |

### 3. 難易度ごとの標準化（`zc_`）を追加
- `z_` … 参加者×日ごと（元と同じ）
- `zc_` … 参加者×日×難易度ごと（新規）。難しい文章ほどゆっくり読む、などの
  難易度の影響を取り除き、同じ難易度の中での読み方の違いだけを見る
- 標準化する列（`Z_COLUMNS`）に、追加した特徴量と `text_fixation_sd_ms` を足した

## train_eval.py

- 対象: `text_quality_flag == ok` かつ3クラス（適正・過信・未理解）の試行
- 参加者単位の交差検証（Leave-One-Participant-Out）。同じ人の1日目と2日目は必ず同じ側に入る
- 比べるモデル: ベースライン（最多クラス／ランダム／**難易度・文章長のみ**）、ロジスティック回帰、ランダムフォレスト
- 視線のモデルが「難易度・文章長のみ」を上回って初めて「読み方から分類できた」と言える
- 設定（ファイル冒頭）: 使う特徴量 `FEATURES`、標準化の種類 `Z_PREFIX`（`zc_`/`z_`）、
  ラベルの列 `LABEL_COLUMN`、時間切れ試行の除外 `EXCLUDE_TIMEOUT`

## 動作確認の結果（ダミーデータ、15人×2日×120問）

| データ | 難易度・文章長のみ | ロジスティック回帰 | ランダムフォレスト |
|---|---|---|---|
| random（視線とラベルが無関係） | 0.504 | 0.316 | 0.353 |
| signal（読み方に差を仕込んだ） | 0.528 | 0.570 | 0.547 |

数値はバランス精度（チャンスレベル 0.333）。random では視線のモデルがチャンスレベル付近、
signal では仕込んだ差を検出できた。ダミーの精度そのものには研究上の意味はない。

## 注意

- `sync_tobii_multi.py` の中身は未確認。`make_features.py` は元と同じ関数・定数
  （`KEY, PHASES, csv_rows, finite, identity, writer`）しか使っていないので、そのまま動くはず。
  動作確認は、それらを推定して作った代用品で行った。
- `dummy/make_dummy_data.py` が作る `sync/` の2ファイルの列も、`make_features.py` が読む列から推定した。
  本物の `KEY` に他の列（例: `recording_segment` 以外）が含まれていると、ダミーでは動かない場合がある。
