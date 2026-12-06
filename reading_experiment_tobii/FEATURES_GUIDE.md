# 特徴量の一覧と調整のしかた

## ファイルの役割

| ファイル | 何をするか |
|---|---|
| `gaze_features.py` | **特徴量の計算をすべてここにまとめた**。計算するまとまり（A〜F）の切り替え、しきい値、特徴量の一覧（CATALOG） |
| `make_features.py` | 同期済みのデータを読み、`gaze_features.py` で特徴量を計算して `trial_features.csv` に出す（同期・品質チェック・ラベルは今までどおり） |
| `train_eval.py` | `FEATURES` に書いた特徴量で分類する |
| `compare_feature_sets.py` | 特徴量のセットを比べる。A〜F のまとまりごとのセットと「すべて」のセットが自動で入る |

## 調整のしかた

1. **計算するまとまりを切り替える**：`gaze_features.py` の `ENABLED`（`"E": False` にすると E を計算しない）
2. **しきい値を変える**：`gaze_features.py` の「設定」の欄（例：長い注視の基準 `LONG_FIX_MS = 500`、AOI の大きさ `AOI_CHARS = 1`）
   → 変えたら `python make_features.py` をやり直す
3. **まとまりごとに比べる**：`python compare_feature_sets.py --all-days`（A〜F・すべて・行の推定を使わないもの、が自動で比べられる）
4. **気になるセットを詳しく見る**：`python train_eval.py --feature-set "D. 読み戻し・行の動き"`（セット名は `--list-sets` で表示）
5. **使う特徴量を決めたら**：`train_eval.py` の `FEATURES` に列名を書く（`text_` から始まる名前。`zc_` は自動で付く）
6. **新しい特徴量を足す**：`gaze_features.py` の計算の関数に1行足し、`CATALOG` に名前と説明を1行足す。標準化（z_・zc_）は自動で行われる

## 注意

- **行の推定を使う特徴量（下の表の「行」に○）**は、縦方向の精度が低い参加者・録画区間では信用できない。`make_features.py` の「！注意」と、`trial_features.csv` の `text_line_estimate_ok`（1 = 安定、0 = 不安定）を確認する
- **E（文字単位）**は、実験アプリが保存した `<参加者>_day<日>_selected_stimuli.csv`（本文）が日フォルダにあるときだけ計算される。本文から、実験アプリと同じレイアウト（32px・行間60px・幅1720px）で各文字の位置を計算している。半角文字の幅は近似（`HALF_WIDTH_PX = 18`）
- **AOI の大きさ**：60 Hz の機材では1文字（32px）だと位置の誤差で隣の文字に入りやすい。結果が不安定なら `AOI_CHARS = 2` か `3` にする
- **C のサッカードの速度**は、60 Hz では1回のサッカードに1〜3サンプルしかないので目安。単位は px/秒
- 回数の特徴量（注視回数、サッカードの回数、読み戻しの回数など）は、読む時間が長いほど多くなる。読む時間の影響を除きたいときは、割合や「1文字あたり」「1秒あたり」の特徴量を使う

## 特徴量の一覧

| まとまり | 列名 | 意味 | 行 |
|---|---|---|---|
| A. 時間・量 | `text_read_time_s` | 読解時間（文章画面の表示時間、秒） |  |
| A. 時間・量 | `text_time_per_char_ms` | 1文字あたりの読解時間（ms） |  |
| A. 時間・量 | `text_timeout` | 45秒の時間切れになったか（0/1） |  |
| A. 時間・量 | `text_fixation_count` | 注視回数（全体） |  |
| A. 時間・量 | `text_fixations_per_char` | 1文字あたりの注視回数（本文欄の左右の範囲の注視） |  |
| A. 時間・量 | `text_fixations_per_sec` | 1秒あたりの注視回数 |  |
| A. 時間・量 | `text_fixation_time_ratio` | 画面の表示時間のうち注視していた時間の割合 |  |
| A. 時間・量 | `text_gaze_lost_ratio` | 視線を検出できなかった割合（60Hzで期待されるサンプル数に対して） |  |
| B. 注視時間の分布 | `text_fixation_mean_ms` | 注視時間の平均（ms） |  |
| B. 注視時間の分布 | `text_fix_median_ms` | 注視時間の中央値（ms） |  |
| B. 注視時間の分布 | `text_fixation_sd_ms` | 注視時間の標準偏差（ms） |  |
| B. 注視時間の分布 | `text_fixation_max_ms` | 注視時間の最大値（ms） |  |
| B. 注視時間の分布 | `text_fix_long_ratio` | 長い注視（500ms以上）の割合 |  |
| B. 注視時間の分布 | `text_fix_short_ratio` | 短い注視（150ms未満）の割合 |  |
| B. 注視時間の分布 | `text_fix_skewness` | 注視時間の分布の歪度（正 = 長い注視が一部にある） |  |
| C. サッカード | `text_sacc_amp_mean_px` | 注視から次の注視への移動距離の平均（px） |  |
| C. サッカード | `text_sacc_amp_sd_px` | 注視から次の注視への移動距離の標準偏差（px） |  |
| C. サッカード | `text_forward_saccade_mean_px` | 行内で右へ進むときの移動距離の平均（px） |  |
| C. サッカード | `text_sacc_vel_mean_pxps` | サッカード中の視線の速度の平均（px/秒。60Hzなので目安） |  |
| C. サッカード | `text_sacc_peak_vel_mean_pxps` | サッカードごとの最大速度の平均（px/秒。60Hzなので目安） |  |
| C. サッカード | `text_sacc_vel_max_pxps` | サッカードの最大速度の最大値（px/秒。60Hzなので目安） |  |
| C. サッカード | `text_saccade_count` | サッカードの回数（Tobiiの判定） |  |
| C. サッカード | `text_saccades_per_sec` | 1秒あたりのサッカードの回数 |  |
| C. サッカード | `text_vertical_move_mean_px` | 注視から次の注視への縦方向の移動量の平均（px、絶対値） |  |
| D. 読み戻し・行の動き | `text_within_line_regressions` | 行内の読み戻しの回数 |  |
| D. 読み戻し・行の動き | `text_regression_rate` | 読み戻しの割合（行内＋前の行、注視の移動のうち） |  |
| D. 読み戻し・行の動き | `text_regression_dist_mean_px` | 行内の読み戻しの距離の平均（px） |  |
| D. 読み戻し・行の動き | `text_rel_line_regressions` | 前の行に戻った回数（相対的な動き） |  |
| D. 読み戻し・行の動き | `text_rel_line_regressions_per_line` | 前の行に戻った回数（行数あたり、相対的な動き） |  |
| D. 読み戻し・行の動き | `text_rel_line_regression_rate` | 前の行に戻った割合（注視の移動のうち、相対的な動き） |  |
| D. 読み戻し・行の動き | `text_rel_line_returns_per_line` | 改行の回数（行数あたり、相対的な動き） |  |
| D. 読み戻し・行の動き | `text_big_jumps` | 1.5行以上の大きな縦のジャンプの回数（相対的な動き） |  |
| D. 読み戻し・行の動き | `text_line_regressions_per_line` | 前の行に戻った回数（行数あたり、行番号で判定） | ○ |
| D. 読み戻し・行の動き | `text_line_coverage` | 注視した行の割合 | ○ |
| D. 読み戻し・行の動き | `text_reached_last_line` | 最後の行まで注視したか（0/1） | ○ |
| D. 読み戻し・行の動き | `text_reread_fixation_ratio` | すでに読んだ行への注視の割合（再読） | ○ |
| D. 読み戻し・行の動き | `text_first_pass_ratio` | 最後の行に初めて着くまでの注視時間の割合（最初の通し読み） | ○ |
| D. 読み戻し・行の動き | `text_off_text_fixation_ratio` | 本文の外への注視の割合 | ○ |
| E. 文字単位（AOI） | `text_aoi_first_fix_ms` | AOIごとの最初の注視の長さの平均（ms） | ○ |
| E. 文字単位（AOI） | `text_aoi_gaze_duration_ms` | 最初の通し読みでの合計注視時間（gaze duration）の平均（ms） | ○ |
| E. 文字単位（AOI） | `text_aoi_total_time_ms` | AOIごとの総注視時間の平均（ms） | ○ |
| E. 文字単位（AOI） | `text_aoi_skip_ratio` | 最初の通し読みで読み飛ばしたAOIの割合 | ○ |
| E. 文字単位（AOI） | `text_aoi_refix_ratio` | 2回以上注視されたAOIの割合（注視されたAOIのうち） | ○ |
| E. 文字単位（AOI） | `text_aoi_coverage` | 1回以上注視されたAOIの割合（全AOIのうち） | ○ |
| E. 文字単位（AOI） | `text_aoi_first_half_ratio` | 総注視時間のうち、文章の前半への割合 | ○ |
| E. 文字単位（AOI） | `text_aoi_last_sentence_rel` | 最後の文への注視時間の割合 ÷ 最後の文の文字数の割合（1 = 文字数どおり） | ○ |
| F. 瞳孔・まばたき | `text_pupil_mean_mm` | 瞳孔径の平均（mm） |  |
| F. 瞳孔・まばたき | `text_pupil_sd_mm` | 瞳孔径の標準偏差（mm） |  |
| F. 瞳孔・まばたき | `text_pupil_max_mm` | 瞳孔径の最大値（mm） |  |
| F. 瞳孔・まばたき | `text_pupil_change_mean_mm` | 最初の1.0秒を基準にした瞳孔径の変化量の平均（mm） |  |
| F. 瞳孔・まばたき | `text_pupil_change_max_mm` | 最初の1.0秒を基準にした瞳孔径の変化量の最大値（mm） |  |
| F. 瞳孔・まばたき | `text_pupil_peak_time_s` | 瞳孔径が最大になった時点（画面が出てからの秒） |  |
| F. 瞳孔・まばたき | `text_pupil_half_diff_mm` | 瞳孔径の平均の、後半 − 前半（mm） |  |
| F. 瞳孔・まばたき | `text_pupil_lr_diff_mm` | 左右の瞳孔径の差の平均（mm、絶対値） |  |
| F. 瞳孔・まばたき | `text_blink_count` | まばたきの回数（両目とも検出できない75〜500msの区間） |  |
| F. 瞳孔・まばたき | `text_blinks_per_min` | 1分あたりのまばたきの回数 |  |
