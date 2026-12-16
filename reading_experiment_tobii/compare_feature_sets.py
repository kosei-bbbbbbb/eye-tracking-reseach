"""特徴量の組み合わせ（特徴量セット）をいくつか作り、1日目のデータだけで比べる（特徴量を決めるための分析）。

train_eval.py と同じフォルダに置く。ラベル（LABEL_COLUMN）・標準化（Z_PREFIX）・除外のルールは train_eval.py の設定を使う。
比べるセットは、下の FEATURE_SETS に書く。1日目のデータは「調整用」なので、セットはいくつ試してもよい。
ただし、ここでの成績は選ぶための数字で、最終的な精度ではない（たくさん試すほど、選んだセットの1日目の成績は
実際より高く見える）。最終的な精度は、調整に使っていない2日目と、後から加わった参加者のデータで1回だけ出す。

使い方:
    python compare_feature_sets.py                           # ロジスティック回帰で比べる（速い）
    python compare_feature_sets.py --model ランダムフォレスト
    python compare_feature_sets.py --all-days               # 1日目・2日目の両方を使う（全員のデータで調整する場合）

評価（どれも参加者単位の1人抜き交差検証、1日目のデータのみ）
  - 3クラス分類: マクロF1、バランス精度、クラスごとのF1
  - 過信 vs 適正: バランス精度、AUC（研究の中心の問い）
  - 未理解 vs 適正: バランス精度、AUC
出力（results/feature_sets）
  feature_sets_result.csv   今回の結果（セットごとの平均と、参加者間のSD）
  feature_sets_history.csv  これまでに試したすべての結果（実行日時つき。消さずに残す）
  feature_sets.png          セットごとの成績の比較
"""
import argparse
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut

import train_eval as T

# ===== まとまり：features_catalog.csv の category（A〜F）と同じ名前 =====
# カタログから足すときは、category 列の文字と同じリストに、name 列をコピーして入れる。
A = ["text_time_per_char_ms",                 # 時間・量
     "text_fixations_per_char", "text_fixations_per_sec"]
B = ["text_fixation_mean_ms", "text_fixation_sd_ms","text_fix_median_ms","text_fixation_max_ms","text_fix_skewness"]          # 注視時間の分布
C = ["text_sacc_amp_mean_px","text_forward_saccade_mean_px","text_sacc_amp_sd_px","text_sacc_vel_mean_pxps","text_sacc_peak_vel_mean_pxps","text_sacc_vel_max_pxps",
     "text_saccade_count","text_saccades_per_sec","text_vertical_move_mean_px"]                          # サッカード
D = ["text_within_line_regressions",           # 行内の読み戻しの回数
     "text_regression_rate",                   # 読み戻しの割合（行内＋前の行）
     "text_regression_dist_mean_px",           # 行内の読み戻しの距離の平均
     "text_rel_line_regressions",              # 前の行に戻った回数（相対）
     "text_rel_line_regression_rate",          # 前の行に戻った割合（相対）
     "text_rel_line_returns_per_line",         # 改行の回数（行数あたり、相対）
]         
E = []                                        # 文字単位（AOI）。行の推定を使うので今は空
F = ["text_pupil_mean_mm",           # 瞳孔径の平均
     "text_pupil_sd_mm",             # 瞳孔径の標準偏差
     "text_pupil_max_mm",            # 瞳孔径の最大値
     "text_pupil_change_mean_mm",    # 最初の1秒を基準にした変化量の平均
     "text_pupil_change_max_mm",     # 最初の1秒を基準にした変化量の最大値
     "text_blinks_per_min"]          # 1分あたりのまばたきの回数                                  # 瞳孔・まばたき

# A〜F の中から、よく使うものだけを取り出したもの
TIME = ["text_time_per_char_ms"]                                          # A の中の読む速さ
LINE = ["text_rel_line_regressions_per_line", "text_rel_line_returns_per_line"]  # D の中の行をまたぐ動き
# 田中（2025）の眼球運動指標 9個（AOI指標とウィンドウ特徴量は課題が違うので使わない）
TANAKA = ["text_sac_fix_ratio", "text_sacc_total_ms", "text_fixation_total_ms",
          "text_fix_x_sd_px", "text_sacc_vel_mean_pxps", "text_sacc_vel_sd_pxps",
          "text_sacc_vel_range_pxps", "text_fix_mode_ms", "text_pupil_sd_mm"]
ORIGINAL10 = ["text_time_per_char_ms", "text_fixations_per_char", "text_fixations_per_sec",
              "text_fixation_mean_ms", "text_fixation_sd_ms", "text_forward_saccade_mean_px",
              "text_regression_rate", "text_rel_line_regressions_per_line",
              "text_rel_line_returns_per_line", "text_pupil_mean_mm"]
# ===== 最初の10個を区分（A〜F）ごとに分けたもの =====
A0= ["text_time_per_char_ms",                  # 1文字あたりの読解時間
     "text_fixations_per_char",                # 1文字あたりの注視回数
     "text_fixations_per_sec"]                 # 1秒あたりの注視回数
B0= ["text_fixation_mean_ms",                  # 注視時間の平均
     "text_fixation_sd_ms"]                    # 注視時間の標準偏差
C0= ["text_forward_saccade_mean_px"]           # 行内で右へ進む距離の平均
D0= ["text_regression_rate",                   # 読み戻しの割合
     "text_rel_line_regressions_per_line",     # 前の行に戻った回数（行数あたり）
     "text_rel_line_returns_per_line"]         # 改行の回数（行数あたり）
E0= []                                         # 文字単位（最初の10個には入っていない）
F0= ["text_pupil_mean_mm"]                     # 瞳孔径の平均

ORIGINAL10 = A0 + B0 + C0 + D0 + E0 + F0             # 最初の10個（全部）

TIME_ONLY = ["text_time_per_char_ms"]                                   # 時間だけ（アイトラッカー不要）
GAZE_A = ["text_fixations_per_char", "text_fixations_per_sec",
          "text_fixation_time_ratio", "text_fixation_total_ms"]         # Aの中の視線の量だけ
NO_TIME = ["text_time_per_char_ms", "text_read_time_s"]   # 時間の特徴量（アイトラッカーなしで測れるもの）
RATE_ONLY = ["text_fixations_per_sec", "text_fixation_time_ratio", "text_fixation_mean_ms",
             "text_regression_rate", "text_rel_line_regression_rate",
             "text_sacc_amp_mean_px", "text_forward_saccade_mean_px"]
FEATURE_SETS = {
    #"全部（A〜Fの主なもの）": A + B + C + D + E + F,
    "瞳孔なし": A + B + C + D + E,
    "もと瞳孔なし":A0+B0+C0+D0+E0,
    "時間・量＋注視時間（A＋B）": A + B,
    "時間・量＋注視(A0+B0)":A0 +B0,
    "視線の動きのみ（C＋D）": C + D,
    "視線の動きのみ（C0＋D0）": C0 + D0,
    "読む速さ＋行をまたぐ動き": TIME + LINE,
    #"たなじん先輩":TANAKA,
    #"元の10":ORIGINAL10,
    "元読み戻し+読む速さ（A0+D0）": A0 + D0,
    "読み戻し+読む速さ(A+D)"  : A + D,
    #"時間のみ": TIME_ONLY,
    "A＋D（時間なし）": [f for f in A + D if f not in NO_TIME],
    "A0＋D0（時間なし）": [f for f in A0 + D0 if f not in NO_TIME],
    "時間に左右されない特徴量だけ": RATE_ONLY,
    
}
# 0/1 の特徴量（時間切れなど）をどのセットにも加える場合はここに書く（今は使わない方針）
EXTRA_RAW = []

# gaze_features.py の特徴量の一覧から、まとまり（A〜F）ごとのセットと「全部」のセットを自動で追加する。
# False にすると、上の FEATURE_SETS だけを比べる。
ADD_CATEGORY_SETS = False
AUTO_EXCLUDE = ["text_timeout"]   # 自動のセットに入れない特徴量（時間切れは使わない方針）


def category_sets():
    import gaze_features as G
    cat = [c for c in G.enabled_catalog() if c["name"] not in AUTO_EXCLUDE]
    sets = {}
    for k in G.ENABLED:
        names = [c["name"] for c in cat if c["cat"] == k]
        if names:
            sets[f"{k}. {G.CATEGORY_NAMES[k]}"] = names
    sets["すべての特徴量"] = [c["name"] for c in cat]
    no_line = [c["name"] for c in cat if not c["line"]]
    sets["行の推定を使わない特徴量すべて"] = no_line
    return sets


if ADD_CATEGORY_SETS:
    FEATURE_SETS = {**FEATURE_SETS, **category_sets()}
_cat = category_sets()
FEATURE_SETS["読む速さ＋行＋サッカード"] = TIME + LINE + _cat["C. サッカード"]
    
A_NOLOST = [f for f in _cat["A. 時間・量"] if f != "text_gaze_lost_ratio"]
FEATURE_SETS["A. 時間・量（検出できなかった割合を除く）"] = A_NOLOST
FEATURE_SETS["Aの視線の量だけ（時間なし）"] = GAZE_A
FEATURE_SETS["瞳孔なし（時間なし）"] = [f for f in FEATURE_SETS["瞳孔なし"]
                                     if f not in ("text_time_per_char_ms", "text_read_time_s")]
FEATURE_SETS["もと瞳孔なし（時間なし）"] = [f for f in FEATURE_SETS["もと瞳孔なし"]
                                     if f not in ("text_time_per_char_ms", "text_read_time_s")]
FEATURE_SETS["A(検出できなかったものを除く)時間なし"] = [f for f in FEATURE_SETS["A. 時間・量（検出できなかった割合を除く）"]
                                     if f not in ("text_time_per_char_ms", "text_read_time_s")]
FEATURE_SETS["時間・量＋注視(A0+B0)時間なし"] = [f for f in FEATURE_SETS["時間・量＋注視(A0+B0)"]
                                     if f not in ("text_time_per_char_ms", "text_read_time_s")]


def columns(df, feats):
    """特徴量の列名（Z_PREFIX の列があればそれ）を返す。ない列・半分以上が空の列は飛ばして注意を出す。"""
    cols, skipped = [], []
    for f in dict.fromkeys(feats):          # 同じ特徴量が2回書かれていても1回だけ使う
        z = f"{T.Z_PREFIX}{f}"
        name = z if z in df else f
        if name not in df or df[name].notna().mean() < 0.5:
            skipped.append(f.replace("text_", ""))
            continue
        cols.append(name)
    if skipped:
        print(f"    注意: 列がないか半分以上が空なので使わない特徴量: {', '.join(skipped)}")
    return cols + [f for f in EXTRA_RAW if f in df]


def lopo(model, X, y, groups, proba=False):
    pred = np.empty(len(y), dtype=object)
    score = np.full(len(y), np.nan)
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        if len(set(y[train])) < 2:
            continue
        m = clone(model).fit(X.iloc[train], y[train])
        pred[test] = m.predict(X.iloc[test])
        if proba:
            score[test] = m.predict_proba(X.iloc[test])[:, list(m.classes_).index(1)]
    return pred, score


def per_participant(y, pred, groups, fn):
    vals = [fn(y[groups == g], pred[groups == g]) for g in np.unique(groups)]
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan


def evaluate(df, cols, model, labels):
    out = {}
    X, y = df[cols], df["label"].to_numpy()
    groups = df["participant_id"].astype(str).to_numpy()
    pred, _ = lopo(model, X, y, groups)
    out["3クラス マクロF1"], out["3クラス マクロF1 SD"] = per_participant(
        y, pred, groups, lambda a, b: f1_score(a, b, labels=labels, average="macro", zero_division=0))
    out["3クラス バランス精度"], out["3クラス バランス精度 SD"] = per_participant(y, pred, groups, balanced_accuracy_score)
    for l, v in zip(labels, f1_score(y, pred, labels=labels, average=None, zero_division=0)):
        out[f"3クラス F1[{l}]"] = v
    for target in ("過信", "未理解"):
        sub = df[df["label"].isin([target, "適正"])].reset_index(drop=True)
        yb = (sub["label"] == target).astype(int).to_numpy()
        gb = sub["participant_id"].astype(str).to_numpy()
        pb, sb = lopo(model, sub[cols], yb, gb, proba=True)
        pb = np.where(pd.isna(pb), 0, pb).astype(int)
        ok = ~np.isnan(sb)
        out[f"{target} vs 適正 AUC"] = roc_auc_score(yb[ok], sb[ok]) if len(set(yb[ok])) == 2 else np.nan
        out[f"{target} vs 適正 バランス精度"], _ = per_participant(yb, pb, gb, balanced_accuracy_score)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=T.FEATURES_CSV)
    ap.add_argument("--out", type=Path, default=T.SCRIPT_DIR / "results" / "feature_sets")
    ap.add_argument("--model", default="ロジスティック回帰", choices=T.classifier_names(),
                    help="使うモデル（ロジスティック回帰・ランダムフォレスト・SVM・LightGBM）")
    ap.add_argument("--all-days", action="store_true", help="1日目だけでなく、2日目も含めた全データで比べる")
    ap.add_argument("--exclude-prior", action="store_true", help="文章の内容を前から知っていた試行を除外する")
    args = ap.parse_args()
    if args.exclude_prior:
        T.EXCLUDE_PRIOR_KNOWLEDGE = True
    T.setup_japanese_font()
    args.out.mkdir(parents=True, exist_ok=True)

    df, _ = T.load(args.features)
    if not args.all_days:
        df = df[df["session_day"].astype(int) == 1]
    df = df.reset_index(drop=True)
    days = "全日" if args.all_days else "1日目のみ"
    labels = [l for l in T.LABEL_NAMES.values() if l in set(df["label"])]
    model = T.models()[args.model]
    print(f"使う日: {days} / 知っていた試行: {'除外' if T.EXCLUDE_PRIOR_KNOWLEDGE else '含む'} / {len(df)}試行 / {df['participant_id'].nunique()}人 / "
          f"ラベル {T.LABEL_COLUMN} / 標準化 {T.Z_PREFIX} / モデル {args.model}")
    print(df["label"].value_counts().to_string(), "\n")

    rows = []
    for name, feats in FEATURE_SETS.items():
        print(f"  {name} を評価しています...")
        cols = columns(df, feats)
        if not cols:
            print("    使える特徴量がないので飛ばします")
            continue
        rows.append({"セット": name, "特徴量の数": len(cols), **evaluate(df, cols, model, labels),
                     "特徴量": ", ".join(c.replace(T.Z_PREFIX, "").replace("text_", "") for c in cols)})
    res = pd.DataFrame(rows)
    res.to_csv(args.out / "feature_sets_result.csv", index=False, encoding="utf-8-sig")

    meta = {"実行日時": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "モデル": args.model,
            "使った日": days, "知っていた試行": "除外" if T.EXCLUDE_PRIOR_KNOWLEDGE else "含む", "ラベル": T.LABEL_COLUMN, "標準化": T.Z_PREFIX, "参加者数": df["participant_id"].nunique(),
            "試行数": len(df)}
    hist_path = args.out / "feature_sets_history.csv"
    old = [pd.read_csv(hist_path, encoding="utf-8-sig")] if hist_path.exists() else []
    hist = pd.concat(old + [res.assign(**meta)], ignore_index=True)
    hist.to_csv(hist_path, index=False, encoding="utf-8-sig")

    show = ["3クラス マクロF1", "3クラス バランス精度", "過信 vs 適正 AUC", "未理解 vs 適正 AUC"]
    print(f"\n=== 特徴量セットの比較（{days}、参加者単位の1人抜き。AUC のチャンスレベルは0.5） ===")
    print(res.set_index("セット")[["特徴量の数"] + show + ["3クラス マクロF1 SD"]].round(3).to_string())
    print(f"\nこれまでに試した回数: {hist['実行日時'].nunique()}回 / のべ {len(hist)} セット（{hist_path.name}）")
    plot(res, show, args.out, args.model, days)
    print(f"表と図を保存しました: {args.out.resolve()}")


def plot(res, show, out, model_name, days):
    fig, axes = plt.subplots(1, len(show), figsize=(4 * len(show), 0.5 * len(res) + 1.6), sharey=True)
    chance = {"3クラス マクロF1": None, "3クラス バランス精度": 1 / 3,
              "過信 vs 適正 AUC": 0.5, "未理解 vs 適正 AUC": 0.5}
    for ax, m in zip(axes, show):
        ax.barh(res["セット"], res[m], color="#4C72B0")
        if m + " SD" in res:
            ax.errorbar(res[m], range(len(res)), xerr=res[m + " SD"], fmt="none", ecolor="gray", lw=1)
        if chance[m]:
            ax.axvline(chance[m], color="gray", ls="--", lw=1)
        for i, v in enumerate(res[m]):
            ax.text(v, i, f" {v:.2f}", va="center", fontsize=8)
        ax.set_title(m, fontsize=10)
        ax.set_xlim(0, 1)
        ax.invert_yaxis()
    fig.suptitle(f"特徴量セットの比較（{days}、{model_name}。点線 = チャンスレベル、横線 = 参加者間のSD）", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "feature_sets.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()