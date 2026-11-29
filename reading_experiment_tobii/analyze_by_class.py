"""過信・未理解それぞれに効いている特徴量を調べる（特徴量を決めるための分析）。

train_eval.py と同じ設定（FEATURES, Z_PREFIX, 除外のルール）を使う。train_eval.py と同じフォルダに置く。

使い方:
    python analyze_by_class.py              # 1日目だけで分析（特徴量を決める段階はこちら）
    python analyze_by_class.py --all-days   # 1日目と2日目の両方を使う（特徴量を決めた後の確認用）

注意: 特徴量を決める段階では、2日目のデータを見ないために --all-days を付けないこと。

出力（results/model_by_class/day1 または all_days）:
    boxplot_by_label.png       特徴量ごとに、適正・過信・未理解の値の分布（箱ひげ図）
    mean_by_label.png          ラベルごとの平均（z得点なので「参加者×日×難易度の平均から何SD離れているか」）
    label_means.csv            上の図の数値と、過信−適正・未理解−適正の差
    importance_per_class.png   3クラスのモデルで、過信のF1・未理解のF1それぞれに対する並べ替え重要度
    binary_summary.csv         2クラス分類（過信 vs 適正、未理解 vs 適正）の成績
    importance_binary.png      2クラス分類それぞれの並べ替え重要度
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score, f1_score, make_scorer, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut

import train_eval as T

COLORS = {"適正": "#4C72B0", "過信": "#DD8452", "未理解": "#55A868"}
PAIRS = [("過信", "適正"), ("未理解", "適正")]


def short(name):
    s = name.replace(T.Z_PREFIX, "").replace("text_", "")
    return s + "（割合）" if name in T.RAW_FEATURES else s


def load(all_days):
    df, cols = T.load(T.FEATURES_CSV_OVERRIDE or T.FEATURES_CSV)
    if not all_days:
        df = df[df["session_day"].astype(int) == 1].reset_index(drop=True)
        print(f"1日目だけを使います: {len(df)}試行 / {df['participant_id'].nunique()}人")
    return df, cols


# ---------------------------------------------------------------- 1. 分布の比較
def describe(df, cols, out):
    labels = [l for l in T.LABEL_NAMES.values() if l in set(df["label"])]
    means = df.groupby("label")[cols].mean().T[labels]
    for a, b in PAIRS:
        if a in means and b in means:
            means[f"{a}−{b}"] = means[a] - means[b]
    n = df["label"].value_counts()
    means.index = [short(c) for c in means.index]
    means.to_csv(out / "label_means.csv", encoding="utf-8-sig")

    ncol = 4
    nrow = int(np.ceil(len(cols) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.6 * nrow), squeeze=False)
    for ax, c in zip(axes.flat, cols):
        data = [df.loc[df["label"] == l, c].dropna() for l in labels]
        bp = ax.boxplot(data, widths=0.6, showfliers=False, patch_artist=True)
        for patch, l in zip(bp["boxes"], labels):
            patch.set_facecolor(COLORS[l])
            patch.set_alpha(0.6)
        ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=8)
        ax.set_title(short(c), fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
    for ax in axes.flat[len(cols):]:
        ax.axis("off")
    fig.suptitle("ラベルごとの特徴量の分布（" + "、".join(f"{l} {n.get(l, 0)}件" for l in labels) + "）", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "boxplot_by_label.png", dpi=110)
    plt.close(fig)

    # 0/1 の特徴量（時間切れ、最後の行まで読んだか）は z得点ではないので、平均の図からは外す（表には残す）
    m = means.loc[[short(c) for c in cols if c not in T.RAW_FEATURES], labels]
    y = np.arange(len(m))
    h = 0.8 / len(labels)
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(m) + 1.2))
    for i, l in enumerate(labels):
        ax.barh(y + (i - (len(labels) - 1) / 2) * h, m[l], height=h, color=COLORS[l], label=l)
    ax.set_yticks(y, m.index, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_xlabel("ラベルごとの平均（z得点）")
    ax.set_title("ラベルごとの特徴量の平均（0 = その人・その日・その難易度の平均）", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "mean_by_label.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- 2. クラスごとの重要度
def importance_per_class(df, cols, out):
    X, y = df[cols], df["label"].to_numpy()
    groups = df["participant_id"].astype(str).to_numpy()
    model = T.models()["ランダムフォレスト"]
    targets = [l for l in ("過信", "未理解") if l in set(y)]
    imps = {l: [] for l in targets}
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        m = clone(model).fit(X.iloc[train], y[train])
        for l in targets:
            if l not in set(y[test]):
                continue
            scorer = make_scorer(f1_score, labels=[l], average="macro", zero_division=0)
            r = permutation_importance(m, X.iloc[test], y[test], scoring=scorer, n_repeats=5,
                                       random_state=T.RANDOM_STATE, n_jobs=-1)
            imps[l].append(r.importances_mean)
    fig, axes = plt.subplots(1, len(targets), figsize=(6 * len(targets), 0.35 * len(cols) + 1.3), squeeze=False)
    for ax, l in zip(axes[0], targets):
        imp = np.mean(imps[l], axis=0)
        order = np.argsort(imp)
        ax.barh([short(cols[i]) for i in order], imp[order], color=COLORS[l])
        ax.axvline(0, color="gray", lw=0.8)
        ax.set_xlabel(f"並べ替え重要度（{l}のF1の低下量）")
        ax.set_title(f"3クラス分類で「{l}」を当てるのに役立つ特徴量", fontsize=10)
        ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(out / "importance_per_class.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- 3. 2クラス分類
def binary(df, cols, out):
    rows, imps = [], {}
    for target, ref in PAIRS:
        sub = df[df["label"].isin([target, ref])].reset_index(drop=True)
        if sub["label"].nunique() < 2 or sub["participant_id"].nunique() < 2:
            continue
        X, y = sub[cols], (sub["label"] == target).astype(int).to_numpy()
        groups = sub["participant_id"].astype(str).to_numpy()
        for name in ("ロジスティック回帰", "ランダムフォレスト"):
            model = T.models()[name]
            pred, prob = np.zeros(len(y), int), np.zeros(len(y))
            per_bacc, fold_imp = [], []
            for train, test in LeaveOneGroupOut().split(X, y, groups):
                if len(set(y[train])) < 2:
                    continue
                m = clone(model).fit(X.iloc[train], y[train])
                pred[test] = m.predict(X.iloc[test])
                prob[test] = m.predict_proba(X.iloc[test])[:, 1]
                if len(set(y[test])) == 2:
                    per_bacc.append(balanced_accuracy_score(y[test], pred[test]))
                    if name == "ランダムフォレスト":
                        r = permutation_importance(m, X.iloc[test], y[test], scoring="balanced_accuracy",
                                                   n_repeats=5, random_state=T.RANDOM_STATE, n_jobs=-1)
                        fold_imp.append(r.importances_mean)
            rows.append({"比較": f"{target} vs {ref}", "モデル": name,
                         f"{target}の件数": int(y.sum()), f"{ref}の件数": int(len(y) - y.sum()),
                         "バランス精度(参加者平均)": np.mean(per_bacc) if per_bacc else np.nan,
                         "バランス精度(参加者SD)": np.std(per_bacc, ddof=1) if len(per_bacc) > 1 else np.nan,
                         "AUC(全体)": roc_auc_score(y, prob),
                         f"F1[{target}]": f1_score(y, pred, zero_division=0)})
            if fold_imp:
                imps[(target, ref)] = np.mean(fold_imp, axis=0)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "binary_summary.csv", index=False, encoding="utf-8-sig")
    print("\n=== 2クラス分類（参加者単位の1人抜き。バランス精度・AUCのチャンスレベルは0.5） ===")
    for _, r in summary.iterrows():
        print(f"  {r['比較']:<10} {r['モデル']:<10} バランス精度 {r['バランス精度(参加者平均)']:.3f}"
              f" ± {r['バランス精度(参加者SD)']:.3f}   AUC {r['AUC(全体)']:.3f}")
    if imps:
        fig, axes = plt.subplots(1, len(imps), figsize=(6 * len(imps), 0.35 * len(cols) + 1.3), squeeze=False)
        for ax, ((target, ref), imp) in zip(axes[0], imps.items()):
            order = np.argsort(imp)
            ax.barh([short(cols[i]) for i in order], imp[order], color=COLORS[target])
            ax.axvline(0, color="gray", lw=0.8)
            ax.set_xlabel("並べ替え重要度（バランス精度の低下量）")
            ax.set_title(f"「{target} vs {ref}」を見分けるのに役立つ特徴量", fontsize=10)
            ax.tick_params(axis="y", labelsize=8)
        fig.tight_layout()
        fig.savefig(out / "importance_binary.png", dpi=110)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all-days", action="store_true", help="1日目と2日目の両方を使う")
    ap.add_argument("--features", default=None, help="trial_features.csv の場所")
    ap.add_argument("--out", default=None, help="出力先フォルダ")
    args = ap.parse_args()
    T.FEATURES_CSV_OVERRIDE = args.features
    T.setup_japanese_font()
    out = T.Path(args.out) if args.out else T.SCRIPT_DIR / "results" / "model_by_class" / ("all_days" if args.all_days else "day1")
    out.mkdir(parents=True, exist_ok=True)

    df, cols = load(args.all_days)
    if df["participant_id"].nunique() < 2:
        raise SystemExit("参加者単位の1人抜きには2人以上のデータが必要です。")
    print(df["label"].value_counts().to_string())
    describe(df, cols, out)
    print("\n3クラス分類のクラスごとの重要度を計算しています...")
    importance_per_class(df, cols, out)
    binary(df, cols, out)
    print(f"\n図と表を保存しました: {out.resolve()}")


T.FEATURES_CSV_OVERRIDE = None

if __name__ == "__main__":
    main()
