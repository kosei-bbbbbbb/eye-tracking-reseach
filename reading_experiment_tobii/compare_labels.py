"""ラベルの定義ごとに、参加者×日ごとの件数を比べる表を作る（ラベルの定義を決めるための資料）。

比べる定義（どれも make_features.py が trial_features.csv に出力している列）
  平均基準        state_label         自信度がその日の平均より大きければ高い
  固定（3除外）   state_label_fixed   4・5 が高い、1・2 が低い、3 は除外
  固定（3は低い） state_label_fixed13 4・5 が高い、1〜3 が低い
  3だけ平均基準   state_label_hybrid  1・2 は低い、4・5 は高い、3 だけその日の平均で決める

視線の品質OKの試行だけを数え、train_eval.py と同じ除外のルール（品質OKが60試行未満の日は除外）を当てはめる。
分類の結果は見ないで、件数だけで比べるためのもの。train_eval.py と同じフォルダに置く。

使い方:
    python compare_labels.py
出力: results/label_comparison/label_comparison.csv（参加者×日ごと）、label_comparison_total.csv（合計）、
      label_comparison.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import train_eval as T

DEFINITIONS = {
    "平均基準": "state_label",
    "固定（3除外）": "state_label_fixed",
    "固定（3は低い）": "state_label_fixed13",
    "3だけ平均基準": "state_label_hybrid",
}
NAMES = {"appropriate_understanding": "適正", "overconfidence": "過信", "non_understanding": "未理解",
         "low_confidence_correct": "除外（自信低・正答）", "other": "除外（3）"}
COLS = ["適正", "過信", "未理解", "除外（自信低・正答）", "除外（3）"]
COLORS = {"適正": "#4C72B0", "過信": "#DD8452", "未理解": "#55A868",
          "除外（自信低・正答）": "#CCCCCC", "除外（3）": "#EEEEEE"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=T.FEATURES_CSV)
    ap.add_argument("--out", type=Path, default=T.SCRIPT_DIR / "results" / "label_comparison")
    args = ap.parse_args()
    T.setup_japanese_font()
    args.out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.features, encoding="utf-8-sig", low_memory=False)
    missing = [c for c in DEFINITIONS.values() if c not in df]
    if missing:
        raise SystemExit(f"{missing} の列がありません。新しい make_features.py で作り直してください。")
    df = T.exclude_sessions(df)
    df = df[df["text_quality_flag"] == "ok"].copy()
    df["参加者×日"] = df["participant_id"].astype(str) + "_day" + df["session_day"].astype(str)

    tables = []
    for name, col in DEFINITIONS.items():
        t = pd.crosstab(df["参加者×日"], df[col].map(NAMES)).reindex(columns=COLS, fill_value=0)
        t["分析に使う3クラス"] = t[["適正", "過信", "未理解"]].sum(axis=1)
        t.columns = pd.MultiIndex.from_product([[name], t.columns])
        tables.append(t)
    table = pd.concat(tables, axis=1)
    table.to_csv(args.out / "label_comparison.csv", encoding="utf-8-sig")
    total = table.sum().unstack(0)[list(DEFINITIONS)].T
    total.to_csv(args.out / "label_comparison_total.csv", encoding="utf-8-sig")

    print(f"=== 合計（視線の品質OKの {len(df)} 試行） ===")
    print(total[["適正", "過信", "未理解", "分析に使う3クラス", "除外（自信低・正答）", "除外（3）"]].to_string())
    print("\n=== 参加者×日ごとの「過信 / 未理解 / 分析に使う3クラス」 ===")
    small = pd.DataFrame({name: table[name]["過信"].astype(str) + " / " + table[name]["未理解"].astype(str)
                          + " / " + table[name]["分析に使う3クラス"].astype(str) for name in DEFINITIONS})
    print(small.to_string())
    mean_conf = df.groupby("参加者×日")["pre_question_confidence"].mean().round(2)
    print("\n参考: 参加者×日ごとの問題前自信度の平均:", mean_conf.to_dict())
    plot(table, args.out)
    print(f"\n表と図を保存しました: {args.out.resolve()}")


def plot(table, out):
    names = list(DEFINITIONS)
    units = table.index.tolist()
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 0.45 * len(units) + 1.8), sharey=True)
    for ax, name in zip(axes, names):
        left = np.zeros(len(units))
        for c in COLS:
            v = table[name][c].to_numpy()
            ax.barh(units, v, left=left, color=COLORS[c], label=c, edgecolor="white", lw=0.5)
            for i, (l, x) in enumerate(zip(left, v)):
                if c in ("過信", "未理解") and x > 0:
                    ax.text(l + x / 2, i, str(x), ha="center", va="center", fontsize=7)
            left += v
        ax.set_title(name, fontsize=10)
        ax.invert_yaxis()
        ax.set_xlabel("試行数")
    axes[0].legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.08), ncol=5)
    fig.suptitle("ラベルの定義ごとの件数（視線の品質OKの試行。数字は過信・未理解の件数）", fontsize=11, y=1.0)
    fig.tight_layout()
    fig.savefig(out / "label_comparison.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
