"""Wine データ（scikit-learn に入っている3クラスの練習用データ）を、trial_features.csv と同じ形に変換する。

train_eval.py そのもの（成績の表・混同行列・重要度・並べ替え検定）が正しく動くかを、
答えが分かっているデータで確かめるためのもの。train_eval.py と同じフォルダに置く。

使い方:
    python make_wine_features.py
    python train_eval.py --features results/wine/trial_features.csv --out results/wine/model --min-ok-trials 0

期待される結果: ロジスティック回帰・ランダムフォレスト・SVM・LightGBM はほぼ100%、
ベースライン（「難易度・文章長のみ」を含む）は約0.33（チャンスレベル）。

しくみ
  - Wine の3つのクラスを、適正・過信・未理解のラベルに割り当てる（中身は Wine のワインの種類）
  - Wine の13個の特徴量のうち、train_eval.py の FEATURES の数だけを、FEATURES と同じ列名にして入れる
  - 試行を仮の参加者（N_PARTICIPANTS 人）と日（1日目・2日目）にランダムに割り振る
  - 難易度（condition）と文章の長さ（length）は、ラベルと無関係にランダムに付ける
    → 「難易度・文章長のみ」のベースラインはチャンスレベルになるはず
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine

import train_eval as T

N_PARTICIPANTS = 8
OUT = T.SCRIPT_DIR / "results" / "wine" / "trial_features.csv"
CLASS_TO_LABEL = {0: "appropriate_understanding", 1: "overconfidence", 2: "non_understanding"}


def main():
    rng = np.random.default_rng(0)
    wine = load_wine()
    X = pd.DataFrame(wine.data, columns=wine.feature_names)
    X = (X - X.mean()) / X.std()  # 標準化（本物の zc_ 列と同じく平均0・SD1 にそろえる）
    feats = list(T.FEATURES)
    if len(feats) > X.shape[1]:
        raise SystemExit(f"FEATURES が {len(feats)} 個あり、Wine の特徴量（{X.shape[1]} 個）より多いです。")
    n = len(X)
    df = pd.DataFrame({
        "participant_id": [f"W{p:02d}" for p in rng.integers(1, N_PARTICIPANTS + 1, size=n)],
        "session_day": rng.integers(1, 3, size=n),
        "trial_id": [f"wine_{i:03d}" for i in range(n)],
        "presentation_order": np.arange(1, n + 1),
        "condition": rng.choice(["easy", "medium", "hard"], size=n),
        "length": rng.integers(280, 321, size=n),
        "text_quality_flag": "ok",
        "text_timeout": 0,
        "state_label": [CLASS_TO_LABEL[c] for c in wine.target],
    })
    for f, src in zip(feats, X.columns):
        name = f"{T.Z_PREFIX}{f}"
        df[name] = X[src].to_numpy()
        df[f] = X[src].to_numpy()
    if T.LABEL_COLUMN != "state_label":
        df[T.LABEL_COLUMN] = df["state_label"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    used = ", ".join(f"{src} → {f}" for f, src in zip(feats, X.columns))
    print(f"Wine を変換しました: {n}件 / 仮の参加者 {N_PARTICIPANTS}人 / 特徴量 {len(feats)}個")
    print(f"ラベル: " + ", ".join(f"{T.LABEL_NAMES[CLASS_TO_LABEL[c]]} {int((wine.target == c).sum())}件" for c in range(3)))
    print(f"特徴量の対応: {used}")
    print(f"保存しました: {OUT}")
    print(f"\n次に実行: python train_eval.py --features {OUT.relative_to(T.SCRIPT_DIR)} "
          f"--out results/wine/model --min-ok-trials 0")


if __name__ == "__main__":
    main()
