"""分類のしくみ（モデルと1人抜き交差検証）が正しく動くかを、答えが分かっている練習用データで確かめる。

視線とは関係なく、train_eval.py と同じモデル・同じ評価方法（参加者単位の1人抜き）を使う。
練習用データには参加者がいないので、試行を仮の参加者にランダムに割り振る。
train_eval.py と同じフォルダに置く。

使い方:
    python sanity_check_models.py

確かめるデータ
  1. Wine（scikit-learn に入っている3クラスのデータ）            → ほぼ100%当たるはず
  2. 人工データ（3クラスがはっきり分かれている）                → ほぼ100%当たるはず
  3. 人工データ（3クラスがはっきり分かれている、件数を偏らせた）→ 偏りがあっても高く当たるはず
  4. 人工データ（ラベルと特徴量が無関係）                        → チャンスレベル（約33%）になるはず
1〜3 で低い、または 4 で高い結果になったら、モデルか評価のプログラムに問題がある。
"""
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine, make_classification
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.base import clone

import train_eval as T

N_GROUPS = 10  # 仮の参加者の数


def datasets(rng):
    wine = load_wine()
    yield "Wine（3クラス）", pd.DataFrame(wine.data, columns=wine.feature_names), wine.target, "ほぼ100%"
    X, y = make_classification(n_samples=1200, n_features=10, n_informative=6, n_redundant=2,
                               n_classes=3, n_clusters_per_class=1, class_sep=3.0, random_state=0)
    yield "人工データ（はっきり分かれる）", pd.DataFrame(X), y, "ほぼ100%"
    X, y = make_classification(n_samples=1200, n_features=10, n_informative=6, n_redundant=2,
                               n_classes=3, n_clusters_per_class=1, class_sep=3.0,
                               weights=[0.70, 0.12, 0.18], random_state=1)  # 適正・過信・未理解に近い割合
    yield "人工データ（分かれる・件数に偏り）", pd.DataFrame(X), y, "高い"
    X = rng.normal(size=(1200, 10))
    y = rng.choice(3, size=1200, p=[0.70, 0.12, 0.18])
    yield "人工データ（ラベルと無関係）", pd.DataFrame(X), y, "約0.33（チャンス）"


def main():
    rng = np.random.default_rng(0)
    models = {k: v for k, v in T.models().items() if not k.startswith("ベースライン（難易度")}
    print(f"仮の参加者 {N_GROUPS}人に試行をランダムに割り振り、参加者単位の1人抜きで評価します。\n")
    for name, X, y, expect in datasets(rng):
        groups = rng.integers(0, N_GROUPS, size=len(y))
        print(f"=== {name}（{len(y)}件、クラスの件数 {np.bincount(y).tolist()}、期待される結果: {expect}） ===")
        for mname, model in models.items():
            pred = np.empty(len(y), dtype=int)
            for train, test in LeaveOneGroupOut().split(X, y, groups):
                pred[test] = clone(model).fit(X.iloc[train], y[train]).predict(X.iloc[test])
            print(f"  {mname:<16} 正解率 {np.mean(pred == y):.3f}   バランス精度 {balanced_accuracy_score(y, pred):.3f}"
                  f"   マクロF1 {f1_score(y, pred, average='macro'):.3f}")
        print()


if __name__ == "__main__":
    main()
