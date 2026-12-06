"""個人内10分割交差検証: 参加者ごとに、その人のデータだけで学習・評価する。

参加者ごとに試行を10グループに分け、9グループで学習 → 残り1グループで予測、を10回くり返す。
10回分の予測をまとめてその参加者の成績を出し、最後に参加者の平均 ± SD を求める。
1人抜き（個人間）が「初めて見る人に通用するか」を見るのに対し、こちらは
「その人のデータで学習すれば、その人の状態を見分けられるか」を見る。

train_eval.py と同じフォルダに置く。設定（FEATURES, Z_PREFIX, LABEL_COLUMN, 除外のルール）は
train_eval.py のものをそのまま使う。

使い方:
    python within_cv.py                      # 参加者ごとに、集まっている日をすべてまとめて使う
    python within_cv.py --day 1              # 1日目だけを使う
    python within_cv.py --blocked            # 出題順に連続した10ブロックに分ける（近い試行が学習とテストに分かれない、厳しい評価）
    python within_cv.py --repeats 10         # 分け方を変えて10回くり返し、平均する（結果が安定する）

注意:
  - 過信が少ない人は、テストのグループに過信が入らない回がある。クラスの割合をそろえて分ける（層化）が、
    それでも過信が MIN_CLASS_COUNT 件未満の参加者は、成績が不安定なので平均から外して表示する。
  - 試行をランダムに分けると、続けて解いた試行（疲れや慣れが似ている）が学習とテストに分かれるため、
    成績がやや高めに出ることがある。--blocked を付けた結果と比べると、その影響の大きさが分かる。

出力（初期値は results/within_cv）:
    within_cv_per_participant.csv   参加者ごと・モデルごとの成績
    within_cv_summary.csv           モデルごとの平均 ± SD（平均に入れた参加者のみ）
    within_cv.png                   参加者ごとの成績（バランス精度）
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import KFold, StratifiedKFold

import train_eval as T

N_SPLITS = 10
MIN_CLASS_COUNT = 5   # どれかのクラスがこの件数未満の参加者は、平均から外す（CSVには残す）


def models():
    m = T.models()
    return {
        "ベースライン（最多クラス）": m["ベースライン（最多クラス）"],
        "ベースライン（ランダム）": DummyClassifier(strategy="stratified", random_state=T.RANDOM_STATE),
        **{name: m[name] for name in T.classifier_names()},
    }


def splits(y, order, blocked, seed):
    """10分割の (学習, テスト) の組を返す。"""
    n = min(N_SPLITS, len(y))
    if blocked:
        idx = np.argsort(order)  # 出題順に並べて、連続したブロックに分ける
        for train, test in KFold(n_splits=n).split(idx):
            yield idx[train], idx[test]
    else:
        counts = pd.Series(y).value_counts()
        n = min(n, int(counts.max()))
        skf = StratifiedKFold(n_splits=n, shuffle=True, random_state=seed)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # 件数が10未満のクラスがあるときの警告（想定内）
            yield from skf.split(np.zeros(len(y)), y)


def predict_within(model, X, y, order, blocked, seed):
    pred = np.empty(len(y), dtype=object)
    for train, test in splits(y, order, blocked, seed):
        if len(set(y[train])) < 2:
            pred[test] = pd.Series(y[train]).mode().iloc[0]
            continue
        m = clone(model).fit(X.iloc[train], y[train])
        pred[test] = m.predict(X.iloc[test])
    return pred


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=T.FEATURES_CSV, help="trial_features.csv の場所")
    ap.add_argument("--out", type=Path, default=None, help="出力先フォルダ")
    ap.add_argument("--day", type=int, choices=[1, 2], default=None, help="この日だけを使う（省略すると全日）")
    ap.add_argument("--blocked", action="store_true", help="出題順に連続したブロックで10分割する")
    ap.add_argument("--repeats", type=int, default=1, help="分け方を変えてくり返す回数（--blocked のときは1回）")
    args = ap.parse_args()
    T.setup_japanese_font()
    name = "within_cv" + (f"_day{args.day}" if args.day else "") + ("_blocked" if args.blocked else "")
    out = args.out or (T.SCRIPT_DIR / "results" / name)
    out.mkdir(parents=True, exist_ok=True)

    df, cols = T.load(args.features)
    df["session_day"] = df["session_day"].astype(int)
    if args.day:
        df = df[df["session_day"] == args.day]
    labels = [l for l in T.LABEL_NAMES.values() if l in set(df["label"])]
    repeats = 1 if args.blocked else max(1, args.repeats)
    print(f"個人内{N_SPLITS}分割交差検証 / 分け方: {'出題順のブロック' if args.blocked else 'ランダム（層化）'}"
          f" / くり返し {repeats}回 / 使う日: {args.day or 'すべて'} / 特徴量 {len(cols)}個\n")

    rows = []
    for pid, sub in df.groupby("participant_id"):
        sub = sub.reset_index(drop=True)
        X, y = sub[cols], sub["label"].to_numpy()
        order = (sub["session_day"] * 1000 + sub["presentation_order"].astype(int)).to_numpy()
        counts = {l: int((y == l).sum()) for l in labels}
        enough = all(c >= MIN_CLASS_COUNT for c in counts.values())
        for mname, model in models().items():
            res = []
            for r in range(repeats):
                pred = predict_within(model, X, y, order, args.blocked, T.RANDOM_STATE + r)
                per = f1_score(y, pred, labels=labels, average=None, zero_division=0)
                res.append([f1_score(y, pred, labels=labels, average="macro", zero_division=0),
                            balanced_accuracy_score(y, pred), *per])
            m = np.mean(res, axis=0)
            rows.append({"participant_id": pid, "model": mname, "n": len(y),
                         **{f"件数[{l}]": c for l, c in counts.items()}, "平均に含める": enough,
                         "macro_f1": m[0], "balanced_acc": m[1],
                         **{f"F1[{l}]": v for l, v in zip(labels, m[2:])}})
        flag = "" if enough else f"  ※ {MIN_CLASS_COUNT}件未満のクラスがあるため平均から外します"
        print(f"  {pid}: {len(y)}試行（" + "、".join(f"{l} {c}" for l, c in counts.items()) + f"）{flag}")

    res = pd.DataFrame(rows)
    res.to_csv(out / "within_cv_per_participant.csv", index=False, encoding="utf-8-sig")
    used = res[res["平均に含める"]]
    metric_cols = ["macro_f1", "balanced_acc"] + [f"F1[{l}]" for l in labels]
    summary = used.groupby("model", sort=False)[metric_cols].agg(["mean", "std"])
    summary.to_csv(out / "within_cv_summary.csv", encoding="utf-8-sig")

    n_used = used["participant_id"].nunique()
    print(f"\n=== 個人内{N_SPLITS}分割交差検証の結果（{n_used}人の平均 ± SD） ===")
    for mname in models():
        if mname not in summary.index:
            continue
        r = summary.loc[mname]
        print(f"{mname:<16} マクロF1 {r[('macro_f1', 'mean')]:.3f} ± {r[('macro_f1', 'std')]:.3f}   "
              f"バランス精度 {r[('balanced_acc', 'mean')]:.3f} ± {r[('balanced_acc', 'std')]:.3f}   "
              + "  ".join(f"F1[{l}] {r[(f'F1[{l}]', 'mean')]:.2f}" for l in labels))
    print(f"\n（3クラスのチャンスレベル: バランス精度 ≈ {1 / len(labels):.3f}）")
    plot(res, out)
    print(f"図と表を保存しました: {out.resolve()}")


def plot(res, out):
    pids = sorted(res["participant_id"].unique())
    names = list(models())
    colors = ["#BBBBBB", "#8C8C8C", "#4C72B0", "#55A868", "#DD8452", "#8172B3"]
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(pids) + 2), 4))
    for i, (mname, c) in enumerate(zip(names, colors)):
        v = res[res["model"] == mname].set_index("participant_id").reindex(pids)
        bars = ax.bar(np.arange(len(pids)) + (i - (len(names) - 1) / 2) * w, v["balanced_acc"], w,
                      color=c, label=mname)
        for b, ok in zip(bars, v["平均に含める"]):
            if not ok:
                b.set_hatch("//")
    ax.axhline(1 / 3, color="gray", ls="--", lw=1)
    ax.set_xticks(range(len(pids)), pids)
    ax.set_ylim(0, 1)
    ax.set_ylabel("バランス精度")
    ax.set_title("個人内10分割交差検証（参加者ごと。斜線 = 件数が少なく平均から外した参加者）", fontsize=10)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "within_cv.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
