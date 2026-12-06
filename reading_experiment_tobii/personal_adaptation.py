"""個人適応の効果を調べる（A: 個人間 / B: 個人内 / C: 適応 の比較と、本人のデータ量の曲線）。

3つの条件とも「本人の2日目」でテストし、学習に使うデータだけを変える。
  A. 個人間: 本人以外の全員（1日目・2日目）で学習
  B. 個人内: 本人の1日目だけで学習
  C. 適応  : 本人以外の全員 ＋ 本人の1日目 で学習
さらに C と B について、本人の1日目を「最初の k 問」に限ったときの成績も出す（本人のデータは何問あればよいか）。

train_eval.py と同じフォルダに置く。設定（FEATURES, Z_PREFIX, LABEL_COLUMN, 除外のルールなど）は
train_eval.py のものをそのまま使う。

使い方:
    python personal_adaptation.py
    python personal_adaptation.py --model ランダムフォレスト
    python personal_adaptation.py --own-weight 10 --out results/adaptation_w10   # C で本人のデータを重視
    python personal_adaptation.py --features dummy/results/features/trial_features.csv --out dummy/results/adaptation

出力（初期値は results/adaptation）:
    adaptation_per_participant.csv   参加者ごと・条件ごとの成績
    adaptation_summary.csv           条件ごとの平均 ± SD
    adaptation_compare.png           A・B・C の比較（棒 = 平均、点 = 参加者）
    adaptation_curve.png             本人の1日目の問題数と成績の関係
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, f1_score

import train_eval as T

OWN_TRIAL_STEPS = [0, 10, 20, 30, 60, 90, 120]   # 本人の1日目から使う問題数（出題順の最初の k 問）
CONDITIONS = ["A. 個人間", "B. 個人内", "C. 適応"]
COND_COLORS = {"A. 個人間": "#8C8C8C", "B. 個人内": "#DD8452", "C. 適応": "#4C72B0"}


def scores(y_true, y_pred, labels):
    out = {"macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
           "balanced_acc": balanced_accuracy_score(y_true, y_pred)}
    per = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    out.update({f"F1[{l}]": v for l, v in zip(labels, per)})
    return out


def fit_predict(model, X_train, y_train, X_test, weight=None):
    if len(set(y_train)) < 2:
        return None  # 学習データに1クラスしかないと学習できない
    m = clone(model)
    if weight is None:
        m.fit(X_train, y_train)
    else:
        m.fit(X_train, y_train, **{f"{m.steps[-1][0]}__sample_weight": weight})
    return m.predict(X_test)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=T.FEATURES_CSV, help="trial_features.csv の場所")
    ap.add_argument("--out", type=Path, default=T.SCRIPT_DIR / "results" / "adaptation", help="出力先フォルダ")
    ap.add_argument("--model", default="ロジスティック回帰", choices=T.classifier_names(),
                    help="使うモデル（ロジスティック回帰・ランダムフォレスト・SVM・LightGBM）")
    ap.add_argument("--own-weight", type=float, default=1.0,
                    help="C で本人の1日目の各試行に付ける重み（他の人の試行は1）。"
                         "本人のデータは他の人より少ないので、5〜10 などにすると本人に強く合わせられる")
    args = ap.parse_args()
    T.setup_japanese_font()
    args.out.mkdir(parents=True, exist_ok=True)

    df, cols = T.load(args.features)
    df["session_day"] = df["session_day"].astype(int)
    df["presentation_order"] = df["presentation_order"].astype(int)
    labels = [l for l in T.LABEL_NAMES.values() if l in set(df["label"])]
    model = T.models()[args.model]

    days = df.groupby("participant_id")["session_day"].unique().apply(set)
    targets = [p for p, d in days.items() if 2 in d]
    with_day1 = [p for p in targets if 1 in days[p]]
    print(f"モデル: {args.model} / 特徴量 {len(cols)}個 / C での本人のデータの重み {args.own_weight}")
    print(f"2日目のある参加者（Aの対象）: {len(targets)}人 {targets}")
    print(f"1日目も使える参加者（B・Cの対象）: {len(with_day1)}人 {with_day1}")
    if not targets:
        raise SystemExit("2日目のデータがある参加者がいません。2日目のデータが集まってから実行してください。")
    if len(days) < 2:
        raise SystemExit("A・Cの学習には、本人以外に1人以上の参加者が必要です。")

    rows = []
    for p in targets:
        own = df["participant_id"] == p
        test = df[own & (df["session_day"] == 2)]
        others = df[~own]
        day1 = df[own & (df["session_day"] == 1)].sort_values("presentation_order")
        Xt, yt = test[cols], test["label"].to_numpy()
        base = {"participant_id": p, "n_test": len(test),
                **{f"test_{l}": int((yt == l).sum()) for l in labels}}

        # A. 個人間
        pred = fit_predict(model, others[cols], others["label"].to_numpy(), Xt)
        if pred is not None:
            rows.append({**base, "condition": "A. 個人間", "own_trials": 0, **scores(yt, pred, labels)})
        if p not in with_day1:
            continue

        # B・C を、本人の1日目の問題数を変えて行う（最後の値＝1日目すべて が本来の B・C）
        for k in [k for k in OWN_TRIAL_STEPS if k > 0]:
            own_k = day1[day1["presentation_order"] <= k]
            n_used = len(own_k)  # 品質OK・3クラスに入った試行の数（k 問より少ないことがある）
            full = k == max(OWN_TRIAL_STEPS)
            pred = fit_predict(model, own_k[cols], own_k["label"].to_numpy(), Xt)
            if pred is not None:
                rows.append({**base, "condition": "B. 個人内", "own_trials": k, "own_used": n_used,
                             "is_full": full, **scores(yt, pred, labels)})
            train = pd.concat([others, own_k])
            weight = np.r_[np.ones(len(others)), np.full(len(own_k), args.own_weight)]
            pred = fit_predict(model, train[cols], train["label"].to_numpy(), Xt,
                               None if args.own_weight == 1 else weight)
            if pred is not None:
                rows.append({**base, "condition": "C. 適応", "own_trials": k, "own_used": n_used,
                             "is_full": full, **scores(yt, pred, labels)})
        print(f"  {p} 完了")

    res = pd.DataFrame(rows)
    res["is_full"] = res["is_full"].fillna(True).astype(bool)
    res.to_csv(args.out / "adaptation_per_participant.csv", index=False, encoding="utf-8-sig")

    # 公平に比べるため、A・B・C すべてがそろっている参加者だけで平均する
    main_res = res[res["is_full"]]
    complete = main_res.groupby("participant_id")["condition"].nunique()
    complete = complete[complete == len(CONDITIONS)].index
    comp = main_res[main_res["participant_id"].isin(complete)]
    metric_cols = ["macro_f1", "balanced_acc"] + [f"F1[{l}]" for l in labels]
    summary = comp.groupby("condition")[metric_cols].agg(["mean", "std"])
    summary.to_csv(args.out / "adaptation_summary.csv", encoding="utf-8-sig")

    print(f"\n=== A・B・C の比較（本人の2日目でテスト。A・B・C がそろう {len(complete)}人の平均 ± SD） ===")
    for c in CONDITIONS:
        if c in summary.index:
            r = summary.loc[c]
            print(f"  {c:<6} マクロF1 {r[('macro_f1', 'mean')]:.3f} ± {r[('macro_f1', 'std')]:.3f}   "
                  f"バランス精度 {r[('balanced_acc', 'mean')]:.3f} ± {r[('balanced_acc', 'std')]:.3f}   "
                  + "  ".join(f"F1[{l}] {r[(f'F1[{l}]', 'mean')]:.2f}" for l in labels))
    print(f"（バランス精度のチャンスレベル ≈ {1 / len(labels):.3f}）")
    if len(complete) < len(targets):
        print(f"  ※ B・C ができない参加者（1日目が除外など）は平均から外しました: "
              f"{sorted(set(targets) - set(complete))}（A の成績は CSV にあります）")

    plot_compare(comp, args.out, args.model)
    plot_curve(res[res["participant_id"].isin(complete)], args.out, args.model)
    print(f"\n図と表を保存しました: {args.out.resolve()}")


def plot_compare(comp, out, model_name):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, title in zip(axes, ["macro_f1", "balanced_acc"], ["マクロF1", "バランス精度"]):
        for i, c in enumerate(CONDITIONS):
            v = comp.loc[comp["condition"] == c, metric]
            ax.bar(i, v.mean(), color=COND_COLORS[c], alpha=0.8)
            ax.scatter(np.full(len(v), i) + np.random.default_rng(0).uniform(-0.15, 0.15, len(v)), v,
                       color="black", s=12, zorder=3)
        # 同じ参加者を線で結ぶ
        wide = comp.pivot(index="participant_id", columns="condition", values=metric).reindex(columns=CONDITIONS)
        for _, r in wide.iterrows():
            ax.plot(range(len(CONDITIONS)), r.to_numpy(), color="gray", lw=0.5, alpha=0.6)
        ax.set_xticks(range(len(CONDITIONS)), CONDITIONS)
        ax.set_ylabel(title)
        ax.set_ylim(0, 1)
        if metric == "balanced_acc":
            ax.axhline(1 / 3, color="gray", ls="--", lw=1)
        ax.set_title(f"{title}（本人の2日目でテスト、点と線 = 参加者）", fontsize=10)
    fig.suptitle(f"個人適応の効果（{model_name}）", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "adaptation_compare.png", dpi=120)
    plt.close(fig)


def plot_curve(res, out, model_name):
    a = res[res["condition"] == "A. 個人間"].set_index("participant_id")["macro_f1"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for c in ("B. 個人内", "C. 適応"):
        sub = res[res["condition"] == c]
        if sub.empty:
            continue
        g = sub.groupby("own_trials")["macro_f1"]
        x = g.mean().index.to_numpy()
        if c == "C. 適応" and len(a):
            x = np.r_[0, x]
            m = np.r_[a.mean(), g.mean().to_numpy()]
            s = np.r_[a.std(), g.std().to_numpy()]
        else:
            m, s = g.mean().to_numpy(), g.std().to_numpy()
        ax.plot(x, m, marker="o", color=COND_COLORS[c], label=c)
        ax.fill_between(x, m - s, m + s, color=COND_COLORS[c], alpha=0.15)
    ax.set_xlabel("学習に使った本人の1日目の問題数（出題順の最初の k 問）")
    ax.set_ylabel("マクロF1（本人の2日目）")
    ax.set_title(f"本人のデータ量と成績（{model_name}、帯 = 参加者間のSD、C の 0 問 = A）", fontsize=10)
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "adaptation_curve.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
