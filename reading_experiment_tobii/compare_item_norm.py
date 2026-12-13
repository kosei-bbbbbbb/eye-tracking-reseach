"""標準化の方法を3通り比べる（文章ごとの標準化を試すための分析）。

train_eval.py・compare_feature_sets.py と同じフォルダに置く。ラベル・除外のルールは train_eval.py の設定を、
特徴量セットは compare_feature_sets.py の FEATURE_SETS を使う。

比べる標準化
  zc_ : 参加者×日×難易度ごとに標準化（今の方法）
  z_  : 参加者×日ごとに標準化
  zt_ : 文章ごとの標準化（新しい方法）
        z_ の値から、「同じ文章を読んだ他の参加者の z_ の平均」を引く。
        「この文章を、他の人と比べてどれだけ速く／遅く・多く／少なく読んだか」を表す。
        easy/medium/hard の3段階より細かく、文章1つ1つの難しさの違いを取り除ける。

テストする参加者の情報が学習に漏れないように、文章ごとの平均は1人抜きの回ごとに作り直す。
  - テストする参加者の試行：学習に使う参加者だけで求めた平均を引く
  - 学習に使う参加者の試行：その人自身を除いた、他の学習用の参加者の平均を引く
    （テストのときと同じ条件にそろえるため）
  ラベル（自信度・正誤）は平均の計算に使わない。

使い方:
    python compare_item_norm.py                                  # 下の SETS を、ロジスティック回帰で比べる
    python compare_item_norm.py --model ランダムフォレスト
    python compare_item_norm.py --all-models                     # 4つのモデルすべて（時間がかかる）
    python compare_item_norm.py --sets 瞳孔なし "A. 時間・量"      # セットを指定
    python compare_item_norm.py --exclude-prior                  # 内容を知っていた試行を除外

出力（results/item_norm）
  item_norm_result.csv   今回の結果
  item_norm_history.csv  これまでの結果（実行日時つき。消さずに残す）
  item_norm.png          標準化ごとの成績の比較
"""
import argparse
import warnings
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
import compare_feature_sets as C

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

# ===== 設定 =====
SETS = ["瞳孔なし", "A. 時間・量", "元の10"]   # 比べる特徴量セット（compare_feature_sets.py の名前）
NORMS = ["zc_", "z_", "zt_"]                 # 比べる標準化
ITEM_COLUMN = "trial_id"                     # 文章を区別する列
MIN_ITEM_READERS = 3                         # 文章ごとの平均を使うのに必要な、学習用の参加者の最低人数（未満なら引かない）


def item_center(X, items, persons, train_idx, test_idx):
    """1人抜きの1回分について、文章ごとの平均を引いた学習用とテスト用の特徴量を返す。"""
    Xtr, Xte = X.iloc[train_idx], X.iloc[test_idx]
    it_tr, it_te = items[train_idx], items[test_idx]
    p_tr = persons[train_idx]
    vals = Xtr.to_numpy(dtype=float)
    ok = ~np.isnan(vals)
    frame = pd.DataFrame({"item": it_tr, "person": p_tr})
    # 文章×参加者ごとの合計と個数（同じ人が同じ文章を2回読むことは通常ないが、念のため合計で扱う）
    s_ip = pd.DataFrame(np.where(ok, vals, 0.0), columns=X.columns).groupby([frame["item"], frame["person"]]).sum()
    n_ip = pd.DataFrame(ok.astype(float), columns=X.columns).groupby([frame["item"], frame["person"]]).sum()
    s_i, n_i = s_ip.groupby(level=0).sum(), n_ip.groupby(level=0).sum()
    readers = (n_ip > 0).groupby(level=0).sum()

    # テスト：学習用の参加者全員の平均
    mean_te = (s_i / n_i.replace(0, np.nan)).where(readers >= MIN_ITEM_READERS)
    m_te = mean_te.reindex(it_te).to_numpy()
    out_te = Xte.to_numpy(dtype=float) - np.nan_to_num(m_te, nan=0.0)

    # 学習：自分を除いた平均
    key = pd.MultiIndex.from_arrays([it_tr, p_tr])
    s_own, n_own = s_ip.reindex(key).to_numpy(), n_ip.reindex(key).to_numpy()
    s_all, n_all = s_i.reindex(it_tr).to_numpy(), n_i.reindex(it_tr).to_numpy()
    r_all = readers.reindex(it_tr).to_numpy() - (n_own > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        m_tr = (s_all - s_own) / (n_all - n_own)
    m_tr = np.where(r_all >= MIN_ITEM_READERS, m_tr, np.nan)
    out_tr = vals - np.nan_to_num(m_tr, nan=0.0)
    return (pd.DataFrame(out_tr, columns=X.columns, index=Xtr.index),
            pd.DataFrame(out_te, columns=X.columns, index=Xte.index))


def lopo(model, X, y, groups, items, norm, proba=False):
    pred = np.empty(len(y), dtype=object)
    score = np.full(len(y), np.nan)
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        if len(set(y[train])) < 2:
            continue
        if norm == "zt_":
            Xtr, Xte = item_center(X, items, groups, train, test)
        else:
            Xtr, Xte = X.iloc[train], X.iloc[test]
        m = clone(model).fit(Xtr, y[train])
        pred[test] = m.predict(Xte)
        if proba:
            score[test] = m.predict_proba(Xte)[:, list(m.classes_).index(1)]
    return pred, score


def per_participant(y, pred, groups, fn):
    vals = [fn(y[groups == g], pred[groups == g]) for g in np.unique(groups)]
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan)


def columns(df, feats, norm):
    base = "z_" if norm == "zt_" else norm
    cols, skipped = [], []
    for f in dict.fromkeys(feats):
        name = f"{base}{f}" if f"{base}{f}" in df else f
        if name not in df or df[name].notna().mean() < 0.5:
            skipped.append(f.replace("text_", ""))
            continue
        cols.append(name)
    if skipped:
        print(f"    注意: 列がないか半分以上が空なので使わない特徴量: {', '.join(skipped)}")
    return cols


def evaluate(df, cols, model, labels, norm):
    out = {}
    X, y = df[cols], df["label"].to_numpy()
    groups = df["participant_id"].astype(str).to_numpy()
    items = df[ITEM_COLUMN].astype(str).to_numpy()
    pred, _ = lopo(model, X, y, groups, items, norm)
    out["3クラス マクロF1"], out["3クラス マクロF1 SD"] = per_participant(
        y, pred, groups, lambda a, b: f1_score(a, b, labels=labels, average="macro", zero_division=0))
    out["3クラス バランス精度"], out["3クラス バランス精度 SD"] = per_participant(y, pred, groups, balanced_accuracy_score)
    for l, v in zip(labels, f1_score(y, pred, labels=labels, average=None, zero_division=0)):
        out[f"3クラス F1[{l}]"] = v
    for target in ("過信", "未理解"):
        sub = df[df["label"].isin([target, "適正"])].reset_index(drop=True)
        yb = (sub["label"] == target).astype(int).to_numpy()
        _, sb = lopo(model, sub[cols], yb, sub["participant_id"].astype(str).to_numpy(),
                     sub[ITEM_COLUMN].astype(str).to_numpy(), norm, proba=True)
        ok = ~np.isnan(sb)
        out[f"{target} vs 適正 AUC"] = roc_auc_score(yb[ok], sb[ok]) if len(set(yb[ok])) == 2 else np.nan
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=T.FEATURES_CSV)
    ap.add_argument("--out", type=Path, default=T.SCRIPT_DIR / "results" / "item_norm")
    ap.add_argument("--model", default="ロジスティック回帰", choices=T.classifier_names())
    ap.add_argument("--all-models", action="store_true", help="4つのモデルすべてで比べる")
    ap.add_argument("--sets", nargs="+", default=None, help="比べる特徴量セットの名前（省略すると SETS）")
    ap.add_argument("--day1-only", action="store_true", help="1日目だけで比べる（省略すると全日）")
    ap.add_argument("--exclude-prior", action="store_true", help="文章の内容を前から知っていた試行を除外する")
    args = ap.parse_args()
    if args.exclude_prior:
        T.EXCLUDE_PRIOR_KNOWLEDGE = True
    T.setup_japanese_font()
    args.out.mkdir(parents=True, exist_ok=True)

    df, _ = T.load(args.features)
    if args.day1_only:
        df = df[df["session_day"].astype(int) == 1]
    df = df.reset_index(drop=True)
    if ITEM_COLUMN not in df:
        raise SystemExit(f"{ITEM_COLUMN} 列がありません。")
    sets = args.sets or SETS
    missing = [s for s in sets if s not in C.FEATURE_SETS]
    if missing:
        raise SystemExit(f"compare_feature_sets.py にないセット名です: {missing}\n"
                         f"使えるセット: {list(C.FEATURE_SETS)}")
    model_names = T.classifier_names() if args.all_models else [args.model]
    labels = [l for l in T.LABEL_NAMES.values() if l in set(df["label"])]
    readers = df.groupby(ITEM_COLUMN)["participant_id"].nunique()
    days = "1日目のみ" if args.day1_only else "全日"
    print(f"使う日: {days} / {len(df)}試行 / {df['participant_id'].nunique()}人 / 文章 {len(readers)}個 "
          f"（1つの文章を読んだ人数: 平均 {readers.mean():.1f}人、最少 {readers.min()}人）")
    print(df["label"].value_counts().to_string(), "\n")

    rows = []
    for mname in model_names:
        model = T.models()[mname]
        for sname in sets:
            for norm in NORMS:
                print(f"  {mname} / {sname} / {norm} を評価しています...")
                cols = columns(df, C.FEATURE_SETS[sname], norm)
                if not cols:
                    continue
                rows.append({"モデル": mname, "セット": sname, "標準化": norm, "特徴量の数": len(cols),
                             **evaluate(df, cols, model, labels, norm)})
    res = pd.DataFrame(rows)
    res.to_csv(args.out / "item_norm_result.csv", index=False, encoding="utf-8-sig")
    meta = {"実行日時": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "使った日": days,
            "知っていた試行": "除外" if T.EXCLUDE_PRIOR_KNOWLEDGE else "含む", "ラベル": T.LABEL_COLUMN,
            "参加者数": df["participant_id"].nunique(), "試行数": len(df)}
    hist_path = args.out / "item_norm_history.csv"
    old = [pd.read_csv(hist_path, encoding="utf-8-sig")] if hist_path.exists() else []
    pd.concat(old + [res.assign(**meta)], ignore_index=True).to_csv(hist_path, index=False, encoding="utf-8-sig")

    show = ["3クラス マクロF1", "3クラス バランス精度", "過信 vs 適正 AUC", "未理解 vs 適正 AUC"]
    print(f"\n=== 標準化の比較（{days}、参加者単位の1人抜き） ===")
    print(res.set_index(["モデル", "セット", "標準化"])[show + ["3クラス マクロF1 SD"]].round(3).to_string())
    if len(model_names) > 1 or len(sets) > 1:
        print("\n=== 標準化ごとの平均（モデル・セットをまとめて） ===")
        print(res.groupby("標準化")[show].mean().reindex(NORMS).round(3).to_string())
    plot(res, show, args.out, days)
    print(f"\n表と図を保存しました: {args.out.resolve()}")


def plot(res, show, out, days):
    res = res.assign(行=res["モデル"] + " / " + res["セット"])
    rows = list(dict.fromkeys(res["行"]))
    colors = {"zc_": "#9AA5B1", "z_": "#4C72B0", "zt_": "#C44E52"}
    width = 0.8 / len(NORMS)
    fig, axes = plt.subplots(1, len(show), figsize=(3.2 * len(show), 0.55 * len(rows) * len(NORMS) / 2 + 1.5),
                             sharey=True)
    for ax, m in zip(axes, show):
        for k, norm in enumerate(NORMS):
            sub = res[res["標準化"] == norm].set_index("行").reindex(rows)
            pos = np.arange(len(rows)) + (k - (len(NORMS) - 1) / 2) * width
            ax.barh(pos, sub[m], height=width, color=colors.get(norm), label=norm)
            for p, v in zip(pos, sub[m]):
                if pd.notna(v):
                    ax.text(v, p, f" {v:.2f}", va="center", fontsize=7)
        chance = {"3クラス バランス精度": 1 / 3, "過信 vs 適正 AUC": 0.5, "未理解 vs 適正 AUC": 0.5}.get(m)
        if chance:
            ax.axvline(chance, color="gray", ls="--", lw=1)
        ax.set_yticks(np.arange(len(rows)))
        ax.set_yticklabels(rows, fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_title(m, fontsize=9)
        ax.invert_yaxis()
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle(f"標準化の比較（{days}。zc_ = 参加者×日×難易度、z_ = 参加者×日、zt_ = 文章ごと）", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "item_norm.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()