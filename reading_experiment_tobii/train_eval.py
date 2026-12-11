"""make_features.py の出力（trial_features.csv）を使い、参加者単位の交差検証でモデルを評価する。

使い方:
    python train_eval.py                       # results/features/trial_features.csv を使う
    python train_eval.py --permutations 1000   # 並べ替え検定も行う（時間がかかる）
    python train_eval.py --features dummy/results/features/trial_features.csv --out dummy/results/model

出力（--out、初期値は results/model）:
    cv_summary.csv            モデルごとのマクロF1・バランス精度（参加者ごとの平均±SD）とクラス別F1
    cv_per_participant.csv    参加者ごとの成績
    confusion_<モデル名>.png  混同行列（全参加者分をまとめたもの）
    feature_importance.png    並べ替え重要度（ランダムフォレスト、テスト参加者で計算）
    permutation_test.png      並べ替え検定（--permutations を指定したとき）
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SCRIPT_DIR = Path(__file__).resolve().parent

# ===== 設定 =====
FEATURES_CSV = SCRIPT_DIR / "results" / "features" / "trial_features.csv"
OUT_DIR = SCRIPT_DIR / "results" / "model"
LABEL_COLUMN = "state_label_hybrid"          # 固定閾値のラベルで比べるなら "state_label_fixed"
LABEL_NAMES = {                       # 図や表で使う日本語名（この3クラスを分類する）
    "appropriate_understanding": "適正",
    "overconfidence": "過信",
    "non_understanding": "未理解",
}
# 標準化の種類: "zc_" = 参加者×日×難易度ごと（難易度の影響を除く）、"z_" = 参加者×日ごと
Z_PREFIX = "zc_"
# 使う特徴量（make_features.py の Z_COLUMNS にある列は Z_PREFIX 付きの列を使う）
# 使える特徴量の一覧と意味は gaze_features.py の CATALOG、または results/features/features_catalog.csv にある。
# まとまり（A〜F）ごとに試すなら compare_feature_sets.py、選んだセットの詳しい結果は
#   python train_eval.py --feature-set "セット名"   （セット名は --list-sets で表示）
FEATURES = [
    "text_time_per_char_ms",
    "text_fixations_per_char",
    "text_fixation_mean_ms",
    "text_fixation_sd_ms",
    "text_fixations_per_sec",
    "text_regression_rate",
    "text_forward_saccade_mean_px",
    "text_pupil_mean_mm",
    # 行に関する特徴量は、行番号を使わない「相対的な動き」の版を使う（縦方向の精度が低い参加者でも計算できる）
    "text_rel_line_regressions_per_line",   # 前の行に戻った回数（行数あたり）
    "text_rel_line_returns_per_line",       # 改行の回数（行数あたり）。何行分読み進めたかの目安
]
# 行番号（1行目の位置の推定）を使う特徴量。縦方向の精度が低い参加者（P005など）では信用できないので、
# 使う場合は全員の line_top_px が安定していることを確認してから FEATURES に戻すこと:
#   text_line_regressions_per_line, text_line_coverage, text_reread_fixation_ratio,
#   text_first_pass_ratio, text_off_text_fixation_ratio, text_reached_last_line
RAW_FEATURES = []  # 時間切れ（text_timeout）は特徴量に使わない
EXCLUDE_TIMEOUT = False   # True にすると45秒の時間切れ試行を除外
# 文章の内容を前から知っていた試行を除外する（行動ログの prior_knowledge 列）
EXCLUDE_PRIOR_KNOWLEDGE = False   # True にすると除外（--exclude-prior でも切り替えられる）
PRIOR_KNOWLEDGE_COLUMN = "prior_knowledge"
PRIOR_KNOWLEDGE_KNEW = 1          # 「知っていた」を表す値（実験アプリの記録に合わせる）
# 除外のルール: 視線の品質OKの読書画面がこの数未満の「参加者×日」は、その日をまるごと分析から外す。
# （120試行の半分。ルールは結果を見る前に決め、全員に同じように当てはめること）
MIN_OK_TRIALS_PER_DAY = 60
# ルールとは別に、記録上の理由で外す参加者×日（例: [("P010", 2)]）。理由は卒論とメモに残すこと
EXCLUDE_SESSIONS = []
RANDOM_STATE = 0


def setup_japanese_font():
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Meiryo", "Yu Gothic", "BIZ UDGothic", "MS Gothic", "Hiragino Sans",
                 "Noto Sans CJK JP", "IPAexGothic", "Noto Sans CJK TC"]:
        if name in names:
            plt.rcParams["font.family"] = name
            return


class SVMClassifier(SVC):
    """AUC の計算などに使うスコア（predict_proba）を、判定の強さ（decision_function）から作る SVM。

    scikit-learn 1.9 で SVC(probability=True) が非推奨になり、代わりの CalibratedClassifierCV では
    件数の偏りへの対処（class_weight）が予測に効かなくなるため、このようにしている。
    出す値は確率としては較正されていないが、AUC は順位だけを使うので問題ない。
    """

    def predict_proba(self, X):
        d = self.decision_function(X)
        if d.ndim == 1:
            d = np.c_[-d, d]
        e = np.exp(d - d.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)


def models():
    """比べるモデル。ベースライン3つと、分類器4つ（ロジスティック回帰・ランダムフォレスト・SVM・LightGBM）。

    LightGBM は別にインストールが必要（python -m pip install lightgbm）。入っていなければ飛ばす。
    どのモデルも、件数の少ないクラス（過信・未理解）の間違いを重く扱う設定（class_weight="balanced"）にしている。
    """
    rs = RANDOM_STATE
    out = {
        "ベースライン（最多クラス）": DummyClassifier(strategy="most_frequent"),
        "ベースライン（ランダム）": DummyClassifier(strategy="stratified", random_state=rs),
        # 視線を使わず、難易度と文章の長さだけで当てるモデル。
        # 視線のモデルがこれを上回らなければ「難しさ」を当てているだけの可能性がある。
        "ベースライン（難易度・文章長のみ）": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
        "ロジスティック回帰": make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000)),
        "ランダムフォレスト": make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                   random_state=rs, n_jobs=-1)),
        # SVM（RBFカーネル）。特徴量の大きさをそろえる必要があるので標準化する。
        # 予測は SVM の判定そのもの（class_weight が効く）を使い、AUC 用のスコアは SVMClassifier が出す。
        "SVM": make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
            SVMClassifier(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=rs)),
    }
    lgbm = _lightgbm(rs)
    if lgbm is not None:
        out["LightGBM"] = lgbm
    return out


_LGBM_WARNED = False


def _lightgbm(rs):
    """LightGBM（勾配ブースティング）。データが少ないので、木を小さく・学習率を低めにして過学習を抑える。"""
    global _LGBM_WARNED
    try:
        from lightgbm import LGBMClassifier
    except ImportError:
        if not _LGBM_WARNED:
            print("注意: LightGBM がインストールされていないので、LightGBM は飛ばします"
                  "（使うときは python -m pip install lightgbm）")
            _LGBM_WARNED = True
        return None
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=10,
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                       class_weight="balanced", random_state=rs, verbose=-1))


def classifier_names():
    """ベースライン以外のモデル名（使えるものだけ）。"""
    return [n for n in models() if not n.startswith("ベースライン")]


def load(path):
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    n_all = len(df)
    df = exclude_sessions(df)
    df = df[df["text_quality_flag"] == "ok"]
    n_quality = len(df)
    if EXCLUDE_TIMEOUT:
        df = df[df["text_timeout"] == 0]
    df = df[df[LABEL_COLUMN].isin(LABEL_NAMES)].copy()
    if EXCLUDE_PRIOR_KNOWLEDGE:
        if PRIOR_KNOWLEDGE_COLUMN not in df:
            raise ValueError(f"{PRIOR_KNOWLEDGE_COLUMN} 列がありません。make_features.py を実行し直してください。")
        knew = pd.to_numeric(df[PRIOR_KNOWLEDGE_COLUMN], errors="coerce") == PRIOR_KNOWLEDGE_KNEW
        print(f"内容を知っていた試行を除外: {int(knew.sum())} 試行（参加者ごと: "
              + ", ".join(f"{p} {n}" for p, n in knew.groupby(df["participant_id"]).sum().astype(int).items()) + "）")
        df = df[~knew]
    print(f"全試行 {n_all} → 視線の品質OK {n_quality} → 分析に使う3クラス {len(df)}")
    df["label"] = df[LABEL_COLUMN].map(LABEL_NAMES)
    cols = []
    for f in FEATURES:
        name = f"{Z_PREFIX}{f}" if f"{Z_PREFIX}{f}" in df else f
        if name in df and df[name].notna().mean() >= 0.5:
            cols.append(name)
        else:
            print(f"  注意: 特徴量 {f} が無いか半分以上が空なので使いません")
    cols += [f for f in RAW_FEATURES if f in df and df[f].notna().mean() >= 0.5]
    return df.reset_index(drop=True), cols


def exclude_sessions(df):
    """品質のルール（MIN_OK_TRIALS_PER_DAY）と EXCLUDE_SESSIONS で、参加者×日ごと除外する。"""
    key = df["participant_id"].astype(str) + "_day" + df["session_day"].astype(str)
    ok = (df["text_quality_flag"] == "ok").groupby(key).sum()
    total = key.value_counts()
    manual = {f"{p}_day{d}" for p, d in EXCLUDE_SESSIONS}
    drop = set(ok[ok < MIN_OK_TRIALS_PER_DAY].index) | manual
    print(f"=== 除外する参加者×日（品質OKの読書画面が {MIN_OK_TRIALS_PER_DAY} 未満、または手動指定） ===")
    if not drop:
        print("  なし")
    for k in sorted(drop):
        reason = "手動指定" if k in manual else "品質"
        print(f"  {k}: 品質OK {ok.get(k, 0)} / {total.get(k, 0)} 試行（{reason}）")
    kept = df[~key.isin(drop)]
    print(f"  → 残り {kept['participant_id'].nunique()}人 / {key[~key.isin(drop)].nunique()}日分\n")
    return kept


def cv_predict(model, X, y, groups):
    pred = np.empty(len(y), dtype=object)
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        model.fit(X.iloc[train], y[train])
        pred[test] = model.predict(X.iloc[test])
    return pred


def mean_macro_f1(y, pred, groups, labels):
    return float(np.mean([f1_score(y[groups == g], pred[groups == g], labels=labels,
                                   average="macro", zero_division=0) for g in np.unique(groups)]))


def permutation_test(df, X, y, groups, labels, n_perm, model_name, out):
    """参加者×日の中でラベルをシャッフルし、偶然でどれくらいの成績が出るかを調べる。
    p値 = (シャッフル後の成績が実際の成績以上だった回数 + 1) / (n_perm + 1)"""
    model = models()[model_name]
    real = mean_macro_f1(y, cv_predict(model, X, y, groups), groups, labels)
    rng = np.random.default_rng(RANDOM_STATE)
    keys = (df["participant_id"].astype(str) + "_" + df["session_day"].astype(str)).to_numpy()
    null = []
    for i in range(n_perm):
        ys = y.copy()
        for k in np.unique(keys):
            idx = np.flatnonzero(keys == k)
            ys[idx] = rng.permutation(ys[idx])
        null.append(mean_macro_f1(ys, cv_predict(model, X, ys, groups), groups, labels))
        print(f"\r  並べ替え検定 {i + 1}/{n_perm}", end="", flush=True)
    null = np.array(null)
    p = (np.sum(null >= real) + 1) / (n_perm + 1)
    print(f"\n[{model_name}] 実際のマクロF1 = {real:.3f} / シャッフル時の平均 = {null.mean():.3f} "
          f"(95%点 {np.percentile(null, 95):.3f}) / p = {p:.4f}")
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.hist(null, bins=20, color="#9AA5B1")
    ax.axvline(real, color="#C44E52", lw=2, label=f"実際の成績 {real:.3f}")
    ax.set_xlabel("マクロF1（参加者単位の交差検証）")
    ax.set_ylabel("回数")
    ax.set_title(f"並べ替え検定（{model_name}, {n_perm}回, p = {p:.4f}）", fontsize=10)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "permutation_test.png", dpi=120)
    plt.close(fig)


def plot_confusion(y, pred, labels, name, out):
    cm = confusion_matrix(y, pred, labels=labels)
    rate = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}\n({rate[i, j]:.0%})", ha="center", va="center",
                    color="white" if rate[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("予測")
    ax.set_ylabel("正解ラベル")
    ax.set_title(name, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"confusion_{name}.png", dpi=120)
    plt.close(fig)


def plot_importance(imp, cols, out):
    order = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(6.5, 0.35 * len(cols) + 1))
    ax.barh(np.array(cols)[order], imp[order], color="#4C72B0")
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_xlabel("並べ替え重要度（マクロF1の低下量）")
    ax.set_title("ランダムフォレストの特徴量の重要度", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "feature_importance.png", dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=FEATURES_CSV, help="trial_features.csv の場所")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="出力先フォルダ")
    ap.add_argument("--permutations", type=int, default=0, help="並べ替え検定の回数（0なら行わない）")
    ap.add_argument("--perm-model", default="ロジスティック回帰", help="並べ替え検定に使うモデル")
    ap.add_argument("--feature-set", default=None,
                    help="compare_feature_sets.py の FEATURE_SETS にあるセット名を指定すると、その特徴量で実行する"
                         "（出力は results/model_sets/<セット名>）。--list-sets で一覧を表示")
    ap.add_argument("--all-sets", action="store_true", help="FEATURE_SETS のすべてのセットで順に実行する")
    ap.add_argument("--list-sets", action="store_true", help="FEATURE_SETS のセット名を表示して終わる")
    ap.add_argument("--min-ok-trials", type=int, default=None,
                    help="除外のルール（品質OKの読書画面がこの数未満の参加者×日を除外）を一時的に変える。"
                         "Wine など練習用データで確かめるときは 0 にする")
    ap.add_argument("--exclude-prior", action="store_true",
                    help="文章の内容を前から知っていた試行を除外する（EXCLUDE_PRIOR_KNOWLEDGE = True と同じ）")
    args = ap.parse_args()
    if args.exclude_prior:
        global EXCLUDE_PRIOR_KNOWLEDGE
        EXCLUDE_PRIOR_KNOWLEDGE = True
    if args.min_ok_trials is not None:
        global MIN_OK_TRIALS_PER_DAY
        MIN_OK_TRIALS_PER_DAY = args.min_ok_trials
    setup_japanese_font()

    if args.list_sets or args.feature_set or args.all_sets:
        from compare_feature_sets import FEATURE_SETS
        if args.list_sets:
            for name, feats in FEATURE_SETS.items():
                print(f"{name}（{len(feats)}個）: " + ", ".join(f.replace("text_", "") for f in feats))
            return
        names = list(FEATURE_SETS) if args.all_sets else [args.feature_set]
        unknown = [n for n in names if n not in FEATURE_SETS]
        if unknown:
            raise SystemExit(f"セット {unknown} がありません。--list-sets で一覧を確認してください。")
        global FEATURES
        default_out = args.out == OUT_DIR
        rows = []
        for name in names:
            FEATURES = list(FEATURE_SETS[name])
            out = SCRIPT_DIR / "results" / "model_sets" / name if default_out else args.out / name
            print(f"\n################ 特徴量セット: {name} ################")
            summary = run(args, out)
            rows.append(summary.assign(feature_set=name))
        if len(rows) > 1:
            allres = pd.concat(rows)
            path = (SCRIPT_DIR / "results" / "model_sets" if default_out else args.out) / "all_sets_summary.csv"
            allres.to_csv(path, index=False, encoding="utf-8-sig")
            print("\n=== 全セットのまとめ（マクロF1 / バランス精度、参加者ごとの平均） ===")
            for _, r in allres[~allres["model"].str.startswith("ベースライン")].iterrows():
                print(f"  {r['feature_set']:<16} {r['model']:<10} マクロF1 {r['macro_f1_mean']:.3f}   "
                      f"バランス精度 {r['balanced_acc_mean']:.3f}")
            print(f"保存しました: {path}")
        return
    run(args, args.out)


def run(args, out):
    """FEATURES の特徴量で、参加者単位の1人抜き交差検証を行い、表と図を out に保存する。"""
    args.out = out
    args.out.mkdir(parents=True, exist_ok=True)

    df, cols = load(args.features)
    X, y = df[cols], df["label"].to_numpy()
    groups = df["participant_id"].astype(str).to_numpy()
    if len(np.unique(groups)) < 2:
        raise SystemExit("参加者単位の交差検証には2人以上のデータが必要です。")
    X_difficulty = pd.get_dummies(df["condition"], dtype=float).assign(length=df["length"].astype(float))
    labels = [l for l in LABEL_NAMES.values() if l in set(y)]
    print(f"参加者 {len(np.unique(groups))}人 / 特徴量 {len(cols)}個 / 標準化 {Z_PREFIX}")
    print(pd.Series(y).value_counts().to_string(), "\n")

    summary, per_part, importances = [], [], []
    for name, model in models().items():
        Xm = X_difficulty if "難易度" in name else X
        pred = np.empty(len(y), dtype=object)
        for train, test in LeaveOneGroupOut().split(Xm, y, groups):
            model.fit(Xm.iloc[train], y[train])
            pred[test] = model.predict(Xm.iloc[test])
            per_part.append({"model": name, "participant_id": groups[test[0]], "n": len(test),
                             "macro_f1": f1_score(y[test], pred[test], labels=labels, average="macro", zero_division=0),
                             "balanced_acc": balanced_accuracy_score(y[test], pred[test])})
            if name == "ランダムフォレスト":
                imp = permutation_importance(model, Xm.iloc[test], y[test], scoring="f1_macro",
                                             n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
                importances.append(imp.importances_mean)
        pp = pd.DataFrame([r for r in per_part if r["model"] == name])
        per_class = f1_score(y, pred, labels=labels, average=None, zero_division=0)
        summary.append({"model": name,
                        "macro_f1_mean": pp["macro_f1"].mean(), "macro_f1_sd": pp["macro_f1"].std(),
                        "balanced_acc_mean": pp["balanced_acc"].mean(), "balanced_acc_sd": pp["balanced_acc"].std(),
                        **{f"f1_{l}": v for l, v in zip(labels, per_class)}})
        plot_confusion(y, pred, labels, name, args.out)

    summary = pd.DataFrame(summary)
    summary.to_csv(args.out / "cv_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_part).to_csv(args.out / "cv_per_participant.csv", index=False, encoding="utf-8-sig")
    plot_importance(np.mean(importances, axis=0), cols, args.out)

    print("=== 参加者単位の交差検証の結果（平均 ± SD） ===")
    for _, r in summary.iterrows():
        print(f"{r['model']:<20} マクロF1 {r['macro_f1_mean']:.3f} ± {r['macro_f1_sd']:.3f}   "
              f"バランス精度 {r['balanced_acc_mean']:.3f} ± {r['balanced_acc_sd']:.3f}   "
              + "  ".join(f"F1[{l}] {r[f'f1_{l}']:.2f}" for l in labels))
    print(f"\n（3クラスのチャンスレベル: バランス精度 ≈ {1 / len(labels):.3f}）")
    print(f"図と表を保存しました: {args.out.resolve()}")
    if args.permutations:
        permutation_test(df, X, y, groups, labels, args.permutations, args.perm_model, args.out)
    return summary


if __name__ == "__main__":
    main()
