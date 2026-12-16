"""実データの trial_features.csv から、train_eval.py の動作確認用のダミーデータを2つ作る。

  dummy_random.csv : ラベルだけを参加者×日の中でシャッフル（視線とラベルが無関係）
                     → 視線のモデルはチャンスレベル（バランス精度 0.33）付近になるはず
  dummy_signal.csv : シャッフルしたラベルに合わせて、2つの特徴量にわざと差を入れる
                     → 視線のモデルはチャンスレベルを上回り、重要度で入れた特徴量が上位に来るはず

視線の特徴量の分布・欠損・品質・参加者の数は実データのままなので、本番と同じ条件で確認できる。
使い方:
  python make_dummy_from_real.py
  python train_eval.py --features results/features/dummy/dummy_random.csv --out results/model_dummy_random
  python train_eval.py --features results/features/dummy/dummy_signal.csv --out results/model_dummy_signal
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FEATURES_CSV = HERE / "results" / "features" / "trial_features.csv"
OUT_DIR = HERE / "results" / "features" / "dummy"

LABEL_COLUMN = "state_label_hybrid"
SEED = 0
EFFECT_SD = 0.5   # 入れる差の大きさ（標準偏差の何倍か）
# 差を入れる特徴量（列名の text_ 以降）。未理解では A を大きく、過信では B を小さくする
SIGNAL_A = "text_rel_line_regression_rate"
SIGNAL_B = "text_fixations_per_char"
PREFIXES = ["", "z_", "zc_"]   # 生の値と、2種類の標準化の列すべてに同じ差を入れる


def shuffled_labels(df, rng):
    key = df["participant_id"].astype(str) + "_" + df["session_day"].astype(str)
    out = df[LABEL_COLUMN].copy()
    for _, idx in df.groupby(key).groups.items():
        out.loc[idx] = rng.permutation(df.loc[idx, LABEL_COLUMN].to_numpy())
    return out


def add_signal(df):
    df = df.copy()
    for prefix in PREFIXES:
        for name, label, sign in [(SIGNAL_A, "non_understanding", +1), (SIGNAL_B, "overconfidence", -1)]:
            col = prefix + name
            if col not in df.columns:
                print(f"  （{col} がないので飛ばします）")
                continue
            values = pd.to_numeric(df[col], errors="coerce")
            sd = values.std()
            mask = (df[LABEL_COLUMN] == label) & values.notna()
            df.loc[mask, col] = values[mask] + sign * EFFECT_SD * sd
            print(f"  {col}: {label} の {mask.sum()} 試行に {sign * EFFECT_SD:+.1f} SD")
    return df


def main():
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(FEATURES_CSV, encoding="utf-8-sig", low_memory=False)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rand = df.copy()
    rand[LABEL_COLUMN] = shuffled_labels(df, rng)
    rand.to_csv(OUT_DIR / "dummy_random.csv", index=False, encoding="utf-8-sig")
    print(f"作成: {OUT_DIR / 'dummy_random.csv'}（ラベルを参加者×日の中でシャッフル）")

    print("差を入れる特徴量:")
    signal = add_signal(rand)
    signal.to_csv(OUT_DIR / "dummy_signal.csv", index=False, encoding="utf-8-sig")
    print(f"作成: {OUT_DIR / 'dummy_signal.csv'}")


if __name__ == "__main__":
    main()
