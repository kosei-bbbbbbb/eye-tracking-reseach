"""1人1日分の視線データがちゃんと取れているかをチェックする。

sync_tobii_multi.py で同期したあとの日フォルダ（sync/ があるもの）を調べ、
結果を画面に表示し、図と表を <日フォルダ>/sync/quality/ に保存する。ファイルは読むだけで書き換えない。

使い方:
    python check_gaze_quality.py                                   # フォルダを選ぶ画面が出る
    python check_gaze_quality.py results/P003/two_day/day1         # フォルダを直接指定

チェックする内容
  1. 同期の結果（録画区間ごとの対応、サンプルのない画面）
  2. サンプリング周波数（60 Hz で取れているか）
  3. 視線の有効率（画面ごと・試行ごと・時間の流れ）… 途中で取れなくなっていないか
  4. 読書画面の注視（本文の上にあるか、注視の数）
  5. 1行目の位置（録画区間ごとにずれていないか）
  6. 瞳孔径が記録されているか
出力
  quality_report.png   まとめの図（有効率の推移、注視点の分布、y座標のヒストグラム）
  quality_trials.csv   試行ごとの読書画面のチェック結果
"""
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ===== 設定（実験アプリと make_features.py に合わせる） =====
SAMPLE_HZ = 60
MIN_VALID_RATIO = 0.8         # make_features.py の MIN_VALID_RATIO と同じ。これ未満の読書画面は解析から外れる
SCREEN_W, SCREEN_H = 1920, 1080
TEXT_WIDTH_PX = 1720          # 本文欄の幅（画面中央）
TEXT_MARGIN_PX = 40
LINE_PITCH_PX = 60
MIN_TEXT_FIXATIONS = 10       # 読書画面で本文上の注視がこれ未満なら注意
# 判定の目安
WARN_TRIAL_RATIO = 0.05       # 品質が低い読書画面がこの割合を超えたら注意
NG_TRIAL_RATIO = 0.15         # この割合を超えたら要確認
WARN_HZ_DIFF = 3              # 実際のサンプリング周波数が 60 Hz からこれ以上ずれたら注意
WARN_LINE_SHIFT = LINE_PITCH_PX / 2

PHASE_NAMES = {"text": "読書", "preconfidence": "問題前自信度", "question": "問題", "questionnaire": "アンケート"}


def setup_font():
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Meiryo", "Yu Gothic", "BIZ UDGothic", "MS Gothic", "Hiragino Sans",
                 "Noto Sans CJK JP", "IPAexGothic", "Noto Sans CJK TC"]:
        if name in names:
            plt.rcParams["font.family"] = name
            return


def is_valid(series):
    return series.astype(str).str.strip().str.casefold().isin(["valid", "0", "0.0"])


def line_top(ys):
    """注視点の y の60px周期から1行目の上端を推定する（make_features.py と同じ考え方）。"""
    ys = np.asarray(ys, dtype=float)
    if len(ys) < 50:
        return None
    w = 2 * math.pi / LINE_PITCH_PX
    phase = (math.atan2(np.sin(w * ys).sum(), np.cos(w * ys).sum()) / w - LINE_PITCH_PX / 2) % LINE_PITCH_PX
    bins = pd.Series(np.floor((ys - phase) / LINE_PITCH_PX)).value_counts()
    dense = bins[bins >= 0.25 * bins.max()].index
    return phase + min(dense) * LINE_PITCH_PX


class Report:
    def __init__(self):
        self.lines = []
        self.worst = 0

    def add(self, level, text):
        mark = {0: "OK  ", 1: "注意", 2: "NG  "}[level]
        self.worst = max(self.worst, level)
        self.lines.append(f"[{mark}] {text}")
        print(self.lines[-1])


def check(session):
    sync = session / "sync"
    for name in ("phase_windows.csv", "synced_gaze_samples.csv"):
        if not (sync / name).is_file():
            sys.exit(f"{sync / name} がありません。先に sync_tobii_multi.py で同期してください。")
    windows = pd.read_csv(sync / "phase_windows.csv", encoding="utf-8-sig")
    gaze = pd.read_csv(sync / "synced_gaze_samples.csv", encoding="utf-8-sig", low_memory=False)
    report_path = sync / "sync_report.csv"
    sync_report = pd.read_csv(report_path, encoding="utf-8-sig") if report_path.is_file() else None
    out = sync / "quality"
    out.mkdir(exist_ok=True)

    pid, day = windows["participant_id"].iloc[0], windows["session_day"].iloc[0]
    print(f"\n===== {pid} {day}日目 の視線データのチェック =====\n")
    rep = Report()

    # ---- 1. 同期 ----
    n_trials = windows["trial_id"].nunique()
    n_seg = windows["recording_segment"].nunique()
    rep.add(0, f"試行 {n_trials} / 録画区間 {n_seg}")
    if sync_report is not None:
        for _, r in sync_report.iterrows():
            print(f"       区間{r['recording_segment']} = {r['recording_name']}"
                  f"（一致したサンプル {r['matched_samples']:,}、最後の試行の後 {r['seconds_after_last_trial']:.1f} 秒まで録画）")
    empty = windows[windows["sample_count"] == 0]
    empty_text = empty[empty["phase"] == "text"]
    if len(empty_text):
        rep.add(2, f"視線サンプルが1つもない読書画面が {len(empty_text)} 個あります: "
                   f"{', '.join(empty_text['trial_id'].astype(str).head(10))}")
    elif len(empty):
        rep.add(1, f"視線サンプルがない画面が {len(empty)} 個あります（読書画面以外。短い画面なら問題ないことが多い）")
    else:
        rep.add(0, "すべての画面に視線サンプルがあります")

    # ---- 2. サンプリング周波数 ----
    tw = windows[windows["phase"] == "text"]
    hz = tw["sample_count"].sum() / tw["phase_duration_sec"].sum()
    rep.add(1 if abs(hz - SAMPLE_HZ) >= WARN_HZ_DIFF else 0,
            f"読書画面のサンプリング周波数: 平均 {hz:.1f} Hz（期待値 {SAMPLE_HZ} Hz。"
            "大きく少ないときは、視線が取れずに行が抜けている）")

    # ---- 3. 有効率 ----
    gaze["valid"] = (is_valid(gaze["validity_left"]) | is_valid(gaze["validity_right"])) \
        & gaze["gaze_x"].between(0, SCREEN_W) & gaze["gaze_y"].between(0, SCREEN_H)
    key = ["trial_id", "phase"]
    valid = gaze.groupby(key)["valid"].sum().rename("valid_samples")
    w = windows.set_index(key).join(valid).fillna({"valid_samples": 0}).reset_index()
    w["valid_ratio"] = (w["valid_samples"] / (w["phase_duration_sec"] * SAMPLE_HZ)).clip(upper=1)
    print("\n  画面ごとの有効率（平均）:")
    for phase, name in PHASE_NAMES.items():
        sub = w[w["phase"] == phase]
        if len(sub):
            print(f"       {name:<8} {sub['valid_ratio'].mean():.1%}（最低 {sub['valid_ratio'].min():.1%}）")

    text = w[w["phase"] == "text"].copy()
    order = gaze[gaze["phase"] == "text"].groupby("trial_id")["computer_us"].min()
    text["t_start"] = text["trial_id"].map(order).fillna(text["start_computer_us"])
    text = text.sort_values("start_computer_us").reset_index(drop=True)
    text["trial_no"] = np.arange(1, len(text) + 1)
    low = text[text["valid_ratio"] < MIN_VALID_RATIO]
    ratio = len(low) / len(text)
    level = 2 if ratio > NG_TRIAL_RATIO else 1 if ratio > WARN_TRIAL_RATIO else 0
    rep.add(level, f"有効率 {MIN_VALID_RATIO:.0%} 未満の読書画面: {len(low)} / {len(text)}（{ratio:.1%}）"
                   "… これらは make_features.py で解析から外れます")
    # 連続して悪い区間（途中で取れなくなった）を探す
    bad = (text["valid_ratio"] < MIN_VALID_RATIO).to_numpy()
    runs, i = [], 0
    while i < len(bad):
        if bad[i]:
            j = i
            while j < len(bad) and bad[j]:
                j += 1
            if j - i >= 3:
                runs.append((text["trial_no"][i], text["trial_no"][j - 1]))
            i = j
        else:
            i += 1
    if runs:
        rep.add(2, "3試行以上続けて有効率が低い区間があります（姿勢が崩れた・アイトラッカーから外れたなど）: "
                   + ", ".join(f"{a}〜{b}問目" for a, b in runs))
    for seg, sub in text.groupby("recording_segment"):
        m = sub["valid_ratio"].mean()
        if m < MIN_VALID_RATIO + 0.1:
            rep.add(1, f"録画区間{seg} の読書画面の有効率が全体的に低めです（平均 {m:.1%}）")

    # ---- 4. 読書画面の注視 ----
    tg = gaze[(gaze["phase"] == "text") & gaze["valid"]
              & gaze["movement_type"].astype(str).str.casefold().eq("fixation")]
    fix = (tg.groupby(["trial_id", "movement_index"])
             .agg(x=("fixation_x", "first"), y=("fixation_y", "first"), seg=("recording_segment", "first"))
             .dropna().reset_index())
    if fix.empty:
        rep.add(2, "読書画面に注視（Fixation）がありません。Pro Lab の書き出しに Eye movement type の列があるか確認してください")
        text["n_fix"] = 0
        text["text_fix_ratio"] = np.nan
    else:
        lo = SCREEN_W / 2 - TEXT_WIDTH_PX / 2 - TEXT_MARGIN_PX
        hi = SCREEN_W / 2 + TEXT_WIDTH_PX / 2 + TEXT_MARGIN_PX
        fix["on_text_x"] = fix["x"].between(lo, hi)
        per = fix.groupby("trial_id").agg(n_fix=("x", "size"), text_fix_ratio=("on_text_x", "mean"))
        text = text.join(per, on="trial_id")
        text["n_fix"] = text["n_fix"].fillna(0).astype(int)
        few = text[(text["n_fix"] < MIN_TEXT_FIXATIONS) & (text["valid_ratio"] >= MIN_VALID_RATIO)]
        rep.add(1 if len(few) else 0,
                f"読書画面の注視の数: 中央値 {text['n_fix'].median():.0f} 回"
                + (f"（有効率は足りているのに注視が {MIN_TEXT_FIXATIONS} 回未満の試行が {len(few)} 個）" if len(few) else ""))
        on = fix["on_text_x"].mean()
        rep.add(1 if on < 0.9 else 0, f"読書画面の注視のうち本文欄の左右の範囲に入っている割合: {on:.1%}")

        # ---- 5. 1行目の位置 ----
        tops = {}
        for seg, sub in fix[fix["on_text_x"]].groupby("seg"):
            tops[seg] = line_top(sub["y"])
        shown = ", ".join(f"区間{k}: {v:.1f}" if v is not None else f"区間{k}: 推定不可" for k, v in tops.items())
        vals = [v for v in tops.values() if v is not None]
        spread = max(vals) - min(vals) if vals else 0
        rep.add(1 if spread >= WARN_LINE_SHIFT else 0,
                f"推定した1行目の上端 [px]: {shown}（録画区間の間の差 {spread:.1f} px）")

    # ---- 6. 瞳孔 ----
    pupil = pd.to_numeric(gaze["pupil_left_mm"], errors="coerce").gt(0) \
        | pd.to_numeric(gaze["pupil_right_mm"], errors="coerce").gt(0)
    pr = pupil[gaze["valid"]].mean() if gaze["valid"].any() else 0
    rep.add(1 if pr < 0.5 else 0, f"有効な視線のうち瞳孔径が記録されている割合: {pr:.1%}")

    # ---- 図 ----
    plot(text, fix, gaze, pid, day, out)
    text[["trial_no", "trial_id", "recording_segment", "phase_duration_sec", "sample_count",
          "valid_samples", "valid_ratio", "n_fix", "text_fix_ratio"]].to_csv(
        out / "quality_trials.csv", index=False, encoding="utf-8-sig")

    verdict = {0: "問題なし", 1: "注意あり（内容を確認してください）", 2: "要確認（図と表を見て原因を確認してください）"}[rep.worst]
    print(f"\n===== 判定: {verdict} =====")
    print(f"図と表: {out}")
    (out / "quality_summary.txt").write_text(
        f"{pid} {day}日目\n" + "\n".join(rep.lines) + f"\n判定: {verdict}\n", encoding="utf-8")


def plot(text, fix, gaze, pid, day, out):
    setup_font()
    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.3])

    ax = fig.add_subplot(gs[0, :])
    colors = np.where(text["valid_ratio"] < MIN_VALID_RATIO, "#C44E52", "#4C72B0")
    ax.bar(text["trial_no"], text["valid_ratio"], color=colors, width=0.9)
    ax.axhline(MIN_VALID_RATIO, color="gray", ls="--", lw=1)
    for seg, sub in text.groupby("recording_segment"):
        ax.axvline(sub["trial_no"].min() - 0.5, color="black", lw=0.6)
        ax.text(sub["trial_no"].min(), 1.03, f"区間{seg}", fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_xlim(0.5, len(text) + 0.5)
    ax.set_xlabel("問題の順番")
    ax.set_ylabel("読書画面の有効率")
    ax.set_title(f"{pid} {day}日目: 読書画面ごとの視線の有効率（赤 = {MIN_VALID_RATIO:.0%} 未満で解析から外れる）", fontsize=10)

    ax = fig.add_subplot(gs[1, 0])
    if not fix.empty:
        ax.hist2d(fix["x"], fix["y"], bins=[96, 54], range=[[0, SCREEN_W], [0, SCREEN_H]], cmap="Blues", cmin=1)
        lo = SCREEN_W / 2 - TEXT_WIDTH_PX / 2
        ax.add_patch(plt.Rectangle((lo, 0), TEXT_WIDTH_PX, SCREEN_H, fill=False, ec="#C44E52", lw=1, ls="--"))
    ax.set_xlim(0, SCREEN_W)
    ax.set_ylim(SCREEN_H, 0)
    ax.set_aspect("equal")
    ax.set_title("読書画面の注視点の分布（赤枠 = 本文欄の左右の範囲）", fontsize=10)

    ax = fig.add_subplot(gs[1, 1])
    if not fix.empty:
        for seg, sub in fix[fix["on_text_x"]].groupby("seg"):
            ax.hist(sub["y"], bins=np.arange(0, SCREEN_H, 4), histtype="step", lw=1, label=f"区間{seg}")
        ax.legend(fontsize=8)
    ax.set_xlim(0, 700)
    ax.set_xlabel("注視点の y 座標 [px]")
    ax.set_title("注視点の y の分布（行ごとに山ができ、区間の間で山がそろっていればOK）", fontsize=10)

    fig.tight_layout()
    fig.savefig(out / "quality_report.png", dpi=110)
    plt.close(fig)


def choose_folder():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    base = Path(__file__).resolve().parent / "results"
    path = filedialog.askdirectory(parent=root, title="チェックする日フォルダを選択（例 results/P003/two_day/day1）",
                                   initialdir=base if base.is_dir() else None)
    root.destroy()
    return Path(path) if path else None


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else choose_folder()
    if folder is None:
        sys.exit("フォルダが選ばれなかったので終了しました。")
    check(folder.resolve())
