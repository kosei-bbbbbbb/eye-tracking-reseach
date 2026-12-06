"""同期済みの視線から、画面別・試行別の特徴量を作る。

実行ボタン（引数なし）で動かすと、results 以下にある同期済みの日フォルダ
（sync/phase_windows.csv と sync/synced_gaze_samples.csv があるもの）をすべて集めて処理し、
results/features に出力する。1日目と2日目、複数の参加者をまとめて1つの表にする。

出力
  phase_summary.csv   画面（読書・問題前自信度・問題・問題後アンケート）ごとの特徴量
  trial_features.csv  1試行1行。行動ログ + 読書画面の特徴量(text_) + 打ち切り + 状態ラベル
                      + 標準化値（z_: 参加者×日ごと、zc_: 参加者×日×難易度ごと）
  label_summary.csv   参加者・日・難易度ごとの件数

改修点（元のプログラムからの変更）
  - 状態ラベル state_label を「参加者×日ごとの問題前自信度の平均」を閾値にする方式に変更。
    元の固定閾値（4以上/2以下、3は other）のラベルは state_label_fixed として残す。
    比較用に state_label_fixed13（4・5 が高い、1〜3 が低い）と
    state_label_hybrid（1・2 は低い、4・5 は高い、3 だけ参加者×日の平均で決める）も出力する。
  - 読書画面に「行」に関する特徴量を追加（注視した行の割合、最後の行まで読んだか、
    読み返しの割合、最後の行に着くまでの時間の割合、本文の外への注視の割合など）。
  - 参加者×日×難易度ごとの z 得点（zc_）を追加。
  - ドリフト補正: text_layout.csv（measure_text_layout.py で測った本文の位置）があれば、
    画面ごとに視線の上下のずれを推定して補正し、実際のレイアウトに合わせて行番号を決める。
    無ければ従来の方法（録画区間ごとに行の位置を推定）で計算する。
  - ドリフト補正では、上下にずらすだけでなく、画面の中での時間変化・左右の傾き・上下の伸び縮みも
    画面ごとに推定して補正する（DRIFT_REFINE）。
  - EXCLUDED_DAYS に書いた日（キャリブレーション不良など）は自動探索から除外する。
  - 読書画面の注視は、本文の範囲（横・縦）に最初に入ってから最後に出るまでに絞ってから
    行・逆行の特徴量を計算する（画面切り替え直後に前の画面のボタン位置に残った注視や、
    読み終わってボタンへ向かう注視を、逆行や改行として数えないため）。
"""
import argparse
import csv
import math
import re
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import fmean, pstdev, pvariance
from tempfile import TemporaryDirectory

from sync_tobii_multi import KEY, PHASES, csv_rows, finite, identity, writer

SCRIPT_DIR = Path(__file__).resolve().parent

# ===== 設定 =====
RESULTS_DIR = SCRIPT_DIR / "results"      # 実験アプリと同じ保存先
DEFAULT_OUT = RESULTS_DIR / "features"    # 特徴量の出力先
SAMPLE_HZ = 60                            # アイトラッカーのサンプリング周波数
MIN_VALID_RATIO = 0.8                     # 有効な視線の割合がこれ未満の画面は low_valid_gaze
LINE_PITCH_PX = 54                        # 実測値（measure_text_layout.py）。実験アプリの設定値は60だが実際の表示は54
REGRESSION_MIN_PX = 32                    # 同じ行で1文字分（READING_FONT_PX）以上左へ戻ったら逆行
FONT_PX = 32                              # 実験アプリの READING_FONT_PX
TEXT_WIDTH_PX = 1720                      # 実験アプリの READING_MAX_WIDTH_PX（本文欄は画面中央）
CHARS_PER_LINE = 52                       # 全角で1行に入る文字数（(1720 - 余白) / 32）
TEXT_MARGIN_PX = 40                       # 本文欄の左右に許す誤差
FIRST_LINE_MIN_SHARE = 0.25               # 最も注視の多い行の25%以上の注視がある行を「本文の行」とみなす
# 相対的な動きによる行の判定（行番号を使わないので、視線全体のずれやドリフトの影響を受けない）
REL_LINE_UP_PX = 0.75 * LINE_PITCH_PX     # 1つ前の注視からこれ以上「上」に動いたら、前の行に戻ったとみなす（45px）
RETURN_SWEEP_MIN_DX = 600                 # これ以上「左」に動き、上には動いていなければ、改行（次の行の頭へ）とみなす
NOISE_WARN_PX = 25                        # 行内の注視間の縦方向のばらつき（MAD）がこれ以上なら注意を表示
# ドリフト補正（measure_text_layout.py で測った本文の位置を使い、画面ごとに視線の上下のずれを補正する）
TEXT_LAYOUT_PATH = SCRIPT_DIR / "text_layout.csv"   # 無ければ従来の方法（録画区間ごとに行の位置を推定）に戻る
TEXT_PADDING_PX = 17                      # 本文欄の枠線＋内側の余白（1文字目の左端から本文欄の端まで）
DRIFT_MAX_SHIFT_LINES = 2.5               # 視線のずれを探す範囲（行数）
DRIFT_MIN_FIXATIONS = 8                   # ずれの推定に必要な本文内の注視の数
# 隣の行と取り違える割合の推定値（補正後の縦方向のばらつきから計算）の上限。
# 行の割り当てが少し違っても値が変わりにくい特徴量（読んだ行の割合など）は緩い基準、
# 1回の取り違えが「前の行に戻った」と数えられてしまう特徴量（逆行・読み返し）は厳しい基準にする。
LINE_ERR_MAX_ROBUST = 0.10
LINE_ERR_MAX_STRICT = 0.05
LINE_FEATURES_STRICT = ("text_line_regressions_per_line", "text_reread_fixation_ratio")
DRIFT_MIN_RESID = 5                       # ばらつきの推定に必要な本文内の注視の数
# 画面の中で変わるずれの補正（上下にずらすだけの補正のあとに行う）
#   画面を読んでいる間の時間による変化、左右の位置による傾き、上下の伸び縮みも、画面ごとに推定する。
#   どれも行をまたいでなめらかに変わるずれなので、本物の「前の行に戻る」動き（1行分の飛び）は消さない。
DRIFT_REFINE = True                       # False にすると上下にずらすだけの補正に戻る（比較用）
DRIFT_REFINE_MIN_FIXATIONS = 15           # この補正に必要な本文内の注視の数（少ない画面はずらすだけ）
DRIFT_MAX_CHANGE_LINES = 1.0              # 画面の中での時間変化・左右の傾きの上限（端から端までの変化、行数）
DRIFT_MAX_STRETCH = 0.15                  # 上下の伸び縮みの上限（行の間隔に対する割合）
# 解析から除外する日（参加者ID, 日フォルダ名）: 理由。--session で直接指定した場合は除外しない
EXCLUDED_DAYS = {("P003", "day1"): "キャリブレーション不良"}
# 参加者×日ごと（z_）と参加者×日×難易度ごと（zc_）に標準化（z得点）する列。
# 瞳孔径などは人や日によって基準値が違うため。難易度ごとの標準化は、
# 「難しい文章ほどゆっくり読む」といった難易度の影響を取り除くため。
Z_COLUMNS = (
    "reading_time_sec", "answer_time_sec",
    "text_fixation_mean_ms", "text_fixation_sd_ms", "text_fixations_per_sec",
    "text_regression_rate", "text_forward_saccade_mean_px", "text_pupil_mean_mm",
    "text_time_per_char_ms", "text_fixations_per_char", "text_line_regressions_per_line",
    "text_line_coverage", "text_reread_fixation_ratio", "text_first_pass_ratio",
    "text_off_text_fixation_ratio",
    "text_rel_line_regressions_per_line", "text_rel_line_regression_rate", "text_rel_line_returns_per_line",
)

TIMEOUT_RE = re.compile(r"TEXT_\d+_TIMEOUT")
LABELS = ("overconfidence", "non_understanding", "appropriate_understanding",
          "low_confidence_correct", "other")


def check_trial(trial):
    confidence = int(trial["pre_question_confidence"])
    correct = int(trial["correct"])
    if correct not in (0, 1) or confidence not in range(1, 6):
        raise ValueError(f"試行{trial['trial_id']}: 正誤または問題前自信度が不正です。")
    return confidence, correct


def classify(trial, threshold):
    """正誤 × 問題前の自信度で状態ラベルを付ける。

    自信度が threshold（その参加者×日の平均）より大きければ「高い」、以下なら「低い」。
    threshold が None（その日の自信度がすべて同じ値）のときは高・低に分けられないので other。
    """
    confidence, correct = check_trial(trial)
    if threshold is None:
        return "other"
    high = confidence > threshold
    if correct:
        return "appropriate_understanding" if high else "low_confidence_correct"
    return "overconfidence" if high else "non_understanding"


def label_from_high(high, correct):
    if correct:
        return "appropriate_understanding" if high else "low_confidence_correct"
    return "overconfidence" if high else "non_understanding"


def classify_fixed13(trial):
    """固定閾値: 4・5 が高い、1〜3 が低い。"""
    confidence, correct = check_trial(trial)
    return label_from_high(confidence >= 4, correct)


def classify_hybrid(trial, threshold):
    """1・2 は低い、4・5 は高いに固定し、3（どちらともいえない）だけ参加者×日の平均で決める。

    3 は、その日の平均より「小さい」なら高い（その人にとっては自信がある側）、平均以上なら低い。
    threshold が None（その日の自信度がすべて同じ値）のときは、3 を低いとみなす。
    """
    confidence, correct = check_trial(trial)
    if confidence == 3:
        high = threshold is not None and 3 > threshold
    else:
        high = confidence >= 4
    return label_from_high(high, correct)


def classify_fixed(trial):
    """元の固定閾値のラベル（4以上が高い、2以下が低い、3は other）。比較用に残す。"""
    confidence, correct = check_trial(trial)
    if correct:
        if confidence >= 4:
            return "appropriate_understanding"
        if confidence <= 2:
            return "low_confidence_correct"
    elif confidence >= 4:
        return "overconfidence"
    elif confidence <= 2:
        return "non_understanding"
    return "other"


def confidence_threshold(behavior):
    """その日の問題前自信度の平均。全試行が同じ値なら None。"""
    values = [int(row["pre_question_confidence"]) for row in behavior]
    return fmean(values) if len(set(values)) > 1 else None


def valid_eye(value):
    return str(value or "").strip().casefold() in ("valid", "0", "0.0")


def reading_path(fixations):
    """注視の並びから、横書きの文章を読む動きの特徴量を計算する。

    隣り合う注視の移動を次のように分ける（座標は画面のピクセル）。
      - 縦に半行以上動き、下の行の左側へ移った    → 改行（line_returns）
      - 縦に半行以上上へ動いた                    → 前の行への逆行（line_regressions）
      - 同じ行で REGRESSION_MIN_PX 以上左へ戻った → 行内の逆行（within_line_regressions）
      - 同じ行で右へ進んだ                        → 順方向のサッカード
    """
    transitions = within = upward = returns = 0
    forward = []
    for a, b in zip(fixations, fixations[1:]):
        dx, dy = b["x"] - a["x"], b["y"] - a["y"]
        transitions += 1
        if abs(dy) >= REL_LINE_UP_PX:
            if dy > 0 and dx < 0:
                returns += 1
            elif dy < 0:
                upward += 1
        elif dx <= -REGRESSION_MIN_PX:
            within += 1
        elif dx > 0:
            forward.append(dx)
    return {
        "fixation_transitions": transitions,
        "within_line_regressions": within,
        "line_regressions": upward,
        "line_returns": returns,
        "regression_rate": (within + upward) / transitions if transitions else None,
        "forward_saccade_mean_px": fmean(forward) if forward else None,
    }


def metrics(samples, trial, window, hz, threshold):
    """1画面分の特徴量と、時間順の注視のリスト（行の特徴量の計算に使う）を返す。"""
    duration = float(window["phase_duration_sec"])
    width, height = float(trial["screen_width"]), float(trial["screen_height"])
    expected = hz * duration
    start, end = int(window["start_computer_us"]), int(window["end_computer_us"])
    period_us = 1_000_000 / hz
    valid_count = classified = 0
    fixations = {}
    saccades = set()
    pupil = []
    previous = None
    for i, row in enumerate(samples):
        stamp = int(row["computer_us"])
        if not start - 1 <= stamp <= end or (previous is not None and stamp <= previous):
            raise ValueError("同期済みの視線時刻が画面区間外にあるか、逆行しています。")
        previous = stamp
        x, y = finite(row["gaze_x"]), finite(row["gaze_y"])
        left, right = valid_eye(row["validity_left"]), valid_eye(row["validity_right"])
        has_validity = bool(row["validity_left"] or row["validity_right"])
        eye_ok = left or right or not has_validity
        gaze_ok = eye_ok and x is not None and y is not None and 0 <= x < width and 0 <= y < height
        valid_count += gaze_ok

        diameters = [v for v, ok in ((finite(row["pupil_left_mm"]), left),
                                     (finite(row["pupil_right_mm"]), right)) if ok and v is not None and v > 0]
        if diameters:
            pupil.append(fmean(diameters))

        movement, index = (row["movement_type"] or "").strip().casefold(), row["movement_index"]
        if not gaze_ok or not index or movement not in ("fixation", "saccade"):
            continue
        classified += 1
        if movement == "saccade":
            saccades.add(index)
            continue
        following = int(samples[i + 1]["computer_us"]) if i + 1 < len(samples) else end
        dwell = max(0, min(following - stamp, end - stamp, 1.5 * period_us)) / 1000
        fixation = fixations.setdefault(index, {
            "start": stamp, "dwell": 0.0, "xs": [], "ys": [],
            "fx": finite(row["fixation_x"]), "fy": finite(row["fixation_y"]),
        })
        fixation["dwell"] += dwell
        fixation["xs"].append(x)
        fixation["ys"].append(y)

    # 注視ごとの位置は Tobii の fixation point、なければ視線座標の平均を使う。
    ordered = sorted(fixations.values(), key=lambda f: f["start"])
    for f in ordered:
        f["x"] = f["fx"] if f["fx"] is not None else fmean(f["xs"])
        f["y"] = f["fy"] if f["fy"] is not None else fmean(f["ys"])
    durations = [f["dwell"] for f in ordered]

    n = len(samples)
    valid_expected = valid_count / expected if expected else None
    observed = valid_count / n if n else None
    if not n:
        flag = "no_samples"
    elif valid_expected < threshold or observed < threshold:
        flag = "low_valid_gaze"
    elif not classified:
        flag = "movement_unavailable"
    else:
        flag = "ok"

    has_movement = bool(classified)
    first = ordered[0] if ordered else None
    result = {
        "eye_samples": n,
        "valid_gaze_samples": valid_count,
        "observed_valid_gaze_ratio": observed,
        "expected_samples": expected,
        "valid_expected_ratio": valid_expected,
        "quality_flag": flag,
        "movement_classified_samples": classified,
        "fixation_count": len(ordered) if has_movement else None,
        "fixations_per_sec": len(ordered) / duration if has_movement and duration else None,
        "fixation_total_ms": sum(durations) if has_movement else None,
        "fixation_mean_ms": fmean(durations) if durations else None,
        "fixation_sd_ms": pstdev(durations) if len(durations) > 1 else None,
        "fixation_max_ms": max(durations) if durations else None,
        "first_fixation_x": first["x"] if first else None,
        "first_fixation_y": first["y"] if first else None,
        "first_fixation_sample_sec": (first["start"] - start) / 1_000_000 if first else None,
        "saccade_count": len(saccades) if has_movement else None,
        "pupil_samples": len(pupil),
        "pupil_mean_mm": fmean(pupil) if pupil else None,
        "pupil_variance_mm2": pvariance(pupil) if len(pupil) > 1 else None,
    }
    path = reading_path(ordered)
    if not has_movement:
        path = dict.fromkeys(path)
    result.update(path)
    return result, (ordered if has_movement else [])


# ===== 行の特徴量 =====
# 行の位置はログに無いので、注視点の y 座標から推定する。
#   1. 行の高さは LINE_PITCH_PX で固定なので、注視点の y は60pxごとに山ができる。
#      録画区間（＝キャリブレーション）ごとに、その周期の位相から行の境界を求める。
#   2. どの行が1行目かは、「各試行の最初の注視はほぼ1行目」という性質から決める。
def text_x_range(trial):
    center = float(trial["screen_width"]) / 2
    return center - TEXT_WIDTH_PX / 2 - TEXT_MARGIN_PX, center + TEXT_WIDTH_PX / 2 + TEXT_MARGIN_PX


def line_phase(ys):
    """y 座標の60px周期の位相から、行の境界のずれ（0〜LINE_PITCH_PX）を求める。"""
    if not ys:
        return 0.0
    w = 2 * math.pi / LINE_PITCH_PX
    c = sum(math.cos(w * y) for y in ys)
    s = sum(math.sin(w * y) for y in ys)
    center = math.atan2(s, c) / w            # 行の中央が並ぶ位置（mod 60）
    return (center - LINE_PITCH_PX / 2) % LINE_PITCH_PX


def add_line_features(trial_rows, text_fixations, layouts=None):
    """1日分の試行に、行に関する特徴量を追加する。

    text_layout.csv があれば、画面ごとに視線の上下のずれを補正して行番号を決める（ドリフト補正）。
    無ければ従来どおり、録画区間ごとに行の境界を推定する。
    """
    by_segment = defaultdict(list)
    for row in trial_rows:
        by_segment[row["recording_segment"]].append(row)
    for rows in by_segment.values():
        if layouts is not None and all(r["trial_id"] in layouts for r in rows):
            add_line_features_layout(rows, text_fixations, layouts)
        else:
            if layouts is not None:
                missing = sorted(r["trial_id"] for r in rows if r["trial_id"] not in layouts)
                print(f"  ！注意: text_layout.csv に無い問題ID（{', '.join(missing[:5])} など）があるため、"
                      "この録画区間は従来の方法で行を推定します。")
            add_line_features_phase(rows, text_fixations)


def add_line_features_phase(rows, text_fixations):
    """従来の方法: 録画区間ごとに、y 座標の60px周期の位相から行の境界を推定する。"""
    ys = []
    for row in rows:
        lo, hi = text_x_range(row)
        ys += [f["y"] for f in text_fixations[row["trial_id"]] if lo <= f["x"] <= hi]
    phase = line_phase(ys)
    # 1行目 = 注視が多く集まっている行のうち一番上の行。
    # （文章画面に切り替わった直後は、視線が前の画面のボタンの位置に残っていることがあるので、
    #   「各試行の最初の注視」は1行目の手がかりにならない）
    bins = Counter(math.floor((y - phase) / LINE_PITCH_PX) for y in ys)
    busiest = max(bins.values()) if bins else 0
    dense = [b for b, n in bins.items() if n >= FIRST_LINE_MIN_SHARE * busiest]
    first_bin = min(dense) if dense else None
    for row in rows:
        n_lines = max(1, math.ceil(float(row["length"]) / CHARS_PER_LINE))
        lo, hi = text_x_range(row)
        if first_bin is None:
            line_of, line_top = None, None
        else:
            line_of = lambda f, p=phase, b=first_bin: math.floor((f["y"] - p) / LINE_PITCH_PX) - b
            line_top = phase + first_bin * LINE_PITCH_PX
        # 本文の縦の範囲（推定した1行目の上から、行数の推定に1行の余裕を足した下まで。前後に半行の余裕）
        if line_top is None:
            y_lo = y_hi = None
        else:
            y_lo = line_top - LINE_PITCH_PX / 2
            y_hi = line_top + (n_lines + 1) * LINE_PITCH_PX + LINE_PITCH_PX / 2
        trimmed, extra = apply_trimmed_features(row, text_fixations[row["trial_id"]], lo, hi, y_lo, y_hi)
        # 行数は推定なので1行の余裕を持たせる（max_line=n_lines）
        feats = line_features(row, trimmed, line_of, n_lines, lo, hi,
                              line_top, max_line=n_lines, y_lo=y_lo, y_hi=y_hi)
        feats.update(extra)
        feats["text_line_method"] = "phase"
        row["_dy_forward"] = feats.pop("_dy_forward")
        row.update(feats)


# ===== ドリフト補正 =====
# 本文の位置（1行目の上端・行の間隔・行数）は text_layout.csv で分かっているので固定し、
# 視線の方を画面ごとに上下へずらして、注視が行の中心に一番よく重なるずらし量を探す。
# 本文の外（1行目より上・最終行より下）に出る注視には罰則を与えるので、
# 1行目と最終行の両方に注視があれば「1行まるごとずれた位置」と取り違えない。
def load_text_layout(path):
    """measure_text_layout.py の出力（text_layout.csv）を問題IDごとの辞書にする。無ければ None。"""
    if path is None or not Path(path).is_file():
        return None
    layouts = {}
    for row in csv_rows(Path(path)):
        layouts[row["id"].strip()] = {
            "first_char_x": float(row["first_char_x"]),
            "first_line_top": float(row["first_line_top"]),
            "line_pitch": float(row["line_pitch"] or LINE_PITCH_PX),   # 1行だけの文章は空欄
            "glyph_height": float(row["glyph_height"]),
            "n_lines": int(row["n_lines"]),
        }
    return layouts


def layout_geometry(layout):
    """(1行目の中心, 行の間隔, 行数, 本文の左端, 本文の右端) を返す。"""
    pitch = layout["line_pitch"]
    # 1行のうち文字が描かれるのは上の glyph_height だけなので、その中心を行の中心とする
    center0 = layout["first_line_top"] + layout["glyph_height"] / 2
    lo = layout["first_char_x"] - TEXT_MARGIN_PX
    hi = layout["first_char_x"] + TEXT_WIDTH_PX - 2 * TEXT_PADDING_PX + TEXT_MARGIN_PX
    return center0, pitch, layout["n_lines"], lo, hi


def drift_loss(ys, shift, center0, pitch, n_lines):
    """ずらし量 shift のときの、注視と一番近い行の中心との距離の平均（本文の外は罰則つき）。"""
    total = 0.0
    for y in ys:
        yc = y - shift
        k = round((yc - center0) / pitch)
        inside = 0 <= k < n_lines
        k = min(max(k, 0), n_lines - 1)
        d = abs(yc - (center0 + k * pitch))
        if not inside:
            d = max(d, pitch)
        total += min(d, 2 * pitch)       # 極端な外れ値の影響は頭打ちにする
    return total / len(ys)


def _folded_median(sigma, pitch):
    """縦の誤差が正規分布 N(0, sigma) のとき、「一番近い行の中心からの差」の絶対値の中央値。

    誤差が半行を超えると隣の行に割り当てられるので、観測できる差は行の間隔で折り返される。
    """
    def cdf(a):     # P(|折り返した差| <= a)
        total = 0.0
        for k in range(-20, 21):
            c = k * pitch
            total += 0.5 * (math.erf((c + a) / (sigma * math.sqrt(2))) - math.erf((c - a) / (sigma * math.sqrt(2))))
        return total
    lo, hi = 0.0, pitch / 2
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) < 0.5 else (lo, mid)
    return (lo + hi) / 2


def estimate_vertical_sd(median_abs, pitch):
    """観測した「行の中心からの差」の中央値から、折り返しを考慮して縦の誤差の標準偏差を逆算する。

    誤差がとても大きいと差は一様分布（中央値 = 1/4行）に近づき、それ以上は区別できないので inf を返す。
    """
    if median_abs >= _folded_median(pitch * 2, pitch):
        return math.inf
    lo, hi = 0.01, pitch * 2
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _folded_median(mid, pitch) < median_abs else (lo, mid)
    return (lo + hi) / 2


def fit_drift(ys, center0, pitch, n_lines, around=0.0, half_range=None):
    """視線の上下のずれ dy（補正後の y = y - dy）を1px刻みで探す。

    返り値: (dy, hit_rate, ambiguous, resid_sd, err_rate)
      hit_rate  補正後に行の中心から1/4行以内に入った注視の割合（参考値）
      ambiguous 1行目か最終行に注視がない（1行ずれた位置と区別できない）
      resid_sd  縦の誤差の標準偏差の推定値（行の間隔での折り返しを考慮して逆算）
      err_rate  縦の誤差が正規分布に従うとしたときの、隣の行と取り違える割合の推定値
                （誤差が半行を超える確率）。注視が少なくて計算できなければ None
    """
    if half_range is None:
        half_range = DRIFT_MAX_SHIFT_LINES * pitch
    steps = int(half_range)
    best = None
    for i in range(-steps, steps + 1):
        key = (round(drift_loss(ys, around + i, center0, pitch, n_lines), 9), abs(i))
        if best is None or key < best[0]:
            best = (key, around + i)    # 同じくらい良ければ around に近い方
    dy = best[1]
    lines = [(y, round((y - dy - center0) / pitch)) for y in ys]
    inside = [(y, k) for y, k in lines if 0 <= k < n_lines]
    hit = sum(abs(y - dy - (center0 + k * pitch)) <= pitch / 4 for y, k in inside) / len(ys)
    seen = {k for _, k in inside}
    resid = sorted(abs(y - dy - (center0 + k * pitch)) for y, k in inside)
    if len(resid) >= DRIFT_MIN_RESID:
        resid_sd = estimate_vertical_sd(resid[len(resid) // 2], pitch)
        err_rate = 1.0 if math.isinf(resid_sd) else math.erfc(pitch / 2 / max(resid_sd, 1e-6) / math.sqrt(2))
    else:
        resid_sd = err_rate = None
    return dy, hit, not (0 in seen and n_lines - 1 in seen), resid_sd, err_rate


def _solve(a, b):
    """小さな連立一次方程式 a x = b をガウスの消去法で解く。解けなければ None。"""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[piv][c]) < 1e-9:
            return None
        m[c], m[piv] = m[piv], m[c]
        for r in range(n):
            if r != c:
                f = m[r][c] / m[c][c]
                for k in range(c, n + 1):
                    m[r][k] -= f * m[c][k]
    return [m[i][n] / m[i][i] for i in range(n)]


class DriftModel:
    """画面の中のずれのモデル。

    注視の y = 行の中心（center0 + k×pitch） + a + bt×(時間) + cx×(横位置) + s×pitch×(行の位置)
      時間・横位置・行の位置は、画面の中で -1〜+1（行の位置は中央の行が0）になるように正規化する。
    """

    def __init__(self, dy, center0, pitch, n_lines, fixations=(), lo=0.0, hi=1.0):
        self.a, self.bt, self.cx, self.s = float(dy), 0.0, 0.0, 0.0
        self.center0, self.pitch, self.n_lines = center0, pitch, n_lines
        starts = [f["start"] for f in fixations] or [0]
        self.t0, self.tspan = min(starts), max(max(starts) - min(starts), 1)
        self.xm, self.xw = (lo + hi) / 2, max((hi - lo) / 2, 1.0)
        self.kmid = (n_lines - 1) / 2

    def _tx(self, f):
        return (f["start"] - self.t0) / self.tspan * 2 - 1, (f["x"] - self.xm) / self.xw

    def shift(self, f):
        tn, xn = self._tx(f)
        return self.a + self.bt * tn + self.cx * xn

    def line(self, f):
        """注視の行番号（0始まり、本文の外もそのまま返す）。"""
        p = self.pitch
        return round((f["y"] - self.shift(f) - self.center0 + self.s * p * self.kmid) / (p * (1 + self.s)))

    def resid(self, f, k=None):
        k = self.line(f) if k is None else k
        return f["y"] - (self.center0 + k * self.pitch + self.shift(f) + self.s * self.pitch * (k - self.kmid))

    def refine(self, fixations, lo, hi):
        """上下にずらすだけの補正を出発点に、時間変化・傾き・伸び縮みを足す。うまくいかなければ False。"""
        pts = [f for f in fixations if lo <= f["x"] <= hi]
        if len(pts) < DRIFT_REFINE_MIN_FIXATIONS:
            return False
        a0, p = self.a, self.pitch
        cap = DRIFT_MAX_CHANGE_LINES * p / 2          # 係数は端から中央までの変化なので半分
        for _ in range(6):
            rows, targets = [], []
            for f in pts:
                k = self.line(f)
                if 0 <= k < self.n_lines and abs(self.resid(f, k)) < p / 2:
                    tn, xn = self._tx(f)
                    rows.append([1.0, tn, xn, p * (k - self.kmid)])
                    targets.append(f["y"] - self.center0 - k * p)
            if len(rows) < DRIFT_REFINE_MIN_FIXATIONS:
                return False
            ata = [[sum(r[i] * r[j] for r in rows) for j in range(4)] for i in range(4)]
            atb = [sum(r[i] * t for r, t in zip(rows, targets)) for i in range(4)]
            sol = _solve(ata, atb)
            if sol is None:
                return False
            a, bt, cx, s = sol
            # 1行まるごとずれた位置に移らないよう、全体のずれは出発点から半行以内に制限する
            self.a = min(max(a, a0 - p / 2), a0 + p / 2)
            self.bt = min(max(bt, -cap), cap)
            self.cx = min(max(cx, -cap), cap)
            self.s = min(max(s, -DRIFT_MAX_STRETCH), DRIFT_MAX_STRETCH)
        return True

    def residual_sd(self, fixations, lo, hi):
        """本文の行に割り当てた注視の、行の中心からの差から、縦の誤差の標準偏差を推定する。"""
        res = sorted(abs(self.resid(f)) for f in fixations
                     if lo <= f["x"] <= hi and 0 <= self.line(f) < self.n_lines)
        if len(res) < DRIFT_MIN_RESID:
            return None
        return estimate_vertical_sd(res[len(res) // 2], self.pitch)


def err_from_sd(sd, pitch):
    """縦の誤差の標準偏差から、隣の行と取り違える割合（誤差が半行を超える確率）を求める。"""
    if sd is None:
        return None
    return 1.0 if math.isinf(sd) else math.erfc(pitch / 2 / max(sd, 1e-6) / math.sqrt(2))


def add_line_features_layout(rows, text_fixations, layouts):
    """ドリフト補正: 画面ごとに視線のずれを推定し、実際のレイアウトで行番号を決める。

    1. 画面ごとに、視線を上下にずらす量を探す（fit_drift）。
    2. 1行目か最終行に注視がない画面は、同じ録画区間のほかの画面のずれの近くで探し直す。
    3. DRIFT_REFINE なら、そのずれを出発点に、画面の中での時間変化・左右の傾き・上下の伸び縮みも推定する。
    4. 補正後に残った縦のばらつきから、隣の行と取り違える割合を見積もり、基準を超えた画面は欠損値にする。
    """
    fits = {}
    for row in rows:
        tid = row["trial_id"]
        center0, pitch, n_lines, lo, hi = layout_geometry(layouts[tid])
        ys = [f["y"] for f in text_fixations[tid] if lo <= f["x"] <= hi]
        fits[tid] = fit_drift(ys, center0, pitch, n_lines) if len(ys) >= DRIFT_MIN_FIXATIONS else None
    # 1行目と最終行の両方に注視があり、当てはまりも良い画面のずれの中央値を、この録画区間の基準にする
    good = sorted(f[0] for f in fits.values()
                  if f is not None and not f[2] and f[4] is not None and f[4] <= LINE_ERR_MAX_ROBUST)
    ref = good[len(good) // 2] if good else None

    # 画面ごとに補正の結果を決める
    results = {}
    for row in rows:
        tid = row["trial_id"]
        fixations = text_fixations[tid]
        center0, pitch, n_lines, lo, hi = layout_geometry(layouts[tid])
        fit = fits[tid]
        res = {"reasons": [], "ref_used": 0, "dy": None, "hit": None, "model": None,
               "sd_const": None, "sd": None, "refined": 0}
        if fit is None:
            res["reasons"].append("本文内の注視が少ない")
        else:
            dy, hit, ambiguous, sd_const, _ = fit
            if ambiguous:
                if ref is None:
                    res["reasons"].append("1行目か最終行に注視がなく、同じ録画区間に基準となる画面もない")
                else:
                    # 時間切れなどで最終行まで読んでいないと、1行ずれた位置と区別できない。
                    # 同じ録画区間の他の画面のずれの近く（±半行）に限って探し直す
                    ys = [f["y"] for f in fixations if lo <= f["x"] <= hi]
                    dy, hit, _, sd_const, _ = fit_drift(ys, center0, pitch, n_lines, around=ref, half_range=pitch / 2)
                    res["ref_used"] = 1
            model = DriftModel(dy, center0, pitch, n_lines, [f for f in fixations if lo <= f["x"] <= hi], lo, hi)
            sd = sd_const
            if DRIFT_REFINE and model.refine(fixations, lo, hi):
                sd_ref = model.residual_sd(fixations, lo, hi)
                if sd_ref is not None and (sd_const is None or sd_ref < sd_const):
                    sd, res["refined"] = sd_ref, 1
                else:   # 良くならなければ、上下にずらすだけの補正に戻す
                    model = DriftModel(dy, center0, pitch, n_lines, [f for f in fixations if lo <= f["x"] <= hi], lo, hi)
            res.update(dy=dy, hit=hit, model=model, sd_const=sd_const, sd=sd)
        results[tid] = res

    # 縦方向の精度はキャリブレーション（録画区間）で決まるので、区間全体の推定も使う。
    # 1画面の注視は数十個しかなく、画面ごとの推定は偶然小さく出ることがあるため、
    # 画面ごとと区間全体の取り違え割合のうち大きい方で判定する
    sds = sorted(r["sd"] for r in results.values() if r["sd"] is not None)
    seg_sd = sds[len(sds) // 2] if sds else None
    seg_err = err_from_sd(seg_sd, LINE_PITCH_PX)

    for row in rows:
        tid = row["trial_id"]
        fixations = text_fixations[tid]
        center0, pitch, n_lines, lo, hi = layout_geometry(layouts[tid])
        r = results[tid]
        reasons, dy, model = r["reasons"], r["dy"], r["model"]
        err_rate = err_from_sd(r["sd"], pitch)
        if model is not None:
            if err_rate is not None and seg_err is not None:
                err_rate = max(err_rate, seg_err)
            if err_rate is None:
                reasons.append("縦方向のばらつきを推定できない")
            elif err_rate > LINE_ERR_MAX_ROBUST:
                reasons.append(f"隣の行と取り違える割合が{LINE_ERR_MAX_ROBUST:.0%}超")
        line_of = None if reasons else model.line      # 要確認の画面は、行番号を使う特徴量を欠損値にする
        line_top = layouts[tid]["first_line_top"] + dy if dy is not None else None
        # 本文の縦の範囲（視線の座標で。ずれが推定できなければ区間の基準、それも無ければ補正なし）。前後に半行の余裕
        shift = dy if dy is not None else (ref if ref is not None else 0.0)
        y_lo = layouts[tid]["first_line_top"] + shift - pitch / 2
        y_hi = layouts[tid]["first_line_top"] + shift + n_lines * pitch + pitch / 2
        trimmed, extra = apply_trimmed_features(row, fixations, lo, hi, y_lo, y_hi)
        feats = line_features(row, trimmed, line_of, n_lines, lo, hi, line_top, max_line=n_lines - 1,
                              y_lo=y_lo, y_hi=y_hi)
        feats.update(extra)
        # 逆行・読み返しは取り違えの影響を受けやすいので、厳しい基準を満たさない画面では欠損値にする
        strict_ok = int(not reasons and err_rate <= LINE_ERR_MAX_STRICT)
        if not strict_ok:
            feats.update(dict.fromkeys(LINE_FEATURES_STRICT))
        refined = r["refined"]
        feats.update({
            "text_line_method": "layout",
            "text_drift_dy_px": dy,
            "text_drift_hit_rate": r["hit"],
            "text_drift_resid_sd_const_px": r["sd_const"],   # 上下にずらすだけの補正のあとのばらつき
            "text_drift_resid_sd_px": r["sd"],               # 最終的な補正のあとのばらつき
            "text_drift_refined": refined,
            "text_drift_time_change_px": 2 * model.bt if refined else None,    # 画面の最初から最後までの変化
            "text_drift_tilt_px": 2 * model.cx if refined else None,           # 本文の左端から右端までの変化
            "text_drift_stretch": model.s if refined else None,                # 上下の伸び縮み（行の間隔に対する割合）
            "text_line_err_rate_est": err_rate,
            "text_segment_resid_sd_px": seg_sd,
            "text_drift_ref_used": r["ref_used"],
            "text_line_strict_ok": strict_ok,
            "text_drift_check": "・".join(reasons),
        })
        row["_dy_forward"] = feats.pop("_dy_forward")
        row.update(feats)


def print_drift_summary(rows):
    """録画区間ごとの視線のずれと、要確認の画面数を表示する。"""
    by_segment = defaultdict(list)
    for r in rows:
        by_segment[r["recording_segment"]].append(r)
    for seg in sorted(by_segment, key=lambda s: (len(str(s)), str(s))):
        rs = by_segment[seg]
        dys = sorted(r["text_drift_dy_px"] for r in rs if r["text_drift_dy_px"] is not None)
        checks = sum(bool(r["text_drift_check"]) for r in rs)
        strict_ng = sum(not r["text_line_strict_ok"] for r in rs)
        refs = sum(r["text_drift_ref_used"] for r in rs)
        sds = sorted(r["text_drift_resid_sd_px"] for r in rs if r["text_drift_resid_sd_px"] is not None)
        shift = (f"中央値 {dys[len(dys) // 2]:+.0f}px（範囲 {dys[0]:+.0f}〜{dys[-1]:+.0f}）"
                 if dys else "推定できず")
        sd = f"{sds[len(sds) // 2]:.1f}px" if sds else "-"
        consts = sorted(r["text_drift_resid_sd_const_px"] for r in rs if r["text_drift_resid_sd_const_px"] is not None)
        if consts:
            sd += f"（ずらすだけなら {consts[len(consts) // 2]:.1f}px、画面内の補正 {sum(r['text_drift_refined'] for r in rs)}画面）"
        print(f"  録画区間{seg}: ずれ {shift} / 縦のばらつき {sd}"
              f" / 行の特徴量すべて欠損 {checks}/{len(rs)} / 逆行・読み返しも使える {len(rs) - strict_ng}/{len(rs)}"
              f" / 前後の画面を参考 {refs}")
    checks = sum(bool(r["text_drift_check"]) for r in rows)
    if checks > 0.2 * len(rows):
        print(f"  ！注意: 行の特徴量が欠損する画面が {checks}/{len(rows)} あります"
              "（縦方向の精度が低く、行を区別しにくい）。")


def trim_reading(fixations, lo, hi, y_lo=None, y_hi=None):
    """本文の範囲（横 lo〜hi、縦 y_lo〜y_hi）に最初に入った注視から、最後に本文にあった注視までを返す。

    返り値: (絞った注視のリスト, 先頭で除いた数, 末尾で除いた数)
    途中で本文の外を見た注視は残す（各特徴量の側で本文の範囲で絞る）。
    """
    def inside(f):
        return lo <= f["x"] <= hi and (y_lo is None or y_lo <= f["y"] <= y_hi)
    idx = [i for i, f in enumerate(fixations) if inside(f)]
    if not idx:
        return [], len(fixations), 0
    return fixations[idx[0]:idx[-1] + 1], idx[0], len(fixations) - 1 - idx[-1]


def apply_trimmed_features(row, fixations, lo, hi, y_lo, y_hi):
    """先頭・末尾の本文外の注視を除き、除いた数と、読みの動きの特徴量（逆行率など）を計算し直す。"""
    trimmed, lead, tail = trim_reading(fixations, lo, hi, y_lo, y_hi)
    extra = {"text_trim_lead_fixations": lead, "text_trim_tail_fixations": tail}
    if fixations:   # 視線の分類がない画面は metrics() の欠損値のままにする
        extra.update({f"text_{name}": value for name, value in reading_path(trimmed).items()})
    return trimmed, extra


def relative_line_features(trial, fixations, n_lines, lo=None, hi=None, y_lo=None, y_hi=None):
    """行番号を使わず、隣り合う注視の相対的な動きだけで行に関する特徴量を計算する。

    本文欄の左右の範囲にある注視だけを使う。
      - 上に REL_LINE_UP_PX 以上動いた         → 前の行に戻った（rel_line_regressions）
      - 左に RETURN_SWEEP_MIN_DX 以上動き、
        上には REL_LINE_UP_PX 以上動いていない → 改行（rel_line_returns）。何行分読み進めたかの目安
      - 右へ進み、縦の差が半行未満の移動の縦の差 → 縦方向のばらつき（ノイズ）の推定に使う
    """
    if lo is None:
        lo, hi = text_x_range(trial)
    inside = [f for f in fixations
              if lo <= f["x"] <= hi and (y_lo is None or y_lo <= f["y"] <= y_hi)]
    out = {"text_fixations_per_char": len(inside) / float(trial["length"]) if fixations else None,
           "text_rel_line_regressions_per_line": None, "text_rel_line_regression_rate": None,
           "text_rel_line_returns_per_line": None, "_dy_forward": []}
    if len(inside) < 2:
        return out
    ups = returns = 0
    dy_forward = []
    for a, b in zip(inside, inside[1:]):
        dx, dy = b["x"] - a["x"], b["y"] - a["y"]
        if dy <= -REL_LINE_UP_PX:
            ups += 1
        elif dx <= -RETURN_SWEEP_MIN_DX:
            returns += 1
        elif 0 < dx < RETURN_SWEEP_MIN_DX and abs(dy) < LINE_PITCH_PX / 2:
            dy_forward.append(dy)
    out.update({
        "text_rel_line_regressions_per_line": ups / n_lines,
        "text_rel_line_regression_rate": ups / (len(inside) - 1),
        "text_rel_line_returns_per_line": returns / n_lines,
        "_dy_forward": dy_forward,
    })
    return out


def line_features(trial, fixations, line_of, n_lines, lo, hi, line_top, max_line, y_lo=None, y_hi=None):
    """行に関する特徴量。

    line_of  注視から行番号（0始まり）を返す関数。None なら行番号を使う特徴量は欠損値にする
    max_line この番号までの行を本文の行とみなす
    """
    length = float(trial["length"])
    reading = finite(trial.get("reading_time_sec"))
    out = {
        "text_n_lines_est": n_lines,
        "text_line_top_px": line_top,
        "text_time_per_char_ms": reading * 1000 / length if reading is not None and length else None,
        **relative_line_features(trial, fixations, n_lines, lo, hi, y_lo, y_hi),
    }
    # 以下は行番号を使う特徴量。縦方向の精度が低い画面では信用できない
    names = ("text_line_regressions_per_line", "text_line_coverage",
             "text_reached_last_line", "text_reread_fixation_ratio", "text_first_pass_ratio",
             "text_off_text_fixation_ratio")
    if not fixations or line_of is None:
        return {**out, **dict.fromkeys(names)}
    lines, dwell = [], []
    for f in fixations:
        if lo <= f["x"] <= hi:
            line = line_of(f)
            if 0 <= line <= max_line:
                lines.append(line)
                dwell.append(f["dwell"])
    if not lines:
        return {**out, **dict.fromkeys(names), "text_off_text_fixation_ratio": 1.0}
    running, reread = -1, 0
    for line in lines:
        reread += line < running
        running = max(running, line)
    last = next((i for i, line in enumerate(lines) if line >= n_lines - 1), None)
    total = sum(dwell)
    return {
        **out,
        "text_line_regressions_per_line": sum(b < a for a, b in zip(lines, lines[1:])) / n_lines,
        "text_line_coverage": min(1.0, len(set(lines)) / n_lines),
        "text_reached_last_line": int(last is not None),
        "text_reread_fixation_ratio": reread / len(lines),
        "text_first_pass_ratio": sum(dwell[:last + 1]) / total if last is not None and total else 1.0,
        "text_off_text_fixation_ratio": 1 - len(lines) / len(fixations),
    }


def read_timeouts(session, prefix):
    """イベントログから、読書画面が時間切れで終わった試行IDを集める。"""
    events = session / f"{prefix}_events.csv"
    if not events.is_file():
        raise ValueError(f"イベントログがありません: {events}")
    return {row["trial_id"] for row in csv_rows(events) if TIMEOUT_RE.fullmatch(row["event"])}


def read_phases(session, hz, threshold, layouts=None):
    prefix = f"{session.parent.parent.name}_{session.name}"
    behavior_path = session / f"{prefix}.csv"
    if not behavior_path.is_file():
        raise ValueError(f"行動ログがありません: {behavior_path}")
    behavior = csv_rows(behavior_path)
    trial_cols = KEY[:2] + ("trial_id",)
    trials = {identity(row, trial_cols): row for row in behavior}
    if not trials or len(trials) != len(behavior):
        raise ValueError(f"{session} に重複試行または空の行動ログがあります。")
    conf_threshold = confidence_threshold(behavior)
    timeouts = read_timeouts(session, prefix)
    windows = csv_rows(session / "sync" / "phase_windows.csv")
    observed = set()
    phase_rows, trial_rows = [], []
    text_fixations = {}
    with (session / "sync" / "synced_gaze_samples.csv").open(encoding="utf-8-sig", newline="") as stream:
        groups = groupby(csv.DictReader(stream), key=lambda row: identity(row, KEY))
        current = next(groups, None)
        for window in windows:
            key = identity(window, KEY)
            trial = trials.get(identity(window, trial_cols))
            phase = window["phase"]
            if (key in observed or phase not in PHASES or trial is None
                    or trial["recording_segment"] != window["recording_segment"]):
                raise ValueError(f"画面区間と行動ログが一致しません: 試行{window['trial_id']} {phase}")
            observed.add(key)
            samples = []
            if current is not None and current[0] == key:
                samples = list(current[1])
                current = next(groups, None)
            if len(samples) != int(window["sample_count"]):
                raise ValueError("同期ファイル間のサンプル数が一致しません。同期をやり直してください。")
            values, fixations = metrics(samples, trial, window, hz, threshold)
            phase_rows.append({**window, "condition": trial["condition"], **values})
            if phase == "text":
                text_fixations[trial["trial_id"]] = fixations
                trial_rows.append({
                    **trial,
                    "state_label": classify(trial, conf_threshold),
                    "state_label_fixed": classify_fixed(trial),
                    "state_label_fixed13": classify_fixed13(trial),
                    "state_label_hybrid": classify_hybrid(trial, conf_threshold),
                    "confidence_threshold": conf_threshold,
                    "text_timeout": int(trial["trial_id"] in timeouts),
                    "text_sync_method": window["sync_method"],
                    "text_phase_duration_sec": window["phase_duration_sec"],
                    **{f"text_{name}": value for name, value in values.items()},
                })
        if current is not None or len(observed) != len(trials) * len(PHASES):
            raise ValueError("同期ファイルに未対応の視線行または画面区間があります。")
    add_line_features(trial_rows, text_fixations, layouts)
    return phase_rows, trial_rows


def add_z_scores(trials, prefix, group_columns):
    """group_columns ごとに z 得点を付ける。平均と標準偏差は quality_flag が ok の試行から求める。"""
    groups = defaultdict(list)
    for trial in trials:
        groups[identity(trial, group_columns)].append(trial)
    for rows in groups.values():
        for column in Z_COLUMNS:
            reference = [finite(r.get(column)) for r in rows if r["text_quality_flag"] == "ok"]
            reference = [v for v in reference if v is not None]
            mean = fmean(reference) if reference else None
            sd = pstdev(reference) if len(reference) > 1 else 0
            for r in rows:
                value = finite(r.get(column))
                r[f"{prefix}{column}"] = (value - mean) / sd if value is not None and sd else None


def summarize(trials):
    groups = defaultdict(Counter)
    for trial in trials:
        counter = groups[(trial["participant_id"], trial["session_day"], trial["condition"])]
        counter["total_trials"] += 1
        counter["correct_trials"] += int(trial["correct"])
        counter["text_quality_ok_trials"] += trial["text_quality_flag"] == "ok"
        counter["text_timeout_trials"] += trial["text_timeout"]
        counter[trial["state_label"]] += 1
    counts = ("total_trials", "correct_trials", "text_quality_ok_trials", "text_timeout_trials")
    return [{"participant_id": p, "session_day": d, "condition": c,
             **{name: counter[name] for name in counts + LABELS},
             "accuracy": counter["correct_trials"] / counter["total_trials"]}
            for (p, d, c), counter in sorted(groups.items())]


def run(args):
    if not math.isfinite(args.sample_hz) or args.sample_hz <= 0 or not 0 <= args.min_valid_ratio <= 1:
        raise ValueError("サンプリング周波数は正の値、有効率の閾値は0～1を指定してください。")
    layouts = load_text_layout(args.text_layout)
    if layouts is None:
        print(f"！本文の位置のファイルが無いため、従来の方法で行を推定します: {args.text_layout}")
    else:
        print(f"本文の位置: {args.text_layout}（{len(layouts)}文章）を使ってドリフト補正します。")
    phases, trials, seen = [], [], set()
    for session in args.session:
        session = session.resolve()
        print(f"処理中: {session}")
        try:
            phase_rows, trial_rows = read_phases(session, args.sample_hz, args.min_valid_ratio, layouts)
        except (OSError, ValueError, KeyError) as exc:
            raise ValueError(f"{session}: {exc}") from exc
        keys = {identity(row, KEY[:2]) for row in trial_rows}
        if seen & keys or len(keys) != 1:
            raise ValueError("同じ参加者・実施日が重複しているか、同じフォルダに混在しています。")
        seen.update(keys)
        dys = [abs(d) for r in trial_rows for d in r.pop("_dy_forward", [])]
        noise = sorted(dys)[len(dys) // 2] * 1.4826 if dys else None
        if noise is not None:
            print(f"  行内の注視間の縦方向のばらつき（MAD）: {noise:.1f} px")
            if noise >= NOISE_WARN_PX:
                print("  ！注意: 縦方向のばらつきが大きく、前の行に戻った回数（rel_）に誤検出が増えている可能性があります。")
        layout_rows = [r for r in trial_rows if r.get("text_line_method") == "layout"]
        if layout_rows:
            print_drift_summary(layout_rows)
        else:
            tops = sorted({round(r["text_line_top_px"], 1) for r in trial_rows if r["text_line_top_px"] is not None})
            print(f"  推定した1行目の上端 [px]（録画区間ごと）: {tops}")
            if tops and max(tops) - min(tops) >= LINE_PITCH_PX / 2:
                print("  ！注意: 録画区間の間で1行目の位置が半行以上ずれています。行番号を使う特徴量"
                      "（line_coverage など）は信用できません。rel_ の特徴量は影響を受けません。")
        phases.extend(phase_rows)
        trials.extend(trial_rows)
    add_z_scores(trials, "z_", KEY[:2])
    add_z_scores(trials, "zc_", KEY[:2] + ("condition",))

    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as temp:
        stage = Path(temp)
        outputs = (("phase_summary.csv", phases), ("trial_features.csv", trials),
                   ("label_summary.csv", summarize(trials)))
        for name, rows in outputs:
            fields = list(dict.fromkeys(column for row in rows for column in row))
            with (stage / name).open("w", encoding="utf-8-sig", newline="") as stream:
                writer(stream, fields).writerows(rows)
        for name, _ in outputs:
            (stage / name).replace(args.out / name)

    labels = Counter(t["state_label"] for t in trials)
    fixed = Counter(t["state_label_fixed"] for t in trials)
    fixed13 = Counter(t["state_label_fixed13"] for t in trials)
    hybrid = Counter(t["state_label_hybrid"] for t in trials)
    print(f"解析完了: {len(seen)}日分 / {len(trials)}試行 / {len(phases)}画面 / {args.out.resolve()}")
    print("  読書画面の quality ok:", sum(t["text_quality_flag"] == "ok" for t in trials),
          "/ 時間切れ:", sum(t["text_timeout"] for t in trials))
    drift = [t for t in trials if t.get("text_line_method") == "layout"]
    if drift:
        print(f"  ドリフト補正: {len(drift)}画面 / 行の特徴量すべて欠損:",
              sum(bool(t["text_drift_check"]) for t in drift),
              f"/ 逆行・読み返しも使える（取り違え{LINE_ERR_MAX_STRICT:.0%}以下）:",
              sum(t["text_line_strict_ok"] for t in drift),
              "/ 前後の画面を参考に決定:", sum(t["text_drift_ref_used"] for t in drift))
    print("  状態ラベル（平均基準）:", ", ".join(f"{name} {labels[name]}" for name in LABELS))
    print("  状態ラベル（固定閾値・3除外）:", ", ".join(f"{name} {fixed[name]}" for name in LABELS))
    print("  状態ラベル（固定閾値・3は低い）:", ", ".join(f"{name} {fixed13[name]}" for name in LABELS[:4]))
    print("  状態ラベル（3だけ平均基準）:", ", ".join(f"{name} {hybrid[name]}" for name in LABELS[:4]))


def discover_sessions(root):
    """results/P***/two_day/day* のうち、同期済みの日フォルダを集める。"""
    found, skipped = [], []
    for day in sorted(root.glob("P*/two_day/day*")):
        if not day.is_dir():
            continue
        reason = EXCLUDED_DAYS.get((day.parent.parent.name, day.name))
        if reason:
            print(f"除外: {day}（{reason}）")
            continue
        sync = day / "sync"
        if (sync / "phase_windows.csv").is_file() and (sync / "synced_gaze_samples.csv").is_file():
            found.append(day)
        else:
            skipped.append(day)
    return found, skipped


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", type=Path, action="append", default=[],
                        help="同期済みの日フォルダ。複数回指定可。省略すると results 以下を自動で探す")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="出力先フォルダ")
    parser.add_argument("--sample-hz", type=float, default=SAMPLE_HZ)
    parser.add_argument("--min-valid-ratio", type=float, default=MIN_VALID_RATIO)
    parser.add_argument("--text-layout", type=Path, default=TEXT_LAYOUT_PATH,
                        help="measure_text_layout.py で作った本文の位置のCSV。無ければ従来の方法で行を推定")
    args = parser.parse_args()
    try:
        if not args.session:
            args.session, skipped = discover_sessions(RESULTS_DIR)
            for day in skipped:
                print(f"同期前のためスキップ: {day}")
            if not args.session:
                raise ValueError(f"{RESULTS_DIR} に同期済みの日フォルダがありません。"
                                 "先に sync_tobii_multi.py を実行してください。")
        run(args)
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        parser.exit(2, f"解析エラー: {exc}\n")