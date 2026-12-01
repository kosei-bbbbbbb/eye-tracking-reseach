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
  - 読書画面に「行」に関する特徴量を追加（注視した行の割合、最後の行まで読んだか、
    読み返しの割合、最後の行に着くまでの時間の割合、本文の外への注視の割合など）。
  - 参加者×日×難易度ごとの z 得点（zc_）を追加。
  - 行の位置（1行目の上端）を、録画区間全体ではなく試行ごとに、同じ区間の前後の試行の
    注視から推定するように変更。キャリブレーションの違いや区間内のドリフトを補正する。
    推定が近くの試行と半行以上食い違う試行は text_line_align_ok = 0 とし、
    その試行の行番号を使う特徴量は空欄にする。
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
LINE_PITCH_PX = 60                        # 実験アプリの READING_LINE_PITCH_PX と同じ値
REGRESSION_MIN_PX = 32                    # 同じ行で1文字分（READING_FONT_PX）以上左へ戻ったら逆行
FONT_PX = 32                              # 実験アプリの READING_FONT_PX
TEXT_WIDTH_PX = 1720                      # 実験アプリの READING_MAX_WIDTH_PX（本文欄は画面中央）
CHARS_PER_LINE = 52                       # 全角で1行に入る文字数（(1720 - 余白) / 32）
TEXT_MARGIN_PX = 40                       # 本文欄の左右に許す誤差
FIRST_LINE_MIN_SHARE = 0.25               # 最も注視の多い行の25%以上の注視がある行を「本文の行」とみなす
# 相対的な動きによる行の判定（行番号を使わないので、視線全体のずれやドリフトの影響を受けない）
REL_LINE_UP_PX = 0.75 * LINE_PITCH_PX     # 1つ前の注視からこれ以上「上」に動いたら、前の行に戻ったとみなす（45px）
RETURN_SWEEP_MIN_DX = 600                 # これ以上「左」に動き、上には動いていなければ、改行（次の行の頭へ）とみなす
LINE_WINDOW_TRIALS = 4                    # 行の位置の推定に使う前後の試行数（ドリフトに追従するため）
MIN_FIXATIONS_FOR_ALIGN = 10              # 本文上の注視がこれ未満の試行は、行の位置合わせを確かめられないので不良扱い
NOISE_WARN_PX = 25                       # 行内の注視間の縦方向のばらつき（MAD）がこれ以上なら注意を表示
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
        if abs(dy) >= LINE_PITCH_PX / 2:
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
LINE_NUMBER_FEATURES = ("text_line_regressions_per_line", "text_line_coverage",
                        "text_reached_last_line", "text_reread_fixation_ratio", "text_first_pass_ratio",
                        "text_off_text_fixation_ratio")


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


def estimate_lines(ys):
    """y 座標の集まりから、行の境界の位相と1行目の番号を推定する。"""
    phase = line_phase(ys)
    # 1行目 = 注視が多く集まっている行のうち一番上の行。
    # （文章画面に切り替わった直後は、視線が前の画面のボタンの位置に残っていることがあるので、
    #   「各試行の最初の注視」は1行目の手がかりにならない）
    bins = Counter(math.floor((y - phase) / LINE_PITCH_PX) for y in ys)
    busiest = max(bins.values()) if bins else 0
    dense = [b for b, n in bins.items() if n >= FIRST_LINE_MIN_SHARE * busiest]
    return phase, (min(dense) if dense else None)


def add_line_features(trial_rows, text_fixations):
    """1日分の試行に、行に関する特徴量を追加する。

    行の位置は試行ごとに推定する。推定には、同じ録画区間の前後 LINE_WINDOW_TRIALS 試行
    （自分を含め最大 2×LINE_WINDOW_TRIALS+1 試行）の注視を使う。
      - 録画区間（キャリブレーション）が変わると視線全体の位置が変わるので、区間はまたがない。
      - 区間の中でも視線の位置がだんだんずれていく（ドリフト）ので、区間全体ではなく
        近くの試行だけを使い、ずれに追従する。
    """
    by_segment = defaultdict(list)
    for row in trial_rows:
        by_segment[row["recording_segment"]].append(row)
    for rows in by_segment.values():
        rows.sort(key=lambda r: int(r["presentation_order"]))
        ys_by_trial = []
        for row in rows:
            lo, hi = text_x_range(row)
            ys_by_trial.append([f["y"] for f in text_fixations[row["trial_id"]] if lo <= f["x"] <= hi])
        for i, row in enumerate(rows):
            near = range(max(0, i - LINE_WINDOW_TRIALS), min(len(rows), i + LINE_WINDOW_TRIALS + 1))
            phase, first_bin = estimate_lines([y for j in near for y in ys_by_trial[j]])
            feats = line_features(row, text_fixations[row["trial_id"]], phase, first_bin)
            row["_dy_forward"] = feats.pop("_dy_forward")
            row.update(feats)
        # その試行の注視だけで推定した1行目が、前後の試行を使った推定と半行以上食い違えば
        # 「位置合わせ不良」にする（その試行だけ視線が大きく外れていた、など）。
        for row, ys in zip(rows, ys_by_trial):
            top = row["text_line_top_px"]
            if top is None or len(ys) < MIN_FIXATIONS_FOR_ALIGN:
                row["text_line_align_ok"] = 0
                continue
            own_phase, own_bin = estimate_lines(ys)
            own_top = None if own_bin is None else own_phase + own_bin * LINE_PITCH_PX
            row["text_line_align_ok"] = int(own_top is not None and abs(own_top - top) < LINE_PITCH_PX / 2)
        # 位置合わせに失敗した試行の、行番号を使う特徴量は空欄にする（誤った値を残さない）。
        for row in rows:
            if not row["text_line_align_ok"]:
                row.update(dict.fromkeys(LINE_NUMBER_FEATURES))


def relative_line_features(trial, fixations, n_lines):
    """行番号を使わず、隣り合う注視の相対的な動きだけで行に関する特徴量を計算する。

    本文欄の左右の範囲にある注視だけを使う。
      - 上に REL_LINE_UP_PX 以上動いた         → 前の行に戻った（rel_line_regressions）
      - 左に RETURN_SWEEP_MIN_DX 以上動き、
        上には REL_LINE_UP_PX 以上動いていない → 改行（rel_line_returns）。何行分読み進めたかの目安
      - 右へ進み、縦の差が半行未満の移動の縦の差 → 縦方向のばらつき（ノイズ）の推定に使う
    """
    lo, hi = text_x_range(trial)
    inside = [f for f in fixations if lo <= f["x"] <= hi]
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


def line_features(trial, fixations, phase, first_bin):
    length = float(trial["length"])
    n_lines = max(1, math.ceil(length / CHARS_PER_LINE))
    reading = finite(trial.get("reading_time_sec"))
    out = {
        "text_n_lines_est": n_lines,
        "text_line_top_px": None if first_bin is None else phase + first_bin * LINE_PITCH_PX,
        "text_time_per_char_ms": reading * 1000 / length if reading is not None and length else None,
        **relative_line_features(trial, fixations, n_lines),
    }
    # 以下は行番号（1行目の位置の推定）を使う特徴量。縦方向の精度が低い参加者では信用できない
    names = LINE_NUMBER_FEATURES
    if not fixations or first_bin is None:
        return {**out, **dict.fromkeys(names)}
    lo, hi = text_x_range(trial)
    lines, dwell = [], []
    for f in fixations:
        line = math.floor((f["y"] - phase) / LINE_PITCH_PX) - first_bin
        if lo <= f["x"] <= hi and 0 <= line <= n_lines:  # 行数は推定なので1行の余裕を持たせる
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


def read_phases(session, hz, threshold):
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
                    "confidence_threshold": conf_threshold,
                    "text_timeout": int(trial["trial_id"] in timeouts),
                    "text_sync_method": window["sync_method"],
                    "text_phase_duration_sec": window["phase_duration_sec"],
                    **{f"text_{name}": value for name, value in values.items()},
                })
        if current is not None or len(observed) != len(trials) * len(PHASES):
            raise ValueError("同期ファイルに未対応の視線行または画面区間があります。")
    add_line_features(trial_rows, text_fixations)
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
    phases, trials, seen = [], [], set()
    for session in args.session:
        session = session.resolve()
        print(f"処理中: {session}")
        try:
            phase_rows, trial_rows = read_phases(session, args.sample_hz, args.min_valid_ratio)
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
        # 1行目の位置は試行ごとに推定しているので、区間の間や区間の中でずれていても補正される。
        # ここでは区間ごとのずれの大きさ（ドリフト）と、位置合わせに失敗した試行の数を表示する。
        segments = defaultdict(list)
        for r in trial_rows:
            if r["text_line_top_px"] is not None:
                segments[r["recording_segment"]].append(r["text_line_top_px"])
        summary = ", ".join(f"区間{s}: {min(v):.0f}〜{max(v):.0f}" for s, v in sorted(segments.items(), key=lambda kv: int(kv[0])))
        print(f"  推定した1行目の上端 [px]（試行ごと、区間内の範囲）: {summary}")
        bad = sum(not r["text_line_align_ok"] for r in trial_rows)
        if bad:
            print(f"  ！注意: 1行目の位置をうまく推定できなかった試行が {bad} 件あります"
                  "（text_line_align_ok = 0）。その試行の行番号の特徴量は使わないでください。")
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
    print(f"解析完了: {len(seen)}日分 / {len(trials)}試行 / {len(phases)}画面 / {args.out.resolve()}")
    print("  読書画面の quality ok:", sum(t["text_quality_flag"] == "ok" for t in trials),
          "/ 時間切れ:", sum(t["text_timeout"] for t in trials))
    print("  状態ラベル（平均基準）:", ", ".join(f"{name} {labels[name]}" for name in LABELS))
    print("  状態ラベル（固定閾値）:", ", ".join(f"{name} {fixed[name]}" for name in LABELS))


def discover_sessions(root):
    """results/P***/two_day/day* のうち、同期済みの日フォルダを集める。"""
    found, skipped = [], []
    for day in sorted(root.glob("P*/two_day/day*")):
        if not day.is_dir():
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