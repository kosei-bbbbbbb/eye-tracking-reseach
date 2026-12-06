"""同期済みの視線から、画面別・試行別の特徴量を作る。

実行ボタン（引数なし）で動かすと、results 以下にある同期済みの日フォルダ
（sync/phase_windows.csv と sync/synced_gaze_samples.csv があるもの）をすべて集めて処理し、
results/features に出力する。1日目と2日目、複数の参加者をまとめて1つの表にする。

出力
  phase_summary.csv   画面（読書・問題前自信度・問題・問題後アンケート）ごとの特徴量
  trial_features.csv  1試行1行。行動ログ + 読書画面の特徴量(text_) + 打ち切り + 状態ラベル
                      + 標準化値（z_: 参加者×日ごと、zc_: 参加者×日×難易度ごと）
  label_summary.csv   参加者・日・難易度ごとの件数

特徴量の計算は gaze_features.py にまとめてある（A〜F のまとまり、しきい値、特徴量の一覧）。
特徴量を増やす・減らす・しきい値を変えるときは gaze_features.py を直す。
出力先には features_catalog.csv（特徴量の一覧と意味）も保存する。

改修点（元のプログラムからの変更）
  - 状態ラベル state_label を「参加者×日ごとの問題前自信度の平均」を閾値にする方式に変更。
    元の固定閾値（4以上/2以下、3は other）のラベルは state_label_fixed として残す。
    比較用に state_label_fixed13（4・5 が高い、1〜3 が低い）と
    state_label_hybrid（1・2 は低い、4・5 は高い、3 だけ参加者×日の平均で決める）も出力する。
  - 読書画面に「行」に関する特徴量を追加（注視した行の割合、最後の行まで読んだか、
    読み返しの割合、最後の行に着くまでの時間の割合、本文の外への注視の割合など）。
  - 参加者×日×難易度ごとの z 得点（zc_）を追加。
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
import gaze_features as G

SCRIPT_DIR = Path(__file__).resolve().parent

# ===== 設定 =====
RESULTS_DIR = SCRIPT_DIR / "results"      # 実験アプリと同じ保存先
DEFAULT_OUT = RESULTS_DIR / "features"    # 特徴量の出力先
SAMPLE_HZ = 60                            # アイトラッカーのサンプリング周波数
MIN_VALID_RATIO = 0.8                     # 有効な視線の割合がこれ未満の画面は low_valid_gaze
LINE_PITCH_PX = G.LINE_PITCH_PX           # 行の高さ（gaze_features.py の設定）
REGRESSION_MIN_PX = G.REGRESSION_MIN_PX   # 行内の読み戻しとみなす左への移動（gaze_features.py の設定）
# 参加者×日ごと（z_）と参加者×日×難易度ごと（zc_）に標準化（z得点）する列。
# gaze_features.py の特徴量の一覧から自動で決まる（0/1 の特徴量以外すべて）。
Z_COLUMNS = tuple(G.z_columns())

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
    texts = G.load_texts(session, prefix)
    if not texts:
        print(f"  注意: {prefix}_selected_stimuli.csv（本文）が見つからないので、"
              "文字単位（E）の特徴量は計算せず、行数は文字数から推定します。")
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
                text = texts.get(trial["trial_id"])
                ctx = {**trial, "_n_lines_layout": G.layout(text, float(trial["screen_width"]))[-1][1] + 1
                       if text else None}
                extra = G.trial_features(samples, fixations, ctx, window, hz, values)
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
                    **extra,
                })
        if current is not None or len(observed) != len(trials) * len(PHASES):
            raise ValueError("同期ファイルに未対応の視線行または画面区間があります。")
    G.add_session_features(trial_rows, text_fixations, texts)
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
            if noise >= G.NOISE_WARN_PX:
                print("  ！注意: 縦方向のばらつきが大きく、前の行に戻った回数（rel_）に誤検出が増えている可能性があります。")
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
        catalog = [{"name": c["name"], "category": c["cat"], "category_name": G.CATEGORY_NAMES[c["cat"]],
                    "description": c["desc"], "uses_line_estimate": int(c["line"]), "binary": int(c["binary"]),
                    "computed": int(any(t.get(c["name"]) is not None for t in trials))}
                   for c in G.enabled_catalog()]
        outputs = (("phase_summary.csv", phases), ("trial_features.csv", trials),
                   ("label_summary.csv", summarize(trials)), ("features_catalog.csv", catalog))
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
    on = [k for k, v in G.ENABLED.items() if v]
    print(f"  計算した特徴量: {len(G.enabled_catalog())}個（まとまり {''.join(on)}）。一覧は features_catalog.csv")
    print("  読書画面の quality ok:", sum(t["text_quality_flag"] == "ok" for t in trials),
          "/ 時間切れ:", sum(t["text_timeout"] for t in trials))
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
