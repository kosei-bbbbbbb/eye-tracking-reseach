"""同期済み（sync_tobii_multi.py を実行した後）と同じ形式のダミーデータを作る。

使い方（dummy フォルダの中で実行）:
    python make_dummy_data.py --mode random   # 視線とラベルが無関係 → 精度はチャンスレベルになるはず
    python make_dummy_data.py --mode signal   # 視線にラベルごとの差を仕込む → モデルが検出できるはず

出力先は dummy/results/（本物の results/ とは別。毎回作り直す）。
  results/P001/two_day/day1/P001_day1.csv            行動ログ（実験アプリと同じ列）
  results/P001/two_day/day1/P001_day1_events.csv     イベントログ（実験アプリと同じ列）
  results/P001/two_day/day1/sync/phase_windows.csv   画面区間
  results/P001/two_day/day1/sync/synced_gaze_samples.csv  画面区間に割り当てた視線
注意: sync/ の2ファイルの列は make_features.py が読む列から推定したもの。
本物の sync_tobii_multi.py の出力に他の列があっても、make_features.py は読む列しか使わない。
"""
import argparse
import csv
import math
import shutil

import numpy as np
import pandas as pd

from pathlib import Path


class C:
    """実験アプリの設定値（ダミーの視線の位置を決めるのに使う）"""
    RESULTS_DIR = Path(__file__).resolve().parent / "results"
    LINE_PITCH_PX = 60
    FONT_PX = 32
    FIRST_LINE_TOP_PX = 140   # ダミーでの1行目の上端（本物とは無関係）
    TEXT_LEFT_PX = 100        # (1920 - 1720) / 2
    CHARS_PER_LINE = 52
    COL_RECORDING = "Recording name"
    COL_TIMESTAMP = "Computer timestamp"
    COL_EM_TYPE = "Eye movement type"
    COL_EM_INDEX = "Eye movement type index"
    COL_EVENT_DURATION = "Gaze event duration"
    COL_FIX_X = "Fixation point X"
    COL_FIX_Y = "Fixation point Y"
    COL_VALIDITY_LEFT = "Validity left"
    COL_VALIDITY_RIGHT = "Validity right"
    COL_PUPIL_LEFT = "Pupil diameter left"
    COL_PUPIL_RIGHT = "Pupil diameter right"

SAMPLE_US = 1_000_000 / 60          # Tobii Pro Spark は 60 Hz
READING_TIME_LIMIT_SEC = 45
N_TRIALS_PER_DAY = 120
BREAK_AFTER_SEC = 30 * 60           # 実験プログラムの BREAK_INTERVAL_SEC
CONDITIONS = ("easy", "medium", "hard")
DIFFICULTY = {"easy": -0.8, "medium": 0.0, "hard": 0.8}

RESULT_COLUMNS = [
    "participant_id", "age", "gender", "trial_id", "condition", "score", "length",
    "experiment_start_time", "text_start_time", "text_end_time",
    "preconfidence_start_time", "preconfidence_end_time", "question_start_time",
    "question_end_time", "questionnaire_start_time", "questionnaire_end_time",
    "text_start_offset", "text_end_offset", "preconfidence_start_offset",
    "preconfidence_end_offset", "question_start_offset", "question_end_offset",
    "questionnaire_start_offset", "questionnaire_end_offset",
    "reading_time_sec", "preconfidence_time_sec", "answer_time_sec", "questionnaire_time_sec",
    "correct_answer", "participant_answer", "correct", "pre_question_confidence",
    "understanding", "confidence", "screen_width", "screen_height", "session_day",
    "stimulus_set", "presentation_order", "recording_segment",
]
EVENT_COLUMNS = ["timestamp", "offset_sec", "event", "trial_id", "phase", "event_type", "qpc_us"]
TOBII_COLUMNS = [
    C.COL_RECORDING, "Recording timestamp", C.COL_TIMESTAMP, "Gaze point X", "Gaze point Y",
    C.COL_VALIDITY_LEFT, C.COL_VALIDITY_RIGHT, C.COL_PUPIL_LEFT, C.COL_PUPIL_RIGHT,
    C.COL_EM_TYPE, C.COL_EVENT_DURATION, C.COL_EM_INDEX, C.COL_FIX_X, C.COL_FIX_Y,
]

# signal モードで仕込む差（適正を基準とした倍率など）
SIGNAL = {
    "適正":   dict(dur=1.00, reg=0.10, lineback=0.03, skip=0.02, quit=0.00, reread=0.30),
    "過信":   dict(dur=0.95, reg=0.08, lineback=0.02, skip=0.05, quit=0.12, reread=0.20),
    "未理解": dict(dur=1.06, reg=0.13, lineback=0.05, skip=0.02, quit=0.00, reread=0.40),
}
NEUTRAL = SIGNAL["適正"]


BLUR = {"trial_sd": 0, "fix_sd": 7}   # 縦方向のずれ（試行ごと）と注視ごとの誤差 [px]


def label_from(conf, correct, mean):
    high = conf > mean
    if high and correct:
        return "適正"
    if high and not correct:
        return "過信"
    if not high and not correct:
        return "未理解"
    return None  # 自信が低く正答 → 分析では除外


def simulate_reading(rng, n_chars, params, speed, limit_ms):
    """1試行の読み方をシミュレーションし、注視のリスト [(line, char, dur_ms)] を返す。"""
    n_lines = math.ceil(n_chars / C.CHARS_PER_LINE)
    line_len = [min(C.CHARS_PER_LINE, n_chars - i * C.CHARS_PER_LINE) for i in range(n_lines)]
    fixations, t = [], 150.0  # 画面表示から最初の注視までの潜時
    line, ch = 0, int(rng.integers(0, 3))
    back_budget, saved = 0, None   # 前の行を少し読み返して、元の位置に戻る
    reread_budget = None           # 最後まで読んだ後の読み返し（注視の回数）
    quit_line = n_lines - 1 - int(rng.integers(1, 3)) if rng.random() < params["quit"] else None
    while t < limit_ms:
        dur = float(np.clip(rng.gamma(4.0, 230 * params["dur"] * speed / 4.0), 70, 900))
        fixations.append((line, ch, dur))
        t += dur + 35  # サッカードの時間
        if reread_budget is not None:
            reread_budget -= 1
            if reread_budget <= 0:
                break
        if quit_line is not None and saved is None and line >= max(quit_line, 0):
            break  # 最後まで読まずに終える（過信で起きやすい）
        if saved is not None:
            back_budget -= 1
            if back_budget <= 0:
                line, ch = saved
                saved = None
                continue
        r = rng.random()
        if r < params["reg"] and ch > 2:
            ch = max(0, ch - int(rng.integers(2, 9)))
        elif r < params["reg"] + params["lineback"] and line > 0 and saved is None:
            saved = (line, ch)
            line = int(rng.integers(0, line))
            ch = int(rng.integers(0, line_len[line]))
            back_budget = int(rng.integers(2, 6))
        else:
            ch += int(rng.integers(3, 9))
            if ch >= line_len[line]:  # 改行（行末から次の行頭へ）
                line += 2 if rng.random() < params["skip"] else 1
                ch = int(rng.integers(0, 3))
                if line >= n_lines:
                    if reread_budget is not None or rng.random() > params["reread"]:
                        break
                    reread_budget = int(rng.integers(5, 20))
                    line = int(rng.integers(0, n_lines))
                    ch = int(rng.integers(0, max(1, line_len[line])))
    # 画面が切り替わった直後、視線が前の画面のボタンの位置に残っている（本物のデータで見られた）
    if rng.random() < 0.7:
        fixations.insert(0, (None, None, float(rng.uniform(100, 400))))
    timeout = t >= limit_ms
    return fixations, min(t + rng.uniform(200, 600), limit_ms), timeout


def tobii_samples(rng, fixations, t0_us, rec_name, rec_t0_us, y_offset, bad_trial, idx_start):
    """注視リストを 60 Hz のサンプル行（Pro Lab の Data Export と同じ形）に変換する。"""
    rows, t, em_idx = [], t0_us + 150_000, idx_start
    pupil_base = rng.normal(3.2, 0.3)
    for line, ch, dur in fixations:
        if line is None:  # 前の画面のボタンの位置（本文より下、画面中央付近）
            fx, fy = 960 + rng.normal(0, 60), 800 + rng.normal(0, 20)
        else:
            fx = C.TEXT_LEFT_PX + 16 + ch * C.FONT_PX + C.FONT_PX / 2 + rng.normal(0, 10)
            fy = C.FIRST_LINE_TOP_PX + line * C.LINE_PITCH_PX + C.LINE_PITCH_PX / 2 + y_offset + rng.normal(0, BLUR["fix_sd"])
        n = max(1, round(dur * 1000 / SAMPLE_US))
        em_idx += 1
        for _ in range(n):
            lost = rng.random() < (0.45 if bad_trial else 0.02)
            rows.append([
                rec_name, int(t - rec_t0_us), int(t),
                "" if lost else round(fx + rng.normal(0, 6)), "" if lost else round(fy + rng.normal(0, 6)),
                "Invalid" if lost else "Valid", "Invalid" if lost else "Valid",
                "" if lost else round(pupil_base + rng.normal(0, 0.05), 3),
                "" if lost else round(pupil_base + rng.normal(0, 0.05), 3),
                "EyesNotFound" if lost else "Fixation", round(dur), em_idx,
                round(fx), round(fy),
            ])
            t += SAMPLE_US
        em_idx += 1
        for _ in range(2):  # サッカード
            rows.append([rec_name, int(t - rec_t0_us), int(t), round(fx + rng.normal(0, 30)),
                         round(fy + rng.normal(0, 10)), "Valid", "Valid", "", "",
                         "Saccade", 33, em_idx, "", ""])
            t += SAMPLE_US
    return rows, em_idx


def make_day(rng, pid, pnum, day, person, mode):
    day_dir = C.RESULTS_DIR / pid / "two_day" / f"day{day}"
    day_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{pid}_day{day}"

    # --- 行動データ（正誤と自信度）を先に作り、ラベルを決める ---
    trials = []
    conds = [c for _ in range(N_TRIALS_PER_DAY // 3) for c in CONDITIONS]
    for order, cond in enumerate(conds, start=1):
        p_correct = 0.25 + 0.75 / (1 + math.exp(-(1.0 + person["ability"] - 1.3 * DIFFICULTY[cond])))
        correct = int(rng.random() < p_correct)
        latent = 3.2 + person["conf_bias"] + 0.5 * (person["ability"] - DIFFICULTY[cond]) + rng.normal(0, 1.0)
        conf = int(np.clip(round(latent), 1, 5))
        # 本物の刺激と同じく、文章の長さは難易度によらず280〜320文字
        n_chars = int(rng.integers(280, 321))
        trials.append(dict(order=order, cond=cond, correct=correct, conf=conf, n_chars=n_chars,
                           trial_id=f"D{day}_{cond[0].upper()}{order:03d}"))
    mean_conf = np.mean([t["conf"] for t in trials])
    for t in trials:
        t["label"] = label_from(t["conf"], t["correct"], mean_conf)

    # --- 時間の流れに沿ってイベントログと視線を作る ---
    qpc0 = 50_000_000_000 + pnum * 10**9 + day * 10**8
    epoch0 = 1_795_000_000.0 + pnum * 86400 * 3 + day * 86400
    events, results, tobii_rows = [], [], {}
    qpc = qpc0
    segment, seg_start_qpc = 1, qpc0
    rec_name = f"{prefix}_rec{segment}"
    rec_t0 = qpc
    y_offset = person["y_offset"][day] + rng.normal(0, 3)
    em_idx = 0

    def ev(name, trial_id="", phase="", etype=""):
        events.append([epoch0 + (qpc - qpc0) / 1e6, round((qpc - qpc0) / 1e6, 3), name,
                       trial_id, phase, etype, int(qpc)])

    ev("SYNC", phase="sync", etype="sync")
    ev("RECORDING_SEGMENT_01_START", phase="recording", etype="start")
    for t in trials:
        n = t["order"]
        params = SIGNAL[t["label"]] if (mode == "signal" and t["label"]) else NEUTRAL
        # 同じ状態でも試行ごとに読み方はばらつく
        params = {k: v * rng.lognormal(0, 0.3) for k, v in params.items()}
        # 難しい文章ほどゆっくり読む（ラベルと無関係に入る、本物でも起きそうな差）
        params["dur"] *= {"easy": 1.00, "medium": 1.04, "hard": 1.08}[t["cond"]]
        fixations, read_ms, timeout = simulate_reading(
            rng, t["n_chars"], params, person["speed"], READING_TIME_LIMIT_SEC * 1000)
        bad = rng.random() < 0.03
        text_start = qpc
        ev(f"TEXT_{n}_START", t["trial_id"], "text", "start")
        trial_offset = y_offset + rng.normal(0, BLUR["trial_sd"])  # 試行ごとのドリフト（--blur で大きくなる）
        rows, em_idx = tobii_samples(rng, fixations, text_start, rec_name, rec_t0, trial_offset, bad, em_idx)
        tobii_rows.setdefault(rec_name, []).extend(r for r in rows if r[2] < text_start + read_ms * 1000)
        for remaining in (20, 5):
            if read_ms >= (READING_TIME_LIMIT_SEC - remaining) * 1000:
                qpc = text_start + (READING_TIME_LIMIT_SEC - remaining) * 1e6
                ev(f"TEXT_{n}_AUDIO_REQUEST_REMAINING_{remaining}S", t["trial_id"], "text", "audio_request")
        qpc = text_start + read_ms * 1000
        if timeout:
            ev(f"TEXT_{n}_TIMEOUT", t["trial_id"], "text", "timeout")
        ev(f"TEXT_{n}_END", t["trial_id"], "text", "end")
        times = {"text": (text_start, qpc)}
        for phase, name, dur in (("preconfidence", "PRECONFIDENCE", rng.uniform(2, 5)),
                                 ("question", "QUESTION", rng.uniform(6, 20)),
                                 ("questionnaire", "QUESTIONNAIRE", rng.uniform(3, 7))):
            start = qpc
            ev(f"{name}_{n}_START", t["trial_id"], phase, "start")
            qpc += dur * 1e6
            ev(f"{name}_{n}_END", t["trial_id"], phase, "end")
            times[phase] = (start, qpc)
        # 文章画面以外の視線も少し入れておく（切り出しが正しく動くかの確認用）
        tobii_rows[rec_name].append([rec_name, int(qpc - 1e6 - rec_t0), int(qpc - 1e6), 960, 540,
                                     "Valid", "Valid", 3.0, 3.0, "Fixation", 300, em_idx + 1, 960, 540])
        em_idx += 1

        def ts(phase, i):
            return epoch0 + (times[phase][i] - qpc0) / 1e6

        answer_correct = "ABCD"[n % 4]
        answer = answer_correct if t["correct"] else "ABCD"[(n + 1) % 4]
        results.append([
            pid, person["age"], person["gender"], t["trial_id"], t["cond"],
            round(rng.uniform(0, 1), 3), t["n_chars"], epoch0,
            ts("text", 0), ts("text", 1), ts("preconfidence", 0), ts("preconfidence", 1),
            ts("question", 0), ts("question", 1), ts("questionnaire", 0), ts("questionnaire", 1),
            *[round(ts(p, i) - epoch0, 3) for p in ("text", "preconfidence", "question", "questionnaire") for i in (0, 1)],
            round(read_ms / 1000, 3),
            *[round((times[p][1] - times[p][0]) / 1e6, 3) for p in ("preconfidence", "question", "questionnaire")],
            answer_correct, answer, t["correct"], t["conf"],
            int(np.clip(t["conf"] + rng.integers(-1, 2), 1, 5)),
            int(np.clip(t["conf"] + (1 if t["correct"] else -1) + rng.integers(-1, 2), 1, 5)),
            1920, 1080, day, f"day{day}", n, segment,
        ])
        # 30分ごとの大休憩 → 録画が分かれ、キャリブレーションもやり直し
        if (qpc - seg_start_qpc) / 1e6 >= BREAK_AFTER_SEC and n < N_TRIALS_PER_DAY:
            ev("BREAK_START", phase="break", etype="scheduled")
            ev(f"RECORDING_SEGMENT_{segment:02d}_END", phase="recording", etype="end")
            qpc += rng.uniform(300, 600) * 1e6
            segment += 1
            ev("BREAK_END", phase="break", etype="scheduled")
            ev("RESUME_SYNC", phase="sync", etype="resume_sync")
            ev(f"RECORDING_SEGMENT_{segment:02d}_START", phase="recording", etype="start")
            seg_start_qpc = qpc
            rec_name, rec_t0 = f"{prefix}_rec{segment}", qpc
            y_offset = person["y_offset"][day] + rng.normal(0, 3)
    ev(f"RECORDING_SEGMENT_{segment:02d}_END", phase="recording", etype="end")
    ev("EXPERIMENT_END", phase="experiment", etype="end")

    # 本文（実験アプリの <prefix>_selected_stimuli.csv と同じ形）。文字単位（E）の特徴量の計算に使う
    pool = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわを日本語文章読解視線研究実験結果理解"
    with (day_dir / f"{prefix}_selected_stimuli.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["presentation_order", "id", "condition", "length", "text"])
        for t in trials:
            chars, k = [], 0
            while len(chars) < t["n_chars"] - 1:
                k += 1
                chars.append("。" if k % int(rng.integers(25, 45)) == 0 else pool[int(rng.integers(len(pool)))])
            w.writerow([t["order"], t["trial_id"], t["cond"], t["n_chars"], "".join(chars) + "。"])
    with (day_dir / f"{prefix}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(RESULT_COLUMNS)
        w.writerows(results)
    with (day_dir / f"{prefix}_events.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(EVENT_COLUMNS)
        w.writerows(events)
    write_synced(day_dir, pid, day, events, tobii_rows)
    return [t["label"] for t in trials]


PHASE_NAMES = ("text", "preconfidence", "question", "questionnaire")
WINDOW_COLUMNS = ["participant_id", "session_day", "trial_id", "phase", "recording_segment",
                  "start_computer_us", "end_computer_us", "phase_duration_sec", "sample_count", "sync_method"]
SAMPLE_COLUMNS = ["participant_id", "session_day", "trial_id", "phase", "recording_segment", "computer_us",
                  "gaze_x", "gaze_y", "validity_left", "validity_right", "pupil_left_mm", "pupil_right_mm",
                  "movement_type", "movement_index", "fixation_x", "fixation_y"]


def write_synced(day_dir, pid, day, events, tobii_rows):
    """イベントログから画面区間を作り、視線のサンプルを区間ごとに割り当てて書き出す。"""
    ev = pd.DataFrame(events, columns=EVENT_COLUMNS)
    seg = ev["event"].str.extract(r"RECORDING_SEGMENT_(\d+)_START")[0].ffill().fillna(1).astype(int)
    ev = ev.assign(segment=seg)
    windows = []
    for (trial_id, phase), g in ev[ev["phase"].isin(PHASE_NAMES)].groupby(["trial_id", "phase"], sort=False):
        start = int(g.loc[g["event_type"] == "start", "qpc_us"].iloc[0])
        end = int(g.loc[g["event_type"] == "end", "qpc_us"].iloc[0])
        windows.append({"participant_id": pid, "session_day": day, "trial_id": trial_id, "phase": phase,
                        "recording_segment": int(g["segment"].iloc[0]), "start_computer_us": start,
                        "end_computer_us": end, "phase_duration_sec": round((end - start) / 1e6, 6),
                        "sync_method": "qpc"})
    windows.sort(key=lambda w: w["start_computer_us"])
    samples = pd.DataFrame([r for rows in tobii_rows.values() for r in rows], columns=TOBII_COLUMNS)
    samples = samples.sort_values(C.COL_TIMESTAMP, kind="stable")
    ts = samples[C.COL_TIMESTAMP].to_numpy()
    starts = np.array([w["start_computer_us"] for w in windows])
    ends = np.array([w["end_computer_us"] for w in windows])
    i = np.searchsorted(starts, ts, side="right") - 1
    ok = (i >= 0) & (ts <= ends[np.clip(i, 0, None)])
    samples, i = samples[ok], i[ok]
    renamed = pd.DataFrame({
        "computer_us": samples[C.COL_TIMESTAMP].to_numpy(),
        "gaze_x": samples["Gaze point X"].to_numpy(), "gaze_y": samples["Gaze point Y"].to_numpy(),
        "validity_left": samples[C.COL_VALIDITY_LEFT].to_numpy(),
        "validity_right": samples[C.COL_VALIDITY_RIGHT].to_numpy(),
        "pupil_left_mm": samples[C.COL_PUPIL_LEFT].to_numpy(),
        "pupil_right_mm": samples[C.COL_PUPIL_RIGHT].to_numpy(),
        "movement_type": samples[C.COL_EM_TYPE].to_numpy(),
        "movement_index": samples[C.COL_EM_INDEX].to_numpy(),
        "fixation_x": samples[C.COL_FIX_X].to_numpy(), "fixation_y": samples[C.COL_FIX_Y].to_numpy(),
        "_w": i,
    })
    counts = renamed["_w"].value_counts()
    meta = pd.DataFrame(windows)
    meta["sample_count"] = [int(counts.get(k, 0)) for k in range(len(windows))]
    renamed = renamed.join(meta[["participant_id", "session_day", "trial_id", "phase", "recording_segment"]], on="_w")
    sync = day_dir / "sync"
    sync.mkdir(parents=True, exist_ok=True)
    meta[WINDOW_COLUMNS].to_csv(sync / "phase_windows.csv", index=False, encoding="utf-8-sig")
    renamed[SAMPLE_COLUMNS].to_csv(sync / "synced_gaze_samples.csv", index=False, encoding="utf-8-sig")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["random", "signal"], required=True)
    ap.add_argument("--participants", type=int, default=15)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--blur", action="store_true",
                    help="縦方向の精度が低い参加者（P005など）を再現する: 試行ごとに視線全体が上下にずれ、注視ごとの誤差も大きい")
    args = ap.parse_args()
    if args.blur:
        BLUR.update(trial_sd=40, fix_sd=12)

    if C.RESULTS_DIR.exists():
        shutil.rmtree(C.RESULTS_DIR)
    rng = np.random.default_rng(args.seed)
    labels = []
    for pnum in range(1, args.participants + 1):
        pid = f"P{pnum:03d}"
        person = dict(
            ability=rng.normal(0, 0.7), conf_bias=rng.normal(0, 0.6),
            speed=float(rng.lognormal(0, 0.15)), age=int(rng.integers(20, 25)),
            gender=rng.choice(["男性", "女性"]),
            y_offset={1: rng.normal(0, 10), 2: rng.normal(0, 10)},  # 日ごとのキャリブレーションのずれ
        )
        for day in (1, 2):
            labels += make_day(rng, pid, pnum, day, person, args.mode)
        print(f"{pid} 完了")
    s = pd.Series([l if l else "除外(自信低・正答)" for l in labels]).value_counts()
    print(f"\nmode={args.mode} のラベル件数:\n{s.to_string()}")


if __name__ == "__main__":
    main()
