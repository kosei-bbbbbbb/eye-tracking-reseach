"""読書画面（文章を読んでいる画面）の視線から特徴量を計算する。make_features.py から呼ばれる。

調整のしかた
  1. 計算する特徴量のまとまり（A〜F）を切り替える        → ENABLED
  2. しきい値や画面の設定を変える                      → 「設定」の欄
  3. どの特徴量があるか・何を表すかを見る              → CATALOG（実行すると features_catalog.csv にも出る）
  4. 分類に使う特徴量を選ぶ                            → train_eval.py の FEATURES
     （compare_feature_sets.py では、A〜F のまとまりごとのセットが自動で作られる）

特徴量のまとまり
  A. 時間・量           B. 注視時間の分布      C. サッカード
  D. 読み戻し・行の動き E. 文字単位（AOI）      F. 瞳孔・まばたき
D の一部と E は、注視点の y 座標から「何行目か」を推定して使う（needs_line = True）。
縦方向の精度が低い参加者や録画区間では信用できないので、make_features.py が表示する注意と、
trial_features.csv の text_line_estimate_ok 列（1 = 推定が安定、0 = 不安定）を確認すること。

このファイルは標準ライブラリだけで動く（make_features.py と同じ）。
"""
import math
import re
import unicodedata
from collections import Counter, defaultdict
from statistics import fmean, median, pstdev

# ============================================================================
# 計算する特徴量のまとまり（False にすると、そのまとまりは計算しない）
# ============================================================================
ENABLED = {
    "A": True,   # 時間・量
    "B": True,   # 注視時間の分布
    "C": True,   # サッカード
    "D": True,   # 読み戻し・行の動き
    "E": True,   # 文字単位（AOI）
    "F": True,   # 瞳孔・まばたき
}

# ============================================================================
# 設定
# ============================================================================
# --- 画面のレイアウト（実験アプリ reading_experiment の設定値） ---
FONT_PX = 32                 # READING_FONT_PX（全角1文字の幅もほぼこの値）
LINE_PITCH_PX = 60           # READING_LINE_PITCH_PX（行の高さ）
TEXT_WIDTH_PX = 1720         # READING_MAX_WIDTH_PX（本文欄の幅。画面中央に置かれる）
FRAME_PADX_PX = 20           # 画面の左右の余白（clear_frame の padx）
TEXT_PADX_PX = 16            # 本文欄の内側の余白（Text の padx）
TEXT_BORDER_PX = 1           # 本文欄の枠線（Text の borderwidth）
HALF_WIDTH_PX = 18           # 半角文字（英数字）の幅のおおよその値。Meiryo はプロポーショナルなので近似
TEXT_MARGIN_PX = 40          # 本文欄の左右に許す誤差（これより外の注視は本文の外とみなす）

# --- 行の推定（D の一部と E で使う） ---
FIRST_LINE_MIN_SHARE = 0.25  # 最も注視の多い行の25%以上の注視がある行を「本文の行」とみなす

# --- 視線の動きの判定 ---
REGRESSION_MIN_PX = 32       # 同じ行で、これ以上左に戻ったら「行内の読み戻し」
REL_LINE_UP_PX = 45          # 1つ前の注視から、これ以上上に動いたら「前の行に戻った」（0.75行）
RETURN_SWEEP_MIN_DX = 600    # これ以上左に動き、上には動いていなければ「改行」
BIG_JUMP_LINES = 1.5         # 縦にこの行数以上（上下どちらでも）動いたら「大きなジャンプ」（2行以上の移動）

# --- 注視時間 ---
LONG_FIX_MS = 500            # これ以上の注視を「長い注視」とする
SHORT_FIX_MS = 150           # これ未満の注視を「短い注視」とする
FIX_MODE_BIN_MS = 20         # 注視時間の最頻値を求めるときの刻み（田中2025と同じ20ms）

# --- 文字単位（AOI） ---
AOI_CHARS = 1                # AOI の大きさ（何文字を1つの領域にするか）。1 = 文字単位。
                             # 60 Hz の機材では1文字（32px）だと位置の誤差で隣の文字に入りやすいので、
                             # 2〜3 にすると安定する（その場合「単語に近い単位」になる）
AOI_X_TOLERANCE_PX = 16      # 行の左右の端から、これだけ外れた注視までは端の AOI に入れる
SENTENCE_END = "。！？!?"    # 文の終わりとみなす文字（最後の文を決めるのに使う）

# --- 瞳孔・まばたき ---
PUPIL_BASELINE_S = 1.0       # 瞳孔の変化量の基準にする、画面が出てからの時間（秒）
PUPIL_SMOOTH_SAMPLES = 5     # 瞳孔が最大になった時点を探すときの移動中央値の幅（サンプル数）
BLINK_MIN_MS = 75            # 両目とも検出できない区間が、この長さ以上・
BLINK_MAX_MS = 500           # この長さ以下なら「まばたき」とみなす（長いものは視線が外れただけとみなす）

NOISE_WARN_PX = 25           # 行内の注視間の縦方向のばらつき（MAD）がこれ以上なら注意を表示

# ============================================================================
# 特徴量の一覧（カタログ）
#   name: 列名 / cat: まとまり / desc: 意味 / line: 行の推定を使うか / binary: 0か1の値か
# ============================================================================
CATALOG = [
    # ---- A. 時間・量 ----
    dict(name="text_read_time_s", cat="A", desc="読解時間（文章画面の表示時間、秒）"),
    dict(name="text_time_per_char_ms", cat="A", desc="1文字あたりの読解時間（ms）"),
    dict(name="text_timeout", cat="A", desc="45秒の時間切れになったか（0/1）", binary=True),
    dict(name="text_fixation_count", cat="A", desc="注視回数（全体）"),
    dict(name="text_fixations_per_char", cat="A", desc="1文字あたりの注視回数（本文欄の左右の範囲の注視）"),
    dict(name="text_fixations_per_sec", cat="A", desc="1秒あたりの注視回数"),
    dict(name="text_fixation_time_ratio", cat="A", desc="画面の表示時間のうち注視していた時間の割合"),
    dict(name="text_fixation_total_ms", cat="A", desc="注視時間の合計（ms）［田中2025: Fixation_Total_Time］"),
    dict(name="text_gaze_lost_ratio", cat="A", desc="視線を検出できなかった割合（60Hzで期待されるサンプル数に対して）"),
    # ---- B. 注視時間の分布 ----
    dict(name="text_fixation_mean_ms", cat="B", desc="注視時間の平均（ms）"),
    dict(name="text_fix_median_ms", cat="B", desc="注視時間の中央値（ms）"),
    dict(name="text_fixation_sd_ms", cat="B", desc="注視時間の標準偏差（ms）"),
    dict(name="text_fixation_max_ms", cat="B", desc="注視時間の最大値（ms）"),
    dict(name="text_fix_long_ratio", cat="B", desc=f"長い注視（{LONG_FIX_MS}ms以上）の割合"),
    dict(name="text_fix_short_ratio", cat="B", desc=f"短い注視（{SHORT_FIX_MS}ms未満）の割合"),
    dict(name="text_fix_skewness", cat="B", desc="注視時間の分布の歪度（正 = 長い注視が一部にある）"),
    dict(name="text_fix_mode_ms", cat="B", desc=f"注視時間の最頻値（{FIX_MODE_BIN_MS}ms刻み）［田中2025: Fixation_Duration_Mode］"),
    # ---- C. サッカード ----
    dict(name="text_sacc_amp_mean_px", cat="C", desc="注視から次の注視への移動距離の平均（px）"),
    dict(name="text_sacc_amp_sd_px", cat="C", desc="注視から次の注視への移動距離の標準偏差（px）"),
    dict(name="text_forward_saccade_mean_px", cat="C", desc="行内で右へ進むときの移動距離の平均（px）"),
    dict(name="text_sacc_vel_mean_pxps", cat="C", desc="サッカード中の視線の速度の平均（px/秒。60Hzなので目安）［田中2025: Saccade_Speed_Mean］"),
    dict(name="text_sacc_peak_vel_mean_pxps", cat="C", desc="サッカードごとの最大速度の平均（px/秒。60Hzなので目安）"),
    dict(name="text_sacc_vel_max_pxps", cat="C", desc="サッカードの最大速度の最大値（px/秒。60Hzなので目安）"),
    dict(name="text_saccade_count", cat="C", desc="サッカードの回数（Tobiiの判定）"),
    dict(name="text_saccades_per_sec", cat="C", desc="1秒あたりのサッカードの回数"),
    dict(name="text_vertical_move_mean_px", cat="C", desc="注視から次の注視への縦方向の移動量の平均（px、絶対値）"),
    dict(name="text_sac_fix_ratio", cat="C", desc="サッカードの回数 ÷（サッカード＋注視の回数）［田中2025: Sac_Fix_Ratio］"),
    dict(name="text_sacc_total_ms", cat="C", desc="サッカードの合計時間（ms。60Hzのサンプル数から計算）［田中2025: Saccade_Total_Time］"),
    dict(name="text_sacc_vel_sd_pxps", cat="C", desc="サッカード中の視線の速度の標準偏差（px/秒）［田中2025: Saccade_Speed_SD］"),
    dict(name="text_sacc_vel_range_pxps", cat="C", desc="サッカード中の視線の速度の最大 − 最小（px/秒）［田中2025: Saccade_Speed_Range］"),
    dict(name="text_fix_x_sd_px", cat="C", desc="注視の横（x）座標の標準偏差（px）［田中2025: Pos_X_SD］"),
    # ---- D. 読み戻し・行の動き ----
    dict(name="text_within_line_regressions", cat="D", desc="行内の読み戻しの回数"),
    dict(name="text_regression_rate", cat="D", desc="読み戻しの割合（行内＋前の行、注視の移動のうち）"),
    dict(name="text_regression_dist_mean_px", cat="D", desc="行内の読み戻しの距離の平均（px）"),
    dict(name="text_rel_line_regressions", cat="D", desc="前の行に戻った回数（相対的な動き）"),
    dict(name="text_rel_line_regressions_per_line", cat="D", desc="前の行に戻った回数（行数あたり、相対的な動き）"),
    dict(name="text_rel_line_regression_rate", cat="D", desc="前の行に戻った割合（注視の移動のうち、相対的な動き）"),
    dict(name="text_rel_line_returns_per_line", cat="D", desc="改行の回数（行数あたり、相対的な動き）"),
    dict(name="text_big_jumps", cat="D", desc=f"{BIG_JUMP_LINES}行以上の大きな縦のジャンプの回数（相対的な動き）"),
    dict(name="text_line_regressions_per_line", cat="D", desc="前の行に戻った回数（行数あたり、行番号で判定）", line=True),
    dict(name="text_line_coverage", cat="D", desc="注視した行の割合", line=True),
    dict(name="text_reached_last_line", cat="D", desc="最後の行まで注視したか（0/1）", line=True, binary=True),
    dict(name="text_reread_fixation_ratio", cat="D", desc="すでに読んだ行への注視の割合（再読）", line=True),
    dict(name="text_first_pass_ratio", cat="D", desc="最後の行に初めて着くまでの注視時間の割合（最初の通し読み）", line=True),
    dict(name="text_off_text_fixation_ratio", cat="D", desc="本文の外への注視の割合", line=True),
    # ---- E. 文字単位（AOI） ----
    dict(name="text_aoi_first_fix_ms", cat="E", desc="AOIごとの最初の注視の長さの平均（ms）", line=True),
    dict(name="text_aoi_gaze_duration_ms", cat="E", desc="最初の通し読みでの合計注視時間（gaze duration）の平均（ms）", line=True),
    dict(name="text_aoi_total_time_ms", cat="E", desc="AOIごとの総注視時間の平均（ms）", line=True),
    dict(name="text_aoi_skip_ratio", cat="E", desc="最初の通し読みで読み飛ばしたAOIの割合", line=True),
    dict(name="text_aoi_refix_ratio", cat="E", desc="2回以上注視されたAOIの割合（注視されたAOIのうち）", line=True),
    dict(name="text_aoi_coverage", cat="E", desc="1回以上注視されたAOIの割合（全AOIのうち）", line=True),
    dict(name="text_aoi_first_half_ratio", cat="E", desc="総注視時間のうち、文章の前半への割合", line=True),
    dict(name="text_aoi_last_sentence_rel", cat="E", desc="最後の文への注視時間の割合 ÷ 最後の文の文字数の割合（1 = 文字数どおり）", line=True),
    # ---- F. 瞳孔・まばたき ----
    dict(name="text_pupil_mean_mm", cat="F", desc="瞳孔径の平均（mm）"),
    dict(name="text_pupil_sd_mm", cat="F", desc="瞳孔径の標準偏差（mm）［田中2025: Pupil_Diameter_SD］"),
    dict(name="text_pupil_max_mm", cat="F", desc="瞳孔径の最大値（mm）"),
    dict(name="text_pupil_change_mean_mm", cat="F", desc=f"最初の{PUPIL_BASELINE_S}秒を基準にした瞳孔径の変化量の平均（mm）"),
    dict(name="text_pupil_change_max_mm", cat="F", desc=f"最初の{PUPIL_BASELINE_S}秒を基準にした瞳孔径の変化量の最大値（mm）"),
    dict(name="text_pupil_peak_time_s", cat="F", desc="瞳孔径が最大になった時点（画面が出てからの秒）"),
    dict(name="text_pupil_half_diff_mm", cat="F", desc="瞳孔径の平均の、後半 − 前半（mm）"),
    dict(name="text_pupil_lr_diff_mm", cat="F", desc="左右の瞳孔径の差の平均（mm、絶対値）"),
    dict(name="text_blink_count", cat="F", desc=f"まばたきの回数（両目とも検出できない{BLINK_MIN_MS}〜{BLINK_MAX_MS}msの区間）"),
    dict(name="text_blinks_per_min", cat="F", desc="1分あたりのまばたきの回数"),
]
for _c in CATALOG:
    _c.setdefault("line", False)
    _c.setdefault("binary", False)
CATEGORY_NAMES = {"A": "時間・量", "B": "注視時間の分布", "C": "サッカード",
                  "D": "読み戻し・行の動き", "E": "文字単位（AOI）", "F": "瞳孔・まばたき"}


def enabled_catalog():
    return [c for c in CATALOG if ENABLED.get(c["cat"], False)]


def z_columns():
    """標準化（z_・zc_）する列。0/1 の特徴量以外のすべて。"""
    return ["reading_time_sec", "answer_time_sec"] + [c["name"] for c in enabled_catalog() if not c["binary"]]


# ============================================================================
# 共通の小さな関数
# ============================================================================
def _num(v):
    try:
        x = float(str(v).replace(",", "."))
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _valid(v):
    return str(v or "").strip().casefold() in ("valid", "0", "0.0")


def _mean(xs):
    return fmean(xs) if xs else None


def _sd(xs):
    return pstdev(xs) if len(xs) > 1 else None


def _skew(xs):
    if len(xs) < 3:
        return None
    m, s = fmean(xs), pstdev(xs)
    return sum(((x - m) / s) ** 3 for x in xs) / len(xs) if s > 0 else None


def text_origin_x(screen_w):
    """本文の1文字目の左端の x 座標（実験アプリのレイアウトから計算）。"""
    frame_w = screen_w - 2 * FRAME_PADX_PX
    body_left = FRAME_PADX_PX + (frame_w - TEXT_WIDTH_PX) / 2
    return body_left + TEXT_BORDER_PX + TEXT_PADX_PX


def text_x_range(trial):
    center = float(trial["screen_width"]) / 2
    return center - TEXT_WIDTH_PX / 2 - TEXT_MARGIN_PX, center + TEXT_WIDTH_PX / 2 + TEXT_MARGIN_PX


def char_width(ch):
    return FONT_PX if unicodedata.east_asian_width(ch) in ("F", "W", "A") else HALF_WIDTH_PX


def display_text(raw):
    """実験アプリと同じ方法で、表示される本文を作る（改行を取り除く）。"""
    t = re.sub(r"(?<=[A-Za-z0-9])\r?\n(?=[A-Za-z0-9])", " ", raw)
    return "".join(t.splitlines())


def layout(text, screen_w):
    """表示される各文字の行と左右の x 座標を計算する（Tk の wrap="char" と同じく、入らなければ次の行へ）。
    戻り値: [(文字の位置, 行, 左端x, 右端x), ...]"""
    x0 = text_origin_x(screen_w)
    usable = TEXT_WIDTH_PX - 2 * (TEXT_PADX_PX + TEXT_BORDER_PX)
    out, line, cur = [], 0, 0.0
    for i, ch in enumerate(text):
        w = char_width(ch)
        if cur + w > usable and cur > 0:
            line, cur = line + 1, 0.0
        out.append((i, line, x0 + cur, x0 + cur + w))
        cur += w
    return out


# ============================================================================
# 1試行ごとに、サンプルと注視から計算する特徴量（A・B・C・F と、D のうち行番号を使わないもの）
# ============================================================================
def trial_features(samples, fixations, trial, window, hz, base):
    """samples: 同期済みの視線サンプル（その画面の分）、fixations: 時間順の注視（x, y, dwell, start）、
    base: make_features.metrics() の結果（注視回数など、もとからある値）。"""
    out = {}
    duration = float(window["phase_duration_sec"])
    length = _num(trial.get("length")) or None
    period = 1_000_000 / hz
    durs = [f["dwell"] for f in fixations]
    lo, hi = text_x_range(trial)
    inside = [f for f in fixations if lo <= f["x"] <= hi]

    if ENABLED["A"]:
        total_fix_s = sum(durs) / 1000 if fixations else None
        valid_ratio = _num(base.get("valid_expected_ratio"))
        out.update({
            "text_read_time_s": duration,
            "text_time_per_char_ms": duration * 1000 / length if length else None,
            "text_fixations_per_char": len(inside) / length if length and fixations else None,
            "text_fixation_time_ratio": total_fix_s / duration if total_fix_s is not None and duration else None,
            "text_fixation_total_ms": sum(durs) if fixations else None,
            "text_gaze_lost_ratio": 1 - min(1.0, valid_ratio) if valid_ratio is not None else None,
        })

    if ENABLED["B"]:
        out.update({
            "text_fix_median_ms": median(durs) if durs else None,
            "text_fix_long_ratio": sum(d >= LONG_FIX_MS for d in durs) / len(durs) if durs else None,
            "text_fix_short_ratio": sum(d < SHORT_FIX_MS for d in durs) / len(durs) if durs else None,
            "text_fix_skewness": _skew(durs),
            "text_fix_mode_ms": fixation_mode(durs),
        })

    if ENABLED["C"]:
        amps = [math.hypot(b["x"] - a["x"], b["y"] - a["y"]) for a, b in zip(inside, inside[1:])]
        vert = [abs(b["y"] - a["y"]) for a, b in zip(inside, inside[1:])]
        vel_all, peaks = saccade_velocities(samples, period)
        n_sacc = _num(base.get("saccade_count"))
        n_fix = _num(base.get("fixation_count"))
        n_sacc_samples = sum("saccade" == (r.get("movement_type") or "").strip().casefold() for r in samples)
        xs_all = [f["x"] for f in fixations]
        out.update({
            "text_sac_fix_ratio": n_sacc / (n_sacc + n_fix) if n_sacc is not None and n_fix is not None and n_sacc + n_fix else None,
            "text_sacc_total_ms": n_sacc_samples * period / 1000 if n_sacc is not None else None,
            "text_sacc_vel_sd_pxps": _sd(vel_all),
            "text_sacc_vel_range_pxps": max(vel_all) - min(vel_all) if vel_all else None,
            "text_fix_x_sd_px": _sd(xs_all),
            "text_sacc_amp_mean_px": _mean(amps),
            "text_sacc_amp_sd_px": _sd(amps),
            "text_sacc_vel_mean_pxps": _mean(vel_all),
            "text_sacc_peak_vel_mean_pxps": _mean(peaks),
            "text_sacc_vel_max_pxps": max(peaks) if peaks else None,
            "text_saccades_per_sec": n_sacc / duration if n_sacc is not None and duration else None,
            "text_vertical_move_mean_px": _mean(vert),
        })

    if ENABLED["D"]:
        out.update(relative_line_moves(inside, trial))

    if ENABLED["F"]:
        out.update(pupil_blink_features(samples, window, period))
    return out


def fixation_mode(durs):
    """注視時間を FIX_MODE_BIN_MS 刻みに切り下げたときの最頻値（同数のときは短いほう）。田中（2025）と同じ定義。"""
    if not durs:
        return None
    counts = Counter(math.floor(d / FIX_MODE_BIN_MS) * FIX_MODE_BIN_MS for d in durs)
    top = max(counts.values())
    return min(k for k, c in counts.items() if c == top)


def saccade_velocities(samples, period):
    """サッカードに入っているサンプル間の速度（px/秒）と、サッカードごとの最大速度を返す。
    60 Hz では1回のサッカードに1〜3サンプルしかないので、値は目安。"""
    pts = []
    for r in samples:
        x, y = _num(r.get("gaze_x")), _num(r.get("gaze_y"))
        mt = (r.get("movement_type") or "").strip().casefold()
        pts.append((int(r["computer_us"]), x, y, mt, r.get("movement_index")))
    per_sacc = defaultdict(list)
    vel_all = []
    for (t0, x0, y0, m0, i0), (t1, x1, y1, m1, i1) in zip(pts, pts[1:]):
        if None in (x0, y0, x1, y1) or not 0 < t1 - t0 <= 1.5 * period:
            continue
        if "saccade" not in (m0, m1):
            continue
        v = math.hypot(x1 - x0, y1 - y0) / ((t1 - t0) / 1e6)
        vel_all.append(v)
        for m, i in ((m0, i0), (m1, i1)):
            if m == "saccade" and i:
                per_sacc[i].append(v)
    return vel_all, [max(v) for v in per_sacc.values()]


def relative_line_moves(inside, trial):
    """行番号を使わず、隣り合う注視の相対的な動きだけで計算する、読み戻し・行の動きの特徴量。"""
    keys = ("text_within_line_regressions", "text_regression_dist_mean_px", "text_rel_line_regressions",
            "text_rel_line_regressions_per_line", "text_rel_line_regression_rate",
            "text_rel_line_returns_per_line", "text_big_jumps")
    if len(inside) < 2:
        return {**dict.fromkeys(keys), "_dy_forward": []}
    n_lines = trial_n_lines(trial)
    ups = returns = within = jumps = 0
    reg_dist, dy_forward = [], []
    for a, b in zip(inside, inside[1:]):
        dx, dy = b["x"] - a["x"], b["y"] - a["y"]
        if abs(dy) >= BIG_JUMP_LINES * LINE_PITCH_PX:
            jumps += 1
        if dy <= -REL_LINE_UP_PX:
            ups += 1
        elif dx <= -RETURN_SWEEP_MIN_DX:
            returns += 1
        elif abs(dy) < LINE_PITCH_PX / 2 and dx <= -REGRESSION_MIN_PX:
            within += 1
            reg_dist.append(-dx)
        elif 0 < dx < RETURN_SWEEP_MIN_DX and abs(dy) < LINE_PITCH_PX / 2:
            dy_forward.append(dy)
    return {
        "text_within_line_regressions": within,
        "text_regression_dist_mean_px": _mean(reg_dist),
        "text_rel_line_regressions": ups,
        "text_rel_line_regressions_per_line": ups / n_lines,
        "text_rel_line_regression_rate": ups / (len(inside) - 1),
        "text_rel_line_returns_per_line": returns / n_lines,
        "text_big_jumps": jumps,
        "_dy_forward": dy_forward,
    }


def trial_n_lines(trial):
    """行数。本文があればレイアウトから、なければ文字数 ÷ 1行の全角文字数で推定する。"""
    n = trial.get("_n_lines_layout")
    if n:
        return n
    usable = TEXT_WIDTH_PX - 2 * (TEXT_PADX_PX + TEXT_BORDER_PX)
    per_line = int(usable // FONT_PX)
    return max(1, math.ceil((_num(trial.get("length")) or per_line) / per_line))


def pupil_blink_features(samples, window, period):
    start = int(window["start_computer_us"])
    end = int(window["end_computer_us"])
    times, pupil, lr = [], [], []
    blink_runs, run_start, run_last = [], None, None
    for r in samples:
        t = int(r["computer_us"])
        left, right = _valid(r.get("validity_left")), _valid(r.get("validity_right"))
        pl, pr = _num(r.get("pupil_left_mm")), _num(r.get("pupil_right_mm"))
        d = [v for v, ok in ((pl, left), (pr, right)) if ok and v is not None and v > 0]
        if d:
            times.append((t - start) / 1e6)
            pupil.append(fmean(d))
        if left and right and pl and pr and pl > 0 and pr > 0:
            lr.append(abs(pl - pr))
        lost = not left and not right and bool(r.get("validity_left") or r.get("validity_right"))
        if lost:
            run_start = t if run_start is None else run_start
            run_last = t
        elif run_start is not None:
            blink_runs.append((run_last - run_start) / 1000 + period / 1000)
            run_start = None
    if run_start is not None:
        blink_runs.append((run_last - run_start) / 1000 + period / 1000)
    duration_min = (end - start) / 60e6
    blinks = sum(BLINK_MIN_MS <= d <= BLINK_MAX_MS for d in blink_runs)
    out = {"text_pupil_sd_mm": _sd(pupil), "text_pupil_max_mm": max(pupil) if pupil else None,
           "text_pupil_lr_diff_mm": _mean(lr), "text_blink_count": blinks,
           "text_blinks_per_min": blinks / duration_min if duration_min > 0 else None,
           "text_pupil_change_mean_mm": None, "text_pupil_change_max_mm": None,
           "text_pupil_peak_time_s": None, "text_pupil_half_diff_mm": None}
    if not pupil:
        return out
    base = [p for t, p in zip(times, pupil) if t <= PUPIL_BASELINE_S]
    if base:
        b = fmean(base)
        out["text_pupil_change_mean_mm"] = fmean(pupil) - b
        out["text_pupil_change_max_mm"] = max(pupil) - b
    k = PUPIL_SMOOTH_SAMPLES // 2
    smooth = [median(pupil[max(0, i - k): i + k + 1]) for i in range(len(pupil))]
    out["text_pupil_peak_time_s"] = times[max(range(len(smooth)), key=smooth.__getitem__)]
    mid = (end - start) / 2e6
    first = [p for t, p in zip(times, pupil) if t < mid]
    second = [p for t, p in zip(times, pupil) if t >= mid]
    if first and second:
        out["text_pupil_half_diff_mm"] = fmean(second) - fmean(first)
    return out


# ============================================================================
# 1日分まとめて計算する特徴量（行の推定が必要なもの: D の一部と E）
# ============================================================================
def line_phase(ys):
    """y 座標の60px周期の位相から、行の境界のずれ（0〜LINE_PITCH_PX）を求める。"""
    if not ys:
        return 0.0
    w = 2 * math.pi / LINE_PITCH_PX
    c = sum(math.cos(w * y) for y in ys)
    s = sum(math.sin(w * y) for y in ys)
    return (math.atan2(s, c) / w - LINE_PITCH_PX / 2) % LINE_PITCH_PX


def add_session_features(trial_rows, text_fixations, texts):
    """1日分の試行に、行の推定を使う特徴量を追加する。録画区間（＝キャリブレーション）ごとに行の境界を推定する。
    texts: trial_id → 表示される本文（なければ None）。戻り値: 録画区間ごとの1行目の上端 [px]。"""
    for row in trial_rows:
        text = texts.get(row["trial_id"])
        row["_layout"] = layout(text, float(row["screen_width"])) if text else None
        row["_text"] = text
        if row["_layout"]:
            row["_n_lines_layout"] = row["_layout"][-1][1] + 1
    by_segment = defaultdict(list)
    for row in trial_rows:
        by_segment[row["recording_segment"]].append(row)
    tops = {}
    for seg, rows in by_segment.items():
        ys = []
        for row in rows:
            lo, hi = text_x_range(row)
            ys += [f["y"] for f in text_fixations[row["trial_id"]] if lo <= f["x"] <= hi]
        phase = line_phase(ys)
        # 1行目 = 注視が多く集まっている行のうち一番上の行。
        bins = Counter(math.floor((y - phase) / LINE_PITCH_PX) for y in ys)
        busiest = max(bins.values()) if bins else 0
        dense = [b for b, n in bins.items() if n >= FIRST_LINE_MIN_SHARE * busiest]
        first_bin = min(dense) if dense else None
        top = None if first_bin is None else phase + first_bin * LINE_PITCH_PX
        tops[seg] = top
        for row in rows:
            fx = text_fixations[row["trial_id"]]
            row["text_n_lines_est"] = trial_n_lines(row)
            row["text_line_top_px"] = top
            if ENABLED["D"]:
                row.update(line_index_features(row, fx, phase, first_bin))
            if ENABLED["E"]:
                row.update(aoi_features(row, fx, phase, first_bin))
    vals = [v for v in tops.values() if v is not None]
    ok = int(bool(vals) and max(vals) - min(vals) < LINE_PITCH_PX / 2)
    for row in trial_rows:
        row["text_line_estimate_ok"] = ok
        for k in ("_layout", "_text", "_n_lines_layout"):
            row.pop(k, None)
    return tops


def fixation_lines(row, fixations, phase, first_bin, n_lines):
    """各注視の行番号（0始まり）。本文の外は None。"""
    lo, hi = text_x_range(row)
    out = []
    for f in fixations:
        line = math.floor((f["y"] - phase) / LINE_PITCH_PX) - first_bin
        out.append(line if lo <= f["x"] <= hi and 0 <= line <= n_lines else None)  # 1行の余裕
    return out


def line_index_features(row, fixations, phase, first_bin):
    names = ("text_line_regressions_per_line", "text_line_coverage", "text_reached_last_line",
             "text_reread_fixation_ratio", "text_first_pass_ratio", "text_off_text_fixation_ratio")
    n_lines = trial_n_lines(row)
    if not fixations or first_bin is None:
        return dict.fromkeys(names)
    lines_all = fixation_lines(row, fixations, phase, first_bin, n_lines)
    pairs = [(l, f["dwell"]) for l, f in zip(lines_all, fixations) if l is not None]
    if not pairs:
        return {**dict.fromkeys(names), "text_off_text_fixation_ratio": 1.0}
    lines = [l for l, _ in pairs]
    dwell = [d for _, d in pairs]
    running, reread = -1, 0
    for line in lines:
        reread += line < running
        running = max(running, line)
    last = next((i for i, line in enumerate(lines) if line >= n_lines - 1), None)
    total = sum(dwell)
    return {
        "text_line_regressions_per_line": sum(b < a for a, b in zip(lines, lines[1:])) / n_lines,
        "text_line_coverage": min(1.0, len(set(l for l in lines if l < n_lines)) / n_lines),
        "text_reached_last_line": int(last is not None),
        "text_reread_fixation_ratio": reread / len(lines),
        "text_first_pass_ratio": sum(dwell[:last + 1]) / total if last is not None and total else 1.0,
        "text_off_text_fixation_ratio": 1 - len(lines) / len(fixations),
    }


def build_aois(lay):
    """文字のレイアウトから AOI を作る（同じ行の連続した AOI_CHARS 文字を1つにまとめる）。
    戻り値: [{"line", "left", "right", "chars": [文字の位置...]}, ...]（文章の順）"""
    aois = []
    for line in sorted({l for _, l, _, _ in lay}):
        cells = [c for c in lay if c[1] == line]
        for k in range(0, len(cells), AOI_CHARS):
            part = cells[k:k + AOI_CHARS]
            aois.append({"line": line, "left": part[0][2], "right": part[-1][3], "chars": [c[0] for c in part]})
    return aois


def last_sentence_start(text):
    ends = [i for i, ch in enumerate(text) if ch in SENTENCE_END]
    if not ends:
        return None
    if ends[-1] == len(text) - 1:
        return ends[-2] + 1 if len(ends) >= 2 else 0
    return ends[-1] + 1


def aoi_features(row, fixations, phase, first_bin):
    names = [c["name"] for c in CATALOG if c["cat"] == "E"]
    lay = row.get("_layout")
    if not lay or not fixations or first_bin is None:
        return dict.fromkeys(names)
    aois = build_aois(lay)
    n_lines = lay[-1][1] + 1
    by_line = defaultdict(list)
    for i, a in enumerate(aois):
        by_line[a["line"]].append(i)
    # 各注視を AOI に割り当てる
    seq = []
    for f, line in zip(fixations, fixation_lines(row, fixations, phase, first_bin, n_lines)):
        if line is None or line >= n_lines:
            continue
        ids = by_line[line]
        if f["x"] < aois[ids[0]]["left"] - AOI_X_TOLERANCE_PX or f["x"] > aois[ids[-1]]["right"] + AOI_X_TOLERANCE_PX:
            continue
        hit = next((i for i in ids if aois[i]["left"] <= f["x"] < aois[i]["right"]), None)
        if hit is None:
            hit = ids[0] if f["x"] < aois[ids[0]]["left"] else ids[-1]
        seq.append((hit, f["dwell"]))
    if not seq:
        return dict.fromkeys(names)
    first_fix, total, count, gaze = {}, defaultdict(float), Counter(), {}
    furthest = -1
    i = 0
    while i < len(seq):
        a, d = seq[i]
        count[a] += 1
        total[a] += d
        if a not in first_fix:
            first_fix[a] = d
            if a > furthest:  # 最初の通し読みで初めて入った（より後ろの AOI をまだ見ていない）
                j, g = i, 0.0
                while j < len(seq) and seq[j][0] == a:
                    g += seq[j][1]
                    j += 1
                gaze[a] = g
        furthest = max(furthest, a)
        i += 1
    n_aoi = len(aois)
    reached = range(0, max(first_fix) + 1)
    skipped = sum(1 for a in reached if a not in gaze)
    all_time = sum(total.values())
    text = row.get("_text") or ""
    half = len(text) / 2
    first_half = sum(t for a, t in total.items() if aois[a]["chars"][0] < half)
    ls = last_sentence_start(text)
    last_rel = None
    if ls is not None and all_time > 0 and len(text) - ls > 0:
        last_time = sum(t for a, t in total.items() if aois[a]["chars"][0] >= ls)
        last_rel = (last_time / all_time) / ((len(text) - ls) / len(text))
    return {
        "text_aoi_first_fix_ms": fmean(first_fix.values()),
        "text_aoi_gaze_duration_ms": fmean(gaze.values()) if gaze else None,
        "text_aoi_total_time_ms": fmean(total.values()),
        "text_aoi_skip_ratio": skipped / len(reached),
        "text_aoi_refix_ratio": sum(c >= 2 for c in count.values()) / len(count),
        "text_aoi_coverage": len(count) / n_aoi,
        "text_aoi_first_half_ratio": first_half / all_time if all_time else None,
        "text_aoi_last_sentence_rel": last_rel,
    }


def load_texts(session, prefix):
    """実験アプリが保存した出題計画（<prefix>_selected_stimuli.csv）から、試行ID → 表示される本文 を作る。
    ファイルがなければ空（E の特徴量は計算されず、行数は文字数から推定する）。"""
    import csv
    path = session / f"{prefix}_selected_stimuli.csv"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {r["id"].strip(): display_text(r["text"]) for r in csv.DictReader(f) if r.get("text")}