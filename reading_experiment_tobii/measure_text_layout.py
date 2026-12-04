"""
実験プログラムの読書画面と同じレイアウトを作り、本文の位置を画面座標[px]で測る。

使い方（実験と同じPC・同じモニター・同じ表示倍率で実行すること）:
    実行ボタン（引数なし）で動かすと、問題CSVを選ぶ画面が出る（Ctrlで複数選択できる）。
    コマンドで指定する場合: python measure_text_layout.py day1の120問.csv day2の120問.csv

出力: このスクリプトと同じフォルダの text_layout.csv（1行 = 1文章）
    id                 問題ID
    first_char_x       1文字目の左端（画面座標）
    first_line_top     1行目の上端（画面座標）
    line_pitch         行の間隔（1行目と2行目の上端の差）
    glyph_height       1行のうち文字が描かれる高さ（フォントの linespace）
    n_lines            画面上の行数（折り返し後）
    line_tops          各行の上端（; 区切り）
    line_starts_x      各行の1文字目の左端（; 区切り）

実験プログラム本体は変更しない。参加者がいないときに実行する。
"""

import csv
import re
import sys
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path

# 実験プログラムと同じ設定値（変更したらここも合わせる）
READING_FONT_PX = 32
READING_LINE_PITCH_PX = 60
READING_MAX_WIDTH_PX = 1720


def build_reading_screen(root):
    """実験プログラムの show_text() と同じ順番・同じ設定でウィジェットを並べる"""
    frame = tk.Frame(root)
    frame.pack(fill="both", expand=True, padx=20, pady=20)
    tk.Label(frame, text=" ", font=("Meiryo", 14, "bold")).pack(pady=5)
    tk.Label(frame, text=" ", font=("Meiryo", 12)).pack(pady=5)
    tk.Button(frame, text="読み終わった", font=("Meiryo", 12)).pack(side="bottom", pady=(10, 0))

    body_font = tkfont.Font(family="Meiryo", size=-READING_FONT_PX)
    extra_spacing = max(0, READING_LINE_PITCH_PX - body_font.metrics("linespace"))
    root.update_idletasks()
    body_width = min(READING_MAX_WIDTH_PX, max(200, frame.winfo_width() - 40))
    body = tk.Frame(frame, width=body_width)
    body.pack(fill="y", expand=True, pady=(0, 4))
    body.pack_propagate(False)
    text = tk.Text(body, wrap="char", font=body_font, width=1, height=1,
                   spacing1=0, spacing2=extra_spacing, spacing3=extra_spacing,
                   padx=16, pady=10, borderwidth=1, relief="solid",
                   background="white", foreground="black")
    text.body_font = body_font
    text.pack(side="left", fill="both", expand=True)
    return text, body_font


def to_display_text(raw):
    """実験プログラムと同じ改行処理"""
    t = re.sub(r"(?<=[A-Za-z0-9])\r?\n(?=[A-Za-z0-9])", " ", raw)
    return "".join(t.splitlines())


def measure(text, root, raw):
    text.config(state="normal")
    text.delete("1.0", "end")
    text.insert("1.0", to_display_text(raw))
    text.config(state="disabled")
    text.yview_moveto(0)
    root.update_idletasks()
    root.update()

    ox, oy = text.winfo_rootx(), text.winfo_rooty()
    tops, starts = [], []
    idx = "1.0"
    while True:
        info = text.dlineinfo(idx)      # (x, y, 幅, 高さ, ベースライン)。y は行の上端
        if info is None:                # 画面外（1画面に収まっていない）
            break
        bbox = text.bbox(idx)           # 行の1文字目の箱
        tops.append(oy + info[1])
        starts.append(ox + (bbox[0] if bbox else info[0]))
        # 本文は改行を除いた1つの論理行なので、「次の表示行の先頭」は display linestart で取る
        # （linestart だと論理行の先頭＝1文字目に戻ってしまう）
        nxt = text.index(f"{idx} +1 display lines display linestart")
        if text.compare(nxt, "<=", idx) or text.compare(nxt, ">=", "end - 1 char"):
            break
        idx = nxt
    overflow = text.yview()[1] < 0.999
    return tops, starts, overflow


def main(paths):
    root = tk.Tk()
    try:
        root.state("zoomed")
    except tk.TclError:
        root.geometry(f"{root.winfo_screenwidth()}x{root.winfo_screenheight()}+0+0")
    root.update()
    text, body_font = build_reading_screen(root)
    root.update()

    print(f"画面サイズ（Tkから見た値）: {root.winfo_screenwidth()} x {root.winfo_screenheight()}")
    print(f"1インチあたりのピクセル数: {root.winfo_fpixels('1i'):.1f}（96なら表示倍率100%として扱われている）")
    print(f"フォントの linespace: {body_font.metrics('linespace')} px")

    rows = []
    for p in paths:
        with open(p, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                tops, starts, overflow = measure(text, root, r["text"])
                if not tops:
                    continue
                rows.append({
                    "id": r["id"].strip(),
                    "first_char_x": starts[0],
                    "first_line_top": tops[0],
                    "line_pitch": (tops[1] - tops[0]) if len(tops) > 1 else "",
                    "glyph_height": body_font.metrics("linespace"),
                    "n_lines": len(tops),
                    "overflow": int(overflow),
                    "line_tops": ";".join(map(str, tops)),
                    "line_starts_x": ";".join(map(str, starts)),
                })
    root.destroy()

    out = Path(__file__).resolve().parent / "text_layout.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    xs = sorted({r["first_char_x"] for r in rows})
    ys = sorted({r["first_line_top"] for r in rows})
    pitches = sorted({r["line_pitch"] for r in rows if r["line_pitch"] != ""})
    print(f"\n{len(rows)}文章を測定 → {out}")
    print(f"1文字目の左端 x: {xs}")
    print(f"1行目の上端 y:   {ys}")
    print(f"行の間隔:        {pitches}")
    print(f"行数の範囲:      {min(r['n_lines'] for r in rows)}〜{max(r['n_lines'] for r in rows)}")
    if any(r["overflow"] for r in rows):
        print("！1画面に収まっていない文章があります（overflow=1）")


def choose_csvs():
    """引数が無いときは、問題CSVを選ぶ画面を出す。"""
    from tkinter import filedialog
    picker = tk.Tk()
    picker.withdraw()
    paths = filedialog.askopenfilenames(
        parent=picker, title="問題CSVを選択（day1・day2・練習用など、Ctrlで複数選択）",
        filetypes=[("CSVファイル", "*.csv"), ("すべてのファイル", "*.*")])
    picker.destroy()
    return list(paths)


if __name__ == "__main__":
    paths = sys.argv[1:] or choose_csvs()
    if not paths:
        sys.exit("問題CSVが選ばれなかったので終了します。")
    main(paths)