"""資料用の図を3枚作る（2026-12-16 追加。読むだけ）。

  python make_figures.py --output figures

読むもの：a02_score_20261216/score.json（A02 の全フレームの集計、問い4）、a02_score_k_20261216/score_k.json（追加の正解）
  fig_replaced.png ：方式ごとの、LK・速度の予測のうち bridge で置き換えられた割合（A02、全9,840フレーム）
  fig_shown.png    ：方式ごとの、表示した枠の出どころ（A02、100%積み上げ横棒）
  fig_kept.png     ：LK・速度の予測の位置がそのまま表示されたフレームの、正解での内訳（追加の正解766枚）
色は dataviz の既定の分類色（1〜4番：青・橙・青緑・黄）。色覚の違いでも隣どうしが区別できることを検査済み。
数値は図の中にも書き、README に同じ値の表を載せている。
"""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
ORDER = ["g", "roi15", "template", "nolk", "full30", "roi30", "template_roi30"]
NAME = {"g": "g", "roi15": "roi15", "template": "template ※", "nolk": "nolk ※", "full30": "full30", "roi30": "roi30",
        "template_roi30": "template_roi30 ※"}
FOOT = "※ template 系の「LK」はテンプレートで追った位置、nolk の「LK」は等速で予測した位置"


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=.8)
    ax.set_axisbelow(True)


def stacked(rows, parts, path, xlabel, legend_cols=2):
    """rows: [(ラベル, {key: 数})]、parts: [(凡例, key, 色, 文字色)]。各行を100%に積み上げる。"""
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(9, .55 * len(rows) + 1.9), dpi=150)
    left = [0.] * len(rows)
    for name, key, color, ink in parts:
        vals = [100 * r[key] / sum(r[k] for _, k, _, _ in parts) for _, r in rows]
        ax.barh(range(len(rows)), vals, left=left, height=.62, color=color, edgecolor="white", linewidth=2, label=name)
        for y, (v, l) in enumerate(zip(vals, left)):
            if v >= 7:
                ax.text(l + v / 2, y, f"{v:.0f}%", ha="center", va="center", fontsize=9, color=ink)
        left = [l + v for l, v in zip(left, vals)]
    ax.set_yticks(range(len(rows)), [lab for lab, _ in rows], color=TEXT, fontsize=10)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    ax.set_xlabel(xlabel, color=TEXT2, fontsize=9)
    style(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=legend_cols, frameon=False, fontsize=9,
              handlelength=1.2, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


def replaced(Q, path):
    order = ORDER[::-1]
    fig, ax = plt.subplots(figsize=(9, .75 * len(order) + 1.6), dpi=150)
    h = .36
    for k, (name, key, color) in enumerate([("LK の位置 ※", "LK", BLUE), ("速度の予測の位置", "pred", ORANGE)]):
        for y, m in enumerate(order):
            n = Q[m][key]
            yy = y + (h / 2 + .01) * (1 if k == 0 else -1)
            if n == 0:
                ax.text(1, yy, "（使わない）", va="center", fontsize=8.5, color=TEXT2)
                continue
            v = 100 * Q[m][key + "_replaced"] / n
            ax.barh(yy, v, height=h, color=color, edgecolor="white", linewidth=1, label=name if y == 0 or (k == 1 and m == "g") else None)
            ax.text(v + 1, yy, f"{v:.0f}%（{n:,}中 {Q[m][key + '_replaced']:,}）", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(range(len(order)), [f"{NAME[m]}（{Q[m]['yolo_executed'] / (Q[m]['frames'] / 30):.0f}回/秒）" for m in order],
                  color=TEXT, fontsize=10)
    ax.set_xlim(0, 118)
    ax.set_xticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    ax.set_xlabel("bridge で、前後の YOLO の当たりを結ぶ直線に置き換えられた割合（A02、全9,840フレーム）\n"
                  "かっこ内は YOLO を動かした回数。" + FOOT, color=TEXT2, fontsize=8.5)
    style(ax)
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, frameon=False, fontsize=9,
              labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", type=Path, default=HERE / "a02_score_20261216" / "score.json")
    ap.add_argument("--score-k", type=Path, default=HERE / "a02_score_k_20261216" / "score_k.json")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists():
        sys.exit(f"{a.output} が既にあります。上書きしません")
    plt.rcParams["font.family"] = ["Noto Sans JP", "Yu Gothic", "Meiryo", "sans-serif"]
    Q = {m: r["q4_all_frames"] for m, r in json.loads(a.score.read_text(encoding="utf-8"))["methods"].items()}
    K = {m: r["added"] for m, r in json.loads(a.score_k.read_text(encoding="utf-8"))["methods"].items()}
    a.output.mkdir(parents=True)
    replaced(Q, a.output / "fig_replaced.png")
    stacked([(f"{NAME[m]}（{Q[m]['yolo_executed'] / (Q[m]['frames'] / 30):.0f}回/秒）", Q[m]) for m in ORDER],
            [("YOLO の当たりそのもの", "shown_yolo", BLUE, "white"),
             ("bridge で直線につないだ位置", "shown_bridge", ORANGE, TEXT),
             ("LK の位置をそのまま ※", "shown_LK", AQUA, TEXT),
             ("速度の予測をそのまま", "shown_pred", YELLOW, TEXT)],
            a.output / "fig_shown.png",
            "表示した枠（位置があるフレーム）に占める割合（A02、全9,840フレーム）\nかっこ内は YOLO を動かした回数。" + FOOT)
    rows = []
    for m in ORDER:
        c = K[m]
        hit = round(c["hit"] * c["visible"]) if c["visible"] else 0
        rows.append((f"{NAME[m]}（{c['n']}枚）", dict(hit=hit, miss=c["visible"] - hit, absent=c["absent"], unknown=c["unknown"])))
    stacked(rows,
            [("ボールが見える：枠が当たり", "hit", BLUE, "white"),
             ("ボールが見える：枠が外れ", "miss", ORANGE, TEXT),
             ("ボールが無い（余計な枠）", "absent", AQUA, TEXT),
             ("決められない", "unknown", YELLOW, TEXT)],
            a.output / "fig_kept.png",
            "LK・速度の予測の位置がそのまま表示されたフレームの、正解での内訳\n"
            "（追加の正解766枚のうち、各方式が該当したフレーム。当たり＝枠の中心が正解のボールの円の中）\n" + FOOT)


if __name__ == "__main__":
    main()
