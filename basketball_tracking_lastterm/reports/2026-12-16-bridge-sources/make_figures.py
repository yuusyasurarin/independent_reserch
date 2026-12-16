"""summary.json から資料用の図を2枚作る（2026-12-16 追加。読むだけ）。

  python make_figures.py --summary summary_20261216/summary.json --output figures

fig_shown.png     ：方式ごとの、表示した枠の出どころ（100%積み上げ横棒）
fig_replaced.png  ：方式ごとの、LK・速度の予測のうち bridge で置き換えられた割合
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

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
ORDER = ["b", "g", "g_la", "template", "roi30", "roi30_la", "template_roi30"]
LABEL = {"b": "b（毎フレーム全画面・bridge なし）", "g": "g", "g_la": "g_la", "template": "template",
         "roi30": "roi30", "roi30_la": "roi30_la", "template_roi30": "template_roi30"}


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=.8)
    ax.set_axisbelow(True)


def shown(M, path):
    order = [m for m in ORDER if m in M][::-1]
    parts = [("YOLO の当たりそのもの", "shown_yolo", BLUE, "white"),
             ("bridge で直線につないだ位置", "shown_bridge", ORANGE, TEXT),
             ("LK の位置をそのまま（template 系はテンプレート）", "shown_LK", AQUA, TEXT),
             ("速度の予測をそのまま", "shown_pred", YELLOW, TEXT)]
    fig, ax = plt.subplots(figsize=(9, .55 * len(order) + 1.6), dpi=150)
    left = [0.] * len(order)
    for name, key, color, ink in parts:
        vals = [100 * M[m][key] / M[m]["shown"] for m in order]
        ax.barh(range(len(order)), vals, left=left, height=.62, color=color, edgecolor="white", linewidth=2, label=name)
        for y, (v, l) in enumerate(zip(vals, left)):
            if v >= 6:
                ax.text(l + v / 2, y, f"{v:.0f}%", ha="center", va="center", fontsize=9, color=ink)
        left = [l + v for l, v in zip(left, vals)]
    ax.set_yticks(range(len(order)), [f"{LABEL[m]}  （{M[m]['yolo_per_s']:.0f}回/秒）" for m in order],
                  color=TEXT, fontsize=10)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    ax.set_xlabel("表示した枠（位置があるフレーム）に占める割合　※かっこ内は YOLO を動かした回数", color=TEXT2, fontsize=9)
    style(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, frameon=False, fontsize=9, handlelength=1.2,
              labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


def replaced(M, path):
    order = [m for m in ORDER if m in M and M[m]["LK"] + M[m]["pred"] > 0][::-1]
    fig, ax = plt.subplots(figsize=(9, .7 * len(order) + 1.4), dpi=150)
    h = .36
    for k, (name, key, color) in enumerate([("LK の位置（template 系はテンプレートで追った位置）", "LK", BLUE), ("速度の予測の位置", "pred", ORANGE)]):
        ys = [y + (h / 2 + .01) * (1 if k == 0 else -1) for y in range(len(order))]
        vals = [100 * M[m][key + "_replaced"] / M[m][key] for m in order]
        ax.barh(ys, vals, height=h, color=color, edgecolor="white", linewidth=1, label=name)
        for y, v, m in zip(ys, vals, order):
            ax.text(v + 1, y, f"{v:.0f}%（{M[m][key]:,}中 {M[m][key + '_replaced']:,}）", va="center", fontsize=8.5,
                    color=TEXT)
    ax.set_yticks(range(len(order)), [m for m in order], color=TEXT, fontsize=10)
    ax.set_xlim(0, 115)
    ax.set_xticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    ax.set_xlabel("bridge で YOLO の当たりの間の直線に置き換えられた割合", color=TEXT2, fontsize=9)
    style(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists():
        sys.exit(f"{a.output} が既にあります。上書きしません")
    plt.rcParams["font.family"] = ["Noto Sans JP", "Yu Gothic", "Meiryo", "sans-serif"]
    M = json.loads(a.summary.read_text(encoding="utf-8"))["methods"]
    a.output.mkdir(parents=True)
    shown(M, a.output / "fig_shown.png")
    replaced(M, a.output / "fig_replaced.png")


if __name__ == "__main__":
    main()
