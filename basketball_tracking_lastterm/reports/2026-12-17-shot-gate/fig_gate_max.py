"""図: v1m0 が成功としたシュートごとの、横切りの前後 5 フレームの「中」の確率の最大（v4 の指標）。results_20261217/v4_shots.csv を読む。"""
import csv, random
from pathlib import Path
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
HERE = Path(__file__).parent
rows = [r for r in csv.DictReader((HERE/"results_20261217/v4_shots.csv").open(encoding="utf-8-sig")) if r["v1m0"] == "made"]
COL = {"made": "#1f5fa8", "miss": "#c0392b"}
MK = {"made": "o", "miss": "X"}
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
for ax, day, title in zip(axes, ("14", "08"), ("12/14（交差検証、指標を選んだデータ）", "12/08（確かめ、選び直しなし）")):
    rnd = random.Random(0)
    for si, seed in enumerate("012"):
        for t in ("made", "miss"):
            xs = [float(r["net_max"]) for r in rows if r["day"] == day and r["seed"] == seed and r["truth"] == t]
            y0 = si*1.0+(0.18 if t == "made" else -0.18)
            ax.scatter(xs, [y0+rnd.uniform(-0.1, 0.1) for _ in xs], s=22 if t == "made" else 30, marker=MK[t], color=COL[t],
                       alpha=0.75, linewidths=0.4 if t == "made" else 0, edgecolors="white")
    ax.axvline(0.5, color="0.35", lw=1, ls="--")
    ax.set_xlim(-0.03, 1.03); ax.set_title(title, fontsize=10)
    ax.set_xlabel("横切りの前後 5 フレームの「中」の確率の最大")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="0.92")
axes[0].set_yticks([0, 1, 2]); axes[0].set_yticklabels(["種 0", "種 1", "種 2"]); axes[0].set_ylim(2.6, -0.4)
for ax in axes:
    ax.text(0.515, 2.5, "閾値 0.5（左は失敗に変える）", fontsize=8, color="0.3", va="center")
h = [plt.Line2D([], [], marker=MK[t], color=COL[t], ls="", ms=6) for t in ("made", "miss")]
fig.legend(h, ["本当は成功", "本当は失敗（v1m0 の誤り）"], loc="lower center", ncol=2, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(HERE/"fig_gate_max.png", dpi=150)
print("saved fig_gate_max.png", len(rows))
