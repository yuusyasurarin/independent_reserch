"""図: 横切りからのフレームごとの「外」の確率の平均（交差検証、種 0・1・2）。results_20261217/cv_shots.csv を読む。"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
HERE = Path(__file__).parent
rows = list(csv.DictReader((HERE/"results_20261217/cv_shots.csv").open(encoding="utf-8-sig")))
X = list(range(-2, 7))
COL = {"外": "#c0392b", "中": "#1f5fa8"}
NAME = {"外": "正解が外（失敗）11本", "中": "正解が中（成功）42本"}
fig, ax = plt.subplots(figsize=(7.2, 3.8))
for cls in ("外", "中"):
    for seed in "012":
        P = [list(map(float, r["frame_probs_out"].split())) for r in rows if r["seed"] == seed and r["truth"] == cls]
        mean = [sum(p[k] for p in P)/len(P) for k in range(9)]
        ax.plot(X, mean, color=COL[cls], lw=2 if seed == "0" else 1, alpha=1 if seed == "0" else .45,
                marker="o" if seed == "0" else None, ms=4)
        if seed == "0":
            ax.text(6.25, mean[-1], NAME[cls], color=COL[cls], va="center", fontsize=9)
ax.axvline(0, color="0.6", lw=1, ls=":"); ax.text(0.08, 1.02, "リングの高さを横切ったフレーム", fontsize=8, color="0.4", va="bottom")
ax.axhline(0.5, color="0.75", lw=0.8)
ax.set_xlim(-2.3, 9.3); ax.set_ylim(0, 1.08); ax.set_xticks(X)
ax.set_xlabel("横切ったフレームからの差（フレーム、1/30秒）"); ax.set_ylabel("「外」の確率の平均")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color="0.92")
ax.set_title("フレームごとの「外」の確率（太線=種0、細線=種1・2）", fontsize=10)
fig.tight_layout(); fig.savefig(HERE/"fig_frame_prob.png", dpi=150)
print("saved fig_frame_prob.png")
