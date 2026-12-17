"""図: 得点判定ごとの正しく判定した割合（12/14 の 106 本、12/08 の 84 本、線は 95% 区間）。results_20261218/shot_numbers.json を読む。
ResNet の判定は種 0 を棒にし、種 1・2 を点で示す。"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
HERE = Path(__file__).parent
R = json.loads((HERE/"results_20261218/shot_numbers.json").read_text(encoding="utf-8"))["results"]
ROWS = [("v1（余裕 0.35）", "v1", False), ("v1m0（余裕 0）", "v1m0", False), ("v2（余裕 0＋減速）", "v2", False),
        ("LSTM（v1m0 の成功を見直す）", None, False), ("v3（ResNet18、事前に決めた版）", "v3", True), ("v4（ResNet18、区間・指標を選んだ版）", "v4", True)]
COL = {False: "#1f5fa8", True: "#e08a00"}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for ax, day, title in zip(axes, ("14", "08"), ("12/14（106 本）", "12/08（84 本）")):
    for i, (label, key, resnet) in enumerate(ROWS):
        if key is None:
            k = "14/LSTM_veto" if day == "14" else "08/LSTM_veto_loro"
        else:
            k = f"{day}/{key}" if f"{day}/{key}" in R else f"{day}/{key}_s0"
        r = R[k]
        ax.barh(i, r["rate"], height=0.6, color=COL[resnet])
        ax.errorbar(r["rate"], i, xerr=[[r["rate"]-r["ci"][0]], [r["ci"][1]-r["rate"]]], fmt="none", ecolor="0.25", lw=1, capsize=2)
        txt = f"{r['correct']}/{r['n']}"
        if k.endswith("_s0"):
            others = [R[k[:-1]+s] for s in "12"]
            for o in others:
                ax.plot(o["rate"], i, "o", ms=4.5, color="white", mec="0.2", mew=1)
            txt += f"（種1・2：{others[0]['correct']}・{others[1]['correct']}）"
        ax.text(101.5, i, txt, va="center", fontsize=8, color="0.2")
    ax.set_xlim(0, 100); ax.set_xticks(range(0, 101, 20)); ax.set_title(title, fontsize=10); ax.set_xlabel("成功・失敗を正しく判定した割合（%）")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="0.92"); ax.set_axisbelow(True)
axes[0].set_yticks(range(len(ROWS))); axes[0].set_yticklabels([r[0] for r in ROWS], fontsize=9); axes[0].invert_yaxis()
h = [plt.Rectangle((0, 0), 1, 1, color=COL[False]), plt.Rectangle((0, 0), 1, 1, color=COL[True]),
     plt.Line2D([], [], marker="o", ls="", color="white", mec="0.2")]
fig.legend(h, ["座標だけ", "ResNet18 でネットの中を確かめる（棒 = 種 0）", "種 1・2"], loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.045))
fig.text(0.01, 0.005, "12/14：v1・v1m0・v2・LSTM は評価用のデータ、v3・v4 は分類器を学習したのと同じ日（回単位の交差検証）。\n12/08：v2 の閾値は 12/08 で決めた値、LSTM は 12/08 の他の回も学習に使った値、v4 は 12/08 の結果を見た後の確かめ、v3 は事前に決めたテスト。",
         fontsize=7.2, color="0.3")
fig.tight_layout(rect=(0, 0.13, 0.93, 1)); fig.savefig(HERE/"fig_shot_judges.png", dpi=150)
print("saved")
