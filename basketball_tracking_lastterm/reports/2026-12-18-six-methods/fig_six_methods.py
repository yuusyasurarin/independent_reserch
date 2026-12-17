"""図: 7 方式の中心の一致率と TSR@0.5（12/14 A02、AC 電源、同じ 235 フレーム、95% 区間つき）。results_20261218/report_numbers_v2.json を読む。"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
HERE = Path(__file__).parent
d = json.loads((HERE/"results_20261218/report_numbers_v2.json").read_text(encoding="utf-8"))
acc, sp = d["accuracy"], d["speed"]
ROWS = [("① 全フレーム検出法（b）", "①b", "b"), ("② 間引き検出・枠保持法（every3）", "②every3_run", "every3"),
        ("③ LK 適応検出法（g、提案手法）", "g_after", "g"), ("④ テンプレート適応検出法（template）", "template_after", "template"),
        ("⑤ 等速予測検出法（nolk、比較用）", "nolk_after", "nolk"), ("⑥ ROI 全フレーム検出法（roi30）", "roi30_after", "roi30"),
        ("⑦ 全フレーム検出＋補間法（full30）", "full30_after", "full30")]
M = [("center_hit", "中心の一致率", "#1f5fa8"), ("tsr50", "TSR@0.5", "#e08a00")]
fig, ax = plt.subplots(figsize=(9.2, 5.2))
h = 0.36
for i, (label, key, sk) in enumerate(ROWS):
    for j, (m, mname, col) in enumerate(M):
        y = i+(j-0.5)*h
        v, (lo, hi) = acc[key][m], acc[key][m+"_ci"]
        ax.barh(y, v, height=h*0.92, color=col, label=mname if i == 0 else None)
        ax.errorbar(v, y, xerr=[[v-lo], [hi-v]], fmt="none", ecolor="0.25", lw=1, capsize=2)
        ax.text(hi+1, y, f"{v:.1f}", va="center", fontsize=8, color="0.2")
    ax.text(107, i, f"YOLO {sp[sk]['yolo_per_s']:.1f} 回/秒", va="center", fontsize=8, color="0.35")
ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([r[0] for r in ROWS], fontsize=9); ax.invert_yaxis()
ax.set_xlim(0, 126); ax.set_xticks(range(0, 101, 20)); ax.set_xlabel("正解でボールが見える 235 フレームのうち、当たった割合（%）")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="x", color="0.92"); ax.set_axisbelow(True)
ax.legend(loc="lower left", fontsize=8.5, frameon=False, bbox_to_anchor=(0, -0.22), ncol=2)
ax.set_title("7 方式の追跡の正しさ（12/14 A02、AC 電源で流し直し、同じフレーム、線は 95% 区間）", fontsize=10)
fig.tight_layout(); fig.savefig(HERE/"fig_six_methods.png", dpi=150)
print("saved fig_six_methods.png")
