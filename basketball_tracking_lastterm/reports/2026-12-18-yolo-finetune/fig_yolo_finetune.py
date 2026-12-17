"""図: YOLOv5s の追加学習の前後（experiment10、同じ 1,883 フレーム）。results_20261218/yolo_compare.json を読む。"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
HERE = Path(__file__).parent
V = json.loads((HERE/"results_20261218/yolo_compare.json").read_text(encoding="utf-8"))["video"]
M = [("TSR@0.5", "tsr05", 1), ("TSR@0.3", "tsr03", 1), ("枠を出した割合", "output_rate", 1),
     ("候補の Precision", "det_precision", 100), ("候補の Recall", "det_recall", 100), ("候補の AP@0.5", "det_ap50", 100)]
COL = {"A": "#9aa5b1", "B": "#1f5fa8"}
fig, ax = plt.subplots(figsize=(8.4, 4.4))
w = 0.38
for i, (label, key, scale) in enumerate(M):
    for j, cond in enumerate(("A", "B")):
        v = V[f"s_{cond}"][key]*scale
        x = i+(j-0.5)*w
        ax.bar(x, v, width=w*0.92, color=COL[cond], label=("追加学習なし（COCO の sports ball）" if cond == "A" else "追加学習あり") if i == 0 else None)
        ax.text(x, v+1.2, f"{v:.1f}", ha="center", fontsize=8, color="0.2")
ax.set_xticks(range(len(M))); ax.set_xticklabels([m[0] for m in M], fontsize=9)
ax.set_ylim(0, 105); ax.set_ylabel("%（Precision・Recall・AP は ×100）")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color="0.92"); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
ax.set_title("YOLOv5s の追加学習の前後（experiment10、学習に使っていない動画、ボールが見える 1,883 フレーム）", fontsize=9.5)
fig.tight_layout(); fig.savefig(HERE/"fig_yolo_finetune.png", dpi=150)
print("saved")
