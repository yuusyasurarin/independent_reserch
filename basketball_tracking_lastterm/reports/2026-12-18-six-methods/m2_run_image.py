"""② の画像を、実際に動かした流し直し（v2/realtime_v2.py --condition D）の記録で描き直す（2026-12-17 夜、非公開：選手が写る）。

置いた枠（赤）= ② の記録の枠、本当の位置（青の点線）= ① b（毎フレーム全画面 YOLO）の、そのフレームの枠。
例の選び方は report_images.py の m2 と同じ：② が YOLO で当てたフレーム k の後、k+1・k+2 が置いたまま、k+3 が YOLO で、
b の枠が k〜k+3 にすべてある区間を、k+2 のずれ（置いた枠と b の枠の中心の距離 ÷ b の枠の半径）で並べ、中央値・75%点・90%点を選ぶ。
出力（既にあれば止まる）: img/m2_every3_run.png
"""
import math, statistics, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import cv2

HERE = Path(__file__).resolve().parent
LT = HERE.parents[1]
sys.path.insert(0, str(LT/"reports/2026-12-14-gym/box_eval"))
import evaluate_boxes as EB  # noqa: E402

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
OUT = HERE/"img/m2_every3_run.png"
if OUT.exists():
    sys.exit(f"{OUT} が既にあります")
R = LT/"results"
cap = cv2.VideoCapture(str(next((R/"gym_20261214/A02_g_172139").glob("realtime_*"))/"raw.mp4")); POS = [-1]


def frame(f):
    if f != POS[0]+1:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, img = cap.read(); POS[0] = f
    return img[:, :, ::-1]


B = {r["frame_id"]: r["bbox"] for r in EB.read_run(R/"gym_20261214_replay/A02_g_172139/b")[1]}
D = {r["frame_id"]: r for r in EB.read_run(R/"gym_20261214_replay_every3/A02_g_172139/every3")[1]}
C = EB.center
cands = []
for k in range(0, 9840-3):
    if D[k]["source"] == "YOLO" and D[k+1]["source"] == "hold" and D[k+2]["source"] == "hold" and D[k+3]["source"] == "YOLO" \
            and all(B.get(k+i) for i in range(4)):
        b2 = B[k+2]
        cands.append((math.dist(C(D[k+2]["bbox"]), C(b2))/((b2[2]-b2[0])/2), k))
cands.sort()
qs = [cands[int(q*(len(cands)-1))] for q in (0.5, 0.75, 0.9)]


def rect(ax, b, off, color, ls="-", lw=1.8):
    ax.add_patch(Rectangle((b[0]-off[0], b[1]-off[1]), b[2]-b[0], b[3]-b[1], fill=False, ec=color, ls=ls, lw=lw))


fig, axes = plt.subplots(3, 4, figsize=(9.2, 8.4))
for row, (d2, k) in enumerate(qs):
    pts = [C(B[k+i]) for i in range(4)]
    cx, cy = statistics.mean(p[0] for p in pts), statistics.mean(p[1] for p in pts)
    span = max(max(p[0] for p in pts)-min(p[0] for p in pts), max(p[1] for p in pts)-min(p[1] for p in pts))
    s = int(max(140, span+90)); x1 = int(min(max(0, cx-s/2), 1280-s)); y1 = int(min(max(0, cy-s/2), 720-s))
    for i in range(4):
        f = k+i; ax = axes[row][i]
        ax.imshow(frame(f)[y1:y1+s, x1:x1+s]); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"f{f}  {'YOLO' if D[f]['source'] == 'YOLO' else f'置いたまま（+{i}）'}", fontsize=8.5)
        if i in (1, 2):
            rect(ax, B[f], (x1, y1), "#1f77b4", "--", 1.2)
            dd = math.dist(C(D[f]["bbox"]), C(B[f]))/((B[f][2]-B[f][0])/2)
            ax.text(3, s-6, f"ずれ {dd:.1f}×半径", color="white", fontsize=8, bbox=dict(fc="black", alpha=0.55, lw=0))
        rect(ax, D[f]["bbox"], (x1, y1), "#d62728")
    axes[row][0].set_ylabel(f"ずれの{['中央値', '75%点', '90%点'][row]}の例", fontsize=9)
fig.suptitle("② 間引き検出・枠保持法（3フレームに1回だけ YOLO、間は枠を置いたまま、実際に動かした記録）：置いた枠（赤）と、そのフレームの本当の位置（青の点線、① の YOLO）", fontsize=9.5)
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
fig.text(0.01, 0.005, "「ずれ」= 置いた枠の中心と本当の位置の中心の距離 ÷ ボールの半径（1 を超えると中心がボールの外）。12/14 A02、AC 電源での流し直し。"
         f"例は、2 フレーム後のずれで並べた {len(cands)} 区間の中央値・75%点・90%点を自動で選んだ。", fontsize=7.5, color="0.3")
fig.savefig(OUT, dpi=130, bbox_inches="tight")
print("saved", OUT.name, len(cands), [k for _, k in qs])
