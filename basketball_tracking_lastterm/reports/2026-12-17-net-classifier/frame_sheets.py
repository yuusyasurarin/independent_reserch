"""各シュートの 9 フレームに、分類モデルの「外」の確率と、そのフレーム単体の判定を付けて並べる（確認用、非公開）。

確率は cv_shots.csv の種 0（そのシュートを学習に使っていない組のモデルが出した値）。画像は学習と同じ切り出し
（リング中心、横 ±60px、上 45px〜下 95px）を 1.6 倍にしたもの。
枠の色: 赤 = そのフレームは「外」（確率 > 0.5）、青 = 「中」。行の左に、本人の正解、シュートとしての判定
（9 枚の平均 > 0.5 で外）、平均の確率。正解と判定が違う行は ✗ を付ける。
出力: frames_out_1.png（正解が外の 11 本）、frames_in_1〜3.png（正解が中の 42 本）
"""
import csv, json, sys
from pathlib import Path
import cv2, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
HERE = Path(__file__).parent
LT = HERE.parents[1]
sys.path.insert(0, str(LT))
from gym.gym_common import read_json  # noqa: E402

BEFORE, AFTER, CW, CUP, CDOWN = 2, 6, 60, 45, 95
OUT_C, IN_C = "#d62728", "#1f77b4"
rows = [r for r in csv.DictReader((HERE/"cv_shots.csv").open(encoding="utf-8-sig")) if r["seed"] == "0"]
caps, rims = {}, {}


def source(slot):
    if slot not in caps:
        run = next((LT/"results/gym_20261214"/slot).glob("realtime_*"))
        caps[slot] = cv2.VideoCapture(str(run/"raw.mp4"))
        rims[slot] = [float(v) for v in str(read_json(run/"run_config.json")["args"]["rim"]).split(",")]
    return caps[slot], rims[slot]


def sheet(items, name, title):
    n = BEFORE+AFTER+1
    fig, axes = plt.subplots(len(items), n, figsize=(n*1.25, 1.62*len(items)+0.7), squeeze=False)
    for row, r in zip(axes, items):
        cap, rim = source(r["slot"])
        cx, ry = (rim[0]+rim[2])/2, (rim[1]+rim[3])/2
        probs = [float(v) for v in r["frame_probs_out"].split()]
        crossed = int(r["crossed_frame"])
        for k, ax in enumerate(row):
            f = crossed-BEFORE+k
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
            t = img[int(round(ry-CUP)):int(round(ry-CUP))+CUP+CDOWN, int(round(cx-CW)):int(round(cx-CW))+2*CW, ::-1]
            ax.imshow(t); ax.set_xticks([]); ax.set_yticks([])
            colour = OUT_C if probs[k] > 0.5 else IN_C
            for sp in ax.spines.values():
                sp.set_edgecolor(colour); sp.set_linewidth(3)
            ax.set_title(f"{k-BEFORE:+d}  外 {probs[k]:.2f}", fontsize=7, color=colour)
        wrong = r["pred"] != r["truth"]
        row[0].set_ylabel(f"{'✗ ' if wrong else ''}{r['slot']} {crossed}\n正解 {r['truth']} → 判定 {r['pred']}\n平均 {float(r['mean_prob_out']):.2f}",
                          fontsize=7, rotation=0, ha="right", va="center", labelpad=6, color="black")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 1-0.5/fig.get_figheight()))
    fig.savefig(HERE/name, dpi=110); plt.close(fig); print("saved", name, len(items))


NOTE = "列の上: 横切りからの差・そのフレームの「外」の確率　枠: 赤=外 青=中（フレーム単体）　確率は交差検証（種0）"
out = sorted([r for r in rows if r["truth"] == "外"], key=lambda r: float(r["mean_prob_out"]))
inn = sorted([r for r in rows if r["truth"] == "中"], key=lambda r: -float(r["mean_prob_out"]))
sheet(out, "frames_out_1.png", f"正解が外（失敗）の {len(out)} 本（平均の確率の低い順）　{NOTE}")
for p in range(0, len(inn), 14):
    part = inn[p:p+14]
    sheet(part, f"frames_in_{p//14+1}.png", f"正解が中（成功）の {p+1}〜{p+len(part)}／{len(inn)} 本（平均の確率の高い順）　{NOTE}")
for c in caps.values():
    c.release()
