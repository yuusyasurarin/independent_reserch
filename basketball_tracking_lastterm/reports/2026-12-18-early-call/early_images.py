"""前倒しの呼び出しのフレームの画像（2026-12-18、公開しない。決まりは PROTOCOL.md の「画像」）。

③ g の前倒し（E）の当たりについて、
  1. seed 20261218 の無作為な順に見て、顔が写らないもの 8 枚（YOLO の枠と、その当たりを抜いたときの補間の枠）
  2. 「代わりがきかない」ものを距離の大きい順（補間できないものは最後）に見て、顔が写らないもの最大 4 例（前の節・前倒し・後ろの節）
を描く。顔の有無は目で確かめ、下の SKIP_FACE に飛ばした番号を書く。

使い方:
  python early_images.py candidates   → 候補の一覧を scratchpad に描く（目で顔を確かめるため）
  python early_images.py final        → img/early_calls_noface.png、img/early_irreplaceable_noface.png
"""
import json, math, random, sys
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
LT = HERE.parents[1]
R = LT/"results"
VIDEO = next((R/"gym_20261214/A02_g_172139").glob("realtime_*"))/"raw.mp4"
SCR = Path("C:/Users/taise/AppData/Local/Temp/claude/s/547580402758/scratchpad/early_call")
REC = json.loads((HERE/"results_20261218/early_frames.json").read_text(encoding="utf-8"))["g"]
sys.stdout.reconfigure(encoding="utf-8")
import csv  # noqa: E402
PFROWS = {int(r["frame_id"]): r for r in csv.DictReader((LT/"reports/2026-12-16-bridge-sources/a02_replay_20261216/per_frame_g.csv").open(encoding="utf-8"))}

# 目で確かめて顔が写っていたので飛ばしたフレーム（前倒しのフレームの番号）
SKIP_FACE = {"list": [6565, 7417, 4520, 7193, 8579, 8581], "irreplaceable": [4521, 3567, 7495, 6550]}
# 7495・6550 は、YOLO がボールではなく人の頭（金髪）を当たりにしていた（顔が写るので飛ばした）。

E = sorted(int(k) for k, v in REC.items() if v["group"] == "E")
order = E[:]; random.Random(20261218).shuffle(order)
irr = sorted((int(k) for k, v in REC.items() if v["group"] == "E" and v["miss"]),
             key=lambda k: (REC[str(k)]["dist_r"] is None, -(REC[str(k)]["dist_r"] or 0), k))


def nodes_around(k):
    """抜いた後の前の節・後ろの節（12フレーム以内）。"""
    def hit(f): return PFROWS[f]["online_source"] in ("YOLO", "YOLO_low")
    a = next((f for f in range(k-1, max(-1, k-13), -1) if hit(f)), None)
    c = next((f for f in range(k+1, min(9840, k+13)) if hit(f)), None)
    return a, c


def bb(f):
    s = PFROWS[f]["online_bbox"]; return [float(x) for x in s.replace(",", " ").split()] if s else None


def read_frames(ids):
    ids = set(ids); out = {}
    cap = cv2.VideoCapture(str(VIDEO)); i = 0
    while ids - out.keys():
        ok, fr = cap.read()
        if not ok:
            break
        if i in ids:
            out[i] = fr
        i += 1
    return out


import matplotlib  # noqa: E402
matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]


def crop_box(boxes, s):
    xs = [b[0] for b in boxes]+[b[2] for b in boxes]; ys = [b[1] for b in boxes]+[b[3] for b in boxes]
    s = int(max(s, max(xs)-min(xs)+40, max(ys)-min(ys)+40))
    cx, cy = (min(xs)+max(xs))/2, (min(ys)+max(ys))/2
    x1 = int(min(max(0, cx-s/2), 1280-s)); y1 = int(min(max(0, cy-s/2), 720-s))
    return x1, y1, s


def rect(ax, b, x1, y1, color, ls="-", lw=1.8):
    ax.add_patch(Rectangle((b[0]-x1, b[1]-y1), b[2]-b[0], b[3]-b[1], fill=False, ec=color, ls=ls, lw=lw))


def draw_one(ax, frames, f, x1, y1, s, title, boxes):
    ax.imshow(frames[f][y1:y1+s, x1:x1+s, ::-1]); ax.set_xticks([]); ax.set_yticks([])
    for b, c, ls in boxes:
        if b:
            rect(ax, b, x1, y1, c, ls)
    ax.set_title(title, fontsize=8.5)


GREEN, PINK, ORANGE = "#2ca02c", "#e377c2", "#ff7f0e"


def gap_text(k):
    calls = [f for f in range(k-1, k-4, -1) if PFROWS[f]["yolo_executed"] == "1"]
    return f"前の YOLO から {k-calls[0]} フレーム"


mode = sys.argv[1]
if mode == "candidates":
    SCR.mkdir(parents=True, exist_ok=True)
    cl = order[:24]; ci = irr[:16]
    need = set(cl) | set(ci) | {f for k in ci for f in nodes_around(k) if f is not None}
    frames = read_frames(need)
    for name, ks, s in (("cand_list", cl, 160), ("cand_irr", ci, 200)):
        fig, axes = plt.subplots(4, 6 if name == "cand_list" else 4, figsize=(15, 10.5))
        for ax, k in zip(axes.flat, ks):
            x1, y1, ss = crop_box([REC[str(k)]["yolo"]], s)
            draw_one(ax, frames, k, x1, y1, ss, f"f{k}", [(REC[str(k)]["yolo"], GREEN, "-")])
        fig.tight_layout(); fig.savefig(SCR/f"{name}.png", dpi=90); plt.close(fig)
    print("candidates:", cl, ci)
elif mode == "final":
    out1, out2 = HERE/"img/early_calls_noface.png", HERE/"img/early_irreplaceable_noface.png"
    if out1.exists() or out2.exists():
        sys.exit("出力が既にあります")
    (HERE/"img").mkdir(exist_ok=True)
    L = [k for k in order if k not in SKIP_FACE["list"]][:8]
    assert all(k in order[:24] for k in L), "候補の一覧で確かめていないフレームが入った"
    I = [k for k in irr if k not in SKIP_FACE["irreplaceable"]][:4]
    assert all(k in irr[:16] for k in I)
    need = set(L) | set(I) | {f for k in I for f in nodes_around(k) if f is not None} | {k-1 for k in L}
    frames = read_frames(need)
    # 1) 一覧
    fig, axes = plt.subplots(2, 4, figsize=(12, 7.4))
    for ax, k in zip(axes.flat, L):
        v = REC[str(k)]
        x1, y1, s = crop_box([v["yolo"]] + ([v["interp"]] if v["interp"] else []), 150)
        d = "補間できない" if v["dist_r"] is None else f"抜いた補間のずれ {v['dist_r']:.2f}"
        draw_one(ax, frames, k, x1, y1, s, f"f{k}（{gap_text(k)}）\n{d}{' → 代わりがきかない' if v['miss'] else ''}",
                 [(bb(k-1), ORANGE, ":"), (v["interp"], PINK, "--"), (v["yolo"], GREEN, "-")])
    fig.suptitle("③ LK 適応検出法：LK の追跡が崩れて、YOLO を前倒しで呼んだフレーム（12/14 A02、無作為に 8 枚）", fontsize=11)
    fig.text(0.01, 0.01, "緑の枠 = 前倒しで呼んだ YOLO の枠。橙の点線 = 1つ前のフレームの枠（LK など）。"
             "桃色の破線 = この YOLO の当たりを抜いたとしたときの遅延補間（前後の YOLO の当たりを結ぶ直線）の枠。\n"
             "ずれは、補間の中心と YOLO の中心の距離を、ボールの半径を 1 として表した値（1 を超えると中心がボールの外）。人の顔が写るものは飛ばした。",
             fontsize=7.5, color="0.3")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.87, bottom=0.08, wspace=0.08, hspace=0.32); fig.savefig(out1, dpi=150, bbox_inches="tight"); plt.close(fig)
    # 2) 代わりがきかない例
    fig, axes = plt.subplots(len(I), 3, figsize=(9.6, 3.2*len(I)), squeeze=False)
    for row, k in zip(axes, I):
        v = REC[str(k)]; a, c = nodes_around(k)
        allb = [v["yolo"]] + [bb(f) for f in (a, c) if f is not None] + ([v["interp"]] if v["interp"] else [])
        x1, y1, s = crop_box(allb, 150)
        for ax, f, lab in zip(row, (a, k, c), ("前の YOLO の当たり", "前倒しの YOLO", "後ろの YOLO の当たり")):
            if f is None:
                ax.axis("off"); ax.set_title(f"{lab}：12フレーム以内に無い", fontsize=8.5); continue
            boxes = [(bb(f), GREEN, "-")]
            if f == k:
                boxes = [(v["interp"], PINK, "--"), (v["yolo"], GREEN, "-")]
            d = "" if f != k else ("（補間できない）" if v["dist_r"] is None else f"（抜いた補間のずれ {v['dist_r']:.2f}）")
            draw_one(ax, frames, f, x1, y1, s, f"{lab}  f{f}\n{d}", boxes)
    fig.suptitle("③ 前倒しの YOLO を抜くと、遅延補間では代わりがきかなかった例（12/14 A02）", fontsize=11)
    fig.text(0.01, 0.005, "緑の枠 = YOLO の当たり。桃色の破線 = 真ん中の当たりを抜いたとしたときの補間の枠。人の顔が写るものは飛ばした。", fontsize=7.5, color="0.3")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97)); fig.savefig(out2, dpi=150, bbox_inches="tight"); plt.close(fig)
    (HERE/"results_20261218/early_images.json").write_text(json.dumps(dict(list=L, irreplaceable=I, skip_face=SKIP_FACE), ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", L, I)
