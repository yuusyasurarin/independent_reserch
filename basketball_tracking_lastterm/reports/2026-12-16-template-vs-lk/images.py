"""資料の確認用の画像（映像のフレームを切り出したもの）を作る（2026-12-16 追加）。

  python images.py --replay replay_20261216

画像には体育館の選手が写るので、公開しない ../../results/2026-12-16-template-vs-lk/images/ に保存する
（results/ は .gitignore 済み）。資料からはファイル名で参照する。
例の選び方：
  - 照合の位置がそのまま出力されたフレーム、LK・照合の成否の例：乱数（種 20261216）で選ぶ
  - YOLO の予算の上限に達した場面、乗り換えの場面：analyse.py の結果から、フレームの範囲を下の表で決めたもの
"""
import argparse
import collections
import csv
import random
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
LASTTERM = HERE.parents[1]
REPORTS = HERE.parent
BRIDGE = REPORTS / "2026-12-16-bridge-sources"
VIDEO = next((LASTTERM / "results/gym_20261214/A02_g_172139").glob("realtime_*/raw.mp4"))
OUT = LASTTERM / "results/2026-12-16-template-vs-lk/images"
plt.rcParams["font.family"] = ["Noto Sans JP", "Yu Gothic", "Meiryo", "sans-serif"]

YOLO_C, FRONT_C, PRED_C, GT_C, PREV_C = (224, 125, 37), (48, 114, 244), (182, 89, 155), (148, 184, 0), (160, 160, 160)  # BGR
SRC = {"YOLO": "YOLO", "YOLO_low": "YOLO(低)", "LK": "LK・照合", "motion_prediction": "予測位置", "none": "なし"}
REASON = {"interval": "定期", "flow_unreliable": "LK・照合の失敗", "motion_change": "動きの急変", "lost_search": "見失い中"}
BUDGET_SCENES = {"template": [(3690, 3727), (8000, 8012), (8380, 8400)],
                 "g": [(2861, 2900), (3700, 3733), (6430, 6469)]}
REACQ_SCENES = [(192, 207), (3563, 3570), (4518, 4525), (7487, 7504), (8571, 8580)]


def read_csv(p):
    return list(csv.DictReader(Path(p).open(encoding="utf-8")))


def labels(p):
    last = {}
    for r in read_csv(p):
        last[int(r["frame"])] = r
    return {k: (r["status"], [float(r[c]) for c in ("x1", "y1", "x2", "y2")] if r["status"] == "visible" else None)
            for k, r in last.items()}


def bx(s):
    return [float(x) for x in s.split()] if s else None


def rect(img, b, col, t):
    if b:
        cv2.rectangle(img, (round(b[0]), round(b[1])), (round(b[2]), round(b[3])), col, t)


def hit(p, g):
    return p is not None and g is not None and \
        ((p[0] + p[2] - g[0] - g[2]) ** 2 + (p[1] + p[3] - g[1] - g[3]) ** 2) ** .5 / 2 <= (g[2] - g[0]) / 2


class Video:
    def __init__(self):
        self.cap = cv2.VideoCapture(str(VIDEO))

    def frame(self, i):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = self.cap.read()
        assert ok, i
        return img


def crop_window(cx, cy, half, w=1280, h=720):
    return int(min(max(0, cx - half), w - 2 * half)), int(min(max(0, cy - half), h - 2 * half))


def gt_text(gt, f):
    return {"visible": "正解:見える", "absent": "正解:見えない", "unknown": "正解:不明"}.get(gt.get(f, ("",))[0], "ラベルなし")


def save(fig, name, note):
    fig.text(0.01, 0.004, note, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.025, 1, 0.97))
    fig.savefig(OUT / name, dpi=100)
    plt.close(fig)
    print("saved", name, flush=True)


def strip(v, P, D, gt, fids, title, name, method, half=110, centre=None, cols=8):
    """フレームを並べる。枠：出力（YOLO=青、LK・照合=橙、予測=紫）、正解=緑の細枠。"""
    if centre is None:
        boxes = [bx(P[f]["online_bbox"]) for f in fids if P[f]["online_bbox"]]
        cx, cy = sum((b[0] + b[2]) / 2 for b in boxes) / len(boxes), sum((b[1] + b[3]) / 2 for b in boxes) / len(boxes)
        span = max(max(b[2] for b in boxes) - min(b[0] for b in boxes), max(b[3] for b in boxes) - min(b[1] for b in boxes))
        half = max(half, min(360, span / 2 + 60))
    else:
        cx, cy = centre
    x1, y1 = crop_window(cx, cy, half)
    rows = (len(fids) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 3.25 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, f in zip(axes.ravel(), fids):
        img = v.frame(f).copy()
        st, g = gt.get(f, ("", None))
        rect(img, g, GT_C, 1)
        src = P[f]["online_source"]
        rect(img, bx(P[f]["online_bbox"]), {"YOLO": YOLO_C, "YOLO_low": YOLO_C, "LK": FRONT_C, "motion_prediction": PRED_C}.get(src, None) or (0, 0, 0), 2) \
            if src != "none" else None
        ax.imshow(img[y1:y1 + int(2 * half), x1:x1 + int(2 * half), ::-1])
        r = D[f] if D else None
        lines = [f"{f}  {SRC[src]}"]
        tag = ""
        if r is not None:
            if "global_reacquisition" in r["events"]:
                tag = "★乗り換え"
            elif "global_candidate_pending" in r["events"]:
                tag = "●遠くの候補を記憶"
            yo = "YOLO実行" if r["yolo"] == "1" else ("予算で見送り" if r["deferred"] == "1" else "YOLOなし")
            lines.append(f"{yo}（{REASON[r['reason']]}）{tag}")
            fs = "追跡なし" if r["had_box"] == "0" else ("LK・照合 成功" if r["frontend_ok"] == "1" else "LK・照合 失敗")
            sc = f" {float(r['frontend_score']):.2f}" if method == "template" and r["frontend_score"] else ""
            lines.append(f"{fs}{sc}  直前30F:{r['calls_in_window']}回")
        else:
            lines.append("YOLO実行" if P[f]["yolo_executed"] == "1" else "YOLOなし")
        lines.append(gt_text(gt, f))
        red = r is not None and (r["deferred"] == "1" or tag.startswith("★"))
        ax.set_title("\n".join(lines), fontsize=7, color="#c0392b" if red else ("#1f5fa8" if tag else "black"))
    fig.suptitle(title, fontsize=10, x=0.01, ha="left")
    save(fig, name, "枠：青=YOLO、橙=LK・照合の位置、紫=予測位置（いずれもリアルタイムの出力、bridge の前）、緑の細枠=正解。"
                    "赤い見出し=予算で YOLO を見送った・乗り換えたフレーム。「直前30F」は判断の時点で直前30フレームに YOLO を動かした回数。")


def pair(v, P, D, gt, f, title, name, half=110):
    """選んだフレーム f の前3〜後1フレームを、上段 g・下段 template で並べる。"""
    g = gt[f][1]
    cx, cy = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2
    x1, y1 = crop_window(cx, cy, half)
    fids = list(range(f - 3, f + 2))
    fig, axes = plt.subplots(2, len(fids), figsize=(2.6 * len(fids), 6.6))
    for row, m in enumerate(("g", "template")):
        for ax, i in zip(axes[row], fids):
            img = v.frame(i).copy()
            r = D[m][i]
            gi = gt.get(i, ("", None))[1]
            rect(img, gi, GT_C, 1)
            rect(img, bx(r["prev_box"]), PREV_C, 1)
            fb = bx(r["frontend_box"])
            rect(img, fb, FRONT_C, 2)
            if r["source"] in ("YOLO", "YOLO_low", "motion_prediction"):
                rect(img, bx(P[m][i]["online_bbox"]), PRED_C if r["source"] == "motion_prediction" else YOLO_C, 2)
            ax.imshow(img[y1:y1 + 2 * half, x1:x1 + 2 * half, ::-1])
            ax.set_xticks([]); ax.set_yticks([])
            name_fe = "LK" if m == "g" else "照合"
            if r["had_box"] == "0":
                s = "追跡なし"
            elif r["frontend_ok"] == "1":
                extra = f"（点{r['n_points_after']}）" if m == "g" else f"（スコア{float(r['frontend_score']):.2f}）"
                s = f"{name_fe}成功{extra}" + (("（当たり）" if hit(fb, gi) else "（外れ）") if gi else "")
            elif m == "g":
                n = r["n_points_before"]
                s = "LK失敗：" + ("追う点なし" if n == "" else (f"点が{n}個（4未満）" if int(n) < 4 else f"点{n}個→追えた点が不足"))
            else:
                s = "照合失敗：" + (f"スコア{float(r['frontend_score']):.2f}<0.6" if r["frontend_score"] else "照合できず")
            out = {"YOLO": "YOLO採用", "YOLO_low": "YOLO(低)採用", "LK": "LK・照合の位置", "motion_prediction": "予測位置",
                   "none": "なし"}[r["source"]]
            ax.set_title(f"{i}{' ◀' if i == f else ''}\n{s}\n出力：{out}" + ("・YOLO実行" if r["yolo"] == "1" else ""),
                         fontsize=7.5, fontweight="bold" if i == f else "normal")
        axes[row][0].set_ylabel("g（LK）" if m == "g" else "template（照合）", fontsize=10)
    fig.suptitle(title, fontsize=10, x=0.01, ha="left")
    save(fig, name, "枠：橙=そのフレームの LK・照合の結果（成功したときだけ）、灰色の細枠=前のフレームの追跡の枠、青=採用した YOLO、"
                    "紫=予測位置、緑の細枠=正解。◀=選んだフレーム（正解でボールが見える）。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", type=Path, default=Path("replay_20261216"))
    a = ap.parse_args()
    rp = a.replay if a.replay.is_absolute() else HERE / a.replay
    OUT.mkdir(parents=True, exist_ok=True)
    gt800 = labels(REPORTS / "2026-12-14-gym/box_eval/labels_user.csv")
    gt = dict(labels(BRIDGE / "labels_k.csv"))
    gt.update(gt800)
    D = {m: {int(r["frame_id"]): r for r in read_csv(rp / f"detail_{m}.csv")} for m in ("g", "template")}
    P = {m: {int(r["frame_id"]): r for r in read_csv(BRIDGE / f"a02_replay_20261216/per_frame_{m}.csv")}
         for m in ("g", "template", "template_roi30")}
    v = Video()

    # 1. 照合の位置がそのまま出力されたフレーム（乱数で選ぶ）
    rng = random.Random(20261216)
    for m, y, n, title in [("template", "0", 2, "YOLO を動かさなかったフレーム"),
                           ("template", "1", 4, "YOLO を動かしたが採用されなかったフレーム"),
                           ("template_roi30", "1", 3, "YOLO を動かしたが採用されなかったフレーム")]:
        cand = [int(r["frame_id"]) for r in P[m].values() if r["online_source"] == "LK" and r["yolo_executed"] == y
                and 3 <= int(r["frame_id"]) < len(P[m]) - 3]
        for f in sorted(rng.sample(cand, n)):
            b = bx(P[m][f]["online_bbox"])
            strip(v, P[m], D[m] if m in D else None, gt, list(range(f - 3, f + 4)), f"{m}：{title}（◀ {f}）",
                  f"1_output_{m}_yolo{y}_{f:05d}.png", m, centre=((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), cols=7)

    # 2. YOLO の予算の上限に達した場面
    for m, scenes in BUDGET_SCENES.items():
        for a_, b_ in scenes:
            strip(v, P[m], D[m], gt, list(range(a_, b_ + 1)), f"{m}：YOLO の予算の上限に達した場面", f"2_budget_{m}_{a_:05d}.png", m)

    # 3. 遠くの候補への乗り換え（g）
    for a_, b_ in REACQ_SCENES:
        strip(v, P["g"], D["g"], gt, list(range(a_, b_ + 1)), "g：遠くの候補への乗り換え（●=記憶、★=乗り換え）",
              f"3_reacq_g_{a_:05d}.png", "g", half=120, cols=7)

    # 4. ボールが見えるフレームでの LK・照合の成否（乱数で選ぶ）
    def st(r):
        return "none" if r["had_box"] == "0" else ("ok" if r["frontend_ok"] == "1" else "fail")
    cats = collections.defaultdict(list)
    for f, (s, _) in gt800.items():
        if s == "visible":
            cats[(st(D["g"][f]), st(D["template"][f]))].append(f)
    rng = random.Random(20261216)
    for key, n, title, tag in [(("fail", "ok"), 3, "LK だけ失敗（照合は成功）", "gfail"),
                               (("ok", "fail"), 3, "照合だけ失敗（LK は成功）", "tfail"),
                               (("fail", "fail"), 3, "両方とも失敗", "both")]:
        for f in sorted(rng.sample(sorted(cats[key]), n)):
            pair(v, P, D, gt800, f, f"{title}：フレーム {f}", f"4_{tag}_{f:05d}.png")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
