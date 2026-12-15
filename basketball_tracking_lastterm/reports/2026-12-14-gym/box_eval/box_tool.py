"""ボールの位置の正解付けの道具（2026-12-14 作成）。raw.mp4 だけを読み、追跡の記録は開かない。

  python box_tool.py sample [--batch 2]           フレームを選ぶ（frames_batchN.csv、既にあれば止まる）
  python box_tool.py next                          次に付けるフレームの全体画像（目盛り付き）を作る
  python box_tool.py zoom FRAME CX CY [--size 160 --scale 4]   拡大画像を作る
  python box_tool.py tiles FRAME                   コートの部分を2倍に拡大した画像を作る（見落とし防止）
  python box_tool.py add FRAME STATUS [--box x1,y1,x2,y2] [--note ...] [--revise]
  python box_tool.py status                        進み具合

正解は labels.csv に1行ずつ足す（消さない）。付け直しは --revise で新しい行を足し、採点では最後の行を使う。
画像は作業用フォルダ（--scratch、既定は環境変数 BOX_SCRATCH）に書く。
"""
import argparse
import csv
from datetime import datetime
import glob
import os
from pathlib import Path
import random
import sys

import cv2

HERE = Path(__file__).resolve().parent
LASTTERM = HERE.parents[2]
VIDEO = Path(glob.glob(str(LASTTERM/"results/gym_20261214/A02_g_172139/realtime_*/raw.mp4"))[0])
LABELS = HERE/"labels.csv"
FIELDS = ["frame", "status", "x1", "y1", "x2", "y2", "note", "revision", "labelled_at"]
SEEDS = {1: 20261214, 2: 20261215}
STRATA = 400


def frame_count():
    cap = cv2.VideoCapture(str(VIDEO))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def read_frame(k):
    """k 番目のフレーム。シークの後、本当に k 番目かを位置で確かめる。"""
    cap = cv2.VideoCapture(str(VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
    if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != k:
        raise RuntimeError(f"シーク位置がずれました: {k}")
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"フレーム {k} を読めません")
    return img


def sample(batch):
    path = HERE/f"frames_batch{batch}.csv"
    if path.exists():
        sys.exit(f"{path} が既にあります。上書きしません")
    n = frame_count()
    rng = random.Random(SEEDS[batch])
    taken = set()
    for b in range(1, batch):
        taken |= {int(r["frame"]) for r in csv.DictReader((HERE/f"frames_batch{b}.csv").open(encoding="utf-8"))}
    frames = []
    for i in range(STRATA):
        lo, hi = i*n//STRATA, (i+1)*n//STRATA
        choices = [k for k in range(lo, hi) if k not in taken]
        frames.append(rng.choice(choices))
    order = frames[:]
    rng.shuffle(order)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["order", "frame"])
        for i, k in enumerate(order, 1):
            w.writerow([i, k])
    print(f"{len(order)} フレームを選びました（全 {n}）: {path}")


def labels():
    if not LABELS.exists():
        return {}
    last = {}
    for r in csv.DictReader(LABELS.open(encoding="utf-8")):
        last[int(r["frame"])] = r
    return last


def plan():
    out = []
    for b in sorted(SEEDS):
        p = HERE/f"frames_batch{b}.csv"
        if p.exists():
            out += [(b, int(r["order"]), int(r["frame"])) for r in csv.DictReader(p.open(encoding="utf-8"))]
    return out


def grid(img, x0, y0, scale, step, every_label=1):
    h, w = img.shape[:2]
    first_x = (x0 + step - 1)//step*step
    for i, x in enumerate(range(first_x, x0 + int(w/scale) + 1, step)):
        X = int((x - x0)*scale)
        cv2.line(img, (X, 0), (X, h), (0, 255, 255), 1)
        if i % every_label == 0:
            cv2.putText(img, str(x), (X + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    first_y = (y0 + step - 1)//step*step
    for i, y in enumerate(range(first_y, y0 + int(h/scale) + 1, step)):
        Y = int((y - y0)*scale)
        cv2.line(img, (0, Y), (w, Y), (0, 255, 255), 1)
        if i % every_label == 0:
            cv2.putText(img, str(y), (2, Y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    return img


def scratch(a):
    d = Path(a.scratch or os.environ.get("BOX_SCRATCH", ""))
    if not str(d):
        sys.exit("--scratch か BOX_SCRATCH を指定してください")
    d.mkdir(parents=True, exist_ok=True)
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scratch")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample"); s.add_argument("--batch", type=int, default=1)
    nx = sub.add_parser("next"); nx.add_argument("--count", type=int, default=1)
    z = sub.add_parser("zoom"); z.add_argument("frame", type=int); z.add_argument("cx", type=int); z.add_argument("cy", type=int)
    z.add_argument("--size", type=int, default=160); z.add_argument("--scale", type=int, default=4)
    t = sub.add_parser("tiles"); t.add_argument("frame", type=int)
    ad = sub.add_parser("add"); ad.add_argument("frame", type=int); ad.add_argument("status", choices=["visible", "absent", "unknown"])
    ad.add_argument("--box"); ad.add_argument("--note", default=""); ad.add_argument("--revise", action="store_true")
    sub.add_parser("status")
    q = sub.add_parser("qa"); q.add_argument("frame", type=int); q.add_argument("result", choices=["still_absent", "ball_found", "unsure"])
    q.add_argument("--note", default="")
    a = p.parse_args()

    if a.cmd == "sample":
        return sample(a.batch)
    done = labels()
    todo = [(b, o, k) for b, o, k in plan() if k not in done]
    if a.cmd == "status":
        n = len(done)
        vis = sum(r["status"] == "visible" for r in done.values())
        print(f"付けた {n}（visible {vis}、absent {sum(r['status'] == 'absent' for r in done.values())}、"
              f"unknown {sum(r['status'] == 'unknown' for r in done.values())}）／ 残り {len(todo)}")
        return
    if a.cmd == "next":
        if not todo:
            print("全部付けました"); return
        for b, o, k in todo[:a.count]:
            img = grid(read_frame(k), 0, 0, 1, 100)
            out = scratch(a)/f"f{k}_full.jpg"
            cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            print(f"batch {b} order {o} frame {k} -> {out}")
        return
    if a.cmd == "zoom":
        img = read_frame(a.frame)
        h, w = img.shape[:2]
        half = a.size//2
        x0 = min(max(0, a.cx - half), w - a.size); y0 = min(max(0, a.cy - half), h - a.size)
        crop = cv2.resize(img[y0:y0 + a.size, x0:x0 + a.size], None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_CUBIC)
        crop = grid(crop, x0, y0, a.scale, 10, every_label=2)
        out = scratch(a)/f"f{a.frame}_zoom_{a.cx}_{a.cy}.jpg"
        cv2.imwrite(str(out), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(out)
        return
    if a.cmd == "tiles":
        img = read_frame(a.frame)
        outs = []
        for i, (x0, y0) in enumerate([(0, 120), (640, 120), (0, 420), (640, 420)]):
            crop = cv2.resize(img[y0:y0 + 300, x0:x0 + 640], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            crop = grid(crop, x0, y0, 2, 50)
            out = scratch(a)/f"f{a.frame}_tile{i}.jpg"
            cv2.imwrite(str(out), crop, [cv2.IMWRITE_JPEG_QUALITY, 92]); outs.append(str(out))
        print("\n".join(outs))
        return
    if a.cmd == "add":
        if a.frame in done and not a.revise:
            sys.exit(f"フレーム {a.frame} は付け済みです（付け直すなら --revise）")
        if a.frame not in {k for _, _, k in plan()}:
            sys.exit(f"フレーム {a.frame} は選んだフレームではありません")
        box = [""]*4
        if a.status == "visible":
            if not a.box:
                sys.exit("visible には --box が必要です")
            box = [float(v) for v in a.box.split(",")]
            if len(box) != 4 or box[0] >= box[2] or box[1] >= box[3]:
                sys.exit("--box は x1,y1,x2,y2（x1<x2、y1<y2）")
        elif a.box:
            sys.exit("visible 以外に --box は付けません")
        new = not LABELS.exists()
        with LABELS.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(dict(frame=a.frame, status=a.status, x1=box[0], y1=box[1], x2=box[2], y2=box[3], note=a.note,
                            revision=int(a.revise), labelled_at=datetime.now().isoformat(timespec="seconds")))
        print(f"記録: {a.frame} {a.status} {a.box or ''} {a.note}")
        if a.status == "absent" and not a.revise:
            n_abs = sum(r["status"] == "absent" for k, r in done.items() if k != a.frame) + 1
            if n_abs % 10 == 0:
                print(f"※ absent の {n_abs} 枚目 → tiles で見直して qa に記録する")
        return
    if a.cmd == "qa":
        path = HERE/"qa_absent.csv"
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["frame", "tiles_result", "note", "checked_at"])
            w.writerow([a.frame, a.result, a.note, datetime.now().isoformat(timespec="seconds")])
        print(f"QA: {a.frame} {a.result} {a.note}")


if __name__ == "__main__":
    main()
