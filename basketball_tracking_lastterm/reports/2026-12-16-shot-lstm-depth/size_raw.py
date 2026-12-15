"""【補助 D】12/14 の生映像（raw.mp4）で、リングの近くのボールの大きさを測り直す。正解は読まない。

  python size_raw.py --output size_raw_20261216

v1m0 が見つけた12/14の全判定（シュートではない動きも含む）について、横切ったフレームの前15〜後5フレームのうち、
当日の枠の中心がリングの高さから枠の幅1.5倍以内のフレームで、YOLO をかけ直す。
  zoom ：当日の枠の中心の周り 320×320 を切り出し、2倍（640）に拡大して YOLO をかける（PROTOCOL.md の方法）
  full ：全画面を元の解像度（1280）で YOLO にかける（参考）
当日の枠の中心から20px以内で、自信0.25以上の候補のうち一番近いものを使う。大きさ＝(幅＋高さ)/2。

ばらつき：1本の判定の中で、大きさの相対標準偏差（4フレーム以上あるもの）の中央値。
          当日の記録（12/08）では 5.2%。2.5% 以下なら PROTOCOL.md の D の採点に進む。
出力（既にあれば止まる）：measurements.csv、noise.json
"""
import argparse
import csv
import json
from pathlib import Path
import statistics as st
import sys

import cv2
import numpy as np

from shotdata import collect, LASTTERM, SIZE_NEAR_RIMW, SIZE_WINDOW, centre

MIDTERM = LASTTERM.parent / "basketball_tracking_midterm"
sys.path.insert(0, str(MIDTERM))
from scripts.research_g import profile_config  # noqa: E402
from src.detector import Detector  # noqa: E402

CROP, ZOOM_IMGSZ, FULL_IMGSZ, CONF, NEAR_PX = 320, 640, 1280, .25, 20.


def pick(cands, cx, cy, ox=0., oy=0.):
    best = None
    for c in cands:
        if c["confidence"] < CONF:
            continue
        b = c["bbox"]
        x, y = (b[0] + b[2]) / 2 + ox, (b[1] + b[3]) / 2 + oy
        d = ((x - cx) ** 2 + (y - cy) ** 2) ** .5
        if d <= NEAR_PX and (best is None or d < best[0]):
            best = (d, ((b[2] - b[0]) + (b[3] - b[1])) / 2, c["confidence"])
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists():
        sys.exit(f"{a.output} が既にあります。上書きしません")
    cfg = profile_config("f")
    cfg["device"] = "cuda:0"
    import os
    cwd = os.getcwd(); os.chdir(MIDTERM)          # 設定の相対パスは basketball_tracking_midterm から解決する
    det = Detector(cfg, "s", "G")
    os.chdir(cwd)
    events = collect("1214")
    by_run = {}
    for s in events:
        by_run.setdefault(s["run"], []).append(s)
    out = []
    for run, evs in by_run.items():
        frames = {json.loads(l)["frame_id"]: json.loads(l) for l in (Path(run) / "frames.jsonl").open(encoding="utf-8")}
        need = {}
        for s in evs:
            x1, y1, x2, y2 = s["rim"]
            rim_y, rim_w = (y1 + y2) / 2, x2 - x1
            for f in range(s["anchor"] + SIZE_WINDOW[0], s["anchor"] + SIZE_WINDOW[1] + 1):
                r = frames.get(f)
                if r and r["bbox"]:
                    cx, cy = centre(r["bbox"])
                    if abs(cy - rim_y) <= SIZE_NEAR_RIMW * rim_w:
                        need.setdefault(f, []).append((s, cx, cy, rim_w))
        cap = cv2.VideoCapture(str(Path(run) / "raw.mp4"))
        last = max(need) if need else -1
        f = 0
        while f <= last:
            ok, img = cap.read()
            if not ok:
                break
            if f in need:
                h, w = img.shape[:2]
                full = det.detect(img, imgsz=FULL_IMGSZ)[0]
                for s, cx, cy, rim_w in need[f]:
                    x0 = int(min(max(cx - CROP / 2, 0), w - CROP)); y0 = int(min(max(cy - CROP / 2, 0), h - CROP))
                    zoom = det.detect(np.ascontiguousarray(img[y0:y0 + CROP, x0:x0 + CROP]), imgsz=ZOOM_IMGSZ)[0]
                    pz, pf = pick(zoom, cx, cy, x0, y0), pick(full, cx, cy)
                    live = frames[f]["bbox"]
                    out.append(dict(slot=s["slot"], start_frame=s["start_frame"], frame_id=s["frame_id"], frame=f,
                                    live_size=((live[2] - live[0]) + (live[3] - live[1])) / 2 / rim_w,
                                    live_yolo=bool(frames[f].get("yolo_executed")),
                                    zoom_size=None if pz is None else pz[1] / rim_w, full_size=None if pf is None else pf[1] / rim_w))
            f += 1
        print(Path(run).parent.name, "frames measured:", sum(len(v) for v in need.values()), flush=True)

    def noise(col, only_live_yolo=False):
        rel = []
        groups = {}
        for m in out:
            if m[col] is not None and (not only_live_yolo or m["live_yolo"]):
                groups.setdefault((m["slot"], m["start_frame"], m["frame_id"]), []).append(m[col])
        for v in groups.values():
            if len(v) >= 4:
                rel.append(st.pstdev(v) / st.mean(v))
        return dict(events=len(rel), median_rel_std=st.median(rel) if rel else None)

    res = dict(note="12/14, all v1m0 events, labels not read", crop=CROP, zoom_imgsz=ZOOM_IMGSZ, full_imgsz=FULL_IMGSZ,
               frames=len(out),
               live_yolo_frames=noise("live_size", True), zoom=noise("zoom_size"), full=noise("full_size"),
               zoom_found=sum(m["zoom_size"] is not None for m in out), full_found=sum(m["full_size"] is not None for m in out))
    a.output.mkdir(parents=True)
    with (a.output / "measurements.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)
    (a.output / "noise.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
