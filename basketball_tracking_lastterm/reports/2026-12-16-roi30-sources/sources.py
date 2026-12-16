"""roi30 で、表示した位置が「どこから来たか」を数える（2026-12-16 追加。記録は読むだけ）。

  python sources.py --output sources_20261216

12/14 の roi30 の2回（A04・A07、AC 電源、当日の間引き0%）の生映像（raw.mp4）を、当日と同じ部品・同じ設定で
1フレームずつ流し直す（時計を止め、間引きなし。scripts/check_realtime_equivalence.py と同じやり方）。
各フレームについて、次の2つを記録する。
  オンラインの出どころ：YOLO（自信0.25以上）、YOLO_low（0.10〜0.25）、LK、motion_prediction（速度の予測）、none（見失い）
  bridge の後の出どころ：G_bridge（YOLO の当たりそのもの、または前後の当たりを直線でつないだ位置）か、
                        オンラインの位置をそのまま残したもの（LK、motion_prediction）か、none
置き換えたときは、オンラインの位置と bridge の位置の中心の距離も測る。

流し直しが当日と同じになるかは、当日の frames.jsonl と比べて確かめる（生映像は圧縮されているので、
カメラから直接受け取った当日の画像とは少し違い、完全には一致しない）。
出力（既にあれば止まる）：sources.json、per_frame_<回>.csv
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics as st
import sys

LASTTERM = Path(__file__).resolve().parents[2]
MIDTERM = LASTTERM.parent / "basketball_tracking_midterm"
sys.path.insert(0, str(MIDTERM))
from scripts.research_g import profile_config  # noqa: E402
from src.adaptive_tracking import AdaptiveBallPolicy  # noqa: E402
from src.alternatives import RoiScheduler  # noqa: E402
from src.detector import Detector  # noqa: E402
from src.lag_tracking import FixedLagBall  # noqa: E402
from src.realtime import TrackingWorker  # noqa: E402

RUNS = ["A04_roi30_173750", "A07_roi30_175327"]


def centre(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def replay(run, detector, cfg):
    import cv2
    args = json.loads((run / "run_config.json").read_text(encoding="utf-8"))["args"]
    cap = cv2.VideoCapture(str(run / "raw.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    c = json.loads(json.dumps(cfg))
    c["adaptive"]["max_interval"] = args["max_interval"]
    c["adaptive"]["max_yolo_hz"] = args["max_yolo_hz"]
    policy = AdaptiveBallPolicy(c, fps)
    smoother = FixedLagBall(fps, w, h, args["lookahead"], args["method"], max_bridge_s=args["max_bridge"])
    online = {}
    push = smoother.push

    def recording_push(row, candidates, detected, frame=None):
        online[row["frame_id"]] = row["bbox"]
        return push(row, candidates, detected, frame)
    smoother.push = recording_push
    roi = RoiScheduler(c["imgsz"], args["roi_imgsz"], args["roi_full_every"])
    frozen = {"now": 0.}
    worker = TrackingWorker(policy, smoother, lambda image: roi.detect(detector, policy, image), fps, args["max_backlog"],
                            lambda: frozen["now"])
    out, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frozen["now"] = i / fps
        out += worker.step(i, i / fps, frame, False)
        i += 1
        if i % 2000 == 0:
            print(run.parent.name, i, "frames", flush=True)
    out += worker.flush()
    cap.release()
    for o in out:
        o["online_bbox"] = online.get(o["frame_id"])
    return out, dict(worker.counters), dict(roi.counts)


def category(o):
    on, fin = o["original_source"], o["source"]
    if on in ("YOLO", "YOLO_low"):
        return on + (" → そのまま" if fin == "G_bridge" else " → " + fin)
    if fin == "G_bridge":
        return on + " → 補間で置き換え" if on != "none" else "none → 補間で埋めた"
    return on + " → そのまま" if fin == on else on + " → " + fin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists():
        sys.exit(f"{a.output} が既にあります。上書きしません")
    cfg = profile_config("f")
    cfg["device"] = "cuda:0"
    cwd = os.getcwd(); os.chdir(MIDTERM)
    detector = Detector(cfg, "s", "G")
    detector.warmup(1280, 720)
    os.chdir(cwd)
    a.output.mkdir(parents=True)
    result = {}
    for name in RUNS:
        run = next((LASTTERM / "results" / "gym_20261214" / name).glob("realtime_*"))
        out, counters, roi_counts = replay(run, detector, cfg)
        live = {}
        for l in (run / "frames.jsonl").open(encoding="utf-8"):
            r = json.loads(l); live[r["frame_id"]] = r
        cats, moved, agree, same_box, near = {}, {}, 0, 0, 0
        compared = 0
        rows = []
        for o in out:
            c = category(o)
            cats[c] = cats.get(c, 0) + 1
            d = None
            if o["online_bbox"] is not None and o["bbox"] is not None and o["original_source"] in ("LK", "motion_prediction") \
                    and o["source"] == "G_bridge":
                (x1, y1), (x2, y2) = centre(o["online_bbox"]), centre(o["bbox"])
                d = math.hypot(x1 - x2, y1 - y2)
                moved.setdefault(o["original_source"], []).append(d)
            lv = live.get(o["frame_id"])
            if lv is not None:
                compared += 1
                kind = lambda s: "G_bridge" if s == "G_bridge" else ("none" if s in ("none", "dropped") else s)
                agree += kind(lv["source"]) == kind(o["source"])
                if lv["bbox"] is not None and o["bbox"] is not None:
                    (x1, y1), (x2, y2) = centre(lv["bbox"]), centre(o["bbox"])
                    near += math.hypot(x1 - x2, y1 - y2) <= 3.
                same_box += (lv["bbox"] is None) == (o["bbox"] is None)
            rows.append([o["frame_id"], o["original_source"], o["source"], c, None if d is None else round(d, 2),
                         None if lv is None else lv["source"]])
        with (a.output / f"per_frame_{name}.csv").open("w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["frame_id", "online_source", "final_source", "category", "moved_px", "live_final_source"])
            wr.writerows(rows)
        live_sources = {}
        for r in live.values():
            live_sources[r["source"]] = live_sources.get(r["source"], 0) + 1
        result[name] = dict(
            frames=len(out), worker=counters, roi_calls=roi_counts, categories=dict(sorted(cats.items(), key=lambda kv: -kv[1])),
            moved_px={k: dict(n=len(v), median=st.median(v), p90=sorted(v)[int(.9 * (len(v) - 1))], max=max(v)) for k, v in moved.items()},
            check_against_live=dict(frames_compared=compared, same_final_source_kind=agree,
                                    same_has_box=same_box, both_box_centre_within_3px=near,
                                    live_final_sources=live_sources))
        print(name, json.dumps(result[name], ensure_ascii=False, indent=1), flush=True)
    (a.output / "sources.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
