"""bridge を使う方式で、オンラインの出どころと bridge の後の出どころを数える（2026-12-16 追加。記録は読むだけ）。

  python replay.py --output replay_20261216

12/14 の AC 電源の回（`roi30` 以外。`roi30` は ../2026-12-16-roi30-sources で済み）の生映像（raw.mp4）を、
当日と同じ部品・同じ設定（各回の run_config.json の config と args）で1フレームずつ流し直す。
やり方は ../2026-12-16-roi30-sources/sources.py と同じで、次の点だけを方式に合わせて変えている。
  - 追跡の前段（frontend）：lk なら AdaptiveBallPolicy、template なら TemplateBallPolicy
  - 負荷適応（load_aware）の回は LoadAwareWorker（当日と同じ。時計を止めて遅れを出さないので、YOLO は省かれない）
  - ROI は roi_imgsz が 0 でない回だけ
  - 設定は profile_config ではなく、各回の run_config.json に保存された config をそのまま使う

出力（既にあれば止まる）：replay.json、per_frame_<回>.csv（列は sources.py と同じ＋ yolo_executed）
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys

LASTTERM = Path(__file__).resolve().parents[2]
MIDTERM = LASTTERM.parent / "basketball_tracking_midterm"
sys.path.insert(0, str(MIDTERM))
sys.path.insert(0, str(LASTTERM))
from src.adaptive_tracking import AdaptiveBallPolicy  # noqa: E402
from src.alternatives import RoiScheduler, TemplateBallPolicy  # noqa: E402
from src.detector import Detector  # noqa: E402
from src.lag_tracking import FixedLagBall  # noqa: E402
from src.realtime import TrackingWorker  # noqa: E402
from v2.load_aware import LoadAwareWorker  # noqa: E402

GYM = LASTTERM / "results" / "gym_20261214"
RUNS = ["A02_g_172139", "A09_g_181023", "A03_g_la_173107", "A08_g_la_180032",
        "A05_roi30_la_174552", "A06_roi30_la_175000", "B3_roi30_la_182145",
        "B1_template_181654", "B2_template_roi30_181949"]


def centre(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def category(o):
    on, fin = o["original_source"], o["source"]
    if on in ("YOLO", "YOLO_low"):
        return on + (" → そのまま" if fin == "G_bridge" else " → " + fin)
    if fin == "G_bridge":
        return on + " → 補間で置き換え" if on != "none" else "none → 補間で埋めた"
    return on + " → そのまま" if fin == on else on + " → " + fin


def replay(run, detector):
    import cv2
    rc = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    args, cfg = rc["args"], rc["config"]
    assert args["condition"] == "G" and args["method"] == "bridge", run
    cfg["device"] = "cuda:0"
    cap = cv2.VideoCapture(str(run / "raw.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    policy = {"template": TemplateBallPolicy}.get(args["frontend"], AdaptiveBallPolicy)(cfg, fps)
    smoother = FixedLagBall(fps, w, h, args["lookahead"], args["method"], max_bridge_s=args["max_bridge"])
    online = {}
    push = smoother.push

    def recording_push(row, candidates, detected, frame=None):
        online[row["frame_id"]] = row["bbox"]
        return push(row, candidates, detected, frame)
    smoother.push = recording_push
    roi = RoiScheduler(cfg["imgsz"], args["roi_imgsz"], args["roi_full_every"]) if args["roi_imgsz"] else None
    detect = (lambda image: roi.detect(detector, policy, image)) if roi else detector.detect
    frozen = {"now": 0.}
    clock = lambda: frozen["now"]  # noqa: E731
    worker = (LoadAwareWorker(policy, smoother, detect, fps, args["max_backlog"],
                              yolo_skip_backlog_s=args["yolo_skip_backlog"], clock=clock)
              if args["load_aware"] else TrackingWorker(policy, smoother, detect, fps, args["max_backlog"], clock))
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
    setup = dict(frontend=args["frontend"], load_aware=args["load_aware"], roi_imgsz=args["roi_imgsz"],
                 max_interval=cfg["adaptive"]["max_interval"], max_yolo_hz=cfg["adaptive"]["max_yolo_hz"])
    return out, dict(worker.counters), (dict(roi.counts) if roi else None), setup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--runs", nargs="*", default=RUNS, help="試すときだけ使う（既定は全回）")
    a = ap.parse_args()
    if a.output.exists():
        sys.exit(f"{a.output} が既にあります。上書きしません")
    first = json.loads(next((GYM / RUNS[0]).glob("realtime_*/run_config.json")).read_text(encoding="utf-8"))
    cfg = first["config"]
    cfg["device"] = "cuda:0"
    cwd = os.getcwd(); os.chdir(MIDTERM)
    detector = Detector(cfg, "s", "G")
    detector.warmup(1280, 720)
    os.chdir(cwd)
    a.output.mkdir(parents=True)
    result = {}
    for name in a.runs:
        run = next((GYM / name).glob("realtime_*"))
        rc = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
        assert rc["weights_path"] == first["weights_path"] and rc["config"]["imgsz"] == cfg["imgsz"], name
        out, counters, roi_counts, setup = replay(run, detector)
        live = {}
        for l in (run / "frames.jsonl").open(encoding="utf-8"):
            r = json.loads(l); live[r["frame_id"]] = r
        cats, agree, same_box, near, compared = {}, 0, 0, 0, 0
        rows = []
        for o in out:
            c = category(o)
            cats[c] = cats.get(c, 0) + 1
            d = None
            if o["online_bbox"] is not None and o["bbox"] is not None and o["original_source"] in ("LK", "motion_prediction") \
                    and o["source"] == "G_bridge":
                (x1, y1), (x2, y2) = centre(o["online_bbox"]), centre(o["bbox"])
                d = math.hypot(x1 - x2, y1 - y2)
            lv = live.get(o["frame_id"])
            if lv is not None:
                compared += 1
                kind = lambda s: "G_bridge" if s == "G_bridge" else ("none" if s in ("none", "dropped") else s)  # noqa: E731
                agree += kind(lv["source"]) == kind(o["source"])
                if lv["bbox"] is not None and o["bbox"] is not None:
                    (x1, y1), (x2, y2) = centre(lv["bbox"]), centre(o["bbox"])
                    near += math.hypot(x1 - x2, y1 - y2) <= 3.
                same_box += (lv["bbox"] is None) == (o["bbox"] is None)
            rows.append([o["frame_id"], o["original_source"], o["source"], c, None if d is None else round(d, 2),
                         None if lv is None else lv["source"], int(bool(o["yolo_executed"]))])
        with (a.output / f"per_frame_{name}.csv").open("w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["frame_id", "online_source", "final_source", "category", "moved_px", "live_final_source",
                         "yolo_executed"])
            wr.writerows(rows)
        live_sources, live_yolo = {}, 0
        for r in live.values():
            live_sources[r["source"]] = live_sources.get(r["source"], 0) + 1
            live_yolo += bool(r.get("yolo_executed"))
        result[name] = dict(
            setup=setup, frames=len(out), worker=counters, roi_calls=roi_counts,
            categories=dict(sorted(cats.items(), key=lambda kv: -kv[1])),
            check_against_live=dict(frames_compared=compared, same_final_source_kind=agree,
                                    same_has_box=same_box, both_box_centre_within_3px=near,
                                    live_final_sources=live_sources, live_yolo_executed=live_yolo,
                                    replay_yolo_executed=sum(r[-1] for r in rows)))
        print(name, json.dumps(result[name], ensure_ascii=False, indent=1), flush=True)
        (a.output / "replay.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
