"""A02_g_172139 の1本の映像で、bridge を使う7方式を流し直し、フレームごとの出どころと位置を記録する
（2026-12-16 追加。記録は読むだけ）。

  python a02_replay.py --output a02_replay_20261216

12/15 の正解（../2026-12-14-gym/box_eval/labels_user.csv、800フレーム）で、
「LK・速度の予測の位置」と「bridge で置き換えた位置」のどちらが正しかったかを採点するために使う（採点は a02_score.py）。
設定は、12/15 の採点に使った流し直しの run_config.json（config と args）をそのまま使う。
やり方は replay.py と同じ（時計を止め、間引きなし）。nolk は NoLKBallPolicy（YOLO の間は等速の予測で、記録上は LK と書かれる）。

出力（方式ごとに既にあれば止まる）：per_frame_<方式>.csv（全9,840フレーム、両方の枠つき）、replay_<方式>.json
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
from src.adaptive_tracking import AdaptiveBallPolicy  # noqa: E402
from src.alternatives import NoLKBallPolicy, RoiScheduler, TemplateBallPolicy  # noqa: E402
from src.detector import Detector  # noqa: E402
from src.lag_tracking import FixedLagBall  # noqa: E402
from src.realtime import TrackingWorker  # noqa: E402

R = LASTTERM / "results"
VIDEO = next((R / "gym_20261214" / "A02_g_172139").glob("realtime_*/raw.mp4"))
# 12/15 の採点（../2026-12-14-gym/box_eval/evaluate_boxes.py の RUNS）と同じフォルダ
RUNS = {
    "full30": R / "gym_20261214_replay/A02_g_172139/full30",
    "roi30": R / "gym_20261214_replay/A02_g_172139/roi30",
    "template_roi30": R / "gym_20261214_replay_rerun/A02_g_172139/template_roi30",
    "g": R / "gym_20261214_replay/A02_g_172139/g",
    "nolk": R / "gym_20261214_replay/A02_g_172139/nolk",
    "template": R / "gym_20261214_replay/A02_g_172139/template",
    "roi15": R / "gym_20261214_replay_rerun/A02_g_172139/roi15",
}
POLICY = {"lk": AdaptiveBallPolicy, "template": TemplateBallPolicy, "nolk": NoLKBallPolicy}


def centre(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def box(b):
    return "" if b is None else " ".join(f"{v:.2f}" for v in b)


def replay(rc, detector):
    import cv2
    args, cfg = rc["args"], rc["config"]
    assert args["condition"] == "G" and args["method"] == "bridge" and not args["load_aware"]
    assert Path(args["video"]).resolve() == VIDEO.resolve(), args["video"]
    cfg["device"] = "cuda:0"
    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    policy = POLICY[args["frontend"]](cfg, fps)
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
    worker = TrackingWorker(policy, smoother, detect, fps, args["max_backlog"], lambda: frozen["now"])
    out, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frozen["now"] = i / fps
        out += worker.step(i, i / fps, frame, False)
        i += 1
        if i % 2000 == 0:
            print(args["frontend"], args["roi_imgsz"], i, "frames", flush=True)
    out += worker.flush()
    cap.release()
    for o in out:
        o["online_bbox"] = online.get(o["frame_id"])
    return out, dict(worker.counters), (dict(roi.counts) if roi else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--methods", nargs="*", default=list(RUNS))
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    rcs = {m: json.loads(next(RUNS[m].glob("realtime_*/run_config.json")).read_text(encoding="utf-8")) for m in a.methods}
    for m in a.methods:
        if (a.output / f"per_frame_{m}.csv").exists():
            sys.exit(f"per_frame_{m}.csv が既にあります。上書きしません")
    first = rcs[a.methods[0]]
    cfg = dict(first["config"], device="cuda:0")
    cwd = os.getcwd(); os.chdir(MIDTERM)
    detector = Detector(cfg, "s", "G")
    detector.warmup(1280, 720)
    os.chdir(cwd)
    for m in a.methods:
        rc = rcs[m]
        assert rc["weights_path"] == first["weights_path"] and rc["config"]["imgsz"] == cfg["imgsz"], m
        out, counters, roi_counts = replay(rc, detector)
        ref = [json.loads(l) for l in next(RUNS[m].glob("realtime_*/frames.jsonl")).open(encoding="utf-8")]
        ref = {r["frame_id"]: r for r in ref}
        kind = lambda s: "G_bridge" if s == "G_bridge" else ("none" if s in ("none", "dropped") else s)  # noqa: E731
        same, near, both = 0, 0, 0
        with (a.output / f"per_frame_{m}.csv").open("w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["frame_id", "online_source", "online_bbox", "final_source", "final_bbox", "yolo_executed",
                         "ref_final_source", "ref_bbox"])
            for o in out:
                r = ref.get(o["frame_id"])
                if r is not None:
                    same += kind(r["source"]) == kind(o["source"])
                    if r["bbox"] is not None and o["bbox"] is not None:
                        both += 1
                        (x1, y1), (x2, y2) = centre(r["bbox"]), centre(o["bbox"])
                        near += math.hypot(x1 - x2, y1 - y2) <= 3.
                wr.writerow([o["frame_id"], o["original_source"], box(o["online_bbox"]), o["source"], box(o["bbox"]),
                             int(bool(o["yolo_executed"])), "" if r is None else r["source"],
                             "" if r is None else box(r["bbox"])])
        info = dict(method=m, run_config=str(next(RUNS[m].glob("realtime_*/run_config.json")).relative_to(LASTTERM)).replace("\\", "/"),
                    frames=len(out), worker=counters, roi_calls=roi_counts,
                    check_against_1215_replay=dict(frames=len(ref), same_final_source_kind=same,
                                                   both_have_box=both, centre_within_3px=near,
                                                   ref_yolo_executed=sum(bool(r.get("yolo_executed")) for r in ref.values())))
        (a.output / f"replay_{m}.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
