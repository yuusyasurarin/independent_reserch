"""A02_g_172139 の1本の映像で、g（LK）と template（テンプレート照合）を流し直し、追跡の判断をフレームごとに記録する
（2026-12-16 追加。記録は読むだけ）。

  python replay.py --output replay_20261216            # g と template の両方
  python replay.py --output replay_20261216 --methods g

設定は、12/15 の採点に使った流し直しの run_config.json（config と args）をそのまま使う。
やり方は ../2026-12-16-bridge-sources/a02_replay.py と同じ（時計を止め、間引きなし）。
追跡の方針クラスを包んで、毎フレームの次の値を記録する（方針の動きは変えない）：
  YOLO を呼びたい理由・予算で見送ったか・直前30フレームの YOLO 回数、LK・照合の成否と枠、
  採用した出どころ、信頼度 0.25 以上の候補の、範囲（max(12px, 直径×2.5)）に対する最も近い距離。
最後に、../2026-12-16-bridge-sources/a02_replay_20261216/per_frame_<方式>.csv と、
出どころと YOLO の実行がフレームごとに一致するかを確かめる。

出力（既にあれば止まる）：detail_<方式>.csv（全9,840フレーム）、detail_<方式>.json
"""
import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LASTTERM = HERE.parents[1]
MIDTERM = LASTTERM.parent / "basketball_tracking_midterm"
sys.path.insert(0, str(MIDTERM))
from src.adaptive_tracking import AdaptiveBallPolicy  # noqa: E402
from src.alternatives import TemplateBallPolicy  # noqa: E402
from src.common import center  # noqa: E402
from src.detector import Detector  # noqa: E402
from src.lag_tracking import FixedLagBall  # noqa: E402
from src.realtime import TrackingWorker  # noqa: E402

R = LASTTERM / "results"
VIDEO = next((R / "gym_20261214" / "A02_g_172139").glob("realtime_*/raw.mp4"))
RUNS = {"g": R / "gym_20261214_replay/A02_g_172139/g",
        "template": R / "gym_20261214_replay/A02_g_172139/template"}
POLICY = {"g": AdaptiveBallPolicy, "template": TemplateBallPolicy}
FRONTEND = {"g": "lk", "template": "template"}
REF = HERE.parent / "2026-12-16-bridge-sources" / "a02_replay_20261216"
COLS = ["frame_id", "had_box", "reason", "wanted", "deferred", "calls_in_window",
        "frontend_ok", "frontend_score", "motion_change", "n_points_before", "n_points_after",
        "prev_box", "frontend_box", "predicted_box",
        "yolo", "n_cand", "n_high", "nearest_high_over_gate", "source", "events"]


def box(b):
    return "" if b is None else " ".join(f"{v:.2f}" for v in b)


def logging_policy(base, log):
    class Logging(base):
        def needs_detection(self, frame_id, frame=None):
            had_box = self.box is not None
            n_before = "" if self.points is None else len(self.points)
            prev_box = None if self.box is None else list(self.box)
            result = super().needs_detection(frame_id, frame)  # prepare() で LK・照合をすませる
            deferred = "detection_budget_deferred" in self.events
            log[frame_id] = dict(
                frame_id=frame_id, had_box=int(had_box), reason=self.request_reason,
                wanted=int(result or deferred), deferred=int(deferred),
                calls_in_window=len(self.calls),  # 判断の時点で、直前30フレームに YOLO を動かした回数
                frontend_ok=int(self.flow_box is not None),
                # template：照合の最高スコア（照合したときだけ）。g：残った点の割合（LK が最後まで計算できたときだけ）
                frontend_score="" if self.flow_error is None else f"{self.flow_fraction:.3f}",
                motion_change=int("motion_change" in self.events),
                n_points_before=n_before,
                n_points_after="" if self.flow_points is None else len(self.flow_points),
                prev_box=box(prev_box), frontend_box=box(self.flow_box), predicted_box=box(self.predicted_box))
            return result

        def update(self, frame, frame_id, candidates, detected):
            # 候補を選ぶときの基準の位置（update() の中と同じ順で決める。期限切れなら基準なし）
            expired = (self.last_high is not None
                       and (frame_id - self.last_high) / self.fps > self.cfg["max_age_s"] + 1e-9)
            ref = None if expired else (self.flow_box or self.predicted_box)
            high = [c for c in candidates if c["confidence"] >= self.cfg["confidence"]]
            row = super().update(frame, frame_id, candidates, detected)
            d = log[frame_id]
            d.update(yolo=int(bool(detected)), n_cand=len(candidates), n_high=len(high),
                     source=row["source"], events="|".join(row["events"]))
            if ref is not None and high:
                gate = max(12., max(ref[2] - ref[0], ref[3] - ref[1]) * self.options["motion_gate_diameters"])
                d["nearest_high_over_gate"] = f"{min(math.dist(center(c['bbox']), center(ref)) for c in high) / gate:.2f}"
            return row
    return Logging


def replay(m, rc, detector):
    import cv2
    args, cfg = rc["args"], dict(rc["config"], device="cuda:0")
    assert (args["condition"] == "G" and args["frontend"] == FRONTEND[m] and not args["roi_imgsz"]
            and args["method"] == "bridge" and not args["load_aware"]), m
    assert Path(args["video"]).resolve() == VIDEO.resolve(), args["video"]
    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    log = {}
    policy = logging_policy(POLICY[m], log)(cfg, fps)
    smoother = FixedLagBall(fps, w, h, args["lookahead"], args["method"], max_bridge_s=args["max_bridge"])
    frozen = {"now": 0.}
    worker = TrackingWorker(policy, smoother, detector.detect, fps, args["max_backlog"], lambda: frozen["now"])
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frozen["now"] = i / fps
        worker.step(i, i / fps, frame, False)
        i += 1
        if i % 2000 == 0:
            print(m, i, "frames", flush=True)
    worker.flush()
    cap.release()
    return log, dict(worker.counters), dict(budget=policy.budget, window=policy.window)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--methods", nargs="*", default=list(RUNS))
    a = ap.parse_args()
    out = a.output if a.output.is_absolute() else HERE / a.output
    out.mkdir(parents=True, exist_ok=True)
    for m in a.methods:
        if (out / f"detail_{m}.csv").exists():
            sys.exit(f"detail_{m}.csv が既にあります。上書きしません")
    rcs = {m: json.loads(next(RUNS[m].glob("realtime_*/run_config.json")).read_text(encoding="utf-8")) for m in a.methods}
    first = rcs[a.methods[0]]
    cfg = dict(first["config"], device="cuda:0")
    cwd = os.getcwd(); os.chdir(MIDTERM)
    detector = Detector(cfg, "s", "G")
    detector.warmup(1280, 720)
    os.chdir(cwd)
    for m in a.methods:
        rc = rcs[m]
        assert rc["weights_path"] == first["weights_path"] and rc["config"]["imgsz"] == cfg["imgsz"], m
        log, counters, budget = replay(m, rc, detector)
        ref = {int(r["frame_id"]): r for r in csv.DictReader((REF / f"per_frame_{m}.csv").open(encoding="utf-8"))}
        same = sum(log[k]["source"] == ref[k]["online_source"] and str(log[k]["yolo"]) == ref[k]["yolo_executed"]
                   for k in log)
        with (out / f"detail_{m}.csv").open("w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, COLS)
            wr.writeheader()
            for k in sorted(log):
                wr.writerow({c: log[k].get(c, "") for c in COLS})
        info = dict(method=m,
                    run_config=str(next(RUNS[m].glob("realtime_*/run_config.json")).relative_to(LASTTERM)).replace("\\", "/"),
                    frames=len(log), worker=counters, yolo_budget=budget,
                    check_against_bridge_sources=dict(file=f"../2026-12-16-bridge-sources/a02_replay_20261216/per_frame_{m}.csv",
                                                      same_online_source_and_yolo=same, frames=len(ref)))
        (out / f"detail_{m}.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
