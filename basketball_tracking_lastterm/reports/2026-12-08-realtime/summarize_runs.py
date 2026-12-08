"""2026-12-08 のリアルタイム実験（results/realtime_tracking, results/realtime_shot）を1回ずつ集計する。

結果フォルダは読むだけで、書き換えない。出力はこのフォルダの runs.csv / runs.json / shots.csv。

session.json は Q/Esc/ウィンドウを閉じて正常終了したときだけ保存されるため、
ここでは全実行に共通して残っている frames.jsonl（表示した1フレーム1行）から計算する。
session.json がある実行では、その値と照合した結果も runs.json に残す。

使い方（basketball_tracking_lastterm フォルダで）:
    ..\\basketball_tracking_midterm\\.venv\\Scripts\\python.exe reports/2026-12-08-realtime/summarize_runs.py
"""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
LASTTERM = HERE.parents[1]
RESULTS = LASTTERM / "results"
JST = timezone(timedelta(hours=9))


def pct(values, q):
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, round(q * (len(s) - 1)))]


def video_info(path: Path):
    try:
        import cv2
    except ImportError:
        return dict(readable=None, note="cv2 not available")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return dict(readable=False)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    ok, _ = cap.read()
    cap.release()
    return dict(readable=bool(ok), frames=n, fps=fps)


def summarize(run: Path):
    kind, method, run_id = run.parts[-3], run.parts[-2], run.parts[-1]
    cfg = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    a = cfg["args"]
    started_utc = datetime.strptime(run_id.split("_")[1], "%Y%m%dT%H%M%S%fZ").replace(tzinfo=timezone.utc)

    frames, bad = [], 0
    for line in (run / "frames.jsonl").open(encoding="utf-8"):
        try:
            frames.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    n = len(frames)
    cap_t = [f["capture_s"] for f in frames]
    span = cap_t[-1] - cap_t[0] if n > 1 else 0.0
    intervals = [b - c for c, b in zip(cap_t, cap_t[1:])]
    with_result = [f for f in frames if f["result_ready"]]
    not_processed = sum(1 for f in with_result if f["processed"] is False)
    yolo = sum(1 for f in frames if f["yolo_executed"])
    ball = sum(1 for f in frames if f["bbox"] is not None)
    sources = {}
    for f in frames:
        sources[f["source"]] = sources.get(f["source"], 0) + 1
    margins = [f["result_margin_s"] for f in frames if f["result_margin_s"] is not None]
    delays = [f["display_delay_s"] for f in frames]

    shots = []
    sp = run / "shots.jsonl"
    if sp.exists():
        shots = [json.loads(l) for l in sp.open(encoding="utf-8") if l.strip()]

    session = None
    if (run / "session.json").exists():
        s = json.loads((run / "session.json").read_text(encoding="utf-8"))
        session = dict(session_seconds=s["session_seconds"], captured=s["captured"], displayed=s["displayed"],
                       drop_rate=s["tracking"]["drop_rate"], processing_ms_median=s["tracking"]["processing_ms"]["median"],
                       processing_ms_p95=s["tracking"]["processing_ms"]["p95"], yolo_calls=s["tracking"]["yolo_calls"],
                       power_end=s["power"]["end"], shots=None if s["shots"] is None else
                       {k: s["shots"][k] for k in ("attempts", "made", "missed")})

    power = cfg["power_at_start"]
    return dict(
        kind=kind, method=method, run=run_id,
        start_jst=started_utc.astimezone(JST).strftime("%H:%M:%S"),
        camera_index=a["camera_index"], size=f'{cfg["source"]["actual"]["width"]}x{cfg["source"]["actual"]["height"]}',
        reported_fps=round(cfg["source"]["actual"]["reported_fps"], 2), imgsz=a["imgsz"], record_raw=a["record_raw"],
        power_start=power["source"], battery_start=power["battery_percent"],
        session_json=session is not None,
        frames_logged=n, bad_lines=bad, logged_seconds=round(span, 1),
        capture_fps=round((n - 1) / span, 2) if span > 0 else None,
        interval_ms_median=round(1000 * statistics.median(intervals), 1) if intervals else None,
        interval_ms_p95=round(1000 * pct(intervals, .95), 1) if intervals else None,
        interval_ms_max=round(1000 * max(intervals), 1) if intervals else None,
        gaps_over_50ms=sum(1 for d in intervals if d > 0.05),
        missing_results=n - len(with_result),
        drop_rate=round(not_processed / len(with_result), 4) if with_result else None,
        yolo_per_s=round(yolo / span, 2) if span > 0 else None,
        ball_output_rate=round(ball / n, 4) if n else None,
        display_delay_median=round(statistics.median(delays), 3) if delays else None,
        result_margin_median=round(statistics.median(margins), 3) if margins else None,
        result_margin_min=round(min(margins), 3) if margins else None,
        rim=cfg.get("rim"),
        shots=len(shots), made=sum(1 for s in shots if s["result"] == "made"),
        missed=sum(1 for s in shots if s["result"] == "miss"),
        sources=sources, session=session, delayed_mp4=video_info(run / "delayed.mp4"),
        shot_events=shots,
    )


def main():
    runs = sorted(p.parent for p in RESULTS.glob("realtime_*/*/realtime_*/run_config.json"))
    rows = [summarize(r) for r in runs]
    rows.sort(key=lambda r: r["run"].split("_")[1])
    (HERE / "runs.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    flat = [k for k in rows[0] if k not in ("sources", "session", "delayed_mp4", "shot_events", "rim")]
    with (HERE / "runs.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(flat + ["rim", "mp4_frames", "mp4_readable"])
        for r in rows:
            w.writerow([r[k] for k in flat] + [r["rim"], r["delayed_mp4"].get("frames"), r["delayed_mp4"].get("readable")])
    with (HERE / "shots.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["method", "run", "frame_id", "time_s", "result", "reason", "start_frame", "crossed_frame", "min_rim_distance_px"])
        for r in rows:
            for s in r["shot_events"]:
                w.writerow([r["method"], r["run"], s["frame_id"], round(s["time_s"], 2), s["result"], s["reason"],
                            s["start_frame"], s["crossed_frame"], round(s["min_rim_distance_px"], 1)])
    print(f"{len(rows)} runs -> {HERE}")


if __name__ == "__main__":
    main()
