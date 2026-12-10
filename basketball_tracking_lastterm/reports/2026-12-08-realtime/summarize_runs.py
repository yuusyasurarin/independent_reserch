"""2026-12-08 のリアルタイム実験（results/realtime_tracking, results/realtime_shot）を1回ずつ集計する。

追跡はやり直さない。当時記録されたログ（frames.jsonl など）を数え直すだけなので、
今のPCや電源の状態に関係なく、何度実行しても同じ値になる。

- 対象は開始日時が日本時間 2026-12-08 の実行だけ（後日の実験は混ざらない）。
- 結果フォルダ（results/）は読むだけで、書き換えない。
- このフォルダの runs.csv / runs.json / shots.csv がすでにあるときは上書きせず、
  計算し直した内容と一致するかだけを確かめる。集計方法を変えて新しく出力したいときは
  --output で、まだ存在しない別のフォルダを指定する。

session.json は Q/Esc/ウィンドウを閉じて正常終了したときだけ保存されるため、
ここでは全実行に共通して残っている frames.jsonl（表示した1フレーム1行）から計算する。
session.json がある実行では、その値と照合した結果も runs.json に残す。

使い方（basketball_tracking_lastterm フォルダで）:
    ..\\basketball_tracking_midterm\\.venv\\Scripts\\python.exe reports/2026-12-08-realtime/summarize_runs.py
    ..\\basketball_tracking_midterm\\.venv\\Scripts\\python.exe reports/2026-12-08-realtime/summarize_runs.py --output reports/2026-12-08-realtime/recount_v2
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
LASTTERM = HERE.parents[1]
RESULTS = LASTTERM / "results"
JST = timezone(timedelta(hours=9))
EXPERIMENT_DATE_JST = "2026-12-08"
OUTPUT_FILES = ("runs.json", "runs.csv", "shots.csv")


def started_jst(run: Path) -> datetime:
    utc = datetime.strptime(run.name.split("_")[1], "%Y%m%dT%H%M%S%fZ").replace(tzinfo=timezone.utc)
    return utc.astimezone(JST)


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
        start_jst=started_jst(run).strftime("%H:%M:%S"),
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


def render(rows) -> dict[str, bytes]:
    """出力3ファイルの中身をバイト列で作る（書き込みはしない）。"""
    # 2026-12-08 の初回出力（Windows の write_text）と同じく、改行は CRLF に固定する
    out = {"runs.json": json.dumps(rows, ensure_ascii=False, indent=1).replace("\n", "\r\n").encode("utf-8")}
    flat = [k for k in rows[0] if k not in ("sources", "session", "delayed_mp4", "shot_events", "rim")]
    buf = io.StringIO(newline="")
    w = csv.writer(buf)
    w.writerow(flat + ["rim", "mp4_frames", "mp4_readable"])
    for r in rows:
        w.writerow([r[k] for k in flat] + [r["rim"], r["delayed_mp4"].get("frames"), r["delayed_mp4"].get("readable")])
    out["runs.csv"] = buf.getvalue().encode("utf-8-sig")
    buf = io.StringIO(newline="")
    w = csv.writer(buf)
    w.writerow(["method", "run", "frame_id", "time_s", "result", "reason", "start_frame", "crossed_frame", "min_rim_distance_px"])
    for r in rows:
        for s in r["shot_events"]:
            w.writerow([r["method"], r["run"], s["frame_id"], round(s["time_s"], 2), s["result"], s["reason"],
                        s["start_frame"], s["crossed_frame"], round(s["min_rim_distance_px"], 1)])
    out["shots.csv"] = buf.getvalue().encode("utf-8-sig")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path,
                   help="新しく出力するフォルダ（まだ存在しないこと）。省略時はこのフォルダの既存ファイルと照合だけする")
    a = p.parse_args(argv)

    all_runs = sorted(p.parent for p in RESULTS.glob("realtime_*/*/realtime_*/run_config.json"))
    runs = [r for r in all_runs if started_jst(r).strftime("%Y-%m-%d") == EXPERIMENT_DATE_JST]
    skipped = len(all_runs) - len(runs)
    if not runs:
        sys.exit(f"日本時間 {EXPERIMENT_DATE_JST} の実行が見つかりません")
    rows = sorted((summarize(r) for r in runs), key=lambda r: r["run"].split("_")[1])
    files = render(rows)
    print(f"{EXPERIMENT_DATE_JST} の実行 {len(rows)} 回を集計（別の日の実行 {skipped} 回は対象外）")

    if a.output is not None:
        out = a.output.resolve()
        if out.exists():
            sys.exit(f"{out} はすでにあります。上書きしないため、まだ存在しないフォルダを指定してください")
        out.mkdir(parents=True)
        for name, data in files.items():
            (out / name).write_bytes(data)
        print(f"新しく出力しました: {out}")
        return 0

    missing = [n for n in OUTPUT_FILES if not (HERE / n).exists()]
    if len(missing) == len(OUTPUT_FILES):
        for name, data in files.items():
            (HERE / name).write_bytes(data)
        print(f"初回の出力をしました: {HERE}")
        return 0
    if missing:
        sys.exit(f"出力ファイルの一部（{', '.join(missing)}）がありません。上書きを避けるため何もしません。--output で別のフォルダに出力してください")
    differ = [n for n in OUTPUT_FILES if (HERE / n).read_bytes() != files[n]]
    for n in OUTPUT_FILES:
        print(f"  {n}: {'違いあり' if n in differ else '一致'}")
    if differ:
        print("既存のファイルは上書きしていません。計算し直した内容を見るには --output で別のフォルダに出力してください")
        return 1
    print("既存の集計結果と完全に一致しました（ファイルは変更していません）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
