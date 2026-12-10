"""【12/14 撮影後】保存した記録がそろっているかを確かめ、速さの表を作る（2026-12-10 追加）。読むだけ。

  python gym/check_session.py results/gym_20261214
  python gym/check_session.py results/gym_20261214 --output reports/2026-12-14-gym/summary   # 表を新しいフォルダに書き出す

1回ごとに確かめること
  - session.json が最後まで保存されたか（complete、stop_reason）
  - raw.mp4 のフレーム数が frames.jsonl の行数と同じか。書けなかったフレーム（raw_dropped_frames）が 0 か
    （どちらも画面に出したフレームだけ。止めた時点で表示待ちだった最後の約3秒は入らない）
    → 0 なら raw.mp4 の k 番目 = frames.jsonl の frame_id k なので、正解付けと全方式の流し直しにそのまま使える
  - frames.jsonl の行数、得点判定の数（v1・v1m0・v2）、その場の記録（live_labels.csv）の数
速さ：間引き率、YOLO回/秒、YOLOを省いたフレーム（負荷適応）、1分ごとの間引き率、電源と残量（開始・終了）
--output を付けたときだけ、summary.md と summary.json を書き出します（既にあれば止まる）。
"""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym.gym_common import read_json, run_dirs  # noqa: E402


def frame_count(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else None
    cap.release()
    return n


def per_minute(run):
    rows = [json.loads(l) for l in (run/"frames.jsonl").open(encoding="utf-8")]
    out = []
    for i in range(0, len(rows), 1800):
        chunk = rows[i:i+1800]
        out.append(round(sum(r["source"] == "dropped" for r in chunk)/len(chunk), 3))
    return out, len(rows)


def check(run):
    cfg = read_json(run/"run_config.json") or {}
    s = read_json(run/"session.json")
    v2 = cfg.get("v2") or {}
    row = dict(slot=run.parent.name, run=run.name, kind=(cfg.get("source") or {}).get("kind"),
               load_aware=v2.get("load_aware"), rim=cfg.get("rim"), problems=[])
    if s is None:
        row["problems"].append("session.json なし")
        return row
    t, p = s["tracking"], s.get("power") or {}
    received = max(1, t["received"])
    minutes, lines = per_minute(run)
    raw = run/"raw.mp4"
    n_raw = frame_count(raw) if raw.is_file() else None
    shots = (s.get("shots") or {}).get("judges") or {}
    live = 0
    if (run/"live_labels.csv").is_file():
        with (run/"live_labels.csv").open(encoding="utf-8") as f:
            live = sum(1 for r in csv.DictReader(f) if r["result"] in ("made", "miss"))
    row.update(complete=s.get("complete"), stop_reason=s.get("stop_reason"), seconds=round(s["session_seconds"], 1),
               captured=t["received"], frames_jsonl=lines, raw_frames=n_raw, raw_recorded=s.get("raw_recorded"),
               raw_dropped=len(s.get("raw_dropped_frames") or []), drop_rate=t["dropped"]/received,
               yolo_per_s=t["yolo_calls"]*30/received, yolo_skipped_load=t.get("yolo_skipped_load"),
               processing_ms_median=t["processing_ms"]["median"], drop_rate_per_minute=minutes,
               power_start=(p.get("start") or {}).get("source"), battery_start=(p.get("start") or {}).get("battery_percent"),
               battery_saver_start=(p.get("start") or {}).get("battery_saver"),
               power_end=(p.get("end") or {}).get("source"), battery_end=(p.get("end") or {}).get("battery_percent"),
               shots={k: f"{v['made']}/{v['attempts']}" for k, v in shots.items()}, live_labels=live,
               has_labels=(run/"shot_labels.csv").is_file())
    if not s.get("complete"):
        row["problems"].append("session.json が途中経過のまま（強制終了？）")
    if n_raw is None:
        row["problems"].append("raw.mp4 なし")
    elif n_raw != lines:
        # raw.mp4 は画面に出したフレームだけを書く（止めた時点で表示待ちだった最後の約3秒は入らない）。
        # frames.jsonl も同じなので、両者の数が同じなら k 番目どうしが対応する
        row["problems"].append(f"raw.mp4 のフレーム数 {n_raw} ≠ frames.jsonl の行数 {lines}")
    if row["raw_dropped"]:
        row["problems"].append(f"raw.mp4 に書けなかったフレーム {row['raw_dropped']} 枚")
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, help="summary.md・summary.json を書き出す新しいフォルダ")
    a = p.parse_args()
    rows = [check(r) for r in run_dirs(a.root)]
    if not rows:
        sys.exit(f"{a.root} に実行フォルダがありません")
    pct = lambda v: "−" if v is None else f"{v:.1%}"
    lines = ["| 枠 | 負荷適応 | 電源（開始→終了） | 秒 | 間引き率 | YOLO回/秒 | YOLOを省いた | 1分ごとの間引き率 | raw | 判定 v1m0 | その場の記録 | 問題 |",
             "|---|---|---|---:|---:|---:|---:|---|---|---|---:|---|"]
    for r in rows:
        if "captured" not in r:
            lines.append(f"| {r['slot']} | {r['load_aware']} |||||||||| {'; '.join(r['problems'])} |"); continue
        raw = "OK" if r["raw_frames"] == r["frames_jsonl"] and not r["raw_dropped"] else f"{r['raw_frames']}/{r['frames_jsonl']}"
        lines.append(f"| {r['slot']} | {'あり' if r['load_aware'] else 'なし'} | {r['power_start']} {r['battery_start']}% → "
                     f"{r['power_end']} {r['battery_end']}% | {r['seconds']:.0f} | {pct(r['drop_rate'])} | {r['yolo_per_s']:.1f} | "
                     f"{r['yolo_skipped_load'] if r['yolo_skipped_load'] is not None else '−'} | "
                     f"{' → '.join(f'{v:.0%}' for v in r['drop_rate_per_minute'])} | {raw} | {r['shots'].get('v1m0', '−')} | "
                     f"{r['live_labels']} | {'; '.join(r['problems']) or 'なし'} |")
    table = "\n".join(lines)
    print(table)
    bad = [r for r in rows if r["problems"]]
    print(f"\n{len(rows)} 回中、問題のある回 {len(bad)} 回")
    if a.output:
        if a.output.exists():
            sys.exit(f"{a.output} が既にあります。上書きしません")
        a.output.mkdir(parents=True)
        (a.output/"summary.md").write_text(f"# {a.root.name} の記録の確認\n\n{table}\n", encoding="utf-8")
        (a.output/"summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print("書き出しました:", a.output)


if __name__ == "__main__":
    main()
