"""シュート1本ずつの特徴を、当日の記録から取り出す（2026-12-16 追加。読むだけ、記録は変えない）。

シュートの検出は v1m0（src/shot.py の ShotJudge、余裕0）をそのまま使う。v1m0 は 12/08・12/14 ともシュートを
1本も見逃していない。この研究で置き換えるのは「見つけたシュートが成功か失敗か」を決める部分だけ。

- 位置：各実行の frames.jsonl（当日画面に出した、補間した後の枠）。gym/evaluate_judges.py と同じ。
- 正解：shot_labels.csv と shot_excluded.csv（本人が付けたもの）。照合も evaluate_judges.py と同じ
  （判定の区間の前後15フレーム、1対1）。
- 大きさ：YOLO が実際に動いたフレーム（yolo_executed）の枠だけを使う。補間したフレームの大きさは、
  前後の値をつないだだけなので、奥行きの手がかりにならない。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

LASTTERM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LASTTERM))
from gym.gym_common import read_json, run_dirs  # noqa: E402
from v2.shot_v2 import ShotJudge  # noqa: E402
from shot.evaluate_realtime_shots import apply_excluded, load_excluded, load_labels, match  # noqa: E402

RESULTS = LASTTERM / "results"
TOLERANCE = 15
WINDOW = (-30, 30)          # LSTM に渡す区間：横切ったフレームの前30〜後30（約2秒）
SIZE_WINDOW = (-15, 5)      # 大きさを測る区間：横切る前15〜後5フレーム
SIZE_NEAR_RIMW = 1.5        # 大きさを測るのは、ボールの中心がリングの高さから枠の幅1.5倍以内のときだけ


def runs_1208():
    """12/08（開発用）：本人の正解がある10回。"""
    return [p.parent for p in sorted((RESULTS / "realtime_shot").glob("*/*/shot_labels.csv"))]


def runs_1214():
    """12/14（評価用）：本人の正解がある13回（evaluate_judges.py と同じ選び方）。"""
    out = []
    for run in run_dirs(RESULTS / "gym_20261214"):
        src = read_json(run / "source_run.json")
        lab = Path(src["source_run"]) if src else run
        if (lab / "shot_labels.csv").is_file():
            out.append(run)
    return out


def load_frames(run):
    return [json.loads(l) for l in (run / "frames.jsonl").open(encoding="utf-8") if l.strip()]


def centre(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def anchor_frame(by_id, ev, rim_y, rim_cx, half):
    """リングの高さを上から下へ横切ったフレーム。無ければ、リングに一番近づいたフレーム。"""
    prev = None
    for f in range(ev["start_frame"], ev["frame_id"] + 1):
        r = by_id.get(f)
        if not r or not r["bbox"]:
            continue
        x, y = centre(r["bbox"])
        if prev is not None and prev < rim_y <= y:
            return f, True
        prev = y
    best, best_d = ev["frame_id"], math.inf
    for f in range(ev["start_frame"], ev["frame_id"] + 1):
        r = by_id.get(f)
        if r and r["bbox"]:
            x, y = centre(r["bbox"])
            d = math.hypot(max(0., abs(x - rim_cx) - half), y - rim_y)
            if d < best_d:
                best, best_d = f, d
    return best, False


def sample(run, day, rows, by_id, rim, ev, label):
    x1, y1, x2, y2 = rim
    rim_w, rim_cx, rim_y, half = x2 - x1, (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 2
    a, crossed = anchor_frame(by_id, ev, rim_y, rim_cx, half)
    seq = []
    for f in range(a + WINDOW[0], a + WINDOW[1] + 1):
        r = by_id.get(f)
        if r and r["bbox"]:
            x, y = centre(r["bbox"])
            b = r["bbox"]
            d = ((b[2] - b[0]) + (b[3] - b[1])) / 2
            yolo = bool(r.get("yolo_executed"))
            seq.append([(x - rim_cx) / rim_w, (y - rim_y) / rim_w, d / rim_w if yolo else 0., 1., 1. if yolo else 0.])
        else:
            seq.append([0., 0., 0., 0., 0.])
    sizes = []
    for f in range(a + SIZE_WINDOW[0], a + SIZE_WINDOW[1] + 1):
        r = by_id.get(f)
        if r and r["bbox"] and r.get("yolo_executed"):
            b = r["bbox"]
            x, y = centre(b)
            if abs(y - rim_y) <= SIZE_NEAR_RIMW * rim_w:
                sizes.append((f, ((b[2] - b[0]) + (b[3] - b[1])) / 2 / rim_w))
    return dict(day=day, slot=run.parent.name, run=str(run), label=label, v1m0=ev["result"], reason=ev["reason"],
                start_frame=ev["start_frame"], frame_id=ev["frame_id"], anchor=a, crossed=crossed,
                rim=list(rim), rim_w=rim_w, seq=seq, sizes=sizes)


def collect(day):
    runs = runs_1208() if day == "1208" else runs_1214()
    out = []
    for run in runs:
        src = read_json(run / "source_run.json")
        lab = Path(src["source_run"]) if src else run
        rim = read_json(run / "run_config.json")["rim"]
        rows = load_frames(run)
        by_id = {r["frame_id"]: r for r in rows}
        judge = ShotJudge(rim, 30., margin_halfwidths=0.)
        for r in rows:
            judge.update(r["frame_id"], None if r["bbox"] is None else centre(r["bbox"]))
        ev, lb, _, _ = apply_excluded(judge.events, load_labels(lab), load_excluded(lab))
        pairs = match(ev, lb, TOLERANCE)
        paired = {i for i, _ in pairs}
        for i, k in pairs:
            out.append(sample(run, day, rows, by_id, rim, ev[i], lb[k]["result"]))
        for i, e in enumerate(ev):
            if i not in paired:   # シュートではない動きを v1m0 が数えたもの（正解なし）
                out.append(sample(run, day, rows, by_id, rim, e, "not_a_shot"))
    return out
