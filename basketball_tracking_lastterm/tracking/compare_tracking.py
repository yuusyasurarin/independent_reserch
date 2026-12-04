"""【1】追跡方式を同じ条件で順番に動かし、FPS・遅延・TSRを1つの表にまとめる（得点判定なし）。

2つの種類（表とファイルにどちらかを必ず記録する）:
  レコードトラッキング（既定、--video）: 正解付きの録画（既定は experiment10）を30fpsのカメラと同じ速さで流す。
                        録画なのでリアルタイムの実験としては扱わない。どの方式にもまったく同じ映像が入るので、
                        精度（TSR@0.5・AUC・中心10px以内率）も比べられる。
  リアルタイムトラッキング（--camera-index）: 実際のカメラで各方式を --duration 秒ずつ動かす。映像は方式ごとに
                        違うので、比べられるのは速度と遅延だけ（--record-raw を付ければ後で正解を付けられる）。

測るもの（1回の実行ごと）:
  実効fps          実際に追跡処理をしたフレーム数/秒（入力30fpsのうち、間に合わず間引いた分を除く）
  間引き率          処理が追いつかず省いたフレームの割合（省いたフレームは前後から補間）
  処理時間          1フレームの処理時間（中央値・95%点）
  YOLO回数/秒       実際にYOLOを呼んだ回数
  結果の遅延        撮影（受信）から追跡結果ができるまでの時間（中央値・95%点・最大）。補間のために
                    待つ先読み時間（bridgeは0.4秒）を含む。表示はこれとは別に --delay 秒（既定3秒）固定
  TSR@0.5 ほか      レコードトラッキングで、正解のある録画のときだけ

例:
  python tracking/compare_tracking.py --output results/record_compare_ac_20261205        # レコード
  python tracking/compare_tracking.py --methods roi30 template g --repeats 2 --output results/record_compare_battery
  python tracking/compare_tracking.py --camera-index 0 --duration 60 --output results/realtime_compare_20261205  # リアルタイム
  python tracking/compare_tracking.py --imgsz 704 --output results/record_compare_704     # 全方式に同じ引数を追加

電源（AC/バッテリー）・残量・GPUクロックも1回ごとに記録します。ACとバッテリーの結果は混ぜずに比べてください。
1回ずつの結果には2〜3ポイントのぶれがあります（2026-11-26の再測定）。差が小さいときは --repeats を増やしてください。
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lastterm_common import DEFAULT_COMPARE, MODES, METHODS, MIDTERM, build_command, has_option, run

sys.path.insert(0, str(MIDTERM))


def stats(values):
    v = sorted(x for x in values if x is not None)
    if not v:
        return dict(n=0, median=None, p95=None, max=None)
    return dict(n=len(v), median=statistics.median(v), p95=v[min(len(v)-1, math.ceil(.95*len(v))-1)], max=v[-1])


def read_frames(run_dir):
    with (run_dir/"frames.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def speed_row(run_dir, delay):
    """session.json と frames.jsonl から、速度と遅延を取り出す。"""
    s = json.loads((run_dir/"session.json").read_text(encoding="utf-8"))
    t, fps = s["tracking"], json.loads((run_dir/"run_config.json").read_text(encoding="utf-8"))["source"]
    fps = fps.get("fps") or fps.get("requested", {}).get("fps")
    frames = read_frames(run_dir)
    latency = stats([delay-r["result_margin_s"] for r in frames if r["result_margin_s"] is not None])
    power = s.get("power") or {}
    gpu = lambda p: ((p or {}).get("gpu") or {}).get("clock_mhz")
    received = max(1, t["received"])
    return dict(
        power_start=(power.get("start") or {}).get("source"), power_end=(power.get("end") or {}).get("source"),
        battery_start=(power.get("start") or {}).get("battery_percent"), battery_end=(power.get("end") or {}).get("battery_percent"),
        gpu_clock_mhz_start=gpu(power.get("start")), gpu_clock_mhz_end=gpu(power.get("end")),
        captured=t["received"], drop_rate=t["dropped"]/received, measured_fps=t["processed"]*fps/received,
        processing_ms_median=t["processing_ms"]["median"], processing_ms_p95=t["processing_ms"]["p95"],
        yolo_calls=t["yolo_calls"], yolo_per_s=t["yolo_calls"]*fps/received,
        roi_calls=json.dumps(s.get("roi_calls")) if s.get("roi_calls") else "",
        result_latency_s_median=latency["median"], result_latency_s_p95=latency["p95"], result_latency_s_max=latency["max"],
        display_delay_s_median=s["display_delay_s"]["median"], missing_results=s["missing_results"])


def accuracy_row(run_dir, config):
    """正解付き動画の結果を採点する。TSRは中間実験と同じ evaluate_realtime_log を使い、AUC・中心10px以内率を足す。"""
    from scripts.evaluate_realtime_log import evaluate
    from src.common import center, iou, load_config, resolve
    from src.data import inspect_video, load_gt
    result = evaluate(run_dir, config)  # evaluation.json も保存される
    cfg = load_config(config or MIDTERM/"configs/experiment_f.json")
    info = inspect_video(resolve(cfg["video"]))
    gt = load_gt(resolve(cfg["ground_truth"]), info)
    boxes = {r["frame_id"]: r["bbox"] for r in read_frames(run_dir)}
    ious, errors = [], []
    for truth in gt:
        if truth["status"] != "visible":
            continue
        box = boxes.get(truth["frame_id"])
        ious.append(iou(truth["bbox"], box) if box else 0.)
        errors.append(math.dist(center(truth["bbox"]), center(box)) if box else math.inf)
    n = len(ious)
    thresholds = [k/100 for k in range(101)]
    t, b = result["tracking"], result["by_processing"]
    return dict(tsr_iou_05=t["tsr_iou_05"], tsr_iou_03=t["tsr_iou_03"],
                auc=sum(sum(v > th for v in ious)/n for th in thresholds)/len(thresholds),
                prec10=sum(e <= 10 for e in errors)/n, output_rate=t["output_rate_visible"],
                tsr_iou_05_processed=b["processed"]["tsr_iou_05"], tsr_iou_05_skipped=b["skipped"]["tsr_iou_05"],
                longest_failure_s=t["longest_failure_at_05_s"], visible_frames=n)


def strip_option(args, name, takes_value=True):
    out, skip = [], False
    for a in args:
        if skip:
            skip = False; continue
        if a == name:
            skip = takes_value; continue
        if a.startswith(name+"="):
            continue
        out.append(a)
    return out


def fmt(v, kind):
    if v is None or v == "":
        return "−"
    return {"pct": f"{v:.1%}", "f1": f"{v:.1f}", "f2": f"{v:.2f}", "f3": f"{v:.3f}", "int": f"{v:.0f}"}[kind]


COLUMNS = [("tsr_iou_05", "TSR@0.5", "pct"), ("auc", "AUC", "f3"), ("prec10", "中心10px以内", "pct"),
           ("measured_fps", "実効fps", "f1"), ("drop_rate", "間引き率", "pct"),
           ("processing_ms_median", "処理ms中央値", "f1"), ("yolo_per_s", "YOLO回/秒", "f1"),
           ("result_latency_s_median", "結果の遅延 中央値s", "f2"), ("result_latency_s_p95", "結果の遅延 95%s", "f2")]


def summarize(rows):
    by = {}
    for r in rows:
        if r.get("status") == "ok":
            by.setdefault(r["method"], []).append(r)
    out = []
    for key, group in by.items():
        s = dict(method=key, name=METHODS[key].name, runs=len(group),
                 power=",".join(sorted({str(r.get("power_start")) for r in group})))
        for col, _, _ in COLUMNS:
            vals = [r[col] for r in group if r.get(col) is not None]
            s[col] = statistics.fmean(vals) if vals else None
            if len(vals) > 1:
                s[col+"_range"] = [min(vals), max(vals)]
        out.append(s)
    return out


def markdown(summary, meta):
    head = "| 方式 | 回数 | 電源 | " + " | ".join(c[1] for c in COLUMNS) + " |"
    lines = [f"# 追跡方式の比較：{meta['mode_name']}（{meta['started_local']}）", "",
             f"入力: {meta['input']}　表示遅延: {meta['delay_s']}秒　追加引数: {' '.join(meta['common_args']) or 'なし'}", "",
             head, "|" + "---|"*(len(COLUMNS)+3)]
    for s in summary:
        lines.append(f"| {s['name']}（{s['method']}） | {s['runs']} | {s['power']} | "
                     + " | ".join(fmt(s[c], k) for c, _, k in COLUMNS) + " |")
    lines += ["", "複数回のときは平均。TSRなどは正解付き動画のときだけ。結果の遅延は撮影から追跡結果ができるまでで、"
              "表示はこれとは別に固定遅延で行う。値は1台のPC・1本の動画での開発用の測定で、独立したテストではない。"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", choices=list(METHODS), default=DEFAULT_COMPARE)
    p.add_argument("--output", type=Path, required=True, help="新しいフォルダ（既存の表は上書きしない）")
    p.add_argument("--repeats", type=int, default=1, help="各方式を何回ずつ測るか")
    p.add_argument("--video", type=Path, help="レコードトラッキングに使う録画（既定は --config の動画＝experiment10）")
    p.add_argument("--config", type=Path, help="正解の入った実験設定（既定 basketball_tracking_midterm/configs/experiment_f.json）")
    p.add_argument("--camera-index", type=int, help="指定するとリアルタイムトラッキング（カメラ）で測る（精度は出ない）")
    p.add_argument("--duration", type=float, default=0., help="1回あたりの秒数（リアルタイムでは必須、レコードでは省略で全編）")
    p.add_argument("--delay", type=float, default=3., help="表示遅延（秒）。全方式で同じ値を使う")
    p.add_argument("--min-battery", type=int, default=15, help="バッテリー駆動でこの残量（％）を下回ったら新しい実行を始めない")
    a, common = p.parse_known_args(argv)
    if a.repeats < 1 or a.duration < 0:
        p.error("--repeats は1以上、--duration は0以上")
    if a.camera_index is not None and not a.duration:
        p.error("カメラで測るときは --duration（秒）を指定してください")
    for opt in ("--record", "--rim", "--select-rim", "--method"):
        if has_option(common, opt):
            p.error(f"{opt} はこのスクリプトでは指定できません")

    from src.common import load_config, power_state, resolve, save_csv, save_json
    cfg_path = a.config.resolve() if a.config else None
    cfg = load_config(cfg_path or MIDTERM/"configs/experiment_f.json")
    gt_video = resolve(cfg["video"])
    if a.camera_index is not None:
        source = ["--camera-index", str(a.camera_index)]; label = f"カメラ {a.camera_index}"; scorable = False
    else:
        video = a.video.resolve() if a.video else gt_video
        source = ["--video", str(video), "--no-display"]; label = str(video)
        scorable = video == gt_video and not a.duration
    out = a.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    if (out/"compare.csv").exists():
        raise FileExistsError(f"{out/'compare.csv'} があります。別の --output を指定してください")
    mode = "realtime" if a.camera_index is not None else "record"
    meta = dict(mode=mode, mode_name=MODES[mode], started_local=datetime.now().strftime("%Y-%m-%d %H:%M"), started_utc=datetime.now(timezone.utc).isoformat(),
                input=label, scorable=scorable, delay_s=a.delay, methods=a.methods, repeats=a.repeats,
                common_args=common, config=str(cfg_path or "configs/experiment_f.json"),
                order="各回で方式の順番を1つずつずらす（電池残量・温度の影響を偏らせないため）")
    rows = []

    def save():
        keys = list(dict.fromkeys(k for r in rows for k in r))
        save_csv(out/"compare.csv", [{k: r.get(k, "") for k in keys} for r in rows])
        summary = summarize(rows)
        save_json(out/"compare.json", dict(meta=meta, rows=rows, summary=summary))
        (out/"summary.md").write_text(markdown(summary, meta), encoding="utf-8")

    for k in range(a.repeats):
        order = a.methods[k % len(a.methods):] + a.methods[:k % len(a.methods)]
        for method in order:
            tag = f"{method}_r{k+1}"
            power = power_state()
            if power["source"] == "battery" and power["battery_percent"] is not None and power["battery_percent"] < a.min_battery:
                rows.append(dict(mode=mode, method=method, repeat=k+1, status=f"skipped: battery {power['battery_percent']}%")); save()
                print("中止（電池残量）:", tag, flush=True); continue
            extra = list(common)
            if method == "b" and has_option(extra, "--imgsz"):
                extra = strip_option(extra, "--imgsz")  # 条件Bは検証用データで選んだ960に固定
            extra += source + ["--delay", str(a.delay)] + (["--duration", str(a.duration)] if a.duration else [])
            if cfg_path:
                extra += ["--config", str(cfg_path)]
            target = out/tag
            before = set(target.glob("realtime_*")) if target.exists() else set()
            code = run(build_command(method, extra, target))
            new = sorted(set(target.glob("realtime_*"))-before) if target.exists() else []
            if code or len(new) != 1 or not (new[0]/"session.json").is_file():
                rows.append(dict(mode=mode, method=method, repeat=k+1, status=f"failed: exit {code}")); save()
                print("失敗:", tag, flush=True); continue
            row = dict(mode=mode, method=method, repeat=k+1, status="ok", run=str(new[0]), **speed_row(new[0], a.delay))
            if scorable:
                row.update(accuracy_row(new[0], cfg_path))
            rows.append(row); save()
            print("完了:", tag, {c: row.get(c) for c in ("tsr_iou_05", "measured_fps", "drop_rate", "result_latency_s_median")}, flush=True)
    save()
    print((out/"summary.md").read_text(encoding="utf-8"))
    print("保存先:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
