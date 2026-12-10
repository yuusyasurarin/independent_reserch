"""【2】レコードトラッキング＋得点判定：追跡方式ごとに録画で得点判定を行い、判定の正しさと処理速度を比べる。

目で付けたシュートのラベル（basketball_tracking_midterm/data/shot_labels_visual.csv、
experiment10・11・12）がある録画を、30fpsのカメラと同じ速さで流します（録画なのでリアルタイムの実験ではありません）。
リングの位置もラベルの値を使います。
判定の評価は中間実験の scripts/evaluate_shots.py と同じ定義です。

  シュート検出の適合率  判定したシュートのうち、本当にシュートだった割合
  シュート検出の再現率  本当のシュートのうち、判定できた割合
  成功/失敗の正解率    検出できたシュートのうち、成功/失敗まで合っていた割合
  通しの正解率         本当のシュートのうち、検出でき、成功/失敗も合っていた割合

例:
  python shot/compare_shots.py --output results/shots_ac_20261205
  python shot/compare_shots.py --methods roi30 template --videos experiment11 experiment12 --output results/shots_b
  python shot/compare_shots.py --imgsz 704 --output results/shots_704      # 全方式に同じ引数を追加
  python shot/compare_shots.py --shot-margin 0 --output results/shots_margin0  # 得点判定の余裕を0（リングの枠ぴったり）に

シュートは3本の動画を合わせても数十本なので、1本の違いで数%変わります。差の解釈には注意してください。
"""
import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lastterm_common import DEFAULT_COMPARE, MODES, METHODS, MIDTERM, REPO, build_command, has_option, run
from tracking.compare_tracking import speed_row, strip_option

sys.path.insert(0, str(MIDTERM))

LABELS = MIDTERM/"data"/"shot_labels_visual.csv"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", choices=list(METHODS), default=DEFAULT_COMPARE)
    p.add_argument("--videos", nargs="+", default=None, help="ラベルのある動画名（既定は全部）")
    p.add_argument("--video-dir", type=Path, default=REPO/"編集済み元データ", help="<動画名>_編集.mp4 のあるフォルダ")
    p.add_argument("--labels", type=Path, default=LABELS)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--delay", type=float, default=3.)
    p.add_argument("--tolerance", type=int, default=15, help="ラベルと判定の区間をこのフレーム数だけ広げて照合")
    p.add_argument("--shot-margin", type=float, default=None,
                   help="得点判定の余裕（リングの枠の半幅の何倍まで外を通過とみなすか）。省略時は src/shot.py の 0.35、0 で枠ぴったり")
    a, common = p.parse_known_args(argv)
    for opt in ("--record", "--rim", "--select-rim", "--video", "--camera-index", "--method"):
        if has_option(common, opt):
            p.error(f"{opt} はこのスクリプトでは指定できません")
    if a.shot_margin is not None and a.shot_margin <= -1:
        p.error("--shot-margin は -1 より大きい値にしてください")
    shot_options = {} if a.shot_margin is None else dict(margin_halfwidths=a.shot_margin)
    from scripts.evaluate_shots import evaluate, load_labels
    from src.common import save_json
    labels = load_labels(a.labels)
    videos = a.videos or sorted(labels)
    missing = [v for v in videos if v not in labels or not (a.video_dir/f"{v}_編集.mp4").is_file()]
    if missing:
        p.error(f"ラベルか動画が見つかりません: {missing}")
    out = a.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    if (out/"shots_compare.json").exists():
        raise FileExistsError("同じ --output に結果があります。別のフォルダを指定してください")
    runs, rows = defaultdict(dict), []
    for method in a.methods:
        for video in videos:
            rim = ",".join(f"{v:g}" for v in labels[video][0]["rim"])
            extra = list(common)
            if method == "b":
                extra = strip_option(extra, "--imgsz")
            extra += ["--video", str((a.video_dir/f"{video}_編集.mp4").resolve()), "--no-display",
                      "--rim", rim, "--delay", str(a.delay)]
            if a.shot_margin is not None:
                extra += ["--shot-margin", str(a.shot_margin)]
            target = out/f"{method}_{video}"
            before = set(target.glob("realtime_*")) if target.exists() else set()
            code = run(build_command(method, extra, target))
            new = sorted(set(target.glob("realtime_*"))-before) if target.exists() else []
            if code or len(new) != 1:
                print("失敗:", method, video, flush=True); continue
            runs[method][video] = new[0]
        if len(runs[method]) != len(videos):
            rows.append(dict(method=method, status="failed: 一部の動画で実行に失敗")); continue
        summary, per_video = evaluate([(v, runs[method][v]/"frames.jsonl") for v in videos], a.labels, a.tolerance, **shot_options)
        speed = [speed_row(runs[method][v], a.delay) for v in videos]
        mean = lambda key: sum(s[key] for s in speed if s[key] is not None)/len(speed)
        rows.append(dict(method=method, name=METHODS[method].name, status="ok", **summary,
                         measured_fps=mean("measured_fps"), drop_rate=mean("drop_rate"),
                         result_latency_s_median=mean("result_latency_s_median"),
                         power=sorted({s["power_start"] for s in speed}),
                         runs={v: str(r) for v, r in runs[method].items()},
                         per_video={v: dict(events=d["events"], pairs=d["pairs"]) for v, d in per_video.items()}))
        save_json(out/"shots_compare.json", dict(mode="record", mode_name=MODES["record"], started=datetime.now().isoformat(), videos=videos, common_args=common, shot_options=shot_options, rows=rows))
    pct = lambda v: "−" if v is None else f"{v:.1%}"
    lines = ["| 方式 | 適合率 | 再現率 | 成功/失敗の正解率 | 通しの正解率 | 判定数/ラベル数 | 実効fps | 間引き率 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r["status"] != "ok":
            lines.append(f"| {r['method']} | {r['status']} |||||||"); continue
        lines.append(f"| {r['name']}（{r['method']}） | {pct(r['attempt_precision'])} | {pct(r['attempt_recall'])} | "
                     f"{pct(r['outcome_accuracy'])} | {pct(r['end_to_end_accuracy'])} | {r['judged_events']}/{r['labelled_attempts']} | "
                     f"{r['measured_fps']:.1f} | {r['drop_rate']:.1%} |")
    table = "\n".join(lines) + "\n"
    (out/"summary.md").write_text(f"# 得点判定の比較：レコードトラッキング（録画: {', '.join(videos)}）\n\n" + table, encoding="utf-8")
    save_json(out/"shots_compare.json", dict(mode="record", mode_name=MODES["record"], started=datetime.now().isoformat(), videos=videos, common_args=common, shot_options=shot_options, rows=rows))
    print(table); print("保存先:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
