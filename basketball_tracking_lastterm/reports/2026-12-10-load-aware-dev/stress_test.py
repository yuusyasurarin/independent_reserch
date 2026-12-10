"""負荷適応（--load-aware）の効果を、処理が追いつかない状況で確かめる（レコードトラッキング）。

体育館のバッテリー駆動では GPU が遅くなり、YOLO が 30fps に追いつかない。家の AC 電源ではその状況に
ならないので、YOLO を CPU で動かして（--device cpu）、本当に処理が追いつかない状況を作る。
バッテリー駆動そのものではないので、数値はバッテリー駆動の予測には使わない（傾向だけを見る）。

正解の枠がある experiment10（約84秒）を 30fps のカメラと同じ速さで流し、同じ方式で
「これまで（遅れたらフレームを捨てる）」と「負荷適応（遅れたら YOLO だけ省く）」を交互に動かす。
採点は compare_tracking.py と同じ（TSR@0.5、AUC、中心10px以内）。

  python reports/2026-12-10-load-aware-dev/stress_test.py --output results/dev_load_aware_cpu_20261210
出力: --output のフォルダ（既にあれば止まる）に各実行と results.json・summary.md
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
LASTTERM = HERE.parents[1]
sys.path.insert(0, str(LASTTERM))
from lastterm_common import MIDTERM, METHODS, python_executable, REPO  # noqa: E402
from tracking.compare_tracking import accuracy_row, speed_row  # noqa: E402

RUNNER = LASTTERM / "v2" / "realtime_v2.py"
VIDEO = REPO / "編集済み元データ" / "experiment10_編集.mp4"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--methods", nargs="+", default=["roi30", "g"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="全実行に足す引数")
    a = p.parse_args()
    out = a.output.resolve()
    if out.exists():
        raise SystemExit(f"{out} が既にあります。上書きしません")
    out.mkdir(parents=True)
    rows = []
    for method in a.methods:
        for la in (False, True):
            name = f"{method}_{'load_aware' if la else 'plain'}"
            cmd = [python_executable(), str(RUNNER), *METHODS[method].args, "--video", str(VIDEO), "--no-display",
                   "--device", a.device, "--record", str(out/name), *(["--load-aware"] if la else []), *a.extra]
            print("実行:", subprocess.list2cmdline(cmd), flush=True)
            code = subprocess.call(cmd, cwd=MIDTERM)
            runs = sorted((out/name).glob("realtime_*"))
            if code or len(runs) != 1:
                rows.append(dict(name=name, status=f"failed (code {code})")); continue
            run = runs[0]
            row = dict(name=name, method=method, load_aware=la, status="ok", run=str(run))
            row.update(speed_row(run, 3.))
            row.update(accuracy_row(run, None))
            s = json.loads((run/"session.json").read_text(encoding="utf-8"))
            row["yolo_skipped_load"] = s["tracking"].get("yolo_skipped_load")
            rows.append(row)
            (out/"results.json").write_text(json.dumps(dict(device=a.device, video=str(VIDEO), rows=rows), ensure_ascii=False, indent=1), encoding="utf-8")
    pct = lambda v: "−" if v is None else f"{v:.1%}"
    lines = ["| 実行 | TSR@0.5 | AUC | 中心10px以内 | 間引き率 | YOLO回/秒 | YOLOを省いたフレーム | 処理ms中央値 | 結果の遅延 中央値s |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r["status"] != "ok":
            lines.append(f"| {r['name']} | {r['status']} ||||||||"); continue
        lines.append(f"| {r['name']} | {pct(r['tsr_iou_05'])} | {r['auc']:.3f} | {pct(r['prec10'])} | {pct(r['drop_rate'])} | "
                     f"{r['yolo_per_s']:.1f} | {r['yolo_skipped_load'] or 0} | {r['processing_ms_median']:.1f} | {r['result_latency_s_median']:.2f} |")
    (out/"summary.md").write_text(f"# 負荷適応の確認（レコードトラッキング、experiment10、YOLOは {a.device}）\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
