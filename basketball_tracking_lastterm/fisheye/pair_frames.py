"""【3】2台版の録画から、受信時刻が最も近いフレーム同士を組にする（三角測量の前処理）。

  python fisheye/pair_frames.py results/fisheye/two_20261205_101500
  python fisheye/pair_frames.py results/fisheye/two_20261205_101500 --max-diff-ms 4 --offset-ms 1.2

出力（録画フォルダ内）
  pairs.csv          1組1行：a_file_frame, b_file_frame（各動画内のフレーム番号）, a_time_s, b_time_s, diff_ms
  pairs_summary.json 組にできた数、時刻差の分布、組にできなかった数

--offset-ms は「カメラBの時刻から引く値」です。マーカー（フラッシュなど）で2台の遅れの差がわかったときに使います。
受信時刻はPCに届いた時刻なので、カメラ内部の遅れの差は含みません。60fpsではフレームの間隔が16.7msなので、
2台の撮影タイミングは最大で約8ms（半フレーム）ずれます。速いボールでは、三角測量の前に時刻で位置を補間するのが確実です。
"""
import argparse
import bisect
import csv
import json
from pathlib import Path
import statistics


def load(path):
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["file_frame"]) >= 0:
                rows.append((float(r["host_time_s"]), int(r["file_frame"])))
    return rows


def pair(a_rows, b_rows, max_diff_s, offset_s=0.):
    """a の各フレームに最も近い b を探し、互いに最も近い（1対1）組だけを残す。"""
    b_times = [t-offset_s for t, _ in b_rows]

    def nearest(times, t):
        k = bisect.bisect_left(times, t)
        cands = [j for j in (k-1, k) if 0 <= j < len(times)]
        return min(cands, key=lambda j: abs(times[j]-t)) if cands else None

    a_times = [t for t, _ in a_rows]
    out = []
    for i, (ta, fa) in enumerate(a_rows):
        j = nearest(b_times, ta)
        if j is None or abs(b_times[j]-ta) > max_diff_s:
            continue
        if nearest(a_times, b_times[j]) != i:
            continue
        out.append(dict(a_file_frame=fa, b_file_frame=b_rows[j][1], a_time_s=ta, b_time_s=b_rows[j][0],
                        diff_ms=(b_times[j]-ta)*1000))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--max-diff-ms", type=float, help="これより時刻差が大きい組は捨てる（既定：半フレーム）")
    p.add_argument("--offset-ms", type=float, default=0.)
    a = p.parse_args()
    session = json.loads((a.folder/"session.json").read_text(encoding="utf-8"))
    labels = list(session["cameras"])
    if len(labels) != 2:
        raise SystemExit("2台版（record_two.py）の録画フォルダを指定してください")
    fps = session["requested"]["fps"]
    max_diff = (a.max_diff_ms if a.max_diff_ms is not None else 500/fps)/1000
    rows = [load(a.folder/session["cameras"][k]["timestamps"]) for k in labels]
    pairs = pair(rows[0], rows[1], max_diff, a.offset_ms/1000)
    with (a.folder/"pairs.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["a_file_frame", "b_file_frame", "a_time_s", "b_time_s", "diff_ms"])
        w.writeheader(); w.writerows(pairs)
    diffs = sorted(abs(x["diff_ms"]) for x in pairs)
    summary = dict(a=labels[0], b=labels[1], a_frames=len(rows[0]), b_frames=len(rows[1]), pairs=len(pairs),
                   unpaired_a=len(rows[0])-len(pairs), unpaired_b=len(rows[1])-len(pairs),
                   max_diff_ms=max_diff*1000, offset_ms=a.offset_ms,
                   abs_diff_ms=dict(median=statistics.median(diffs) if diffs else None,
                                    p95=diffs[int(.95*(len(diffs)-1))] if diffs else None, max=diffs[-1] if diffs else None))
    (a.folder/"pairs_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
