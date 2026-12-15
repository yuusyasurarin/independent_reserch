"""採点の結果を見た後に追加した調べ（2026-12-15）。探索的な結果で、前もって決めた比較ではない。

  python explore_after_scoring.py --out results_20261215/explore.md   （既にあれば止まる）

1. 枠の大きさ：本人・Claude・方式 b の枠の幅をくらべる（正解を替えると TSR@0.5 だけ大きく変わった理由を見る）。
2. absent で誤って出た枠：方式 b が YOLO でボールを見つけたフレームから何フレーム離れているか、出力の種類、画面の端か。
"""
import argparse
import bisect
import collections
from pathlib import Path
import statistics
import sys

from evaluate_boxes import HERE, RUNS, read_labels, read_run


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    out = Path(p.parse_args().out)
    if out.exists():
        sys.exit(f"{out} が既にあります。上書きしません")
    user = read_labels(HERE/"labels_user.csv"); claude = read_labels(HERE/"labels.csv")
    runs = {m: read_run(d)[1] for m, d in RUNS.items()}
    L = ["# 採点の後に追加した調べ（探索的）", ""]

    vv = [k for k in user if user[k][0] == "visible" and claude.get(k, ("",))[0] == "visible"]
    w = lambda b: b[2] - b[0]
    L += ["## 1. 枠の幅（両方の正解が visible の %d フレーム）" % len(vv), "",
          f"- 幅の中央値：本人 {statistics.median(w(user[k][1]) for k in vv):.1f}px、Claude {statistics.median(w(claude[k][1]) for k in vv):.1f}px"
          f"（本人/Claude の比の中央値 {statistics.median(w(user[k][1])/w(claude[k][1]) for k in vv):.2f}）"]
    for m in ("b", "full30", "g"):
        ks = [k for k in vv if runs[m][k]["bbox"]]
        L.append(f"- {m} の枠：幅の中央値 {statistics.median(runs[m][k]['bbox'][2] - runs[m][k]['bbox'][0] for k in ks):.1f}px、"
                 f"{m}/本人 の比の中央値 {statistics.median((runs[m][k]['bbox'][2] - runs[m][k]['bbox'][0])/w(user[k][1]) for k in ks):.2f}（n={len(ks)}）")

    absn = [k for k in user if user[k][0] == "absent"]
    det = [k for k, r in enumerate(runs["b"]) if r["bbox"] is not None]
    L += ["", "## 2. absent（本人）で誤って出た枠", "",
          "「b の検出まで」＝方式 b（毎フレーム YOLO）が枠を出したフレームのうち、いちばん近いものまでのフレーム数（30フレーム＝1秒）。", "",
          "| 方式 | 誤った枠 | 出力の種類 | b の検出まで ≤6 | 7〜15 | 16〜30 | >30 | 画面の端（15px 以内） |", "|---|---:|---|---:|---:|---:|---:|---:|"]
    for m, rows in runs.items():
        fp = [k for k in absn if rows[k]["bbox"] is not None]
        near = collections.Counter()
        for k in fp:
            i = bisect.bisect_left(det, k)
            d = min(abs(k - det[j]) for j in (i - 1, i) if 0 <= j < len(det))
            near["a" if d <= 6 else "b" if d <= 15 else "c" if d <= 30 else "d"] += 1
        edge = sum(1 for k in fp if min(rows[k]["bbox"][0], rows[k]["bbox"][1], 1280 - rows[k]["bbox"][2], 720 - rows[k]["bbox"][3]) < 15)
        src = "、".join(f"{s} {n}" for s, n in collections.Counter(rows[k]["source"] for k in fp).most_common())
        L.append(f"| {m} | {len(fp)} | {src} | {near['a']} | {near['b']} | {near['c']} | {near['d']} | {edge} |")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"書きました: {out}")


if __name__ == "__main__":
    main()
