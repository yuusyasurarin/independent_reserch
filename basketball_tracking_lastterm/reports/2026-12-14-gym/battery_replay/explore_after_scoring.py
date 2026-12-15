"""採点の後に追加で調べたこと（探索的。PLAN.md で前もって決めた評価ではない。2026-12-15）。記録は読むだけ。

  python explore_after_scoring.py --out results_20261215/explore.md   （既にあれば止まる）

A02_g_172139 で、ボールが見えるフレーム（本人の正解 visible）のうち、処理が間に合わず間引かれたフレーム（processed=False）に
枠が出ていたか、その枠の中心が正解の円の中に入っていたか。
"""
import argparse
from collections import Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"box_eval"))
import evaluate_boxes as EB  # noqa: E402

ROOT = HERE.parents[2]/"results/gym_20261214_replay_battery/A02_g_172139"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} が既にあります。上書きしません")
    user = EB.read_labels(HERE.parent/"box_eval/labels_user.csv")
    vis = [k for k, (s, _) in user.items() if s == "visible"]
    L = ["# 採点の後に調べたこと（探索的）", "", "A02_g_172139、ボールが見える {} フレーム。".format(len(vis)), "",
         "| 方式 | 間引かれたフレーム | そのうち枠が出ていた | そのうち中心が当たった | 出力の種類（間引かれたフレーム） |", "|---|---:|---:|---:|---|"]
    for c in ["b", "g", "g_la", "roi30", "roi30_la"]:
        _, rows = EB.read_run(ROOT/c)
        ks = [k for k in vis if rows[k].get("processed") is False]
        res = [EB.judge(tuple(rows[k]["bbox"]) if rows[k]["bbox"] else None, user[k][1]) for k in ks]
        src = Counter(rows[k]["source"] for k in ks)
        L.append(f"| {c} | {len(ks)} | {sum(r['out'] for r in res)} | {sum(r['hit'] for r in res)} | "
                 + "、".join(f"{s} {n}" for s, n in src.items()) + " |")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
