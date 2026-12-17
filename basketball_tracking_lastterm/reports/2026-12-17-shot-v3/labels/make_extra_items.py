"""フレームごとのラベルを追加で付ける候補（主に「外」）を選ぶ（2026-12-17）。

最初の 477 枚（53 本 × 9 枚）は、v1m0 がリングの枠の中を横切って成功とした場面だけで、「外」はリングの上か
ネットの手前に重なった場面がほとんどだった。組み込んだ判定ではリングの近くのいろいろな場面に分類器がかかるので、
それ以外の場面を足す。
対象: 12/14 の採点した 13 回で、v1m0 の判定のうち本人の正解と対応が付き、最初の 53 本に入っていないもの
（リングの外を横切った・リングの横に落ちた・リング近くから離れた・横に跳ねた）。
各判定の区間（接近し始めてから判定まで）で、追跡したボールの中心が切り出しの範囲
（リング中心から横 ±60px、縦 上 45px〜下 95px）に入っているフレームから、等間隔に最大 6 枚を選ぶ。
出力: extra_items.csv（group, slot, anchor_frame, frame, v1m0_reason, run）。シュートの正解は判断に影響しないよう書かない。
"""
import csv, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
LT = HERE.parents[2]
sys.path.insert(0, str(LT))
from gym.gym_common import read_json, run_dirs  # noqa: E402
from v2.shot_v2 import ShotJudge  # noqa: E402
from shot.evaluate_realtime_shots import apply_excluded, load_excluded, load_labels, match  # noqa: E402

OUT = HERE/"extra_items.csv"
if OUT.exists():
    sys.exit(f"{OUT} が既にあります。上書きしません")
PER_SHOT = 6
rows, groups = [], 0
for run in run_dirs(LT/"results/gym_20261214"):
    if not (run/"shot_labels.csv").is_file():
        continue
    rim = [float(v) for v in str(read_json(run/"run_config.json")["args"]["rim"]).split(",")]
    cx, ry = (rim[0]+rim[2])/2, (rim[1]+rim[3])/2
    fr = [json.loads(l) for l in (run/"frames.jsonl").open(encoding="utf-8")]
    j = ShotJudge(rim, 30., margin_halfwidths=0.)
    for r in fr:
        b = r["bbox"]; j.update(r["frame_id"], None if b is None else ((b[0]+b[2])/2, (b[1]+b[3])/2))
    ev, lb, _, _ = apply_excluded(j.events, load_labels(run), load_excluded(run))
    for i, k in match(ev, lb, 15):
        e = ev[i]
        if e["crossed_frame"] is not None and e["result"] == "made":
            continue   # 最初の 53 本
        near = []
        for f in range(e["start_frame"], e["frame_id"]+1):
            b = fr[f]["bbox"]
            if b and abs((b[0]+b[2])/2-cx) <= 60 and ry-45 <= (b[1]+b[3])/2 <= ry+95:
                near.append(f)
        if not near:
            continue
        pick = sorted({near[int(round(t))] for t in np.linspace(0, len(near)-1, min(PER_SHOT, len(near)))})
        groups += 1
        for f in pick:
            rows.append([groups, run.parent.name, e["frame_id"], f, e["reason"], str(run)])
with OUT.open("w", encoding="utf-8", newline="") as fh:
    w = csv.writer(fh); w.writerow(["group", "slot", "anchor_frame", "frame", "v1m0_reason", "run"]); w.writerows(rows)
print(f"{groups} 本、{len(rows)} 枚を選びました: {OUT}")
