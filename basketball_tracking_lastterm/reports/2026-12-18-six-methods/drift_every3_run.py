"""② を実際に動かした記録（results/gym_20261214_replay_every3）で、置いた枠と、そのフレームの本当の位置（① b の YOLO の枠）のずれを数える。
ずれ = 中心どうしの距離 ÷ b の枠の幅の半分（ボールの半径 = 1。1 を超えると置いた枠の中心がボールの外）。
出力（既にあれば止まる）: results_20261218/every3_run_drift.json
"""
import json, math, statistics, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LT = HERE.parents[1]
sys.path.insert(0, str(LT/"reports/2026-12-14-gym/box_eval"))
import evaluate_boxes as EB  # noqa: E402

OUT = HERE/"results_20261218/every3_run_drift.json"
if OUT.exists():
    sys.exit(f"{OUT} が既にあります")
R = LT/"results"
B = {r["frame_id"]: r["bbox"] for r in EB.read_run(R/"gym_20261214_replay/A02_g_172139/b")[1]}
D = {r["frame_id"]: r for r in EB.read_run(R/"gym_20261214_replay_every3/A02_g_172139/every3")[1]}
res = {}
for off in (1, 2):
    v = sorted(math.dist(EB.center(D[f]["bbox"]), EB.center(B[f]))/((B[f][2]-B[f][0])/2)
               for f in range(EB.N_FRAMES) if D[f]["source"] == "hold" and f % 3 == off and B.get(f))
    res[f"after_{off}_frames"] = dict(n=len(v), median=round(statistics.median(v), 2), p90=round(v[int(0.9*len(v))], 2),
                                      center_outside_ball_pct=round(100*sum(x > 1 for x in v)/len(v), 1))
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(res)
