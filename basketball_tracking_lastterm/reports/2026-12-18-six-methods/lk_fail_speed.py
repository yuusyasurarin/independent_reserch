"""③ LK 適応検出法で、LK が崩れて YOLO を前倒しで呼ぶ割合を、ボールの動きの速さ・リングからの距離で分けて数える（2026-12-18、探索）。

対象：③ g（12/14 A02、AC 電源、12/16 の流し直し per_frame_g.csv）で、
  - 直前のフレームで追跡中（その時点の出どころが YOLO・YOLO_low・LK）、
  - 前の YOLO から 1〜2 フレーム（＝定期の番ではない。LK が成功すれば YOLO なし、崩れれば前倒しの YOLO）、
  - ① b（毎フレーム YOLO）にそのフレームと1つ前のフレームの枠がある
フレーム。ボールの動き = ① の枠の中心の1フレームの移動を、① の枠の半径（幅と高さの大きい方の半分）で割った値。
リングからの距離 = ① の枠の中心と、記録の設定のリング（653,263,699,274）の中心の距離。
区切り（0.5・1・2、40px・100px）は、この集計のときに決めたもの（前もって決めたものではない）。
出力（既にあれば止まる）: results_20261218/lk_fail_speed.json、lk_fail_speed.md
"""
import csv, json, math, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LT = HERE.parents[1]
sys.path.insert(0, str(LT/"reports/2026-12-14-gym/box_eval"))
import evaluate_boxes as EB  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
OUT_J, OUT_M = HERE/"results_20261218/lk_fail_speed.json", HERE/"results_20261218/lk_fail_speed.md"
if OUT_J.exists() or OUT_M.exists():
    sys.exit("出力が既にあります")
REP = LT/"results/gym_20261214_replay/A02_g_172139"
rc = json.loads(next((REP/"g").glob("realtime_*/run_config.json")).read_text(encoding="utf-8"))
RIM_BOX = [float(v) for v in rc["args"]["rim"].split(",")] if isinstance(rc["args"]["rim"], str) else [float(v) for v in rc["args"]["rim"]]
assert RIM_BOX == [653, 263, 699, 274], RIM_BOX

b = {r["frame_id"]: r["bbox"] for r in EB.read_run(REP/"b")[1]}
rows = list(csv.DictReader((LT/"reports/2026-12-16-bridge-sources/a02_replay_20261216/per_frame_g.csv").open(encoding="utf-8")))
src = [r["online_source"] for r in rows]
yolo = [r["yolo_executed"] == "1" for r in rows]


def C(x):
    return ((x[0]+x[2])/2, (x[1]+x[3])/2)


RIM = C(RIM_BOX)
last, data = None, []
for k in range(len(rows)):
    if last is not None and k-last in (1, 2) and src[k-1] in ("YOLO", "YOLO_low", "LK") and b.get(k) and b.get(k-1):
        rad = max(b[k][2]-b[k][0], b[k][3]-b[k][1])/2
        data.append(dict(frame=k, early=yolo[k], move_r=math.dist(C(b[k]), C(b[k-1]))/rad, rim_px=math.dist(C(b[k]), RIM)))
    if yolo[k]:
        last = k


def table(key, bins):
    out = []
    for lo, hi, lab in bins:
        s = [d for d in data if lo <= d[key] < hi]
        n, e = len(s), sum(d["early"] for d in s)
        out.append(dict(bin=lab, frames=n, early=e, pct=round(100*e/n, 1) if n else None))
    return out


res = dict(frames=len(data), early=sum(d["early"] for d in data),
           by_move=table("move_r", [(0, .5, "0.5 未満"), (.5, 1, "0.5〜1"), (1, 2, "1〜2"), (2, math.inf, "2 以上")]),
           by_rim=table("rim_px", [(0, 40, "40px 未満"), (40, 100, "40〜100px"), (100, math.inf, "100px 以上")]))
md = [f"対象フレーム {res['frames']}、うち前倒しの YOLO {res['early']}", "",
      "| ボールの1フレームの動き（ボールの半径 = 1） | 前倒しで YOLO を呼んだ割合 |", "|---|---:|"]
md += [f"| {t['bin']} | {t['pct']:.0f}%（{t['early']}/{t['frames']}） |" for t in res["by_move"]]
md += ["", "| リングからの距離 | 前倒しで YOLO を呼んだ割合 |", "|---|---:|"]
md += [f"| {t['bin']} | {t['pct']:.0f}%（{t['early']}/{t['frames']}） |" for t in res["by_rim"]]
OUT_J.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
OUT_M.write_text("\n".join(md)+"\n", encoding="utf-8")
print("\n".join(md))
