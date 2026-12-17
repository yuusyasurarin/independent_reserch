"""実験レポート用の数値（2026-12-17 夜）。全方式を、12/14 の A02_g_172139 の生映像（AC 電源で流し直した記録）の同じフレームで比べる。

方式（本人の一覧の番号）:
  ① b        全画面 YOLO を毎フレーム、補間なし（流し直しの記録）
  ② b_every3 3 フレームに 1 回だけ全画面 YOLO、間は枠を置いたまま（b の記録から作る。b は毎フレーム YOLO をかけているので、
             3 フレームに 1 回の結果だけ残し、次の 2 フレームはその枠を置く。YOLO をかけるフレームの位置 0・1・2 の 3 通り）
  ③ g        LK で YOLO を呼ぶ時を決める（最大 15 回/秒）＋ bridge 補間
  ④ template LK の代わりにテンプレート照合、nolk LK を抜いて等速の予測だけ（どちらも g と同じ YOLO の決まり＋ bridge）
  ⑤ roi30    ボールの周りだけ YOLO を毎フレーム（5 回に 1 回は全画面）＋ bridge
  ⑥ full30   全画面 YOLO を毎フレーム ＋ bridge
③④⑤⑥ は bridge の前（オンラインの位置）と後（表示した位置）の両方を採点する（../../reports/2026-12-16-bridge-sources の per_frame_*.csv。
12/15 の流し直しと 100% 一致することは、その資料で確かめ済み）。

正解: 本人が CVAT で付けた 800 フレーム（ボールが見える 235、無い 543）。指標と区間の計算は box_eval/evaluate_boxes.py と同じ関数を使う。
得点判定: 各方式の位置の列に v1m0 をかけ直し、A02 の本人の正解（14 本）で採点（参考、本数が少ない）。
出力（既にあれば止まる）: report_numbers_v2.json、report_numbers_v2.md
2026-12-17 夜 v2：② を実際に動かした流し直し（v2/realtime_v2.py --condition D、results/gym_20261214_replay_every3）を「②every3_run」として足した。
  b の記録から作った ②every3_p0〜p2 も、比べるために残す（run と p0 は YOLO をかけるフレームが同じ）。
"""
import csv, glob, json, random, statistics, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LT = HERE.parents[1]
sys.path.insert(0, str(LT/"reports/2026-12-14-gym/box_eval"))
sys.path.insert(0, str(LT/"reports/2026-12-17-shot-v3"))   # 資料のフォルダでは公開した netlib.py を使う（results/net_v3 のものと同じ部品）
import evaluate_boxes as EB  # noqa: E402
from netlib import corrected_labels, load_excluded, score_run  # noqa: E402
from v2.shot_v2 import ShotJudge  # noqa: E402  （netlib が path を通す）

sys.stdout.reconfigure(encoding="utf-8")
OUT = HERE/"report_numbers_v2.json"
if OUT.exists():
    sys.exit(f"{OUT} が既にあります")
R = LT/"results"
REP = R/"gym_20261214_replay/A02_g_172139"
RERUN = R/"gym_20261214_replay_rerun/A02_g_172139"
PF = LT/"reports/2026-12-16-bridge-sources/a02_replay_20261216"
RUN = next((R/"gym_20261214/A02_g_172139").glob("realtime_*"))
DIRS = {"b": REP/"b", "g": REP/"g", "template": REP/"template", "nolk": REP/"nolk", "roi30": REP/"roi30", "full30": REP/"full30",
        "template_roi30": RERUN/"template_roi30", "every3": R/"gym_20261214_replay_every3/A02_g_172139/every3"}

user = EB.read_labels(LT/"reports/2026-12-14-gym/box_eval/labels_user.csv")
vis = sorted(k for k, (s, _) in user.items() if s == "visible")
absn = sorted(k for k, (s, _) in user.items() if s == "absent")


def parse(s):
    return tuple(map(float, s.split())) if s else None


# ---- 位置の列（フレーム番号 -> 枠 or None）----
boxes = {}
b_rows = EB.read_run(DIRS["b"])[1]
boxes["①b"] = {r["frame_id"]: (tuple(r["bbox"]) if r["bbox"] else None) for r in b_rows}
for ph in (0, 1, 2):
    seq = {}
    for f in range(EB.N_FRAMES):
        k = f-((f-ph) % 3)
        seq[f] = boxes["①b"].get(k) if k >= 0 else None
    boxes[f"②every3_p{ph}"] = seq
d_rows = EB.read_run(DIRS["every3"])[1]
boxes["②every3_run"] = {r["frame_id"]: (tuple(r["bbox"]) if r["bbox"] else None) for r in d_rows}
D_SRC = {r["frame_id"]: r["source"] for r in d_rows}
for m in ("g", "template", "nolk", "roi30", "full30"):
    rows = list(csv.DictReader((PF/f"per_frame_{m}.csv").open(encoding="utf-8")))
    sep = " " if " " in next((r["final_bbox"] for r in rows if r["final_bbox"]), "") else ","
    def box(s, sep=sep):
        return tuple(map(float, s.replace(",", " ").split())) if s else None
    boxes[f"{m}_before"] = {int(r["frame_id"]): box(r["online_bbox"]) for r in rows}
    boxes[f"{m}_after"] = {int(r["frame_id"]): box(r["final_bbox"]) for r in rows}
    # 確かめ: 表示した位置が 12/15 の採点の記録と同じ
    rec = {r["frame_id"]: (tuple(r["bbox"]) if r["bbox"] else None) for r in EB.read_run(DIRS[m])[1]}
    bad = sum(1 for f in rec if (rec[f] is None) != (boxes[f"{m}_after"][f] is None) or
              (rec[f] and max(abs(a-b) for a, b in zip(rec[f], boxes[f"{m}_after"][f])) > 0.01))
    assert bad == 0, (m, bad)

# ---- 実際に動かした ② と、b から作った ② の一致（全フレーム）----
same_out = sum((boxes["②every3_run"][f] is None) == (boxes["②every3_p0"][f] is None) for f in range(EB.N_FRAMES))
both = [f for f in range(EB.N_FRAMES) if boxes["②every3_run"][f] and boxes["②every3_p0"][f]]
same_pos = sum(max(abs(a-b) for a, b in zip(boxes["②every3_run"][f], boxes["②every3_p0"][f])) < 1.0 for f in both)
run_vs_sim = dict(frames=EB.N_FRAMES, same_has_box=same_out, both_box=len(both), same_position_within_1px=same_pos)
print("run と p0:", run_vs_sim)

# ---- 採点 ----
rng = random.Random(EB.SEED)
res, per_hit = {}, {}
for name, seq in boxes.items():
    per = {k: EB.judge(seq[k], user[k][1]) for k in vis}
    fp = {k: int(seq[k] is not None) for k in absn}
    hit = [per[k]["hit"] for k in vis]; tsr = [per[k]["tsr"] for k in vis]; fpl = [fp[k] for k in absn]
    d = [per[k]["dist"] for k in vis if per[k]["dist"] is not None]
    res[name] = dict(center_hit=round(100*statistics.mean(hit), 1), center_hit_ci=[round(100*x, 1) for x in EB.boot_ci(hit, rng)],
                     tsr50=round(100*statistics.mean(tsr), 1), tsr50_ci=[round(100*x, 1) for x in EB.boot_ci(tsr, rng)],
                     output=round(100*statistics.mean(per[k]["out"] for k in vis), 1),
                     median_dist_px=round(statistics.median(d), 1) if d else None,
                     false_box=round(100*statistics.mean(fpl), 1))
    per_hit[name] = (hit, tsr)

# 12/15 の採点と同じか（①と、bridge の後）
ref = json.load((LT/"reports/2026-12-14-gym/box_eval/results_20261215/results.json").open(encoding="utf-8"))["methods"]
for a, b in (("①b", "b"), ("g_after", "g"), ("template_after", "template"), ("nolk_after", "nolk"), ("roi30_after", "roi30"), ("full30_after", "full30")):
    assert abs(res[a]["center_hit"]-100*ref[b]["center_hit"]) < 0.06 and abs(res[a]["tsr50"]-100*ref[b]["tsr50"]) < 0.06, a

# ---- 対の比較（McNemar、同じ 235 フレーム）----
pairs = [("②every3_run", "①b"), ("②every3_run", "②every3_p0"), ("②every3_p0", "①b"), ("②every3_p1", "①b"), ("②every3_p2", "①b"),
         ("g_after", "①b"), ("g_after", "g_before"), ("template_after", "template_before"), ("nolk_after", "nolk_before"),
         ("g_before", "template_before"), ("g_before", "nolk_before"), ("g_after", "template_after"), ("g_after", "nolk_after"),
         ("full30_after", "①b"), ("roi30_after", "full30_after")]
cmp = []
for a, b in pairs:
    for i, mname in enumerate(("center_hit", "tsr50")):
        n01, n10, p = EB.mcnemar_exact(per_hit[a][i], per_hit[b][i])
        cmp.append(dict(a=a, b=b, metric=mname, a_only=n01, b_only=n10, p=round(p, 4)))

# ---- ② の置いた枠と、そのフレームの本当の位置（YOLO）とのずれ ----
drift = {1: [], 2: []}
widths = []
for f in range(EB.N_FRAMES):
    for off in (1, 2):
        k = f-off
        if k < 0:
            continue
        a, c = boxes["①b"].get(k), boxes["①b"].get(f)
        if a and c:
            (ax, ay), (cx, cy) = EB.center(a), EB.center(c)
            w = c[2]-c[0]; widths.append(w)
            drift[off].append(((ax-cx)**2+(ay-cy)**2)**0.5/w*2)   # ボールの半径を 1 とした距離（>1 なら中心が円の外）
dr = {}
for off, v in drift.items():
    v.sort()
    dr[str(off)] = dict(n=len(v), median_radius=round(statistics.median(v), 2), p90_radius=round(v[int(0.9*len(v))], 2),
                        over_radius_pct=round(100*sum(x > 1 for x in v)/len(v), 1))
dr["ball_width_px_median"] = round(statistics.median(widths), 1)

# ---- 処理の速さ・電源（記録の session.json）----
speed = {}
for m, d in DIRS.items():
    s = json.loads(next(d.glob("realtime_*/session.json")).read_text(encoding="utf-8")); t = s["tracking"]
    speed[m] = dict(power=f'{s["power"]["start"]["source"]}/{s["power"]["end"]["source"]}', battery_pct=[s["power"]["start"]["battery_percent"], s["power"]["end"]["battery_percent"]],
                    yolo_per_s=round(t["yolo_calls"]/EB.N_FRAMES*EB.FPS, 1), proc_ms_mean=round(t["processing_ms"]["mean"], 1),
                    proc_ms_median=round(t["processing_ms"]["median"], 1), proc_ms_p95=round(t["processing_ms"]["p95"], 1),
                    drop_pct=round(100*t["drop_rate"], 2), roi_calls=s.get("roi_calls"))

# ---- 得点判定（参考、A02 の 14 本）----
rim = [653.0, 263.0, 699.0, 274.0]
labels, ex = corrected_labels(RUN, "A02_g_172139"), load_excluded(RUN)
shots = {}
for name, seq in boxes.items():
    j = ShotJudge(rim, 30., margin_halfwidths=0.)
    for f in range(EB.N_FRAMES):
        b = seq[f]
        j.update(f, None if b is None else EB.center(b))
    sc = score_run(j.events, labels, ex)[0]
    shots[name] = dict(correct=sum(t == p for _, t, p, _ in sc), labels=len(sc), attempts_detected=len(j.events))

out = dict(run_vs_sim_p0=run_vs_sim, note="12/14 A02_g_172139、AC 電源での流し直し。正解は本人の 800 フレーム（見える 235・無い 543）", accuracy=res, pairs=cmp,
           every3_drift=dr, speed=speed, shots_v1m0=shots)
OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
lines = ["| 位置の列 | 中心の一致率 % [95%区間] | TSR@0.5 % [95%区間] | 枠を出した % | 中心の距離 中央値 px | 無いフレームで枠 % | 得点判定 v1m0（14 本） |", "|---|---|---|---:|---:|---:|---:|"]
for n, r in res.items():
    lines.append(f"| {n} | {r['center_hit']} {r['center_hit_ci']} | {r['tsr50']} {r['tsr50_ci']} | {r['output']} | {r['median_dist_px']} | {r['false_box']} | {shots[n]['correct']}/{shots[n]['labels']} |")
lines += ["", "| 方式 | 電源（開始/終了） | 電池 % | YOLO 回/秒 | 処理 ms 平均 | 中央値 | 95% 点 | 間引き % |", "|---|---|---|---:|---:|---:|---:|---:|"]
for m, s in speed.items():
    lines.append(f"| {m} | {s['power']} | {s['battery_pct']} | {s['yolo_per_s']} | {s['proc_ms_mean']} | {s['proc_ms_median']} | {s['proc_ms_p95']} | {s['drop_pct']} |")
lines += ["", "| A | B | 指標 | A だけ当たり | B だけ当たり | p |", "|---|---|---|---:|---:|---:|"]
lines += [f"| {c['a']} | {c['b']} | {c['metric']} | {c['a_only']} | {c['b_only']} | {c['p']} |" for c in cmp]
lines += ["", "② の置いた枠のずれ（そのフレームの YOLO の位置との距離、ボールの半径 = 1）: " + json.dumps(dr, ensure_ascii=False)]
(HERE/"report_numbers_v2.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
print("\n".join(lines))
