"""v4/shot_v4.py が analyze_metric.py の選んだ候補（m5_5・max・0.5）と同じ判定を出すかを確かめる。
出力: v4_shots.csv（正解ごとの v1m0・v4 の判定と、区間の「中」の確率の最大）
分類器の確率は collect_probs.py で保存したもの（probs_1214.jsonl・probs_1208.jsonl）を使い、v4 を frames.jsonl にかけ直す。
"""
import csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from netlib import G1214, LT, HERE, apply_excluded, corrected_labels, frames_of, load_excluded, load_labels, match, rim_of, run_dirs, score_run
sys.path.insert(0, str(LT))
from v4.shot_v4 import ShotJudgeV4

sys.stdout.reconfigure(encoding="utf-8")
want = {(r["day"], r["seed"], r["run"], r["label_frame"]): r["chosen"] for r in csv.DictReader((HERE/"metric_shots.csv").open(encoding="utf-8-sig"))}
runs = {("14", r.parent.name): r for r in run_dirs(G1214) if (r/"shot_labels.csv").is_file()}
runs |= {("08", f"{p.parent.parent.name}/{p.parent.name}"): p.parent for p in (LT/"results/realtime_shot").glob("*/realtime_*/shot_labels.csv")}
same = diff = 0
rows = []
for day in ("14", "08"):
    for d in map(json.loads, (HERE/f"probs_12{day}.jsonl").open(encoding="utf-8")):
        prob = {}
        for e in d["events"]:
            for i, p in enumerate(e["probs"]):
                prob[e["lo"]+i] = p
        run = runs[(day, d["run"])]
        fr, rim = frames_of(run), rim_of(run)
        j = ShotJudgeV4(rim, 30., net_prob=lambda f: prob.get(f))
        for r in fr:
            b = r["bbox"]; j.update(r["frame_id"], None if b is None else ((b[0]+b[2])/2, (b[1]+b[3])/2))
        evs = j.flush(len(fr)-1)
        lb = corrected_labels(run, d["run"]) if day == "14" else load_labels(run)
        for f, t, p, _ in score_run(evs, lb, load_excluded(run))[0]:
            w = want[(day, str(d["seed"]), d["run"], str(f))]
            same += (p or "") == w; diff += (p or "") != w
        ev, lbx, _, _ = apply_excluded(evs, lb, load_excluded(run))
        pairs = dict((k, i) for i, k in match(ev, lbx, 15))
        for k, l in enumerate(lbx):
            e = ev[pairs[k]] if k in pairs else None
            rows.append(dict(day=day, seed=d["seed"], run=d["run"], label_frame=l["frame"], truth=l["result"],
                             v1m0=e["v1m0_result"] if e else "", v1m0_reason=e["v1m0_reason"] if e else "",
                             net_max=e["net_max"] if e else "", v4=e["result"] if e else ""))
print(f"同じ {same}、違う {diff}")
with open(HERE/"v4_shots.csv", "w", newline="", encoding="utf-8-sig") as f:   # 図のための、正解ごとの確率の最大
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
