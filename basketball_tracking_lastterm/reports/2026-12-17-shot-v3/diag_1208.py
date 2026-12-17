"""【探索、テストの結果を見た後に追加】12/08 で v1m0 が成功とした判定について、区間の「中」のフレーム数と確率を種ごとに見る。
保存した final_model_s{0,1,2}.pt を使う（学習し直さない）。12/14 の開発の確認（同じ集計）と比べるため、12/14 は分けて出さない。
出力: diag_1208.csv（1 行 = 1 判定 × 種）、diag_1208.json（本当の成功・本当の失敗ごとの中のフレーム数の分布）
"""
import csv, json, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from netlib import HERE, LT, NetProb, frames_of, judge_all, load_excluded, load_labels, load_model, rim_of, score_run, apply_excluded, match
sys.stdout.reconfigure(encoding="utf-8")
rows = []
runs = sorted(p.parent for p in (LT/"results/realtime_shot").glob("*/realtime_*/shot_labels.csv"))
for seed in (0, 1, 2):
    model = load_model(HERE/f"final_model_s{seed}.pt")
    for run in runs:
        fr, rim = frames_of(run), rim_of(run)
        net = NetProb(model, run/"delayed.mp4", fr, rim, "clean")
        ev3 = judge_all(fr, rim, net)["v3"]
        ev, lb, _, _ = apply_excluded(ev3, load_labels(run), load_excluded(run))
        for i, k in match(ev, lb, 15):
            e = ev[i]
            if e["v1m0_result"] != "made":
                continue
            lo, hi = e["net_window"]
            ps = [net(f) for f in range(lo, hi+1)]
            rows.append(dict(seed=seed, run=f"{run.parent.name}/{run.name}", label_frame=lb[k]["frame"], truth=lb[k]["result"],
                             window=f"{lo}-{hi}", n_frames=len(ps), net_in_frames=e["net_in_frames"],
                             max_p=round(max(p for p in ps if p is not None), 3), mean_p=round(statistics.mean(p for p in ps if p is not None), 3),
                             v3=e["result"]))
summ = {}
for seed in (0, 1, 2):
    for t in ("made", "miss"):
        n = [r["net_in_frames"] for r in rows if r["seed"] == seed and r["truth"] == t]
        mp = [r["mean_p"] for r in rows if r["seed"] == seed and r["truth"] == t]
        summ[f"seed{seed}_{t}"] = dict(shots=len(n), in_frames_median=statistics.median(n), in_frames_min=min(n), in_frames_max=max(n),
                                       zero_or_one=sum(x < 2 for x in n), mean_p_median=round(statistics.median(mp), 3))
for k, v in summ.items():
    print(k, v)
with open(HERE/"diag_1208.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
(HERE/"diag_1208.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
