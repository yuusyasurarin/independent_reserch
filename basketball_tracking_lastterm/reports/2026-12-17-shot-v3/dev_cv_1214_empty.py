"""【開発の確認、空のリングを足した版（PROTOCOL.md の追記）】12/14 の 13 回を 1 回ずつ抜いて分類器を学習し、抜いた回で v1m0・v2・v3・v3b を採点する（PROTOCOL.md 3 章）。

正解は shot_labels.csv に label_corrections.csv（O05 を成功に訂正）を当てたもの。種 0 だけ。
設定はこの結果を見て変えない。出力（このフォルダ、既にあれば止まる）: dev_cv_1214.json、dev_cv_1214_shots.csv
"""
import csv, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from netlib import (EMPTY_LABEL_FILES, G1214, HERE, NetProb, build_train, corrected_labels, frame_labels, frames_of, judge_all, load_excluded,
                    rim_of, run_dirs, score_run, summarize, train)

sys.stdout.reconfigure(encoding="utf-8")
OUT = HERE/"dev_cv_1214_empty.json"
if OUT.exists():
    sys.exit(f"{OUT} が既にあります。上書きしません")
items = frame_labels(EMPTY_LABEL_FILES)
runs = [r for r in run_dirs(G1214) if (r/"shot_labels.csv").is_file()]
print(f"ラベル {len(items)} 枚（中 {sum(y for *_, y in items)}）、回 {len(runs)}", flush=True)
rows, per_run, t0 = [], [], time.time()
PART = HERE/"dev_cv_1214_empty_partial.jsonl"   # 1 回ごとの途中結果（止まっても続きから再開する）
done = {}
if PART.exists():
    for line in PART.open(encoding="utf-8"):
        d = json.loads(line); done[d["slot"]] = d
for run in runs:
    slot = run.parent.name
    if slot in done:
        rows += [{n: tuple(v) for n, v in r.items()} for r in done[slot]["rows"]]; per_run += done[slot]["per_run"]
        print(f"{slot}: 途中結果を使う（済み）", flush=True)
        continue
    n_rows, n_per = len(rows), len(per_run)
    tr = [x for x in items if x[0] != slot]
    C, S, Y = build_train(tr)
    model = train(C, S, Y, seed=0)
    fr, rim = frames_of(run), rim_of(run)
    net = NetProb(model, run/"raw.mp4", fr, rim, "raw")
    evs = judge_all(fr, rim, net)
    labels, ranges = corrected_labels(run, slot), load_excluded(run)
    scored = {n: score_run(e, labels, ranges) for n, e in evs.items()}
    for k in range(len(scored["v1m0"][0])):
        row = {n: (scored[n][0][k][1], scored[n][0][k][2]) for n in scored}
        rows.append(row)
        per_run.append(dict(slot=slot, label_frame=scored["v1m0"][0][k][0], truth=row["v1m0"][0],
                            **{n: scored[n][0][k][2] for n in scored}, **{f"{n}_reason": scored[n][0][k][3] for n in scored},
                            train_frames=len(Y), heldout_labelled_frames=len(items)-len(tr)))
    with PART.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(slot=slot, rows=rows[n_rows:], per_run=per_run[n_per:]), ensure_ascii=False)+"\n")
    v3e = evs["v3"]
    print(f"{slot}: 学習 {len(Y)} 枚、正解 {len(scored['v1m0'][0])} 本、"
          f"v3 で失敗に変えた {sum(e['reason'] == 'no_ball_in_net' for e in v3e)}、{time.time()-t0:.0f} 秒", flush=True)
names = ["v1m0", "v2", "v3", "v3b"]
res = summarize(rows, names)
for n in names:
    print(n, res[n])
OUT.write_text(json.dumps(dict(protocol="PROTOCOL.md", note="development check on 12/14, with auto empty-rim frames added after seeing 12/08; seed 0",
                               labels_corrected="label_corrections.csv", results=res), ensure_ascii=False, indent=1), encoding="utf-8")
with open(HERE/"dev_cv_1214_empty_shots.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(per_run[0].keys())); w.writeheader(); w.writerows(per_run)
print("書き出しました:", OUT)
