"""【探索：空のリングを足した版（PROTOCOL.md の追記）。12/08 の結果を見た後なのでテストではない】12/14 の全ラベルで学習した分類器（種 0・1・2）を固定し、12/08 で v3 を採点する（PROTOCOL.md 3 章）。
参考として experiment10〜12（正解は Claude が付けたもの、本人の確認前）も採点する。

12/08: results/realtime_shot の正解付き 10 回。画像は delayed.mp4 から描き込みを消したもの、判定は frames.jsonl にかけ直す。
       正解は本人の shot_labels.csv・shot_excluded.csv（訂正なし）。照合は前後 15 フレーム・1 対 1。
experiment: 生映像。位置は experiment10 が手で付けた正解、11・12 は 11/26 に流した追跡（model1）。正解は
       data/shot_labels_visual.csv の区間（start〜end）で、区間の前後 15 フレームと重なる最初の判定を対応させる。
出力（このフォルダ、既にあれば止まる）: final_model_s{0,1,2}.pt、test_1208.json、test_1208_shots.csv、test_exp.json
"""
import csv, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from netlib import (EMPTY_LABEL_FILES, HERE, LT, MID, NetProb, build_train, frame_labels, frames_of, judge_all, load_excluded, load_labels, rim_of,
                    score_run, summarize, train)

sys.stdout.reconfigure(encoding="utf-8")
OUT = HERE/"explore_1208_empty.json"
if OUT.exists() or any(HERE.glob("final_model_empty_s*.pt")):
    sys.exit("この版の結果かモデルが既にあります。上書きしません")
SEEDS = [0, 1, 2]
NAMES = ["v1m0", "v2", "v3", "v3b"]
t0 = time.time()

# ---- 12/14 の全ラベルで学習して固定 ----
items = frame_labels(EMPTY_LABEL_FILES)
C, S, Y = build_train(items)
models = {}
for seed in SEEDS:
    models[seed] = train(C, S, Y, seed)
    torch.save(models[seed].state_dict(), HERE/f"final_model_empty_s{seed}.pt")
print(f"学習して固定: {len(Y)} 枚（中 {int(Y.sum())}）× 種 {SEEDS}、{time.time()-t0:.0f} 秒", flush=True)

# ---- 12/08 ----
runs = sorted(p.parent for p in (LT/"results/realtime_shot").glob("*/realtime_*/shot_labels.csv"))
rows = {s: [] for s in SEEDS}; shots = []
for run in runs:
    fr, rim = frames_of(run), rim_of(run)
    labels, ranges = load_labels(run), load_excluded(run)
    for seed in SEEDS:
        net = NetProb(models[seed], run/"delayed.mp4", fr, rim, "clean")
        evs = judge_all(fr, rim, net)
        sc = {n: score_run(evs[n], labels, ranges)[0] for n in NAMES}
        for k in range(len(sc["v1m0"])):
            rows[seed].append({n: (sc[n][k][1], sc[n][k][2]) for n in NAMES})
            shots.append(dict(seed=seed, run=f"{run.parent.name}/{run.name}", label_frame=sc["v1m0"][k][0], truth=sc["v1m0"][k][1],
                              **{n: sc[n][k][2] for n in NAMES}, **{f"{n}_reason": sc[n][k][3] for n in NAMES}))
    print(f"{run.parent.name}/{run.name}: 正解 {len(sc['v1m0'])} 本、{time.time()-t0:.0f} 秒", flush=True)
res = {str(s): summarize(rows[s], NAMES) for s in SEEDS}
for s in SEEDS:
    print("種", s, {n: (res[str(s)][n]["correct"], res[str(s)][n]["labels"]) for n in NAMES})
OUT.write_text(json.dumps(dict(protocol="PROTOCOL.md (addendum: empty-rim frames added after seeing 12/08; exploratory)", trained_on=f"12/14 frame labels, {len(Y)} frames (in {int(Y.sum())})",
                               runs=[str(r) for r in runs], results=res), ensure_ascii=False, indent=1), encoding="utf-8")
with open(HERE/"explore_1208_empty_shots.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(shots[0].keys())); w.writeheader(); w.writerows(shots)

# ---- 参考: experiment10〜12 ----
def exp_frames(vid):
    if vid == "experiment10":
        fr = [dict(frame_id=i, bbox=None, source=None) for i in range(2512)]
        for r in csv.DictReader((MID/"data/experiment10_gt.csv").open(encoding="utf-8-sig")):
            if r["status"] == "visible":
                fr[int(r["frame_id"])]["bbox"] = [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
        return fr
    return frames_of(next((MID/f"results/shot_models_20261126/exp{vid[-2:]}_model1").glob("realtime_*")))


labels = list(csv.DictReader((MID/"data/shot_labels_visual.csv").open(encoding="utf-8")))
exp_rows = {s: [] for s in SEEDS}; exp_shots = []
for vid in ("experiment10", "experiment11", "experiment12"):
    L = [l for l in labels if l["video"] == vid]
    rim = [float(L[0][k]) for k in ("rim_x1", "rim_y1", "rim_x2", "rim_y2")]
    fr = exp_frames(vid)
    for seed in SEEDS:
        evs = judge_all(fr, rim, NetProb(models[seed], MID.parent/f"編集済み元データ/{vid}_編集.mp4", fr, rim, "raw"))
        for l in L:
            s_, e_ = int(l["start_frame"]), int(l["end_frame"])
            row = {}
            for n in NAMES:
                hit = [e for e in evs[n] if e["frame_id"] >= s_-15 and (e["start_frame"] or e["frame_id"]) <= e_+15]
                row[n] = (l["result"], hit[0]["result"] if hit else None)
            exp_rows[seed].append(row)
            exp_shots.append(dict(seed=seed, video=vid, start=s_, truth=l["result"], **{n: row[n][1] for n in NAMES}))
exp_res = {str(s): summarize(exp_rows[s], NAMES) for s in SEEDS}
for s in SEEDS:
    print("experiment 種", s, {n: (exp_res[str(s)][n]["correct"], exp_res[str(s)][n]["labels"]) for n in NAMES})
(HERE/"explore_exp_empty.json").write_text(json.dumps(dict(note="reference only: labels by Claude, not yet checked by the researcher",
                                                  results=exp_res, shots=exp_shots), ensure_ascii=False, indent=1), encoding="utf-8")
print("書き出しました。", f"{time.time()-t0:.0f} 秒")
