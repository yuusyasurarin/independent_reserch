"""【得点判定の指標の検討（2026-12-17 夜）】v1m0 の判定ごとに、リングを通った前後のフレームの分類器の「中」の確率を集めて保存する。
指標・区間・閾値の選び方は PROTOCOL_metric.md。このスクリプトは確率を集めるだけで、指標は計算しない。

12/14（開発用）: 空のリングを足した版のラベルで、回単位の交差検証（13 回を 1 回ずつ抜いて学習し、抜いた回の確率を出す）。種 0・1・2。
12/08（確かめ用、ただし既に結果を見ている）: final_model_empty_s{0,1,2}.pt（explore_1208_empty.py で保存）をそのまま使う。
保存する区間: 各判定で [min(接近し始め, 横切り-15), 判定+15]（横切りがなければ判定のフレーム）。
出力（1 行 = 1 回 × 種、途中で止まっても続きから再開）: probs_1214.jsonl、probs_1208.jsonl
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from netlib import (EMPTY_LABEL_FILES, G1214, HERE, LT, NetProb, build_train, frame_labels, frames_of, judge_all, load_model, rim_of,
                    run_dirs, train)

sys.stdout.reconfigure(encoding="utf-8")
SEEDS = [0, 1, 2]
t0 = time.time()


def done_keys(path):
    return {(d["seed"], d["run"]) for d in map(json.loads, path.open(encoding="utf-8"))} if path.exists() else set()


def collect(net, fr, rim):
    evs = judge_all(fr, rim, None)["v1m0"]
    out = []
    for e in evs:
        a = e["crossed_frame"] if e["crossed_frame"] is not None else e["frame_id"]
        st = e["start_frame"] if e["start_frame"] is not None else e["frame_id"]
        lo, hi = max(0, min(st, a-15)), min(len(fr)-1, e["frame_id"]+15)
        out.append(dict(frame_id=e["frame_id"], start_frame=e["start_frame"], crossed_frame=e["crossed_frame"], result=e["result"],
                        reason=e["reason"], lo=lo, probs=[net(f) for f in range(lo, hi+1)]))
    return out


# ---- 12/14：回単位の交差検証 ----
P14 = HERE/"probs_1214.jsonl"
items = frame_labels(EMPTY_LABEL_FILES)
runs = [r for r in run_dirs(G1214) if (r/"shot_labels.csv").is_file()]
for seed in SEEDS:
    for run in runs:
        slot = run.parent.name
        if (seed, slot) in done_keys(P14):
            continue
        C, S, Y = build_train([x for x in items if x[0] != slot])
        model = train(C, S, Y, seed=seed)
        fr, rim = frames_of(run), rim_of(run)
        evs = collect(NetProb(model, run/"raw.mp4", fr, rim, "raw"), fr, rim)
        with P14.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(seed=seed, run=slot, train_frames=len(Y), events=evs))+"\n")
        print(f"12/14 種 {seed} {slot}: 判定 {len(evs)}、{time.time()-t0:.0f} 秒", flush=True)

# ---- 12/08：保存したモデル ----
P08 = HERE/"probs_1208.jsonl"
runs = sorted(p.parent for p in (LT/"results/realtime_shot").glob("*/realtime_*/shot_labels.csv"))
for seed in SEEDS:
    model = load_model(HERE/f"final_model_empty_s{seed}.pt")
    for run in runs:
        name = f"{run.parent.name}/{run.name}"
        if (seed, name) in done_keys(P08):
            continue
        fr, rim = frames_of(run), rim_of(run)
        evs = collect(NetProb(model, run/"delayed.mp4", fr, rim, "clean"), fr, rim)
        with P08.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(seed=seed, run=name, events=evs))+"\n")
        print(f"12/08 種 {seed} {name}: 判定 {len(evs)}、{time.time()-t0:.0f} 秒", flush=True)
print("終わり", f"{time.time()-t0:.0f} 秒")
