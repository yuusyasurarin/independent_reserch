"""【得点判定の指標の検討】PROTOCOL_metric.md の通りに、12/14 の交差検証の確率で（区間・指標・閾値）を選び、12/08 で確かめる。
入力: probs_1214.jsonl、probs_1208.jsonl（collect_probs.py）。出力（既にあれば止まる）: metric_select.json、metric_grid_1214.csv、metric_shots.csv
"""
import csv, json, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from netlib import G1214, HERE, LT, corrected_labels, load_excluded, load_labels, mcnemar, run_dirs, score_run, wilson

sys.stdout.reconfigure(encoding="utf-8")
OUT = HERE/"metric_select.json"
if OUT.exists():
    sys.exit(f"{OUT} が既にあります。上書きしません")
SEEDS = [0, 1, 2]
MADE_REASONS = ("through_rim", "lost_below_rim", "stayed_at_rim")
WINDOWS = {"cur": None, "a0_5": (0, 5), "a0_10": (0, 10), "a0_15": (0, 15), "m5_5": (-5, 5), "m5_10": (-5, 10), "m5_15": (-5, 15)}
GRID = {"count": [float(x) for x in range(1, 9)], "sum": [x/4 for x in range(1, 25)],
        "top3": [round(x/20, 2) for x in range(1, 20)], "max": [round(x/20, 2) for x in range(1, 20)]}


def window(e, w):
    a = e["crossed_frame"] if e["crossed_frame"] is not None else e["frame_id"]
    if w == "cur":
        lo, hi = (e["start_frame"] if e["start_frame"] is not None else e["frame_id"]), e["frame_id"]+6
    else:
        lo, hi = a+WINDOWS[w][0], a+WINDOWS[w][1]
    last = e["lo"]+len(e["probs"])-1
    lo, hi = max(lo, e["lo"]), min(hi, last)
    ps = [p or 0.0 for p in e["probs"][lo-e["lo"]:hi-e["lo"]+1]]
    return ps, max(0, hi-e["frame_id"])


def metric(ps, m):
    if not ps:
        return 0.0
    if m == "count":
        return float(sum(p > 0.5 for p in ps))
    if m == "sum":
        return sum(ps)
    if m == "top3":
        return statistics.mean(sorted(ps, reverse=True)[:3])
    return max(ps)


def load(path):
    d = {}
    for r in map(json.loads, path.open(encoding="utf-8")):
        d[(r["seed"], r["run"])] = r["events"]
    return d


P14, P08 = load(HERE/"probs_1214.jsonl"), load(HERE/"probs_1208.jsonl")
runs14 = {r.parent.name: r for r in run_dirs(G1214) if (r/"shot_labels.csv").is_file()}
runs08 = {f"{p.parent.parent.name}/{p.parent.name}": p.parent for p in (LT/"results/realtime_shot").glob("*/realtime_*/shot_labels.csv")}
assert all((s, k) in P14 for s in SEEDS for k in runs14) and all((s, k) in P08 for s in SEEDS for k in runs08), "確率が揃っていません"
LAB = {("14", k): (corrected_labels(r, k), load_excluded(r)) for k, r in runs14.items()}
LAB |= {("08", k): (load_labels(r), load_excluded(r)) for k, r in runs08.items()}

# 各判定の指標の値と遅れを先に計算しておく
VAL = {}   # (day, seed, run) -> [ {(w,m): value} or None (v1m0 失敗), ... ]
DELAY = {}
for day, P in (("14", P14), ("08", P08)):
    for (seed, run), evs in P.items():
        vals = []
        for e in evs:
            if e["result"] == "made" and e["reason"] in MADE_REASONS:
                v = {}
                for w in WINDOWS:
                    ps, dl = window(e, w)
                    DELAY[w] = max(DELAY.get(w, 0), dl)
                    for m in GRID:
                        v[(w, m)] = metric(ps, m)
                vals.append(v)
            else:
                vals.append(None)
        VAL[(day, seed, run)] = vals


def judged(day, seed, run, cand):
    """cand = (w, m, thr) または None（v1m0 のまま）。判定の列を返す。"""
    out = []
    for e, v in zip((P14 if day == "14" else P08)[(seed, run)], VAL[(day, seed, run)]):
        res = e["result"]
        if cand is not None and v is not None and v[cand[:2]] < cand[2]:
            res = "miss"
        out.append(dict(frame_id=e["frame_id"], start_frame=e["start_frame"], result=res, reason=e["reason"]))
    return out


def score(day, seed, runs, cand):
    """[(truth, pred)] を正解ごとに返す。"""
    rows = []
    for run in runs:
        lb, ex = LAB[(day, run)]
        rows += [(t, p) for _, t, p, _ in score_run(judged(day, seed, run, cand), lb, ex)[0]]
    return rows


def correct(rows):
    return sum(t == p for t, p in rows)


def select(runs):
    """PROTOCOL_metric.md 4 章の 1〜3。runs（12/14 の回）だけで選ぶ。"""
    cache = {}
    best = []
    for wi, w in enumerate(WINDOWS):
        for mi, m in enumerate(GRID):
            means = []
            for thr in GRID[m]:
                cs = [correct(score("14", s, runs, (w, m, thr))) for s in SEEDS]
                cache[(w, m, thr)] = cs
                means.append(statistics.mean(cs))
            top = max(means)
            idx = [i for i, x in enumerate(means) if x == top]
            # 最大の範囲（連続していない場合は最も長い連続部分）の真ん中
            runs_, cur = [], [idx[0]]
            for i in idx[1:]:
                if i == cur[-1]+1:
                    cur.append(i)
                else:
                    runs_.append(cur); cur = [i]
            runs_.append(cur)
            seg = max(runs_, key=len)
            thr = GRID[m][seg[(len(seg)-1)//2]]
            cs = cache[(w, m, thr)]
            best.append(dict(window=w, metric=m, threshold=thr, mean_correct=round(statistics.mean(cs), 3), per_seed=cs,
                             min_seed=min(cs), max_delay=DELAY[w], plateau=len(seg), order=(mi, wi)))
    best.sort(key=lambda b: (-b["mean_correct"], -b["min_seed"], b["max_delay"], -b["plateau"], b["order"]))
    return best, cache


def summary(rows_by_seed, base_by_seed):
    out = {}
    for s in SEEDS:
        rows = rows_by_seed[s]
        mp = sum(p == "made" for _, p in rows); mt = sum(t == "made" for t, _ in rows); mh = sum(t == p == "made" for t, p in rows)
        d = dict(correct=correct(rows), labels=len(rows), ci=wilson(correct(rows), len(rows)), made_precision=f"{mh}/{mp}", made_recall=f"{mh}/{mt}")
        for name, base in base_by_seed[s].items():
            d[f"vs_{name}"] = mcnemar([t == p for t, p in rows], [t == p for t, p in base])
        out[str(s)] = d
    return out


R14, R08 = sorted(runs14), sorted(runs08)
best, cache = select(R14)
chosen = best[0]
cand = (chosen["window"], chosen["metric"], chosen["threshold"])
print("選んだ候補:", chosen)

# 比べる相手：v1m0、今の v3（cur・count・2）、v2（12/14 の dev_cv の行から）
def v2_rows(day):
    path = HERE/("dev_cv_1214_empty_shots.csv" if day == "14" else "explore_1208_empty_shots.csv")
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    if day == "08":
        rows = [r for r in rows if r["seed"] == "0"]
    key = "slot" if day == "14" else "run"
    return {(r[key], int(r["label_frame"])): (r["truth"], r["v2"] or None) for r in rows}


def rows_keyed(day, seed, runs, cand):
    out = {}
    for run in runs:
        lb, ex = LAB[(day, run)]
        for f, t, p, _ in score_run(judged(day, seed, run, cand), lb, ex)[0]:
            out[(run, f)] = (t, p)
    return out


result = {"protocol": "PROTOCOL_metric.md", "chosen": chosen, "top10_1214": best[:10]}
shots = []
for day, runs in (("14", R14), ("08", R08)):
    v2 = v2_rows(day)
    by, base = {}, {}
    for s in SEEDS:
        new = rows_keyed(day, s, runs, cand)
        v1 = rows_keyed(day, s, runs, None)
        v3 = rows_keyed(day, s, runs, ("cur", "count", 2.0))
        keys = sorted(new)
        assert set(keys) == set(v2), "v2 の行と正解が合いません"
        by[s] = [new[k] for k in keys]
        base[s] = {"v1m0": [v1[k] for k in keys], "v3_cur": [v3[k] for k in keys], "v2": [v2[k] for k in keys]}
        for k in keys:
            shots.append(dict(day=day, seed=s, run=k[0], label_frame=k[1], truth=new[k][0], v1m0=v1[k][1], v2=v2[k][1], v3_cur=v3[k][1], chosen=new[k][1]))
    result[f"day{day}"] = dict(chosen=summary(by, base),
                               v1m0={str(s): correct(base[s]["v1m0"]) for s in SEEDS},
                               v3_cur={str(s): correct(base[s]["v3_cur"]) for s in SEEDS},
                               v2=correct(base[0]["v2"]))
    print(day, json.dumps(result[f"day{day}"], ensure_ascii=False))

# 選び方の回単位の交差検証（12/14）
nested = {str(s): 0 for s in SEEDS}; picks = []
for hold in R14:
    b, _ = select([r for r in R14 if r != hold])
    c = (b[0]["window"], b[0]["metric"], b[0]["threshold"])
    picks.append(dict(heldout=hold, window=c[0], metric=c[1], threshold=c[2]))
    for s in SEEDS:
        nested[str(s)] += correct(score("14", s, [hold], c))
result["nested_1214"] = dict(correct=nested, labels=len(score("14", 0, R14, None)), picks=picks)
print("選び方の交差検証:", nested)

# 参考：12/08 で一番良かった候補（12/08 に合わせたもの）
b08 = []
for (w, m, thr) in cache:
    cs = [correct(score("08", s, R08, (w, m, thr))) for s in SEEDS]
    b08.append(dict(window=w, metric=m, threshold=thr, mean_correct=round(statistics.mean(cs), 3), per_seed=cs))
b08.sort(key=lambda b: -b["mean_correct"])
result["reference_best_on_1208"] = b08[:10]
result["max_delay_frames"] = DELAY

with open(HERE/"metric_grid_1214.csv", "w", newline="", encoding="utf-8-sig") as f:
    w_ = csv.writer(f); w_.writerow(["window", "metric", "threshold", "seed0", "seed1", "seed2", "mean"])
    for (w, m, thr), cs in cache.items():
        w_.writerow([w, m, thr, *cs, round(statistics.mean(cs), 3)])
with open(HERE/"metric_shots.csv", "w", newline="", encoding="utf-8-sig") as f:
    w_ = csv.DictWriter(f, fieldnames=list(shots[0].keys())); w_.writeheader(); w_.writerows(shots)
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
print("書き出しました:", OUT)
