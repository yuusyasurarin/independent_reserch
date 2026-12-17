"""得点判定のレポート用の数値（2026-12-18）。これまでの資料のシュートごとの判定を集め、同じシュートでそろえて数え直す。

判定:
  座標だけを使う: v1（余裕 0.35、12/08 当日）、v1m0（余裕 0）、v2（余裕 0＋ネットでの減速、閾値 0.16）、LSTM（lstm_veto：v1m0 の成功を LSTM で見直す）
  ResNet18 でネットの中を確かめる: v3（事前に決めた版）、v3 空のリングを足した版（探索）、v4（区間・指標・閾値を 12/14 で選んだ版）
データ:
  12/14（評価用、106 本）: 正解は本人。A03 4171（判定のフレーム 4201、O05）を成功に訂正（label_corrections.csv）したものを全判定に当てる
  12/08（v2・LSTM の開発用、ResNet のテスト・確かめ、84 本）: 正解は本人
入力（公開した資料の出力）:
  ../2026-12-17-shot-v3/results_20261217/{dev_cv_1214_shots, dev_cv_1214_empty_shots, test_1208_shots, explore_1208_empty_shots}.csv
  ../2026-12-17-shot-gate/results_20261217/metric_shots.csv、../2026-12-16-shot-lstm-depth/results_20261216/per_shot.csv
  v1 だけはシュートごとの表が無いので、各回の frames.jsonl（公開しない results/）にかけ直す（これまでの資料の 92/106・71/84 と一致することを確かめる）。
出力（既にあれば止まる）: results_20261218/shot_numbers.json、shot_numbers.md
"""
import csv, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LT = HERE.parents[1]
REP = LT/"reports"
sys.path.insert(0, str(REP/"2026-12-17-shot-v3"))
from netlib import (G1214, ShotJudge, corrected_labels, frames_of, load_excluded, load_labels, mcnemar, rim_of, run_dirs,  # noqa: E402
                    score_run, wilson)

sys.stdout.reconfigure(encoding="utf-8")
OUT = HERE/"results_20261218"
if (OUT/"shot_numbers.json").exists():
    sys.exit("出力が既にあります")
OUT.mkdir(exist_ok=True)


def rd(p):
    return list(csv.DictReader((REP/p).open(encoding="utf-8-sig")))


CORR = ("A03_g_la_173107", 4171)   # 正解のフレーム 4171（判定は 4201）。失敗 -> 成功（label_corrections.csv）
P = {}   # (day, judge) -> {(run, label_frame): (truth, pred)}

# ---- 12/14 ----
for r in rd("2026-12-17-shot-v3/results_20261217/dev_cv_1214_shots.csv"):
    k = (r["slot"], int(r["label_frame"]))
    for j in ("v1m0", "v2", "v3"):
        P.setdefault(("14", j), {})[k] = (r["truth"], r[j] or None)
for r in rd("2026-12-17-shot-v3/results_20261217/dev_cv_1214_empty_shots.csv"):
    P.setdefault(("14", "v3_empty"), {})[(r["slot"], int(r["label_frame"]))] = (r["truth"], r["v3"] or None)
for r in rd("2026-12-17-shot-gate/results_20261217/metric_shots.csv"):
    P.setdefault(({"14": "14", "08": "08"}[r["day"]], f"v4_s{r['seed']}"), {})[(r["run"], int(r["label_frame"]))] = (r["truth"], r["chosen"] or None)
assert P[("14", "v1m0")][CORR][0] == "made", "12/14 の表に訂正が当たっていません"

# LSTM（v1m0 が見つけたシュートごと。正解の列は訂正前なので、ここで訂正を当てる）
lstm = {"14": [], "08": []}
for r in rd("2026-12-16-shot-lstm-depth/results_20261216/per_shot.csv"):
    if r["label"] == "not_a_shot":
        continue
    day = r["day"][2:]
    truth = r["label"]
    if day == "14" and r["slot"] == CORR[0] and 4150 <= int(r["frame_id"]) <= 4230:
        assert truth == "miss"; truth = "made"
    loro = r["v1m0"] if r["v1m0"] != "made" else ("made" if float(r["p_lstm_loro"]) > 0.5 else "miss")
    lstm[day].append(dict(truth=truth, v1m0=r["v1m0"], lstm_veto=r["lstm_veto"] or None, lstm_veto_loro=loro))
assert len(lstm["14"]) == 106 and len(lstm["08"]) == 84

# v1 を frames.jsonl にかけ直す
for r in run_dirs(G1214):
    if not (r/"shot_labels.csv").is_file():
        continue
    slot = r.parent.name
    j = ShotJudge(rim_of(r), 30.)
    for f in frames_of(r):
        b = f["bbox"]; j.update(f["frame_id"], None if b is None else ((b[0]+b[2])/2, (b[1]+b[3])/2))
    for lf, t, p, _ in score_run(j.events, corrected_labels(r, slot), load_excluded(r))[0]:
        P.setdefault(("14", "v1"), {})[(slot, lf)] = (t, p)
# ---- 12/08 ----
for r in rd("2026-12-17-shot-v3/results_20261217/test_1208_shots.csv"):
    k = (r["run"], int(r["label_frame"]))
    if r["seed"] == "0":
        for j in ("v1m0", "v2"):
            P.setdefault(("08", j), {})[k] = (r["truth"], r[j] or None)
    P.setdefault(("08", f"v3_s{r['seed']}"), {})[k] = (r["truth"], r["v3"] or None)
for r in rd("2026-12-17-shot-v3/results_20261217/explore_1208_empty_shots.csv"):
    P.setdefault(("08", f"v3_empty_s{r['seed']}"), {})[(r["run"], int(r["label_frame"]))] = (r["truth"], r["v3"] or None)
for p in sorted((LT/"results/realtime_shot").glob("*/realtime_*/shot_labels.csv")):
    run = p.parent; name = f"{run.parent.name}/{run.name}"
    j = ShotJudge(rim_of(run), 30.)
    for f in frames_of(run):
        b = f["bbox"]; j.update(f["frame_id"], None if b is None else ((b[0]+b[2])/2, (b[1]+b[3])/2))
    for lf, t, p_, _ in score_run(j.events, load_labels(run), load_excluded(run))[0]:
        P.setdefault(("08", "v1"), {})[(name, lf)] = (t, p_)
# 同じシュートの集合か
for day, n in (("14", 106), ("08", 84)):
    keys = {k for (d, _), v in P.items() if d == day for k in v}
    assert len(keys) == n and all(set(v) == keys for (d, _), v in P.items() if d == day), day


def summary(pairs):
    pairs = list(pairs)
    ok = sum(t == p for t, p in pairs); n = len(pairs)
    fm = sum(t == "miss" and p == "made" for t, p in pairs); mf = sum(t == "made" and p != "made" for t, p in pairs)
    mp = sum(p == "made" for _, p in pairs); mt = sum(t == "made" for t, _ in pairs); mh = sum(t == p == "made" for t, p in pairs)
    return dict(correct=ok, n=n, rate=round(100*ok/n, 1), ci=[round(100*x, 1) for x in wilson(ok, n)], miss_as_made=fm, made_as_miss=mf,
                made_precision=f"{mh}/{mp}", made_recall=f"{mh}/{mt}")


res = {}
for (day, j), v in sorted(P.items()):
    res[f"{day}/{j}"] = summary(v.values())
# LSTM: lstm_veto = 12/08 の 84 本で学習して 12/14 で 1 回だけ採点（12/16 の主な評価）。
#       lstm_veto_loro = 両日の 22 回で 1 回ずつ抜いて学習した確率（p_lstm_loro）で v1m0 の成功を見直す（12/08 はこれしかない）
res["14/LSTM_veto"] = summary((r["truth"], r["lstm_veto"]) for r in lstm["14"])
for day in ("14", "08"):
    res[f"{day}/LSTMtable_v1m0"] = summary((r["truth"], r["v1m0"]) for r in lstm[day])
    res[f"{day}/LSTM_veto_loro"] = summary((r["truth"], r["lstm_veto_loro"]) for r in lstm[day])
# 確かめ: これまでの資料の値
assert res["14/v1m0"]["correct"] == 95 and res["14/v2"]["correct"] == 93 and res["14/v3"]["correct"] == 105
assert res["08/v1"]["correct"] == 71 and res["08/v1m0"]["correct"] == 75 and res["08/v2"]["correct"] == 81
assert res["14/LSTMtable_v1m0"]["correct"] == 95 and res["08/LSTMtable_v1m0"]["correct"] == 75
assert res["08/LSTM_veto_loro"]["correct"] == 78   # 12/16 の資料：両日で 175/190（12/08 78、12/14 97、訂正前）

# 対の比較（McNemar、同じシュート）
cmp = []
def add(day, a, b):
    ks = sorted(P[(day, a)])
    A = [P[(day, a)][k][0] == P[(day, a)][k][1] for k in ks]; B = [P[(day, b)][k][0] == P[(day, b)][k][1] for k in ks]
    cmp.append(dict(day=day, a=a, b=b, **mcnemar(A, B)))
for day in ("14", "08"):
    add(day, "v1m0", "v1"); add(day, "v2", "v1m0")
    for s in "012":
        add(day, f"v4_s{s}", "v1m0"); add(day, f"v4_s{s}", "v2")
add("14", "v3", "v1m0"); add("14", "v3", "v2")
for s in "012":
    add("08", f"v3_s{s}", "v1m0"); add("08", f"v3_s{s}", "v2")
for day, col in (("14", "lstm_veto"), ("14", "lstm_veto_loro"), ("08", "lstm_veto_loro")):
    A = [r["truth"] == r[col] for r in lstm[day]]; B = [r["truth"] == r["v1m0"] for r in lstm[day]]
    cmp.append(dict(day=day, a=f"LSTM_{col}", b="v1m0", **mcnemar(A, B)))

(OUT/"shot_numbers.json").write_text(json.dumps(dict(note=__doc__.split("\n")[0], correction="A03_g_la_173107 label frame 4171 (judged at 4201) miss->made (12/14)",
                                                    results=res, pairs=cmp), ensure_ascii=False, indent=1), encoding="utf-8")
L = ["| データ/判定 | 正解 | 割合 % [95%区間] | 失敗→成功 | 成功→失敗 | 成功の適合率 | 成功の再現率 |", "|---|---:|---|---:|---:|---:|---:|"]
L += [f"| {k} | {v['correct']}/{v['n']} | {v['rate']} {v['ci']} | {v['miss_as_made']} | {v['made_as_miss']} | {v['made_precision']} | {v['made_recall']} |" for k, v in res.items()]
L += ["", "| データ | A | B | A だけ正しい | B だけ正しい | p |", "|---|---|---|---:|---:|---:|"]
L += [f"| {c['day']} | {c['a']} | {c['b']} | {c['only_first']} | {c['only_second']} | {c['p']:.4g} |" for c in cmp]
(OUT/"shot_numbers.md").write_text("\n".join(L)+"\n", encoding="utf-8")
print("\n".join(L))
