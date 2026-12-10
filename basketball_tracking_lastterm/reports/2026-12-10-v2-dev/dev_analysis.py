"""得点判定 v2 の閾値を、2026-12-08 のデータ（開発用）だけで決める。

当時の追跡結果（各実行フォルダの frames.jsonl、補間した後の位置）に、v1 と v2 の得点判定をかけ直し、
本人の正解（shot_labels.csv・shot_excluded.csv）で採点する。結果フォルダは読むだけ。

1. v1（余裕 0.35、当日の判定）、v1（余裕 0）、v2（余裕 0、減速の確認なし）を採点する。
2. v2 の「落ちる速さ」の閾値を 0.05〜0.60 で変えて、正しく判定できた本数を数える。
3. 1回分（run）を抜いて残りで閾値を決め、抜いた回で採点する（leave-one-run-out 交差検証）。
   同じデータで決めて同じデータで採点すると良く見えすぎるので、その偏りの目安にする。
4. 全10回で決めた閾値を、12/14 用に固定する値の候補として出す。

出力（このフォルダ。既にあれば止まる）: dev_results.json、dev_cases.csv
"""
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LASTTERM = HERE.parents[1]
sys.path.insert(0, str(LASTTERM))
from v2.shot_v2 import ShotJudgeV2, ShotJudge  # noqa: E402
from shot.evaluate_realtime_shots import load_labels, load_excluded, apply_excluded, match  # noqa: E402

RESULTS = LASTTERM / "results" / "realtime_shot"
THRESHOLDS = [round(0.05+0.01*i, 2) for i in range(56)]


def centres(run):
    for line in (run/"frames.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        b = r["bbox"]
        yield r["frame_id"], None if b is None else ((b[0]+b[2])/2, (b[1]+b[3])/2)


def judge_run(run, judge):
    for f, c in centres(run):
        judge.update(f, c)
    return judge.events


def scored(run, events):
    ev, labels, _, _ = apply_excluded(events, load_labels(run), load_excluded(run))
    pairs = match(ev, labels, 15)
    return ev, labels, pairs


def apply_limit(events, limit):
    out = []
    for e in events:
        e = dict(e)
        s = e.get("descent_rimw_per_frame")
        if limit is not None and e["result"] == "made" and e["reason"] == "through_rim" and s is not None and s > limit:
            e["result"], e["reason"] = "miss", "fell_without_net"
        out.append(e)
    return out


def count(per_run, limit, runs):
    tot = dict(labels=0, events=0, matched=0, correct=0, made_lost=0, false_made=0)
    for r in runs:
        ev = apply_limit(per_run[r]["v2"], limit)
        ev, labels, pairs = scored(per_run[r]["dir"], ev)
        tot["labels"] += len(labels); tot["events"] += len(ev); tot["matched"] += len(pairs)
        for i, k in pairs:
            tot["correct"] += ev[i]["result"] == labels[k]["result"]
            tot["made_lost"] += labels[k]["result"] == "made" and ev[i]["result"] == "miss"
            tot["false_made"] += labels[k]["result"] == "miss" and ev[i]["result"] == "made"
    return tot


def best_limit(per_run, runs):
    # 正しい本数が最大の閾値。同点なら大きい方（判定を変える本数が少ない、控えめな方）を選ぶ
    return max(THRESHOLDS, key=lambda t: (count(per_run, t, runs)["correct"], t))


def main():
    out_json, out_csv = HERE/"dev_results.json", HERE/"dev_cases.csv"
    if out_json.exists() or out_csv.exists():
        raise SystemExit("出力が既にあります。上書きしません（消してよいか確認してから実行してください）")
    per_run = {}
    for lab in sorted(RESULTS.glob("*/*/shot_labels.csv")):
        run = lab.parent
        rim = json.loads((run/"run_config.json").read_text(encoding="utf-8"))["rim"]
        key = f"{run.parent.name}/{run.name}"
        per_run[key] = dict(dir=run, method=run.parent.name,
                            v1=judge_run(run, ShotJudge(rim, 30.)),
                            v1_m0=judge_run(run, ShotJudge(rim, 30., margin_halfwidths=0.)),
                            v2=judge_run(run, ShotJudgeV2(rim, 30., max_descent_rimw_per_frame=None)))
    runs = sorted(per_run)
    base = {}
    for name in ("v1", "v1_m0"):
        t = dict(labels=0, events=0, matched=0, correct=0)
        for r in runs:
            ev, labels, pairs = scored(per_run[r]["dir"], per_run[r][name])
            t["labels"] += len(labels); t["events"] += len(ev); t["matched"] += len(pairs)
            t["correct"] += sum(ev[i]["result"] == labels[k]["result"] for i, k in pairs)
        base[name] = t
    base["v2_no_descent_check"] = count(per_run, None, runs)
    sweep = {str(t): count(per_run, t, runs) for t in THRESHOLDS}
    # leave-one-run-out
    loro, cv = [], dict(labels=0, correct=0, made_lost=0, false_made=0)
    for held in runs:
        rest = [r for r in runs if r != held]
        t = best_limit(per_run, rest)
        c = count(per_run, t, [held])
        loro.append(dict(held_out=held, chosen_limit=t, **c))
        for k in cv:
            cv[k] += c[k]
    chosen = best_limit(per_run, runs)
    # 1本ごとの表（v2、減速の確認なしの判定と、本人の正解の対応）
    rows = []
    for r in runs:
        ev, labels, pairs = scored(per_run[r]["dir"], per_run[r]["v2"])
        for i, k in pairs:
            e = ev[i]
            rows.append(dict(run=r, method=per_run[r]["method"], label_frame=labels[k]["frame"], label=labels[k]["result"],
                             v2_result_without_check=e["result"], reason=e["reason"],
                             descent_rimw_per_frame=None if e.get("descent_rimw_per_frame") is None else round(e["descent_rimw_per_frame"], 4)))
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    res = dict(data="2026-12-08 realtime_shot runs with the user's labels (development set)",
               baselines=base, sweep=sweep, loro=loro, loro_total=cv, chosen_limit_all_runs=chosen,
               chosen_result=sweep[str(chosen)])
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(dict(baselines=base, loro_total=cv, chosen=chosen, chosen_result=sweep[str(chosen)]), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
