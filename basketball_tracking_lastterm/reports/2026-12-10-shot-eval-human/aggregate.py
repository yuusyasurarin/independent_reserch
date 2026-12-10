"""本人の正解による得点判定の評価（shot/evaluate_realtime_shots.py の出力）を、方式ごと・電源ごと・全体に合計する。

入力: results/ の evaluate_realtime_shots.py --output の出力（読むだけ）
出力: このフォルダの aggregate*.json

使い方（basketball_tracking_lastterm フォルダで）:
    ..\\basketball_tracking_midterm\\.venv\\Scripts\\python.exe reports/2026-12-10-shot-eval-human/aggregate.py
    ..\\basketball_tracking_midterm\\.venv\\Scripts\\python.exe reports/2026-12-10-shot-eval-human/aggregate.py --source realtime_shot_evaluation_20261208_v2.json --output aggregate_v2.json
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
METHODS = ["roi30", "g", "template", "b", "full30", "template_roi30"]


def total(rows):
    nl = sum(r["labelled_attempts"] for r in rows)
    ne = sum(r["judged_events"] for r in rows)
    nm = sum(r["matched"] for r in rows)
    correct = sum(sum(p["label"] == p["judged"] for p in r["pairs"]) for r in rows)
    made_true = sum(r["labelled_made"] for r in rows)
    made_judged = sum(r["judged_made"] for r in rows)
    made_hit = sum(sum(p["label"] == p["judged"] == "made" for p in r["pairs"]) for r in rows)
    rate = lambda a, b: round(a / b, 4) if b else None
    return dict(runs=len(rows), labelled_attempts=nl, labelled_made=made_true, judged_events=ne, judged_made=made_judged,
                matched=nm, correct=correct, false_positives=ne - nm, missed=nl - nm, wrong_outcome=nm - correct,
                attempt_precision=rate(nm, ne), attempt_recall=rate(nm, nl), outcome_accuracy=rate(correct, nm),
                end_to_end_accuracy=rate(correct, nl), made_precision=rate(made_hit, made_judged),
                made_recall=rate(made_hit, made_true),
                excluded_labels=sum(len(r["excluded_labels"]) for r in rows),
                excluded_events=sum(len(r["excluded_events"]) for r in rows))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="realtime_shot_evaluation_20261208.json", help="results/ の中のファイル名")
    p.add_argument("--output", default="aggregate.json", help="このフォルダに書き出すファイル名（既にあれば止まる）")
    a = p.parse_args()
    SOURCE = RESULTS / a.source
    target = HERE / a.output
    if target.exists():
        raise SystemExit(f"{target} はすでにあります。上書きしないため、別の --output を指定してください")
    rows = json.loads(SOURCE.read_text(encoding="utf-8"))
    by_method = defaultdict(list)
    by_power = defaultdict(list)
    for r in rows:
        by_method[Path(r["run"]).parent.name].append(r)
        by_power[(r.get("power_at_start") or {}).get("source", "unknown")].append(r)
    out = dict(source=str(SOURCE.name), overall=total(rows),
               by_method={m: total(by_method[m]) for m in METHODS if by_method[m]},
               by_power_at_start={k: total(v) for k, v in sorted(by_power.items())})
    target.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out["overall"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
