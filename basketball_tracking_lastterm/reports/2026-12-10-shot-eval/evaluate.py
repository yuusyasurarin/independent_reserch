"""2026-12-08 のリアルタイム得点判定（results/realtime_shot/*/shots.jsonl）を、
Claude が映像を見て付けた正解（shot_labels_claude_visual.csv）と照合する。

結果フォルダは読むだけで、書き換えない。出力はこのフォルダの evaluation.json と matches.csv。

照合のしかた（basketball_tracking_midterm/scripts/evaluate_shots.py と同じ考え方）
- 判定 1 件（start_frame〜frame_id）と正解 1 本（start_frame〜end_frame）は、
  範囲が ±15 フレームの余裕込みで重なれば対応づける（1 対 1、重なりの大きい順）。
- 正解のうち label が made / miss のものだけを「本当のシュート」として数える。
- uncertain（入ったか・シュートか決められない）、occluded（人がカメラの前にいて見えない）、
  truncated（録画が途中で終わった）、camera_moved（カメラが動いた）の区間は採点から外す。
  そこに重なる判定は、正しいとも誤りとも数えない。
- none（パスなど。シュートではないと判断した区間）に重なる判定は、誤検出として数える。

使い方（basketball_tracking_lastterm フォルダで）:
    ..\\basketball_tracking_midterm\\.venv\\Scripts\\python.exe reports/2026-12-10-shot-eval/evaluate.py
"""
from __future__ import annotations

import csv
from collections import defaultdict
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results" / "realtime_shot"
LABELS = HERE / "shot_labels_claude_visual.csv"
TOL = 15
IGNORE = {"uncertain", "occluded", "truncated", "camera_moved"}


def overlaps(a0, a1, b0, b1, tol=TOL):
    return a1 >= b0 - tol and a0 <= b1 + tol


def load():
    runs = {}
    for r in csv.DictReader(LABELS.open(encoding="utf-8")):
        run = runs.setdefault(r["run_id"], dict(method=r["method"], run=r["run"], attempts=[], ignore=[]))
        if not r["start_frame"]:
            continue
        item = dict(start=int(r["start_frame"]), end=int(r["end_frame"]), label=r["label"], candidate=r["candidate"])
        if r["label"] in ("made", "miss"):
            run["attempts"].append(item)
        elif r["label"] in IGNORE:
            run["ignore"].append(item)
    for run in runs.values():
        path = RESULTS / run["run"] / "shots.jsonl"
        run["events"] = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    return runs


def evaluate_run(run, uncertain_as_miss=False):
    attempts = list(run["attempts"])
    ignore = list(run["ignore"])
    if uncertain_as_miss:
        attempts += [dict(i, label="miss") for i in ignore if i["label"] == "uncertain"]
        ignore = [i for i in ignore if i["label"] != "uncertain"]
    events = [dict(start=e["start_frame"], end=e["frame_id"], result=e["result"], reason=e["reason"]) for e in run["events"]]
    # 1 対 1 対応（重なりの大きい組から）
    pairs = []
    for i, e in enumerate(events):
        for k, a in enumerate(attempts):
            if overlaps(e["start"], e["end"], a["start"], a["end"]):
                pairs.append((min(e["end"], a["end"]) - max(e["start"], a["start"]), i, k))
    pairs.sort(reverse=True)
    used_e, used_a, matched = set(), set(), []
    for _, i, k in pairs:
        if i in used_e or k in used_a:
            continue
        used_e.add(i); used_a.add(k); matched.append((i, k))
    ignored = [i for i, e in enumerate(events) if i not in used_e
               and any(overlaps(e["start"], e["end"], g["start"], g["end"]) for g in ignore)]
    false_pos = [i for i in range(len(events)) if i not in used_e and i not in ignored]
    missed = [k for k in range(len(attempts)) if k not in used_a]
    correct = [(i, k) for i, k in matched if events[i]["result"] == attempts[k]["label"]]
    return dict(events=events, attempts=attempts, matched=matched, ignored=ignored, false_pos=false_pos,
                missed=missed, correct=correct)


def summarize(parts):
    n_att = sum(len(p["attempts"]) for p in parts)
    n_ev = sum(len(p["events"]) - len(p["ignored"]) for p in parts)
    n_match = sum(len(p["matched"]) for p in parts)
    n_correct = sum(len(p["correct"]) for p in parts)
    made_true = sum(sum(a["label"] == "made" for a in p["attempts"]) for p in parts)
    made_judged = sum(sum(p["events"][i]["result"] == "made" for i in range(len(p["events"])) if i not in p["ignored"]) for p in parts)
    made_hit = sum(sum(p["attempts"][k]["label"] == "made" for i, k in p["correct"]) for p in parts)
    r = lambda a, b: round(a / b, 4) if b else None
    return dict(labelled_attempts=n_att, labelled_made=made_true, judged_events_scored=n_ev,
                judged_events_ignored=sum(len(p["ignored"]) for p in parts), matched=n_match,
                false_positives=sum(len(p["false_pos"]) for p in parts), missed=n_att - n_match,
                detection_precision=r(n_match, n_ev), detection_recall=r(n_match, n_att),
                outcome_accuracy=r(n_correct, n_match), end_to_end_accuracy=r(n_correct, n_att),
                judged_made=made_judged, made_precision=r(made_hit, made_judged), made_recall=r(made_hit, made_true))


def main():
    runs = load()
    out = {}
    rows = []
    for variant, flag in (("main", False), ("uncertain_as_miss", True)):
        per_run = {rid: evaluate_run(run, flag) for rid, run in sorted(runs.items())}
        by_method = defaultdict(list)
        for rid, p in per_run.items():
            by_method[runs[rid]["method"]].append(p)
        out[variant] = dict(
            overall=summarize(list(per_run.values())),
            by_method={m: summarize(ps) for m, ps in by_method.items()},
            by_run={rid: dict(method=runs[rid]["method"], run=runs[rid]["run"], **summarize([p])) for rid, p in per_run.items()})
        if variant == "main":
            for rid, p in per_run.items():
                for i, k in p["matched"]:
                    e, a = p["events"][i], p["attempts"][k]
                    rows.append([rid, runs[rid]["method"], "matched", a["candidate"], a["start"], a["end"], a["label"],
                                 e["start"], e["end"], e["result"], e["reason"], e["result"] == a["label"]])
                for k in p["missed"]:
                    a = p["attempts"][k]
                    rows.append([rid, runs[rid]["method"], "missed", a["candidate"], a["start"], a["end"], a["label"], "", "", "", "", False])
                for i in p["false_pos"]:
                    e = p["events"][i]
                    rows.append([rid, runs[rid]["method"], "false_positive", "", "", "", "", e["start"], e["end"], e["result"], e["reason"], False])
                for i in p["ignored"]:
                    e = p["events"][i]
                    rows.append([rid, runs[rid]["method"], "ignored", "", "", "", "", e["start"], e["end"], e["result"], e["reason"], ""])
    out["settings"] = dict(tolerance_frames=TOL, ignored_labels=sorted(IGNORE), labels=LABELS.name,
                           labeler="Claude, by eye from delayed.mp4 rim-area crops; not checked by the experimenter")
    (HERE / "evaluation.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    with (HERE / "matches.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "method", "kind", "candidate", "label_start", "label_end", "label", "judged_start", "judged_end",
                    "judged", "reason", "correct"])
        w.writerows(rows)
    print(json.dumps(out["main"]["overall"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
