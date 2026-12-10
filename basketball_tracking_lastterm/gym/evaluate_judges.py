"""【12/14 撮影後】得点判定 v1・v1m0・v2 を、本人の正解で採点する（2026-12-10 追加）。読むだけ。

  python gym/evaluate_judges.py results/gym_20261214 --output reports/2026-12-14-gym/judges
  python gym/evaluate_judges.py results/gym_20261214_replay --output reports/2026-12-14-gym/judges_replay

- 判定は、各実行の frames.jsonl（画面に出したのと同じ、補間した後の位置）にかけ直して作る。
  当日記録した shots_<名前>.jsonl と一致するかも確かめる（一致しなければ表に出す）。
- 正解は実行フォルダの shot_labels.csv と shot_excluded.csv（label_shots_v2.py で付けたもの）。
  replay_raw.py で流し直した実行は、元の実行の正解を使う（source_run.json に元の場所がある）。
- 照合は evaluate_realtime_shots.py と同じ（判定の区間の前後15フレーム、1対1）。
- v2 の閾値は 12/10 に固定した値（v2/shot_v2.py の FROZEN）をそのまま使う。これが本番の評価。
  閾値を変えた結果（感度）は sensitivity に参考として出すが、評価の結論には使わない。

出力（--output、既にあれば止まる）: judges.json、judges.md
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym.gym_common import read_json, run_dirs  # noqa: E402
from v2.shot_v2 import FROZEN, ShotJudge, ShotJudgeV2  # noqa: E402
from shot.evaluate_realtime_shots import apply_excluded, load_excluded, load_labels, match, score  # noqa: E402

JUDGES = {
    "v1": lambda rim: ShotJudge(rim, 30.),
    "v1m0": lambda rim: ShotJudge(rim, 30., margin_halfwidths=0.),
    "v2": lambda rim: ShotJudgeV2(rim, 30.),
}
SENSITIVITY = [0.12, 0.14, 0.16, 0.18, 0.20, 0.25]


def replay(run, judge):
    for line in (run/"frames.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        b = r["bbox"]
        judge.update(r["frame_id"], None if b is None else ((b[0]+b[2])/2, (b[1]+b[3])/2))
    return judge.events


def label_dir(run):
    src = read_json(run/"source_run.json")
    return Path(src["source_run"]) if src else run


def logged(run, name):
    path = run/f"shots_{name}.jsonl"
    if not path.is_file():
        return None
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--tolerance", type=int, default=15)
    a = p.parse_args()
    if a.output and a.output.exists():
        sys.exit(f"{a.output} が既にあります。上書きしません")
    per_run, totals, sens = [], {}, {str(t): dict(labels=0, correct=0) for t in SENSITIVITY}
    for run in run_dirs(a.root):
        lab = label_dir(run)
        if not (lab/"shot_labels.csv").is_file():
            print("正解なし（とばす）:", run); continue
        cfg = read_json(run/"run_config.json")
        rim = cfg["rim"]
        labels, ranges = load_labels(lab), load_excluded(lab)
        row = dict(slot=run.parent.name, run=str(run), labels_from=str(lab), judges={})
        for name, make in JUDGES.items():
            events = replay(run, make(rim))
            log = logged(run, name)
            same = None if log is None else [(e["start_frame"], e["frame_id"], e["result"]) for e in events] == \
                [(e["start_frame"], e["frame_id"], e["result"]) for e in log]
            ev, lb, ev_out, lb_out = apply_excluded(events, labels, ranges)
            pairs = match(ev, lb, a.tolerance)
            s = score(ev, lb, pairs)
            s.update(correct=sum(ev[i]["result"] == lb[k]["result"] for i, k in pairs), same_as_logged=same,
                     excluded_labels=len(lb_out), excluded_events=len(ev_out))
            row["judges"][name] = s
            t = totals.setdefault(name, dict(labels=0, events=0, matched=0, correct=0, made_true=0, made_pred=0, made_hit=0))
            t["labels"] += len(lb); t["events"] += len(ev); t["matched"] += len(pairs); t["correct"] += s["correct"]
            t["made_true"] += s["labelled_made"]; t["made_pred"] += s["judged_made"]
            t["made_hit"] += sum(ev[i]["result"] == "made" == lb[k]["result"] for i, k in pairs)
        for th in SENSITIVITY:
            events = replay(run, ShotJudgeV2(rim, 30., max_descent_rimw_per_frame=th))
            ev, lb, _, _ = apply_excluded(events, labels, ranges)
            pairs = match(ev, lb, a.tolerance)
            sens[str(th)]["labels"] += len(lb)
            sens[str(th)]["correct"] += sum(ev[i]["result"] == lb[k]["result"] for i, k in pairs)
        per_run.append(row)
    if not per_run:
        sys.exit("正解の付いた実行がありません")
    lines = ["| 判定 | 本当のシュート | 判定数 | 対応 | 通しの正解率 | 成功の適合率 | 成功の再現率 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, t in totals.items():
        f = lambda x, y: "−" if not y else f"{x}/{y}（{x/y:.1%}）"
        lines.append(f"| {name} | {t['labels']} | {t['events']} | {t['matched']} | {f(t['correct'], t['labels'])} | "
                     f"{f(t['made_hit'], t['made_pred'])} | {f(t['made_hit'], t['made_true'])} |")
    md = "\n".join(lines)
    mismatch = [(r["slot"], n) for r in per_run for n, s in r["judges"].items() if s["same_as_logged"] is False]
    print(md)
    print("\nv2 の閾値の感度（参考。評価には固定値", FROZEN["max_descent_rimw_per_frame"], "を使う）:",
          {k: f"{v['correct']}/{v['labels']}" for k, v in sens.items()})
    if mismatch:
        print("※ 当日の記録と、かけ直した判定が一致しない回:", mismatch)
    if a.output:
        a.output.mkdir(parents=True)
        (a.output/"judges.json").write_text(json.dumps(dict(root=str(a.root), frozen_v2=FROZEN, totals=totals, sensitivity=sens,
                                                            mismatch_with_logged=mismatch, per_run=per_run), ensure_ascii=False, indent=1), encoding="utf-8")
        (a.output/"judges.md").write_text(f"# 得点判定 v1・v1m0・v2 の採点（{a.root.name}）\n\n{md}\n", encoding="utf-8")
        print("書き出しました:", a.output)


if __name__ == "__main__":
    main()
