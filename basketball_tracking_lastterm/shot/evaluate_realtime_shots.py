"""【2-評価】リアルタイムトラッキング＋得点判定の判定（shots.jsonl）を、label_shots.py で付けた正解と照らし合わせる。

  python shot/evaluate_realtime_shots.py results/realtime_shot              # 正解のある実行をすべて
  python shot/evaluate_realtime_shots.py results/realtime_shot/g/realtime_20261208T103347056765Z --tolerance 20

照合のしかた
  判定1本は「接近エリアに入ったフレーム（start_frame）〜判定したフレーム（frame_id）」の区間を持ちます。
  正解のフレームがこの区間を前後 --tolerance フレーム（既定15＝0.5秒）広げた中にあれば、同じシュートとみなします。
  1本の正解には1本の判定だけを対応させます（区間の中心に近いものから）。

採点から外す区間（label_shots.py の E キーで付けた shot_excluded.csv）
  試合中ではない練習のシュートなどを外すための区間です。照合の前に、
  区間の中にある正解と、区間に少しでも重なる判定（start_frame〜frame_id）を取り除きます。
  取り除いた数は shot_evaluation.json の excluded_* と、表の「除外」の列に出ます。

指標（中間実験の evaluate_shots.py と同じ定義）
  適合率          判定したシュートのうち、本当のシュートだった割合
  再現率          本当のシュートのうち、判定できた割合
  成功/失敗の正解率  対応がついたシュートのうち、成功/失敗も合っていた割合
  通しの正解率     本当のシュートのうち、判定でき、成功/失敗も合っていた割合
  成功の適合率・再現率、本数の誤差（判定の成功数−本当の成功数）

結果は各実行フォルダの shot_evaluation.json と、まとめの表（画面と --output）に出ます。
"""
import argparse
import csv
import json
from pathlib import Path
import sys


def load_events(run):
    path = run/"shots.jsonl"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_labels(run):
    with (run/"shot_labels.csv").open(encoding="utf-8") as f:
        return [dict(frame=int(r["frame"]), result=r["result"]) for r in csv.DictReader(f)]


def load_excluded(run):
    """label_shots.py の E キーで付けた、採点から外す区間 [(start_frame, end_frame)]。なければ空。"""
    path = run/"shot_excluded.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return [(int(r["start_frame"]), int(r["end_frame"])) for r in csv.DictReader(f)]


def apply_excluded(events, labels, ranges):
    """除外区間の中の正解と、区間に重なる判定を取り除く。(残った判定, 残った正解, 取り除いた判定, 取り除いた正解)"""
    def label_out(l):
        return any(s <= l["frame"] <= e for s, e in ranges)

    def event_out(ev):
        return any(ev["frame_id"] >= s and ev["start_frame"] <= e for s, e in ranges)

    return ([ev for ev in events if not event_out(ev)], [l for l in labels if not label_out(l)],
            [ev for ev in events if event_out(ev)], [l for l in labels if label_out(l)])


def match(events, labels, tolerance):
    """[(event index, label index)] の1対1の対応。"""
    candidates = []
    for i, e in enumerate(events):
        lo, hi = e["start_frame"]-tolerance, e["frame_id"]+tolerance
        mid = (e["start_frame"]+e["frame_id"])/2
        for k, l in enumerate(labels):
            if lo <= l["frame"] <= hi:
                candidates.append((abs(l["frame"]-mid), i, k))
    used_e, used_l, pairs = set(), set(), []
    for _, i, k in sorted(candidates):
        if i not in used_e and k not in used_l:
            used_e.add(i); used_l.add(k); pairs.append((i, k))
    return sorted(pairs)


def score(events, labels, pairs):
    ne, nl, nm = len(events), len(labels), len(pairs)
    correct = sum(events[i]["result"] == labels[k]["result"] for i, k in pairs)
    made_pred = sum(e["result"] == "made" for e in events)
    made_true = sum(l["result"] == "made" for l in labels)
    made_hit = sum(events[i]["result"] == "made" == labels[k]["result"] for i, k in pairs)
    p = nm/ne if ne else None
    r = nm/nl if nl else None
    return dict(labelled_attempts=nl, labelled_made=made_true, judged_events=ne, judged_made=made_pred, matched=nm,
                attempt_precision=p, attempt_recall=r, attempt_f1=2*p*r/(p+r) if p and r else 0.,
                outcome_accuracy=correct/nm if nm else None, end_to_end_accuracy=correct/nl if nl else None,
                made_precision=made_hit/made_pred if made_pred else None,
                made_recall=made_hit/made_true if made_true else None,
                made_count_error=made_pred-made_true, attempt_count_error=ne-nl)


def evaluate(run, tolerance):
    ranges = load_excluded(run)
    events, labels, dropped_events, dropped_labels = apply_excluded(load_events(run), load_labels(run), ranges)
    pairs = match(events, labels, tolerance)
    result = score(events, labels, pairs)
    matched_e = {i for i, _ in pairs}
    matched_l = {k for _, k in pairs}
    detail = dict(
        pairs=[dict(label_frame=labels[k]["frame"], label=labels[k]["result"], judged=events[i]["result"],
                    reason=events[i]["reason"], start_frame=events[i]["start_frame"], frame_id=events[i]["frame_id"])
               for i, k in pairs],
        false_events=[dict(start_frame=e["start_frame"], frame_id=e["frame_id"], judged=e["result"], reason=e["reason"])
                      for i, e in enumerate(events) if i not in matched_e],
        missed_labels=[labels[k] for k in range(len(labels)) if k not in matched_l],
        excluded_ranges=[dict(start_frame=s, end_frame=e) for s, e in sorted(ranges)],
        excluded_frames=sum(e-s+1 for s, e in ranges),
        excluded_labels=dropped_labels,
        excluded_events=[dict(start_frame=e["start_frame"], frame_id=e["frame_id"], judged=e["result"], reason=e["reason"])
                         for e in dropped_events])
    config = json.loads((run/"run_config.json").read_text(encoding="utf-8"))
    out = dict(run=str(run), method_args=config["args"], power_at_start=config.get("power_at_start"),
               tolerance_frames=tolerance, **result, **detail)
    (run/"shot_evaluation.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def method_name(run):
    return run.parent.name


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+", type=Path, help="実行フォルダ、またはそれを含むフォルダ")
    p.add_argument("--tolerance", type=int, default=15)
    p.add_argument("--output", type=Path, help="まとめを書き出す .json（同名の .md も作る）")
    a = p.parse_args()
    runs = []
    for path in a.paths:
        runs += [f.parent for f in sorted(path.resolve().rglob("shot_labels.csv"))]
    if not runs:
        sys.exit("shot_labels.csv のある実行フォルダが見つかりません。先に shot/label_shots.py で正解を付けてください")
    rows = [evaluate(run, a.tolerance) for run in runs]
    pct = lambda v: "−" if v is None else f"{v:.0%}"
    lines = ["| 方式 | 実行 | 正解の本数（成功） | 判定の本数（成功） | 適合率 | 再現率 | 成功/失敗の正解率 | 通しの正解率 | 除外（区間／正解／判定） |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        run = Path(r["run"])
        excl = (f"{len(r['excluded_ranges'])}区間 {r['excluded_frames']/30:.0f}秒／{len(r['excluded_labels'])}本／{len(r['excluded_events'])}本"
                if r["excluded_ranges"] else "−")
        lines.append(f"| {method_name(run)} | {run.name} | {r['labelled_attempts']}（{r['labelled_made']}） | "
                     f"{r['judged_events']}（{r['judged_made']}） | {pct(r['attempt_precision'])} | {pct(r['attempt_recall'])} | "
                     f"{pct(r['outcome_accuracy'])} | {pct(r['end_to_end_accuracy'])} | {excl} |")
    table = "\n".join(lines)
    print(table)
    if a.output:
        a.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        a.output.with_suffix(".md").write_text(
            f"# 得点判定の評価：リアルタイムトラッキング（照合の幅 ±{a.tolerance}フレーム）\n\n{table}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
