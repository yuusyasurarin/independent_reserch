"""開発に使っていない中間実験の録画（experiment11・12）で、v1 と v2 の得点判定を比べる（参考）。

正解は data/shot_labels_visual.csv（Claude が目視で付けた27本のうち experiment11・12 の22本、本人未確認）。
追跡結果は 2026-11-25/26 に保存済みの frames.jsonl（レコードトラッキング）。照合は中間実験の
scripts/evaluate_shots.py と同じ（区間の重なり、前後15フレーム）。読むだけで、何も書き換えない。
出力: このフォルダの midterm_check.json（既にあれば止まる）
"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LASTTERM = HERE.parents[1]
sys.path.insert(0, str(LASTTERM))
from v2.shot_v2 import ShotJudgeV2, ShotJudge, MIDTERM  # noqa: E402
from scripts.evaluate_shots import load_labels, match, score  # noqa: E402
from scripts.judge_shots import centres  # noqa: E402

RUNS = {
    "shot_dev_20261126 (condition G)": {"experiment11": "results/shot_dev_20261126/exp11", "experiment12": "results/shot_dev_20261126/exp12"},
    "shot_models_20261126 model1": {"experiment11": "results/shot_models_20261126/exp11_model1", "experiment12": "results/shot_models_20261126/exp12_model1"},
    "shot_models_20261126 model2": {"experiment11": "results/shot_models_20261126/exp11_model2", "experiment12": "results/shot_models_20261126/exp12_model2"},
}


def events(path, judge):
    for f, c in centres(path):
        judge.update(f, c)
    return [dict(start=e["start_frame"], end=e["frame_id"], result=e["result"], reason=e["reason"]) for e in judge.events]


def main():
    out = HERE/"midterm_check.json"
    if out.exists():
        raise SystemExit("midterm_check.json が既にあります。上書きしません")
    labels = load_labels(MIDTERM/"data"/"shot_labels_visual.csv")
    res = {}
    for name, videos in RUNS.items():
        res[name] = {}
        for judge_name, make in (("v1", lambda rim: ShotJudge(rim, 30.)),
                                 ("v1_margin0", lambda rim: ShotJudge(rim, 30., margin_halfwidths=0.)),
                                 ("v2", lambda rim: ShotJudgeV2(rim, 30.))):
            per_video = {}
            for video, folder in videos.items():
                run = sorted((MIDTERM/folder).glob("realtime_*"))
                assert len(run) == 1, folder
                lab = labels[video]
                ev = events(run[0]/"frames.jsonl", make(lab[0]["rim"]))
                per_video[video] = dict(events=ev, labels=lab, pairs=match(ev, lab, 15))
            s = score(per_video)
            res[name][judge_name] = {k: s[k] for k in ("labelled_attempts", "judged_events", "matched", "outcome_accuracy", "end_to_end_accuracy", "made_precision", "made_recall")}
            res[name][judge_name]["correct"] = round(s["end_to_end_accuracy"]*s["labelled_attempts"])
    out.write_text(json.dumps(dict(labels="data/shot_labels_visual.csv (Claude visual, not verified by the user)", results=res), ensure_ascii=False, indent=1), encoding="utf-8")
    for name, r in res.items():
        print(name, {k: f"{v['correct']}/{v['labelled_attempts']} made_recall={v['made_recall']}" for k, v in r.items()})


if __name__ == "__main__":
    main()
