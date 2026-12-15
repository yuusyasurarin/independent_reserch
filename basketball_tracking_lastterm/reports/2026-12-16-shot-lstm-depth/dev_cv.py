"""【開発】12/08 の84本だけで、LSTM の設定を選ぶ（1回分ずつ抜いた交差検証）。12/14 のデータは使わない。

  python dev_cv.py --output dev_cv.json

使い方2つ
  lstm    ：LSTM だけで成功・失敗を決める
  veto    ：v1m0 が「成功」としたものだけを LSTM で見直し、成功の確率が0.5以下なら「失敗」にする
"""
import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np

from shotdata import collect
from lstm_model import run_size_medians, to_array, train_predict

GRID = dict(variant=["traj", "traj_size"], hidden=[16, 32], epochs=[100, 300])


def cv(samples, variant, hidden, epochs):
    med = run_size_medians(samples)
    shots = [s for s in samples if s["label"] != "not_a_shot"]
    runs = sorted({s["run"] for s in shots})
    out = {}
    for held in runs:
        tr = [s for s in shots if s["run"] != held]
        te = [s for s in samples if s["run"] == held]
        x = np.stack([to_array(s, variant, med) for s in tr]); y = np.array([s["label"] == "made" for s in tr], dtype=np.float32)
        p = train_predict(x, y, np.stack([to_array(s, variant, med) for s in te]), hidden=hidden, epochs=epochs)
        for s, pr in zip(te, p):
            out[(s["run"], s["start_frame"], s["frame_id"])] = float(pr)
    return out


def score(samples, probs):
    shots = [s for s in samples if s["label"] != "not_a_shot"]
    key = lambda s: (s["run"], s["start_frame"], s["frame_id"])
    lstm = ["made" if probs[key(s)] > .5 else "miss" for s in shots]
    veto = ["made" if s["v1m0"] == "made" and probs[key(s)] > .5 else "miss" for s in shots]
    lab = [s["label"] for s in shots]
    c = lambda pred: sum(a == b for a, b in zip(pred, lab))
    non = [s for s in samples if s["label"] == "not_a_shot"]
    return dict(n=len(shots), v1m0=c([s["v1m0"] for s in shots]), lstm=c(lstm), veto=c(veto),
                lstm_non_shots_called_made=sum(probs[key(s)] > .5 for s in non))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists():
        sys.exit(f"{a.output} が既にあります。上書きしません")
    samples = collect("1208")
    rows = []
    for variant, hidden, epochs in itertools.product(*GRID.values()):
        r = dict(variant=variant, hidden=hidden, epochs=epochs, **score(samples, cv(samples, variant, hidden, epochs)))
        print(r, flush=True)
        rows.append(r)
    a.output.write_text(json.dumps(dict(data="2026-12-08 (development, 84 shots), leave-one-run-out", grid=GRID, rows=rows),
                                   ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
