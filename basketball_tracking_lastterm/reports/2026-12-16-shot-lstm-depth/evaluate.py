"""【評価】PROTOCOL.md のとおりに、12/14 の106本で新しい方法を採点する（設定は 12/08 で固定したもの）。

  python evaluate.py --output results_20261216

出力（既にあれば止まる）：results.json、results.md、per_shot.csv
"""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics as st
import sys

import numpy as np

from shotdata import collect
from lstm_model import run_size_medians, to_array, train_predict

FIXED = dict(variant="traj", hidden=32, epochs=300, seeds=(0, 1, 2, 3, 4), threshold=.5, size_t=.15)


def key(s):
    return (s["run"], s["start_frame"], s["frame_id"])


def mcnemar(a_ok, b_ok):
    """正確な McNemar 検定（両側）。a だけ正しい本数、b だけ正しい本数、p。"""
    b = sum(x and not y for x, y in zip(a_ok, b_ok))
    c = sum(y and not x for x, y in zip(a_ok, b_ok))
    n = b + c
    if n == 0:
        return b, c, 1.0
    p = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n * 2
    return b, c, min(1.0, p)


def size_dev(s, med):
    if not s["sizes"] or s["run"] not in med:
        return None
    return math.log(st.median([v for _, v in s["sizes"]]) / med[s["run"]])


def predict(train, test, variant, seeds):
    medtr, medte = run_size_medians(train), run_size_medians(test)
    shots = [s for s in train if s["label"] != "not_a_shot"]
    x = np.stack([to_array(s, variant, medtr) for s in shots])
    y = np.array([s["label"] == "made" for s in shots], dtype=np.float32)
    p = train_predict(x, y, np.stack([to_array(s, variant, medte) for s in test]),
                      hidden=FIXED["hidden"], epochs=FIXED["epochs"], seeds=seeds)
    return {key(s): float(v) for s, v in zip(test, p)}


def decisions(samples, probs, med):
    out = {}
    for s in samples:
        p = probs.get(key(s))
        d = size_dev(s, med)
        out[key(s)] = dict(
            v1m0=s["v1m0"],
            size_veto="miss" if s["v1m0"] == "made" and d is not None and abs(d) > FIXED["size_t"] else s["v1m0"],
            lstm=None if p is None else ("made" if p > FIXED["threshold"] else "miss"),
            lstm_veto=None if p is None else ("made" if s["v1m0"] == "made" and p > FIXED["threshold"] else "miss"))
    return out


def table(samples, dec, methods):
    shots = [s for s in samples if s["label"] != "not_a_shot"]
    non = [s for s in samples if s["label"] == "not_a_shot"]
    rows = {}
    base_ok = [dec[key(s)]["v1m0"] == s["label"] for s in shots]
    for m in methods:
        ok = [dec[key(s)][m] == s["label"] for s in shots]
        pred_made = sum(dec[key(s)][m] == "made" for s in shots)
        hit = sum(dec[key(s)][m] == "made" == s["label"] for s in shots)
        true_made = sum(s["label"] == "made" for s in shots)
        b, c, p = mcnemar(ok, base_ok)
        rows[m] = dict(n=len(shots), correct=sum(ok), made_pred=pred_made, made_hit=hit, made_true=true_made,
                       false_made=sum(dec[key(s)][m] == "made" and s["label"] == "miss" for s in shots),
                       false_miss=sum(dec[key(s)][m] == "miss" and s["label"] == "made" for s in shots),
                       non_shots=len(non), non_shots_called_made=sum(dec[key(s)][m] == "made" for s in non),
                       only_this_correct=b, only_v1m0_correct=c, mcnemar_p=p)
    return rows


def md_table(title, rows):
    f = lambda x, y: "−" if not y else f"{x}/{y}（{x/y:.1%}）"
    lines = [f"### {title}", "", "| 方法 | 通しの正解率 | 失敗→成功 | 成功→失敗 | 成功の適合率 | 成功の再現率 | シュートでない動きを成功 | この方法だけ正しい | v1m0 だけ正しい | p |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m, r in rows.items():
        lines.append(f"| {m} | {f(r['correct'], r['n'])} | {r['false_made']} | {r['false_miss']} | {f(r['made_hit'], r['made_pred'])} | "
                     f"{f(r['made_hit'], r['made_true'])} | {r['non_shots_called_made']}/{r['non_shots']} | {r['only_this_correct']} | "
                     f"{r['only_v1m0_correct']} | {r['mcnemar_p']:.3f} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists():
        sys.exit(f"{a.output} が既にあります。上書きしません")
    dev, ev = collect("1208"), collect("1214")
    med_ev = run_size_medians(ev)
    res, md = dict(fixed={k: list(v) if isinstance(v, tuple) else v for k, v in FIXED.items()}), ["# 12/14 での採点（PROTOCOL.md のとおり）\n"]

    # 主な比較：12/08 の84本で学習し、12/14 を予測
    probs = predict(dev, ev, FIXED["variant"], FIXED["seeds"])
    dec = decisions(ev, probs, med_ev)
    main_rows = table(ev, dec, ["v1m0", "lstm_veto", "lstm", "size_veto"])
    res["main"] = main_rows
    md.append(md_table("主な比較：12/08 で学習・決定、12/14 の106本で採点", main_rows))

    # 補助 A：大きさを加えた LSTM
    probs_a = predict(dev, ev, "traj_size", FIXED["seeds"])
    rows_a = table(ev, decisions(ev, probs_a, med_ev), ["lstm_veto", "lstm"])
    res["A_traj_size"] = rows_a
    md.append(md_table("補助 A：大きさを加えた LSTM（traj_size）", rows_a))

    # 補助 C：乱数の種 5〜9
    probs_c = predict(dev, ev, FIXED["variant"], (5, 6, 7, 8, 9))
    rows_c = table(ev, decisions(ev, probs_c, med_ev), ["lstm_veto", "lstm"])
    res["C_seeds_5_9"] = rows_c
    md.append(md_table("補助 C：乱数の種 5〜9", rows_c))

    # 補助 B：両日の22回で、1回分ずつ抜く交差検証
    both = dev + ev
    probs_b = {}
    for held in sorted({s["run"] for s in both}):
        tr = [s for s in both if s["run"] != held]
        te = [s for s in both if s["run"] == held]
        probs_b.update(predict(tr, te, FIXED["variant"], FIXED["seeds"]))
    med_both = run_size_medians(both)
    dec_b = decisions(both, probs_b, med_both)
    res["B_loro"] = {}
    for name, subset in [("12/14", ev), ("12/08", dev), ("両日", both)]:
        rows_b = table(subset, dec_b, ["v1m0", "lstm_veto", "lstm"])
        res["B_loro"][name] = rows_b
        md.append(md_table(f"補助 B：両日22回の交差検証（{name}の分）", rows_b))

    a.output.mkdir(parents=True)
    with (a.output / "per_shot.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["day", "slot", "start_frame", "frame_id", "anchor", "label", "v1m0", "reason", "size_frames", "size_logdev",
                    "p_lstm", "lstm_veto", "lstm", "size_veto", "p_lstm_traj_size", "p_lstm_seeds5_9", "p_lstm_loro"])
        for s in ev + dev:
            d = dec.get(key(s), {})
            sd = size_dev(s, med_ev if s["day"] == "1214" else run_size_medians(dev))
            w.writerow([s["day"], s["slot"], s["start_frame"], s["frame_id"], s["anchor"], s["label"], s["v1m0"], s["reason"],
                        len(s["sizes"]), None if sd is None else round(sd, 4),
                        None if key(s) not in probs else round(probs[key(s)], 4), d.get("lstm_veto"), d.get("lstm"), d.get("size_veto"),
                        None if key(s) not in probs_a else round(probs_a[key(s)], 4),
                        None if key(s) not in probs_c else round(probs_c[key(s)], 4), round(probs_b[key(s)], 4)])
    (a.output / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (a.output / "results.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
