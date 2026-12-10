"""本人の正解で「失敗」なのにシステムが「成功」とした判定（取り違え）の原因を調べる。

各実行フォルダの shot_evaluation.json（evaluate_realtime_shots.py の出力）の対応表を使い、
対応がついた判定ごとに、frames.jsonl から次を計算する。結果フォルダは読むだけ。
- 横切った位置 u：ボールの中心がリングの高さの線を上から下へ横切ったときの x を、
  リングの枠の中心からの距離÷枠の半幅で表したもの（|u|<=1 が枠の中、1〜1.35 が判定の余裕の範囲）
- 横切った前後の位置の出どころ（YOLO / LK / 補間 G_bridge / 予測 motion_prediction など）
- 確認位置 v：判定を確定したフレームの x を同じく枠の半幅で表したもの
出力: このフォルダの cases.csv と summary.json
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results" / "realtime_shot"


def centers(run):
    out = {}
    for line in (run / "frames.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        b = r["bbox"]
        out[r["frame_id"]] = (None if b is None else ((b[0]+b[2])/2, (b[1]+b[3])/2), r["source"])
    return out


def analyse(run, rim, pair, fr):
    x1, y1, x2, y2 = rim
    cx, ry, half = (x1+x2)/2, (y1+y2)/2, (x2-x1)/2
    s, e = pair["start_frame"], pair["frame_id"]
    seq = [(f, fr[f][0], fr[f][1]) for f in range(s, e+1) if f in fr]
    srcs = {}
    for _, _, src in seq:
        srcs[src] = srcs.get(src, 0)+1
    cross = None
    prev = None
    for f, c, src in seq:
        if c is None:
            continue
        if prev is not None and prev[1][1] < ry <= c[1]:
            t = (ry-prev[1][1])/(c[1]-prev[1][1])
            xc = prev[1][0]+t*(c[0]-prev[1][0])
            cross = dict(frame=f, u=(xc-cx)/half, src_before=prev[2], src_after=src, frame_before=prev[0])
            break
        prev = (f, c, src)
    last = fr.get(e, (None, None))
    v = None if last[0] is None else (last[0][0]-cx)/half
    return dict(n_frames=len(seq), sources=srcs, cross=cross, v_confirm=v, confirm_src=last[1])


def main():
    rows = []
    for ev_path in sorted(RESULTS.glob("*/*/shot_evaluation.json")):
        run = ev_path.parent
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
        rim = json.loads((run/"run_config.json").read_text(encoding="utf-8"))["rim"]
        fr = centers(run)
        for p in ev["pairs"]:
            a = analyse(run, rim, p, fr)
            c = a["cross"] or {}
            kind = ("false_made" if p["label"] == "miss" and p["judged"] == "made" else
                    "true_made" if p["label"] == p["judged"] == "made" else
                    "true_miss" if p["label"] == p["judged"] == "miss" else "false_miss")
            rows.append(dict(method=run.parent.name, run=run.name, kind=kind, label_frame=p["label_frame"],
                             start=p["start_frame"], judged_frame=p["frame_id"], reason=p["reason"],
                             cross_frame=c.get("frame"), u_cross=None if c.get("u") is None else round(c["u"], 2),
                             src_before=c.get("src_before"), src_after=c.get("src_after"),
                             v_confirm=None if a["v_confirm"] is None else round(a["v_confirm"], 2),
                             confirm_src=a["confirm_src"],
                             frac_interp=round(sum(n for k, n in a["sources"].items() if k in ("G_bridge", "motion_prediction"))/a["n_frames"], 2),
                             frac_none=round(sum(n for k, n in a["sources"].items() if k in ("none", "dropped"))/a["n_frames"], 2),
                             sources=json.dumps(a["sources"])))
    with (HERE/"cases.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    summ = {}
    for k in ("false_made", "true_made", "true_miss", "false_miss"):
        rs = [r for r in rows if r["kind"] == k]
        us = sorted(abs(r["u_cross"]) for r in rs if r["u_cross"] is not None)
        summ[k] = dict(n=len(rs), reasons={x: sum(r["reason"] == x for r in rs) for x in sorted({r["reason"] for r in rs})},
                       abs_u_cross=us,
                       cross_src={x: sum((r["src_before"], r["src_after"]) == x for r in rs) for x in {(r["src_before"], r["src_after"]) for r in rs if r["u_cross"] is not None}} if rs else {})
        summ[k]["cross_src"] = {f"{a}->{b}": n for (a, b), n in summ[k]["cross_src"].items()}
    (HERE/"summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()


# ---- 試算：判定の余裕（margin_halfwidths）を変えて、当時の追跡結果に得点判定をかけ直す ----
def replay(margin_halfwidths):
    """frames.jsonl の位置に src/shot.py の ShotJudge をかけ直し、本人の正解（除外区間込み）で採点する。"""
    import sys
    sys.path.insert(0, str(HERE.parents[2] / "basketball_tracking_midterm"))
    sys.path.insert(0, str(HERE.parents[1]))
    from src.shot import ShotJudge
    from shot.evaluate_realtime_shots import load_labels, load_excluded, apply_excluded, match
    tot = dict(labels=0, events=0, matched=0, correct=0, same_as_live=0, runs=0)
    for lab in sorted(RESULTS.glob("*/*/shot_labels.csv")):
        run = lab.parent
        cfg = json.loads((run/"run_config.json").read_text(encoding="utf-8"))
        judge = ShotJudge(cfg["rim"], 30., margin_halfwidths=margin_halfwidths)
        for line in (run/"frames.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            b = r["bbox"]
            judge.update(r["frame_id"], None if b is None else ((b[0]+b[2])/2, (b[1]+b[3])/2))
        events = judge.events
        live = [json.loads(l) for l in (run/"shots.jsonl").open(encoding="utf-8") if l.strip()]
        tot["same_as_live"] += [(e["start_frame"], e["frame_id"], e["result"]) for e in events] == \
                               [(e["start_frame"], e["frame_id"], e["result"]) for e in live]
        tot["runs"] += 1
        ev, labels, _, _ = apply_excluded(events, load_labels(run), load_excluded(run))
        pairs = match(ev, labels, 15)
        tot["labels"] += len(labels); tot["events"] += len(ev); tot["matched"] += len(pairs)
        tot["correct"] += sum(ev[i]["result"] == labels[k]["result"] for i, k in pairs)
    return tot


if __name__ == "__main__":
    import sys as _s
    if "--replay" in _s.argv:
        res = {}
        for m in (0.35, 0.0, -0.34):
            t = replay(m)
            res[str(m)] = t
            print(m, t, f"end_to_end={t['correct']}/{t['labels']}")
        (HERE/"replay.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
