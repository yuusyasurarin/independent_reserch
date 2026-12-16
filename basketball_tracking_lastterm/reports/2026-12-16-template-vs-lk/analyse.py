"""replay.py の記録（detail_g.csv・detail_template.csv）から、テンプレート照合と LK の比較の数値を出す（2026-12-16 追加）。

  python analyse.py --replay replay_20261216 --output analysis_20261216

使うもの：
  - replay_20261216/detail_<方式>.csv（このフォルダ）
  - ../2026-12-16-bridge-sources/a02_replay_20261216/per_frame_<方式>.csv（リアルタイムの枠と bridge 後の枠）
  - 正解：../2026-12-14-gym/box_eval/labels_user.csv（本人の800フレーム。動画を400区間に分けて無作為に選んだもの）
          ../2026-12-16-bridge-sources/labels_k.csv（本人の追加766フレーム。LK・予測のまま表示されたフレームから選んだもの）
当たりの判定は 12/15 と同じ「枠の中心が、正解の中心から正解の幅の半分以内」。
区間はフレームを選び直すブートストラップ（2,000回、乱数の種 20261216）。
すべて採点の前に決めた比較ではなく、探索的な集計。

出力（既にあれば止まる）：results.json、tables.md
"""
import argparse
import collections
import csv
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
BRIDGE = REPORTS / "2026-12-16-bridge-sources"
METHODS = ("g", "template")
NAME = {"g": "g（LK）", "template": "template（照合）"}


def read_csv(p):
    return list(csv.DictReader(Path(p).open(encoding="utf-8")))


def labels(p):
    last = {}
    for r in read_csv(p):
        last[int(r["frame"])] = r
    return {k: (r["status"], [float(r[c]) for c in ("x1", "y1", "x2", "y2")] if r["status"] == "visible" else None)
            for k, r in last.items()}


def bx(s):
    return [float(x) for x in s.split()] if s else None


def hit(p, g):
    if p is None or g is None:
        return False
    return ((p[0] + p[2] - g[0] - g[2]) ** 2 + (p[1] + p[3] - g[1] - g[3]) ** 2) ** .5 / 2 <= (g[2] - g[0]) / 2


def boot(values, seed=20261216, reps=2000):
    rng = random.Random(seed)
    n = len(values)
    s = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(reps))
    return [s[int(reps * .025)], s[int(reps * .975) - 1]]


def episodes(frames, gap=30):
    eps = []
    for f in sorted(frames):
        if eps and f - eps[-1][1] <= gap:
            eps[-1][1] = f
            eps[-1][2] += 1
        else:
            eps.append([f, f, 1])
    return eps


def state(r):
    if r["had_box"] == "0":
        return "none"
    return "ok" if r["frontend_ok"] == "1" else "fail"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", type=Path, default=Path("replay_20261216"))
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    rp = a.replay if a.replay.is_absolute() else HERE / a.replay
    out = a.output if a.output.is_absolute() else HERE / a.output
    if (out / "results.json").exists():
        sys.exit("results.json が既にあります。上書きしません")
    out.mkdir(parents=True, exist_ok=True)

    gt800 = labels(REPORTS / "2026-12-14-gym/box_eval/labels_user.csv")
    gtk = labels(BRIDGE / "labels_k.csv")
    gt_all = dict(gtk)
    gt_all.update(gt800)  # 両方にあるフレームは800枚の方を使う
    D = {m: {int(r["frame_id"]): r for r in read_csv(rp / f"detail_{m}.csv")} for m in METHODS}
    P = {m: {int(r["frame_id"]): r for r in read_csv(BRIDGE / f"a02_replay_20261216/per_frame_{m}.csv")}
         for m in ("g", "template", "template_roi30")}
    res = {}
    md = ["# テンプレート照合と LK の比較：集計表（analyse.py の出力）", "",
          "すべて A02_g_172139 の1本の映像（9,840フレーム）での、探索的な集計です。", ""]

    # 1. 照合の位置がそのまま出力されたフレーム
    sec = {}
    md += ["## 1. 照合の位置がそのまま出力されたフレーム（リアルタイムの出力、bridge の前）", "",
           "| 方式 | YOLO を動かしたか | フレーム | 正解あり | 当たり | 外れ | 正解：見えない | 正解：不明 |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for m in ("template", "template_roi30"):
        for y in ("0", "1"):
            fs = [f for f, r in P[m].items() if r["online_source"] == "LK" and r["yolo_executed"] == y]
            if not fs:
                continue
            c = collections.Counter()
            for f in fs:
                if f not in gt_all:
                    continue
                st, g = gt_all[f]
                c["visible_hit" if st == "visible" and hit(bx(P[m][f]["online_bbox"]), g) else
                  ("visible_miss" if st == "visible" else st)] += 1
            sec[f"{m}_yolo{y}"] = dict(frames=len(fs), labelled=sum(c.values()), **c)
            md.append(f"| `{m}` | {'動かした（採用なし）' if y == '1' else '動かしていない'} | {len(fs)} | {sum(c.values())} | "
                      f"{c['visible_hit']} | {c['visible_miss']} | {c['absent']} | {c['unknown']} |")
    md += ["", "正解は800枚と追加の766枚を合わせたもの。追加の766枚は LK・予測のまま表示されたフレームから選んでいるので、割合は全体を代表しません。", ""]
    res["template_output_frames"] = sec

    # 2. YOLO の予算
    sec = {}
    md += ["## 2. YOLO の予算（30フレームで15回）", "",
           "| | " + " | ".join(NAME[m] for m in METHODS) + " |", "|---|---:|---:|"]
    rows_md = collections.defaultdict(list)
    for m in METHODS:
        rows = [D[m][k] for k in sorted(D[m])]
        n = len(rows)
        y = [r for r in rows if r["yolo"] == "1"]
        d = [r for r in rows if r["deferred"] == "1"]
        ciw = collections.Counter(int(r["calls_in_window"]) for r in rows)
        reasons = {}
        for reason in ("lost_search", "interval", "flow_unreliable", "motion_change"):
            yy = [r for r in y if r["reason"] == reason]
            reasons[reason] = dict(yolo=len(yy), deferred=sum(r["reason"] == reason for r in d),
                                   source=dict(collections.Counter(r["source"] for r in yy)))
        tracking = [r for r in rows if r["had_box"] == "1"]
        failed = [r for r in tracking if r["frontend_ok"] == "0"]
        dv = [r for r in d if int(r["frame_id"]) in gt800]
        dv_vis = [r for r in dv if gt800[int(r["frame_id"])][0] == "visible"]
        eps = episodes([int(r["frame_id"]) for r in d])
        sec[m] = dict(
            frames=n, yolo=len(y), yolo_per_s=round(len(y) / n * 30, 2), deferred=len(d),
            calls_in_window=dict(sorted(ciw.items())),
            calls_in_window_le10=sum(v for k, v in ciw.items() if k <= 10),
            calls_in_window_11_14=sum(v for k, v in ciw.items() if 11 <= k <= 14),
            calls_in_window_15=ciw[15], reasons=reasons,
            tracking_frames=len(tracking), frontend_failed_while_tracking=len(failed),
            deferred_output=dict(collections.Counter(r["source"] for r in d)),
            deferred_final=dict(collections.Counter(P[m][int(r["frame_id"])]["final_source"] for r in d)),
            deferred_in_800=dict(collections.Counter(gt800[int(r["frame_id"])][0] for r in dv)),
            deferred_visible_hit=sum(hit(bx(P[m][int(r["frame_id"])]["online_bbox"]), gt800[int(r["frame_id"])][1]) for r in dv_vis),
            deferred_episodes=[dict(first=e[0], last=e[1], deferred=e[2]) for e in eps])
        s = sec[m]
        rows_md["YOLO の実行（回/秒）"].append(f"{s['yolo']}（{s['yolo_per_s']}）")
        rows_md["直前30フレームの回数：10回以下 / 11〜14回 / 15回（上限）"].append(
            f"{s['calls_in_window_le10']} / {s['calls_in_window_11_14']} / {s['calls_in_window_15']}")
        rows_md["予算で YOLO を見送ったフレーム"].append(str(s["deferred"]))
        rows_md["見送りが起きた場面（30フレーム以内は1つにまとめる）"].append(str(len(eps)))
        rows_md["追跡中のフレーム / そのうち LK・照合が失敗"].append(f"{s['tracking_frames']} / {s['frontend_failed_while_tracking']}")
        for reason, jp in (("lost_search", "見失い中"), ("interval", "定期"), ("flow_unreliable", "LK・照合の失敗"),
                           ("motion_change", "動きの急変")):
            rows_md[f"YOLO を呼んだ理由：{jp}（実行 / 見送り）"].append(f"{reasons[reason]['yolo']} / {reasons[reason]['deferred']}")
        rows_md["見送ったフレームの出力"].append(", ".join(f"{k} {v}" for k, v in s["deferred_output"].items()))
        rows_md["見送ったフレームの bridge 後の出どころ"].append(", ".join(f"{k} {v}" for k, v in s["deferred_final"].items()))
        rows_md["見送ったフレームのうち800枚の正解があるもの"].append(", ".join(f"{k} {v}" for k, v in s["deferred_in_800"].items()) or "0")
    for k, v in rows_md.items():
        md.append(f"| {k} | " + " | ".join(v) + " |")
    near = lambda A, B: sum(any(abs(x - z) <= 30 for z in B) for x in A)  # noqa: E731
    dg = {k for k, r in D["g"].items() if r["deferred"] == "1"}
    dt = {k for k, r in D["template"].items() if r["deferred"] == "1"}
    sec["template_deferred_within_30_of_g_deferred"] = near(dt, dg)
    sec["g_deferred_within_30_of_template_deferred"] = near(dg, dt)
    md += ["", f"- template が見送ったフレームのうち、g も見送った場面から30フレーム以内のもの：{sec['template_deferred_within_30_of_g_deferred']}/{len(dt)}",
           f"- g の見送りで、ボールが見える正解があるフレームの当たり：{sec['g']['deferred_visible_hit']}"
           f"/{sec['g']['deferred_in_800'].get('visible', 0)}", ""]
    for m in METHODS:
        md.append(f"- {NAME[m]} の見送りの場面：" + ", ".join(f"{e['first']}–{e['last']}（{e['deferred']}）" for e in sec[m]["deferred_episodes"]))
    md.append("")
    res["yolo_budget"] = sec

    # 3. 遠くの候補への乗り換え
    sec = {}
    md += ["## 3. 遠くの候補（範囲の外の、信頼度 0.25 以上の候補）", "",
           "| | " + " | ".join(NAME[m] for m in METHODS) + " |", "|---|---:|---:|"]
    rows_md = collections.defaultdict(list)
    for m in METHODS:
        rows = D[m]
        y_track = [r for r in rows.values() if r["yolo"] == "1" and r["had_box"] == "1"]
        far = [r for r in y_track if r["nearest_high_over_gate"] and float(r["nearest_high_over_gate"]) > 1]
        ev = lambda r: [e for e in r["events"].split("|") if e and not e.startswith("detect_")]  # noqa: E731
        far_ev = collections.Counter(
            "reacquisition" if "global_reacquisition" in ev(r) else ("pending" if "global_candidate_pending" in ev(r) else "other")
            for r in far)
        pend = sorted(k for k, r in rows.items() if "global_candidate_pending" in r["events"])
        reacq = sorted(k for k, r in rows.items() if "global_reacquisition" in r["events"])
        prev_pending = {f: max(p for p in pend if p < f) if any(p < f for p in pend) else None for f in reacq}
        low = sum("low_confidence_recovery" in r["events"] for r in rows.values())
        sec[m] = dict(yolo_while_tracking=len(y_track), all_high_outside=len(far), outside_outcome=dict(far_ev),
                      pending=len(pend), pending_with_local_candidate=len([k for k in pend if rows[k]["nearest_high_over_gate"]
                                                                          and float(rows[k]["nearest_high_over_gate"]) <= 1]),
                      reacquisition=reacq, reacquisition_previous_pending=prev_pending, low_confidence_recovery=low)
        rows_md["追跡中に YOLO を動かした回数"].append(str(len(y_track)))
        rows_md["信頼度 0.25 以上の候補がすべて範囲の外だった回数"].append(str(len(far)))
        rows_md["　うち、遠くの候補を覚えた / 2回目で乗り換えた / ほか"].append(
            f"{far_ev['pending']} / {far_ev['reacquisition']} / {far_ev['other']}")
        rows_md["遠くの候補を覚えた回数（範囲の中にも候補があった回数）"].append(
            f"{len(pend)}（{sec[m]['pending_with_local_candidate']}）")
        rows_md["乗り換えた回数"].append(str(len(reacq)))
        rows_md["低い信頼度の候補（0.10〜0.25）を採用した回数"].append(str(low))
    for k, v in rows_md.items():
        md.append(f"| {k} | " + " | ".join(v) + " |")
    md += ["", "乗り換えたフレーム（直前に覚えたフレーム）："]
    for m in METHODS:
        md.append(f"- {NAME[m]}：" + ", ".join(f"{f}（{p}）" for f, p in sec[m]["reacquisition_previous_pending"].items()))
    md.append("")
    res["far_candidates"] = sec

    # 4. ボールが見えるのに LK・照合が失敗したか（800枚）
    sec = {}
    md += ["## 4. LK・照合が失敗したとき、ボールは見えていたか（800枚の正解）", "",
           "| | " + " | ".join(NAME[m] for m in METHODS) + " |", "|---|---:|---:|"]
    rows_md = collections.defaultdict(list)
    for m in METHODS:
        rows = D[m]
        fail = [k for k, r in rows.items() if state(r) == "fail"]
        ok = [k for k, r in rows.items() if state(r) == "ok"]
        lf = [gt800[k][0] for k in fail if k in gt800]
        lo = [gt800[k][0] for k in ok if k in gt800]
        vis = [s == "visible" for s in lf]
        p = sum(vis) / len(vis)
        ci = boot(vis)
        y = [rows[k] for k in fail if rows[k]["yolo"] == "1"]
        cf, co = collections.Counter(lf), collections.Counter(lo)
        sec[m] = dict(failed=len(fail), failed_labelled=dict(cf), visible_share=round(p, 3), visible_share_ci=[round(x, 3) for x in ci],
                      visible_failed_estimate=round(p * len(fail)), visible_failed_estimate_ci=[round(x * len(fail)) for x in ci],
                      yolo_after_failure=len(y), yolo_after_failure_source=dict(collections.Counter(r["source"] for r in y)),
                      succeeded=len(ok), succeeded_labelled=dict(co),
                      visible_tracking_failure_rate=f"{cf['visible']}/{cf['visible'] + co['visible']}")
        rows_md["追跡中に LK・照合が失敗したフレーム"].append(str(len(fail)))
        rows_md["　うち正解あり：見える / 見えない / 不明"].append(f"{cf['visible']} / {cf['absent']} / {cf['unknown']}")
        rows_md["　見える割合 [95%区間]"].append(f"{p:.1%} [{ci[0]:.1%}, {ci[1]:.1%}]")
        rows_md["　ボールが見えるのに失敗した数（推定）[95%区間]"].append(
            f"{sec[m]['visible_failed_estimate']} [{sec[m]['visible_failed_estimate_ci'][0]}, {sec[m]['visible_failed_estimate_ci'][1]}]")
        found = sum(v for k, v in sec[m]["yolo_after_failure_source"].items() if k in ("YOLO", "YOLO_low"))
        rows_md["失敗の後に YOLO を動かした回数 / ボールを採用した回数"].append(f"{len(y)} / {found}（{found / len(y):.0%}）")
        rows_md["ボールが見える追跡中のフレームで失敗した割合"].append(
            f"{cf['visible']}/{cf['visible'] + co['visible']}（{cf['visible'] / (cf['visible'] + co['visible']):.1%}）")
        rows_md["成功と出たフレームのうち、正解が「見えない」"].append(f"{co['absent']}/{len(lo)}（{co['absent'] / len(lo):.1%}）")
    for k, v in rows_md.items():
        md.append(f"| {k} | " + " | ".join(v) + " |")
    md.append("")
    res["failure_and_visibility"] = sec

    # 5. ボールが見えるフレームでの成否の組み合わせ（800枚）
    sec = {}
    vis_frames = sorted(k for k, (s, _) in gt800.items() if s == "visible")
    cats = collections.defaultdict(list)
    for f in vis_frames:
        cats[(state(D["g"][f]), state(D["template"][f]))].append(f)
    jp = {"ok": "成功", "fail": "失敗", "none": "追跡なし"}
    md += ["## 5. ボールが見えるフレーム（800枚の中の235枚）での成否の組み合わせ", "",
           "| g の LK | template の照合 | フレーム | LK の枠の当たり | 照合の枠の当たり | 出力の当たり（g / template） | bridge 後の当たり（g / template） |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for key in sorted(cats, key=lambda k: -len(cats[k])):
        fs = cats[key]
        e = dict(frames=len(fs))
        cells = []
        for m, s in zip(METHODS, key):
            okf = [f for f in fs if s == "ok"]
            e[f"{m}_frontend_hit"] = sum(hit(bx(D[m][f]["frontend_box"]), gt800[f][1]) for f in okf) if okf else None
            cells.append(f"{e[f'{m}_frontend_hit']}/{len(okf)}" if okf else "—")
            e[f"{m}_output_hit"] = sum(hit(bx(P[m][f]["online_bbox"]), gt800[f][1]) for f in fs)
            e[f"{m}_final_hit"] = sum(hit(bx(P[m][f]["final_bbox"]), gt800[f][1]) for f in fs)
            e[f"{m}_output_source"] = dict(collections.Counter(P[m][f]["online_source"] for f in fs))
        sec[f"{key[0]}_{key[1]}"] = e
        md.append(f"| {jp[key[0]]} | {jp[key[1]]} | {len(fs)} | {cells[0]} | {cells[1]} | "
                  f"{e['g_output_hit']} / {e['template_output_hit']} | {e['g_final_hit']} / {e['template_final_hit']} |")
    tot = {}
    for m in METHODS:
        okf = [f for f in vis_frames if state(D[m][f]) == "ok"]
        tot[m] = dict(succeeded=len(okf), hit=sum(hit(bx(D[m][f]["frontend_box"]), gt800[f][1]) for f in okf))
    sec["total_success_hit"] = tot
    md += ["", "合計：成功と出た回数のうち、枠がボールに当たっていた回数 — " +
           "、".join(f"{NAME[m]} {tot[m]['hit']}/{tot[m]['succeeded']}" for m in METHODS), ""]
    res["visible_combinations"] = sec
    res["visible_combinations_frames"] = {f"{k[0]}_{k[1]}": v for k, v in cats.items()}

    # 6. 失敗の理由（ボールが見えるフレーム）
    sec = {}
    gf = [D["g"][f] for f in vis_frames if state(D["g"][f]) == "fail"]
    reason_g = collections.Counter("no_points" if r["n_points_before"] == "" else
                                   ("lt4_points" if int(r["n_points_before"]) < 4 else "points_lost") for r in gf)
    tf = [D["template"][f] for f in vis_frames if state(D["template"][f]) == "fail"]
    scores = sorted(float(r["frontend_score"]) for r in tf if r["frontend_score"])
    sec = dict(g=dict(reason_g), template=dict(failed=len(tf), with_score=len(scores),
                                               score_min=scores[0] if scores else None, score_max=scores[-1] if scores else None,
                                               score_median=scores[len(scores) // 2] if scores else None))
    md += ["## 6. 失敗の理由（ボールが見えるフレーム、800枚）", "",
           f"- g（LK）：追う点がない {reason_g['no_points']}、点が4個未満 {reason_g['lt4_points']}、"
           f"点はあったが追えた点が足りない {reason_g['points_lost']}",
           f"- template（照合）：{len(tf)} 回すべてスコアが 0.6 未満（{len(scores)} 回でスコアあり。"
           f"最小 {sec['template']['score_min']:.3f}、中央値 {sec['template']['score_median']:.3f}、最大 {sec['template']['score_max']:.3f}）", ""]
    res["failure_reasons_visible"] = sec

    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
