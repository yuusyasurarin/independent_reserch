"""A02 の正解（800フレーム）で、bridge の置き換えの正しさを採点する（2026-12-16 追加。決まりは PROTOCOL.md）。

  python a02_score.py --counts-only                 # 正しさを見ずに、各区分の visible / absent の数だけ数える
  python a02_score.py --output a02_score_20261216   # 採点（既にあれば止まる）：score.json、tables.md

区分（オンラインの出どころ → bridge の後）
  Y：YOLO・YOLO_low の当たり   R：LK・速度の予測 → bridge で置き換え   K：LK・速度の予測 → そのまま
  F：見失い → bridge で埋めた   N：枠なし   O：その他（枠が画面の外になって消えた、など）
"""
import argparse
import csv
import json
from pathlib import Path
import random
import statistics as st
import sys

HERE = Path(__file__).resolve().parent
BOX_EVAL = HERE.parent / "2026-12-14-gym" / "box_eval"
sys.path.insert(0, str(BOX_EVAL))
sys.path.insert(0, str(HERE))
from evaluate_boxes import boot_ci, judge, mcnemar_exact, read_labels  # noqa: E402
from summarize import analyse  # noqa: E402

METHODS = ["g", "nolk", "template", "roi15", "full30", "roi30", "template_roi30"]
NOTE = {"nolk": "「LK」は等速の予測", "template": "「LK」はテンプレート", "template_roi30": "「LK」はテンプレート"}
SEED = 20261216


def parse(s):
    return tuple(float(v) for v in s.split()) if s else None


def read(m, d):
    with (d / f"per_frame_{m}.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["frame_id"]) for r in rows] == list(range(len(rows))) and len(rows) == 9840, m
    for r in rows:
        r["online_box"], r["final_box"] = parse(r["online_bbox"]), parse(r["final_bbox"])
        on, fin = r["online_source"], r["final_source"]
        if fin == "none":
            r["cat"] = "N"
        elif on in ("YOLO", "YOLO_low"):
            r["cat"] = "Y"
        elif on in ("LK", "motion_prediction"):
            r["cat"] = "R" if fin == "G_bridge" else ("K" if fin == on else "O")
        elif on == "none" and fin == "G_bridge":
            r["cat"] = "F"
        else:
            r["cat"] = "O"
        if r["cat"] == "R" and r["online_box"] is not None:
            (a, b), (c, e) = [((x[0] + x[2]) / 2, (x[1] + x[3]) / 2) for x in (r["online_box"], r["final_box"])]
            r["moved_px"] = ((a - c) ** 2 + (b - e) ** 2) ** .5
        else:
            r["moved_px"] = ""
    return rows


def rate(js, key="hit"):
    return None if not js else sum(j[key] for j in js) / len(js)


def med(js):
    d = [j["dist"] for j in js if j["dist"] is not None]
    return None if not d else st.median(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", type=Path, default=HERE / "a02_replay_20261216")
    ap.add_argument("--labels", type=Path, default=BOX_EVAL / "labels_user.csv")
    ap.add_argument("--counts-only", action="store_true")
    ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    gt = read_labels(a.labels)
    vis = sorted(k for k, (s, _) in gt.items() if s == "visible")
    absent = sorted(k for k, (s, _) in gt.items() if s == "absent")
    print(f"正解：visible {len(vis)}、absent {len(absent)}、unknown {len(gt) - len(vis) - len(absent)}")
    methods = [m for m in METHODS if (a.replay / f"per_frame_{m}.csv").exists()]
    data = {m: read(m, a.replay) for m in methods}
    if a.counts_only:
        print("| 方式 | visible の Y | R（LK／予測） | K（LK／予測） | F | N | O | absent の Y | R | K | F |")
        print("|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for m, rows in data.items():
            def n(frames, cat, src=None):
                return sum(rows[k]["cat"] == cat and (src is None or rows[k]["online_source"] == src) for k in frames)
            print(f"| {m} | {n(vis, 'Y')} | {n(vis, 'R')}（{n(vis, 'R', 'LK')}／{n(vis, 'R', 'motion_prediction')}） "
                  f"| {n(vis, 'K')}（{n(vis, 'K', 'LK')}／{n(vis, 'K', 'motion_prediction')}） | {n(vis, 'F')} | {n(vis, 'N')} "
                  f"| {n(vis, 'O')} | {n(absent, 'Y')} | {n(absent, 'R')} | {n(absent, 'K')} | {n(absent, 'F')} |")
        return
    if a.output is None or a.output.exists():
        sys.exit("--output を指定してください（既にあるフォルダは上書きしません）")
    rng = random.Random(SEED)
    out = {"labels": dict(visible=len(vis), absent=len(absent)), "methods": {}}
    for m, rows in data.items():
        res = {}
        # 問い1：R の visible で、もとの位置と bridge の位置
        q1 = {}
        for src in (None, "LK", "motion_prediction"):
            ks = [k for k in vis if rows[k]["cat"] == "R" and (src is None or rows[k]["online_source"] == src)]
            on = [judge(rows[k]["online_box"], gt[k][1]) for k in ks]
            br = [judge(rows[k]["final_box"], gt[k][1]) for k in ks]
            n01, n10, p = mcnemar_exact([j["hit"] for j in br], [j["hit"] for j in on])
            q1[src or "all"] = dict(n=len(ks), online_hit=rate(on), bridge_hit=rate(br),
                                    online_tsr=rate(on, "tsr"), bridge_tsr=rate(br, "tsr"),
                                    online_dist_median=med(on), bridge_dist_median=med(br),
                                    only_bridge_hit=n01, only_online_hit=n10, p=p,
                                    online_hit_ci=boot_ci([j["hit"] for j in on], rng),
                                    bridge_hit_ci=boot_ci([j["hit"] for j in br], rng),
                                    frames=ks)
        res["q1_replaced"] = q1
        # 問い2：表示した枠の区分ごとの正しさ（visible）
        q2 = {}
        for cat, src in [("Y", None), ("R", None), ("K", None), ("K", "LK"), ("K", "motion_prediction"), ("F", None),
                         ("N", None), ("O", None)]:
            ks = [k for k in vis if rows[k]["cat"] == cat and (src is None or rows[k]["online_source"] == src)]
            js = [judge(rows[k]["final_box"], gt[k][1]) for k in ks]
            q2[cat + ("" if src is None else "_" + src)] = dict(n=len(ks), hit=rate(js), tsr=rate(js, "tsr"),
                                                               dist_median=med(js),
                                                               hit_ci=boot_ci([j["hit"] for j in js], rng), frames=ks)
        allj = [judge(rows[k]["final_box"], gt[k][1]) for k in vis]
        q2["all_visible"] = dict(n=len(vis), hit=rate(allj), tsr=rate(allj, "tsr"))
        res["q2_visible_by_category"] = q2
        # 問い3：absent で枠を出したフレームの区分
        q3 = {c: [k for k in absent if rows[k]["cat"] == c] for c in ("Y", "R", "K", "F", "O")}
        res["q3_absent_boxes"] = {c: dict(n=len(v), frames=v) for c, v in q3.items()}
        res["q3_absent_boxes"]["total"] = sum(len(v) for v in q3.values())
        # 問い4：全フレームでの置き換えの割合（summarize.py と同じ数え方）
        c, moved = analyse([dict(frame_id=r["frame_id"], online_source=r["online_source"], final_source=r["final_source"],
                                 moved_px=r["moved_px"], yolo_executed=r["yolo_executed"]) for r in rows])
        c["moved_px"] = {k: dict(n=len(v), median=round(st.median(v), 1), p90=round(sorted(v)[int(.9 * (len(v) - 1))], 1))
                         for k, v in moved.items() if v}
        res["q4_all_frames"] = c
        res["replay_check"] = json.loads((a.replay / f"replay_{m}.json").read_text(encoding="utf-8"))
        out["methods"][m] = res
    a.output.mkdir(parents=True)
    (a.output / "score.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    t = tables(out)
    (a.output / "tables.md").write_text(t, encoding="utf-8")
    print(t)


def p(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def ci(c):
    return "" if c[0] is None else f" [{100 * c[0]:.0f}, {100 * c[1]:.0f}]"


def tables(out):
    M = out["methods"]
    t = ["## A02 の正解での採点（a02_score.py が出力）", "",
         f"正解：visible {out['labels']['visible']}、absent {out['labels']['absent']}（unknown は使わない）。", "",
         "### 問い1：置き換えられたフレーム（R、visible）で、もとの位置と bridge の位置の中心の一致率", "",
         "| 方式 | 中身 | n | もとの位置 [95%区間] | bridge の位置 [95%区間] | bridge だけ当たり | もとだけ当たり | p | 中心の距離 中央値（もと → bridge） |",
         "|---|---|---:|---|---|---:|---:|---:|---|"]
    for m, r in M.items():
        for src, label in (("all", "LK＋予測"), ("LK", "LK"), ("motion_prediction", "速度の予測")):
            q = r["q1_replaced"][src]
            if q["n"] == 0:
                continue
            d = "—" if q["online_dist_median"] is None else f"{q['online_dist_median']:.1f} → {q['bridge_dist_median']:.1f} px"
            t.append(f"| `{m}`{'（' + NOTE[m] + '）' if m in NOTE and src != 'motion_prediction' else ''} | {label} | {q['n']} "
                     f"| {p(q['online_hit'])}{ci(q['online_hit_ci'])} | {p(q['bridge_hit'])}{ci(q['bridge_hit_ci'])} "
                     f"| {q['only_bridge_hit']} | {q['only_online_hit']} | {q['p']:.3g} | {d} |")
    t += ["", "### 問い2：表示した枠の区分ごとの中心の一致率（visible）", "",
          "| 方式 | 全体 | Y：YOLO の当たり | R：bridge で置き換え | K：LK・予測のまま | （K のうち LK／予測） | F：見失いを埋めた | N：枠なし |",
          "|---|---|---|---|---|---|---|---:|"]
    for m, r in M.items():
        q = r["q2_visible_by_category"]

        def cell(k):
            return "—（0）" if q[k]["n"] == 0 else f"{p(q[k]['hit'])}（{q[k]['n']}）"
        t.append(f"| `{m}` | {cell('all_visible')} | {cell('Y')} | {cell('R')} | {cell('K')} | {cell('K_LK')}／{cell('K_motion_prediction')} "
                 f"| {cell('F')} | {q['N']['n']} |")
    t += ["", "（かっこ内はフレーム数）", "", "### 問い3：ボールが無いフレーム（absent）で出した枠の出どころ", "",
          "| 方式 | 余計な枠 | Y | R | K | F | その他 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for m, r in M.items():
        q = r["q3_absent_boxes"]
        t.append(f"| `{m}` | {q['total']} | {q['Y']['n']} | {q['R']['n']} | {q['K']['n']} | {q['F']['n']} | {q['O']['n']} |")
    t += ["", "### 問い4：A02 の全9,840フレームでの置き換えの割合（正解は使わない）", "",
          "| 方式 | YOLO/秒 | LK | 置き換え | そのまま | 速度の予測 | 置き換え | そのまま | 表示した枠のうち LK・予測のまま | 残った理由（次の当たりが遠い／間が長い／却下） |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for m, r in M.items():
        c = r["q4_all_frames"]
        rs = {k: c["reasons"]["LK"][k] + c["reasons"]["pred"][k] for k in c["reasons"]["LK"]}
        kept = c["shown_LK"] + c["shown_pred"]
        t.append(f"| `{m}` | {c['yolo_executed'] / (c['frames'] / 30):.1f} | {c['LK']:,} | {p(c['LK_replaced'] / c['LK'] if c['LK'] else None)} "
                 f"| {p(c['LK_kept'] / c['LK'] if c['LK'] else None)} | {c['pred']:,} "
                 f"| {p(c['pred_replaced'] / c['pred'] if c['pred'] else None)} | {p(c['pred_kept'] / c['pred'] if c['pred'] else None)} "
                 f"| {p(kept / c['shown'])} | {rs['next_far']}／{rs['span_long']}／{rs['rejected']} |")
    t += ["", "### 流し直しと 12/15 の流し直しの一致", "",
          "| 方式 | 出どころの種類が同じ | 両方に枠があり中心が3px以内 | YOLO の回数（12/15／今回） |", "|---|---:|---:|---|"]
    for m, r in M.items():
        k = r["replay_check"]["check_against_1215_replay"]
        t.append(f"| `{m}` | {p(k['same_final_source_kind'] / k['frames'])} | {p(k['centre_within_3px'] / k['both_have_box'])} "
                 f"| {k['ref_yolo_executed']:,}／{r['replay_check']['worker']['yolo_calls']:,} |")
    return "\n".join(t) + "\n"


if __name__ == "__main__":
    main()
