"""ボールの枠の正しさの採点（2026-12-15 作成）。決まりは PROTOCOL.md。記録は読むだけで、何も書き換えない。

  python evaluate_boxes.py --out DIR     （DIR が既にあれば止まる）

正解：labels_user.csv（本人が CVAT で付けた 800 フレーム。主な正解）
      labels.csv     （Claude が付けた 656 フレーム。一致率と、正解を替えたときの確かめに使う）
"""
import argparse
import csv
import glob
import json
import math
from pathlib import Path
import random
import statistics
import sys

HERE = Path(__file__).resolve().parent
LASTTERM = HERE.parents[2]
R = LASTTERM/"results"
RUNS = {   # 名前: 記録のフォルダ
    "b": R/"gym_20261214_replay/A02_g_172139/b",
    "full30": R/"gym_20261214_replay/A02_g_172139/full30",
    "roi30": R/"gym_20261214_replay/A02_g_172139/roi30",
    "template_roi30": R/"gym_20261214_replay_rerun/A02_g_172139/template_roi30",
    "g": R/"gym_20261214_replay/A02_g_172139/g",
    "nolk": R/"gym_20261214_replay/A02_g_172139/nolk",
    "template": R/"gym_20261214_replay/A02_g_172139/template",
    "roi15": R/"gym_20261214_replay_rerun/A02_g_172139/roi15",
    "live_g": R/"gym_20261214/A02_g_172139",
}
N_FRAMES = 9840
FPS = 30.0
SEED = 20261215
N_BOOT = 2000
PAIRS = [("g", "b", "前もって決めた主な比較"),
         ("full30", "b", "採点前に追加（YOLO の回数が同じで、補間の有無だけが違う）"),
         ("g", "full30", "採点前に追加（補間で YOLO を約1/3にしたときの損失）")]


def read_labels(path):
    last = {}
    for r in csv.DictReader(path.open(encoding="utf-8")):
        last[int(r["frame"])] = r
    out = {}
    for k, r in last.items():
        box = tuple(float(r[c]) for c in ("x1", "y1", "x2", "y2")) if r["status"] == "visible" else None
        out[k] = (r["status"], box)
    return out


def read_run(d):
    f = glob.glob(str(d/"realtime_*/frames.jsonl"))
    if len(f) != 1:
        sys.exit(f"frames.jsonl が1つではありません: {d}")
    rows = [json.loads(line) for line in open(f[0], encoding="utf-8")]
    if len(rows) != N_FRAMES or [r["frame_id"] for r in rows] != list(range(N_FRAMES)):
        sys.exit(f"フレーム数か番号が raw.mp4 と合いません: {f[0]}")
    return f[0], rows


def center(b):
    return ((b[0] + b[2])/2, (b[1] + b[3])/2)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix*iy
    u = (a[2] - a[0])*(a[3] - a[1]) + (b[2] - b[0])*(b[3] - b[1]) - inter
    return inter/u if u > 0 else 0.0


def judge(pred, gt):
    """visible のフレーム1つの成否。pred が無ければ失敗。"""
    if pred is None:
        return dict(out=0, hit=0, tsr=0, dist=None, iou=None)
    (px, py), (gx, gy) = center(pred), center(gt)
    d = math.hypot(px - gx, py - gy)
    v = iou(pred, gt)
    return dict(out=1, hit=int(d <= (gt[2] - gt[0])/2), tsr=int(v >= 0.5), dist=d, iou=v)


def boot_ci(values, rng, n=N_BOOT):
    """0/1 の並びの割合の 95% 区間（フレームを選び直すブートストラップ、百分位）。"""
    m = len(values)
    if m == 0:
        return (None, None)
    s = sorted(sum(values[rng.randrange(m)] for _ in range(m))/m for _ in range(n))
    return (s[int(0.025*n)], s[int(0.975*n) - 1])


def boot_diff(a, b, rng, n=N_BOOT):
    m = len(a)
    s = []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        s.append(sum(a[i] - b[i] for i in idx)/m)
    s.sort()
    return (s[int(0.025*n)], s[int(0.975*n) - 1])


def mcnemar_exact(a, b):
    n01 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)   # a だけ成功
    n10 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)   # b だけ成功
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    p = min(1.0, 2*sum(math.comb(n, i) for i in range(k + 1))/2**n)
    return n01, n10, p


def pct(x):
    return "—" if x is None else f"{100*x:.1f}"


def score(rows, gt, frames_vis, frames_abs, keep=None):
    """keep が与えられたら、keep(row) が真のフレームの枠だけ残す（YOLO だけの場合の計算）。"""
    def pred(k):
        r = rows[k]
        if r["bbox"] is None or (keep and not keep(r)):
            return None
        return tuple(r["bbox"])
    per = {k: judge(pred(k), gt[k][1]) for k in frames_vis}
    fp = {k: int(pred(k) is not None) for k in frames_abs}
    return per, fp


def summarize(per, fp, frames_vis, frames_abs, rng):
    hit = [per[k]["hit"] for k in frames_vis]; tsr = [per[k]["tsr"] for k in frames_vis]
    out = [per[k]["out"] for k in frames_vis]; fpl = [fp[k] for k in frames_abs]
    dists = [per[k]["dist"] for k in frames_vis if per[k]["dist"] is not None]
    return dict(
        n_visible=len(frames_vis), n_absent=len(frames_abs),
        center_hit=sum(hit)/len(hit), center_hit_ci=boot_ci(hit, rng),
        tsr50=sum(tsr)/len(tsr), tsr50_ci=boot_ci(tsr, rng),
        output_rate=sum(out)/len(out),
        median_center_dist_px=statistics.median(dists) if dists else None,
        false_box_rate=sum(fpl)/len(fpl) if fpl else None, false_box_ci=boot_ci(fpl, rng),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} が既にあります。上書きしません")

    user = read_labels(HERE/"labels_user.csv")
    claude = read_labels(HERE/"labels.csv")
    vis = sorted(k for k, (s, _) in user.items() if s == "visible")
    absn = sorted(k for k, (s, _) in user.items() if s == "absent")
    runs, sources = {}, {}
    for name, d in RUNS.items():
        sources[name], runs[name] = read_run(d)

    res = {"labels": {"user": {s: sum(v[0] == s for v in user.values()) for s in ("visible", "absent", "unknown")},
                      "claude": {s: sum(v[0] == s for v in claude.values()) for s in ("visible", "absent", "unknown")}},
           "sources": sources, "methods": {}, "pairs": [], "breakdown": {}, "yolo_only": {}, "by_source": {},
           "agreement": {}, "claude_labels": {}}
    per_all = {}
    for name, rows in runs.items():
        rng = random.Random(SEED)
        per, fp = score(rows, user, vis, absn)
        per_all[name] = (per, fp)
        m = summarize(per, fp, vis, absn, rng)
        m["yolo_per_s"] = sum(bool(r.get("yolo_executed")) for r in rows)/(N_FRAMES/FPS)
        m["dropped_frames"] = sum(r["source"] == "dropped" for r in rows)
        res["methods"][name] = m

        yolo_all = all(r.get("yolo_executed") for r in rows)
        if not yolo_all:   # YOLO をかけたフレームとかけていないフレームに分ける
            bd = {}
            for flag, lab in ((True, "yolo_frames"), (False, "other_frames")):
                ks = [k for k in vis if bool(rows[k].get("yolo_executed")) == flag]
                bd[lab] = dict(n=len(ks), center_hit=sum(per[k]["hit"] for k in ks)/len(ks) if ks else None,
                               tsr50=sum(per[k]["tsr"] for k in ks)/len(ks) if ks else None,
                               output_rate=sum(per[k]["out"] for k in ks)/len(ks) if ks else None)
            res["breakdown"][name] = bd
            rng2 = random.Random(SEED)
            per_y, fp_y = score(rows, user, vis, absn, keep=lambda r: bool(r.get("yolo_executed")))
            res["yolo_only"][name] = summarize(per_y, fp_y, vis, absn, rng2)
            hit_full = [per[k]["hit"] for k in vis]; hit_y = [per_y[k]["hit"] for k in vis]
            n01, n10, pv = mcnemar_exact(hit_full, hit_y)
            res["yolo_only"][name]["vs_full_record"] = dict(only_full=n01, only_yolo=n10, p=pv)
        bs = {}
        for k in vis:
            s = rows[k]["source"]
            bs.setdefault(s, []).append(per[k]["hit"])
        res["by_source"][name] = {s: dict(n=len(v), center_hit=sum(v)/len(v)) for s, v in sorted(bs.items())}

    for x, y, why in PAIRS:
        rng = random.Random(SEED)
        for metric in ("hit", "tsr"):
            ax = [per_all[x][0][k][metric] for k in vis]; ay = [per_all[y][0][k][metric] for k in vis]
            n01, n10, pv = mcnemar_exact(ax, ay)
            res["pairs"].append(dict(a=x, b=y, why=why, metric=metric, a_rate=sum(ax)/len(ax), b_rate=sum(ay)/len(ay),
                                     diff=(sum(ax) - sum(ay))/len(ax), diff_ci=boot_diff(ax, ay, rng),
                                     only_a=n01, only_b=n10, p_exact=pv))
        fx = [per_all[x][1][k] for k in absn]; fy = [per_all[y][1][k] for k in absn]
        n01, n10, pv = mcnemar_exact(fx, fy)
        res["pairs"].append(dict(a=x, b=y, why=why, metric="false_box", a_rate=sum(fx)/len(fx), b_rate=sum(fy)/len(fy),
                                 diff=(sum(fx) - sum(fy))/len(fx), diff_ci=boot_diff(fx, fy, random.Random(SEED)),
                                 only_a=n01, only_b=n10, p_exact=pv))

    # 正解どうしの一致（Claude と本人、両方が付けたフレーム）
    both = sorted(set(user) & set(claude))
    conf = {}
    for k in both:
        key = f"{user[k][0]}|{claude[k][0]}"
        conf[key] = conf.get(key, 0) + 1
    vv = [k for k in both if user[k][0] == "visible" and claude[k][0] == "visible"]
    j = [judge(claude[k][1], user[k][1]) for k in vv]
    res["agreement"] = dict(
        n_both=len(both), status_agree=sum(user[k][0] == claude[k][0] for k in both)/len(both),
        confusion_user_claude=conf, n_both_visible=len(vv),
        claude_center_in_user_circle=sum(x["hit"] for x in j)/len(j) if j else None,
        iou_ge_05=sum(x["tsr"] for x in j)/len(j) if j else None,
        median_iou=statistics.median(x["iou"] for x in j) if j else None,
        median_center_dist_px=statistics.median(x["dist"] for x in j) if j else None,
    )
    # 正解を Claude のものに替えた場合（Claude が付けた 656 フレームだけ）
    cvis = sorted(k for k, (s, _) in claude.items() if s == "visible")
    cabs = sorted(k for k, (s, _) in claude.items() if s == "absent")
    for name, rows in runs.items():
        per, fp = score(rows, claude, cvis, cabs)
        res["claude_labels"][name] = summarize(per, fp, cvis, cabs, random.Random(SEED))

    out.mkdir(parents=True)
    (out/"results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    with (out/"per_frame.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "user_status", "claude_status"] + [f"{n}_{m}" for n in runs for m in ("hit", "tsr", "box")])
        for k in sorted(user):
            row = [k, user[k][0], claude.get(k, ("",))[0]]
            for n in runs:
                if k in per_all[n][0]:
                    row += [per_all[n][0][k]["hit"], per_all[n][0][k]["tsr"], per_all[n][0][k]["out"]]
                elif k in per_all[n][1]:
                    row += ["", "", per_all[n][1][k]]
                else:
                    row += ["", "", ""]
            w.writerow(row)
    write_summary(out, res)
    print(f"書きました: {out}")


def write_summary(out, r):
    L = ["# 採点の結果（evaluate_boxes.py が自動で書いたもの）", "",
         f"正解（本人）: visible {r['labels']['user']['visible']}、absent {r['labels']['user']['absent']}、"
         f"unknown {r['labels']['user']['unknown']}（unknown は採点に使わない）", "",
         "## 方式ごと（正解=本人、visible のフレームで）", "",
         "| 方式 | YOLO 回/秒 | 中心の一致率 % [95%区間] | TSR@0.5 % [95%区間] | 枠を出した割合 % | 中心の距離 中央値 px | absent で誤って枠 % [95%区間] |",
         "|---|---:|---|---|---:|---:|---|"]
    for n, m in r["methods"].items():
        L.append(f"| {n} | {m['yolo_per_s']:.1f} | {pct(m['center_hit'])} [{pct(m['center_hit_ci'][0])}, {pct(m['center_hit_ci'][1])}] | "
                 f"{pct(m['tsr50'])} [{pct(m['tsr50_ci'][0])}, {pct(m['tsr50_ci'][1])}] | {pct(m['output_rate'])} | "
                 f"{m['median_center_dist_px']:.1f} | {pct(m['false_box_rate'])} [{pct(m['false_box_ci'][0])}, {pct(m['false_box_ci'][1])}] |")
    L += ["", "## 対の比較（同じフレームでの成否、McNemar の正確検定）", "",
          "| 比較 | 指標 | A % | B % | 差（A−B）% [95%区間] | Aだけ成功 | Bだけ成功 | p | 位置づけ |", "|---|---|---:|---:|---|---:|---:|---:|---|"]
    for q in r["pairs"]:
        L.append(f"| {q['a']} vs {q['b']} | {q['metric']} | {pct(q['a_rate'])} | {pct(q['b_rate'])} | "
                 f"{100*q['diff']:+.1f} [{100*q['diff_ci'][0]:+.1f}, {100*q['diff_ci'][1]:+.1f}] | {q['only_a']} | {q['only_b']} | "
                 f"{q['p_exact']:.4f} | {q['why']} |")
    L += ["", "## YOLO をかけたフレームとかけていないフレーム（中心の一致率）", "",
          "| 方式 | YOLO フレーム n | 一致率 % | 枠を出した % | その他 n | 一致率 % | 枠を出した % |", "|---|---:|---:|---:|---:|---:|---:|"]
    for n, bd in r["breakdown"].items():
        y, o = bd["yolo_frames"], bd["other_frames"]
        L.append(f"| {n} | {y['n']} | {pct(y['center_hit'])} | {pct(y['output_rate'])} | {o['n']} | {pct(o['center_hit'])} | {pct(o['output_rate'])} |")
    L += ["", "## YOLO をかけたフレームの枠だけ残した場合（補間で埋めた分を外す）", "",
          "| 方式 | 記録そのまま 一致率 % | YOLO フレームだけ 一致率 % [95%区間] | 枠を出した % | 記録だけ成功 | YOLOだけ成功 | p |", "|---|---:|---|---:|---:|---:|---:|"]
    for n, y in r["yolo_only"].items():
        v = y["vs_full_record"]
        L.append(f"| {n} | {pct(r['methods'][n]['center_hit'])} | {pct(y['center_hit'])} [{pct(y['center_hit_ci'][0])}, {pct(y['center_hit_ci'][1])}] | "
                 f"{pct(y['output_rate'])} | {v['only_full']} | {v['only_yolo']} | {v['p']:.4g} |")
    L += ["", "## 出力の種類ごとの中心の一致率（visible のフレーム）", ""]
    for n, bs in r["by_source"].items():
        L.append(f"- {n}: " + "、".join(f"{s} {pct(v['center_hit'])}%（n={v['n']}）" for s, v in bs.items()))
    ag = r["agreement"]
    L += ["", "## 正解どうしの一致（本人と Claude）", "",
          f"- 両方が付けたフレーム {ag['n_both']}、状態の一致 {pct(ag['status_agree'])}%",
          f"- 組み合わせ（本人|Claude）: {json.dumps(ag['confusion_user_claude'], ensure_ascii=False)}",
          f"- 両方 visible の {ag['n_both_visible']} フレーム：Claude の枠の中心が本人の円の中 {pct(ag['claude_center_in_user_circle'])}%、"
          f"IoU≥0.5 {pct(ag['iou_ge_05'])}%、IoU 中央値 {ag['median_iou']:.2f}、中心の距離 中央値 {ag['median_center_dist_px']:.1f}px",
          "", "## 正解を Claude のもの（656 フレーム）に替えた場合", "",
          "| 方式 | visible n | 中心の一致率 % | TSR@0.5 % | absent で誤って枠 % |", "|---|---:|---:|---:|---:|"]
    for n, m in r["claude_labels"].items():
        L.append(f"| {n} | {m['n_visible']} | {pct(m['center_hit'])} | {pct(m['tsr50'])} | {pct(m['false_box_rate'])} |")
    (out/"summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
