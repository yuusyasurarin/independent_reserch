"""バッテリー駆動での流し直しの採点（2026-12-15 作成）。決まりは PLAN.md（結果を見る前に記入）。記録は読むだけ。

  python evaluate_battery.py --out DIR     （DIR が既にあれば止まる）

1. 速さ：方式ごとの間引き率・YOLO 回数・負荷適応で省いた回数。電源がバッテリーのままだったかも確かめる
2. 得点判定：3回のシュートで、判定 v1・v1m0・v2 を方式ごとに採点。同じシュートでの対の比較（McNemar の正確検定）
3. 追跡の精度：A02_g_172139 で、本人の正解の枠（box_eval/labels_user.csv）を使う
"""
import argparse
import csv
from datetime import datetime, timedelta
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
LASTTERM = HERE.parents[2]
sys.path.insert(0, str(LASTTERM))
sys.path.insert(0, str(HERE.parent/"box_eval"))
from gym.gym_common import read_json  # noqa: E402
from gym.evaluate_judges import JUDGES, replay  # noqa: E402
from shot.evaluate_realtime_shots import apply_excluded, load_excluded, load_labels, match  # noqa: E402
import evaluate_boxes as EB  # noqa: E402

ROOT = LASTTERM/"results/gym_20261214_replay_battery"
AC_ROOT = LASTTERM/"results/gym_20261214_replay"     # AC 電源での流し直し（参考の比較）
SLOTS = ["A02_g_172139", "A01_b_171047", "A04_roi30_173750"]
CONDS = ["b", "g", "g_la", "roi30", "roi30_la"]
PAIRS = [("g", "b"), ("g_la", "g"), ("roi30_la", "roi30")]
BOX_SLOT = "A02_g_172139"
TOL = 15


def run_dir(root, slot, cond):
    d = sorted((root/slot/cond).glob("realtime_*"))
    return d[0] if len(d) == 1 else None


def battery_log():
    path = ROOT/"battery_log.csv"
    if not path.is_file():
        return []
    rows = []
    for r in csv.DictReader(path.open(encoding="utf-8-sig")):
        rows.append((datetime.fromisoformat(r["time"]), int(r["charge_percent"]), int(r["on_battery"])))
    return rows


def on_battery_whole(run, s, log):
    """フォルダ名（UTC の開始時刻）から session_seconds の間に、電池の記録が全部バッテリーだったか。"""
    start = datetime.strptime(run.name[len("realtime_"):-1], "%Y%m%dT%H%M%S%f") + timedelta(hours=9)   # JST
    end = start + timedelta(seconds=s.get("session_seconds") or 0)
    inside = [x for x in log if start <= x[0] <= end]
    return dict(log_points=len(inside), all_on_battery=all(x[2] == 1 for x in inside) if inside else None,
                charge_start=inside[0][1] if inside else None, charge_end=inside[-1][1] if inside else None)


def mcnemar(a, b):
    return EB.mcnemar_exact(a, b)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} が既にあります。上書きしません")
    log = battery_log()
    res = dict(root=str(ROOT), speed=[], judges={}, judge_pairs=[], boxes={}, box_pairs=[], box_ac_reference={}, missing=[])

    # 1. 速さ
    runs = {}
    for slot in SLOTS:
        for cond in CONDS:
            d = run_dir(ROOT, slot, cond)
            s = read_json(d/"session.json") if d else None
            if s is None:
                res["missing"].append(f"{slot}/{cond}"); continue
            runs[(slot, cond)] = d
            t = s["tracking"]
            pw = s.get("power") or {}
            res["speed"].append(dict(
                slot=slot, cond=cond, complete=s.get("complete"), received=t["received"], dropped=t["dropped"],
                drop_rate=t["drop_rate"], yolo_calls=t["yolo_calls"], yolo_per_s=t["yolo_calls"]/(t["received"]/30.),
                yolo_skipped_load=t.get("yolo_skipped_load"), processing_ms_mean=t["processing_ms"]["mean"],
                power_start=(pw.get("start") or {}).get("source"), power_end=(pw.get("end") or {}).get("source"),
                battery_start=(pw.get("start") or {}).get("battery_percent"), battery_end=(pw.get("end") or {}).get("battery_percent"),
                gpu_pstate_start=((pw.get("start") or {}).get("gpu") or {}).get("pstate"),
                battery_saver=bool((pw.get("start") or {}).get("battery_saver") or (pw.get("end") or {}).get("battery_saver")),
                missing_results=s.get("missing_results"), **on_battery_whole(d, s, log)))
    info = {(r["slot"], r["cond"]): r for r in res["speed"]}
    ok = {k for k, r in info.items() if r["complete"] and r["power_start"] == "battery" and r["power_end"] == "battery"
          and r["all_on_battery"] is not False and not r["battery_saver"]}
    res["excluded_not_battery"] = [f"{s}/{c}" for s, c in runs if (s, c) not in ok]
    # PLAN.md の追記：5方式すべてがそろった回だけを方式の比較に使う
    full_slots = [s for s in SLOTS if all((s, c) in ok for c in CONDS)]
    res["slots_used"] = full_slots
    res["slots_partial"] = [s for s in SLOTS if s not in full_slots]
    valid = {(s, c) for s in full_slots for c in CONDS}
    pooled = {}
    for r in res["speed"]:
        if (r["slot"], r["cond"]) not in valid:
            continue
        q = pooled.setdefault(r["cond"], dict(received=0, dropped=0, yolo_calls=0, skipped=0, runs=0))
        q["received"] += r["received"]; q["dropped"] += r["dropped"]; q["yolo_calls"] += r["yolo_calls"]
        q["skipped"] += r["yolo_skipped_load"] or 0; q["runs"] += 1
    res["speed_pooled"] = {c: dict(q, drop_rate=q["dropped"]/q["received"], yolo_per_s=q["yolo_calls"]/(q["received"]/30.))
                           for c, q in pooled.items()}

    # 2. 得点判定（正解は元の実行フォルダ）
    per_shot = {}   # (judge, cond) -> {(slot, label_index): 0/1}
    for slot in SLOTS:
        src = None
        for cond in CONDS:
            if (slot, cond) not in valid:
                continue
            d = runs[(slot, cond)]
            src = Path(read_json(d/"source_run.json")["source_run"])
            rim = read_json(d/"run_config.json")["rim"]
            labels, ranges = load_labels(src), load_excluded(src)
            for jn, make in JUDGES.items():
                ev, lb, _, _ = apply_excluded(replay(d, make(rim)), labels, ranges)
                pairs = dict((k, i) for i, k in match(ev, lb, TOL))
                ok = {(slot, k): int(k in pairs and ev[pairs[k]]["result"] == lb[k]["result"]) for k in range(len(lb))}
                per_shot.setdefault((jn, cond), {}).update(ok)
                t = res["judges"].setdefault(jn, {}).setdefault(cond, dict(labels=0, events=0, matched=0, correct=0,
                                                                            made_true=0, made_pred=0, made_hit=0))
                t["labels"] += len(lb); t["events"] += len(ev); t["matched"] += len(pairs); t["correct"] += sum(ok.values())
                t["made_true"] += sum(l["result"] == "made" for l in lb); t["made_pred"] += sum(e["result"] == "made" for e in ev)
                t["made_hit"] += sum(ev[i]["result"] == "made" == lb[k]["result"] for k, i in pairs.items())
    for jn in JUDGES:
        for x, y in PAIRS:
            A, B = per_shot.get((jn, x)), per_shot.get((jn, y))
            if not A or not B:
                continue
            keys = sorted(set(A) & set(B))
            n01, n10, pv = mcnemar([A[k] for k in keys], [B[k] for k in keys])
            res["judge_pairs"].append(dict(judge=jn, a=x, b=y, n=len(keys), a_correct=sum(A[k] for k in keys),
                                           b_correct=sum(B[k] for k in keys), only_a=n01, only_b=n10, p_exact=pv))

    # 3. 追跡の精度（A02_g_172139）
    user = EB.read_labels(HERE.parent/"box_eval/labels_user.csv")
    vis = sorted(k for k, (s, _) in user.items() if s == "visible")
    absn = sorted(k for k, (s, _) in user.items() if s == "absent")
    per_all = {}
    for cond in CONDS:
        if (BOX_SLOT, cond) not in valid:
            continue
        _, rows = EB.read_run(ROOT/BOX_SLOT/cond)
        per, fp = EB.score(rows, user, vis, absn)
        per_all[cond] = (per, fp)
        m = EB.summarize(per, fp, vis, absn, random.Random(EB.SEED))
        m["yolo_per_s"] = sum(bool(r.get("yolo_executed")) for r in rows)/(EB.N_FRAMES/EB.FPS)
        m["dropped_frames_visible"] = sum(rows[k]["source"] == "dropped" for k in vis)
        res["boxes"][cond] = m
        acd = AC_ROOT/BOX_SLOT/cond
        if run_dir(AC_ROOT, BOX_SLOT, cond):
            _, ac_rows = EB.read_run(acd)
            pa, fa = EB.score(ac_rows, user, vis, absn)
            hb = [per[k]["hit"] for k in vis]; ha = [pa[k]["hit"] for k in vis]
            n01, n10, pv = mcnemar(hb, ha)
            res["box_ac_reference"][cond] = dict(ac_center_hit=sum(ha)/len(ha), battery_center_hit=sum(hb)/len(hb),
                                                 only_battery=n01, only_ac=n10, p_exact=pv)
    for x, y in PAIRS:
        if x not in per_all or y not in per_all:
            continue
        for metric in ("hit", "tsr"):
            ax = [per_all[x][0][k][metric] for k in vis]; ay = [per_all[y][0][k][metric] for k in vis]
            n01, n10, pv = mcnemar(ax, ay)
            res["box_pairs"].append(dict(a=x, b=y, metric=metric, a_rate=sum(ax)/len(ax), b_rate=sum(ay)/len(ay),
                                         diff=(sum(ax)-sum(ay))/len(ax), diff_ci=EB.boot_diff(ax, ay, random.Random(EB.SEED)),
                                         only_a=n01, only_b=n10, p_exact=pv))

    out.mkdir(parents=True)
    (out/"results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    write_summary(out, res)
    print(f"書きました: {out}")


def write_summary(out, r):
    P = EB.pct
    L = ["# バッテリー駆動での流し直しの採点（evaluate_battery.py が自動で書いたもの）", ""]
    if r["missing"]:
        L += [f"- 記録がない（未実施か失敗）: {', '.join(r['missing'])}"]
    if r["excluded_not_battery"]:
        L += [f"- 未完了・バッテリーのままではなかった・節約機能が入っていた（合計から外した）: {', '.join(r['excluded_not_battery'])}"]
    L += [f"- 方式の比較に使った回（5方式がそろった回）: {', '.join(r['slots_used']) or 'なし'}",
          f"- 回ごとの表にだけ載せた回: {', '.join(r['slots_partial']) or 'なし'}"]
    L += ["", "## 1. 速さ（そろった回の合計）", "", "| 方式 | 回数 | フレーム | 間引き率 % | YOLO 回/秒 | 負荷適応で省いた YOLO |", "|---|---:|---:|---:|---:|---:|"]
    for c in CONDS:
        q = r["speed_pooled"].get(c)
        if q:
            L.append(f"| {c} | {q['runs']} | {q['received']} | {P(q['drop_rate'])} | {q['yolo_per_s']:.1f} | {q['skipped']} |")
    L += ["", "### 回ごと（すべての記録）", "", "| 回 | 方式 | 最後まで | 間引き率 % | YOLO 回/秒 | 省いた YOLO | 処理 平均 ms | 電源 始→終 | 残量 始→終 | 節約機能 | GPU 始 | 電池の記録 全部バッテリー |",
          "|---|---|---|---:|---:|---:|---:|---|---|---|---|---|"]
    for x in r["speed"]:
        L.append(f"| {x['slot']} | {x['cond']} | {x['complete']} | {P(x['drop_rate'])} | {x['yolo_per_s']:.1f} | {x['yolo_skipped_load']} | "
                 f"{x['processing_ms_mean']:.1f} | {x['power_start']}→{x['power_end']} | {x['battery_start']}→{x['battery_end']} | "
                 f"{x['battery_saver']} | {x['gpu_pstate_start']} | {x['all_on_battery']}（{x['log_points']}点） |")
    L += ["", "## 2. 得点判定（そろった回のシュート、正解は本人）", ""]
    for jn, byc in r["judges"].items():
        L += [f"### {jn}" + ("（方式の比較の主な判定）" if jn == "v1m0" else ""), "",
              "| 方式 | 本当のシュート | 判定数 | 対応 | 通しの正解率 | 成功の適合率 | 成功の再現率 |", "|---|---:|---:|---:|---:|---:|---:|"]
        f = lambda x, y: "−" if not y else f"{x}/{y}（{x/y:.1%}）"
        for c in CONDS:
            t = byc.get(c)
            if t:
                L.append(f"| {c} | {t['labels']} | {t['events']} | {t['matched']} | {f(t['correct'], t['labels'])} | "
                         f"{f(t['made_hit'], t['made_pred'])} | {f(t['made_hit'], t['made_true'])} |")
        L.append("")
    L += ["### 同じシュートでの対の比較（McNemar の正確検定）", "", "| 判定 | 比較 | シュート | A 正解 | B 正解 | Aだけ正解 | Bだけ正解 | p |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for q in r["judge_pairs"]:
        L.append(f"| {q['judge']} | {q['a']} vs {q['b']} | {q['n']} | {q['a_correct']} | {q['b_correct']} | {q['only_a']} | {q['only_b']} | {q['p_exact']:.4f} |")
    L += ["", "## 3. 追跡の精度（A02_g_172139、正解=本人の枠）", "",
          "| 方式 | YOLO 回/秒 | 中心の一致率 % [95%区間] | TSR@0.5 % | 枠を出した % | absent で誤って枠 % | visible のうち間引かれたフレーム |",
          "|---|---:|---|---:|---:|---:|---:|"]
    for c, m in r["boxes"].items():
        L.append(f"| {c} | {m['yolo_per_s']:.1f} | {P(m['center_hit'])} [{P(m['center_hit_ci'][0])}, {P(m['center_hit_ci'][1])}] | "
                 f"{P(m['tsr50'])} | {P(m['output_rate'])} | {P(m['false_box_rate'])} | {m['dropped_frames_visible']} |")
    L += ["", "| 比較 | 指標 | A % | B % | 差 % [95%区間] | Aだけ | Bだけ | p |", "|---|---|---:|---:|---|---:|---:|---:|"]
    for q in r["box_pairs"]:
        L.append(f"| {q['a']} vs {q['b']} | {q['metric']} | {P(q['a_rate'])} | {P(q['b_rate'])} | "
                 f"{100*q['diff']:+.1f} [{100*q['diff_ci'][0]:+.1f}, {100*q['diff_ci'][1]:+.1f}] | {q['only_a']} | {q['only_b']} | {q['p_exact']:.4f} |")
    L += ["", "### 参考：同じ方式の AC 電源での流し直し（gym_20261214_replay）との比較（中心の一致率）", "",
          "| 方式 | AC % | バッテリー % | バッテリーだけ当たり | ACだけ当たり | p |", "|---|---:|---:|---:|---:|---:|"]
    for c, q in r["box_ac_reference"].items():
        L.append(f"| {c} | {P(q['ac_center_hit'])} | {P(q['battery_center_hit'])} | {q['only_battery']} | {q['only_ac']} | {q['p_exact']:.4f} |")
    (out/"summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
