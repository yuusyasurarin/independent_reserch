"""方式ごとに、bridge の置き換えの割合と、表示した枠の出どころをまとめる（2026-12-16 追加。読むだけ）。

  python summarize.py --output summary_20261216

読むもの
  ../2026-12-16-roi30-sources/sources_20261216/per_frame_*.csv   （roi30 の2回。前回の流し直し）
  replay_20261216/per_frame_*.csv、replay.json                     （ほかの bridge の方式。replay.py）
  results/gym_20261214/<回>/realtime_*/frames.jsonl                 （b と、バッテリー駆動の参考。当日の記録そのもの）

残った理由の分類（bridge の規則 src/lag_tracking.py FixedLagBall.interpolate と同じ考え方）
  節 = オンラインの出どころが YOLO か YOLO_low のフレーム。間隔の上限 GAP = 12 フレーム（0.4秒）
  next_far  : 後ろの節が無い、または GAP より先にしか無い
  span_long : 後ろの節は GAP 以内にあるが、前の節が無い、または前後の節の間が GAP を超える
  rejected  : 前後の節の間は GAP 以内だが、移動か大きさの変化が大きすぎて、つなぐのを却下
出力（既にあれば止まる）：summary.json、tables.md
"""
import argparse
import bisect
import csv
import json
from pathlib import Path
import re
import statistics as st
import sys

HERE = Path(__file__).resolve().parent
LASTTERM = HERE.parents[1]
GYM = LASTTERM / "results" / "gym_20261214"
ROI30 = HERE.parent / "2026-12-16-roi30-sources" / "sources_20261216"
GAP = 12
FPS = 30
ORDER = ["b", "g", "g_la", "template", "roi30", "roi30_la", "template_roi30"]
# b は bridge を使わない（forward、先読み0秒）。12/14 の報告書の扱いどおり、A10 は 70 秒以降（AC）だけを使う
B_RUNS = {"A01_b_171047": 0, "A10_b_181335": 70 * FPS}
# バッテリー駆動の参考（当日の記録だけ。流し直しでは間引きを再現できない）
BATTERY = {"A02_g_170051": (0, None), "A10_b_181335": (0, 60 * FPS)}


def method_of(run):
    return re.match(r"^[A-Z]\d+_(.+)_\d{6}$", run).group(1)


def read_frames(run):
    path = next((GYM / run).glob("realtime_*/frames.jsonl"))
    return [json.loads(l) for l in path.open(encoding="utf-8")]


def pct(a, b):
    return None if not b else round(100 * a / b, 1)


def p90(v):
    return sorted(v)[int(.9 * (len(v) - 1))]


def analyse(rows):
    """rows: per_frame の行（dict）。1回分を数える。"""
    anchors = sorted(int(r["frame_id"]) for r in rows if r["online_source"] in ("YOLO", "YOLO_low"))
    c = dict(frames=len(rows), yolo_executed=None,
             LK=0, LK_replaced=0, LK_kept=0, pred=0, pred_replaced=0, pred_kept=0,
             shown=0, shown_yolo=0, shown_bridge=0, bridge_from_LK=0, bridge_from_pred=0, bridge_from_none=0,
             bridge_from_other=0, shown_LK=0, shown_pred=0, shown_other=0, other_final=0,
             reasons={k: {"next_far": 0, "span_long": 0, "rejected": 0} for k in ("LK", "pred")})
    moved = {"LK": [], "pred": []}
    if rows and "yolo_executed" in rows[0]:
        c["yolo_executed"] = sum(int(r["yolo_executed"]) for r in rows)
    for r in rows:
        on, fin, f = r["online_source"], r["final_source"], int(r["frame_id"])
        key = {"LK": "LK", "motion_prediction": "pred"}.get(on)
        if key:
            c[key] += 1
            if fin == "G_bridge":
                c[key + "_replaced"] += 1
                if r["moved_px"] not in ("", None):
                    moved[key].append(float(r["moved_px"]))
            elif fin == on:
                c[key + "_kept"] += 1
                j = bisect.bisect_left(anchors, f)
                nxt = anchors[j] if j < len(anchors) else None
                prv = anchors[j - 1] if j > 0 else None
                if nxt is None or nxt - f > GAP:
                    c["reasons"][key]["next_far"] += 1
                elif prv is None or nxt - prv > GAP:
                    c["reasons"][key]["span_long"] += 1
                else:
                    c["reasons"][key]["rejected"] += 1
            else:
                c["other_final"] += 1  # 枠が画面の外になって none になった、など
        # 表示した枠（bridge の後に位置があるフレーム）
        if fin == "none":
            continue
        c["shown"] += 1
        if fin == "G_bridge":
            if on in ("YOLO", "YOLO_low"):
                c["shown_yolo"] += 1
            else:
                c["shown_bridge"] += 1
                b = {"LK": "bridge_from_LK", "motion_prediction": "bridge_from_pred", "none": "bridge_from_none"}
                c[b.get(on, "bridge_from_other")] += 1
        elif fin == "LK":
            c["shown_LK"] += 1
        elif fin == "motion_prediction":
            c["shown_pred"] += 1
        elif fin in ("YOLO", "YOLO_low"):
            c["shown_yolo"] += 1  # bridge を使わない方式（b）
        else:
            c["shown_other"] += 1
    return c, moved


def add(total, c):
    for k, v in c.items():
        if k == "reasons":
            for a, d in v.items():
                for r, n in d.items():
                    total["reasons"][a][r] += n
        elif v is not None:
            total[k] = (total.get(k) or 0) + v


def finish(c, moved):
    c = dict(c)
    c["LK_replaced_pct"], c["pred_replaced_pct"] = pct(c["LK_replaced"], c["LK"]), pct(c["pred_replaced"], c["pred"])
    for k in ("shown_yolo", "shown_bridge", "shown_LK", "shown_pred", "shown_other"):
        c[k + "_pct"] = pct(c[k], c["shown"])
    c["moved_px"] = {k: dict(n=len(v), median=round(st.median(v), 1), p90=round(p90(v), 1), max=round(max(v), 1))
                     for k, v in moved.items() if v}
    if c.get("yolo_executed") is not None:
        c["yolo_per_s"] = round(c["yolo_executed"] / (c["frames"] / FPS), 1)
    return c


def b_rows(run, start, end=None):
    rows = []
    for r in read_frames(run):
        f = r["frame_id"]
        if f < start or (end is not None and f >= end):
            continue
        s = "none" if r["source"] == "dropped" else r["source"]
        rows.append(dict(frame_id=f, online_source=s, final_source=s, moved_px="",
                         yolo_executed=int(bool(r.get("yolo_executed")))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", type=Path, default=HERE / "replay_20261216")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists():
        sys.exit(f"{a.output} が既にあります。上書きしません")
    per_run, runs_of = {}, {}
    sources = {}
    for path in sorted(ROI30.glob("per_frame_*.csv")) + sorted(a.replay.glob("per_frame_*.csv")):
        run = path.stem[len("per_frame_"):]
        sources[run] = (str(path.relative_to(LASTTERM)) if path.is_relative_to(LASTTERM) else str(path)).replace("\\", "/")
        with path.open(encoding="utf-8") as f:
            per_run[run] = analyse(list(csv.DictReader(f)))
    for run, start in B_RUNS.items():
        sources[run] = f"results/gym_20261214/{run}/frames.jsonl（{start // FPS}秒以降）"
        per_run[run] = analyse(b_rows(run, start))
    checks = {}
    for path in [ROI30 / "sources.json", a.replay / "replay.json"]:
        for run, v in json.loads(path.read_text(encoding="utf-8")).items():
            k = v["check_against_live"]
            yolo_live = sum(bool(r.get("yolo_executed")) for r in read_frames(run))
            yolo_replay = v["worker"]["yolo_calls"]
            if per_run[run][0]["yolo_executed"] is None:  # roi30 の CSV には yolo_executed の列が無い
                per_run[run][0]["yolo_executed"] = yolo_replay
            checks[run] = dict(frames=k["frames_compared"], same_kind=k["same_final_source_kind"],
                               same_kind_pct=pct(k["same_final_source_kind"], k["frames_compared"]),
                               yolo_live=yolo_live, yolo_replay=yolo_replay)
    out = {"runs": {}, "methods": {}, "checks": checks, "inputs": sources}
    for run, (c, moved) in per_run.items():
        out["runs"][run] = finish(c, moved)
        runs_of.setdefault(method_of(run), []).append(run)
    for m in [m for m in ORDER if m in runs_of]:
        total = {"reasons": {k: {"next_far": 0, "span_long": 0, "rejected": 0} for k in ("LK", "pred")}}
        moved = {"LK": [], "pred": []}
        for run in runs_of[m]:
            add(total, per_run[run][0])
            for k in moved:
                moved[k] += per_run[run][1][k]
        if any(per_run[r][0]["yolo_executed"] is None for r in runs_of[m]):
            total["yolo_executed"] = None
        out["methods"][m] = dict(runs=sorted(runs_of[m]), **finish(total, moved))
    battery = {}
    for run, (start, end) in BATTERY.items():
        n, kinds = 0, {}
        for r in read_frames(run):
            if r["frame_id"] < start or (end is not None and r["frame_id"] >= end):
                continue
            n += 1
            kinds[r["source"]] = kinds.get(r["source"], 0) + 1
        battery[run] = dict(frames=n, final_sources=kinds, pct={k: pct(v, n) for k, v in kinds.items()})
    out["battery_live_only"] = battery
    a.output.mkdir(parents=True)
    (a.output / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    (a.output / "tables.md").write_text(tables(out), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(tables(out))


def pc(n, d):
    return f"{pct(n, d)}%" if d else "—"


def n_pct(n, d):
    return f"{n:,}（{pct(n, d)}%）" if d else "—"


def tables(out):
    M = out["methods"]
    order = [m for m in ORDER if m in M]
    t = ["## 方式ごとの集計（summarize.py が出力）", "",
         "### 1. LK・速度の予測のうち、bridge で置き換えられた割合", "",
         "| 方式 | 回数 | LK | 置き換え | そのまま | 速度の予測 | 置き換え | そのまま |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in order:
        c = M[m]
        t.append(f"| `{m}` | {len(c['runs'])} | {c['LK']:,} | {n_pct(c['LK_replaced'], c['LK'])} | {n_pct(c['LK_kept'], c['LK'])} "
                 f"| {c['pred']:,} | {n_pct(c['pred_replaced'], c['pred'])} | {n_pct(c['pred_kept'], c['pred'])} |")
    t += ["", "### 2. 表示した枠の出どころ", "",
          "| 方式 | 枠のあるフレーム | YOLO そのもの | bridge の補間 | （もと LK／予測／見失い） | LK のまま | 予測のまま | YOLO/秒 |",
          "|---|---:|---:|---:|---|---:|---:|---:|"]
    for m in order:
        c = M[m]
        t.append(f"| `{m}` | {c['shown']:,} | {c['shown_yolo_pct']}% | {c['shown_bridge_pct']}% "
                 f"| {c['bridge_from_LK']:,}／{c['bridge_from_pred']:,}／{c['bridge_from_none']:,} "
                 f"| {c['shown_LK_pct']}% | {c['shown_pred_pct']}% | {c.get('yolo_per_s', '—')} |")
    t += ["", "### 3. そのまま残った理由（LK＋速度の予測）", "",
          "| 方式 | 残った数 | 次の当たりが0.4秒以内に無い | 前後の当たりの間が0.4秒超 | つなぐのを却下 |", "|---|---:|---:|---:|---:|"]
    for m in order:
        r = M[m]["reasons"]
        s = {k: r["LK"][k] + r["pred"][k] for k in r["LK"]}
        n = sum(s.values())
        if n:
            t.append(f"| `{m}` | {n:,} | {n_pct(s['next_far'], n)} | {n_pct(s['span_long'], n)} | {n_pct(s['rejected'], n)} |")
    t += ["", "### 4. 置き換えで位置が動いた距離（px）", "",
          "| 方式 | もと | 数 | 中央値 | 上位10%の境目 | 最大 |", "|---|---|---:|---:|---:|---:|"]
    for m in order:
        for k, v in M[m]["moved_px"].items():
            t.append(f"| `{m}` | {'LK' if k == 'LK' else '速度の予測'} | {v['n']:,} | {v['median']} | {v['p90']} | {v['max']} |")
    t += ["", "### 5. 回ごとの値と、当日との一致", "",
          "| 回 | フレーム | LK 置き換え | 予測 置き換え | LK のまま | 予測のまま | 出どころの種類が当日と同じ | YOLO の回数（当日／流し直し） |",
          "|---|---:|---:|---:|---:|---:|---:|---|"]
    for m in order:
        for run in M[m]["runs"]:
            c, k = out["runs"][run], out["checks"].get(run)
            same = f"{k['same_kind_pct']}%" if k else "—（当日の記録）"
            yolo = f"{k['yolo_live']:,}／{k['yolo_replay']:,}" if k and k["yolo_live"] is not None else "—"
            t.append(f"| {run} | {c['frames']:,} | {pc(c['LK_replaced'], c['LK'])} | {pc(c['pred_replaced'], c['pred'])} "
                     f"| {c['shown_LK_pct']}% | {c['shown_pred_pct']}% | {same} | {yolo} |")
    t += ["", "### 6. 参考：バッテリー駆動（当日の記録の bridge の後の出どころ。流し直しなし）", "",
          "| 回 | フレーム | 出どころ（割合） |", "|---|---:|---|"]
    for run, v in out["battery_live_only"].items():
        kinds = "、".join(f"{k} {v['pct'][k]}%" for k in sorted(v["final_sources"], key=lambda k: -v["final_sources"][k]))
        t.append(f"| {run} | {v['frames']:,} | {kinds} |")
    return "\n".join(t) + "\n"


if __name__ == "__main__":
    main()
