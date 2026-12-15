"""collect_runs.py の出力（data/）から、報告書の表を作る（2026-12-14 作成）。読むだけ。

  python reports/2026-12-14-gym/summarize.py reports/2026-12-14-gym/data --output reports/2026-12-14-gym/summary.md

回の扱い（どの回をどの比較に使うか）は、結果を見る前に記録の状態だけで決めたもの。
  除外        R0（リングの位置を測る回）、A01_b_171009（カメラ1＝コートが写っていない、11秒）
  バッテリー  A02_g_170051（全体）、A10_b_181335 の 0〜60秒（60〜70秒は切り替え中なので使わない）
  AC 電源     上以外の回と、A10_b_181335 の 70秒以降
  得点判定    A02_g_170051 は練習のときのリングの位置で動いたので使わない
"""
import argparse
import csv
import json
from pathlib import Path
import sys

EXCLUDE = {"R0_g_170838": "リングの位置を測る回", "A01_b_171009": "カメラ1（コートが写っていない）"}
BATTERY_WHOLE = {"A02_g_170051"}
SPLIT = {"A10_b_181335": (60, 70)}      # 0〜60秒はバッテリー、70秒以降は AC
NO_SHOTS = {"A02_g_170051": "練習のときのリングの位置で動いた"}
ORDER = ["b", "g", "g_la", "roi30", "roi30_la", "template", "template_roi30"]


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def pct(x):
    return f"{100*x:.1f}%"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        sys.exit(f"{a.output} が既にあります。上書きしません")
    runs = {r["slot"]: r for r in read(a.data/"runs.csv")}
    tens = read(a.data/"tens.csv")
    out = []

    # 1. 電源ごとの間引き率（10秒ごとのフレームを足し合わせる）
    groups = {}
    for t in tens:
        slot = t["slot"]
        if slot in EXCLUDE:
            continue
        cond = runs[slot]["condition"]
        start = float(t["start_s"])
        if slot in BATTERY_WHOLE:
            power = "battery"
        elif slot in SPLIT:
            lo, hi = SPLIT[slot]
            power = "battery" if start < lo else ("ac" if start >= hi else None)
        else:
            power = "ac"
        if power is None:
            continue
        g = groups.setdefault((power, cond), dict(frames=0, dropped=0, yolo=0, runs=set()))
        n = int(t["frames"])
        g["frames"] += n
        g["dropped"] += round(float(t["drop_rate"])*n)
        g["yolo"] += round(float(t["yolo_per_frame"])*n)
        g["runs"].add(slot)
    out += ["## 電源ごと・方式ごとの間引き率", "",
            "| 電源 | 方式 | 回 | フレーム数（約何秒） | 間引き率 | YOLO回数/フレーム |", "|---|---|---|---:|---:|---:|"]
    for power in ("battery", "ac"):
        for cond in ORDER:
            g = groups.get((power, cond))
            if not g:
                continue
            out.append(f"| {'バッテリー' if power == 'battery' else 'AC'} | `{cond}` | {', '.join(sorted(g['runs']))} | "
                       f"{g['frames']}（{g['frames']/30:.0f}秒） | {pct(g['dropped']/g['frames'])} | {g['yolo']/g['frames']:.3f} |")

    # 2. 回ごとの速さ
    out += ["", "## 回ごとの速さ", "",
            "| 回 | 電源（始め→終わり、残量） | 秒 | 間引き率 | YOLO回/秒 | 処理時間 平均/95% (ms) | 遅れ 95% (s) | 表示までの余裕 中央値 (s) | 結果が間に合わなかったフレーム | 止め方 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for slot, r in sorted(runs.items()):
        note = f"（除外：{EXCLUDE[slot]}）" if slot in EXCLUDE else ""
        out.append(f"| {slot}{note} | {r['power_start']} {r['battery_start']}% → {r['power_end']} {r['battery_end']}% | {r['seconds']} | "
                   f"{pct(float(r['drop_rate']))} | {r['yolo_per_s']} | {r['processing_ms_mean']} / {r['processing_ms_p95']} | "
                   f"{r['backlog_s_p95']} | {r['result_margin_s_median']} | {r['missing_results']} | {r['stop_reason']} |")

    # 3. 得点判定の数（正解なし）
    out += ["", "## 得点判定の数（正解はまだ付けていない。数だけ）", "",
            "| 回 | 判定した数 | v1 成功 | v1m0 成功 | v2 成功 |", "|---|---:|---:|---:|---:|"]
    tot = dict(n=0, v1=0, v1m0=0, v2=0)
    for slot, r in sorted(runs.items()):
        if slot in EXCLUDE or slot in NO_SHOTS:
            continue
        n = int(r["v1m0_attempts"])
        assert n == int(r["v1_attempts"]) == int(r["v2_attempts"]), slot
        out.append(f"| {slot} | {n} | {r['v1_made']} | {r['v1m0_made']} | {r['v2_made']} |")
        tot["n"] += n
        for k in ("v1", "v1m0", "v2"):
            tot[k] += int(r[f"{k}_made"])
    out.append(f"| **合計** | **{tot['n']}** | **{tot['v1']}** | **{tot['v1m0']}** | **{tot['v2']}** |")

    # 4. 判定どうしの食い違い
    agree = read(a.data/"judges_agree.csv")
    out += ["", "## 判定どうしの食い違い（同じシュートで結果が違った数）", "", "| 比べた判定 | 対応したシュート | 結果が違った | 内訳 |", "|---|---:|---:|---|"]
    for x, y in (("v1", "v1m0"), ("v1m0", "v2"), ("v1", "v2")):
        rows = [r for r in agree if r["a"] == x and r["b"] == y and r["slot"] not in EXCLUDE and r["slot"] not in NO_SHOTS]
        matched = sum(int(r["matched"]) for r in rows)
        differ = sum(int(r["differ"]) for r in rows)
        kinds = {}
        for r in rows:
            for d in json.loads(r["differ_detail"]):
                k = f"{x} {d['a']}→{y} {d['b']}（{d['b_reason']}）"
                kinds[k] = kinds.get(k, 0)+1
        only = sum(int(r["only_a"])+int(r["only_b"]) for r in rows)
        out.append(f"| {x} と {y} | {matched}（片方だけ {only}） | {differ} | {'、'.join(f'{k} {v}本' for k, v in sorted(kinds.items())) or '−'} |")

    a.output.write_text("# 12/14 体育館の集計表（summarize.py が作成）\n\n" + "\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
