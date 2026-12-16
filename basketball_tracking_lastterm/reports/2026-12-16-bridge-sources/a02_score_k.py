"""追加の正解（K のフレーム766枚、labels_k.csv）で、LK・速度の予測の位置をそのまま表示したときの正しさを数える
（2026-12-16 追加。決まりは PROTOCOL.md の追記）。

  python a02_score_k.py --output a02_score_k_20261216     （既にあれば止まる）：score_k.json、tables_k.md

方式ごとに、追加分の中で自分が K だったフレームについて
  visible／absent／unknown の内訳、visible での中心の一致率・TSR@0.5・中心の距離の中央値、absent で出した余計な枠の数
を出す。参考として、800フレームの正解で K だったフレーム（数は少ない）も同じ形で別の行に出す。検定はしない。
選び方が方式の出力で決まっているので、これは「K のときの正しさ」で、方式全体の正しさではない。
"""
import argparse
import json
from pathlib import Path
import random
import statistics as st
import sys

HERE = Path(__file__).resolve().parent
BOX_EVAL = HERE.parent / "2026-12-14-gym" / "box_eval"
sys.path.insert(0, str(BOX_EVAL))
sys.path.insert(0, str(HERE))
from a02_score import METHODS, NOTE, read  # noqa: E402
from evaluate_boxes import boot_ci, judge, read_labels  # noqa: E402

SEED = 20261216


def count(rows, gt, frames, rng):
    ks = [k for k in frames if rows[k]["cat"] == "K"]
    st_ = {s: [k for k in ks if gt[k][0] == s] for s in ("visible", "absent", "unknown")}
    js = [judge(rows[k]["final_box"], gt[k][1]) for k in st_["visible"]]
    d = [j["dist"] for j in js if j["dist"] is not None]
    by = {}
    for src in ("LK", "motion_prediction"):
        v = [k for k in st_["visible"] if rows[k]["online_source"] == src]
        jj = [judge(rows[k]["final_box"], gt[k][1]) for k in v]
        by[src] = dict(n_visible=len(v), hit=(sum(j["hit"] for j in jj) / len(jj)) if jj else None,
                       n_absent=sum(rows[k]["online_source"] == src for k in st_["absent"]))
    return dict(n=len(ks), visible=len(st_["visible"]), absent=len(st_["absent"]), unknown=len(st_["unknown"]),
                hit=(sum(j["hit"] for j in js) / len(js)) if js else None,
                hit_ci=boot_ci([j["hit"] for j in js], rng),
                tsr=(sum(j["tsr"] for j in js) / len(js)) if js else None,
                dist_median=st.median(d) if d else None, by_source=by,
                misses=[dict(frame=k, dist=None if j["dist"] is None else round(j["dist"], 1))
                        for k, j in zip(st_["visible"], js) if not j["hit"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists():
        sys.exit(f"{a.output} が既にあります。上書きしません")
    sys.stdout.reconfigure(encoding="utf-8")
    gt_k = read_labels(HERE / "labels_k.csv")
    gt_800 = read_labels(BOX_EVAL / "labels_user.csv")
    assert not set(gt_k) & set(gt_800)
    rng = random.Random(SEED)
    out = {"labels_k": {s: sum(v[0] == s for v in gt_k.values()) for s in ("visible", "absent", "unknown")}, "methods": {}}
    for m in METHODS:
        rows = read(m, HERE / "a02_replay_20261216")
        out["methods"][m] = dict(added=count(rows, gt_k, sorted(gt_k), rng), labels_800=count(rows, gt_800, sorted(gt_800), rng))
    a.output.mkdir(parents=True)
    (a.output / "score_k.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    t = tables(out)
    (a.output / "tables_k.md").write_text(t, encoding="utf-8")
    print(t)


def p(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def tables(out):
    L = out["labels_k"]
    t = ["## 追加の正解での採点：LK・速度の予測の位置をそのまま表示したフレーム（K）（a02_score_k.py が出力）", "",
         f"追加の正解：visible {L['visible']}、absent {L['absent']}、unknown {L['unknown']}。", "",
         "| 方式 | 正解 | K のフレーム | visible | absent（余計な枠） | unknown | visible での中心の一致率 [95%区間] | TSR@0.5 | 中心の距離 中央値 | visible の LK／予測（一致率） |",
         "|---|---|---:|---:|---:|---:|---|---:|---:|---|"]
    for m, r in out["methods"].items():
        for key, label in (("added", "追加"), ("labels_800", "800枚（参考）")):
            c = r[key]
            ci = "" if c["hit_ci"][0] is None else f" [{100 * c['hit_ci'][0]:.0f}, {100 * c['hit_ci'][1]:.0f}]"
            d = "—" if c["dist_median"] is None else f"{c['dist_median']:.1f} px"
            b = c["by_source"]
            t.append(f"| `{m}`{'（' + NOTE[m] + '）' if m in NOTE else ''} | {label} | {c['n']} | {c['visible']} | {c['absent']} | {c['unknown']} "
                     f"| {p(c['hit'])}{ci} | {p(c['tsr'])} | {d} "
                     f"| {b['LK']['n_visible']}（{p(b['LK']['hit'])}）／{b['motion_prediction']['n_visible']}（{p(b['motion_prediction']['hit'])}） |")
    return "\n".join(t) + "\n"


if __name__ == "__main__":
    main()
