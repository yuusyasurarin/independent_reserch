"""12/14 体育館の記録を、回ごと・1分ごとに集計する（2026-12-14 作成）。

results/ の下は読むだけ。書き出しは --output のフォルダ（既にあれば止まる）だけ。

  python reports/2026-12-14-gym/collect_runs.py results/gym_20261214 --output reports/2026-12-14-gym/data

出力
  runs.csv / runs.json   回ごとの速さ・電源・判定の数・記録の欠け
  minutes.csv            1分ごとの間引き率・YOLO回数・ボールの枠が出ていた割合
  tens.csv               10秒ごとの間引き率（電源をつないだ時刻の推定に使う）
  judges_agree.csv       v1・v1m0・v2 の判定どうしの食い違い（正解は使わない）
  replay_check.json      frames.jsonl に判定をかけ直した結果が、当日の記録と一致するか

ここに出る「ボールの枠が出ていた割合」は、追跡の正しさ（精度）ではない。正解の枠がないので精度は測っていない。
"""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gym.gym_common import read_json, run_dirs  # noqa: E402
from v2.shot_v2 import ShotJudge, ShotJudgeV2  # noqa: E402

JUDGES = {
    "v1": lambda rim, fps: ShotJudge(rim, fps),
    "v1m0": lambda rim, fps: ShotJudge(rim, fps, margin_halfwidths=0.),
    "v2": lambda rim, fps: ShotJudgeV2(rim, fps),
}


def frames(run):
    with (run/"frames.jsonl").open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def logged(run, name):
    p = run/f"shots_{name}.jsonl"
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()] if p.is_file() else None


def bins(rows, width_s):
    out = {}
    for r in rows:
        k = int(r["capture_s"]//width_s)
        b = out.setdefault(k, dict(frames=0, processed=0, yolo=0, bbox=0))
        b["frames"] += 1
        b["processed"] += bool(r.get("processed"))
        b["yolo"] += bool(r.get("yolo_executed"))
        b["bbox"] += r.get("bbox") is not None
    return out


def agree(a, b, tol=15):
    """同じシュート（区間が重なる）どうしを対応させ、結果の違いを数える。"""
    used, pairs = set(), []
    for i, e in enumerate(a):
        for j, f in enumerate(b):
            if j in used:
                continue
            if f["start_frame"]-tol <= e["frame_id"] and e["start_frame"]-tol <= f["frame_id"]:
                used.add(j); pairs.append((i, j)); break
    differ = [(a[i], b[j]) for i, j in pairs if a[i]["result"] != b[j]["result"]]
    return dict(n_a=len(a), n_b=len(b), matched=len(pairs), only_a=len(a)-len(pairs), only_b=len(b)-len(pairs), differ=len(differ),
                differ_detail=[dict(frame=x["frame_id"], a=x["result"], a_reason=x["reason"], b=y["result"], b_reason=y["reason"],
                                    descent=y.get("descent_rimw_per_frame")) for x, y in differ])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        sys.exit(f"{a.output} が既にあります。上書きしません")
    runs, minutes, tens, agrees, replay_check = [], [], [], [], []
    for run in run_dirs(a.root):
        s, cfg = read_json(run/"session.json"), read_json(run/"run_config.json")
        slot = run.parent.name
        rows = frames(run)
        t, pw = s["tracking"], s.get("power") or {}
        st, en = pw.get("start") or {}, pw.get("end") or {}
        secs = s["session_seconds"]
        caps = [r["capture_s"] for r in rows]
        gaps = [y-x for x, y in zip(caps, caps[1:])]
        shots = (s.get("shots") or {}).get("judges") or {}
        rim = cfg.get("rim")
        fps_judge = 30.
        runs.append(dict(
            slot=slot, run=str(run), condition=slot.split("_", 1)[1].rsplit("_", 1)[0], method=cfg.get("method"),
            load_aware=s.get("load_aware"), camera_index=cfg["args"].get("camera_index"), rim=",".join(f"{v:g}" for v in rim) if rim else "",
            stop_reason=s.get("stop_reason"), complete=s.get("complete"), seconds=round(secs, 1),
            captured=s["captured"], capture_fps=round(s["captured"]/secs, 2), frame_gap_median_ms=round(1000*statistics.median(gaps), 1) if gaps else None,
            displayed=s["displayed"], frames_jsonl=len(rows), raw_recorded=s.get("raw_recorded"), raw_dropped=len(s.get("raw_dropped_frames") or []),
            drop_rate=round(t["dropped"]/max(1, t["received"]), 4), yolo_calls=t["yolo_calls"], yolo_per_s=round(t["yolo_calls"]/secs, 2),
            yolo_skipped_load=t.get("yolo_skipped_load"), processing_ms_mean=round(t["processing_ms"]["mean"], 1),
            processing_ms_p95=round(t["processing_ms"]["p95"], 1), backlog_s_mean=round(t["backlog_s"]["mean"], 3),
            backlog_s_p95=round(t["backlog_s"]["p95"], 3), result_margin_s_median=round(s["result_margin_s"]["median"], 3),
            missing_results=s.get("missing_results"), bbox_ratio=round(sum(r["bbox"] is not None for r in rows)/max(1, len(rows)), 4),
            power_start=st.get("source"), battery_start=st.get("battery_percent"), gpu_pstate_start=(st.get("gpu") or {}).get("pstate"),
            gpu_clock_start=(st.get("gpu") or {}).get("clock_mhz"), power_end=en.get("source"), battery_end=en.get("battery_percent"),
            gpu_pstate_end=(en.get("gpu") or {}).get("pstate"), gpu_clock_end=(en.get("gpu") or {}).get("clock_mhz"),
            battery_saver=st.get("battery_saver"),
            **{f"{n}_attempts": shots.get(n, {}).get("attempts") for n in JUDGES}, **{f"{n}_made": shots.get(n, {}).get("made") for n in JUDGES},
            live_made=(s.get("live_labels") or {}).get("made"), live_miss=(s.get("live_labels") or {}).get("miss"),
            live_exclude=(s.get("live_labels") or {}).get("exclude")))
        for width, out in ((60, minutes), (10, tens)):
            for k, b in sorted(bins(rows, width).items()):
                out.append(dict(slot=slot, start_s=k*width, frames=b["frames"], drop_rate=round(1-b["processed"]/b["frames"], 4),
                                yolo_per_frame=round(b["yolo"]/b["frames"], 4), bbox_ratio=round(b["bbox"]/b["frames"], 4)))
        logs = {n: logged(run, n) for n in JUDGES}
        if rim:
            for n, make in JUDGES.items():
                j = make(rim, fps_judge)
                for r in rows:
                    bb = r["bbox"]
                    j.update(r["frame_id"], None if bb is None else ((bb[0]+bb[2])/2, (bb[1]+bb[3])/2))
                key = lambda e: (e["start_frame"], e["frame_id"], e["result"])
                replay_check.append(dict(slot=slot, judge=n, replayed=len(j.events), logged=None if logs[n] is None else len(logs[n]),
                                         same=None if logs[n] is None else [key(e) for e in j.events] == [key(e) for e in logs[n]]))
            for x, y in (("v1", "v1m0"), ("v1m0", "v2"), ("v1", "v2")):
                if logs[x] is not None and logs[y] is not None:
                    r = agree(logs[x], logs[y])
                    agrees.append(dict(slot=slot, a=x, b=y, **{k: v for k, v in r.items() if k != "differ_detail"},
                                       differ_detail=json.dumps(r["differ_detail"], ensure_ascii=False)))
    a.output.mkdir(parents=True)

    def write_csv(name, rows):
        if not rows:
            return
        with (a.output/name).open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    write_csv("runs.csv", runs); write_csv("minutes.csv", minutes); write_csv("tens.csv", tens); write_csv("judges_agree.csv", agrees)
    (a.output/"runs.json").write_text(json.dumps(dict(root=str(a.root), runs=runs), ensure_ascii=False, indent=1), encoding="utf-8")
    (a.output/"replay_check.json").write_text(json.dumps(replay_check, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(runs)} 回を集計しました: {a.output}")
    bad = [(c["slot"], c["judge"]) for c in replay_check if c["same"] is False]
    print("判定のかけ直しが当日の記録と一致しない回:", bad or "なし")


if __name__ == "__main__":
    main()
