"""【12/14 撮影後】体育館で残した生映像（raw.mp4）を、全方式に同じように流す（レコードトラッキング、2026-12-10 追加）。

12/08 は方式ごとに撮った場面が違ったので、方式の差を比べられなかった。raw.mp4 を全方式に流せば、
まったく同じシュートで得点判定と追跡を比べられる。録画を流すので、これはリアルタイムの実験ではない
（速さは家の PC・電源での値。体育館のバッテリー駆動での速さは、当日の実行の値を使う）。

  python gym/replay_raw.py results/gym_20261214/B1_roi30_la_*/realtime_* --output results/gym_20261214_replay
  python gym/replay_raw.py <実行フォルダ> --conditions roi30 g template full30 b --output results/gym_20261214_replay

- 正解は元の実行フォルダのもの（shot_labels.csv・shot_excluded.csv）を使う。コピーはせず、
  流し直した各実行に source_run.json（元の場所）を置く。採点は gym/evaluate_judges.py。
- raw.mp4 に書けなかったフレームがある実行（session.json の raw_dropped_frames が空でない）は、
  フレーム番号がずれるので流さない。
- リングの位置は元の実行と同じ値を使う。
- 1回の流し直しは録画と同じ長さかかる（10分の録画×6方式で約60分）。
出力先の中に同じ名前のフォルダがあれば止まる（上書きしない）。
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym.gym_common import CONDITIONS, MIDTERM, command, read_json  # noqa: E402

DEFAULT = ["roi30", "g", "template", "template_roi30", "full30", "b"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path, help="体育館での実行フォルダ（raw.mp4 のあるフォルダ）")
    p.add_argument("--conditions", nargs="+", default=DEFAULT, choices=list(CONDITIONS))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    for run in a.runs:
        run = run.resolve()
        s, cfg = read_json(run/"session.json"), read_json(run/"run_config.json")
        if not (run/"raw.mp4").is_file() or s is None or cfg is None:
            print("raw.mp4 か記録がありません（とばす）:", run); continue
        if s.get("raw_dropped_frames"):
            print(f"raw.mp4 に書けなかったフレームが {len(s['raw_dropped_frames'])} 枚あるので、番号がずれます（とばす）:", run); continue
        rim = ",".join(f"{v:g}" for v in cfg["rim"])
        for cond in a.conditions:
            target = a.output.resolve()/run.parent.name/cond
            if target.exists():
                print("既にあります（とばす、上書きしない）:", target); continue
            cmd = command(cond, target, video=run/"raw.mp4", rim=rim, record_raw=False, no_display=True)
            print("実行:", subprocess.list2cmdline(cmd), flush=True)
            code = subprocess.call(cmd, cwd=MIDTERM)
            new = sorted(target.glob("realtime_*"))
            if code or len(new) != 1:
                print("失敗:", cond, run); continue
            (new[0]/"source_run.json").write_text(json.dumps(dict(source_run=str(run), condition=cond,
                note="labels are read from source_run; raw.mp4 frame k = source frame_id k"), ensure_ascii=False, indent=1), encoding="utf-8")
            done = read_json(new[0]/"session.json") or {}
            print(f"完了: {cond}  フレーム {(done.get('tracking') or {}).get('received')} / 元 {s['tracking']['received']}", flush=True)


if __name__ == "__main__":
    main()
