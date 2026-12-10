"""【2】追跡＋得点判定（シュートの成功・失敗）を、方式を選んで動かす。

  リアルタイムトラッキング＋得点判定: カメラの映像で行う（--camera-index）
  レコードトラッキング＋得点判定    : 録画ファイルで行う（--video）。リアルタイムの実験としては扱わない

追跡は tracking/run_tracking.py と同じ方式から選びます。得点判定は
basketball_tracking_midterm/src/shot.py（ボール中心がリングの高さを上から下へ口の中で通過したか）です。
カメラは三脚で固定し、最初にリングの位置を1回だけ指定します。

  --select-rim        最初のフレームでリングの口を囲むようにドラッグ → Enter
  --rim x1,y1,x2,y2   前回表示された値を使い回す（画面なしの実行ではこちら）
  --shot-margin 0     得点判定の余裕。ボールがリングの枠の外をどこまで横切っても「通過」とみなすか（枠の半幅の何倍か）。
                      省略時は 0.35（12/08までと同じ）。0 で手で囲んだ枠ぴったり

例:
  python shot/run_shot.py --method roi30 --camera-index 0 --select-rim
  python shot/run_shot.py --method template --camera-index 0 --rim 728,128,782,144 --record-raw
  python shot/run_shot.py --method g --video ../編集済み元データ/experiment12_編集.mp4 --rim 600,150,640,160 --no-display

画面には「SHOT MADE／MISS」と累計（made 3 / 5）が出ます。保存先（省略時 results/realtime_shot/ または results/record_shot/ の <方式名>/realtime_<日時>/）には
追跡結果 frames.jsonl に加えて shots.jsonl（判定した1本ごとの開始・終了フレーム、成功/失敗、理由）が入ります。
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lastterm_common import MODES, METHODS, RESULTS, build_command, has_option, method_table, run, tracking_mode


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=list(METHODS), help="追跡方式（--list で説明）")
    p.add_argument("--list", action="store_true", help="方式の一覧を表示")
    p.add_argument("--no-record", action="store_true", help="結果を保存しない（画面表示だけ）")
    a, extra = p.parse_known_args(argv)
    if a.list:
        print(method_table()); return 0
    if not a.method:
        p.error("--method を指定してください（--list で一覧）")
    if not (has_option(extra, "--rim") or "--select-rim" in extra):
        p.error("得点判定にはリングの位置が必要です。--select-rim か --rim x1,y1,x2,y2 を付けてください")
    mode = tracking_mode(extra)
    print(f"種類: {MODES[mode]}＋得点判定", flush=True)
    record = None if a.no_record else RESULTS / f"{mode}_shot" / a.method
    return run(build_command(a.method, extra, record))


if __name__ == "__main__":
    sys.exit(main())
