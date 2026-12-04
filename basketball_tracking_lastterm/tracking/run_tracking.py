"""【1】追跡（得点判定なし）を、方式を選んで1回動かす。

  リアルタイムトラッキング: 普通のカメラの映像を追跡する（--camera-index）
  レコードトラッキング    : 録画ファイルを追跡する（--video）。カメラと同じ速さで流すが、リアルタイムの実験としては扱わない

中身は basketball_tracking_midterm/scripts/realtime_tracking.py です。方式ごとの引数を
自動で付けるので、ここでは方式名と、カメラ（または録画）・保存の設定だけを指定します。
--method 以外の引数はそのまま realtime_tracking.py に渡ります（--help-all で一覧）。

例:
  python tracking/run_tracking.py --list
  python tracking/run_tracking.py --method roi30 --camera-index 0                     # リアルタイム
  python tracking/run_tracking.py --method g --camera-index 0 --imgsz 704 --duration 60  # リアルタイム
  python tracking/run_tracking.py --method template --video ../編集済み元データ/experiment10_編集.mp4 --no-display  # レコード

保存先（--record）を省略すると、リアルタイムは results/realtime_tracking/<方式名>/、
レコードは results/record_tracking/<方式名>/ の下の realtime_<日時>/ に保存します
（フォルダ名の realtime_ は中間実験のプログラムの命名で、種類は run_config.json の source.kind＝camera/video で区別できます）。
保存したくないときは --no-record を付けます。
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lastterm_common import (MODES, METHODS, REALTIME, RESULTS, build_command, method_table, python_executable, run,
                             tracking_mode)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=list(METHODS), help="追跡方式（--list で説明）")
    p.add_argument("--list", action="store_true", help="方式の一覧と、これまでの実測値を表示")
    p.add_argument("--no-record", action="store_true", help="結果を保存しない（画面表示だけ）")
    p.add_argument("--help-all", action="store_true", help="realtime_tracking.py の全引数を表示")
    a, extra = p.parse_known_args(argv)
    if a.list:
        print(method_table()); return 0
    if a.help_all:
        return run([python_executable(), str(REALTIME), "--help"])
    if not a.method:
        p.error("--method を指定してください（--list で一覧）")
    if any(x in ("--rim", "--select-rim") or x.startswith("--rim=") for x in extra):
        p.error("得点判定つきは shot/run_shot.py を使ってください")
    mode = tracking_mode(extra)
    print(f"種類: {MODES[mode]}", flush=True)
    record = None if a.no_record else RESULTS / f"{mode}_tracking" / a.method
    return run(build_command(a.method, extra, record))


if __name__ == "__main__":
    sys.exit(main())
