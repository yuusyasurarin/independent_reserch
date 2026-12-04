"""【3】魚眼カメラ1台で撮影する（既定 NV12 1920x1080 60fps）。各フレームのPC受信時刻も保存する。

  python fisheye/record_one.py --serial 2023ABC0001
  python fisheye/record_one.py --index 1 --duration 120
  python fisheye/record_one.py --serial 2023ABC0001 --codec none --duration 30   # 時刻だけ記録（帯域・fpsの確認用）

保存されるもの（results/fisheye/one_<日時>/）
  cam1.mp4（または .avi）    撮影した動画
  cam1_timestamps.csv       1フレーム1行：seq, file_frame（動画内の番号。書けなかったら-1）, host_time_s,
                            host_perf_counter_ns, host_unix_ns, interval_ms, suspected_gap
  session.json              カメラのシリアル番号・実際の形式・実測fps・欠落の疑い・時計の情報
  markers.csv               撮影中に M キーを押した時刻（押したときだけ）
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture_core import add_capture_arguments, record, resolve_devices


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--serial", help="カメラの iSerialNumber（list_cameras.py で確認。推奨）")
    g.add_argument("--index", type=int, help="OpenCVのカメラ番号（挿し直すと変わることがある）")
    p.add_argument("--label", default="cam1", help="保存ファイル名の頭")
    add_capture_arguments(p)
    a = p.parse_args()
    devices = resolve_devices([a.serial] if a.serial else None, [a.index], a.backend)
    record(devices, [a.label], a, "one")


if __name__ == "__main__":
    main()
