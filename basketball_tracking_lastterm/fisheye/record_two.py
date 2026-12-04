"""【3】魚眼カメラ2台で同時に撮影する（三角測量用）。2台に同期機能はないので、各フレームのPC受信時刻を
同じ時計で記録し、後で pair_frames.py で時刻の近いフレーム同士を組にする。

  python fisheye/record_two.py --serials 2023ABC0001 2023ABC0002
  python fisheye/record_two.py --serials 2023ABC0001 2023ABC0002 --duration 300 --codec nvenc
  python fisheye/record_two.py --indices 0 1                    # シリアル番号が読めないときだけ

保存されるもの（results/fisheye/two_<日時>/）
  cam_<シリアル>.mp4 と cam_<シリアル>_timestamps.csv を2台ぶん（列は record_one.py と同じ）
  session.json   2台のシリアル番号・USBコントローラー・実測fps・欠落の疑い・共通の開始時刻 t0
  markers.csv    M キーを押した時刻（フラッシュや拍手の瞬間に押すと、後で2台のずれを目で確認できる）

host_time_s は2台で共通の時計（同じプロセスの QueryPerformanceCounter、開始時刻も共通）なので、そのまま引き算できます。
2台は1台あたり約1.5Gbps使います。別々のUSBコントローラーにつないでください（同じだと警告を出します）。
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture_core import add_capture_arguments, record, resolve_devices


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--serials", nargs=2, metavar=("A", "B"), help="2台の iSerialNumber（推奨）")
    g.add_argument("--indices", nargs=2, type=int, metavar=("A", "B"), help="2台のOpenCVカメラ番号")
    add_capture_arguments(p)
    a = p.parse_args()
    keys = a.serials or a.indices
    if str(keys[0]).upper() == str(keys[1]).upper():
        p.error("2台に同じカメラを指定しています")
    devices = resolve_devices(a.serials, a.indices, a.backend)
    labels = [f"cam_{d['serial']}" if d.get("serial") else f"cam_index{d['index']}" for d in devices]
    controllers = [d.get("usb_controller") for d in devices]
    if None not in controllers and controllers[0] == controllers[1]:
        print("※ 警告: 2台が同じUSBコントローラーにつながっています。フレームが欠ける場合は、別のコントローラーのポートへ挿し替えてください。")
    record(devices, labels, a, "two")


if __name__ == "__main__":
    main()
