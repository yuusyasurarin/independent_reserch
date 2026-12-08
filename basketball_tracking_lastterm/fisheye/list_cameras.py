"""【3】つながっているカメラの番号・名前・iSerialNumber・USBコントローラーを表示する（撮影前に必ず実行）。

  python fisheye/list_cameras.py              # 一覧
  python fisheye/list_cameras.py --probe      # 各カメラを NV12 1920x1080 60fps で3秒開き、実際のfpsを測る
  python fisheye/list_cameras.py --save cameras.json

「番号」は OpenCV（DirectShow）のカメラ番号で、挿し直すと変わることがあります。撮影ではシリアル番号で指定してください。
2台を同時に使うときは「USBコントローラー」が別々になっているか確認します（1台あたり約1.5Gbps使うため、
同じコントローラーに2台だと帯域が足りずフレームが欠けることがあります）。
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uvc_devices import list_video_devices


def probe(index, args):
    from capture_core import open_camera
    try:
        cap, _, actual = open_camera(index, "dshow", args.width, args.height, args.fps, args.fourcc)
    except RuntimeError as e:
        return dict(ok=False, error=str(e))
    try:
        for _ in range(10):
            cap.read()
        n, start = 0, time.perf_counter()
        while time.perf_counter()-start < args.seconds:
            if not cap.read()[0]:  # DirectShow は read() の中で新しいフレームを待つ
                break
            n += 1
        return dict(ok=True, **actual, measured_fps=n/(time.perf_counter()-start))
    finally:
        cap.release()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--probe", action="store_true")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--fps", type=float, default=60.)
    p.add_argument("--fourcc", default="NV12")
    p.add_argument("--seconds", type=float, default=3.)
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    devices = list_video_devices()
    if not devices:
        print("カメラが見つかりません。USBの接続と、他のアプリ（カメラアプリ・Zoomなど）が使っていないか確認してください。")
    controllers = {}
    for d in devices:
        controllers.setdefault(d["usb_controller"], []).append(d["index"])
    for d in devices:
        print(f"番号 {d['index']}: {d['name']}")
        print(f"   シリアル番号 {d['serial'] or '（なし：カメラが iSerialNumber を持たないか、読めません）'}"
              f"   VID {d['vid']} PID {d['pid']}")
        print(f"   USBコントローラー {d['usb_controller'] or '不明'}")
        if a.probe:
            d["probe"] = probe(d["index"], a)
            r = d["probe"]
            print("   試験: " + (f"{r['width']}x{r['height']} {r['fourcc']} 実測 {r['measured_fps']:.1f}fps"
                                   if r["ok"] else r["error"]))
    shared = [v for k, v in controllers.items() if k and len(v) > 1]
    if shared:
        print(f"\n※ 同じUSBコントローラーにつながっているカメラ: {shared}。2台同時に撮るなら、別のコントローラーのポートに挿し替えてください。")
    serials = [d["serial"] for d in devices if d["serial"]]
    if len(serials) != len(set(serials)):
        print("\n※ 同じシリアル番号のカメラが複数あります。シリアル番号では区別できません。")
    if a.save:
        a.save.write_text(json.dumps(devices, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
