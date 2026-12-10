"""【12/14 体育館】撮影を始める前の確認（2026-12-10 追加）。何も書き換えない（確認結果を新しいファイルに残すだけ）。

  python gym/preflight.py --camera-index 1

確認すること
  1. 電源：AC/バッテリー、残量、バッテリー節約機能、Windows の電源プラン、GPU のクロック
  2. 保存先の空き容量（raw.mp4 と delayed.mp4 で1時間あたり約5.4GB。12/08 の実測 約0.75MB/秒/本から）
  3. カメラ：指定した番号で 1280x720 が開けるか、5秒間の実測 fps（MJPG を指定）
  4. 重み・設定ファイルがあるか
結果は <保存先>/preflight_<時刻>.json に残します。
"""
import argparse
from datetime import datetime
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym.gym_common import DEFAULT_ROOT, MIDTERM  # noqa: E402

MB_PER_S_PER_VIDEO = 0.75   # 2026-12-08 の delayed.mp4 の実測（0.66〜0.77MB/秒）


def ok(flag):
    return "OK " if flag else "要確認"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera-index", type=int, required=True)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--hours", type=float, default=2.5, help="撮影する予定の時間（容量の確認用）")
    a = p.parse_args()
    sys.path.insert(0, str(MIDTERM))
    from src.common import power_state
    from scripts.research_g import profile_config
    report = dict(time=datetime.now().isoformat(timespec="seconds"))

    pw = power_state()
    scheme = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True, errors="replace").stdout.strip()
    report["power"] = dict(pw, active_scheme=scheme)
    print("1. 電源")
    print(f"   [{ok(pw['battery_percent'] is None or pw['battery_percent'] >= 95)}] 残量 {pw['battery_percent']}%（{pw['source']}）"
          "  ← 満充電（95%以上）で始める")
    print(f"   [{ok(not pw.get('battery_saver'))}] バッテリー節約機能 {pw.get('battery_saver')}  ← オフにする（オンだと処理が遅くなる）")
    print(f"   [情報] 電源プラン: {scheme}")
    print(f"   [情報] GPU: {pw.get('gpu')}")

    a.root.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(a.root).free/1e9
    need_gb = MB_PER_S_PER_VIDEO*2*3600*a.hours/1000
    report["disk"] = dict(root=str(a.root), free_gb=round(free_gb, 1), need_gb_estimate=round(need_gb, 1))
    print("2. 保存先")
    print(f"   [{ok(free_gb > 2*need_gb)}] {a.root} の空き {free_gb:.0f}GB（{a.hours:g}時間の見込み {need_gb:.0f}GB の2倍以上あるか）")

    print("3. カメラ")
    import cv2
    cap = cv2.VideoCapture(a.camera_index, cv2.CAP_DSHOW)
    cam = dict(index=a.camera_index, opened=cap.isOpened())
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720); cap.set(cv2.CAP_PROP_FPS, 30)
        ok_read, frame = cap.read()
        n, t0 = 0, time.perf_counter()
        while time.perf_counter()-t0 < 5:
            if cap.read()[0]:
                n += 1
        fps = n/(time.perf_counter()-t0)
        cam.update(read=ok_read, size=None if frame is None else [frame.shape[1], frame.shape[0]], fps_measured=round(fps, 1))
        snap = a.root/f"preflight_camera{a.camera_index}_{datetime.now():%H%M%S}.jpg"
        if frame is not None:
            cv2.imwrite(str(snap), frame); cam["snapshot"] = str(snap)
        cap.release()
        print(f"   [{ok(cam['size'] == [1280, 720])}] 画像サイズ {cam['size']}")
        print(f"   [{ok(fps >= 27)}] 実測 {fps:.1f}fps（27以上が目安）")
        print(f"   [情報] 1枚保存しました: {cam.get('snapshot')}  ← リングとボールの通り道が映っているか確認")
    else:
        print(f"   [要確認] カメラ {a.camera_index} が開けません。番号を変えるか、ケーブルを挿し直してください")
    report["camera"] = cam

    print("4. 重み・設定")
    cfg = profile_config("f", None)
    weights = [v for k, v in cfg.items() if "weight" in k.lower() and isinstance(v, str)]
    report["config"] = dict(weights=weights)
    print(f"   [情報] 設定の重み: {weights or '（設定内に記載なし。起動時に確認）'}")

    out = a.root/f"preflight_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"\n確認結果を保存しました: {out}")


if __name__ == "__main__":
    main()
