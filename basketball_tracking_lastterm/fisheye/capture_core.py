"""魚眼カメラ（UVC）撮影の共通部品：カメラ1台ぶんの受信スレッドと、動画の書き出し。

時刻の取り方
  各フレームについて、新しいフレームを受け取った直後に time.perf_counter_ns()（Windowsでは
  QueryPerformanceCounter、分解能100ns程度）を読む。これが「PCがそのフレームを受け取った時刻」。
  DirectShow（既定）では read() が戻った直後（新しいフレームを待ち、BGRに変換した後）、MSMF では grab() 直後。
  2台版では同じプロセスの同じ時計を使い、開始時刻 t0 も共通なので、2台の時刻をそのまま比べられる。
  あわせて time.time_ns()（UTCの壁時計）も記録する。
  注意：カメラ内部で露光してからUSBで届くまでの遅れ（カメラごとに一定に近いが未測定）は含まれない。
  受信ループが遅れると、DirectShow は最新の1枚だけを残すので、間のフレームが失われる。
  そのため、前のフレームとの間隔が 1.5 フレーム分を超えたら suspected_gap=1 として記録する。

動画の書き出し
  受信スレッドは画像をキューに入れるだけで、圧縮は別スレッドで行う（受信時刻が圧縮の重さで遅れないように）。
  キューがあふれたフレームは動画に書かず、timestamps.csv の file_frame を -1 にする。
  動画の k 番目のフレームの受信時刻は、timestamps.csv の file_frame==k の行を見る
  （動画のfps表示は名目値で、実際の時刻は必ずCSVを使う）。
"""
from __future__ import annotations

import csv
import ctypes
import json
from pathlib import Path
import queue
import shutil
import statistics
import subprocess
import sys
import threading
import time

import cv2

CODECS = ("auto", "nvenc", "x264", "mjpg", "none")
BACKENDS = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}


def fourcc_text(value):
    v = int(value)
    return "".join(chr((v >> 8*k) & 0xFF) for k in range(4)) if v > 0 else "?"


def clock_info():
    freq = ctypes.c_int64()
    if sys.platform == "win32":
        ctypes.windll.kernel32.QueryPerformanceFrequency(ctypes.byref(freq))
    # perf_counter と UTC の対応（何回か読んで、間の時間が最短の組を使う）
    best = None
    for _ in range(20):
        a = time.perf_counter_ns(); w = time.time_ns(); b = time.perf_counter_ns()
        if best is None or b-a < best[0]:
            best = (b-a, (a+b)//2, w)
    info = time.get_clock_info("perf_counter")
    return dict(perf_counter=dict(implementation=info.implementation, resolution_s=info.resolution),
                qpc_frequency_hz=freq.value or None,
                perf_counter_ns_at_unix=dict(perf_counter_ns=best[1], unix_ns=best[2], read_window_ns=best[0]))


def ffmpeg_path():
    return shutil.which("ffmpeg")


def has_nvenc(ffmpeg):
    try:
        out = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=10).stdout
        return "h264_nvenc" in out
    except Exception:  # noqa: BLE001
        return False


def resolve_codec(codec):
    if codec != "auto":
        if codec in ("nvenc", "x264") and not ffmpeg_path():
            raise RuntimeError("ffmpeg が見つかりません。README の手順で ffmpeg を入れるか、--codec mjpg を使ってください")
        return codec
    ff = ffmpeg_path()
    if ff and has_nvenc(ff):
        return "nvenc"
    if ff:
        return "x264"
    return "mjpg"


class VideoSink:
    """別スレッドで動画に書き出す。put() はキューが満杯なら False を返す（そのフレームは書かない）。"""

    def __init__(self, path_stem: Path, codec, width, height, fps, capacity, quality):
        self.codec, self.width, self.height = codec, width, height
        self.queue = queue.Queue(maxsize=capacity)
        self.written = self.dropped = 0
        self.error = None
        self.proc = self.writer = None
        if codec in ("nvenc", "x264"):
            self.path = path_stem.with_suffix(".mp4")
            enc = (["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", str(quality), "-b:v", "0"] if codec == "nvenc"
                   else ["-c:v", "libx264", "-preset", "ultrafast", "-crf", str(quality)])
            cmd = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s", f"{width}x{height}", "-framerate", f"{fps:g}", "-i", "-", *enc, "-pix_fmt", "yuv420p", str(self.path)]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        elif codec == "mjpg":
            self.path = path_stem.with_suffix(".avi")
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
            if not self.writer.isOpened():
                raise RuntimeError("OpenCV の MJPG 書き出しを開けません")
        elif codec == "none":
            self.path = None
        else:
            raise ValueError(codec)
        self.thread = threading.Thread(target=self._loop, name=f"write-{path_stem.name}", daemon=True)
        self.thread.start()

    def put(self, frame):
        if self.codec == "none":
            return False
        try:
            self.queue.put_nowait(frame)
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def _loop(self):
        try:
            while True:
                frame = self.queue.get()
                if frame is None:
                    break
                if frame.shape[1] != self.width or frame.shape[0] != self.height:
                    frame = cv2.resize(frame, (self.width, self.height))
                if self.proc is not None:
                    self.proc.stdin.write(frame.tobytes())
                elif self.writer is not None:
                    self.writer.write(frame)
                self.written += 1
        except Exception as e:  # noqa: BLE001
            self.error = e
            while True:  # 受信側が止まらないよう、残りは捨てる
                try:
                    if self.queue.get_nowait() is None:
                        break
                except queue.Empty:
                    time.sleep(.01)

    def close(self):
        self.queue.put(None)
        self.thread.join()
        if self.proc is not None:
            self.proc.stdin.close()
            err = self.proc.stderr.read().decode(errors="replace")
            if self.proc.wait() != 0 and not self.error:
                self.error = RuntimeError("ffmpeg error: " + err[-500:])
        if self.writer is not None:
            self.writer.release()


def open_camera(index, backend, width, height, fps, fourcc):
    cap = cv2.VideoCapture(index, BACKENDS[backend])
    if not cap.isOpened():
        raise RuntimeError(f"カメラ {index}（{backend}）を開けません。他のアプリが使っていないか確認してください")
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    ok, frame = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError(f"カメラ {index} から画像を取得できません（{width}x{height}@{fps:g} {fourcc}）")
    actual = dict(width=frame.shape[1], height=frame.shape[0], reported_fps=cap.get(cv2.CAP_PROP_FPS),
                  fourcc=fourcc_text(cap.get(cv2.CAP_PROP_FOURCC)))
    return cap, frame, actual


class CameraStream:
    """1台ぶん。start() で受信スレッドが動き、各フレームの受信時刻を CSV に書く。"""

    def __init__(self, label, device, args, output_dir: Path, t0_ns):
        self.label, self.device, self.t0_ns, self.fps = label, device, t0_ns, args.fps
        self.wait_in_grab = args.backend == "msmf"
        self.cap, first, self.actual = open_camera(device["index"], args.backend, args.width, args.height, args.fps, args.fourcc)
        self.sink = VideoSink(output_dir/label, args.codec, self.actual["width"], self.actual["height"], args.fps,
                              args.queue_frames, args.quality)
        self.csv_file = (output_dir/f"{label}_timestamps.csv").open("w", encoding="utf-8", newline="")
        self.csv = csv.writer(self.csv_file)
        self.csv.writerow(["seq", "file_frame", "host_time_s", "host_perf_counter_ns", "host_unix_ns",
                           "interval_ms", "suspected_gap"])
        self.latest = first
        self.frames = self.gaps = self.queued = 0
        self.intervals = []
        self.error = None
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._loop, name=f"capture-{label}", daemon=True)
        self.first_ns = self.last_ns = None

    def start(self):
        self.thread.start()

    def _loop(self):
        prev = None
        gap_ns = 1.5e9/self.fps
        try:
            while not self.stop_event.is_set():
                if self.wait_in_grab:
                    ok = self.cap.grab()
                    t, w = time.perf_counter_ns(), time.time_ns()
                    ok, frame = self.cap.retrieve() if ok else (False, None)
                else:
                    # DirectShow は grab() がすぐ戻り、retrieve() の中で新しいフレームを待つ（OpenCV 4.10）。
                    # そのため read() が戻った直後を受信時刻とする（色変換の数msが一定に加わる）。
                    ok, frame = self.cap.read()
                    t, w = time.perf_counter_ns(), time.time_ns()
                if not ok:
                    raise RuntimeError(f"{self.label}: カメラから画像が来なくなりました")
                # 書き出しは順番どおりなので、キューに入った順番がそのまま動画内のフレーム番号になる
                if self.sink.put(frame):
                    file_frame = self.queued; self.queued += 1
                else:
                    file_frame = -1
                interval = (t-prev)/1e6 if prev is not None else None
                gap = int(prev is not None and t-prev > gap_ns)
                self.gaps += gap
                if interval is not None:
                    self.intervals.append(interval)
                self.csv.writerow([self.frames, file_frame, f"{(t-self.t0_ns)/1e9:.9f}", t, w,
                                   f"{interval:.3f}" if interval is not None else "", gap])
                if self.frames % 120 == 0:
                    self.csv_file.flush()
                if self.first_ns is None:
                    self.first_ns = t
                self.last_ns = prev = t
                self.frames += 1
                self.latest = frame
        except Exception as e:  # noqa: BLE001
            self.error = e

    def measured_fps(self):
        if not self.first_ns or self.frames < 2:
            return None
        return (self.frames-1)/((self.last_ns-self.first_ns)/1e9)

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=5)
        self.cap.release()
        self.sink.close()
        self.csv_file.close()

    def summary(self):
        iv = sorted(self.intervals)
        q = lambda p: iv[min(len(iv)-1, int(p*(len(iv)-1)))] if iv else None
        return dict(device=self.device, actual=self.actual, frames=self.frames, written=self.sink.written,
                    dropped_by_writer_queue=self.sink.dropped, measured_fps=self.measured_fps(),
                    interval_ms=dict(median=statistics.median(iv) if iv else None, p95=q(.95), p99=q(.99), max=iv[-1] if iv else None),
                    suspected_gaps=self.gaps, video=str(self.sink.path) if self.sink.path else None,
                    timestamps=f"{self.label}_timestamps.csv",
                    errors=[str(e) for e in (self.error, self.sink.error) if e])


def add_capture_arguments(p):
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--fps", type=float, default=60.)
    p.add_argument("--fourcc", default="NV12", help="カメラに要求する画素形式（既定 NV12。空文字でカメラ任せ）")
    p.add_argument("--backend", choices=list(BACKENDS), default="dshow",
                   help="OpenCVの入力方式。シリアル番号での指定は dshow のみ")
    p.add_argument("--codec", choices=CODECS, default="auto",
                   help="auto: ffmpeg+NVENC → ffmpeg+x264 → OpenCV MJPG の順で使えるもの。none: 動画を保存せず時刻だけ")
    p.add_argument("--quality", type=int, default=20, help="nvenc の -cq / x264 の -crf（小さいほど高画質・大容量）")
    p.add_argument("--queue-frames", type=int, default=90, help="書き出し待ちに貯める最大フレーム数（1080pで1枚約6MB）")
    p.add_argument("--duration", type=float, default=0., help="指定秒数で自動終了（0は Q/Esc で終了）")
    p.add_argument("--output", type=Path, help="保存先フォルダ（省略時 results/fisheye/<種類>_<日時>）")
    p.add_argument("--preview-width", type=int, default=640)
    p.add_argument("--no-preview", action="store_true")


def resolve_devices(serials, indices, backend):
    """シリアル番号（推奨）か番号から、デバイス情報のリストを作る。"""
    from uvc_devices import find_by_serial, list_video_devices
    if serials:
        if backend != "dshow":
            raise SystemExit("シリアル番号での指定は --backend dshow のときだけ使えます")
        devices = list_video_devices()
        return [find_by_serial(s, devices) for s in serials]
    try:
        known = {d["index"]: d for d in list_video_devices()} if backend == "dshow" else {}
    except OSError:
        known = {}
    return [known.get(i, dict(index=i, name=None, serial=None, note="番号で指定（シリアル番号は未確認）")) for i in indices]


def record(devices, labels, args, kind):
    from datetime import datetime
    args.codec = resolve_codec(args.codec)
    out = (args.output or Path(__file__).resolve().parents[1]/"results"/"fisheye"/f"{kind}_{datetime.now():%Y%m%d_%H%M%S}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    clock = clock_info()
    t0 = time.perf_counter_ns()
    streams = []
    try:
        for d, label in zip(devices, labels):
            streams.append(CameraStream(label, d, args, out, t0))
    except Exception:
        for s in streams:
            s.close()
        raise
    for s in streams:
        s.start()
    markers = []
    print(f"録画中: {out}  （書き出し: {args.codec}）")
    for s in streams:
        a = s.actual
        print(f"  {s.label}: 番号 {s.device['index']}  シリアル {s.device.get('serial')}  "
              f"{a['width']}x{a['height']} {a['fourcc']} 申告{a['reported_fps']:.1f}fps")
        if (a["width"], a["height"]) != (args.width, args.height) or (args.fourcc and a["fourcc"] != args.fourcc):
            print(f"  ※ {s.label} は要求（{args.width}x{args.height} {args.fourcc}）と違う形式で動いています")
    print("M: マーカー（拍手・フラッシュの瞬間）  Q/Esc: 終了")
    title = f"Fisheye recorder ({kind})"
    last_status = time.perf_counter()
    try:
        while True:
            if any(s.error or s.sink.error for s in streams):
                break
            elapsed = (time.perf_counter_ns()-t0)/1e9
            if args.duration and elapsed >= args.duration:
                break
            key = 255
            if not args.no_preview:
                tiles = []
                for s in streams:
                    img = s.latest
                    h = round(args.preview_width*img.shape[0]/img.shape[1])
                    tile = cv2.resize(img, (args.preview_width, h))
                    fps = s.measured_fps()
                    cv2.putText(tile, f"{s.label} {fps or 0:.1f}fps gaps {s.gaps} drop {s.sink.dropped}",
                                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 255), 2)
                    tiles.append(tile)
                canvas = cv2.hconcat(tiles) if len(tiles) > 1 else tiles[0]
                cv2.putText(canvas, f"REC {elapsed:7.1f}s  markers {len(markers)}", (8, canvas.shape[0]-10),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2)
                cv2.imshow(title, canvas)
                key = cv2.waitKey(66) & 0xFF  # 約15回/秒。プレビューは録画より軽くしておく
            else:
                time.sleep(.1)
            if time.perf_counter()-last_status > 5:
                last_status = time.perf_counter()
                print(f"  {elapsed:7.1f}s  " + "  ".join(
                    f"{s.label}: {s.frames}枚 {s.measured_fps() or 0:.1f}fps 欠落疑い{s.gaps} 書き出し待ち{s.sink.queue.qsize()} 捨て{s.sink.dropped}"
                    for s in streams), flush=True)
            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                t = time.perf_counter_ns()
                markers.append(dict(host_time_s=(t-t0)/1e9, host_perf_counter_ns=t, **{s.label+"_seq": s.frames for s in streams}))
                print("マーカー", len(markers), markers[-1], flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        for s in streams:
            s.close()
        cv2.destroyAllWindows()
    session = dict(kind=kind, output=str(out), t0_perf_counter_ns=t0, clock=clock,
                   requested=dict(width=args.width, height=args.height, fps=args.fps, fourcc=args.fourcc, backend=args.backend),
                   codec=args.codec, quality=args.quality, cameras={s.label: s.summary() for s in streams}, markers=markers,
                   elapsed_s=(time.perf_counter_ns()-t0)/1e9,
                   time_basis=("host_time_s = (perf_counter_ns right after the new frame was received: after read() on DSHOW, which waits for the frame and converts it to BGR; after grab() on MSMF - t0) / 1e9, shared by all cameras "
                               "in this session. Camera exposure-to-USB latency is not included. Use timestamps.csv, not the "
                               "nominal video fps, for the time of each video frame (file_frame)."),
                   command=sys.argv)
    controllers = {s.label: s.device.get("usb_controller") for s in streams}
    if len(streams) > 1 and len(set(controllers.values())) < len(streams) and None not in controllers.values():
        session["warning"] = "複数のカメラが同じUSBコントローラーにつながっていました（帯域不足でフレームが欠ける可能性）"
    (out/"session.json").write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")
    if markers:
        with (out/"markers.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(markers[0]))
            w.writeheader(); w.writerows(markers)
    print(f"保存先: {out}")
    for label, c in session["cameras"].items():
        print(f"  {label}: {c['frames']}枚 実測{c['measured_fps'] or 0:.2f}fps 間隔中央値{c['interval_ms']['median'] or 0:.2f}ms "
              f"最大{c['interval_ms']['max'] or 0:.1f}ms 欠落疑い{c['suspected_gaps']} 動画{c['written']}枚 書き出しで捨てた{c['dropped_by_writer_queue']}")
    if session.get("warning"):
        print("※", session["warning"])
    errors = [e for c in session["cameras"].values() for e in c["errors"]]
    if errors:
        raise SystemExit("エラー: " + "; ".join(errors))
    return out
