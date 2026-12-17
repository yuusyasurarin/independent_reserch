"""生映像だけを撮る（追跡・得点判定はしない）。2026-12-17 追加。

ネットの中／外の分類（results/net_cls）を確かめるためのシュートを集める撮影用。撮影の場では追跡を動かさないので、
計算の負担がなく、バッテリーでも raw.mp4 のフレームが欠けにくい。追跡（得点判定に使う位置）は、帰ってから
gym/replay_raw.py で raw.mp4 を流し直して作る。

  python gym/record_raw.py --camera-index 1 --select-rim --record results/gym_YYYYMMDD/S01
  python gym/record_raw.py --camera-index 1 --rim 653,263,699,274 --record results/gym_YYYYMMDD/S02 --duration 600

保存するもの（<--record>/realtime_<UTC時刻>/。realtime_v2.py の --record-raw と同じ名前・形式）
  raw.mp4            何も描いていないカメラ映像。k 番目のフレーム = frame_id k（raw_dropped_frames が空のとき）
  live_labels.csv    画面で M（成功）・X（失敗）・E（採点から外す区間の始まり/終わり）を押したときのフレーム番号
                     （frame,result,wall_s）。v2/label_shots_v2.py で N/P を押すと、その位置へ移動できる（目印のみ。
                     正解は label_shots_v2.py で付ける）
  run_config.json    リングの位置（rim と args.rim）、カメラの設定、環境、電源、コマンド
  session.json       撮った枚数、raw.mp4 に書けなかったフレーム番号（raw_dropped_frames）、M/X/E の回数、
                     実測の fps、電源（開始・終了）。30 秒ごとに書き直すので、途中で止まっても残る
  capture_times.csv  各フレームを受け取った時刻（frame,capture_s）。カメラ側でフレームが抜けていないかの確認用

画面（表示だけ。raw.mp4 には描かない）: リングの枠、経過時間、撮った枚数、書けなかった枚数、M/X/E の回数、
電池残量（60 秒ごと）。fps が 28 を下回る、または書けないフレームが出たら赤字で知らせる。

操作: M 成功 / X 失敗 / E 除外区間の始まり・終わり / Q・Esc 終了（Ctrl+C でも保存してから終わる）
押したときに画面に出ているフレームの番号を残す（表示の遅れはないので、ほぼその瞬間）。

後の流れ:
  1. python v2/label_shots_v2.py <実行フォルダ>                         正解を付ける（shot_labels.csv）
  2. python gym/replay_raw.py <実行フォルダ> --conditions g --output ...  追跡を作る（位置・得点判定）
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import signal
import sys
import threading
import time
import traceback

LASTTERM = Path(__file__).resolve().parents[1]
MIDTERM = LASTTERM.parent/"basketball_tracking_midterm"
sys.path.insert(0, str(MIDTERM)); sys.path.insert(0, str(LASTTERM))
from src.common import environment, power_state, resolve, save_json  # noqa: E402
from scripts.realtime_tracking import CameraSource, RecordingWriter, parse_rim, select_rim  # noqa: E402

RUNNER = "basketball_tracking_lastterm/gym/record_raw.py"
WINDOW = "record_raw (M made / X miss / E exclude / Q quit)"
LIVE_KEYS = {ord("m"): "made", ord("M"): "made", ord("x"): "miss", ord("X"): "miss", ord("e"): "exclude", ord("E"): "exclude"}


class RawWriter(RecordingWriter):
    """raw.mp4 用（realtime_v2.py の RawWriter と同じ）。キューがあふれて書けなかったフレーム番号を覚えておく。"""
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.dropped_frames = []

    def put_seq(self, seq, image):
        before = self.dropped
        self.put(image, None, None)
        if self.dropped > before:
            self.dropped_frames.append(seq)


def run(args):
    import cv2
    clock = time.perf_counter
    source = CameraSource(args.camera_index, args.width, args.height, args.fps)
    fps, width, height = source.fps, source.width, source.height
    rim = parse_rim(args.rim) if args.rim else None
    if args.select_rim:
        rim = select_rim(source)
    rim_text = ",".join(f"{v:g}" for v in rim) if rim else None
    power_start = power_state()
    output = resolve(args.record)/f"realtime_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    output.mkdir(parents=True, exist_ok=False)
    writer = RawWriter(output/"raw.mp4", fps, (width, height), capacity=300, raw=True)
    livelog = (output/"live_labels.csv").open("w", encoding="utf-8", newline=""); livelog.write("frame,result,wall_s\n"); livelog.flush()
    timelog = (output/"capture_times.csv").open("w", encoding="utf-8", newline=""); timelog.write("frame,capture_s\n")
    args_saved = dict(vars(args), rim=rim_text, record_raw=True, select_rim=False)   # 流し直しや採点は args.rim の文字列を読む
    save_json(output/"run_config.json", dict(
        args=args_saved, source=source.info, rim=rim, runner=RUNNER, tracking=None, environment=environment(),
        power_at_start=power_start, command=sys.argv,
        notes="Raw recording only: no tracking or shot judgement at capture time. Make positions later with gym/replay_raw.py. "
              "raw.mp4 frame k = frame_id k when session.json raw_dropped_frames is empty."))

    latest = dict(seq=None, frame=None); lock = threading.Lock()
    stop = threading.Event(); errors = []; captured = [0]
    session_start = clock()

    def capture_loop():
        seq = 0
        try:
            while not stop.is_set():
                ok, frame = source.read()
                if not ok:
                    errors.append("カメラからフレームが来なくなりました"); break
                t = clock()-session_start
                writer.put_seq(seq, frame)
                timelog.write(f"{seq},{t:.4f}\n")
                with lock:
                    latest["seq"], latest["frame"] = seq, frame
                seq += 1; captured[0] = seq
        except Exception:
            errors.append(traceback.format_exc())
        finally:
            stop.set()

    live_count = dict(made=0, miss=0, exclude=0); live_note = None; stop_reason = "running"
    battery = power_start.get("battery_percent"); last_power = clock(); last_checkpoint = clock()

    def summary(final):
        secs = clock()-session_start
        return dict(complete=final, stop_reason=stop_reason if final else "running (checkpoint)", session_seconds=secs,
                    captured=captured[0], measured_fps=captured[0]/secs if secs > 0 else None,
                    raw_recorded=writer.written, raw_recording_dropped=writer.dropped, raw_dropped_frames=list(writer.dropped_frames),
                    live_labels=dict(live_count), rim=rim,
                    tracking=dict(received=captured[0], note="no tracking at capture time (record_raw.py)"),
                    power=dict(start=power_start, end=power_state() if final else None), errors=list(errors),
                    scope="Raw camera recording only. Frame times are host-clock times right after cap.read().")

    th = threading.Thread(target=capture_loop, name="capture", daemon=True); th.start()
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    print(f"Recording: {output}  {width}x{height}@{fps:g}  rim={rim_text}  power={power_start['source']} {battery}%  "
          f"M/X/E to mark, q/Esc to stop", flush=True)
    try:
        while True:
            now = clock()
            with lock:
                seq, frame = latest["seq"], latest["frame"]
            if frame is not None:
                canvas = frame.copy()
                if rim:
                    x1, y1, x2, y2 = map(round, rim); cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 0, 255), 1)
                secs = now-session_start
                rate = captured[0]/secs if secs > 1 else fps
                warn = rate < 28 or writer.dropped > 0
                lines = [f"REC {int(secs//60):02d}:{int(secs%60):02d}  f={seq}  {rate:.1f}fps  write-dropped {writer.dropped}"
                         f"  battery {battery if battery is not None else '?'}%",
                         f"live M/X/E: made {live_count['made']} miss {live_count['miss']} exclude {live_count['exclude']}"
                         + (f"  <- {live_note[1]} f={live_note[0]}" if live_note and seq-live_note[0] < 2*fps else "")]
                for k, line in enumerate(lines):
                    colour = (0, 0, 255) if warn and k == 0 else (255, 255, 255)
                    cv2.putText(canvas, line, (12, 26+22*k), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 3)
                    cv2.putText(canvas, line, (12, 26+22*k), cv2.FONT_HERSHEY_SIMPLEX, .55, colour, 1)
                if args.display_scale != 1:
                    canvas = cv2.resize(canvas, None, fx=args.display_scale, fy=args.display_scale)
                cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), 27):
                stop_reason = "q_or_esc"; break
            if key in LIVE_KEYS and seq is not None:
                label = LIVE_KEYS[key]; live_count[label] += 1; live_note = (seq, label.upper())
                livelog.write(f"{seq},{label},{now-session_start:.3f}\n"); livelog.flush()
                print(f"LIVE LABEL {label.upper()} at frame {seq}", flush=True)
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    stop_reason = "window_closed"; break
            except cv2.error:
                stop_reason = "window_closed"; break
            if stop.is_set():
                stop_reason = "error" if errors else "camera_stopped"; break
            if args.duration and now-session_start >= args.duration:
                stop_reason = "duration"; break
            if now-last_power >= 60:
                last_power = now; battery = power_state().get("battery_percent")
            if now-last_checkpoint >= args.checkpoint_s:
                last_checkpoint = now
                try:
                    save_json(output/"session.json", summary(final=False))
                except Exception as error:
                    print("checkpoint failed:", repr(error), file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        stop_reason = "ctrl_c"
        print("Ctrl+C: 保存してから終わります（もう一度押さないでください）...", flush=True)
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        stop.set(); th.join(timeout=5); source.release()
        writer.close(); livelog.close(); timelog.close()
        cv2.destroyAllWindows()
    s = summary(final=True)
    save_json(output/"session.json", s)
    print("Saved:", output, f"(stop: {stop_reason})")
    print(f"撮った枚数 {s['captured']}、{s['session_seconds']:.1f} 秒、実測 {s['measured_fps'] or 0:.2f} fps、"
          f"raw.mp4 に書けなかった枚数 {s['raw_recording_dropped']}、M {live_count['made']} / X {live_count['miss']} / E {live_count['exclude']}")
    if s["raw_recording_dropped"]:
        print("※ raw.mp4 に書けなかったフレームがあります。フレーム番号がずれるので、replay_raw.py はこの実行を流しません。", flush=True)
    if errors:
        print("\n".join(errors), file=sys.stderr); sys.exit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera-index", type=int, required=True)
    p.add_argument("--width", type=int, default=1280); p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=float, default=30.)
    p.add_argument("--record", required=True, help="保存先のフォルダ（この下に realtime_<時刻> を作る）")
    p.add_argument("--rim", help="リングの枠 x1,y1,x2,y2（前回の値を使うとき）")
    p.add_argument("--select-rim", action="store_true", help="最初のフレームでリングを囲んで指定する")
    p.add_argument("--duration", type=float, default=0., help="この秒数で自動で止める（0 = Q/Esc まで）")
    p.add_argument("--display-scale", type=float, default=1.)
    p.add_argument("--checkpoint-s", type=float, default=30.)
    a = p.parse_args()
    if not (a.rim or a.select_rim):
        p.error("--rim か --select-rim が必要です（切り出しと流し直しにリングの位置を使うため）")
    if a.rim and a.select_rim:
        p.error("--rim と --select-rim はどちらか一方")
    if a.fps <= 0 or a.duration < 0 or a.display_scale <= 0 or a.checkpoint_s <= 0:
        p.error("設定の値が不正です")
    run(a)
