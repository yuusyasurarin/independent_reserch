"""【2-評価】保存した delayed.mp4 を見ながら、実際のシュートの結果（成功/失敗）を記録する。

生映像（raw.mp4）がなくても、delayed.mp4 にはボールとリングが映っているので、実際にシュートが入ったかは目で判断できます。
ここで付けた正解と、プログラムの判定（shots.jsonl）を evaluate_realtime_shots.py で照らし合わせます。

  python shot/label_shots.py results/realtime_shot/g/realtime_20261208T103347056765Z

操作（動画のウィンドウで）
  スペース        再生 / 一時停止
  ← →            1フレーム戻る / 進む（一時停止中）
  A D            1秒戻る / 進む
  W S            再生速度を上げる / 下げる（0.25〜4倍）
  M              「成功」のシュートを今のフレームに記録（ボールがリングを通る瞬間で押すのが目安）
  X              「失敗」のシュートを今のフレームに記録（リングに一番近づいた瞬間で押すのが目安）
  U              最後の記録を取り消す
  Q / Esc        保存して終了（途中で終えても、続きから再開できます）

保存先：実行フォルダの shot_labels.csv（列：frame, result）。既にあれば読み込んで続きから付けられます。

判断に影響しないよう、既定では画面左上の表示（プログラムの判定の累計など）を黒く隠します（--show-hud で表示）。
ボールの枠と軌跡は動画に焼き込まれているので消せません。見えたボールの動きで判断してください。
シュートを見落とさないよう、動画は最初から最後まで通して見てください（判定の見落としも数えるため）。
"""
import argparse
import csv
from pathlib import Path
import sys

import cv2

KEYS_LEFT = (2424832, 81)
KEYS_RIGHT = (2555904, 83)


def load_labels(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return [dict(frame=int(r["frame"]), result=r["result"]) for r in csv.DictReader(f)]


def save_labels(path, labels):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "result"])
        w.writeheader()
        w.writerows(sorted(labels, key=lambda r: r["frame"]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path, help="実行フォルダ（delayed.mp4 のあるフォルダ）")
    p.add_argument("--show-hud", action="store_true", help="左上の表示を隠さない")
    p.add_argument("--start", type=int, default=0, help="このフレームから始める")
    p.add_argument("--scale", type=float, default=1.0, help="表示の拡大率")
    a = p.parse_args()
    video = a.run/"delayed.mp4"
    if not video.is_file():
        sys.exit(f"{video} がありません")
    out = a.run/"shot_labels.csv"
    labels = load_labels(out)
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.
    i, playing, speed = max(0, min(a.start, n-1)), False, 1.0
    title = "label shots (M=made X=miss U=undo Space=play Q=save)"
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    current = -1
    frame = None
    print(f"{n} フレーム、既存の記録 {len(labels)} 件。保存先: {out}")
    try:
        while True:
            if i != current:
                if i != current+1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, frame = cap.read()
                if not ok:
                    i = max(0, n-1); playing = False; continue
                current = i
            canvas = frame.copy()
            if not a.show_hud:
                cv2.rectangle(canvas, (0, 0), (520, 100), (0, 0, 0), -1)
            near = [r for r in labels if abs(r["frame"]-i) <= fps]
            made = sum(r["result"] == "made" for r in labels)
            info = f"frame {i}/{n-1}  {i/fps:7.1f}s  x{speed:g}  {'PLAY' if playing else 'PAUSE'}  labels {len(labels)} (made {made})"
            cv2.putText(canvas, info, (10, canvas.shape[0]-14), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 3)
            cv2.putText(canvas, info, (10, canvas.shape[0]-14), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
            for r in near:
                cv2.putText(canvas, f"LABEL {r['result'].upper()} @ {r['frame']}", (10, canvas.shape[0]-44),
                            cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 0) if r["result"] == "made" else (0, 0, 255), 2)
            if a.scale != 1:
                canvas = cv2.resize(canvas, None, fx=a.scale, fy=a.scale)
            cv2.imshow(title, canvas)
            key = cv2.waitKeyEx(max(1, int(1000/(fps*speed))) if playing else 30)
            if key == -1:
                if playing:
                    i = min(n-1, i+1)
                    if i == n-1:
                        playing = False
                continue
            k = key & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord(" "):
                playing = not playing
            elif key in KEYS_LEFT:
                playing = False; i = max(0, i-1)
            elif key in KEYS_RIGHT:
                playing = False; i = min(n-1, i+1)
            elif k == ord("a"):
                i = max(0, i-int(fps))
            elif k == ord("d"):
                i = min(n-1, i+int(fps))
            elif k == ord("w"):
                speed = min(4., speed*2)
            elif k == ord("s"):
                speed = max(.25, speed/2)
            elif k in (ord("m"), ord("x")):
                labels.append(dict(frame=i, result="made" if k == ord("m") else "miss"))
                save_labels(out, labels)
                print(f"記録: frame {i} {labels[-1]['result']}（合計 {len(labels)}）", flush=True)
            elif k == ord("u") and labels:
                r = labels.pop(); save_labels(out, labels)
                print(f"取り消し: frame {r['frame']} {r['result']}", flush=True)
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        save_labels(out, labels)
        cap.release()
        cv2.destroyAllWindows()
    print(f"保存しました: {out}（{len(labels)} 件、成功 {sum(r['result'] == 'made' for r in labels)}）")


if __name__ == "__main__":
    main()
