"""【v2・評価】生映像（raw.mp4）を見ながら、実際のシュートの結果（成功/失敗）を記録する（2026-12-10 追加）。

shot/label_shots.py を写して、次を足したもの（元のファイルは変更していない。保存するファイルと形式は同じ）。
  - 既定で raw.mp4（追跡の枠や判定が描かれていない生映像）を開く。なければ delayed.mp4。--video で選べる
  - 体育館でその場で押した記録（live_labels.csv）の位置に N（次）・P（前）で移動できる。
    これは移動の目印だけで、正解には入らない。正解は必ずこの画面で M / X を押して付ける
  raw.mp4 の k 番目のフレームは frames.jsonl の frame_id k と同じ（session.json の raw_dropped_frames が空のとき）。

  python v2/label_shots_v2.py results/gym_20261214/A1_roi30/realtime_20261214T...

操作（動画のウィンドウで）
  スペース        再生 / 一時停止
  ← →            1フレーム戻る / 進む（一時停止中）
  A D            1秒戻る / 進む
  W S            再生速度を上げる / 下げる（0.25〜4倍）
  M              「成功」のシュートを今のフレームに記録（ボールがリングを通る瞬間で押すのが目安）
  X              「失敗」のシュートを今のフレームに記録（リングに一番近づいた瞬間で押すのが目安）
  E              採点から外す区間の開始 / 終了（試合中ではない練習のシュートなど）。
                 1回目で開始、2回目で終了。区間の中の正解とプログラムの判定は、どちらも採点に入れません
  U              最後の操作（記録・除外区間の開始・除外区間）を取り消す
  N P            体育館で押した記録（live_labels.csv）の次 / 前の位置の2秒前へ移動（目印のみ）
  Q / Esc        保存して終了（途中で終えても、続きから再開できます）

保存先：実行フォルダの shot_labels.csv（列：frame, result）と shot_excluded.csv（列：start_frame, end_frame）。
既にあれば読み込んで続きから付けられます。終わっていない除外区間（Eを1回だけ押した状態）は保存しません。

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


def load_excluded(path):
    """採点から外す区間 [(start_frame, end_frame)]。ファイルがなければ空。"""
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return [(int(r["start_frame"]), int(r["end_frame"])) for r in csv.DictReader(f)]


def save_excluded(path, ranges):
    if not ranges and not path.is_file():
        return  # 除外を使っていない実行にはファイルを作らない
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start_frame", "end_frame"])
        w.writerows(sorted(ranges))


def load_hints(path):
    """live_labels.csv の成功/失敗の位置（目印）。除外（exclude）は目印にしない。"""
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return sorted(int(r["frame"]) for r in csv.DictReader(f) if r["result"] in ("made", "miss"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path, help="実行フォルダ（raw.mp4 か delayed.mp4 のあるフォルダ）")
    p.add_argument("--video", choices=["auto", "raw", "delayed"], default="auto", help="開く動画（auto は raw.mp4 があればそれ）")
    p.add_argument("--show-hud", action="store_true", help="左上の表示を隠さない")
    p.add_argument("--start", type=int, default=0, help="このフレームから始める")
    p.add_argument("--scale", type=float, default=1.0, help="表示の拡大率")
    a = p.parse_args()
    video = a.run/("raw.mp4" if a.video == "raw" or (a.video == "auto" and (a.run/"raw.mp4").is_file()) else "delayed.mp4")
    if not video.is_file():
        sys.exit(f"{video} がありません")
    hints = load_hints(a.run/"live_labels.csv")
    print(f"動画: {video.name}、体育館での記録（目印）{len(hints)} 件")
    out = a.run/"shot_labels.csv"
    out_excluded = a.run/"shot_excluded.csv"
    labels = load_labels(out)
    excluded = load_excluded(out_excluded)
    exclude_open = None   # Eを1回押したときのフレーム（区間の開始）
    history = []          # このセッションの操作（U で新しい順に取り消す）
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.
    i, playing, speed = max(0, min(a.start, n-1)), False, 1.0
    title = "label shots (M=made X=miss E=exclude U=undo Space=play Q=save)"
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    current = -1
    frame = None
    print(f"{n} フレーム、既存の記録 {len(labels)} 件、除外区間 {len(excluded)} 件。保存先: {out}")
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
            if not a.show_hud and video.name == "delayed.mp4":
                cv2.rectangle(canvas, (0, 0), (520, 100), (0, 0, 0), -1)
            near = [r for r in labels if abs(r["frame"]-i) <= fps]
            made = sum(r["result"] == "made" for r in labels)
            info = f"frame {i}/{n-1}  {i/fps:7.1f}s  x{speed:g}  {'PLAY' if playing else 'PAUSE'}  labels {len(labels)} (made {made})"
            cv2.putText(canvas, info, (10, canvas.shape[0]-14), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 3)
            cv2.putText(canvas, info, (10, canvas.shape[0]-14), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
            for r in near:
                cv2.putText(canvas, f"LABEL {r['result'].upper()} @ {r['frame']}", (10, canvas.shape[0]-44),
                            cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 0) if r["result"] == "made" else (0, 0, 255), 2)
            inside = [rg for rg in excluded if rg[0] <= i <= rg[1]]
            if exclude_open is not None:
                banner = f"EXCLUDING from {exclude_open} ... press E to end"
            elif inside:
                banner = f"EXCLUDED {inside[0][0]}-{inside[0][1]} (not scored)"
            else:
                banner = None
            if banner:
                cv2.rectangle(canvas, (0, 104), (canvas.shape[1], 140), (0, 0, 160), -1)
                cv2.putText(canvas, banner, (10, 130), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2)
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
                history.append(("label", labels[-1]))
                save_labels(out, labels)
                print(f"記録: frame {i} {labels[-1]['result']}（合計 {len(labels)}）", flush=True)
            elif k == ord("e"):
                if exclude_open is None:
                    exclude_open = i
                    history.append(("open", i))
                    print(f"除外区間の開始: frame {i}（もう一度 E で終了）", flush=True)
                else:
                    rg = (min(exclude_open, i), max(exclude_open, i))
                    excluded.append(rg); exclude_open = None
                    history.append(("range", rg))
                    save_excluded(out_excluded, excluded)
                    print(f"除外区間を保存: frame {rg[0]}〜{rg[1]}（合計 {len(excluded)} 区間）", flush=True)
            elif k in (ord("n"), ord("p")):
                ahead = [h for h in hints if h-int(2*fps) > i] if k == ord("n") else [h for h in hints if h-int(2*fps) < i-int(fps)]
                if ahead:
                    h = ahead[0] if k == ord("n") else ahead[-1]
                    i = max(0, h-int(2*fps)); playing = False
                    print(f"目印 frame {h} の2秒前へ（正解ではありません。M / X で付けてください）", flush=True)
                else:
                    print("この先（前）に目印はありません", flush=True)
            elif k == ord("u"):
                if history:
                    kind, item = history.pop()
                    if kind == "label":
                        labels.remove(item); save_labels(out, labels)
                        print(f"取り消し: frame {item['frame']} {item['result']}", flush=True)
                    elif kind == "open":
                        exclude_open = None
                        print(f"取り消し: 除外区間の開始 frame {item}", flush=True)
                    else:
                        excluded.remove(item); save_excluded(out_excluded, excluded)
                        print(f"取り消し: 除外区間 frame {item[0]}〜{item[1]}", flush=True)
                elif labels:   # 再開直後（このセッションの操作がまだない）は、従来どおり最後の記録を消す
                    r = labels.pop(); save_labels(out, labels)
                    print(f"取り消し: frame {r['frame']} {r['result']}", flush=True)
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        save_labels(out, labels)
        save_excluded(out_excluded, excluded)
        cap.release()
        cv2.destroyAllWindows()
    print(f"保存しました: {out}（{len(labels)} 件、成功 {sum(r['result'] == 'made' for r in labels)}）")
    if excluded:
        print(f"除外区間: {out_excluded}（{len(excluded)} 区間）")
    if exclude_open is not None:
        print(f"注意: frame {exclude_open} から始めた除外区間は終了していないため保存していません。"
              f"続きから再開して、開始と終了の両方で E を押し直してください")


if __name__ == "__main__":
    main()
