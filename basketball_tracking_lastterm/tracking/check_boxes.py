"""【1-評価】保存した delayed.mp4 から抜き出したフレームを目で見て、追跡の枠がボールに乗っているかを数える。

生映像（raw.mp4）がないと、正解の枠を付けて TSR@0.5（重なり率）を測ることはできません。delayed.mp4 には
追跡の枠が描き込まれていて、正解の枠を付けるときにどうしても引きずられるためです。
その代わりに、この方法では「枠がボールに乗っているか」を1フレームずつ判断して、TSRに近い割合を出します。

  python tracking/check_boxes.py results/realtime_tracking/roi30/realtime_20261208T100810942232Z
  python tracking/check_boxes.py <実行フォルダ> --samples 300 --seed 1

決まった数（既定200）のフレームを、動画全体から均等に、ランダムな順番で表示します（前後の流れから推測しないよう順番は混ぜる）。
各フレームでキーを押します。

  1   枠がボールに乗っている（ボールの中心が枠の中にある）
  2   枠が別の場所にある（ボールは見えている）
  3   枠がない（ボールは見えている）
  4   ボールが見えない・隠れている（枠があってもなくても）
  B   1つ前に戻ってやり直す
  Q   保存して終了（続きから再開できます）

画面左上の表示は隠し、ボールの周り（枠の周り、または画面中央）を拡大した画像も並べます。
結果は実行フォルダの box_check.csv（frame, answer）と box_check.json（割合）に保存します。

指標
  枠がボールに乗っている割合 ＝ 1 ÷（1＋2＋3）    ボールが見えているフレームのうち、正しく追えていた割合
  別の物体に乗っている割合   ＝ 2 ÷（1＋2＋3）
  見失っている割合           ＝ 3 ÷（1＋2＋3）
  ボールが見えないのに枠がある割合 ＝ 4のうち枠があったもの ÷ 4
TSR@0.5 より甘い基準（ボールの中心が枠に入っていれば正解）なので、TSR@0.5と同じ数値にはなりません。比べるときは
この方法どうしで比べてください。
"""
import argparse
import csv
import json
from pathlib import Path
import random
import sys

import cv2

ANSWERS = {ord("1"): "on_ball", ord("2"): "wrong_place", ord("3"): "no_box", ord("4"): "ball_not_visible"}


def load_frames(run):
    with (run/"frames.jsonl").open(encoding="utf-8") as f:
        return {r["frame_id"]: r for r in map(json.loads, f)}


def crop(image, box, size=200, zoom=3):
    h, w = image.shape[:2]
    cx, cy = ((box[0]+box[2])/2, (box[1]+box[3])/2) if box else (w/2, h/2)
    x1 = int(min(max(0, cx-size/2), w-size)); y1 = int(min(max(0, cy-size/2), h-size))
    return cv2.resize(image[y1:y1+size, x1:x1+size], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)


def summarize(answers, frames):
    counts = {v: 0 for v in ANSWERS.values()}
    absent_with_box = 0
    for frame, ans in answers.items():
        counts[ans] += 1
        if ans == "ball_not_visible" and frames.get(frame, {}).get("bbox"):
            absent_with_box += 1
    visible = counts["on_ball"]+counts["wrong_place"]+counts["no_box"]
    rate = lambda n, d: n/d if d else None
    return dict(checked=len(answers), counts=counts, visible=visible,
                on_ball_rate=rate(counts["on_ball"], visible), wrong_place_rate=rate(counts["wrong_place"], visible),
                no_box_rate=rate(counts["no_box"], visible),
                box_when_ball_not_visible_rate=rate(absent_with_box, counts["ball_not_visible"]),
                note="Human visual check on delayed.mp4: correct = ball centre inside the drawn box. Not IoU-based TSR.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--samples", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    run = a.run.resolve()
    frames = load_frames(run)
    cap = cv2.VideoCapture(str(run/"delayed.mp4"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:
        sys.exit("delayed.mp4 を読めません")
    step = n/a.samples
    order = [min(n-1, int(step*k+step/2)) for k in range(a.samples)]
    random.Random(a.seed).shuffle(order)
    out_csv = run/"box_check.csv"
    answers = {}
    if out_csv.is_file():
        with out_csv.open(encoding="utf-8") as f:
            answers = {int(r["frame"]): r["answer"] for r in csv.DictReader(f)}
    history = []
    title = "check boxes (1=on ball 2=wrong 3=no box 4=ball not visible B=back Q=save)"
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)

    def save():
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f); w.writerow(["frame", "answer"])
            w.writerows(sorted(answers.items()))
        result = dict(run=str(run), samples=a.samples, seed=a.seed, **summarize(answers, frames))
        (run/"box_check.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result

    try:
        k = 0
        while k < len(order):
            frame_id = order[k]
            if frame_id in answers and frame_id not in history:
                k += 1; continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ok, image = cap.read()
            if not ok:
                k += 1; continue
            image[0:100, 0:520] = 0  # 判定に影響しないよう、左上の表示を隠す
            box = frames.get(frame_id, {}).get("bbox")
            zoomed = crop(image, box)
            view = cv2.resize(image, (960, 540))
            side = cv2.resize(zoomed, (540, 540))
            canvas = cv2.hconcat([view, side])
            cv2.putText(canvas, f"{len(answers)}/{len(order)} checked   frame {frame_id}", (10, 530),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
            cv2.imshow(title, canvas)
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("b") and history:
                prev = history.pop(); answers.pop(prev, None); k = order.index(prev); continue
            if key in ANSWERS:
                answers[frame_id] = ANSWERS[key]; history.append(frame_id); k += 1
    finally:
        result = save()
        cap.release(); cv2.destroyAllWindows()
    pct = lambda v: "−" if v is None else f"{v:.1%}"
    print(f"確認 {result['checked']} フレーム（ボールが見えている {result['visible']}）")
    print(f"枠がボールに乗っている {pct(result['on_ball_rate'])} / 別の場所 {pct(result['wrong_place_rate'])} / 枠なし {pct(result['no_box_rate'])}")
    print("保存:", out_csv)


if __name__ == "__main__":
    main()
