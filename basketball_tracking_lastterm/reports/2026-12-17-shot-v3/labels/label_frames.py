"""フレームごとに「ボールがネットの中にあるか」の正解を付ける（2026-12-17 追加、非公開の作業用）。

シュートの成功・失敗ではなく、そのフレームの見た目でラベルを付ける。成功したシュートでも、ネットに入る前
（リングの上）や出た後（ネットの下）のフレームは「外」になる。
  中 (I)    ボールがネットの中にある
  外 (O)    ネットの中にない（リングの上、ネットの手前・奥、ネットの下、画面にない など）
  不明 (U)  判断できない（学習・評価から除く）

対象: 分類器の学習に使った 53 本 × 9 枚（../dataset_check/dataset.csv、横切りの 2 つ前〜6 つ後）。
判断に影響しないよう、シュートの成功・失敗とモデルの判定は出さない。シュートの順番は乱数で並べ替える（種 20261217）。

  python results/net_cls/frame_label/label_frames.py               最初の 53 本 × 9 枚（frame_labels.csv）
  python results/net_cls/frame_label/label_frames.py --set extra   追加の候補（extra_items.csv、make_extra_items.py が作る。
                                                                   保存先 frame_labels_extra.csv）。1 本あたり最大 6 枚、
                                                                   上の並びの数字は判定のフレームからの差

操作（映像のウィンドウで）
  I / O / U     今のフレームに 中 / 外 / 不明 を付けて、次のフレームへ進む
  → / D         次のフレーム（ラベルは変えない）     ← / A   前のフレーム
  ↓ / S / N     次のシュート                          ↑ / W / P   前のシュート
  J             まだ付けていない最初のフレームへ
  Q / Esc       保存して終わる（キーを押すたびに保存しているので、途中で終えても続きから再開できる）

保存先: このフォルダの frame_labels.csv（列: slot, crossed_frame, frame, offset, label, labeled_at）。
既にあれば読み込んで続きから付ける。付け直すと上書きする（最後に付けたものが正解）。
"""
import csv, random, sys
from datetime import datetime
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).parent
LT = HERE.parents[2]
sys.path.insert(0, str(LT))
from gym.gym_common import read_json  # noqa: E402

OUT = HERE/"frame_labels.csv"
BEFORE, AFTER, CW, CUP, CDOWN = 2, 6, 60, 45, 95
KEYS = {ord("i"): "in", ord("I"): "in", ord("o"): "out", ord("O"): "out", ord("u"): "unknown", ord("U"): "unknown"}
COL = {"in": (60, 160, 0), "out": (40, 40, 220), "unknown": (0, 200, 230), None: (150, 150, 150)}
NAME = {"in": "IN", "out": "OUT", "unknown": "?", None: "-"}
RIGHT, LEFT, UP, DOWN = (2555904, 65363), (2424832, 65361), (2490368, 65362), (2621440, 65364)


def load_extra():
    """extra_items.csv（make_extra_items.py の出力）。group ごとに 1 本。"""
    groups = {}
    for r in csv.DictReader((HERE/"extra_items.csv").open(encoding="utf-8")):
        g = groups.setdefault(r["group"], dict(slot=r["slot"], crossed=int(r["anchor_frame"]), run=Path(r["run"]), frames=[]))
        g["frames"].append(int(r["frame"]))
    shots = list(groups.values())
    random.Random(20261217).shuffle(shots)
    for n, s in enumerate(shots, 1):
        s["no"] = n; s["frames"].sort()
        s["rim"] = [float(v) for v in str(read_json(s["run"]/"run_config.json")["args"]["rim"]).split(",")]
    return shots


def load_shots():
    rows = list(csv.DictReader((HERE.parent/"dataset_check/dataset.csv").open(encoding="utf-8-sig")))
    assert len(rows) == 53
    shots = [dict(slot=r["slot"], crossed=int(r["v1m0_crossed"]), run=Path(r["run"])) for r in rows]
    random.Random(20261217).shuffle(shots)
    for n, s in enumerate(shots, 1):
        s["no"] = n
        s["rim"] = [float(v) for v in str(read_json(s["run"]/"run_config.json")["args"]["rim"]).split(",")]
        s["frames"] = list(range(s["crossed"]-BEFORE, s["crossed"]+AFTER+1))
    return shots


def load_labels():
    labels = {}
    if OUT.is_file():
        for r in csv.DictReader(OUT.open(encoding="utf-8")):
            labels[(r["slot"], int(r["crossed_frame"]), int(r["frame"]))] = (r["label"], r["labeled_at"])
    return labels


def save_labels(shots, labels):
    tmp = OUT.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["slot", "crossed_frame", "frame", "offset", "label", "labeled_at"])
        for s in shots:
            for f_ in s["frames"]:
                v = labels.get((s["slot"], s["crossed"], f_))
                if v:
                    w.writerow([s["slot"], s["crossed"], f_, f_-s["crossed"], v[0], v[1]])
    tmp.replace(OUT)


class Frames:
    def __init__(self):
        self.caps, self.cache = {}, {}

    def get(self, s, f):
        key = (s["slot"], f)
        if key not in self.cache:
            if s["slot"] not in self.caps:
                self.caps[s["slot"]] = cv2.VideoCapture(str(s["run"]/"raw.mp4"))
            c = self.caps[s["slot"]]; c.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = c.read()
            self.cache[key] = img if ok else np.zeros((720, 1280, 3), np.uint8)
            if len(self.cache) > 300:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[key]


def crop(img, rim, scale):
    cx, ry = (rim[0]+rim[2])/2, (rim[1]+rim[3])/2
    t = img[int(round(ry-CUP)):int(round(ry-CUP))+CUP+CDOWN, int(round(cx-CW)):int(round(cx-CW))+2*CW]
    return cv2.resize(t, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)


def text(img, s, org, scale=0.55, colour=(255, 255, 255), thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick+2)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick)


def render(shots, labels, frames, si, fi):
    s = shots[si]; f = s["frames"][fi]
    W = 9*124
    canvas = np.full((720, W, 3), 40, np.uint8)
    # 上: 9 枚の並び
    for k, f_ in enumerate(s["frames"]):
        t = crop(frames.get(s, f_), s["rim"], 1.0)
        x = k*124+2; y = 30
        canvas[y:y+t.shape[0], x:x+t.shape[1]] = t
        lab = labels.get((s["slot"], s["crossed"], f_), (None,))[0]
        cv2.rectangle(canvas, (x-2, y-2), (x+t.shape[1]+1, y+t.shape[0]+1), COL[lab], 2 if lab else 1)
        text(canvas, f"{f_-s['crossed']:+d} {NAME[lab]}", (x+2, y+t.shape[0]+18), 0.5, COL[lab])
        if k == fi:
            cv2.rectangle(canvas, (x-4, y-4), (x+t.shape[1]+3, y+t.shape[0]+3), (255, 255, 255), 2)
    done = sum((sh["slot"], sh["crossed"], f_) in labels for sh in shots for f_ in sh["frames"])
    total = sum(len(sh["frames"]) for sh in shots)
    text(canvas, f"shot {s['no']}/{len(shots)}  ({s['slot']} {s['crossed']})   labelled {done}/{total}", (6, 20), 0.55)
    # 下左: 今のフレームの拡大（学習に使う切り出し）
    big = crop(frames.get(s, f), s["rim"], 3.0)
    y0 = 200; canvas[y0:y0+big.shape[0], 10:10+big.shape[1]] = big
    lab = labels.get((s["slot"], s["crossed"], f), (None,))[0]
    cv2.rectangle(canvas, (8, y0-2), (12+big.shape[1], y0+big.shape[0]+2), COL[lab], 3)
    # 下右: リング周りを広めに（前後の動きが分かるように）
    cx, ry = (s["rim"][0]+s["rim"][2])/2, (s["rim"][1]+s["rim"][3])/2
    x1 = int(min(max(0, cx-150), 1280-300)); y1 = int(min(max(0, ry-120), 720-260))
    wide = cv2.resize(frames.get(s, f)[y1:y1+260, x1:x1+300], (450, 390), interpolation=cv2.INTER_CUBIC)
    xw = W-460
    canvas[y0:y0+wide.shape[0], xw:xw+wide.shape[1]] = wide
    text(canvas, f"frame {f} ({f-s['crossed']:+d})   label: {NAME[lab]}", (390, 225), 0.7, COL[lab], 2)
    for k, line in enumerate(["I = IN  (ball inside the net)", "O = OUT (not inside the net)", "U = unknown",
                              "<- -> frame   up/down shot", "J = next unlabelled   Q = quit"]):
        text(canvas, line, (390, 270+28*k), 0.55)
    return canvas


def main():
    global OUT
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--set", choices=["main", "extra"], default="main"); a = ap.parse_args()
    if a.set == "extra":
        OUT = HERE/"frame_labels_extra.csv"
    shots, labels, frames = (load_extra() if a.set == "extra" else load_shots()), load_labels(), Frames()
    si = fi = 0
    for a, s in enumerate(shots):   # 続きから
        miss = [b for b, f_ in enumerate(s["frames"]) if (s["slot"], s["crossed"], f_) not in labels]
        if miss:
            si, fi = a, miss[0]; break
    win = "label frames: I=IN  O=OUT  U=unknown  Q=quit"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    while True:
        cv2.imshow(win, render(shots, labels, frames, si, fi))
        k = cv2.waitKeyEx(0)
        s = shots[si]
        if k in (ord("q"), ord("Q"), 27):
            break
        if (k & 0xFF) in KEYS and k < 256:
            labels[(s["slot"], s["crossed"], s["frames"][fi])] = (KEYS[k & 0xFF], datetime.now().isoformat(timespec="seconds"))
            save_labels(shots, labels)
            if fi < len(s["frames"])-1:
                fi += 1
            elif si < len(shots)-1:
                si, fi = si+1, 0
        elif k in RIGHT or k in (ord("d"), ord("D")):
            fi = min(len(s["frames"])-1, fi+1)
        elif k in LEFT or k in (ord("a"), ord("A")):
            fi = max(0, fi-1)
        elif k in DOWN or k in (ord("s"), ord("S"), ord("n"), ord("N")):
            si, fi = min(len(shots)-1, si+1), 0
        elif k in UP or k in (ord("w"), ord("W"), ord("p"), ord("P")):
            si, fi = max(0, si-1), 0
        elif k in (ord("j"), ord("J")):
            for a in list(range(si, len(shots)))+list(range(0, si)):
                miss = [b for b, f_ in enumerate(shots[a]["frames"]) if (shots[a]["slot"], shots[a]["crossed"], f_) not in labels]
                if miss:
                    si, fi = a, miss[0]; break
        try:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break
    save_labels(shots, labels)
    cv2.destroyAllWindows()
    n = len(labels)
    print(f"保存しました: {OUT}  付けた枚数 {n}/{sum(len(s['frames']) for s in shots)}")


if __name__ == "__main__":
    main()
