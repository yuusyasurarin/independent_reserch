"""「空のリング」（ボールがリング周りに写っていない）フレームを、「外」の学習データとして自動で選ぶ（2026-12-17、12/08 の結果を見た後に追加）。

12/08 のテストで、ボールのいない空のリングの画像に分類器が「中」を出していた（学習にその場面がなかった）ため。
本人が目で付けたラベルではなく、位置の条件で付けるラベル（label = out、rule = auto_empty）。
条件: 12/14 の採点した 13 回で、そのフレームに表示の位置があり（追跡・補間を含む）、その中心がリングの中心から
300px 以上離れている（最初は YOLO の検出だけ・250px にしたが、YOLO と記録された位置がほぼ方式 b の回にしかなく 46 枚しか選べなかったため変更）。すでに本人がラベルを付けたフレームは除く。1 回あたり 23 枚を乱数（種 20261217）で選ぶ。
出力: frame_labels_empty.csv（frame_labels.csv と同じ列＋rule）、empty_check.png（目で確かめる一覧、非公開）
"""
import csv, json, math, random, sys
from datetime import datetime
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).parent
LT = HERE.parents[2]
sys.path.insert(0, str(LT))
from gym.gym_common import read_json, run_dirs  # noqa: E402

OUT = HERE/"frame_labels_empty.csv"
if OUT.exists():
    sys.exit(f"{OUT} が既にあります。上書きしません")
PER_RUN, MIN_DIST = 23, 300
done = set()
for name in ("frame_labels.csv", "frame_labels_extra.csv"):
    for r in csv.DictReader((HERE/name).open(encoding="utf-8")):
        done.add((r["slot"], int(r["frame"])))
rng = random.Random(20261217)
rows, tiles = [], []
now = datetime.now().isoformat(timespec="seconds")
for run in run_dirs(LT/"results/gym_20261214"):
    if not (run/"shot_labels.csv").is_file():
        continue
    slot = run.parent.name
    rim = [float(v) for v in str(read_json(run/"run_config.json")["args"]["rim"]).split(",")]
    cx, ry = (rim[0]+rim[2])/2, (rim[1]+rim[3])/2
    cand = []
    for line in (run/"frames.jsonl").open(encoding="utf-8"):
        r = json.loads(line); b = r["bbox"]
        if b and (slot, r["frame_id"]) not in done:
            if math.dist(((b[0]+b[2])/2, (b[1]+b[3])/2), (cx, ry)) >= MIN_DIST:
                cand.append(r["frame_id"])
    pick = sorted(rng.sample(cand, min(PER_RUN, len(cand))))
    cap = cv2.VideoCapture(str(run/"raw.mp4"))
    for f in pick:
        rows.append([slot, f, f, 0, "out", now, "auto_empty"])
        cap.set(1, f); ok, img = cap.read()
        t = img[int(round(ry-45)):int(round(ry-45))+140, int(round(cx-60)):int(round(cx-60))+120]
        t = cv2.copyMakeBorder(t, 14, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
        cv2.putText(t, f"{slot[:3]} {f}", (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        tiles.append(t)
    cap.release()
with OUT.open("w", encoding="utf-8", newline="") as fh:
    w = csv.writer(fh); w.writerow(["slot", "crossed_frame", "frame", "offset", "label", "labeled_at", "rule"]); w.writerows(rows)
while len(tiles) % 20:
    tiles.append(np.zeros_like(tiles[0]))
sheet = np.vstack([np.hstack(tiles[i:i+20]) for i in range(0, len(tiles), 20)])
cv2.imencode(".png", sheet)[1].tofile(str(HERE/"empty_check.png"))
print(f"{len(rows)} 枚を選びました: {OUT}")
