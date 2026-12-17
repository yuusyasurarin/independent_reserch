"""リング周りの切り出し画像が「ネットの中」「ネットの外（手前・奥）」それぞれ何枚取れるか数え、並べる（確認用、非公開）。

対象のシュート: 得点判定 v1m0 が「リングの枠の中を横切った」うえで成功とした判定（through_rim / lost_below_rim /
stayed_at_rim）のうち、本人の正解と対応が付いたもの。2D では区別できない組で、v2 の速さの判定が扱っている問題と同じ。
  本人の正解が成功 → 「中」（ネットを通った）
  本人の正解が失敗 → 「外」（リングの手前か奥を落ちた）
切り出し: リングの枠を中心に、横 ±60px、縦 リングの線の上 45px〜下 95px（120×140）。ボールの位置によらず同じ場所。
フレーム: 横切ったフレームの 2 つ前〜6 つ後（9 フレーム、0.3 秒）。

データ:
  12/14（results/gym_20261214 の採点した 13 回）: raw.mp4 があり、描き込みのない画像が取れる。
  12/08（results/realtime_shot の正解付き 10 回）: 残っているのは表示用の delayed.mp4 だけで、ボールの枠・軌跡・
    リングの枠が描き込まれている。数えはするが、学習用には使えない（描き込み自体が答えの手がかりになる）。
出力（このフォルダ）: crops_count.json、shots_1214.csv、sheet_*.png、quiz_1214.png（正解なしで並べたもの）、quiz_answers.csv
"""
import csv, json, random, sys
from pathlib import Path
import cv2, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
HERE = Path(__file__).parent
LT = HERE.parents[1]
sys.path.insert(0, str(LT))
from gym.gym_common import read_json, run_dirs  # noqa: E402
from v2.shot_v2 import ShotJudge  # noqa: E402
from shot.evaluate_realtime_shots import apply_excluded, load_excluded, load_labels, match  # noqa: E402

BEFORE, AFTER = 2, 6
CW, CUP, CDOWN = 60, 45, 95


def collect(run, rim, video, session):
    frames = [json.loads(l) for l in (run/"frames.jsonl").open(encoding="utf-8")]
    judge = ShotJudge(rim, 30., margin_halfwidths=0.)
    for r in frames:
        b = r["bbox"]
        judge.update(r["frame_id"], None if b is None else ((b[0]+b[2])/2, (b[1]+b[3])/2))
    ev, lb, _, _ = apply_excluded(judge.events, load_labels(run), load_excluded(run))
    out = []
    for i, k in match(ev, lb, 15):
        e = ev[i]
        if e["result"] != "made" or e["crossed_frame"] is None:
            continue
        ids = list(range(e["crossed_frame"]-BEFORE, e["crossed_frame"]+AFTER+1))
        ids = [f for f in ids if 0 <= f < len(frames)]
        out.append(dict(session=session, slot=run.parent.name, run=run, video=video, rim=rim, ids=ids,
                        cls="中" if lb[k]["result"] == "made" else "外", reason=e["reason"], crossed=e["crossed_frame"],
                        label_frame=lb[k]["frame"], no_box=sum(frames[f]["bbox"] is None for f in ids)))
    return out


shots = []
for run in run_dirs(LT/"results/gym_20261214"):
    if (run/"shot_labels.csv").is_file():
        rim = [float(v) for v in str(read_json(run/"run_config.json")["args"]["rim"]).split(",")]
        shots += collect(run, rim, run/"raw.mp4", "12/14")
for run in sorted(p.parent for p in (LT/"results/realtime_shot").glob("*/realtime_*/shot_labels.csv")):
    shots += collect(run, read_json(run/"run_config.json")["rim"], run/"delayed.mp4", "12/08")

count = {}
for s in shots:
    c = count.setdefault(s["session"], {}).setdefault(s["cls"], dict(shots=0, crops=0, crops_without_box=0))
    c["shots"] += 1; c["crops"] += len(s["ids"]); c["crops_without_box"] += s["no_box"]
print(json.dumps(count, ensure_ascii=False, indent=1))
(HERE/"crops_count.json").write_text(json.dumps(dict(window=f"横切りの{BEFORE}前〜{AFTER}後", crop=f"{2*CW}x{CUP+CDOWN}",
                                                     count=count), ensure_ascii=False, indent=1), encoding="utf-8")


def crop(cap, rim, f):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
    if not ok:
        return None
    cx, ry = (rim[0]+rim[2])/2, (rim[1]+rim[3])/2
    x, y = int(round(cx-CW)), int(round(ry-CUP))
    return img[max(0, y):y+CUP+CDOWN, max(0, x):x+2*CW, ::-1]


def sheet(rows, name, title, show_label=True):
    n_col = BEFORE+AFTER+1
    fig, axes = plt.subplots(len(rows), n_col, figsize=(n_col*1.15, 1.42*len(rows)+0.6), squeeze=False)
    caps = {}
    for row, (tag, s) in zip(axes, rows):
        cap = caps.setdefault(s["video"], cv2.VideoCapture(str(s["video"])))
        for k, ax in enumerate(row):
            ax.set_xticks([]); ax.set_yticks([])
            if k >= len(s["ids"]):
                ax.axis("off"); continue
            f = s["ids"][k]; img = crop(cap, s["rim"], f)
            if img is not None:
                ax.imshow(img)
            if f == s["crossed"]:
                for sp in ax.spines.values():
                    sp.set_edgecolor("orange"); sp.set_linewidth(2)
            ax.set_title(f"{f - s['crossed']:+d}", fontsize=7)
        row[0].set_ylabel(tag, fontsize=7, rotation=0, ha="right", va="center", labelpad=4)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 1-0.45/fig.get_figheight()))
    fig.savefig(HERE/name, dpi=110); plt.close(fig)
    for c in caps.values():
        c.release()
    print("saved", name, len(rows))


NOTE = "各列の数字=横切ったフレームからの差（橙の外枠=横切ったフレーム）"
for sess, key in (("12/14", "1214"), ("12/08", "1208")):
    for cls, en in (("中", "in"), ("外", "out")):
        grp = [s for s in shots if s["session"] == sess and s["cls"] == cls]
        extra = "　※表示用の映像なので枠・軌跡が描き込まれている（学習には使えない）" if sess == "12/08" else ""
        for p in range(0, len(grp), 20):
            part = grp[p:p+20]
            rows = [(f"{s['slot']}\n{s['crossed']}", s) for s in part]
            sheet(rows, f"sheet_{key}_{en}_{p//20+1}.png",
                  f"{sess}　ネットの{cls}（本人の正解が{'成功' if cls == '中' else '失敗'}）{p+1}〜{p+len(part)}／{len(grp)}本　{NOTE}{extra}")

with open(HERE/"shots_1214.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["session", "slot", "class", "crossed_frame", "label_frame", "v1m0_reason", "frames", "frames_without_box"])
    for s in shots:
        w.writerow([s["session"], s["slot"], s["cls"], s["crossed"], s["label_frame"], s["reason"], len(s["ids"]), s["no_box"]])

# 目で見分けられるかの確認用: 12/14 の「外」全部と、同じ数の「中」（乱数の種 20261217 で選ぶ）を混ぜて、正解を伏せて並べる
rng = random.Random(20261217)
out_ = [s for s in shots if s["session"] == "12/14" and s["cls"] == "外"]
in_ = rng.sample([s for s in shots if s["session"] == "12/14" and s["cls"] == "中"], len(out_))
quiz = out_+in_; rng.shuffle(quiz)
sheet([(f"Q{i}", s) for i, s in enumerate(quiz, 1)], "quiz_1214.png",
      f"12/14　中か外か（正解は quiz_answers.csv）　{len(quiz)}本　{NOTE}")
with open(HERE/"quiz_answers.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["q", "answer", "slot", "crossed_frame"])
    for i, s in enumerate(quiz, 1):
        w.writerow([f"Q{i}", s["cls"], s["slot"], s["crossed"]])
