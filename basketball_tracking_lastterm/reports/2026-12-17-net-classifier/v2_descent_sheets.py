"""v2 の「速く落ちすぎ」判定に引っかかったシュートと、引っかからなかったシュートを、
リング周りの直近フレームで並べる（確認用。映像の画像なので results/ に置き、公開しない）。

対象: results/gym_20261214 の 13 回（当日のライブ実行）。判定は frames.jsonl（表示と同じ補間後の位置）に
v2（FROZEN の 0.16）をかけ直して作る。evaluate_judges.py と同じ照合（前後15フレーム、1対1）で本人の正解を付ける。
v1m0 で through_rim（成功）になるものだけが v2 のこの判定の対象:
  引っかかった   = v2 の reason が fell_without_net（速さ > 0.16、失敗に変わった）
  引っかからない = v2 の reason が through_rim（速さ <= 0.16、成功のまま）
"""
import csv, json, sys
from pathlib import Path
import cv2, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
HERE = Path(__file__).parent
LT = HERE.parents[1]
sys.path.insert(0, str(LT))
from gym.gym_common import read_json, run_dirs  # noqa: E402
from v2.shot_v2 import FROZEN, ShotJudgeV2  # noqa: E402
from shot.evaluate_realtime_shots import apply_excluded, load_excluded, load_labels, match  # noqa: E402

JP = {"made": "成功", "miss": "失敗"}


class Recording(ShotJudgeV2):
    """判定は ShotJudgeV2 そのまま。横切った時刻（cross_t）を event に残すだけ。"""
    def _check_crossed(self, frame_id, x, y):
        ct = self.cross_t
        ev = super()._check_crossed(frame_id, x, y)
        if ev is not None:
            ev["cross_t"] = ct
        return ev


def label_dir(run):
    src = read_json(run/"source_run.json")
    return Path(src["source_run"]) if src else run


rows = []
for run in run_dirs(LT/"results/gym_20261214"):
    lab = label_dir(run)
    if not (lab/"shot_labels.csv").is_file():
        continue
    rim = [float(v) for v in str(read_json(run/"run_config.json")["args"]["rim"]).split(",")]
    frames = [json.loads(l) for l in (run/"frames.jsonl").open(encoding="utf-8")]
    judge = Recording(rim, 30.)
    for r in frames:
        b = r["bbox"]
        judge.update(r["frame_id"], None if b is None else ((b[0]+b[2])/2, (b[1]+b[3])/2))
    events = judge.events
    labels, ranges = load_labels(lab), load_excluded(lab)
    ev, lb, ev_out, _ = apply_excluded(events, labels, ranges)
    truth = {id(ev[i]): lb[k]["result"] for i, k in match(ev, lb, 15)}
    for e in events:
        if e["reason"] not in ("through_rim", "fell_without_net"):
            continue
        t = "除外区間" if any(e is x for x in ev_out) else truth.get(id(e), "正解なし")
        rows.append(dict(slot=run.parent.name, run=run, rim=rim, frames=frames, e=e, truth=t))

for r in rows:
    r["caught"] = r["e"]["reason"] == "fell_without_net"
caught = sorted([r for r in rows if r["caught"]], key=lambda r: -r["e"]["descent_rimw_per_frame"])
passed = sorted([r for r in rows if not r["caught"]], key=lambda r: -r["e"]["descent_rimw_per_frame"])
lim = FROZEN["max_descent_rimw_per_frame"]


def tag(r):
    t = r["truth"]
    return JP.get(t, t)


def sheet(items, name, title):
    n_col = 7
    fig, axes = plt.subplots(len(items), n_col, figsize=(n_col*1.9, 2.25*len(items)+0.5), squeeze=False)
    caps = {}
    for row, (no, r) in zip(axes, items):
        e, rim, fr = r["e"], r["rim"], r["frames"]
        cap = caps.setdefault(r["run"], cv2.VideoCapture(str(r["run"]/"raw.mp4")))
        cx, ry, w = (rim[0]+rim[2])/2, (rim[1]+rim[3])/2, rim[2]-rim[0]
        side = int(max(200, 4.4*w))
        X = int(min(max(0, cx-side/2), 1280-side)); Y = int(min(max(0, ry-0.4*side), 720-side))
        conf = e["frame_id"]
        ids = list(range(conf-n_col+3, conf+3))   # 確定の5フレーム前〜2フレーム後
        for ax, i in zip(row, ids):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, img = cap.read()
            if not ok:
                ax.axis("off"); continue
            cv2.rectangle(img, (round(rim[0]), round(rim[1])), (round(rim[2]), round(rim[3])), (0, 220, 255), 1)
            cv2.line(img, (X, round(ry+25)), (X+side, round(ry+25)), (255, 160, 0), 1)   # 確定の線（リング+25px）
            b = fr[i]["bbox"] if i < len(fr) else None
            if b:
                cv2.rectangle(img, (round(b[0]), round(b[1])), (round(b[2]), round(b[3])), (0, 0, 255), 1)
                c = (round((b[0]+b[2])/2), round((b[1]+b[3])/2)); cv2.circle(img, c, 2, (0, 0, 255), -1)
            ax.imshow(img[Y:Y+side, X:X+side, ::-1]); ax.set_xticks([]); ax.set_yticks([])
            mark = ("  横切り" if i == e["crossed_frame"] else "")+("  ◀確定" if i == conf else "")
            src = fr[i]["source"] if i < len(fr) else ""
            ax.set_title(f"{i}{mark}\n{src}", fontsize=7)
            if i == conf:
                for s in ax.spines.values():
                    s.set_edgecolor("red"); s.set_linewidth(2)
        row[0].set_ylabel(f"[{no}] {r['slot']}\n正解: {tag(r)}\n速さ {e['descent_rimw_per_frame']:.3f}", fontsize=8,
                          rotation=0, ha="right", va="center", labelpad=6)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 1-0.35/fig.get_figheight()))
    fig.savefig(HERE/name, dpi=110); plt.close(fig)
    for c in caps.values():
        c.release()
    print("saved", name, len(items))


def write_group(group, prefix, label):
    items = list(enumerate(group, 1))
    for s in range(0, len(items), 10):
        part = items[s:s+10]
        sheet(part, f"{prefix}_{s//10+1}.png",
              f"{label}（速さの大きい順 {part[0][0]}〜{part[-1][0]}／{len(items)}本）　"
              f"赤枠=判定に使った位置、黄枠=リング、橙線=確定の線（リング+25px）、速さ=リング幅/フレーム、閾値 {lim}")


write_group(caught, "caught", "引っかかった（v2 で失敗に変更）")
write_group(passed, "passed", "引っかからなかった（v2 でも成功）")

with open(HERE/"shots.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["group", "no", "slot", "start_frame", "crossed_frame", "cross_t", "confirm_frame", "descent_rimw_per_frame",
                "v2_reason", "truth"])
    for g, grp in (("caught", caught), ("passed", passed)):
        for no, r in enumerate(grp, 1):
            e = r["e"]
            w.writerow([g, no, r["slot"], e["start_frame"], e["crossed_frame"], round(e["cross_t"], 2) if e["cross_t"] else "",
                        e["frame_id"], round(e["descent_rimw_per_frame"], 4) if e["descent_rimw_per_frame"] is not None else "",
                        e["reason"], r["truth"]])
for name, grp in (("引っかかった", caught), ("引っかからなかった", passed)):
    cnt = {}
    for r in grp:
        cnt[tag(r)] = cnt.get(tag(r), 0)+1
    print(name, len(grp), cnt)
