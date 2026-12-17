"""【参考の確認、2026-12-17】12/14 で学習した「ネットの中／外」の分類モデルを、撮り方の違う experiment10〜12 にかける。

目的: 画角が違っても「ボールに網目がかかっているか」を見分けられるか（12/14 だけの手がかりに頼っていないか）を見る。
決めたこと（結果を見る前）:
- モデル: train_net_cls.py と同じ設定で、12/14 の 53 本全部を使い種 0 で学習して固定（final_model.pt）。
- 対象: data/shot_labels_visual.csv の 27 本（Claude が目で付けた正解。本人の確認はまだ）。
  ボールの位置は experiment10 が手で付けた正解（experiment10_gt.csv の visible）、experiment11・12 は
  11/26 に流した追跡（shot_models_20261126/exp*_model1、画面全体 704）の frames.jsonl。
  v1m0 をかけ、正解の区間（start−15〜end+15）と重なる判定のうち、「枠の中を横切って成功」としたものを使う（12/14 と同じ決まり）。
- 切り出し: リングの幅 w に合わせる。12/14（w=46）の ±60・上45・下95 と同じ比率（横 ±1.304w、上 0.978w、下 2.065w）で切り、
  192×224 に拡大縮小する。横切ったフレームの −2〜+6 の 9 枚、確率の平均が 0.5 を超えたら外。
出力（このフォルダ、既にあれば止まる）: final_model.pt、exp_transfer.json、exp_transfer.png
"""
import csv, json, random, sys
from pathlib import Path
import cv2, numpy as np, torch, torch.nn as nn, torchvision
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
HERE = Path(__file__).parent
LT = HERE.parents[1]
MID = LT.parent/"basketball_tracking_midterm"
sys.path.insert(0, str(LT))
from gym.gym_common import read_json, run_dirs  # noqa: E402
from v2.shot_v2 import ShotJudge  # noqa: E402
from shot.evaluate_realtime_shots import apply_excluded, load_excluded, load_labels, match  # noqa: E402

OUT = HERE/"exp_transfer.json"
if OUT.exists():
    sys.exit(f"{OUT} が既にあります。上書きしません")
BEFORE, AFTER, SIZE = 2, 6, (192, 224)   # (幅, 高さ)
RX, RUP, RDOWN = 60/46, 45/46, 95/46
EPOCHS, BATCH, LR, SEED = 15, 32, 1e-4, 0
dev = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def crop(img, rim):
    cx, ry, w = (rim[0]+rim[2])/2, (rim[1]+rim[3])/2, rim[2]-rim[0]
    x1, x2, y1, y2 = (int(round(v)) for v in (cx-RX*w, cx+RX*w, ry-RUP*w, ry+RDOWN*w))
    pad = cv2.copyMakeBorder(img, 200, 200, 200, 200, cv2.BORDER_CONSTANT, value=(128, 128, 128))
    t = pad[y1+200:y2+200, x1+200:x2+200]
    return cv2.resize(t, SIZE, interpolation=cv2.INTER_LINEAR)[:, :, ::-1].copy()


def window(video, rim, crossed):
    cap = cv2.VideoCapture(str(video)); out = []
    for f in range(crossed-BEFORE, crossed+AFTER+1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read(); out.append(crop(img, rim))
    cap.release()
    return np.stack(out)


def to_tensor(arr):
    return (torch.from_numpy(arr).permute(0, 3, 1, 2).float()/255.-MEAN)/STD


def augment(x, g):
    out = torch.empty_like(x)
    for i in range(x.shape[0]):
        dx, dy = (int(v) for v in torch.randint(-6, 7, (2,), generator=g))
        out[i] = torch.roll(x[i], shifts=(dy, dx), dims=(1, 2))
    n = x.shape[0]
    b = (torch.rand(n, 1, 1, 1, generator=g)-0.5)*0.4; c = 1+(torch.rand(n, 1, 1, 1, generator=g)-0.5)*0.4
    m = out.mean(dim=(1, 2, 3), keepdim=True)
    return (out-m)*c+m+b/STD.mean()


# ---- 12/14 の 53 本で学習して固定 ----
train = []
for run in run_dirs(LT/"results/gym_20261214"):
    if not (run/"shot_labels.csv").is_file():
        continue
    rim = [float(v) for v in str(read_json(run/"run_config.json")["args"]["rim"]).split(",")]
    j = ShotJudge(rim, 30., margin_halfwidths=0.)
    for line in (run/"frames.jsonl").open(encoding="utf-8"):
        r = json.loads(line); b = r["bbox"]
        j.update(r["frame_id"], None if b is None else ((b[0]+b[2])/2, (b[1]+b[3])/2))
    ev, lb, _, _ = apply_excluded(j.events, load_labels(run), load_excluded(run))
    for i, k in match(ev, lb, 15):
        if ev[i]["result"] == "made" and ev[i]["crossed_frame"] is not None:
            train.append((window(run/"raw.mp4", rim, ev[i]["crossed_frame"]), 0 if lb[k]["result"] == "made" else 1))
assert (sum(y == 0 for _, y in train), sum(y == 1 for _, y in train)) == (42, 11)
torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
X = torch.cat([to_tensor(a) for a, _ in train]); Y = torch.cat([torch.full((len(a),), y) for a, y in train])
w = torch.tensor([len(Y)/(2*(Y == 0).sum()), len(Y)/(2*(Y == 1).sum())]).float().to(dev)
model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, 2); model.to(dev)
opt = torch.optim.Adam(model.parameters(), lr=LR); lossf = nn.CrossEntropyLoss(weight=w)
g = torch.Generator().manual_seed(SEED*100+99)
for ep in range(EPOCHS):
    model.train(); perm = torch.randperm(len(X), generator=g)
    for s in range(0, len(X), BATCH):
        b = perm[s:s+BATCH]
        opt.zero_grad(); loss = lossf(model(augment(X[b], g).to(dev)), Y[b].to(dev)); loss.backward(); opt.step()
model.eval()
torch.save(model.state_dict(), HERE/"final_model.pt")
print("12/14 の 53 本で学習して固定しました（final_model.pt）")

# ---- experiment10〜12 ----
def positions(video_name):
    if video_name == "experiment10":
        out = {}
        for r in csv.DictReader((MID/"data/experiment10_gt.csv").open(encoding="utf-8-sig")):
            if r["status"] == "visible":
                out[int(r["frame_id"])] = ((float(r["x1"])+float(r["x2"]))/2, (float(r["y1"])+float(r["y2"]))/2)
        return out, 2512, "手で付けた位置"
    e = video_name[-2:]
    path = next((MID/f"results/shot_models_20261126/exp{e}_model1").glob("realtime_*/frames.jsonl"))
    out, n = {}, 0
    for line in path.open(encoding="utf-8"):
        r = json.loads(line); n += 1; b = r["bbox"]
        if b:
            out[r["frame_id"]] = ((b[0]+b[2])/2, (b[1]+b[3])/2)
    return out, n, "追跡（model1）"


labels = list(csv.DictReader((MID/"data/shot_labels_visual.csv").open(encoding="utf-8")))
rows, skipped = [], []
for vid in ("experiment10", "experiment11", "experiment12"):
    L = [l for l in labels if l["video"] == vid]
    rim = [float(L[0][k]) for k in ("rim_x1", "rim_y1", "rim_x2", "rim_y2")]
    pos, n, src = positions(vid)
    j = ShotJudge(rim, 30., margin_halfwidths=0.)
    for f in range(n):
        j.update(f, pos.get(f))
    for l in L:
        s, e = int(l["start_frame"]), int(l["end_frame"])
        evs = [x for x in j.events if x["frame_id"] >= s-15 and x["start_frame"] <= e+15]
        use = [x for x in evs if x["result"] == "made" and x["crossed_frame"] is not None]
        if not use:
            skipped.append(dict(video=vid, start=s, truth=l["result"], v1m0=[f"{x['result']}:{x['reason']}" for x in evs] or "判定なし"))
            continue
        x = use[0]
        imgs = window(MID.parent/f"編集済み元データ/{vid}_編集.mp4", rim, x["crossed_frame"])
        with torch.no_grad():
            p = torch.softmax(model(to_tensor(imgs).to(dev)), 1)[:, 1].cpu().numpy()
        rows.append(dict(video=vid, start=s, crossed=x["crossed_frame"], truth=l["result"], note=l["note"], positions=src,
                         rim_w=rim[2]-rim[0], prob_out=round(float(p.mean()), 3), frame_probs=[round(float(v), 2) for v in p],
                         pred="miss" if p.mean() > 0.5 else "made", imgs=imgs))
for r in rows:
    print(r["video"], r["start"], "正解", r["truth"], "→ 外の確率", r["prob_out"], "判定", r["pred"], r["frame_probs"])
print("対象外:", len(skipped))
for s in skipped:
    print("  ", s)
summary = dict(used=len(rows), made_kept=sum(r["truth"] == "made" and r["pred"] == "made" for r in rows),
               made_total=sum(r["truth"] == "made" for r in rows), miss_caught=sum(r["truth"] == "miss" and r["pred"] == "miss" for r in rows),
               miss_total=sum(r["truth"] == "miss" for r in rows))
print(summary)
OUT.write_text(json.dumps(dict(summary=summary, rows=[{k: v for k, v in r.items() if k != "imgs"} for r in rows], skipped=skipped),
                          ensure_ascii=False, indent=1), encoding="utf-8")
if rows:
    fig, axes = plt.subplots(len(rows), 9, figsize=(9*1.2, 1.5*len(rows)+0.5), squeeze=False)
    for row, r in zip(axes, rows):
        for k, ax in enumerate(row):
            ax.imshow(r["imgs"][k]); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{k-BEFORE:+d}  {r['frame_probs'][k]:.2f}", fontsize=7)
        row[0].set_ylabel(f"{r['video'][-2:]} {r['crossed']}\n正解 {r['truth']}\n外 {r['prob_out']:.2f}", fontsize=7,
                          rotation=0, ha="right", va="center")
    fig.suptitle("experiment10〜12（12/14 で学習したモデル）　列の上: 横切りからの差・外の確率", fontsize=9)
    fig.tight_layout(); fig.savefig(HERE/"exp_transfer.png", dpi=110)
