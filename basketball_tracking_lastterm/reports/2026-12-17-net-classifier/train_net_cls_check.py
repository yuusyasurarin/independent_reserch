"""【追加の確認、12/17 の結果を見た後に追加】train_net_cls.py と同じ設定で、切り出しの下端（--down）と使うフレーム（--frames）だけを変える。
種0〜2 の「外」の多くが、ネットに届く前の −2 フレームで既に確率 1.00 だったため、ネット以外の手がかり
（リングの下に写る選手の手など）で当てていないかを確かめる。

元の説明:
リング周りの切り出し画像で「ネットの中／外」を分ける分類モデルを、シュート単位の5分割交差検証で試す（2026-12-17、開発の試し）。

設定は結果を見る前にここで決めた。結果を見て変えた場合は、その旨を記録に残す。
- データ: 12/14（results/gym_20261214 の採点した13回）で、v1m0 がリングの枠の中を横切って成功とした判定のうち、
  本人の正解と対応が付いた 53 本（中=本人の正解が成功 42 本、外=失敗 11 本）。net_crop_check/net_crops.py と同じ選び方。
  12/08 は表示用の映像（枠・軌跡の描き込みあり）しかないので使わない。
- 画像: リングの枠を中心に横 ±60px、縦 リングの線の上 45px〜下 95px（120×140）を切り出し、1.6 倍（192×224）にする。
  1 本につき横切ったフレームの 2 つ前〜6 つ後の 9 枚。学習はフレームごと（ラベルはそのシュートの中／外）。
- 分割: シュート単位で 5 組（中・外の割合をそろえる、乱数の種で決める）。1 組を確認用、残り 4 組で学習、を 5 回。
  同じシュートのフレームが学習と確認の両方に入ることはない。
- モデル: torchvision の ResNet18（ImageNet で学習済み）の最後の層を 2 クラスに替えて、全体を調整する。
  Adam lr 1e-4、15 エポック、バッチ 32、クラスの重み（本数の逆比）付きの交差エントロピー。
  水増し: 平行移動 ±6px、明るさ・コントラスト ±20%。左右反転はしない（リングと板の位置関係が変わるため）。
- シュートの判定: 9 枚の「外」の確率の平均が 0.5 を超えたら外（失敗）。閾値は 0.5 に固定。
- 乱数の種: 0, 1, 2 の 3 通りをすべて報告する（良いものを選ばない）。主な結果は種 0。
- 比べる相手: 同じ 53 本での v1m0（全部成功と判定）と v2（速さの判定）。正しく判定できた本数、
  外を見抜いた本数、中を外と誤った本数、McNemar の正確検定（両側）。
- 注意: 12/14 は v2 の評価に使ったデータ。この結果は開発（試し）であって、事前に固定した評価ではない。
出力（このフォルダ、既にあれば止まる）: cv_results.json、cv_shots.csv
"""
import csv, json, math, random, sys
from pathlib import Path
import cv2, numpy as np, torch, torch.nn as nn, torchvision

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).parent
LT = HERE.parents[1]
sys.path.insert(0, str(LT))
from gym.gym_common import read_json, run_dirs  # noqa: E402
from v2.shot_v2 import ShotJudge, ShotJudgeV2  # noqa: E402
from shot.evaluate_realtime_shots import apply_excluded, load_excluded, load_labels, match  # noqa: E402

import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--down", type=int, default=95); ap.add_argument("--frames", default="")
ap.add_argument("--name", required=True); A = ap.parse_args()
OUT = HERE/f"cv_check_{A.name}.json"
if OUT.exists():
    sys.exit(f"{OUT} が既にあります。上書きしません")
BEFORE, AFTER, CW, CUP, CDOWN, SCALE = 2, 6, 60, 45, A.down, 1.6
K, EPOCHS, BATCH, LR, SEEDS, SPLIT_SEED = 5, 15, 32, 1e-4, [0, 1, 2], 20261217
KEEP = [int(v) for v in A.frames.split(',')] if A.frames else []
dev = "cuda" if torch.cuda.is_available() else "cpu"


def centres(frames):
    for r in frames:
        b = r["bbox"]
        yield r["frame_id"], None if b is None else ((b[0]+b[2])/2, (b[1]+b[3])/2)


# ---- データ ----
shots = []
for run in run_dirs(LT/"results/gym_20261214"):
    if not (run/"shot_labels.csv").is_file():
        continue
    rim = [float(v) for v in str(read_json(run/"run_config.json")["args"]["rim"]).split(",")]
    frames = [json.loads(l) for l in (run/"frames.jsonl").open(encoding="utf-8")]
    j1, j2 = ShotJudge(rim, 30., margin_halfwidths=0.), ShotJudgeV2(rim, 30.)
    for f, c in centres(frames):
        j1.update(f, c); j2.update(f, c)
    labels, ranges = load_labels(run), load_excluded(run)
    ev, lb, _, _ = apply_excluded(j1.events, labels, ranges)
    ev2, lb2, _, _ = apply_excluded(j2.events, labels, ranges)
    v2_by_label = {lb2[k]["frame"]: ev2[i]["result"] for i, k in match(ev2, lb2, 15)}
    cap = cv2.VideoCapture(str(run/"raw.mp4"))
    cx, ry = (rim[0]+rim[2])/2, (rim[1]+rim[3])/2
    for i, k in match(ev, lb, 15):
        e = ev[i]
        if e["result"] != "made" or e["crossed_frame"] is None:
            continue
        imgs = []
        for f in range(e["crossed_frame"]-BEFORE, e["crossed_frame"]+AFTER+1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read()
            t = img[int(round(ry-CUP)):int(round(ry-CUP))+CUP+CDOWN, int(round(cx-CW)):int(round(cx-CW))+2*CW]
            imgs.append(cv2.resize(t, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_LINEAR)[:, :, ::-1].copy())
        shots.append(dict(slot=run.parent.name, crossed=e["crossed_frame"], label_frame=lb[k]["frame"],
                          y=0 if lb[k]["result"] == "made" else 1, v2=v2_by_label.get(lb[k]["frame"]),
                          imgs=np.stack([im for d, im in zip(range(-BEFORE, AFTER+1), imgs) if not KEEP or d in KEEP])))
    cap.release()
n_in, n_out = sum(s["y"] == 0 for s in shots), sum(s["y"] == 1 for s in shots)
print(f"シュート {len(shots)}（中 {n_in}、外 {n_out}）、画像 {sum(len(s['imgs']) for s in shots)} 枚、{dev}")
assert (n_in, n_out) == (42, 11), "net_crop_check の数と違う"
assert all(len(s["imgs"]) == (len(KEEP) or BEFORE+AFTER+1) for s in shots)

# ---- 5 組に分ける（中・外それぞれを順に配る）----
rng = random.Random(SPLIT_SEED)
fold = {}
for y in (0, 1):
    idx = [i for i, s in enumerate(shots) if s["y"] == y]; rng.shuffle(idx)
    for r, i in enumerate(idx):
        fold[i] = r % K
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_tensor(arr):
    return (torch.from_numpy(arr).permute(0, 3, 1, 2).float()/255.-MEAN)/STD


def augment(x, g):
    n = x.shape[0]
    out = torch.empty_like(x)
    for i in range(n):
        dx, dy = (int(v) for v in torch.randint(-6, 7, (2,), generator=g))
        out[i] = torch.roll(x[i], shifts=(dy, dx), dims=(1, 2))
    b = (torch.rand(n, 1, 1, 1, generator=g)-0.5)*0.4
    c = 1+(torch.rand(n, 1, 1, 1, generator=g)-0.5)*0.4
    m = out.mean(dim=(1, 2, 3), keepdim=True)
    return (out-m)*c+m+b/STD.mean()


def run_seed(seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    probs = {}
    for k in range(K):
        tr = [i for i in range(len(shots)) if fold[i] != k]
        te = [i for i in range(len(shots)) if fold[i] == k]
        X = torch.cat([to_tensor(shots[i]["imgs"]) for i in tr])
        Y = torch.cat([torch.full((len(shots[i]["imgs"]),), shots[i]["y"]) for i in tr])
        w = torch.tensor([len(Y)/(2*(Y == 0).sum()), len(Y)/(2*(Y == 1).sum())]).float().to(dev)
        model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        lossf = nn.CrossEntropyLoss(weight=w)
        g = torch.Generator().manual_seed(seed*100+k)
        for ep in range(EPOCHS):
            model.train()
            perm = torch.randperm(len(X), generator=g)
            for s in range(0, len(X), BATCH):
                b = perm[s:s+BATCH]
                xb = augment(X[b], g).to(dev); yb = Y[b].to(dev)
                opt.zero_grad(); loss = lossf(model(xb), yb); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            for i in te:
                p = torch.softmax(model(to_tensor(shots[i]["imgs"]).to(dev)), 1)[:, 1].cpu().numpy()
                probs[i] = p
        print(f"  種 {seed} 組 {k}: 学習 {len(tr)} 本、確認 {len(te)} 本")
    return probs


def mcnemar(a_ok, b_ok):
    b = sum(x and not y for x, y in zip(a_ok, b_ok)); c = sum(y and not x for x, y in zip(a_ok, b_ok))
    n = b+c
    if n == 0:
        return dict(only_a=b, only_b=c, p=1.0)
    p = min(1.0, 2*sum(math.comb(n, i) for i in range(0, min(b, c)+1))/2**n)
    return dict(only_a=b, only_b=c, p=p)


def wilson(x, n, z=1.96):
    if n == 0:
        return None
    p = x/n; d = 1+z*z/n; c = (p+z*z/(2*n))/d; h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [round(c-h, 3), round(c+h, 3)]


ys = [s["y"] for s in shots]
v1m0_ok = [y == 0 for y in ys]
v2_ok = [(s["v2"] == "miss") == (s["y"] == 1) for s in shots]
assert all(s["v2"] in ("made", "miss") for s in shots)
result = dict(settings=dict(check=A.name, down=A.down, frames=A.frames or "all", before=BEFORE, after=AFTER, crop=f"{2*CW}x{CUP+CDOWN} x{SCALE}", folds=K, epochs=EPOCHS, batch=BATCH,
                            lr=LR, seeds=SEEDS, split_seed=SPLIT_SEED, threshold=0.5, model="resnet18 imagenet"),
              shots=len(shots), n_in=n_in, n_out=n_out,
              v1m0=dict(correct=sum(v1m0_ok), out_caught=0, in_wrong=0),
              v2=dict(correct=sum(v2_ok), out_caught=sum(s["v2"] == "miss" and s["y"] == 1 for s in shots),
                      in_wrong=sum(s["v2"] == "miss" and s["y"] == 0 for s in shots)), seeds={})
rows = []
for seed in SEEDS:
    probs = run_seed(seed)
    pred = [int(probs[i].mean() > 0.5) for i in range(len(shots))]
    ok = [p == y for p, y in zip(pred, ys)]
    frame_ok = sum(int((probs[i] > 0.5).sum()) if ys[i] == 1 else int((probs[i] <= 0.5).sum()) for i in range(len(shots)))
    r = dict(correct=sum(ok), correct_ci=wilson(sum(ok), len(ok)),
             out_caught=sum(p == 1 and y == 1 for p, y in zip(pred, ys)), in_wrong=sum(p == 1 and y == 0 for p, y in zip(pred, ys)),
             frame_correct=frame_ok, frames=sum(len(probs[i]) for i in range(len(shots))),
             vs_v1m0=mcnemar(ok, v1m0_ok), vs_v2=mcnemar(ok, v2_ok))
    result["seeds"][str(seed)] = r
    print(f"種 {seed}:", json.dumps(r, ensure_ascii=False))
    for i, s in enumerate(shots):
        rows.append([seed, s["slot"], s["crossed"], s["label_frame"], "外" if s["y"] else "中", fold[i],
                     round(float(probs[i].mean()), 3), " ".join(f"{p:.2f}" for p in probs[i]), "外" if pred[i] else "中", s["v2"]])
print("v1m0:", result["v1m0"], " v2:", result["v2"])
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
with open(HERE/f"cv_check_{A.name}_shots.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["seed", "slot", "crossed_frame", "label_frame", "truth", "fold", "mean_prob_out", "frame_probs_out", "pred", "v2"])
    w.writerows(rows)
print("書き出しました:", OUT)
