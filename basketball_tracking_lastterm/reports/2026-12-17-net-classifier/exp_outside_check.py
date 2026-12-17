"""【参考、exp_transfer.py の結果を見た後に追加】固定したモデル（final_model.pt）が、experiment10〜12 で「外」と言えるかを見る。
exp_transfer.py の対象は成功 9 本だけで、何でも「中」と言うモデルとの区別が付かないため。
対象: v1m0 が passed_outside_rim（リングの線を枠の外で横切った）とした失敗。横切ったフレーム（判定のフレーム）の −2〜+6。
学習に無い種類の場面なので、「外」と言えなくても方法の失敗とは限らない（参考）。
"""
import importlib.util, json, sys, csv
from pathlib import Path
import torch, torchvision, torch.nn as nn
sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).parent
src = (HERE/"exp_transfer.py").read_text(encoding="utf-8")
head = src.split("# ---- 12/14 の 53 本で学習して固定 ----")[0].replace('if OUT.exists():\n    sys.exit(f"{OUT} が既にあります。上書きしません")\n', "")
tail_funcs = src.split("# ---- experiment10〜12 ----")[1].split("labels = list(")[0]
exec(head + tail_funcs)
model = torchvision.models.resnet18(); model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load(HERE/"final_model.pt", map_location=dev)); model.to(dev).eval()
labels = list(csv.DictReader((MID/"data/shot_labels_visual.csv").open(encoding="utf-8")))
res = []
for vid in ("experiment10", "experiment11", "experiment12"):
    L = [l for l in labels if l["video"] == vid]
    rim = [float(L[0][k]) for k in ("rim_x1", "rim_y1", "rim_x2", "rim_y2")]
    pos, n, _ = positions(vid)
    j = ShotJudge(rim, 30., margin_halfwidths=0.)
    for f in range(n):
        j.update(f, pos.get(f))
    for e in j.events:
        if e["reason"] != "passed_outside_rim":
            continue
        imgs = window(MID.parent/f"編集済み元データ/{vid}_編集.mp4", rim, e["frame_id"])
        with torch.no_grad():
            p = torch.softmax(model(to_tensor(imgs).to(dev)), 1)[:, 1].cpu().numpy()
        res.append(dict(video=vid, frame=e["frame_id"], prob_out=round(float(p.mean()), 3), frame_probs=[round(float(v), 2) for v in p], imgs=imgs))
        print(vid, e["frame_id"], "外の確率", res[-1]["prob_out"], res[-1]["frame_probs"])
print(f"外と判定: {sum(r['prob_out'] > 0.5 for r in res)}/{len(res)}")
(HERE/"exp_outside_check.json").write_text(json.dumps([{k: v for k, v in r.items() if k != "imgs"} for r in res], ensure_ascii=False, indent=1), encoding="utf-8")
fig, axes = plt.subplots(len(res), 9, figsize=(9*1.2, 1.5*len(res)+0.5), squeeze=False)
for row, r in zip(axes, res):
    for k, ax in enumerate(row):
        ax.imshow(r["imgs"][k]); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{k-BEFORE:+d}  {r['frame_probs'][k]:.2f}", fontsize=7)
    row[0].set_ylabel(f"{r['video'][-2:]} {r['frame']}\n外 {r['prob_out']:.2f}", fontsize=7, rotation=0, ha="right", va="center")
fig.suptitle("experiment10〜12 のリングの外を横切った失敗（参考）", fontsize=9); fig.tight_layout(); fig.savefig(HERE/"exp_outside_check.png", dpi=110)
