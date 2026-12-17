"""実験レポート用の画像（2026-12-17 夜、非公開：選手が写る）。12/14 A02_g_172139 の生映像と、AC 電源での流し直しの記録を使う。

  番号と名前は実験レポートのもの（2026-12-18 に ⑤ 等速予測検出法を足して①〜⑦に振り直した）。ファイル名は前のまま。
  ① m1_b_missed.png        ① 全フレーム検出法（b）が、ボールが見えるのに枠を出さなかったフレーム（正解の 235 枚のうち）
  ② m2_every3_seq.png      ② 間引き検出・枠保持法（b の記録から作ったもの。実際に動かした記録の図は m2_run_image.py）。3 フレームに 1 回 YOLO・間は枠を置いたまま：置いた枠と、そのフレームの本当の位置（b の YOLO）のずれ
  ③ m3_g_strip.png         ③ LK 適応検出法（g）：YOLO をかけたフレーム、LK で追ったフレーム、bridge で置き換えたフレームの並び
  ③④⑤ m4_compare_*.png    同じフレームで、bridge の前の ③ LK・④ テンプレート・⑤ 等速の予測の位置、と bridge の後
  ③⑤ m4_gt_examples.png  正解のフレームで、③ LK は当たり・⑤ 等速の予測は外れ（bridge の前）の例
  ⑥ m5_roi30_*.png         ⑥ ROI 全フレーム検出法（roi30）：ROI の窓（約 427px 四方）と、b が見逃したのに roi30 が当てたフレーム
  ⑦ m6_full30_filled.png   ⑦ 全フレーム検出＋補間法（full30）：b が見逃したのに、補間で当たったフレーム
     m6_full30_false.png   ⑦：ボールが無いのに枠を出したフレーム（b は出していない）
例の選び方はスクリプトの中に書いた決まり（数値の大小）で自動で選ぶ。出力（既にあれば止まる）: img/
"""
import csv, json, math, statistics, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
import cv2

HERE = Path(__file__).resolve().parent
LT = HERE.parents[1]
sys.path.insert(0, str(LT/"reports/2026-12-14-gym/box_eval"))
import evaluate_boxes as EB  # noqa: E402

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
sys.stdout.reconfigure(encoding="utf-8")
OUT = HERE/"img"
if OUT.exists():
    sys.exit(f"{OUT} が既にあります")
OUT.mkdir()
R = LT/"results"
RUN = next((R/"gym_20261214/A02_g_172139").glob("realtime_*"))
PF = LT/"reports/2026-12-16-bridge-sources/a02_replay_20261216"
cap = cv2.VideoCapture(str(RUN/"raw.mp4")); POS = [-1]


def frame(f):
    if f != POS[0]+1:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, img = cap.read(); POS[0] = f
    return img[:, :, ::-1] if ok else None


user = EB.read_labels(LT/"reports/2026-12-14-gym/box_eval/labels_user.csv")
vis = sorted(k for k, (s, _) in user.items() if s == "visible")
absn = sorted(k for k, (s, _) in user.items() if s == "absent")
b_rows = EB.read_run(R/"gym_20261214_replay/A02_g_172139/b")[1]
B = {r["frame_id"]: (tuple(r["bbox"]) if r["bbox"] else None) for r in b_rows}
B_SRC = {r["frame_id"]: r["source"] for r in b_rows}


def load_pf(m):
    rows = list(csv.DictReader((PF/f"per_frame_{m}.csv").open(encoding="utf-8")))
    box = lambda s: tuple(map(float, s.split())) if s else None  # noqa: E731
    return ({int(r["frame_id"]): box(r["online_bbox"]) for r in rows}, {int(r["frame_id"]): box(r["final_bbox"]) for r in rows},
            {int(r["frame_id"]): r["online_source"] for r in rows}, {int(r["frame_id"]): r["final_source"] for r in rows},
            {int(r["frame_id"]): r["yolo_executed"] == "1" for r in rows})


PFD = {m: load_pf(m) for m in ("g", "template", "nolk", "roi30", "full30")}
C = EB.center
COL = dict(gt="#ffd400", yolo="#1f77b4", hold="#d62728", before="#ff7f0e", after="#2ca02c", lk="#1f77b4", tmpl="#9467bd", nolk="#d62728", roi="#17becf")


def crop_box(cx, cy, w, h):
    x1 = int(min(max(0, cx-w/2), 1280-w)); y1 = int(min(max(0, cy-h/2), 720-h))
    return x1, y1, w, h


def show(ax, f, win, title=None, fs=8):
    x1, y1, w, h = win
    ax.imshow(frame(f)[y1:y1+h, x1:x1+w]); ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=fs)
    return x1, y1


def rect(ax, b, off, color, ls="-", lw=1.8):
    if b is None:
        return
    ax.add_patch(Rectangle((b[0]-off[0], b[1]-off[1]), b[2]-b[0], b[3]-b[1], fill=False, ec=color, ls=ls, lw=lw))


def gtcircle(ax, gt, off):
    """本人が CVAT で付けた正解の四角をそのまま描く（2026-12-18 に円から変更。色は方式の枠と分けるため黄色）。"""
    ax.add_patch(Rectangle((gt[0]-off[0], gt[1]-off[1]), gt[2]-gt[0], gt[3]-gt[1], fill=False, ec=COL["gt"], lw=1.8, ls=":"))


def save(fig, name, note):
    fig.text(0.01, 0.005, note, fontsize=7.5, color="0.3", va="bottom")
    fig.savefig(OUT/name, dpi=130, bbox_inches="tight"); plt.close(fig); print("saved", name)


def grid(frames, ncol, draw, name, suptitle, note, size=170):
    n = len(frames); nrow = math.ceil(n/ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol*1.75, nrow*2.15+0.6))
    axes = [axes] if n == 1 else list(getattr(axes, "flat", axes))
    for ax, f in zip(axes, frames):
        draw(ax, f, size)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(suptitle, fontsize=11); fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    save(fig, name, note)


# ---- ① b が見逃したフレーム ----
m1 = [k for k in vis if B[k] is None]
def d1(ax, f, s):
    gt = user[f][1]; off = show(ax, f, crop_box(*C(gt), s, s), f"f{f}（{'間引き' if B_SRC[f] == 'dropped' else '検出なし'}）")
    gtcircle(ax, gt, off)
grid(m1, 7, d1, "m1_b_missed.png", f"① 全フレーム検出法（b）が、ボールが見えるのに枠を出さなかったフレーム（正解で見える 235 枚中 {len(m1)} 枚）",
     "黄色の点線の四角 = 本人が CVAT で付けた正解の枠。12/14 A02、AC 電源での流し直し。")

# ---- ② 3 フレームに 1 回 YOLO・間は枠を置いたまま（位置 0：フレーム番号が 3 の倍数で YOLO）----
cands = []
for k in range(0, 9840-3, 3):
    seq = [B.get(k+i) for i in range(4)]
    if all(seq):
        w = seq[2][2]-seq[2][0]
        d2 = math.dist(C(seq[0]), C(seq[2]))/(w/2)
        cands.append((d2, k))
cands.sort()
qs = [cands[int(q*(len(cands)-1))] for q in (0.5, 0.75, 0.9)]
fig, axes = plt.subplots(3, 4, figsize=(9.2, 7.4))
for row, (d2, k) in enumerate(qs):
    pts = [C(B[k+i]) for i in range(4)]
    cx, cy = statistics.mean(p[0] for p in pts), statistics.mean(p[1] for p in pts)
    span = max(max(p[0] for p in pts)-min(p[0] for p in pts), max(p[1] for p in pts)-min(p[1] for p in pts))
    s = int(max(140, span+90)); win = crop_box(cx, cy, s, s)
    for i in range(4):
        f = k+i; ax = axes[row][i]
        held = B[k] if i < 3 else B[k+3]
        lab = "YOLO" if i in (0, 3) else f"置いたまま（+{i}）"
        off = show(ax, f, win, f"f{f}  {lab}", 8.5)
        if i in (1, 2):
            rect(ax, B[f], off, COL["yolo"], "--", 1.2)
            dd = math.dist(C(B[k]), C(B[f]))/((B[f][2]-B[f][0])/2)
            ax.text(3, s-6, f"ずれ {dd:.1f}×半径", color="white", fontsize=8, bbox=dict(fc="black", alpha=0.55, lw=0))
        rect(ax, held, off, COL["hold"])
    axes[row][0].set_ylabel(f"ずれの{['中央値', '75%点', '90%点'][row]}の例", fontsize=9)
fig.suptitle("② 間引き検出・枠保持法（3フレームに1回だけ YOLO、間は枠を置いたまま）：置いた枠（赤）と、そのフレームの本当の位置（青の点線、毎フレーム YOLO の結果）", fontsize=10)
fig.tight_layout(rect=(0, 0.03, 1, 0.96))
save(fig, "m2_every3_seq.png", "「ずれ」は、置いた枠の中心と本当の位置の中心の距離を、ボールの半径で割ったもの（1 を超えると中心がボールの外）。例は、2 フレーム後のずれの大きさの中央値・75%点・90%点の場面を自動で選んだ。")

# ---- ③ g の並び ----
on, fin, osrc, fsrc, yex = PFD["g"]
best = None
for s0 in range(0, 9840-12):
    fr = range(s0, s0+12)
    if not all(fin[f] for f in fr):
        continue
    ny = sum(osrc[f].startswith("YOLO") for f in fr); nlk = sum(osrc[f] == "LK" for f in fr)
    moved = math.dist(C(fin[s0]), C(fin[s0+11]))
    rep = sum(osrc[f] == "LK" and fin[f] and on[f] and math.dist(C(on[f]), C(fin[f])) > 3 for f in fr)
    if ny >= 3 and nlk >= 4 and rep >= 2:
        sc = moved
        if best is None or sc > best[0]:
            best = (sc, s0)
s0 = best[1]; fr = list(range(s0, s0+12))
pts = [C(fin[f]) for f in fr]
cx, cy = statistics.mean(p[0] for p in pts), statistics.mean(p[1] for p in pts)
span = max(max(p[0] for p in pts)-min(p[0] for p in pts), max(p[1] for p in pts)-min(p[1] for p in pts))
s = int(max(160, span*0.5+120))
fig, axes = plt.subplots(2, 6, figsize=(11, 5.0))
for ax, f in zip(axes.flat, fr):
    win = crop_box(*C(fin[f]), s, s)
    kind = {"YOLO": "YOLO", "YOLO_low": "YOLO", "LK": "LK", "motion_prediction": "予測", "none": "見失い"}[osrc[f]]
    kind = f"{kind}{'（YOLO 外れ）' if yex[f] and not osrc[f].startswith('YOLO') else ''}"
    off = show(ax, f, win, f"f{f}  {kind}", 8)
    if not osrc[f].startswith("YOLO"):
        rect(ax, on[f], off, COL["before"], "--", 1.4)
    rect(ax, fin[f], off, COL["after"], "-", 1.6)
    if f in user and user[f][0] == "visible":
        gtcircle(ax, user[f][1], off)
fig.suptitle("③ LK 適応検出法（g）：YOLO をかけたフレームと、間を LK で追ったフレーム（橙の点線 = LK の位置、緑 = bridge の後に表示した位置）", fontsize=10)
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
save(fig, "m3_g_strip.png", f"12 フレーム連続（f{fr[0]}〜f{fr[-1]}、0.4 秒）。黄色の点線の四角 = 本人が付けた正解の枠（正解を付けたフレームだけ）。各フレームはボールの周りを切り出している。YOLO が 3 回以上・LK が 4 回以上・bridge で 3px 以上動かした LK が 2 回以上ある区間のうち、ボールの移動が一番大きい区間を自動で選んだ。")
m3_frames = fr

# ---- ③④⑤ LK・テンプレート・等速の予測（bridge の前）と bridge の後 ----
ong, ont, onn = PFD["g"][0], PFD["template"][0], PFD["nolk"][0]
srcn = PFD["nolk"][2]
wins = []
for s0 in range(0, 9840-8):
    fr = range(s0, s0+8)
    if not all(ong[f] and onn[f] and ont[f] for f in fr):
        continue
    pred = [f for f in fr if srcn[f] == "LK"]
    if len(pred) < 3:
        continue
    moving = len({tuple(round(v) for v in onn[f]) for f in pred}) > 1     # 予測の枠が動いている（速度が 0 でない）
    if moving and all(B.get(f) for f in fr):
        # 本当の位置の代わりに b（毎フレーム YOLO）の位置を使い、予測フレームで「等速の予測のずれ − LK のずれ」（半径で割る）の平均
        adv = statistics.mean((math.dist(C(onn[f]), C(B[f]))-math.dist(C(ong[f]), C(B[f])))/((B[f][2]-B[f][0])/2) for f in pred)
        wins.append((adv, s0, True))
    elif not moving:
        dev = statistics.mean(math.dist(C(ong[f]), C(onn[f]))/((ong[f][2]-ong[f][0])/2) for f in pred)
        wins.append((dev, s0, False))
mv = sorted(w for w in wins if w[2] and w[0] > 0); st = sorted(w for w in wins if not w[2])
ex4 = {"typical": mv[int(0.5*(len(mv)-1))][1], "stuck": st[-1][1] if st else None}
for tag, s0 in ex4.items():
    if s0 is None:
        continue
    fr = list(range(s0, s0+8))
    pts = [C(ong[f]) for f in fr]+[C(onn[f]) for f in fr]
    span = max(max(p[0] for p in pts)-min(p[0] for p in pts), max(p[1] for p in pts)-min(p[1] for p in pts))
    s = int(min(700, max(160, span+80))); cx, cy = statistics.mean(p[0] for p in pts), statistics.mean(p[1] for p in pts)
    win = crop_box(cx, cy, s, s)
    fig, axes = plt.subplots(2, 8, figsize=(14, 4.6))
    for i, f in enumerate(fr):
        off = show(axes[0][i], f, win, f"f{f}", 8)
        rect(axes[0][i], ong[f], off, COL["lk"]); rect(axes[0][i], ont[f], off, COL["tmpl"], "--"); rect(axes[0][i], onn[f], off, COL["nolk"], ":", 2.0)
        off = show(axes[1][i], f, win, None)
        rect(axes[1][i], PFD["g"][1][f], off, COL["lk"]); rect(axes[1][i], PFD["template"][1][f], off, COL["tmpl"], "--"); rect(axes[1][i], PFD["nolk"][1][f], off, COL["nolk"], ":", 2.0)
        for r in (0, 1):
            if f in user and user[f][0] == "visible":
                gtcircle(axes[r][i], user[f][1], off)
    axes[0][0].set_ylabel("bridge の前", fontsize=9); axes[1][0].set_ylabel("bridge の後", fontsize=9)
    head = "LK の方が近かった区間の、中央値の例" if tag == "typical" else "極端な例：等速の予測が速度 0 のまま枠を置き続けた"
    fig.suptitle(f"③④⑤ {head}。③ LK（青の実線）・④ テンプレート照合（紫の破線）・⑤ 等速の予測（赤の点線）", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    rule = ("3 つの方式の枠と b（毎フレーム YOLO）の枠がすべて出ていて、等速の予測が 3 フレーム以上動いている 8 フレームの区間のうち、b の位置に LK の方が近い区間を、その差の大きさで並べた中央値の区間を自動で選んだ（b の位置を本当の位置の代わりにした）"
            if tag == "typical" else "等速の予測の枠が動かない区間のうち、LK との距離が一番大きい区間。初めて見つけた直後で速度が分からず、その後の YOLO も外れたため、bridge でも直らなかった")
    save(fig, f"m4_compare_{tag}.png", f"8 フレーム連続（f{fr[0]}〜f{fr[-1]}）。黄色の点線の四角 = 本人が付けた正解の枠（正解を付けたフレームだけ）。{rule}。")

m4 = [k for k in vis if ong[k] and EB.judge(ong[k], user[k][1])["hit"] and not EB.judge(onn[k], user[k][1])["hit"]]
def d4(ax, f, sz):
    gt = user[f][1]
    pts = [C(gt)]+[C(b) for b in (ong[f], onn[f], ont[f]) if b]
    sz2 = int(min(700, max(sz, max(abs(p[0]-pts[0][0]) for p in pts)*2+70, max(abs(p[1]-pts[0][1]) for p in pts)*2+70)))
    off = show(ax, f, crop_box(*C(gt), sz2, sz2), f"f{f}")
    gtcircle(ax, gt, off); rect(ax, ong[f], off, COL["lk"]); rect(ax, ont[f], off, COL["tmpl"], "--"); rect(ax, onn[f], off, COL["nolk"], ":", 2.0)
grid(m4, 7, d4, "m4_gt_examples.png", f"③⑤ 正解のフレームで、bridge の前に ③ LK は当たり・⑤ 等速の予測は外れ（{len(m4)} 枚）",
     "黄色の点線の四角 = 本人が付けた正解の枠、青の実線 = ③ LK 適応検出法の LK、紫の破線 = ④ テンプレート適応検出法、赤の点線 = ⑤ 等速予測検出法。すべて bridge の前の位置。", 150)

# ---- ⑥ roi30 ----
onr, finr, osr, fsr, yxr = PFD["roi30"]
m5 = [k for k in vis if B[k] is None and finr[k] and EB.judge(finr[k], user[k][1])["hit"]]
side = round(320/(960/1280))
ex = next(k for k in vis if finr[k] and onr.get(k-1))
fig, ax = plt.subplots(figsize=(7.5, 4.4))
ax.imshow(frame(ex)); ax.set_xticks([]); ax.set_yticks([])
x1, y1, _ = (int(min(max(0, round(C(onr[ex-1])[0]-side/2)), 1280-side)), int(min(max(0, round(C(onr[ex-1])[1]-side/2)), 720-side)), side)
ax.add_patch(Rectangle((x1, y1), side, side, fill=False, ec=COL["roi"], lw=2, ls="--"))
rect(ax, finr[ex], (0, 0), COL["after"], "-", 1.6)
ax.set_title(f"⑥ ROI 全フレーム検出法（roi30）：前のフレームの位置の周り（水色の破線、{side}px 四方）だけを YOLO にかける（f{ex}、5 回に 1 回は全画面）", fontsize=9)
save(fig, "m5_roi30_window.png", "窓の位置は、前のフレームの位置を中心にして描いたおおよそのもの（実際は LK・予測の位置を中心にする）。")
def d5(ax, f, s):
    gt = user[f][1]; off = show(ax, f, crop_box(*C(gt), s, s), f"f{f}")
    gtcircle(ax, gt, off); rect(ax, finr[f], off, COL["roi"])
if m5:
    grid(m5, 7, d5, "m5_roi30_filled.png", f"⑥ ROI 全フレーム検出法（roi30）が、① 全フレーム検出法（b）の見逃しを当てたフレーム（{len(m5)} 枚）",
         "黄色の点線の四角 = 本人が付けた正解の枠、水色 = ⑥ の表示した枠（① はこのフレームで枠なし）。")

# ---- ⑦ full30 ----
onf, finf, osf, fsf, yxf = PFD["full30"]
m6 = [k for k in vis if B[k] is None and finf[k] and EB.judge(finf[k], user[k][1])["hit"]]
def d6(ax, f, s):
    gt = user[f][1]; off = show(ax, f, crop_box(*C(gt), s, s), f"f{f}（{ {'LK': 'LK', 'motion_prediction': '予測', 'none': '見失い→bridge', 'YOLO_low': 'YOLO 低'}.get(osf[f], osf[f]) }）")
    gtcircle(ax, gt, off); rect(ax, finf[f], off, COL["after"])
grid(m6, 7, d6, "m6_full30_filled.png", f"⑦ 全フレーム検出＋補間法（full30）が、① 全フレーム検出法（b）の見逃しを当てたフレーム（{len(m6)} 枚）",
     "黄色の点線の四角 = 本人が付けた正解の枠、緑の実線 = ⑦ の枠。括弧はオンラインの出どころ（none = 見失っていたところを bridge が埋めた）。")
m6f = [k for k in absn if finf[k] and B[k] is None]
step = max(1, len(m6f)//14); pick = m6f[::step][:14]
def d6f(ax, f, s):
    off = show(ax, f, crop_box(*C(finf[f]), s, s), f"f{f}")
    rect(ax, finf[f], off, COL["hold"])
grid(pick, 7, d6f, "m6_full30_false.png", f"⑦ ボールが無い（正解）のに全フレーム検出＋補間法（full30）が枠を出したフレーム（① は出していない {len(m6f)} 枚から等間隔に {len(pick)} 枚）",
     "赤 = ⑦ の枠。12/15 の調べでは、こうした枠はすべて、ボールを見失った直後か見つける直前の 0.5 秒以内に出ていた（box_eval の explore.md）。")
json.dump(dict(m1=m1, m2=[k for _, k in qs], m3=m3_frames, m4=m4, m4_strips=ex4, m5=m5, m6=m6, m6_false_total=len(m6f), m6_false_pick=pick),
          (OUT/"picked_frames.json").open("w", encoding="utf-8"), ensure_ascii=False)
