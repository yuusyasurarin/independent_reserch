"""v3（ネットの中の分類器を組み込んだ得点判定）の学習・評価の共通部品（2026-12-17）。決まりは PROTOCOL.md。"""
from __future__ import annotations

from collections import deque
import csv, json, math, random, sys
from pathlib import Path
import cv2, numpy as np, torch, torch.nn as nn, torchvision
import torchvision.transforms.functional as TF

HERE = Path(__file__).parent
LT = HERE.parents[1]
MID = LT.parent/"basketball_tracking_midterm"
sys.path.insert(0, str(LT))
from gym.gym_common import read_json, run_dirs  # noqa: E402,F401
from v2.shot_v2 import ShotJudge, ShotJudgeV2  # noqa: E402,F401
from v3.shot_v3 import ShotJudgeV3  # noqa: E402,F401
from shot.evaluate_realtime_shots import apply_excluded, load_excluded, load_labels, match  # noqa: E402,F401

SIZE = (192, 224)                       # (幅, 高さ)
RX, RUP, RDOWN = 60/46, 45/46, 95/46    # 12/14（リング幅 46px）の ±60・上 45・下 95 と同じ比率
EPOCHS, BATCH, LR = 15, 32, 1e-4
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
G1214 = LT/"results/gym_20261214"
_REP = HERE.parent/"2026-12-17-shot-v3/labels"
LABELS = _REP if _REP.is_dir() else LT/"results/net_cls/frame_label"   # 資料のフォルダでは 2026-12-17-shot-v3/labels を読む

try:   # 長い学習の途中で PC がスリープしないように（このプロセスが動いている間だけ。2026-12-17、dev_cv が途中で止まったため）
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
except (AttributeError, OSError):
    pass


# ---------- 画像 ----------
def crop(img, rim):
    cx, ry, w = (rim[0]+rim[2])/2, (rim[1]+rim[3])/2, rim[2]-rim[0]
    x1, x2, y1, y2 = (int(round(v)) for v in (cx-RX*w, cx+RX*w, ry-RUP*w, ry+RDOWN*w))
    pad = cv2.copyMakeBorder(img, 200, 200, 200, 200, cv2.BORDER_CONSTANT, value=(128, 128, 128))
    return cv2.resize(pad[y1+200:y2+200, x1+200:x2+200], SIZE, interpolation=cv2.INTER_LINEAR)[:, :, ::-1].copy()


def trace(fr, f):
    """表示プログラム（realtime_tracking.RecordingWriter）の軌跡：枠のあるフレームの中心を直近 30 点、枠がないと消える。"""
    pts = []
    k = f
    while k >= 0 and fr[k]["bbox"] and len(pts) < 30:
        b = [round(v) for v in fr[k]["bbox"]]
        pts.append(((b[0]+b[2])//2, (b[1]+b[3])//2)); k -= 1
    return pts[::-1]


def draw_overlay(img, fr, f, rim):
    """realtime_tracking.draw と同じ線（左上の文字はリング周りに入らないので描かない）。"""
    x1, y1, x2, y2 = map(round, rim); cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 1)
    b = fr[f]["bbox"]
    if b:
        src = fr[f]["source"] or ""
        colour = (0, 150, 255) if src.startswith("G_") else (0, 220, 0) if src == "YOLO" else (255, 200, 0)
        cv2.rectangle(img, tuple(map(round, b[:2])), tuple(map(round, b[2:])), colour, 2)
    pts = trace(fr, f)
    for a, c in zip(pts, pts[1:]):
        cv2.line(img, a, c, (255, 200, 0), 1)
    return img


def overlay_mask(fr, f, rim, shape):
    m = np.zeros(shape[:2], np.uint8)
    x1, y1, x2, y2 = map(round, rim); cv2.rectangle(m, (x1, y1), (x2, y2), 255, 1)
    b = fr[f]["bbox"]
    if b:
        cv2.rectangle(m, tuple(map(round, b[:2])), tuple(map(round, b[2:])), 255, 2)
    pts = trace(fr, f)
    for a, c in zip(pts, pts[1:]):
        cv2.line(m, a, c, 255, 1)
    return cv2.dilate(m, np.ones((3, 3), np.uint8))


def remove_overlay(img, fr, f, rim):
    return cv2.inpaint(img, overlay_mask(fr, f, rim, img.shape), 3, cv2.INPAINT_TELEA)


class Video:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path)); self.pos = -1
        if not self.cap.isOpened():
            raise RuntimeError(f"開けません: {path}")

    def read(self, f):
        if f != self.pos+1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = self.cap.read(); self.pos = f
        return img if ok else None


def frames_of(run):
    return [json.loads(l) for l in (run/"frames.jsonl").open(encoding="utf-8")]


def rim_of(run):
    cfg = read_json(run/"run_config.json")
    r = cfg.get("rim") or cfg["args"]["rim"]
    return [float(v) for v in (r.split(",") if isinstance(r, str) else r)]


# ---------- 12/14 のフレームのラベル ----------
def run1214(slot):
    return next((G1214/slot).glob("realtime_*"))


BASE_LABEL_FILES = ("frame_labels.csv", "frame_labels_extra.csv")
EMPTY_LABEL_FILES = BASE_LABEL_FILES+("frame_labels_empty.csv",)   # 12/08 の結果を見た後に足した版（PROTOCOL.md の追記）


def frame_labels(files=BASE_LABEL_FILES):
    """[(slot, frame, y)]、y: 1 = 中、0 = 外。不明と未付与は除く。"""
    out = []
    for name in files:
        for r in csv.DictReader((LABELS/name).open(encoding="utf-8")):
            if r["label"] in ("in", "out"):
                out.append((r["slot"], int(r["frame"]), 1 if r["label"] == "in" else 0))
    seen = {}
    for s, f, y in out:   # 同じフレームが 2 つの集合に入っていれば、後のもの
        seen[(s, f)] = y
    return [(s, f, y) for (s, f), y in sorted(seen.items())]


def build_train(items):
    """items: [(slot, frame, y)] -> (clean, simulated, y) の配列。simulated は描き込みを描いて消したもの。"""
    by = {}
    for s, f, y in items:
        by.setdefault(s, []).append((f, y))
    C, S, Y = [], [], []
    for slot, lst in by.items():
        run = run1214(slot); fr = frames_of(run); rim = rim_of(run); v = Video(run/"raw.mp4")
        for f, y in sorted(lst):
            img = v.read(f)
            C.append(crop(img, rim)); S.append(crop(remove_overlay(draw_overlay(img.copy(), fr, f, rim), fr, f, rim), rim)); Y.append(y)
    return np.stack(C), np.stack(S), np.array(Y)


# ---------- モデル ----------
def to_tensor(arr):
    return (torch.from_numpy(arr).permute(0, 3, 1, 2).float()/255.-MEAN)/STD


def augment(x, g):
    out = torch.empty_like(x)
    for i in range(x.shape[0]):
        dx, dy = (int(v) for v in torch.randint(-6, 7, (2,), generator=g))
        t = torch.roll(x[i], shifts=(dy, dx), dims=(1, 2))
        if torch.rand(1, generator=g).item() < 0.5:
            sigma = 0.3+1.2*torch.rand(1, generator=g).item()
            t = TF.gaussian_blur(t, kernel_size=7, sigma=sigma)
        out[i] = t
    n = x.shape[0]
    b = (torch.rand(n, 1, 1, 1, generator=g)-0.5)*0.4; c = 1+(torch.rand(n, 1, 1, 1, generator=g)-0.5)*0.4
    m = out.mean(dim=(1, 2, 3), keepdim=True)
    return (out-m)*c+m+b/STD.mean()


def train(C, S, Y, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    XC, XS, Yt = to_tensor(C), to_tensor(S), torch.from_numpy(Y).long()
    w = torch.tensor([len(Yt)/(2*(Yt == 0).sum()), len(Yt)/(2*(Yt == 1).sum())]).float().to(DEV)
    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 2); model.to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=LR); lossf = nn.CrossEntropyLoss(weight=w)
    g = torch.Generator().manual_seed(seed*1000+7)
    for _ in range(EPOCHS):
        model.train(); perm = torch.randperm(len(Yt), generator=g)
        for s in range(0, len(Yt), BATCH):
            b = perm[s:s+BATCH]
            use_sim = torch.rand(len(b), generator=g) < 0.5          # 確率 0.5 で描き込みを消した画像
            xb = torch.where(use_sim.view(-1, 1, 1, 1), XS[b], XC[b])
            opt.zero_grad(); loss = lossf(model(augment(xb, g).to(DEV)), Yt[b].to(DEV)); loss.backward(); opt.step()
    model.eval()
    return model


def load_model(path):
    model = torchvision.models.resnet18(); model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(path, map_location=DEV, weights_only=True)); model.to(DEV).eval()
    return model


class NetProb:
    """frame_id -> 「中」の確率。mode='raw'（生映像）か 'clean'（表示用の映像から描き込みを消す）。"""
    def __init__(self, model, video, fr, rim, mode):
        self.model, self.v, self.fr, self.rim, self.mode, self.cache = model, Video(video), fr, rim, mode, {}

    def __call__(self, f):
        if f in self.cache:
            return self.cache[f]
        if f < 0 or f >= len(self.fr):
            return None
        img = self.v.read(f)
        if img is None:
            self.cache[f] = None; return None
        if self.mode == "clean":
            img = remove_overlay(img, self.fr, f, self.rim)
        with torch.no_grad():
            p = float(torch.softmax(self.model(to_tensor(crop(img, self.rim)[None]).to(DEV)), 1)[0, 1])
        self.cache[f] = p
        return p


# ---------- 採点 ----------
def corrected_labels(run, slot):
    labels = load_labels(run)
    path = LABELS/"label_corrections.csv" if (LABELS/"label_corrections.csv").is_file() else G1214/"label_corrections.csv"
    if path.is_file() and run.is_relative_to(G1214):
        for c in csv.DictReader(path.open(encoding="utf-8")):
            if c["slot"] == slot:
                for l in labels:
                    if l["frame"] == int(c["frame"]) and l["result"] == c["old_result"]:
                        l["result"] = c["new_result"]
    return labels


def judge_all(fr, rim, net=None):
    """v1m0・v2・v3・v3b を同じ位置の列で動かす。net=None なら v3 は動かさない。"""
    js = dict(v1m0=ShotJudge(rim, 30., margin_halfwidths=0.), v2=ShotJudgeV2(rim, 30.))
    if net is not None:
        js["v3"] = ShotJudgeV3(rim, 30., net_prob=net); js["v3b"] = ShotJudgeV3(rim, 30., net_prob=net, both_ways=True)
    for r in fr:
        b = r["bbox"]; c = None if b is None else ((b[0]+b[2])/2, (b[1]+b[3])/2)
        for j in js.values():
            j.update(r["frame_id"], c)
    out = {}
    for name, j in js.items():
        out[name] = j.flush(len(fr)-1) if isinstance(j, ShotJudgeV3) else j.events
    return out


def score_run(events, labels, ranges, tol=15):
    """正解ごとに (正解の結果, 判定の結果 or None) を返す。"""
    ev, lb, _, _ = apply_excluded(events, labels, ranges)
    pairs = dict((k, i) for i, k in match(ev, lb, tol))
    return [(l["frame"], l["result"], ev[pairs[k]]["result"] if k in pairs else None, ev[pairs[k]]["reason"] if k in pairs else None)
            for k, l in enumerate(lb)], len(ev)


def mcnemar(a_ok, b_ok):
    b = sum(x and not y for x, y in zip(a_ok, b_ok)); c = sum(y and not x for x, y in zip(a_ok, b_ok)); n = b+c
    p = 1.0 if n == 0 else min(1.0, 2*sum(math.comb(n, i) for i in range(0, min(b, c)+1))/2**n)
    return dict(only_first=b, only_second=c, p=p)


def wilson(x, n, z=1.96):
    if n == 0:
        return None
    p = x/n; d = 1+z*z/n; c = (p+z*z/(2*n))/d; h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [round(c-h, 3), round(c+h, 3)]


def summarize(rows, names):
    """rows: [{judge: (truth, pred)}]。正しい本数・成功の適合率と再現率・v3 と他の McNemar。"""
    res = {}
    for n in names:
        ok = [r[n][0] == r[n][1] for r in rows]
        made_pred = sum(r[n][1] == "made" for r in rows); made_true = sum(r[n][0] == "made" for r in rows)
        made_hit = sum(r[n][1] == "made" == r[n][0] for r in rows)
        res[n] = dict(correct=sum(ok), labels=len(rows), rate=round(sum(ok)/len(rows), 4) if rows else None,
                      ci=wilson(sum(ok), len(rows)), made_precision=f"{made_hit}/{made_pred}", made_recall=f"{made_hit}/{made_true}")
    for a in ("v3", "v3b"):
        if a in names:
            for b in ("v1m0", "v2"):
                res[a][f"vs_{b}"] = mcnemar([r[a][0] == r[a][1] for r in rows], [r[b][0] == r[b][1] for r in rows])
    return res
