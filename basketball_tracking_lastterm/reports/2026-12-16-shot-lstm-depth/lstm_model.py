"""シュートの成功・失敗を分ける LSTM（2026-12-16 追加）。

入力：横切ったフレームの前後30フレーム（61ステップ）。1ステップの値は
  traj       ：dx、dy（リングの中心・高さからの差を、リングの枠の幅で割ったもの。±6で切る）、位置があるか
  traj_size  ：上に加えて、ボールの大きさのずれ（その回の中央値との比の対数。YOLO が動いたフレームだけ）、YOLO が動いたか
学習：左右を反転したもの（dx → −dx）を足し、時刻を±3フレームずらし、位置に小さな雑音を足す。
5つの乱数の種で学習し、確率を平均する（ensemble）。成功の確率が0.5を超えたら「成功」。
"""
from __future__ import annotations

import math
import statistics as st

import numpy as np
import torch

CLIP = 6.0


def run_size_medians(samples):
    """回ごとの、ボールの大きさ（リングの枠の幅に対する比）の中央値。正解は使わない（その回の全判定から）。"""
    per = {}
    for s in samples:
        if s["sizes"]:
            per.setdefault(s["run"], []).append(st.median([v for _, v in s["sizes"]]))
    return {k: st.median(v) for k, v in per.items()}


def to_array(s, variant, medians):
    seq = np.array(s["seq"], dtype=np.float32)          # (61, 5)：dx, dy, size, visible, yolo
    dx = np.clip(seq[:, 0], -CLIP, CLIP)
    dy = np.clip(seq[:, 1], -CLIP, CLIP)
    vis = seq[:, 3]
    cols = [dx, dy, vis]
    if variant == "traj_size":
        m = medians.get(s["run"])
        size = np.where((seq[:, 2] > 0) & (m is not None), np.log(np.maximum(seq[:, 2], 1e-6) / (m or 1.)), 0.)
        cols += [np.clip(size, -1, 1).astype(np.float32) * 5, seq[:, 4]]
    return np.stack(cols, axis=1).astype(np.float32)


class Net(torch.nn.Module):
    def __init__(self, n_in, hidden):
        super().__init__()
        self.lstm = torch.nn.LSTM(n_in, hidden, batch_first=True)
        self.head = torch.nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def augment(x, rng):
    x = x.copy()
    flip = rng.random(len(x)) < .5
    x[flip, :, 0] *= -1
    shift = rng.integers(-3, 4, len(x))
    for i, k in enumerate(shift):
        if k:
            x[i] = np.roll(x[i], k, axis=0)
            if k > 0:
                x[i, :k] = 0
            else:
                x[i, k:] = 0
    vis = x[:, :, 2:3]
    x[:, :, :2] += rng.normal(0, .02, x[:, :, :2].shape).astype(np.float32) * vis
    return x


def train_predict(train_x, train_y, test_x, *, hidden=32, epochs=200, seeds=(0, 1, 2, 3, 4), device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    probs = []
    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Net(train_x.shape[2], hidden).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        y = torch.tensor(train_y, dtype=torch.float32, device=device)
        pos = float(train_y.mean())
        weight = torch.tensor([(1 - pos) / max(pos, 1e-6)], device=device)   # 成功と失敗の数の偏りをならす
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
        net.train()
        for _ in range(epochs):
            xb = torch.tensor(augment(train_x, rng), device=device)
            opt.zero_grad()
            loss = loss_fn(net(xb), y)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            probs.append(torch.sigmoid(net(torch.tensor(test_x, device=device))).cpu().numpy())
    return np.mean(probs, axis=0)
