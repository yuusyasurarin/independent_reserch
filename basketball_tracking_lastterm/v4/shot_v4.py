"""得点判定 v4（2026-12-17 追加）：v1m0 の成功を、リングを横切った前後の「ネットの中」の分類器で確かめる。

v3 と同じく v1m0（src/shot.py の ShotJudge、余裕 0）の状態の流れをそのまま使い、成功へ進むところだけを確かめる。
違いは確かめる区間と指標で、12/14 の回単位の交差検証で選んだもの（results/net_v3/PROTOCOL_metric.md、
reports/2026-12-17-shot-gate）:

  v1m0 が成功とした判定（through_rim / lost_below_rim / stayed_at_rim）について、ボールの中心がリングの線を
  横切ったフレーム a（なければ判定のフレーム）の pre 前〜post 後で、分類器の「中」の確率の最大が threshold 以上なら
  成功のまま、そうでなければ失敗（reason = 'no_ball_in_net'）。v1m0 の失敗はそのまま。

分類器は net_prob(frame_id) -> 「中」の確率（または None = 画像がない、0 とみなす）として外から渡す。
判定は a+post のフレームまで待って出る（判定のフレームより最大 post フレーム遅れる）。
"""
from __future__ import annotations

from pathlib import Path
import sys

MIDTERM = Path(__file__).resolve().parents[2] / "basketball_tracking_midterm"
if str(MIDTERM) not in sys.path:
    sys.path.insert(0, str(MIDTERM))
from src.shot import ShotJudge  # noqa: E402

FROZEN = dict(margin_halfwidths=0.0, pre=5, post=5, metric="max", threshold=0.5, frozen_on="2026-12-17")
MADE_REASONS = ("through_rim", "lost_below_rim", "stayed_at_rim")


class ShotJudgeV4(ShotJudge):
    version = "v4"

    def __init__(self, rim, fps, net_prob, pre=FROZEN["pre"], post=FROZEN["post"], threshold=FROZEN["threshold"], **options):
        options = dict(margin_halfwidths=FROZEN["margin_halfwidths"]) | options
        super().__init__(rim, fps, **options)
        self.net_prob, self.pre, self.post, self.threshold = net_prob, pre, post, threshold
        self.pending = []      # v1m0 の判定のうち、まだ a+post を待っているもの
        self.v4_events = []    # v4 の判定（self.events は元の v1m0 の判定のまま）

    @staticmethod
    def _anchor(ev):
        return ev["crossed_frame"] if ev["crossed_frame"] is not None else ev["frame_id"]

    def _ready_at(self, ev):
        return max(ev["frame_id"], self._anchor(ev)+self.post)

    def _decide(self, ev, last_frame):
        a = self._anchor(ev)
        lo, hi = max(0, a-self.pre), min(a+self.post, last_frame)
        probs = [self.net_prob(f) for f in range(lo, hi+1)]
        top = max((p or 0.0 for p in probs), default=0.0)
        out = dict(ev, judge=self.version, v1m0_result=ev["result"], v1m0_reason=ev["reason"], net_max=round(top, 4),
                   net_window=[lo, hi], decided_frame=max(ev["frame_id"], hi))
        if ev["result"] == "made" and ev["reason"] in MADE_REASONS and top < self.threshold:
            out["result"], out["reason"] = "miss", "no_ball_in_net"
        self.v4_events.append(out)
        return out

    def update(self, frame_id, center):
        """1 フレームずつ順に入れる。v4 の判定が出たフレームではその判定を返す（なければ None）。"""
        ev = super().update(frame_id, center)
        if ev is not None:
            self.pending.append(ev)
        done = None
        while self.pending and frame_id >= self._ready_at(self.pending[0]):
            done = self._decide(self.pending.pop(0), frame_id)
        return done

    def flush(self, last_frame):
        """映像の終わりで、待っている判定を確定する。"""
        while self.pending:
            self._decide(self.pending.pop(0), last_frame)
        return self.v4_events
