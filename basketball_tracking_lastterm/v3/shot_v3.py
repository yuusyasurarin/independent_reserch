"""得点判定 v3（2026-12-17 追加）：v1m0 の状態の流れに「ボールがネットの中にあったか」の確認を足したもの。

v1m0（src/shot.py の ShotJudge、余裕 0）は、ボールの中心がリングの枠の中で線を横切ったかまでは分かるが、
横からのカメラ 1 台では、ネットを通ったのか、リングの手前・奥を落ちたのかを区別できない。
v2 はそこを落ちる速さで補ったが、12/14 では成功と失敗を分けられなかった（直した 8 本・壊した 8 本）。
v3 は、リング周りの画像を分類器にかけて、ボールがネットの中に見えたフレームがあるかで確かめる。

  v1m0 が成功とした判定（through_rim / lost_below_rim / stayed_at_rim）について、
  そのシュートの区間（接近し始めたフレーム〜判定のフレームの lookahead 後）で、分類器の「中」の確率が
  threshold を超えたフレームが min_in_frames 枚以上なら成功のまま、なければ失敗（reason = 'no_ball_in_net'）。
  both_ways=True（副、探索的）のときは、v1m0 が失敗とした判定でも「中」が min_in_frames 枚以上なら成功にする
  （reason = 'ball_in_net'）。

分類器は net_prob(frame_id) -> 「中」の確率（または None = 画像がない）として外から渡す。追跡の位置は使わないので、
ネットの中でボールを見失っても確かめられる。判定は lookahead フレーム遅れて出る（既定 6 = 0.2 秒）。
既定値は results/net_v3/PROTOCOL.md（2026-12-17、テストの前に固定）。
"""
from __future__ import annotations

from pathlib import Path
import sys

MIDTERM = Path(__file__).resolve().parents[2] / "basketball_tracking_midterm"
if str(MIDTERM) not in sys.path:
    sys.path.insert(0, str(MIDTERM))
from src.shot import ShotJudge  # noqa: E402

FROZEN = dict(margin_halfwidths=0.0, threshold=0.5, min_in_frames=2, lookahead=6, frozen_on="2026-12-17")
MADE_REASONS = ("through_rim", "lost_below_rim", "stayed_at_rim")


class ShotJudgeV3(ShotJudge):
    version = "v3"

    def __init__(self, rim, fps, net_prob, threshold=FROZEN["threshold"], min_in_frames=FROZEN["min_in_frames"],
                 lookahead=FROZEN["lookahead"], both_ways=False, **options):
        options = dict(margin_halfwidths=FROZEN["margin_halfwidths"]) | options
        super().__init__(rim, fps, **options)
        self.net_prob, self.threshold, self.min_in, self.lookahead, self.both_ways = net_prob, threshold, min_in_frames, lookahead, both_ways
        self.pending = []      # v1m0 の判定のうち、まだ lookahead を待っているもの
        self.v3_events = []    # v3 の判定（self.events は元の v1m0 の判定のまま）

    def _decide(self, ev, last_frame):
        lo = ev["start_frame"] if ev["start_frame"] is not None else ev["frame_id"]
        probs = [self.net_prob(f) for f in range(lo, last_frame+1)]
        n_in = sum(p is not None and p > self.threshold for p in probs)
        out = dict(ev, judge=self.version, v1m0_result=ev["result"], v1m0_reason=ev["reason"], net_in_frames=n_in,
                   net_window=[lo, last_frame], decided_frame=last_frame)
        if ev["result"] == "made" and ev["reason"] in MADE_REASONS and n_in < self.min_in:
            out["result"], out["reason"] = "miss", "no_ball_in_net"
        elif self.both_ways and ev["result"] == "miss" and n_in >= self.min_in:
            out["result"], out["reason"] = "made", "ball_in_net"
        self.v3_events.append(out)
        return out

    def update(self, frame_id, center):
        """1 フレームずつ順に入れる。v3 の判定が出たフレームではその判定を返す（なければ None）。"""
        ev = super().update(frame_id, center)
        if ev is not None:
            self.pending.append(ev)
        done = None
        while self.pending and frame_id >= self.pending[0]["frame_id"]+self.lookahead:
            ev = self.pending.pop(0)
            done = self._decide(ev, ev["frame_id"]+self.lookahead)
        return done

    def flush(self, last_frame):
        """映像の終わりで、待っている判定を確定する。"""
        while self.pending:
            ev = self.pending.pop(0)
            self._decide(ev, min(last_frame, ev["frame_id"]+self.lookahead))
        return self.v3_events
