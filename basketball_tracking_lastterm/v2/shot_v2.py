"""得点判定 v2（2026-12-10 追加。既存の basketball_tracking_midterm/src/shot.py は変更していない）。

v1（src/shot.py の ShotJudge）との違いは2つだけ。状態の流れ・ほかの閾値は v1 と同じ。

1. 横切ってよい範囲を、手で囲んだリングの枠ぴったりにする（margin_halfwidths=0。v1 は 0.35）。
   2026-12-08 では、枠の外（中心から 1.13〜1.31）を横切った失敗4本を「成功」としていた（原因A）。
2. 「ネットでの減速」を確かめる。リングの高さを横切ってから、リングの下で成功を確定するまでの
   落ちる速さ（リングの枠の幅で割った値、1フレームあたり）が max_descent_rimw_per_frame を超えたら、
   ネットを通っていない（リングの手前か奥を落ちた）とみなして「失敗」（reason='fell_without_net'）にする。
   横からのカメラ1台では、リングの手前・中・奥を通ったかが画面上の位置では分からない（原因B）。
   ネットを通ったボールは減速し、手前や奥を通ったボールは自由落下のまま速くなる、という物理的な違いを使う。

閾値は 2026-12-08 のデータ（開発用）だけで決め、2026-12-14 より前に固定した（FROZEN を参照）。
2026-12-14 のデータ（評価用）でこの値を変えずに確かめる。12/14 の結果を見て値を変えた場合は、
それはもう評価ではなく開発なので、別のデータで確かめ直す必要がある。

制約：落ちる速さは、表示に使う「補間した後の位置」から計算する。間引きが多い方式（`b` など）では
位置が飛び飛びになり、速さが正しく出ない。
"""
from __future__ import annotations

from pathlib import Path
import sys

MIDTERM = Path(__file__).resolve().parents[2] / "basketball_tracking_midterm"
if str(MIDTERM) not in sys.path:
    sys.path.insert(0, str(MIDTERM))
from src.shot import ShotJudge  # noqa: E402

# 12/08 の開発データだけで決めた値。決め方は reports/2026-12-10-v2-dev/README.md。
FROZEN = dict(
    margin_halfwidths=0.0,
    max_descent_rimw_per_frame=0.16,  # 12/08 の84本で正しい本数が最大（81本）になる値。1回抜きの交差検証では77本
    frozen_on="2026-12-10",           # 12/14 の撮影より前に固定
)


class ShotJudgeV2(ShotJudge):
    version = "v2"

    def __init__(self, rim, fps, max_descent_rimw_per_frame=FROZEN["max_descent_rimw_per_frame"], **options):
        options = dict(margin_halfwidths=FROZEN["margin_halfwidths"]) | options
        super().__init__(rim, fps, **options)
        self.o["max_descent_rimw_per_frame"] = max_descent_rimw_per_frame
        self.cross_t = None      # リングの高さの線を横切った時刻（フレーム、小数）

    def update(self, frame_id, center):
        if center is not None and self.state == "armed" and self.last is not None:
            py, y = self.last[2], float(center[1])
            if py < self.y <= y:
                self.cross_t = self.last[0] + (self.y-py)/(y-py)*(frame_id-self.last[0])
        return super().update(frame_id, center)

    def _check_crossed(self, frame_id, x, y):
        speed = None
        if self.cross_t is not None and y >= self.y and frame_id > self.cross_t:
            speed = (y-self.y)/(frame_id-self.cross_t)/(2*self.half)
        event = super()._check_crossed(frame_id, x, y)   # 確定したら _finish が呼ばれ cross_t は消える
        if event is None:
            return None
        event["descent_rimw_per_frame"] = speed
        limit = self.o["max_descent_rimw_per_frame"]
        if (limit is not None and speed is not None and event["result"] == "made"
                and event["reason"] == "through_rim" and speed > limit):
            event["result"], event["reason"] = "miss", "fell_without_net"
        return event

    def _finish(self, frame_id, result, reason):
        event = super()._finish(frame_id, result, reason)
        event["judge"] = self.version
        self.cross_t = None   # 判定が終わったら次のシュートに持ち越さない
        return event
