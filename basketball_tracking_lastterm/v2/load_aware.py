"""負荷適応スケジューリング（2026-12-10 追加。既存の src/realtime.py は変更していない）。

これまでの TrackingWorker（中間実験 src/realtime.py）は、処理が遅れて「--max-backlog 秒より古いフレーム」
が出ると、そのフレームを丸ごと捨てていた（間引き）。捨てたフレームは追跡も YOLO もせず、位置は後で
前後から補間するだけになる。2026-12-08 のバッテリー駆動では `b`・`full30` で約72%、`roi30` で最大71%
のフレームが捨てられ、得点判定の取り違え（原因C）の一因にもなった。

LoadAwareWorker は、遅れたときに捨てるのは「YOLO」だけにする。

  遅れ ≤ yolo_skip_backlog_s           ……… これまでどおり（YOLO を呼ぶかは方式が決める）
  yolo_skip_backlog_s < 遅れ ≤ max_backlog_s かつ新しいフレームが待っている
                                        ……… YOLO を呼ばず、LK（またはテンプレート）だけで追う
  遅れ > max_backlog_s かつ新しいフレームが待っている
                                        ……… これまでどおり捨てる（安全のため）

LK は1フレーム数msで終わるので、遅れはすぐに取り戻せる。結果として、YOLO の回数は PC の速さに合わせて
自然に減り、フレームは捨てずに済む。AC 電源のように処理が間に合っているときは、遅れが閾値を超えないので
これまでとまったく同じ動きになる。

条件B（TrackingPolicy、追跡なし）には LK がないので使えない。
"""
from __future__ import annotations

from src.realtime import TrackingWorker, placeholder


class LoadAwareWorker(TrackingWorker):
    def __init__(self, policy, smoother, detect, fps, max_backlog_s, yolo_skip_backlog_s=.15, **kwargs):
        super().__init__(policy, smoother, detect, fps, max_backlog_s, **kwargs)
        if not hasattr(policy, 'prepare'):
            raise ValueError('負荷適応は LK かテンプレートで追う方式（条件G系）でだけ使えます')
        if not 0 <= yolo_skip_backlog_s <= max_backlog_s:
            raise ValueError('yolo_skip_backlog_s は 0 以上 max_backlog_s 以下にしてください')
        self.yolo_skip_backlog_s = yolo_skip_backlog_s
        self.counters['yolo_skipped_load'] = 0  # 遅れのため YOLO を省いたフレーム（LK などで追跡はした）

    def step(self, seq, t_capture, image, newer_waiting):
        if seq != self.last_seq+1:
            raise ValueError('Frames must be stepped exactly once in capture order')
        self.last_seq = seq
        self.counters['received'] += 1
        started = self.clock()
        backlog = started-t_capture
        self.backlog_s.append(backlog)
        if newer_waiting and backlog > self.max_backlog_s:
            self.counters['dropped'] += 1
            row, candidates, detected = placeholder(seq, self.fps), [], False
        else:
            wanted = self.policy.needs_detection(seq, image)   # LK もここで1回だけ計算される
            skip = wanted and newer_waiting and backlog > self.yolo_skip_backlog_s
            detected = wanted and not skip
            candidates = []
            if skip:
                self.counters['yolo_skipped_load'] += 1
            if detected:
                candidates, _ = self.detect(image)
                self.counters['yolo_calls'] += 1
                self.yolo_frames.append(seq)
            row = self.policy.update(image, seq, candidates, detected)
            row['yolo_executed'] = detected
            row['yolo_skipped_load'] = skip
            self.counters['processed'] += 1
            self.last_source = row['source']
        out = self.smoother.push(row, candidates, detected)
        finished = self.clock()
        if row['source'] != 'dropped':
            self.processing_ms.append((finished-started)*1000)
        return self._stamp([out] if out is not None else [], finished)

    def summary(self):
        s = super().summary()
        s['load_aware'] = dict(yolo_skip_backlog_s=self.yolo_skip_backlog_s,
                               yolo_skipped_load=self.counters['yolo_skipped_load'])
        return s
