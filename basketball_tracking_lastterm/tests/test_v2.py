"""v2（負荷適応・得点判定 v2・12/14 用の道具）のテスト。カメラ・GPU は不要。  python -m unittest discover -s tests"""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MIDTERM = ROOT.parent / "basketball_tracking_midterm"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MIDTERM))

from src.adaptive_tracking import AdaptiveBallPolicy  # noqa: E402
from src.lag_tracking import FixedLagBall  # noqa: E402
from src.realtime import TrackingWorker  # noqa: E402
from v2.load_aware import LoadAwareWorker  # noqa: E402
from v2.shot_v2 import FROZEN, ShotJudge, ShotJudgeV2  # noqa: E402
from gym.gym_common import CONDITIONS, PLANS, RUNNER, command  # noqa: E402

FPS = 30
RIM = (500, 170, 540, 180)   # 中心 x 520、リングの線 y 175、幅 40


class FakeClock:
    def __init__(self):
        self.now = 0.

    def __call__(self):
        return self.now


class Scene:
    def __init__(self):
        self.patch = np.random.default_rng(3).integers(0, 255, (24, 24, 3), dtype=np.uint8)

    def box(self, i):
        return [30+2*i, 40, 54+2*i, 64]

    def frame(self, i):
        f = np.zeros((160, 240, 3), np.uint8)
        b = self.box(i)
        f[b[1]:b[3], b[0]:b[2]] = self.patch
        return f


def make(worker_cls, clock, calls, **kw):
    cfg = dict(confidence=.25, candidate_conf=.001, max_age_s=.3, adaptive=dict(max_interval=1, max_yolo_hz=30))
    scene = Scene()
    state = {}

    def detect(image):
        calls.append(state["i"])
        return [dict(bbox=scene.box(state["i"]), confidence=.9, class_id=0)], {}
    w = worker_cls(AdaptiveBallPolicy(cfg, FPS), FixedLagBall(FPS, 240, 160, .4, "bridge"), detect, FPS, 1., clock=clock, **kw)
    return w, scene, state


class LoadAwareTests(unittest.TestCase):
    def test_same_as_original_when_processing_keeps_up(self):
        for cls in (TrackingWorker, LoadAwareWorker):
            clock, calls = FakeClock(), []
            w, scene, state = make(cls, clock, calls)
            for i in range(30):
                state["i"] = i; clock.now = i/FPS+.005
                w.step(i, i/FPS, scene.frame(i), newer_waiting=False)
            self.assertEqual(w.counters["dropped"], 0)
            self.assertEqual(len(calls), 30)

    def test_behind_skips_yolo_but_keeps_tracking(self):
        clock, calls = FakeClock(), []
        w, scene, state = make(LoadAwareWorker, clock, calls, yolo_skip_backlog_s=.15)
        state["i"] = 0; clock.now = .005
        w.step(0, 0., scene.frame(0), newer_waiting=False)          # YOLO で捕まえる
        state["i"] = 1; clock.now = 1/FPS+.3                          # 0.3 秒遅れ、次のフレームが待っている
        w.step(1, 1/FPS, scene.frame(1), newer_waiting=True)
        self.assertEqual(calls, [0])                                   # YOLO は呼ばない
        self.assertEqual(w.counters["yolo_skipped_load"], 1)
        self.assertEqual(w.counters["dropped"], 0)                     # フレームは捨てない
        self.assertEqual(w.counters["processed"], 2)
        out = w.flush()
        self.assertEqual(out[1]["original_source"], "LK")              # LK で追った位置
        self.assertTrue(out[1]["processed"])

    def test_still_drops_beyond_max_backlog(self):
        clock, calls = FakeClock(), []
        w, scene, state = make(LoadAwareWorker, clock, calls)
        state["i"] = 0; clock.now = .005
        w.step(0, 0., scene.frame(0), newer_waiting=False)
        state["i"] = 1; clock.now = 1/FPS+1.5
        w.step(1, 1/FPS, scene.frame(1), newer_waiting=True)
        self.assertEqual(w.counters["dropped"], 1)

    def test_rejects_condition_b(self):
        from src.tracking import TrackingPolicy
        cfg = dict(confidence=.25, candidate_conf=.001, max_age_s=.3, detect_interval=3, adaptive={})
        with self.assertRaises(ValueError):
            LoadAwareWorker(TrackingPolicy("B", cfg, FPS), FixedLagBall(FPS, 240, 160, 0., "forward"), lambda im: ([], {}), FPS, 1.)


def arc(x0, y0, x1, y1, n):
    return [(x0+(x1-x0)*k/(n-1), y0+(y1-y0)*k/(n-1)) for k in range(n)]


def feed(judge, points):
    return [e for i, c in enumerate(points) if (e := judge.update(i, c))]


class ShotV2Tests(unittest.TestCase):
    def test_frozen_values(self):
        self.assertEqual(FROZEN["margin_halfwidths"], 0.0)
        self.assertEqual(FROZEN["max_descent_rimw_per_frame"], 0.16)

    def test_slow_drop_through_the_net_is_made(self):
        # リングを横切った後、1フレーム 2px（幅40の 0.05）でゆっくり落ちる
        path = arc(560, 60, 522, 172, 10)+[(521, 175+2*k) for k in range(1, 20)]
        ev = feed(ShotJudgeV2(RIM, FPS), path)
        self.assertEqual([(e["result"], e["reason"]) for e in ev], [("made", "through_rim")])
        self.assertLess(ev[0]["descent_rimw_per_frame"], .16)

    def test_fast_drop_is_a_miss_without_net(self):
        # 1フレーム 12px（幅40の 0.3）で落ち続ける＝リングの手前か奥を落ちた
        path = arc(560, 60, 522, 172, 10)+[(521, 175+12*k) for k in range(1, 8)]
        ev = feed(ShotJudgeV2(RIM, FPS), path)
        self.assertEqual([(e["result"], e["reason"]) for e in ev], [("miss", "fell_without_net")])
        v1 = feed(ShotJudge(RIM, FPS), path)
        self.assertEqual(v1[0]["result"], "made")                    # v1 では成功になっていた

    def test_without_descent_check_equals_v1_margin0(self):
        path = arc(560, 60, 522, 172, 10)+[(521, 175+12*k) for k in range(1, 8)]
        a = feed(ShotJudgeV2(RIM, FPS, max_descent_rimw_per_frame=None), path)
        b = feed(ShotJudge(RIM, FPS, margin_halfwidths=0.), path)
        self.assertEqual([(e["result"], e["reason"], e["frame_id"]) for e in a], [(e["result"], e["reason"], e["frame_id"]) for e in b])

    def test_crossing_outside_the_box_is_a_miss(self):
        path = arc(560, 60, 544, 170, 10)+arc(543, 178, 536, 230, 6)
        ev = feed(ShotJudgeV2(RIM, FPS), path)
        self.assertEqual(ev[0]["reason"], "passed_outside_rim")


class GymTests(unittest.TestCase):
    def test_every_live_command_records_raw_and_rim(self):
        for name in CONDITIONS:
            cmd = command(name, Path("out"), camera_index=1, rim="1,2,3,4", seconds=60)
            joined = " ".join(cmd)
            self.assertEqual(Path(cmd[1]), RUNNER)
            for part in ("--record-raw", "--rim 1,2,3,4", "--camera-index 1", "--duration 60"):
                self.assertIn(part, joined)
            self.assertEqual("--load-aware" in cmd, name.endswith("_la"))

    def test_plan_a_is_balanced(self):
        conds = [c for _, c, _ in PLANS["A"]]
        self.assertEqual(conds, conds[::-1])   # ABBA：前後対称なので電池残量の影響が偏らない
        for c in set(conds):
            self.assertEqual(conds.count(c), 2)

    def test_per_game_slots_end_by_key_not_by_time(self):
        from unittest import mock
        from gym.run_session import slot_seconds, wait_for_start
        self.assertEqual(slot_seconds("A", 6), 360)                              # これまでどおり
        self.assertEqual(slot_seconds("A", 6, minutes=4), 240)
        self.assertIsNone(slot_seconds("A", 6, per_game=True))                  # 試合ごと：時間で終えない
        self.assertEqual(slot_seconds("A", 6, minutes=15, per_game=True), 900)  # --minutes は上限
        self.assertEqual(slot_seconds("rim", 1.0, per_game=True), 60)
        self.assertNotIn("--duration", command("g", Path("out"), camera_index=1, rim="1,2,3,4", seconds=None))
        with mock.patch("builtins.input", return_value=""):
            self.assertTrue(wait_for_start("A01", "b"))
        with mock.patch("builtins.input", return_value=" Q "):
            self.assertFalse(wait_for_start("A01", "b"))
        with mock.patch("builtins.input", side_effect=KeyboardInterrupt):
            self.assertFalse(wait_for_start("A01", "b"))

    def test_hints_ignore_exclude(self):
        from v2.label_shots_v2 import load_hints
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"live_labels.csv"
            p.write_text("frame,result,capture_s\n300,made,10\n120,miss,4\n500,exclude,16\n", encoding="utf-8")
            self.assertEqual(load_hints(p), [120, 300])


if __name__ == "__main__":
    unittest.main()
