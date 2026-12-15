"""カメラ・GPUなしで確かめられる部分のテスト。  python -m unittest discover -s tests"""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"fisheye"))

from lastterm_common import DEFAULT_COMPARE, METHODS, REALTIME, absolutize, build_command  # noqa: E402

# fisheye/（魚眼カメラ2台の撮影）は実験に使っていないため GitHub には載せていない。無いときはそのテストを飛ばす。
try:
    from pair_frames import pair  # noqa: E402
    from uvc_devices import instance_id_from_path, usb_identity  # noqa: E402
    HAS_FISHEYE = True
except ImportError:
    HAS_FISHEYE = False
SKIP_FISHEYE = unittest.skipUnless(HAS_FISHEYE, "fisheye/ は公開版に含めていない")


class MethodTests(unittest.TestCase):
    def test_default_set_contains_requested_methods(self):
        self.assertEqual(set(DEFAULT_COMPARE), {"roi30", "template", "g", "full30", "b"})
        for key in DEFAULT_COMPARE:
            self.assertIn(key, METHODS)

    def test_roi30_matches_the_midterm_best_setting(self):
        cmd = build_command("roi30", ["--camera-index", "1"])
        self.assertEqual(Path(cmd[1]), REALTIME)
        joined = " ".join(cmd)
        for part in ("--roi-imgsz 320", "--max-interval 1", "--max-yolo-hz 30", "--camera-index 1"):
            self.assertIn(part, joined)

    def test_b_is_forward_without_lookahead(self):
        joined = " ".join(build_command("b", []))
        self.assertIn("--condition B", joined)
        self.assertIn("--method forward", joined)
        self.assertIn("--lookahead 0", joined)

    def test_relative_paths_are_resolved_from_the_current_folder(self):
        out = absolutize(["--video", "a.mp4", "--record=out", "--imgsz", "704"], cwd=Path("C:/work"))
        self.assertEqual(Path(out[1]), Path("C:/work/a.mp4").resolve())
        self.assertTrue(out[2].startswith("--record=") and Path(out[2][9:]) == Path("C:/work/out").resolve())
        self.assertEqual(out[3:], ["--imgsz", "704"])

    def test_default_record_folder_is_added_only_when_missing(self):
        self.assertIn("--record", build_command("g", [], Path("C:/r")))
        cmd = build_command("g", ["--record", "C:/mine"], Path("C:/r"))
        self.assertEqual(cmd.count("--record"), 1)


@SKIP_FISHEYE
class PairTests(unittest.TestCase):
    def test_pairs_nearest_frames_one_to_one(self):
        a = [(k/60, k) for k in range(10)]
        b = [(k/60+.004, k) for k in range(10)]
        pairs = pair(a, b, max_diff_s=1/120)
        self.assertEqual([(p["a_file_frame"], p["b_file_frame"]) for p in pairs], [(k, k) for k in range(10)])
        self.assertAlmostEqual(pairs[0]["diff_ms"], 4., places=6)

    def test_missing_frame_is_not_paired_twice(self):
        a = [(k/60, k) for k in range(5)]
        b = [(t, f) for t, f in a if f != 2]
        pairs = pair(a, b, max_diff_s=1/120)
        self.assertEqual([p["a_file_frame"] for p in pairs], [0, 1, 3, 4])

    def test_offset_is_subtracted_from_camera_b(self):
        a = [(k/60, k) for k in range(5)]
        b = [(k/60+.010, k) for k in range(5)]
        self.assertEqual(len(pair(a, b, max_diff_s=.002)), 0)
        self.assertEqual(len(pair(a, b, max_diff_s=.002, offset_s=.010)), 5)


class ShotEvaluationTests(unittest.TestCase):
    def test_one_to_one_matching_and_scores(self):
        from shot.evaluate_realtime_shots import match, score
        events = [dict(start_frame=100, frame_id=130, result="made"),
                  dict(start_frame=400, frame_id=430, result="miss"),
                  dict(start_frame=900, frame_id=920, result="miss")]   # 正解なし（誤検出）
        labels = [dict(frame=125, result="made"), dict(frame=440, result="made"),  # 440 は幅15以内
                  dict(frame=700, result="miss")]                          # 見落とし
        pairs = match(events, labels, 15)
        self.assertEqual(pairs, [(0, 0), (1, 1)])
        s = score(events, labels, pairs)
        self.assertAlmostEqual(s["attempt_precision"], 2/3)
        self.assertAlmostEqual(s["attempt_recall"], 2/3)
        self.assertAlmostEqual(s["outcome_accuracy"], 1/2)
        self.assertAlmostEqual(s["end_to_end_accuracy"], 1/3)
        self.assertEqual(s["made_count_error"], 1-2)

    def test_each_label_is_used_once(self):
        from shot.evaluate_realtime_shots import match
        events = [dict(start_frame=100, frame_id=130, result="made"), dict(start_frame=110, frame_id=140, result="made")]
        self.assertEqual(len(match(events, [dict(frame=120, result="made")], 15)), 1)

    def test_excluded_ranges_drop_labels_and_overlapping_events(self):
        from shot.evaluate_realtime_shots import apply_excluded
        events = [dict(start_frame=100, frame_id=130, result="made"),   # 区間の外
                  dict(start_frame=190, frame_id=210, result="miss"),   # 区間に一部だけ重なる → 外す
                  dict(start_frame=250, frame_id=270, result="made")]   # 区間の中 → 外す
        labels = [dict(frame=125, result="made"), dict(frame=260, result="made"), dict(frame=320, result="miss")]
        kept_e, kept_l, out_e, out_l = apply_excluded(events, labels, [(200, 300)])
        self.assertEqual([e["start_frame"] for e in kept_e], [100])
        self.assertEqual([l["frame"] for l in kept_l], [125, 320])
        self.assertEqual(len(out_e), 2)
        self.assertEqual([l["frame"] for l in out_l], [260])
        self.assertEqual(apply_excluded(events, labels, [])[:2], (events, labels))

    def test_excluded_ranges_round_trip(self):
        import tempfile
        from shot.label_shots import load_excluded, save_excluded
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"shot_excluded.csv"
            save_excluded(path, [])
            self.assertFalse(path.exists())          # 除外を使わなければファイルを作らない
            save_excluded(path, [(500, 900), (10, 40)])
            self.assertEqual(load_excluded(path), [(10, 40), (500, 900)])


class BoxCheckTests(unittest.TestCase):
    def test_rates_use_only_frames_with_a_visible_ball(self):
        from tracking.check_boxes import summarize
        answers = {0: "on_ball", 1: "on_ball", 2: "wrong_place", 3: "no_box", 4: "ball_not_visible", 5: "ball_not_visible"}
        frames = {4: dict(bbox=[0, 0, 1, 1]), 5: dict(bbox=None)}
        r = summarize(answers, frames)
        self.assertEqual(r["visible"], 4)
        self.assertAlmostEqual(r["on_ball_rate"], .5)
        self.assertAlmostEqual(r["box_when_ball_not_visible_rate"], .5)


@SKIP_FISHEYE
class DevicePathTests(unittest.TestCase):
    def test_composite_device_path(self):
        path = r"\\?\usb#vid_045e&pid_0c1e&mi_00#6&2b18d1a0&0&0000#{65e8773d-8f56-11d0-a3b9-00a0c9223196}\global"
        self.assertEqual(instance_id_from_path(path), r"USB\VID_045E&PID_0C1E&MI_00\6&2B18D1A0&0&0000")

    def test_single_function_device_serial(self):
        usb, vid, pid, serial = usb_identity(r"USB\VID_1234&PID_ABCD\SN0001")
        self.assertEqual((vid, pid, serial), ("1234", "ABCD", "SN0001"))

    def test_generated_id_is_not_a_serial(self):
        self.assertIsNone(usb_identity(r"USB\VID_1234&PID_ABCD\5&1A2B3C&0&2")[3])


if __name__ == "__main__":
    unittest.main()
