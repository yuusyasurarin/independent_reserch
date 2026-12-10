"""2026-12-14 の体育館での実験に使う共通部品（2026-12-10 追加）。"""
from __future__ import annotations

import json
from pathlib import Path
import sys

LASTTERM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LASTTERM))
from lastterm_common import METHODS, MIDTERM, RESULTS, python_executable  # noqa: E402

RUNNER = LASTTERM / "v2" / "realtime_v2.py"
DEFAULT_ROOT = RESULTS / "gym_20261214"

# 1つの枠（slot）= 方式＋負荷適応の有無。名前はフォルダ名にもなる
CONDITIONS = {
    "roi30": ("roi30", False),
    "roi30_la": ("roi30", True),
    "g": ("g", False),
    "g_la": ("g", True),
    "template": ("template", False),
    "template_la": ("template", True),
    "full30": ("full30", False),
    "full30_la": ("full30", True),
    "b": ("b", False),
}

# 計画。A はバッテリー駆動の比較（ABBA の順で、電池残量の影響が1つの条件に偏らないようにする）
PLANS = {
    "rim": [("R0", "g", 1.0)],
    "A": [("A1", "roi30", 7), ("A2", "roi30_la", 7), ("A3", "g_la", 7), ("A4", "g", 7),
          ("A5", "g", 7), ("A6", "g_la", 7), ("A7", "roi30_la", 7), ("A8", "roi30", 7)],
    "B": [("B1", "roi30_la", 10), ("B2", "roi30_la", 10), ("B3", "roi30_la", 10)],
}


def command(condition: str, out_dir: Path, *, camera_index: int | None = None, video: Path | None = None,
            rim: str | None = None, select_rim: bool = False, seconds: float | None = None,
            record_raw: bool = True, no_display: bool = False, extra: list[str] | None = None) -> list[str]:
    method, load_aware = CONDITIONS[condition]
    cmd = [python_executable(), str(RUNNER), *METHODS[method].args, "--record", str(out_dir)]
    if video is not None:
        cmd += ["--video", str(video)]
    else:
        cmd += ["--camera-index", str(camera_index)]
    if select_rim:
        cmd += ["--select-rim"]
    elif rim:
        cmd += ["--rim", rim]
    if record_raw:
        cmd += ["--record-raw"]
    if load_aware:
        cmd += ["--load-aware"]
    if seconds:
        cmd += ["--duration", f"{seconds:g}"]
    if no_display:
        cmd += ["--no-display"]
    return cmd + list(extra or [])


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def run_dirs(root: Path):
    """root の下の実行フォルダ（realtime_*）を、枠の名前順に。"""
    return sorted(p.parent for p in root.glob("*/realtime_*/run_config.json"))
