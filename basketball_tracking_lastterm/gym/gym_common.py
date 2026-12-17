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
    "template_roi30": ("template_roi30", False),
    "b": ("b", False),
    # 2026-12-14 追加（流し直しでの比較用。体育館の計画では使っていない）
    "nolk": ("nolk", False),   # LK なし（補間の効果を調べるアブレーション）
    "roi15": ("roi15", False),
    # 2026-12-17 追加（レポート用の比較。3フレームに1回 YOLO・間は枠を置いたまま）
    "every3": ("every3", False),
}

# 計画（2026-12-11 に決定）
#   A：バッテリー駆動のリアルタイム比較。比較の相手 b（追跡・補間なし）、g、g_la、roi30、roi30_la の5条件を
#      6分ずつ、前後対称の順で2回（電池残量の影響が1つの条件に偏らないようにする）
#   B：残りの方式のリアルタイムの記録と、得点判定のデータ集め（AC 電源があればつなぐ）
#   full30 はリアルタイムでは動かさない（12/08 にバッテリー駆動で測定済み。ROI の効果は流し直しで調べる）
PLANS = {
    "rim": [("R0", "g", 1.0)],
    "A": [("A01", "b", 6), ("A02", "g", 6), ("A03", "g_la", 6), ("A04", "roi30", 6), ("A05", "roi30_la", 6),
          ("A06", "roi30_la", 6), ("A07", "roi30", 6), ("A08", "g_la", 6), ("A09", "g", 6), ("A10", "b", 6)],
    "B": [("B1", "template", 10), ("B2", "template_roi30", 10), ("B3", "roi30_la", 10)],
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
