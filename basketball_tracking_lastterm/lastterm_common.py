"""後期実験セットの共通部品：追跡方式の一覧と、中間実験のプログラムを呼び出す処理。

追跡・得点判定の本体は basketball_tracking_midterm/ にあるものをそのまま使う
（重み・設定・YOLOv5本体・テストがすべてそこを基準にしているため、移動はしない）。
このファイルは「どの方式をどの引数で動かすか」を1か所にまとめる。
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys

LASTTERM = Path(__file__).resolve().parent
REPO = LASTTERM.parent
MIDTERM = REPO / "basketball_tracking_midterm"
REALTIME = MIDTERM / "scripts" / "realtime_tracking.py"
RESULTS = LASTTERM / "results"

# 中間実験と同じ「YOLOを予測位置の周り427pxだけにかけ、320に縮小する」設定
ROI_ARGS = ["--roi-imgsz", "320", "--roi-full-every", "5"]
EVERY_FRAME = ["--max-interval", "1", "--max-yolo-hz", "30"]


@dataclass(frozen=True)
class Method:
    key: str
    name: str
    args: tuple
    summary: str
    evidence: str  # これまでの実測（experiment10のレコードトラッキング、AC電源）。未測定はそう書く


METHODS = {m.key: m for m in [
    Method("roi30", "ROI＋毎フレームYOLO（最良）", tuple(ROI_ARGS + EVERY_FRAME),
           "追跡中はボール付近だけをYOLOにかけ、YOLOを毎フレーム（30回/秒）呼ぶ。見失い時と5回に1回は全画面。",
           "TSR@0.5 90.0%、実効44.5fps（2026-11-25）"),
    Method("template", "テンプレート追跡", ("--frontend", "template"),
           "YOLOの間を、LKの代わりにボールの見た目（色テンプレート）の照合で追う。YOLOは最大15回/秒・全画面。",
           "TSR@0.5 84.5%、実効55.7fps（2026-11-25）"),
    Method("template_roi30", "テンプレート＋ROI＋毎フレームYOLO", ("--frontend", "template", *ROI_ARGS, *EVERY_FRAME),
           "テンプレート追跡とROI＋毎フレームYOLOの組み合わせ。",
           "TSR@0.5 89.6%、実効44.3fps（2026-11-25）"),
    Method("g", "従来の条件G（LK）", (),
           "YOLOは最大15回/秒・全画面、間は局所LKで追い、0.4秒先までの情報で補間（bridge）。中間発表の方式。",
           "TSR@0.5 82.5%、実効55.1fps（2026-11-25）"),
    Method("full30", "全画面YOLOを毎フレーム（条件Gの枠組み）", tuple(EVERY_FRAME),
           "ROIを使わず、全画面YOLOを毎フレーム呼ぼうとする。ROIの効果だけを見るための比較対象。追いつかない分は間引いて補間。",
           "未測定"),
    Method("b", "全画面YOLOを毎フレーム（条件B・補間なし）", ("--condition", "B", "--method", "forward", "--lookahead", "0"),
           "中間実験の条件B。全画面YOLOを毎フレーム試み、一番自信のある枠をそのまま出す。追跡・補間なし。",
           "全フレーム処理した場合のTSR@0.5 81.47%（2026-10-28、レコードで間引きなし）。リアルタイムでは未測定"),
    Method("roi15", "ROIのみ（YOLO上限15回/秒）", tuple(ROI_ARGS),
           "ROIは使うが、YOLOの上限は条件Gと同じ15回/秒。バッテリー駆動で最も良かった設定。",
           "バッテリー駆動でTSR@0.5 83.2%と80.8%（2026-11-26、2回）"),
    Method("nolk", "LKなし（アブレーション）", ("--frontend", "nolk"),
           "YOLOの間を追跡せず等速直線で予測するだけ。LKの効果を見るための比較対象。",
           "2026-11-26のLKアブレーションを参照"),
    Method("every3", "3フレームに1回の全画面YOLO（条件D・補間なし）", ("--condition", "D", "--method", "forward", "--lookahead", "0"),
           "中間実験の条件D。全画面YOLOを3フレームに1回だけ呼び、間の2フレームはその枠を置いたまま出す。追跡・補間なし（2026-12-17 追加）。",
           "experiment10 で TSR@0.5 41.64%（2026-10-27、レコードで間引きなし）"),
]}

# 比較セットで既定で回す方式（指示された「良かった2方式＋ベースライン＋従来の条件G」）
DEFAULT_COMPARE = ["roi30", "template", "g", "full30", "b"]

# 値がファイルやフォルダを指す引数。相対パスは「コマンドを実行した場所」から解決してから渡す
# （中間実験のプログラムは相対パスを basketball_tracking_midterm/ から解決するため）。
PATH_OPTIONS = ("--record", "--video", "--config")


# 実験の種類。カメラからの入力だけを「リアルタイムトラッキング」と呼び、
# 録画ファイルを流す実験は（カメラと同じ速さで流しても）「レコードトラッキング」として区別する。
MODES = {"realtime": "リアルタイムトラッキング（カメラ）", "record": "レコードトラッキング（録画）"}


def tracking_mode(args: list[str]) -> str:
    return "record" if has_option(args, "--video") else "realtime"


def python_executable() -> str:
    """中間実験の仮想環境（torch・YOLOv5入り）があればそれを使う。"""
    venv = MIDTERM / ".venv" / "Scripts" / "python.exe"
    return str(venv) if venv.is_file() else sys.executable


def absolutize(args: list[str], cwd: Path | None = None) -> list[str]:
    cwd = Path(cwd or os.getcwd())
    out, i = [], 0
    while i < len(args):
        a = args[i]
        key, eq, value = a.partition("=")
        if key in PATH_OPTIONS and eq:
            out.append(f"{key}={(cwd / value).resolve() if not Path(value).is_absolute() else value}")
        elif a in PATH_OPTIONS and i + 1 < len(args):
            value = args[i + 1]
            out += [a, str((cwd / value).resolve()) if not Path(value).is_absolute() else value]
            i += 1
        else:
            out.append(a)
        i += 1
    return out


def has_option(args: list[str], name: str) -> bool:
    return any(a == name or a.startswith(name + "=") for a in args)


def build_command(method: str, extra: list[str], record_default: Path | None = None) -> list[str]:
    if method not in METHODS:
        raise KeyError(f"未知の方式 {method}。選べるのは {', '.join(METHODS)}")
    extra = absolutize(list(extra))
    if record_default is not None and not has_option(extra, "--record"):
        extra += ["--record", str(record_default)]
    return [python_executable(), str(REALTIME), *METHODS[method].args, *extra]


def run(command: list[str], **kwargs) -> int:
    print("実行:", subprocess.list2cmdline(command), flush=True)
    proc = subprocess.Popen(command, cwd=MIDTERM, **kwargs)
    while True:
        try:
            return proc.wait()
        except KeyboardInterrupt:
            # Ctrl+C は同じコンソールの子プロセスにも届く。子が動画とログを保存し終えるまで待つ。
            print("Ctrl+C を受け取りました。記録の保存が終わるまで待っています…", flush=True)


def method_table() -> str:
    lines = []
    for m in METHODS.values():
        mark = "*" if m.key in DEFAULT_COMPARE else " "
        lines.append(f" {mark} {m.key:15s} {m.name}\n      {m.summary}\n      これまで: {m.evidence}")
    return "\n".join(lines) + "\n（* は compare_tracking.py で既定で比べる方式）"
