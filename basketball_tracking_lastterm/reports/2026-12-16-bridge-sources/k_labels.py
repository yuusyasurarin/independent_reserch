"""追加の正解（LK・速度の予測の位置がそのまま表示されたフレーム）を CVAT で付けるための道具（2026-12-16 追加）。

  python k_labels.py select                      frames_k.csv を作る（既にあれば止まる）
  python k_labels.py images --out DIR            frames_k.csv のフレームを、目盛りも枠も無い JPEG で書き出す
  python k_labels.py convert XML --out CSV       CVAT の書き出し（CVAT for images 1.1）を labels_user.csv と同じ列の CSV に変換

選び方（PROTOCOL.md の追記 2026-12-16）：
  A02 の流し直し（a02_replay_20261216）で、7方式のどれかが K（LK・速度の予測の位置をそのまま表示）だったフレームのうち、
  800フレームの正解（labels_user.csv）に無いものを全部。
画像の書き出しと変換は ../2026-12-14-gym/box_eval/cvat_tool.py と同じ処理を、対象のフレームだけ差し替えて使う。
付け方も前回と同じ：見える → ball の四角を1つ、無いと言える → absent タグ、決められない → unknown タグ。
"""
import argparse
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BOX_EVAL = HERE.parent / "2026-12-14-gym" / "box_eval"
sys.path.insert(0, str(BOX_EVAL))
sys.path.insert(0, str(HERE))
FRAMES = HERE / "frames_k.csv"


def select():
    from a02_score import METHODS, read
    if FRAMES.exists():
        sys.exit(f"{FRAMES} が既にあります。上書きしません")
    labelled = {int(r["frame"]) for r in csv.DictReader((BOX_EVAL / "labels_user.csv").open(encoding="utf-8"))}
    k_of = {}
    for m in METHODS:
        for r in read(m, HERE / "a02_replay_20261216"):
            if r["cat"] == "K":
                k_of.setdefault(int(r["frame_id"]), []).append(m)
    chosen = sorted(set(k_of) - labelled)
    with FRAMES.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "k_methods"])
        for k in chosen:
            w.writerow([k, " ".join(k_of[k])])
    print(f"K のフレーム {len(k_of)}、うち正解が既にある {len(set(k_of) & labelled)}、新しく付ける {len(chosen)} → {FRAMES}")


def frames():
    return [int(r["frame"]) for r in csv.DictReader(FRAMES.open(encoding="utf-8"))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select")
    i = sub.add_parser("images"); i.add_argument("--out", required=True)
    c = sub.add_parser("convert"); c.add_argument("xml"); c.add_argument("--out", required=True)
    c.add_argument("--corrections")
    a = ap.parse_args()
    if a.cmd == "select":
        select()
        return
    import cvat_tool
    ks = frames()
    cvat_tool.frames = lambda: ks  # 800 フレームの代わりに、frames_k.csv のフレームを使う
    if a.cmd == "images":
        cvat_tool.images(a.out)
    else:
        cvat_tool.convert(a.xml, a.out, a.corrections)


if __name__ == "__main__":
    main()
