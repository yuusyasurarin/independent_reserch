"""本人が CVAT で正解を付けるための道具（2026-12-15 作成）。box_tool.py と同じ 800 フレームを使う。

  python cvat_tool.py images --out DIR     800 フレームを目盛りなしの JPEG で書き出す（DIR が既にあれば止まる）
  python cvat_tool.py labels               CVAT のラベル設定（Raw に貼る JSON）を表示する
  python cvat_tool.py convert XML --out CSV
        CVAT の書き出し（「CVAT for images 1.1」形式の annotations.xml）を、
        labels.csv と同じ列の CSV に変換する（CSV が既にあれば止まる）。

CVAT での付け方：
  ボールが見える      → 「ball」の四角を1つ
  ボールが無いと言える → 「absent」タグ
  決められない        → 「unknown」タグ
どれも付いていないフレーム、2つ以上付いているフレームは、変換のときに一覧で知らせ、CSV には書かない。
"""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

import cv2

from box_tool import FIELDS, VIDEO, frame_count, plan

LABEL_SPEC = [
    {"name": "ball", "type": "rectangle", "attributes": []},
    {"name": "absent", "type": "tag", "attributes": []},
    {"name": "unknown", "type": "tag", "attributes": []},
]


def frames():
    ks = sorted({k for _, _, k in plan()})
    if len(ks) != 800:
        sys.exit(f"選んだフレームが 800 ではありません: {len(ks)}")
    return ks


def images(out):
    out = Path(out)
    if out.exists():
        sys.exit(f"{out} が既にあります。上書きしません")
    want = set(frames())
    n = frame_count()
    out.mkdir(parents=True)
    cap = cv2.VideoCapture(str(VIDEO))
    k, written = 0, []
    while True:   # シークせず先頭から順に読む（フレーム番号が確実にそろう）
        ok, img = cap.read()
        if not ok:
            break
        if k in want:
            p = out/f"f{k:05d}.jpg"
            cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            written.append(p)
        k += 1
    cap.release()
    if k != n or len(written) != len(want):
        sys.exit(f"読めたフレーム {k}（期待 {n}）、書いた画像 {len(written)}（期待 {len(want)}）")
    z = out.with_suffix(".zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as zf:
        for p in written:
            zf.write(p, p.name)
    print(f"{len(written)} 枚を書き出しました: {out}\nCVAT に上げる zip: {z}")


def frame_of(name):
    m = re.search(r"f(\d+)\.jpe?g$", name)
    if not m:
        raise ValueError(f"ファイル名からフレーム番号が読めません: {name}")
    return int(m.group(1))


def load_corrections(path):
    """本人から口頭などで受けた訂正（CVAT の書き出しは書き換えない）。列: frame,status,x1,y1,x2,y2,reason,recorded_at"""
    if not path:
        return {}
    fixes = {}
    for r in csv.DictReader(Path(path).open(encoding="utf-8")):
        if r["status"] not in ("visible", "absent", "unknown"):
            sys.exit(f"訂正の状態が不正です: {r}")
        if (r["status"] == "visible") != all(r[c] for c in ("x1", "y1", "x2", "y2")):
            sys.exit(f"visible だけに枠を付けます: {r}")
        fixes[int(r["frame"])] = r
    return fixes


def convert(xml_path, out, corrections=None):
    out = Path(out)
    if out.exists():
        sys.exit(f"{out} が既にあります。上書きしません")
    want = set(frames())
    fixes = load_corrections(corrections)
    if set(fixes) - want:
        sys.exit(f"選んだフレームではない訂正: {sorted(set(fixes) - want)}")
    root = ET.parse(xml_path).getroot()
    rows, problems, seen = [], [], set()
    for im in root.iter("image"):
        k = frame_of(im.get("name"))
        if k not in want:
            problems.append(f"{k}: 選んだフレームではありません")
            continue
        if k in seen:
            problems.append(f"{k}: 同じフレームが2回あります")
            continue
        seen.add(k)
        if k in fixes:
            f = fixes[k]
            rows.append(dict(frame=k, status=f["status"], x1=f["x1"], y1=f["y1"], x2=f["x2"], y2=f["y2"],
                             note=f"correction: {f['reason']} ({f['recorded_at']})"))
            continue
        boxes =[b for b in im.iter("box") if b.get("label") == "ball"]
        tags = [t.get("label") for t in im.iter("tag")]
        others = [b.get("label") for b in im.iter("box") if b.get("label") != "ball"]
        kinds = len(boxes) + len(tags)
        if others:
            problems.append(f"{k}: ball 以外の四角 {others}")
        if kinds == 0:
            problems.append(f"{k}: 何も付いていません")
            continue
        if kinds > 1:
            problems.append(f"{k}: 2つ以上付いています（ball {len(boxes)}、タグ {tags}）")
            continue
        if boxes:
            b = boxes[0]
            box = [round(float(b.get(a)), 1) for a in ("xtl", "ytl", "xbr", "ybr")]
            rows.append(dict(frame=k, status="visible", x1=box[0], y1=box[1], x2=box[2], y2=box[3]))
        elif tags[0] in ("absent", "unknown"):
            rows.append(dict(frame=k, status=tags[0], x1="", y1="", x2="", y2=""))
        else:
            problems.append(f"{k}: 知らないタグ {tags[0]}")
    missing = sorted(want - seen)
    if missing:
        problems.append(f"XML に無いフレーム {len(missing)} 枚: {missing[:20]}{' …' if len(missing) > 20 else ''}")
    if problems:
        print("直してから書き出し直してください（CSV は書いていません）:")
        print("\n".join("  " + p for p in problems))
        sys.exit(1)
    now = datetime.now().isoformat(timespec="seconds")
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in sorted(rows, key=lambda r: r["frame"]):
            w.writerow({"note": "cvat", **r, "revision": 0, "labelled_at": now})
    if fixes:
        print(f"訂正を {len(fixes)} フレームに使いました: {sorted(fixes)}")
    c = {s: sum(r["status"] == s for r in rows) for s in ("visible", "absent", "unknown")}
    print(f"{len(rows)} フレームを書きました: {out}（visible {c['visible']}、absent {c['absent']}、unknown {c['unknown']}）")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("images"); i.add_argument("--out", required=True)
    sub.add_parser("labels")
    c = sub.add_parser("convert"); c.add_argument("xml"); c.add_argument("--out", required=True)
    c.add_argument("--corrections", help="本人からの訂正の CSV（CVAT の書き出しより優先し、note に訂正と記録する）")
    a = p.parse_args()
    if a.cmd == "images":
        images(a.out)
    elif a.cmd == "labels":
        print(json.dumps(LABEL_SPEC, ensure_ascii=False, indent=2))
    else:
        convert(a.xml, a.out, a.corrections)


if __name__ == "__main__":
    main()
