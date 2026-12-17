"""YOLO の追加学習の前後の比較（実験レポート用、2026-12-18）。中間の記録（basketball_tracking_midterm、公開しない results/ と weights/）を読むだけ。

動画（experiment10、学習に使っていない別の撮影、2,512 フレーム）：10/27 に同じ日に続けて測った 4 つの記録
  results/comparison_20261027/{s,m}_{A,B}_*/metrics.json・run_config.json
  A = 追加学習なし（COCO で学習済みの YOLOv5、クラス「sports ball」）、B = 追加学習あり（クラス「ball」）。どちらも毎フレーム全画面 YOLO、追跡なし。
静止画（Colab）：weights/finetuned/{s,m}/val_metrics.json、test_evaluation_*/metrics.json（追加学習ありだけ）
学習の設定：weights/finetuned/{s,m}/training_metadata.json
出力（既にあれば止まる）: results_20261218/yolo_compare.json、yolo_compare.md
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MID = HERE.parents[2]/"basketball_tracking_midterm"
OUT = HERE/"results_20261218"
if (OUT/"yolo_compare.json").exists():
    sys.exit("出力が既にあります")
OUT.mkdir(exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8")


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


video, setting = {}, {}
for size in ("s", "m"):
    for cond in ("A", "B"):
        d = next((MID/"results/comparison_20261027").glob(f"{size}_{cond}_*"))
        m, c = load(d/"metrics.json"), load(d/"run_config.json")
        t, de, p = m["tracking"], m["detection"], m["performance"]
        video[f"{size}_{cond}"] = dict(
            run=f"results/comparison_20261027/{d.name}", class_name=c["weights"]["class_name"], weights_sha256=c["weights"]["sha256"],
            frames=t["total_frames"], position_frames=t["evaluated_position_frames"],
            tsr05=round(100*t["tsr_iou_05"], 2), tsr03=round(100*t["tsr_iou_03"], 2), output_rate=round(100*t["output_rate_visible"], 2),
            cle_mean_px=round(t["cle_px"]["mean"], 2), cle_median_px=round(t["cle_px"]["median"], 2), cle_n=t["cle_px"]["n"],
            det_precision=round(de["precision"], 4), det_recall=round(de["recall"], 4), det_f1=round(de["f1"], 4), det_ap50=round(de["ap50"], 4),
            det_tp=de["tp"], det_fp=de["fp"], det_fn=de["fn"],
            wall_fps=round(p["wall_fps"], 2), proc_ms_mean=round(p["processing_ms"]["mean"], 1))
        setting[f"{size}_{cond}"] = {k: c["config"][k] for k in ("imgsz", "confidence", "nms_iou", "half")}
# 前後で設定が同じか
for size in ("s", "m"):
    assert setting[f"{size}_A"] == setting[f"{size}_B"], size
    assert video[f"{size}_A"]["position_frames"] == video[f"{size}_B"]["position_frames"]

static, training = {}, {}
for size in ("s", "m"):
    w = MID/"weights/finetuned"/size
    for split, f in (("val", w/"val_metrics.json"), ("test", next(w.glob("test_evaluation_*"))/"metrics.json")):
        r = load(f)["results"]
        static[f"{size}_{split}"] = dict(precision=round(r[0], 4), recall=round(r[1], 4), ap50=round(r[2], 4), ap50_95=round(r[3], 4))
    t = load(w/"training_metadata.json")["config"]
    training[size] = {k: t[k] for k in ("imgsz", "epochs", "batch", "seed", "patience", "optimizer")}

res = dict(note="experiment10 は学習に使っていない別の撮影（学習は experiment11・12）。同じ日に続けて測った記録。", setting=setting,
           video=video, static_finetuned=static, training=training)
(OUT/"yolo_compare.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
L = ["| 記録 | クラス | TSR@0.5 % | TSR@0.3 % | 枠を出した % | 中心のずれ 平均 px（件数） | 中央値 px | Precision | Recall | F1 | AP@0.5 | TP/FP/FN | 処理 fps |",
     "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---:|"]
for k, v in video.items():
    L.append(f"| {k} | {v['class_name']} | {v['tsr05']} | {v['tsr03']} | {v['output_rate']} | {v['cle_mean_px']}（{v['cle_n']}） | {v['cle_median_px']} | "
             f"{v['det_precision']} | {v['det_recall']} | {v['det_f1']} | {v['det_ap50']} | {v['det_tp']}/{v['det_fp']}/{v['det_fn']} | {v['wall_fps']} |")
L += ["", "| 静止画（追加学習あり） | Precision | Recall | AP@0.5 | AP@0.5:0.95 |", "|---|---:|---:|---:|---:|"]
L += [f"| {k} | {v['precision']} | {v['recall']} | {v['ap50']} | {v['ap50_95']} |" for k, v in static.items()]
L += ["", "設定（前後で同じ）: " + json.dumps(setting["s_A"], ensure_ascii=False), "学習: " + json.dumps(training, ensure_ascii=False)]
(OUT/"yolo_compare.md").write_text("\n".join(L)+"\n", encoding="utf-8")
print("\n".join(L))
