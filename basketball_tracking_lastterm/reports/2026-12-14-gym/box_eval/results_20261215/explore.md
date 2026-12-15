# 採点の後に追加した調べ（探索的）

## 1. 枠の幅（両方の正解が visible の 196 フレーム）

- 幅の中央値：本人 27.5px、Claude 24.0px（本人/Claude の比の中央値 1.14）
- b の枠：幅の中央値 34.9px、b/本人 の比の中央値 1.27（n=188）
- full30 の枠：幅の中央値 34.9px、full30/本人 の比の中央値 1.26（n=195）
- g の枠：幅の中央値 35.0px、g/本人 の比の中央値 1.26（n=195）

## 2. absent（本人）で誤って出た枠

「b の検出まで」＝方式 b（毎フレーム YOLO）が枠を出したフレームのうち、いちばん近いものまでのフレーム数（30フレーム＝1秒）。

| 方式 | 誤った枠 | 出力の種類 | b の検出まで ≤6 | 7〜15 | 16〜30 | >30 | 画面の端（15px 以内） |
|---|---:|---|---:|---:|---:|---:|---:|
| b | 13 | YOLO 13 | 13 | 0 | 0 | 0 | 2 |
| full30 | 79 | G_bridge 61、LK 14、motion_prediction 4 | 70 | 9 | 0 | 0 | 4 |
| roi30 | 73 | G_bridge 55、LK 14、motion_prediction 4 | 66 | 7 | 0 | 0 | 4 |
| template_roi30 | 76 | G_bridge 49、LK 23、motion_prediction 4 | 69 | 7 | 0 | 0 | 4 |
| g | 30 | G_bridge 23、LK 6、motion_prediction 1 | 29 | 1 | 0 | 0 | 0 |
| nolk | 40 | G_bridge 24、LK 16 | 38 | 2 | 0 | 0 | 1 |
| template | 43 | G_bridge 23、LK 18、motion_prediction 2 | 39 | 4 | 0 | 0 | 1 |
| roi15 | 31 | G_bridge 19、LK 10、motion_prediction 2 | 30 | 1 | 0 | 0 | 1 |
| live_g | 39 | G_bridge 32、LK 7 | 34 | 3 | 1 | 1 | 0 |
