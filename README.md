# バスケットボールのトラッキングと時系列情報を用いた自動得点判定システムの開発

令和8年度 大阪大学未来基金「学部学生による自主研究奨励事業」の自主研究です（2026年5月〜12月）。

> 詳しい結果・考察・限界は **[最終まとめ](basketball_tracking_lastterm/reports/2026-12-17-final/README.md)** にあります。
> このページの数値は、すべて最終まとめから写したものです。

---

## 目的

バスケットボールの試合では、ボールがよく選手に隠れます。
1枚の画像だけで判断する検出器（YOLO）では、隠れている間にボールを見失います。
また、YOLO を毎フレーム動かすと計算が重く、体育館で電源なしのノートPCでは処理が追いつきません。

そこでこの研究では、次の2つを目指しました。

1. **計算を抑えた追跡：** YOLO を呼ぶ回数を減らし、呼ばない間や見失った間は、ボールの動き（慣性）を使った補間で埋める。
   これで、計算を減らしても精度を保てるかを確かめる。
2. **自動得点判定：** 追跡したボールの軌道から、シュートの成功・失敗を自動で判定する。

対象は、中学生・高校生・大学生などのアマチュアの試合です。一般的な体育館で、持ち運べるノートPC（RTX 3050 Ti）とカメラ1台で動くことを前提にしました。

---

## 成果

### 1. YOLO を約3分の1にしても、同じくらい正しく追えた

2026-12-14 に体育館で撮った試合の映像（評価専用のデータ）で、本人が付けた正解 800 フレームと比べました。

| 方式 | YOLO の回数 | 中心の一致率 |
|---|---:|---:|
| `b`：毎フレーム YOLO（補間なし） | 30.0 回/秒 | 92.8% |
| **`g`：必要なときだけ YOLO＋補間** | **11.1 回/秒** | **93.2%** |
| `full30`：毎フレーム YOLO＋補間 | 30.0 回/秒 | 97.4% |

- `g` と `b` の差は +0.4 ポイントで、差は見つかりませんでした（p=1.00）。
- YOLO の回数が同じなら、補間を足した方が正しくなりました（`full30` と `b` で +4.7 ポイント、p=0.007）。
- `g` では、ボールが見える 235 フレームのうち 134 フレームを補間が埋め、そこでも 90.3% で中心が当たっていました。補間を外すと 41.7% に下がります。
- 短所：補間すると、ボールが無いフレームに枠を出す割合が増えました（`b` 2.4%、`g` 5.5%、`full30` 14.5%）。

### 2. 処理が追いつかないとき（バッテリー駆動）にも、補間が効いた

- バッテリー駆動で 55.1% のフレームを間引いた `roi30` でも、中心の一致率は 94.9% でした。間引かれた 109 フレームのうち 100 フレームは、補間で中心が当たっていました。
- 「遅れたらフレームを捨てずに YOLO だけを省く」**負荷適応**を加えると、間引きは 0.0% になりました（4回すべて）。

### 3. ルールによる得点判定は、試合中のシュートを1本も見逃さなかった

| データ | シュート | 見逃し | 成功・失敗まで正しかった割合 |
|---|---:|---:|---:|
| 2026-12-08（体育館、開発用） | 84 本 | 0 | 84.5% |
| 2026-12-14（体育館、評価用） | 106 本 | 0 | 86.8%〜88.7% |

- 間違いの多くは「失敗を成功とする」ものでした。横から1台のカメラで撮っているため、ボールがリングの手前・奥のどこを通ったか分からないことが主な原因です。
- これを直す改良（v2、ネットでの減速を見る）は、開発用のデータでは効きましたが、評価用のデータでは効きませんでした（v1m0、v2 とも 88.7%）。

### 4. YOLO の追加学習

試合映像 408 枚（train 300・val 50・test 58）に CVAT でボールの枠を付け、YOLOv5s を追加学習しました。

| | 静止画 test の AP@0.5 | 別の試合映像 experiment10 の TSR@0.5 |
|---|---:|---:|
| 追加学習なし | − | 20.18% |
| 追加学習あり | 0.9221 | 81.47% |

### できなかったこと

- 「ボール保持者の位置で補う」方法は作っていません。0.4 秒を超えて見えない区間は補えていません。
- LSTM による得点判定は、ルールを確かに上回るところまでは行きませんでした。12/08 の84本で学習し、12/14 の106本で採点すると 96本（90.6%）で、ルールの 94本（88.7%）と比べて差ははっきりしません（p=0.69）（[2026-12-16 の検証](basketball_tracking_lastterm/reports/2026-12-16-shot-lstm-depth/README.md)）。
- ボールの見かけの大きさから奥行きを推定し、リングの手前・奥を見分ける方法は、測定の精度が足りず効きませんでした（同じ検証）。
- 魚眼カメラ2台による3次元の追跡は、試作のみで実験には使っていません。

---

## しくみ

```
カメラ（1280×720、30fps）
  │
  ├─ 検出：追加学習した YOLOv5s（入力 960）。全画面、またはボールの周り（ROI）だけ
  │
  ├─ 追跡：YOLO を呼ばないフレームは、局所 LK（オプティカルフロー）でボールを追う
  │
  ├─ 補間（bridge）：表示を3秒遅らせ、後から届いた検出も使って、
  │                  0.4秒以内の見失い・間引きを前後の検出でつなぐ
  │
  ├─ 負荷適応：遅れが0.15秒を超えたら、フレームを捨てずに YOLO だけを省く
  │
  └─ 得点判定：ボールの中心がリングの高さを上から下へ横切った位置で、成功・失敗を決める
```

方式ごとの処理の流れは [フローチャート](basketball_tracking_lastterm/docs/flowcharts.md) にあります。

### アルゴリズムの場所

| 内容 | ファイル |
|---|---|
| YOLO による検出 | [src/detector.py](basketball_tracking_midterm/src/detector.py) |
| 局所 LK による追跡と、YOLO を呼ぶタイミング | [src/adaptive_tracking.py](basketball_tracking_midterm/src/adaptive_tracking.py) |
| 補間（bridge）と、比べたカルマンフィルタ・経路探索 | [src/lag_tracking.py](basketball_tracking_midterm/src/lag_tracking.py) |
| ROI（ボールの周りだけ YOLO）、テンプレート追跡 | [src/alternatives.py](basketball_tracking_midterm/src/alternatives.py) |
| 3秒遅れのリアルタイム処理と間引き | [src/realtime.py](basketball_tracking_midterm/src/realtime.py) |
| 得点判定（v1） | [src/shot.py](basketball_tracking_midterm/src/shot.py) |
| 負荷適応 | [v2/load_aware.py](basketball_tracking_lastterm/v2/load_aware.py) |
| 得点判定（v2） | [v2/shot_v2.py](basketball_tracking_lastterm/v2/shot_v2.py) |
| 12/14 の実験で動かした本体 | [v2/realtime_v2.py](basketball_tracking_lastterm/v2/realtime_v2.py) |

---

## フォルダ構成

```text
├─ basketball_tracking_midterm/   10〜11月：YOLO の追加学習、追跡方式の比較、リアルタイム化
│  ├─ src/                        検出・追跡・補間・得点判定のアルゴリズム
│  ├─ scripts/                    実験の実行・評価・集計（YOLO の学習、LSTM の試行を含む）
│  ├─ colab/                      YOLOv5 の追加学習ノートブック（Google Colab）
│  ├─ configs/ data/              設定、評価用の正解データ
│  ├─ reports/                    実験ごとの結果
│  └─ tests/
├─ basketball_tracking_lastterm/  12月：体育館でのリアルタイム実験と評価
│  ├─ tracking/ shot/             追跡・得点判定を方式ごとに動かす（12/08）
│  ├─ v2/                         負荷適応・得点判定 v2（12/14）
│  ├─ gym/                        体育館での実験の手順と採点
│  ├─ reports/                    実験ごとの結果と最終まとめ（2026-12-17-final）
│  ├─ docs/                       方式のフローチャート
│  └─ tests/
├─ prepare_cvat_dataset.py        学習用の画像を動画から取り出す（CVAT での注釈の前）
└─ colab_ball_yolo/               注釈から学習用データセットを作る
```

### 実験の記録

| 時期 | 内容 | 資料 |
|---|---|---|
| 10/27〜10/28 | YOLO の追加学習、追跡方式の比較 | [中間実験の README](basketball_tracking_midterm/README.md)、[固定遅延の比較](basketball_tracking_midterm/reports/2026-10-28-fixed-lag-comparison/README.md) |
| 11/16〜11/26 | リアルタイム化、バッテリー駆動、ROI、LK を抜いた比較、LSTM | [basketball_tracking_midterm/reports/](basketball_tracking_midterm/reports/) |
| 12/08 | 体育館でのリアルタイム実験 | [2026-12-08-realtime](basketball_tracking_lastterm/reports/2026-12-08-realtime/README.md) |
| 12/10 | 得点判定の間違いの分析、v2 と負荷適応の開発 | [basketball_tracking_lastterm/reports/](basketball_tracking_lastterm/reports/) |
| 12/14〜12/15 | 体育館での最後の撮影（評価用）と採点 | [2026-12-14-gym](basketball_tracking_lastterm/reports/2026-12-14-gym/README.md) |
| 12/15 | 最終まとめ | [2026-12-17-final](basketball_tracking_lastterm/reports/2026-12-17-final/README.md) |
| 12/16 | 得点判定の新しい方法（LSTM、大きさによる奥行き）の検証 | [2026-12-16-shot-lstm-depth](basketball_tracking_lastterm/reports/2026-12-16-shot-lstm-depth/README.md) |
| 12/16 | bridge 補間が LK・速度の予測の位置をどれだけ置き換えるか（全方式、正解で確認） | [2026-12-16-bridge-sources](basketball_tracking_lastterm/reports/2026-12-16-bridge-sources/README.md) |
| 12/16 | テンプレート照合と LK の比較（どちらが YOLO の間を埋める追跡としてよいか） | [2026-12-16-template-vs-lk](basketball_tracking_lastterm/reports/2026-12-16-template-vs-lk/README.md) |

---

## 動かすには

環境の準備と実行の手順は、各フォルダの README にあります。

- 学習・追跡方式の比較：[basketball_tracking_midterm/README.md](basketball_tracking_midterm/README.md)
- リアルタイム実験・評価：[basketball_tracking_lastterm/README.md](basketball_tracking_lastterm/README.md)

撮影した映像、注釈、学習済みの重み、実行ログは GitHub に載せていません。clone しただけでは実験は再現できません。
