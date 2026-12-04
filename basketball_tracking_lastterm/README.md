# 後期実験用プログラム（basketball_tracking_lastterm）

後期の実験で使うプログラムを、目的ごとに3つのセットにまとめました。

| セット | フォルダ | 何をするか |
|---|---|---|
| 1. 追跡方式の比較 | `tracking/` | 普通のカメラでリアルタイムトラッキングを行い、方式ごとに FPS・遅延を測る。正解付きの録画ではレコードトラッキングで TSR も比べる。得点判定なし |
| 2. 追跡＋得点判定 | `shot/` | 1の各方式に得点判定（シュートの成功・失敗）を加えて、カメラでリアルタイムに動かす。判定の正しさはラベル付きの録画（レコードトラッキング）で比べる |
| 3. 魚眼カメラの撮影 | `fisheye/` | Accuvision の魚眼カメラ（UVC）で撮影する。1台版と2台版。各フレームのPC受信時刻と iSerialNumber を記録する |

## 実験の種類：リアルタイムトラッキングとレコードトラッキング

この研究では、次の2つをはっきり分けて扱います。

| 種類 | 入力 | 指定のしかた | 保存先 |
|---|---|---|---|
| **リアルタイムトラッキング** | カメラの映像 | `--camera-index` | `results/realtime_tracking/`、`results/realtime_shot/` |
| **レコードトラッキング** | 録画ファイル | `--video` | `results/record_tracking/`、`results/record_shot/` |

レコードトラッキングでは、録画を30fpsのカメラと同じ速さで流し、処理が追いつかないフレームを間引くところまでリアルタイムトラッキングと同じ処理をします。
それでも、カメラからの入力ではないので**リアルタイムの実験としては扱いません**。比較の表（`summary.md`）の見出しと、`compare.json` の `mode`（`realtime` / `record`）にも、どちらの種類かを必ず記録します。
各実行のフォルダ名は中間実験のプログラムの命名で `realtime_<日時>` になりますが、種類は保存先のフォルダと `run_config.json` の `source.kind`（`camera` / `video`）で区別できます。

## 中間実験のコードとの関係

追跡と得点判定の本体は `basketball_tracking_midterm/` のものをそのまま使います（移動はしていません）。
重み・設定・YOLOv5本体・テスト・過去のレポートがすべて `basketball_tracking_midterm/` を基準にしたパスで書かれているので、
移動すると過去の実験を再現できなくなるためです。このフォルダのプログラムは「どの方式をどの引数で動かすか」を決めて、
中間実験の `scripts/realtime_tracking.py` を呼び出します。

後期用に、中間実験のコードへ次の2つだけ追加しました（既定の動作は以前と同じで、追加したテストを含め中間実験のテスト75件はすべて通ります）。

- `scripts/realtime_tracking.py`：`--frontend template`（テンプレート追跡）、`--condition B`（全画面YOLOを毎フレーム）、`--method forward`（補間なし）を選べるようにしました。これまでは録画ファイル用の `run_fixed_lag.py` でしか動かせませんでした。
- `src/realtime.py`：条件B（YOLOの回数制限がない方式）でも、画面に「YOLO回数/秒」を表示できるようにしました。

## 準備

中間実験と同じ仮想環境を使います（torch・YOLOv5・OpenCVが入っています）。新しく入れるパッケージはありません。
以下のコマンドは、すべてこのフォルダ（`basketball_tracking_lastterm`）で実行する前提です。

```powershell
cd D:\自主研究\independent_reserch\basketball_tracking_lastterm
```

```powershell
$py = "..\basketball_tracking_midterm\.venv\Scripts\python.exe"
```

魚眼カメラを1080p・60fpsで保存するときは、ffmpeg があると GPU（NVENC）で圧縮できて安定します（なくても動きます。後述）。

```powershell
winget install Gyan.FFmpeg
```

テスト（カメラ・GPUは不要）：

```powershell
& $py -m unittest discover -s tests
```

---

## 1. 追跡方式の比較（`tracking/`）

### 比べる方式

`--method` で選びます。`& $py tracking/run_tracking.py --list` でも一覧が出ます。
「これまで」の値は experiment10（約84秒）のレコードトラッキング（中間実験の録画処理）で、AC電源です。

| 名前 | 方式 | 中身 | これまで |
|---|---|---|---|
| `roi30` ★ | ROI＋毎フレームYOLO | 追跡中はボールの予測位置の周り（427px四方を320に縮小）だけをYOLOにかけ、YOLOを毎フレーム（30回/秒）呼ぶ。見失ったときと5回に1回は全画面 | TSR@0.5 90.0%、44.5fps |
| `template` ★ | テンプレート追跡 | YOLOとYOLOの間を、LKの代わりにボールの見た目（色テンプレート）の照合で追う。YOLOは最大15回/秒・全画面 | 84.5%、55.7fps |
| `g` ★ | 従来の条件G | YOLOは最大15回/秒・全画面、間は局所LK、0.4秒先までの情報で補間（bridge）。中間発表の方式 | 82.5%、55.1fps |
| `full30` ★ | 全画面YOLOを毎フレーム（条件Gの枠組み） | `roi30` からROIだけを外したもの。ROIの効果を見るための比較対象。追いつかない分は間引いて補間 | 未測定 |
| `b` ★ | 全画面YOLOを毎フレーム（条件B） | 中間実験の条件B。毎フレーム全画面YOLOを試み、一番自信のある枠をそのまま出す（追跡・補間なし）。入力サイズは960に固定 | 全フレーム処理なら81.5%（間引きなし。カメラ速度で流した場合は未測定） |
| `template_roi30` | テンプレート＋ROI＋毎フレーム | `template` と `roi30` の組み合わせ | 89.6%、44.3fps |
| `roi15` | ROIのみ（上限15回/秒） | バッテリー駆動で最も良かった設定 | バッテリーで83.2%と80.8% |
| `nolk` | LKなし | YOLOの間は等速直線で予測するだけ（アブレーション） | 2026-11-26のレポート参照 |

★は比較スクリプトが既定で回す5方式です。各方式の処理の流れは [フローチャート](docs/flowcharts.md) にまとめています（スライド用のPNG・SVGは `docs/flowcharts/`）。

### 1回だけ動かす：`run_tracking.py`

リアルタイムトラッキング（カメラ）：

```powershell
& $py tracking/run_tracking.py --method roi30 --camera-index 0
```

レコードトラッキング（録画）：

```powershell
& $py tracking/run_tracking.py --method roi30 --video ..\編集済み元データ\experiment10_編集.mp4
```

- 起動時に「種類: リアルタイムトラッキング（カメラ）」または「種類: レコードトラッキング（録画）」と表示されます。
- 画面には3秒遅れで、追跡した枠と処理の状況（処理fps、YOLO回数/秒、間引き率）が出ます。`q` か `Esc` で終了します。
- 結果は `results/realtime_tracking/<方式名>/`（カメラ）または `results/record_tracking/<方式名>/`（録画）の下の `realtime_<日時>/` に保存されます（`frames.jsonl` に全フレームの位置、`session.json` に速度・遅延のまとめ、`delayed.mp4` に表示した映像）。保存しないときは `--no-record` を付けます。
- `--method` 以外の引数は、そのまま `realtime_tracking.py` に渡ります。よく使うもの：

| 引数 | 意味 |
|---|---|
| `--camera-index 0` | カメラの番号 |
| `--width 1280 --height 720 --fps 30` | カメラの解像度とfps（既定値） |
| `--video 動画.mp4` | カメラの代わりに録画を、カメラと同じ速さで流す（レコードトラッキングになる） |
| `--imgsz 704` | YOLOの入力サイズ（既定960。バッテリー駆動では704が安定。`b` には使えない） |
| `--delay 3` | 表示の遅延（秒） |
| `--record-raw` | 何も描いていないカメラ映像も `raw.mp4` に保存（後で正解を付けるため） |
| `--duration 60` | 60秒で自動終了 |
| `--size m` | YOLOv5m を使う（既定は s） |

全引数は `& $py tracking/run_tracking.py --help-all` で見られます。

### 同じ条件で比べる：`compare_tracking.py`

方式を順番に動かして、1つの表にまとめます。種類は入力で決まります。

**レコードトラッキングで比べる（既定）**：正解付きの experiment10 を、30fpsのカメラと同じ速さで方式ごとに流します。どの方式にもまったく同じ映像が入るので、精度（TSR）も比べられます。5方式で約10分かかります。

```powershell
& $py tracking/compare_tracking.py --output results/record_compare_ac_20261205
```

**リアルタイムトラッキングで比べる**：実際のカメラで各方式を指定秒数ずつ動かします。映像が方式ごとに違うので、比べられるのは速度と遅延だけです（`--record-raw` を付けて保存しておけば、後で正解を付けられます）。

```powershell
& $py tracking/compare_tracking.py --camera-index 0 --duration 60 --output results/realtime_compare_20261205
```

| 指定 | 例 |
|---|---|
| 方式を選ぶ | `--methods roi30 template g` |
| 各方式を複数回 | `--repeats 3`（回ごとに方式の順番をずらし、電池残量や温度の影響が1つの方式に偏らないようにする） |
| 全方式に同じ引数を足す | `--imgsz 704`（`b` は960のまま） |
| 別の録画でレコードトラッキング | `--video 録画.mp4`（正解がない録画では速度だけ） |
| バッテリー残量の下限 | `--min-battery 15`（これを下回ったら次の実行を始めない） |

保存されるもの（`--output` のフォルダ）：

- `summary.md`：方式ごとの表（複数回なら平均）。見出しに「リアルタイムトラッキング」か「レコードトラッキング」かが入る
- `compare.csv` / `compare.json`：1回ごとの全項目（`mode` 列が `realtime` / `record`）と、各実行フォルダの場所
- `<方式>_r<回>/realtime_<日時>/`：各実行の生データ（`evaluation.json` に採点結果）

表の項目：

| 項目 | 意味 |
|---|---|
| TSR@0.5 | ボールが見えているフレームのうち、推定した枠が正解の枠と半分以上重なった割合（主な指標。レコードトラッキングで正解のある録画のときだけ） |
| AUC | 重なりの閾値を0〜1で変えたときの成功率の平均（閾値によらない補助指標） |
| 中心10px以内 | 推定した枠の中心が正解の中心から10px以内だったフレームの割合（補助指標） |
| 実効fps | 実際に追跡処理をしたフレーム数/秒（入力は30fps） |
| 間引き率 | 処理が追いつかず省いたフレームの割合（省いたフレームの位置は前後から補間） |
| 処理ms中央値 | 1フレームの処理時間 |
| YOLO回/秒 | 実際にYOLOを呼んだ回数 |
| 結果の遅延 | 撮影（PCが受け取った時刻）から追跡結果ができるまでの時間。補間のための先読み（bridgeは0.4秒）と、処理待ちを含む。`b` は先読みなしなので、処理が追いつけばこれが最も短い |

画面に出す遅延（既定3秒）は全方式で同じに固定しているので、「結果の遅延」がその方式で本当に必要な遅延の目安になります。
カメラ内部やモニターの遅れは含みません。電源（AC/バッテリー）と残量も1回ごとに記録するので、ACとバッテリーの結果は分けて比べてください。
同じ設定でも1回ごとに2〜3ポイントのぶれがあるので（2026-11-26の再測定）、差が小さいときは `--repeats` を増やしてください。

---

## 2. 追跡＋得点判定（`shot/`）

### リアルタイムトラッキング＋得点判定：`run_shot.py`

```powershell
& $py shot/run_shot.py --method roi30 --camera-index 0 --select-rim
```

- カメラは三脚で固定します。起動すると最初のフレームが出るので、リングの口を囲むようにドラッグして Enter を押します。
- コンソールに `rim = 728,128,782,144 (reuse with --rim)` と出るので、同じ位置なら次からは `--rim 728,128,782,144` で始められます。
- 画面に「SHOT MADE／MISS」と累計（例：made 3 / 5）が出ます。保存先は `results/realtime_shot/<方式名>/realtime_<日時>/` で、`shots.jsonl` に1本ごとの結果（開始・終了フレーム、成功/失敗、理由）が入ります。
- 方式名とその他の引数は `run_tracking.py` と同じです。`--camera-index` の代わりに `--video 録画.mp4 --rim ...` を指定すると、レコードトラッキング＋得点判定になり、`results/record_shot/` に保存されます。

判定のしくみ（`basketball_tracking_midterm/src/shot.py`）：ボールがリングの上の接近エリアに入ったら見張り始め、リングの高さを上から下へ口の中で通過し、その後リングの下に見えるか、ネットに隠れて見えなくなったら「成功」、弾かれて上に戻る・口の外を通る・リングの横に落ちたら「失敗」です。詳しくは [体育館準備のレポート](../basketball_tracking_midterm/reports/2026-11-26-gym-day-prep/README.md) を参照してください。

### レコードトラッキング＋得点判定で比べる：`compare_shots.py`

```powershell
& $py shot/compare_shots.py --output results/record_shots_ac_20261205
```

目で付けたシュートのラベル（`basketball_tracking_midterm/data/shot_labels_visual.csv`、experiment10・11・12）がある録画を、方式ごとにカメラと同じ速さで流して、得点判定を評価します。録画を使うので、これはレコードトラッキングの実験です（表の見出しと `shots_compare.json` の `mode` にもそう記録します）。リングの位置はラベルの値を使います。

| 項目 | 意味 |
|---|---|
| 適合率 | 判定したシュートのうち、本当にシュートだった割合 |
| 再現率 | 本当のシュートのうち、判定できた割合 |
| 成功/失敗の正解率 | 検出できたシュートのうち、成功/失敗まで合っていた割合 |
| 通しの正解率 | 本当のシュートのうち、検出でき、成功/失敗も合っていた割合 |

3本の動画を合わせてもシュートは数十本なので、1本違うと数%変わります。`--methods`、`--videos experiment11 experiment12`、`--imgsz 704` なども使えます。

撮影した新しい動画に正解のラベルを付けたら、`shot_labels_visual.csv` と同じ列（video, start_frame, end_frame, result, rim_x1…rim_y2, note）で行を足し、動画を `編集済み元データ/<名前>_編集.mp4` に置けば、そのまま `--videos <名前>` で使えます。

---

## 3. 魚眼カメラの撮影（`fisheye/`）

カメラの仕様：Accuvision、UVC、USB3.0、NV12 1920x1080 60fps、2台を同期させる機能なし、iSerialNumber で1台ずつ識別。
1台あたり約1.5Gbps（1920×1080×1.5バイト×60fps）使うので、2台は別々のUSBコントローラーにつなぎます。

### 手順1：カメラの確認 `list_cameras.py`

```powershell
& $py fisheye/list_cameras.py --probe
```

つながっているカメラごとに、OpenCVの番号・名前・**シリアル番号（iSerialNumber）**・**USBコントローラー**が出ます。
`--probe` を付けると、各カメラを NV12 1920x1080 60fps で3秒開き、実際の形式と実測fpsを表示します。

- 番号は挿し直すと変わることがあるので、撮影ではシリアル番号で指定します。
- 2台が同じUSBコントローラーにつながっていると警告が出ます。ノートPCの左右のポートや、USB-Cポートは別のコントローラーのことが多いです。
- シリアル番号は、DirectShow のデバイス情報から Windows のデバイスツリーをたどって読みます（追加のソフトは不要）。カメラがシリアル番号を持たない場合は「なし」と出ます。

### 手順2：1台で撮る `record_one.py`

```powershell
& $py fisheye/record_one.py --serial <シリアル番号>
```

`q` か `Esc` で終了します。撮影中に `m` を押すと、その時刻が `markers.csv` に残ります。保存先は `results/fisheye/one_<日時>/` です。

### 手順3：2台で撮る `record_two.py`

```powershell
& $py fisheye/record_two.py --serials <シリアル1> <シリアル2>
```

保存先は `results/fisheye/two_<日時>/` で、2台ぶんの `cam_<シリアル>.mp4` と `cam_<シリアル>_timestamps.csv` ができます。
2台が同じ時計（同じプログラム内の QueryPerformanceCounter、開始時刻も共通）で時刻を記録するので、2台の時刻はそのまま引き算できます。
撮影の最初にフラッシュを光らせるか手を叩いて `m` を押しておくと、後で2台の映像を目で見比べて、ずれを確認できます。

### 共通の引数

| 引数 | 既定 | 意味 |
|---|---|---|
| `--width --height --fps` | 1920 1080 60 | カメラに要求する解像度とfps |
| `--fourcc` | NV12 | カメラに要求する画素形式 |
| `--codec` | auto | 動画の圧縮方法。auto は ffmpeg+NVENC（GPU）→ ffmpeg+x264 → OpenCVのMJPG の順で使えるもの。`none` は動画を保存せず時刻だけ記録（fps・帯域の確認用） |
| `--quality` | 20 | 画質（NVENCの -cq、x264の -crf。小さいほど高画質で大きいファイル） |
| `--queue-frames` | 90 | 圧縮待ちで貯められるフレーム数（1080pで1枚約6MB）。あふれたフレームは動画に書かず、記録に残す |
| `--duration` | 0 | 指定秒数で自動終了（0は手動） |
| `--backend` | dshow | OpenCVの入力方式。シリアル番号での指定は dshow のみ。うまく60fps出ないときは `--backend msmf --index N` も試せる |
| `--no-preview` | − | プレビュー画面を出さない（PCの負荷を下げる） |

要求と違う形式（例：NV12でなくMJPG、60fpsでない）でカメラが動いたときは、開始時に「※要求と違う形式」と表示されます。

### 保存されるファイル

`<名前>_timestamps.csv`（1フレーム1行）：

| 列 | 意味 |
|---|---|
| seq | 受け取った順の番号（0から） |
| file_frame | 動画ファイルの中で何番目のフレームか。圧縮が追いつかず書けなかったフレームは -1 |
| host_time_s | 撮影開始時刻 t0 からの、PCがフレームを受け取った時刻（秒、ナノ秒の桁まで）。2台版では2台で共通 |
| host_perf_counter_ns | 同じ時刻の QueryPerformanceCounter の生の値（ナノ秒） |
| host_unix_ns | 同じ時刻の UTC の時計（ナノ秒） |
| interval_ms | 前のフレームとの間隔 |
| suspected_gap | 間隔が1.5フレーム分を超えたら1（その間のフレームが失われた可能性） |

**動画の k 番目のフレームの時刻は、file_frame が k の行の host_time_s を使ってください。** 動画ファイルに書かれたfps（60）は名目上の値で、実際の間隔とは違います。

`session.json`：カメラごとのシリアル番号・VID/PID・USBコントローラー・実際の形式・実測fps・間隔の中央値/95%点/最大・欠落の疑いの数・書けなかった数、時計の情報（QueryPerformanceCounter の周波数、UTCとの対応）、共通の開始時刻。

受信時刻について：DirectShow（既定）では、新しいフレームを受け取ってBGRに変換し終えた直後の時刻です。変換にかかる数msはどのフレームでもほぼ同じなので、2台の比較ではほぼ打ち消されます。カメラ内部で露光してからUSBで届くまでの遅れは含みません（同じ型番なら2台でほぼ同じと考えられますが、未測定です）。

### 手順4：2台のフレームを組にする `pair_frames.py`

```powershell
& $py fisheye/pair_frames.py results/fisheye/two_20261205_101500
```

受信時刻が最も近いフレーム同士を1対1で組にして `pairs.csv`（各動画内のフレーム番号と時刻差）と `pairs_summary.json` を作ります。
時刻差が半フレーム（60fpsで約8.3ms）を超える組は捨てます（`--max-diff-ms` で変更）。マーカーで2台の遅れの差がわかったら `--offset-ms` で補正できます。
2台は同期していないので、撮影タイミングは最大で約8msずれます。速いボールの三角測量では、組にしたあと時刻で位置を補間するのが確実です。

魚眼レンズのキャリブレーションと三角測量は、中間実験の `scripts/fisheye_calibrate.py` と `scripts/triangulate_ball.py` を使います。

---

## 動作確認したこと（2026-12-04）

- 中間実験のテスト75件（追加した条件Bのテスト1件を含む）と、このフォルダのテスト11件がすべて通りました。
- `compare_tracking.py` のレコードトラッキングで `template`・`b`・`full30` を experiment10 の最初の8秒で通して動かし、表ができることを確認しました。さらに `template` で experiment10 全編を流し、TSR@0.5・AUC・中心10px以内率まで採点できることを確認しました（バッテリー駆動で間引き率が82%だったため、TSR@0.5は50.0%と低く、方式の評価には使えません）。
- PC内蔵カメラ（Surface Camera Front）で、番号とシリアル番号の対応づけ、USBコントローラーの表示、`record_one.py` による録画と時刻の記録を確認しました。内蔵カメラは NV12・60fps に対応していないため、警告が出ることも確認しました。
- **魚眼カメラ本体と、2台同時の撮影（`record_two.py`）はまだ試せていません。** 最初に `list_cameras.py --probe` と `record_two.py --codec none --duration 30` で、2台とも60fps出るか、欠落の疑いが出ないかを確認してください。
