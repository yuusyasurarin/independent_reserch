# 生映像だけを撮る手順（record_raw.py）

ネットの中を通ったか、リングの手前・奥を落ちたかを見分ける分類を確かめるための撮影手順です（2026-12-17 作成）。
撮影中は追跡も得点判定もせず、カメラの映像（raw.mp4）と、その場で押した成功・失敗の記録だけを残します。
ボールの位置は、帰ってから録画を流し直して作ります。

## 1. 環境に入る

PowerShell を開いて、最初に1回だけ実行します。

```powershell
cd D:\自主研究\independent_reserch\basketball_tracking_lastterm
..\basketball_tracking_midterm\.venv\Scripts\Activate.ps1
```

行の先頭に `(.venv)` が付けば入れています。以下のコマンドはすべて、この状態で実行します。

`Activate.ps1` が「スクリプトの実行が無効」で止まる場合は、次のどちらかにします。

- そのウィンドウだけ許可してから、もう一度実行する：
  `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
- 環境に入らず、Python の場所を変数に入れて使う（12/14 と同じやり方）。以下の `python` は `& $py` に読み替えます：
  `$py = "..\basketball_tracking_midterm\.venv\Scripts\python.exe"`

## 2. 撮影前の確認

カメラを 12/14 と同じ位置に三脚で固定します。リングは画面の右寄りで、リングとネットが横から見える位置です。

```powershell
python gym/preflight.py --camera-index 1 --root results/gym_YYYYMMDD
```

- 「要確認」が出たら直します。特に次の3つです。
  - 残量 95% 以上
  - バッテリー節約機能が False
  - 実測 27 fps 以上
- 保存された写真（`results/gym_YYYYMMDD/preflight_camera1_*.jpg`）で、リングとネット全体が画面に入っているかを確認します。
- カメラが映らないときは、`--camera-index 0` や `2` も試します。

`YYYYMMDD` は撮影日に置き換えます（例：`gym_20261220`）。

## 3. 撮影

### 1回目（リングの位置を指定する）

```powershell
python gym/record_raw.py --camera-index 1 --select-rim --record results/gym_YYYYMMDD/S01
```

- 最初の画面で、リングの口（輪の左端から右端まで）をぴったり囲むようにドラッグして、Enter を押します。
- コンソールに `rim = 653,263,699,274 (reuse with --rim)` のように出るので、この4つの数字をメモします。

### 2回目から（同じリングの位置を使う）

```powershell
python gym/record_raw.py --camera-index 1 --rim 653,263,699,274 --record results/gym_YYYYMMDD/S02
```

- 保存先の `S01`、`S02` … は、回ごとに変えます。同じ名前でも上書きはされず、下に時刻つきのフォルダが作られます。
- 決まった時間で止めたいときは `--duration 600`（秒）を付けます。
- 画面が大きすぎるときは `--display-scale 0.6` を付けます。

### 撮影中のキー（映像のウィンドウで押す）

| キー | 意味 |
|---|---|
| M | 成功（ボールがネットを通った瞬間に押すのが目安） |
| X | 失敗（リングに一番近づいた瞬間に押すのが目安） |
| E | 採点から外す区間の始まり・終わり（練習ではない場面など） |
| Q / Esc | その回を終える（Ctrl+C でも、保存してから終わります） |

押した記録は、あとで正解を付けるときの目印に使うだけです。押し忘れても困りません。

### 画面の見方

- 1行目には、経過時間、フレーム番号、実測の fps、書けなかったフレームの数（write-dropped）、電池残量が出ます。
- **1行目が赤くなったら**、fps が 28 を下回ったか、書けないフレームが出ています。他のアプリを閉じてください。
  書けないフレームがあった回は、フレーム番号がずれるので流し直しに使えません。
- リングの枠（紫）は画面に出すだけで、raw.mp4 には描き込みません。

### 守ること

- カメラと三脚を動かさない。動いたら、`--select-rim` でリングを測り直して、新しい保存先で撮り直します。
- PC の画面を閉じない・スリープさせない。ターミナルの×ボタンで閉じない。

## 4. どんなシュートを撮るか

12/14 では、2D ではリングの中を通ったように見えて実は失敗したシュートが、106本中 11本しかありませんでした。
次のシュートを意図的に混ぜてください。

| 種類 | 打ち方 | 目安の本数 |
|---|---|---|
| リングの手前に落ちる失敗 | 短めに打つ | 15本以上 |
| リングの奥に落ちる失敗 | 長めに打つ（板とリングの間に落ちるもの） | 15本以上 |
| 成功 | ふつうに入れる | 30本以上 |
| リングに当たって跳ねる | 入るもの・外れるもの | 何本でも |

奥に落ちる失敗は、ボールに網目がかかって見えるため一番見分けにくく、今のデータにはほとんどありません。必ず入れたい種類です。

## 5. 撮影のあと（家で、AC 電源につないで）

### 正解を付ける

```powershell
python v2/label_shots_v2.py results/gym_YYYYMMDD/S01/realtime_<時刻>
```

- M（成功）か X（失敗）をシュートごとに押します。N / P で、体育館で押した位置へ移動できます。
- 詳しい操作は `v2/label_shots_v2.py` の先頭に書いてあります。
- 正解は、実行フォルダの `shot_labels.csv` に保存されます。

### ボールの位置を作る（流し直し）

```powershell
python gym/replay_raw.py results/gym_YYYYMMDD/S01/realtime_<時刻> --conditions g --output results/gym_YYYYMMDD_replay
```

- 録画と同じ時間がかかります。
- 結果は `results/gym_YYYYMMDD_replay/S01/g/` にできます。
- 正解は元のフォルダのもの（`source_run.json` に場所が残る）を使うので、コピーは要りません。

### 撮った回の確認

各実行フォルダの `session.json` で、次の3つを確かめます。

- `raw_dropped_frames` が空 `[]`
- `measured_fps` が 30 に近い
- `captured` と `raw_recorded` が同じ

## 6. 保存されるファイル

保存先は `results/gym_YYYYMMDD/Sxx/realtime_<時刻>/` です。

| ファイル | 中身 |
|---|---|
| `raw.mp4` | 何も描いていないカメラ映像 |
| `live_labels.csv` | M/X/E を押したフレームの番号 |
| `run_config.json` | リングの位置、カメラの設定、環境、電源 |
| `session.json` | 撮った枚数、書けなかったフレーム、実測の fps、電源（30秒ごとに書き直す） |
| `capture_times.csv` | 各フレームを受け取った時刻（カメラ側の抜けの確認用） |

`results/` は GitHub に公開しません（選手の顔が映るため）。
