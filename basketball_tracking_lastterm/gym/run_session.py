"""【12/14 体育館】決めた順番で、リアルタイム追跡＋得点判定を続けて動かす（2026-12-10 追加）。

どの実行にも、次を必ず付けます（付け忘れを防ぐため、このプログラムが自動で付けます）。
  --record-raw     生映像 raw.mp4 を残す（後で正解を付け、全方式に同じ映像を流して比べるため）
  --rim            リングの位置（全実行で同じ値。カメラを動かしたら測り直す）
  --duration       枠ごとの時間で自動終了（Q / Esc で早めに次へ進むこともできる）
  得点判定 v1・v1m0・v2 を同時に記録（画面は v1m0）。画面で M / X / E を押すと live_labels.csv に残る

計画（--plan）
  rim  1分だけ `g` を動かし、最初の画面でリングを囲む（--select-rim）。表示された rim を以降で使う
  A    バッテリー駆動のリアルタイム比較。b / g / g_la / roi30 / roi30_la / roi30_la / roi30 / g_la / g / b を各6分
       （_la は負荷適応あり。前後対称の順なので電池残量の影響が偏らない）
  B    残りの方式のリアルタイムの記録と得点判定のデータ集め。template / template_roi30 / roi30_la を各10分
       （AC 電源があればつないでよい。電源は自動で記録される）

試合ごとに動かす（--per-game、2026-12-14 追加）
  1つの枠 = 試合1つ。各枠の前にコンソールで Enter を待つ（試合の合間は何も動かさない）
  枠は時間では終わらない。試合が終わったら映像の窓で Q か Esc → 記録を保存して、次の枠の前で待つ
  --minutes を一緒に付けたときだけ、その時間を上限として自動で終える

止め方
  1つの枠を終える         … 映像の窓で Q か Esc（--per-game なしならすぐ次の枠、ありなら Enter を待つ）
  計画全体を止める         … コンソールで Ctrl+C を1回だけ（記録を保存してから止まる。2回押さない）
                             --per-game で Enter を待っているときは q と Enter でも止まる
  途中から再開             … --start A06 のように枠の名前を指定

例:
  python gym/run_session.py --plan rim --camera-index 1
  python gym/run_session.py --plan A --camera-index 1 --rim 589,291,631,303
  python gym/run_session.py --plan A --camera-index 1 --rim 589,291,631,303 --per-game
  python gym/run_session.py --plan A --camera-index 1 --rim 589,291,631,303 --start A06
  python gym/run_session.py --plan B --camera-index 1 --rim 589,291,631,303
"""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym.gym_common import CONDITIONS, DEFAULT_ROOT, MIDTERM, PLANS, command, read_json  # noqa: E402

LOG_FIELDS = ["slot", "condition", "started", "folder", "stop_reason", "complete", "seconds", "power_start", "battery_start",
              "power_end", "battery_end", "battery_saver_start", "captured", "drop_rate", "yolo_per_s", "yolo_skipped_load",
              "raw_recorded", "raw_dropped", "shots_v1", "shots_v1m0", "shots_v2", "live_made", "live_miss"]


def power():
    sys.path.insert(0, str(MIDTERM))
    from src.common import power_state
    return power_state()


def run_child(cmd):
    print("実行:", subprocess.list2cmdline(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd=MIDTERM)
    interrupted = False
    while True:
        try:
            return proc.wait(), interrupted
        except KeyboardInterrupt:
            interrupted = True
            print("Ctrl+C を受け取りました。記録の保存が終わるまで待っています（もう押さないでください）…", flush=True)


def slot_seconds(plan_name, plan_minutes, minutes=None, per_game=False):
    """枠の長さ（秒）。None は「時間で終えない」（Q / Esc で終える）。"""
    if plan_name == "rim":
        return 60*plan_minutes
    if per_game:
        return 60*minutes if minutes else None
    return 60*(minutes or plan_minutes)


def wait_for_start(slot, condition):
    """--per-game のとき、試合が始まるまで待つ。続けるなら True。"""
    try:
        answer = input(f"\n次は {slot}（{condition}）。試合が始まったら Enter（ここで終えるなら q と Enter）: ")
    except (KeyboardInterrupt, EOFError):
        return False
    return answer.strip().lower() != "q"


def row_for(slot, condition, started, folder):
    runs = sorted(folder.glob("realtime_*"))
    row = dict(slot=slot, condition=condition, started=started, folder=str(runs[-1]) if runs else "（なし）")
    s = read_json(runs[-1]/"session.json") if runs else None
    if not s:
        row["stop_reason"] = "session.json なし"
        return row
    t, p = s["tracking"], s.get("power") or {}
    st, en = p.get("start") or {}, p.get("end") or {}
    received = max(1, t["received"])
    shots = (s.get("shots") or {}).get("judges") or {}
    fmt = lambda j: f"{shots[j]['made']}/{shots[j]['attempts']}" if j in shots else ""
    row.update(stop_reason=s.get("stop_reason"), complete=s.get("complete"), seconds=round(s["session_seconds"]),
               power_start=st.get("source"), battery_start=st.get("battery_percent"), power_end=en.get("source"),
               battery_end=en.get("battery_percent"), battery_saver_start=st.get("battery_saver"),
               captured=t["received"], drop_rate=round(t["dropped"]/received, 4), yolo_per_s=round(t["yolo_calls"]*30/received, 1),
               yolo_skipped_load=t.get("yolo_skipped_load", ""), raw_recorded=s.get("raw_recorded"),
               raw_dropped=len(s.get("raw_dropped_frames") or []), shots_v1=fmt("v1"), shots_v1m0=fmt("v1m0"), shots_v2=fmt("v2"),
               live_made=(s.get("live_labels") or {}).get("made"), live_miss=(s.get("live_labels") or {}).get("miss"))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", choices=list(PLANS), required=True)
    p.add_argument("--camera-index", type=int, required=True, help="カメラの番号（12/08 の体育館では 1）")
    p.add_argument("--rim", help="リングの位置 x1,y1,x2,y2（--plan rim 以外では必須）")
    p.add_argument("--minutes", type=float, help="各枠の時間（分）。省略時は計画の値（A は6分、B は10分）")
    p.add_argument("--start", help="この枠から始める（例 A06）")
    p.add_argument("--per-game", action="store_true",
                   help="1つの枠を試合1つにする。各枠の前に Enter を待ち、枠は Q / Esc で終える（--minutes を付けたときだけ上限）")
    p.add_argument("--min-battery", type=float, default=20., help="バッテリー駆動でこの残量（%%）未満なら次の枠を始めない")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="保存先のフォルダ")
    a, extra = p.parse_known_args()
    plan = PLANS[a.plan]
    if a.plan != "rim" and not a.rim:
        p.error("--rim を指定してください（先に --plan rim で測る）")
    if a.start:
        names = [s for s, _, _ in plan]
        if a.start not in names:
            p.error(f"--start は {names} のどれか")
        plan = plan[names.index(a.start):]
    a.root.mkdir(parents=True, exist_ok=True)
    log_path = a.root/"session_log.csv"
    new_log = not log_path.exists()
    print(f"保存先: {a.root}\n計画 {a.plan}: " + " → ".join(f"{s}({c})" for s, c, _ in plan), flush=True)
    for slot, condition, minutes in plan:
        if condition not in CONDITIONS:
            raise KeyError(condition)
        per_game = a.per_game and a.plan != "rim"
        if per_game and not wait_for_start(slot, condition):
            print(f"ここで止めます。続きは --start {slot} で再開できます", flush=True)
            break
        pw = power()
        if pw["source"] != "ac" and pw["battery_percent"] is not None and pw["battery_percent"] < a.min_battery:
            print(f"バッテリー残量 {pw['battery_percent']}% が {a.min_battery}% 未満なので、{slot} 以降は始めません。"
                  f"電源をつなぐか、--start {slot} で後から再開してください", flush=True)
            break
        stamp = datetime.now().strftime("%H%M%S")
        folder = a.root/f"{slot}_{condition}_{stamp}"   # 同じ枠をやり直しても前の記録を上書きしない
        seconds = slot_seconds(a.plan, minutes, a.minutes, per_game)
        length = f"{seconds/60:g}分" if seconds else "試合が終わったら映像の窓で Q"
        print(f"\n=== {slot}: {condition}（{length}）  電源 {pw['source']} {pw['battery_percent']}%  "
              f"バッテリー節約 {pw.get('battery_saver')} ===", flush=True)
        cmd = command(condition, folder, camera_index=a.camera_index, rim=a.rim, select_rim=a.plan == "rim",
                      seconds=seconds, extra=extra)
        started = datetime.now().isoformat(timespec="seconds")
        code, interrupted = run_child(cmd)
        row = row_for(slot, condition, started, folder)
        with log_path.open("a", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if new_log:
                w.writeheader(); new_log = False
            w.writerow(row)
        print(f"--- {slot} 終了: 止め方 {row.get('stop_reason')}、間引き率 {row.get('drop_rate')}、YOLO {row.get('yolo_per_s')}回/秒、"
              f"YOLOを省いた {row.get('yolo_skipped_load')}、raw 書けなかった {row.get('raw_dropped')}、"
              f"電池 {row.get('battery_start')}→{row.get('battery_end')}%、判定 v1m0 {row.get('shots_v1m0')}、"
              f"その場の記録 成功{row.get('live_made')} 失敗{row.get('live_miss')}", flush=True)
        if row.get("raw_dropped"):
            print("※ raw.mp4 に書けなかったフレームがあります。後で全方式を流すときは注意（check_session.py で確認）", flush=True)
        if interrupted or row.get("stop_reason") == "ctrl_c":
            print("Ctrl+C で止めたので、計画をここで終えます。続きは --start で再開できます", flush=True)
            break
        if code:
            print(f"エラーで終了しました（終了コード {code}）。上の表示を確認してください", flush=True)
            break
    print(f"\n記録の一覧: {log_path}")


if __name__ == "__main__":
    main()
