"""リアルタイム追跡＋得点判定 v2 の実行プログラム（2026-12-10 追加）。

中間実験の scripts/realtime_tracking.py を写して、次だけを足したもの。元のファイルは変更していない
（12/08 までの結果は元のプログラムで再現できる）。部品（カメラ入力・録画・描画・リングの指定）は元のものを import して使う。

  --load-aware          負荷適応：処理が遅れたら、フレームを捨てる前に YOLO だけを省いて LK で追う（v2/load_aware.py）
  --yolo-skip-backlog   YOLO を省き始める遅れ（秒、既定 0.15）
  得点判定を3つ同時に動かす   v1（余裕0.35、12/08と同じ）、v1m0（余裕0）、v2（余裕0＋ネットでの減速、v2/shot_v2.py）。
                        すべて shots_<名前>.jsonl に記録し、--shot-judge で選んだもの（既定 v1m0）を画面に出し、
                        shots.jsonl にも書く（evaluate_realtime_shots.py はこれを読む）
  その場で正解を記録   画面で M（成功）・X（失敗）・E（試合外の区間の始まり/終わり）を押すと、そのとき画面に出ている
                        フレーム番号を live_labels.csv に残す（後で label_shots.py で確かめる下書き）
  条件 D（2026-12-17 追加） --condition D --method forward --lookahead 0：全画面 YOLO を 3 フレームに 1 回、間は枠を置いたまま
                        （中間の src/tracking.py の TrackingPolicy('D') をそのまま使う。B・G の動きは変えていない）
  生映像の欠け         raw.mp4 に書けなかったフレームの番号を session.json の raw_dropped_frames に残す
                        （0なら raw.mp4 の k 番目＝frame_id k）
"""
import argparse
from collections import OrderedDict, deque
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import signal
import sys
import threading
import time
import traceback

LASTTERM=Path(__file__).resolve().parents[1]
MIDTERM=LASTTERM.parent/'basketball_tracking_midterm'
sys.path.insert(0,str(MIDTERM));sys.path.insert(0,str(LASTTERM))
from src.common import environment, power_state, resolve, save_json, stats
from src.adaptive_tracking import AdaptiveBallPolicy
from src.alternatives import NoLKBallPolicy, RoiScheduler, TemplateBallPolicy
from src.tracking import TrackingPolicy
from src.shot import ShotJudge
from src.detector import Detector
from src.lag_tracking import FixedLagBall
from src.realtime import DelayedOutputStore, TrackingWorker
from scripts.research_g import PROFILES, profile_config
from scripts.realtime_tracking import WINDOW, CameraSource, PacedVideoSource, RecordingWriter, draw, parse_rim, select_rim
from v2.load_aware import LoadAwareWorker
from v2.shot_v2 import FROZEN, ShotJudgeV2

RUNNER='basketball_tracking_lastterm/v2/realtime_v2.py'
LIVE_KEYS={ord('m'):'made',ord('M'):'made',ord('x'):'miss',ord('X'):'miss',ord('e'):'exclude',ord('E'):'exclude'}


def make_judges(rim,fps):
    """名前 -> 得点判定。どれも同じ位置の列を受け取る。"""
    return OrderedDict(v1=ShotJudge(rim,fps),v1m0=ShotJudge(rim,fps,margin_halfwidths=0.),v2=ShotJudgeV2(rim,fps))


class RawWriter(RecordingWriter):
    """raw.mp4 用。キューがあふれて書けなかったフレーム番号を覚えておく。"""
    def __init__(self,*a,**k):
        super().__init__(*a,**k);self.dropped_frames=[]
    def put_seq(self,seq,image):
        before=self.dropped
        self.put(image,None,None)
        if self.dropped>before:self.dropped_frames.append(seq)


def run(args):
    import cv2
    import numpy as np
    import torch
    clock=time.perf_counter
    cfg=profile_config(args.profile,args.config);cfg['device']=args.device
    if args.max_interval:cfg['adaptive']['max_interval']=args.max_interval
    if args.max_yolo_hz:cfg['adaptive']['max_yolo_hz']=args.max_yolo_hz
    if args.imgsz!=cfg['imgsz']:
        cfg['g_development_override']=dict(imgsz=args.imgsz,reason='Explicit real-time development override; not val-selected')
        cfg['imgsz']=args.imgsz
    if args.device=='cpu':torch.set_num_threads(args.cpu_threads);torch.set_num_interop_threads(1)
    detector=Detector(cfg,args.size,args.condition)
    source=(PacedVideoSource(resolve(args.video),clock) if args.video
            else CameraSource(args.camera_index,args.width,args.height,args.fps))
    fps,width,height=source.fps,source.width,source.height
    rim=parse_rim(args.rim) if args.rim else None
    if args.select_rim:rim=select_rim(source)
    judges=make_judges(rim,fps) if rim else OrderedDict()
    judge=judges.get(args.shot_judge)
    power_start=power_state()
    output=None;recorder=None;framelog=None;raw_recorder=None;shotlog=None;shotlogs={};livelog=None
    if args.record:
        output=resolve(args.record)/f'realtime_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}'
        output.mkdir(parents=True,exist_ok=False)
        recorder=RecordingWriter(output/'delayed.mp4',fps,(width,height));recorder.rim=rim
        raw_recorder=RawWriter(output/'raw.mp4',fps,(width,height),capacity=300,raw=True) if args.record_raw else None
        shotlog=(output/'shots.jsonl').open('w',encoding='utf-8') if judge else None
        shotlogs={name:(output/f'shots_{name}.jsonl').open('w',encoding='utf-8') for name in judges}
        livelog=(output/'live_labels.csv').open('w',encoding='utf-8',newline='');livelog.write('frame,result,wall_s\n');livelog.flush()
        framelog=(output/'frames.jsonl').open('w',encoding='utf-8')
        save_json(output/'run_config.json',dict(args=vars(args),config=cfg,source=source.info,weights=detector.metadata,
            weights_path=str(detector.path),condition=args.condition,method=args.method,rim=rim,shot_options=judge.o if judge else None,runner=RUNNER,
            v2=dict(load_aware=args.load_aware,yolo_skip_backlog_s=args.yolo_skip_backlog if args.load_aware else None,
                    shot_judges={name:j.o for name,j in judges.items()},primary_judge=args.shot_judge if judges else None,shot_v2_frozen=FROZEN),
            frontend=args.frontend if args.condition=='G' else f'TrackingPolicy({args.condition})',
            roi=dict(roi_imgsz=args.roi_imgsz,full_every=args.roi_full_every) if args.roi_imgsz else None,environment=environment(),power_at_start=power_start,command=sys.argv,
            notes='Display delay is fixed after capture; the smoother looks ahead --lookahead seconds; '
                  'frames older than --max-backlog are skipped when newer frames wait.'))
    if args.condition=='B':policy=TrackingPolicy('B',cfg,fps)  # full-frame YOLO on every processed frame
    elif args.condition=='D':policy=TrackingPolicy('D',cfg,fps)  # 2026-12-17 追加：全画面 YOLO を detect_interval（3）フレームに 1 回、間は枠を置いたまま（中間の条件 D）
    else:policy={'nolk':NoLKBallPolicy,'template':TemplateBallPolicy}.get(args.frontend,AdaptiveBallPolicy)(cfg,fps)
    smoother=FixedLagBall(fps,width,height,args.lookahead,args.method,max_bridge_s=args.max_bridge)
    roi=RoiScheduler(cfg['imgsz'],args.roi_imgsz,args.roi_full_every) if args.roi_imgsz else None
    detect=(lambda image:roi.detect(detector,policy,image)) if roi else detector.detect
    worker=(LoadAwareWorker(policy,smoother,detect,fps,args.max_backlog,yolo_skip_backlog_s=args.yolo_skip_backlog,clock=clock)
            if args.load_aware else TrackingWorker(policy,smoother,detect,fps,args.max_backlog,clock))
    store=DelayedOutputStore(args.delay,args.delay+args.hold_margin)
    detector.warmup(width,height)
    if args.device!='cpu':torch.cuda.reset_peak_memory_stats(detector.device)
    pending=queue.Queue();stop=threading.Event();eof=threading.Event();drained=threading.Event()
    errors=[]
    def capture_loop():
        seq=0
        try:
            while not stop.is_set():
                ok,frame=source.read()
                if not ok:break
                t=clock();store.add_frame(seq,t,frame);pending.put((seq,t,frame));seq+=1
        except Exception:errors.append(traceback.format_exc())
        finally:
            eof.set();pending.put(None);source.release()
    def process_loop():
        try:
            while True:
                item=pending.get()
                if item is None:break
                if stop.is_set():continue
                seq,t,frame=item
                for out in worker.step(seq,t,frame,not pending.empty()):store.add_result(out)
            if not stop.is_set():
                for out in worker.flush():store.add_result(out)
        except Exception:errors.append(traceback.format_exc());stop.set()
        finally:drained.set()
    threads=[threading.Thread(target=capture_loop,name='capture',daemon=True),
             threading.Thread(target=process_loop,name='process',daemon=True)]
    session_start=clock()
    for th in threads:th.start()
    if not args.no_display:cv2.namedWindow(WINDOW,cv2.WINDOW_AUTOSIZE)
    trace=deque(maxlen=30);display_delay=[];result_margin=[];missing=0;shown=0;last_shot=None
    last_shown=None;live_count=dict(made=0,miss=0,exclude=0);live_note=None
    print(f'Running: {args.size}/{args.condition} {args.profile} frontend={args.frontend} roi={args.roi_imgsz or "off"} {args.method} delay={args.delay}s lookahead={args.lookahead}s '
          f'max_backlog={args.max_backlog}s {width}x{height}@{fps:g} imgsz={cfg["imgsz"]} device={args.device} '
          f'power={power_start["source"]} {power_start["battery_percent"]}% load_aware={args.load_aware} judge={args.shot_judge if judges else "off"}; q/Esc to quit',flush=True)
    def make_summary(final):
        """final=False: periodic checkpoint while running (power at the end not queried, counts so far)."""
        return dict(complete=final,stop_reason=stop_reason if final else 'running (checkpoint)',
            session_seconds=clock()-session_start,captured=worker.counters['received'],displayed=shown,
            recorded=recorder.written if recorder else 0,recording_dropped=recorder.dropped if recorder else 0,
            raw_recorded=raw_recorder.written if raw_recorder else 0,raw_recording_dropped=raw_recorder.dropped if raw_recorder else 0,
            shots=dict(rim=rim,primary=args.shot_judge,options=judge.o,**judge.score(),events=list(judge.events),
                       judges={name:dict(options=j.o,**j.score()) for name,j in judges.items()}) if judge else None,
            live_labels=dict(live_count),load_aware=args.load_aware,
            raw_dropped_frames=list(raw_recorder.dropped_frames) if raw_recorder else None,
            tracking=worker.summary(),display_delay_s=stats(display_delay),result_margin_s=stats(result_margin),
            missing_results=missing,discarded_unreleased=store.discarded,
            display_delay_target_s=args.delay,lookahead_s=args.lookahead,max_backlog_s=args.max_backlog,
            gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(detector.device) if args.device!='cpu' else None,
            power=dict(start=power_start,end=power_state() if final else None),
            settings=dict(size=args.size,profile=args.profile,imgsz=cfg['imgsz'],
                condition=args.condition,frontend=args.frontend,method=args.method,roi_imgsz=args.roi_imgsz,
                roi_full_every=args.roi_full_every,max_interval=cfg['adaptive']['max_interval'],max_yolo_hz=cfg['adaptive']['max_yolo_hz']),
            roi_calls=dict(roi.counts) if roi else None,
            errors=list(errors),
            scope='Capture-to-release delay on the host clock; camera and monitor latency excluded. Accuracy not evaluated here.')
    stop_reason='running';last_checkpoint=session_start
    try:
        while True:
            now=clock();upto=store.due(now)
            if upto is not None:
                counters=worker.counters
                recent=list(worker.processing_ms)[-60:]
                status=(f"proc {len(recent)*1000/sum(recent) if recent else 0:.1f}fps  YOLO {worker.recent_yolo_hz():.1f}/s"
                        f"  {args.condition}/{args.frontend if args.condition=='G' else 'full'}{'+ROI' if roi else ''}"
                        f"  backlog {worker.backlog_s[-1] if worker.backlog_s else 0:.2f}s",
                        f"dropped {counters['dropped']}/{counters['received']} ({counters['dropped']/max(1,counters['received']):.1%})"
                        f"  buffered {store.buffered_frames()}  missing {missing}")
                for seq,t_capture,image,result in store.release(upto):
                    delay=now-t_capture;display_delay.append(delay)
                    margin=None
                    if result is None:missing+=1
                    else:margin=t_capture+args.delay-result['t_result'];result_margin.append(margin)
                    shot=None
                    if judges:
                        bbox=result['bbox'] if result else None
                        centre=((bbox[0]+bbox[2])/2,(bbox[1]+bbox[3])/2) if bbox else None
                        for name,j in judges.items():
                            ev=j.update(seq,centre)
                            if ev is None:continue
                            ev=dict(ev,judge=name)
                            if name in shotlogs:shotlogs[name].write(json.dumps(ev,allow_nan=False)+'\n');shotlogs[name].flush()
                            if name==args.shot_judge:
                                shot=ev;last_shot=(seq,shot)
                                print(f"SHOT {shot['result'].upper()} ({shot['reason']}) at {shot['time_s']:.1f}s  score {judge.score()}  [{name}]",flush=True)
                                if shotlog is not None:shotlog.write(json.dumps(shot,allow_nan=False)+'\n');shotlog.flush()
                    if raw_recorder is not None:raw_recorder.put_seq(seq,image)
                    if framelog is not None:
                        framelog.write(json.dumps(dict(frame_id=seq,capture_s=t_capture-session_start,release_s=now-session_start,
                            display_delay_s=delay,result_ready=result is not None,result_margin_s=margin,
                            processed=result['processed'] if result else None,source=result['source'] if result else None,
                            bbox=result['bbox'] if result else None,confidence=result['confidence'] if result else None,
                            yolo_executed=result['yolo_executed'] if result else None),allow_nan=False)+'\n')
                    if recorder is not None or seq==upto:
                        hud=[f"f={seq} delay {delay:.2f}s/{args.delay:.1f}s  {'result '+result['source'] if result else 'RESULT MISSING'}",*status]
                        if judge is not None:
                            sc=judge.score()
                            recent=f"  last {last_shot[1]['result'].upper()}" if last_shot and seq-last_shot[0]<2*fps else ''
                            hud.append(f"shots[{args.shot_judge}]: made {sc['made']} / {sc['attempts']}{recent}")
                        if output is not None:
                            hud.append(f"live labels M/X/E: made {live_count['made']} miss {live_count['miss']}"
                                       +(f"  <- {live_note[1]} f={live_note[0]}" if live_note and seq-live_note[0]<2*fps else ''))
                        if recorder is not None:recorder.put(image,result,hud)
                        if seq==upto and not args.no_display:
                            canvas=image.copy();draw(canvas,result,trace,hud,rim)
                            if args.display_scale!=1:canvas=cv2.resize(canvas,None,fx=args.display_scale,fy=args.display_scale)
                            cv2.imshow(WINDOW,canvas);shown+=1;last_shown=seq
            elif shown==0 and not args.no_display:
                canvas=np.zeros((round(height*args.display_scale),round(width*args.display_scale),3),np.uint8)
                cv2.putText(canvas,f'buffering {max(0.,args.delay-(now-session_start)):.1f}s',(12,26),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1)
                cv2.imshow(WINDOW,canvas)
            if output is not None and now-last_checkpoint>=args.checkpoint_s:
                # Periodic summary so a run killed in any way (terminal closed, power loss) still leaves session.json.
                last_checkpoint=now
                try:
                    framelog.flush()
                    save_json(output/'session.json',make_summary(final=False))
                except Exception as error:print('checkpoint failed:',repr(error),file=sys.stderr,flush=True)
            if errors:stop_reason='error';break
            if eof.is_set() and drained.is_set() and store.buffered_frames()==0:stop_reason='end_of_input';break
            if args.duration and now-session_start>=args.duration:stop_reason='duration';break
            nxt=store.next_due_time()
            wait=max(1,min(40,int((nxt-clock())*1000))) if nxt is not None else 5
            if args.no_display:time.sleep(wait/1000)
            else:
                key=cv2.waitKey(wait)&0xFF
                if key in (ord('q'),27):stop_reason='q_or_esc';break
                if key in LIVE_KEYS and livelog is not None and last_shown is not None:
                    label=LIVE_KEYS[key];live_count[label]+=1;live_note=(last_shown,label.upper())
                    livelog.write(f"{last_shown},{label},{clock()-session_start:.3f}\n");livelog.flush()
                    print(f'LIVE LABEL {label.upper()} at frame {last_shown}',flush=True)
                try:
                    if cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE)<1:stop_reason='window_closed';break
                except cv2.error:stop_reason='window_closed';break
    except KeyboardInterrupt:
        stop_reason='ctrl_c'
        print('Ctrl+C: stopping and saving the logs (do not press Ctrl+C again)...',flush=True)
    finally:
        # Finish writing the video and logs even if Ctrl+C is pressed again.
        signal.signal(signal.SIGINT,signal.SIG_IGN)
        stop.set()
        for th in threads:th.join(timeout=5)
        if recorder is not None:recorder.close()
        if raw_recorder is not None:raw_recorder.close()
        if shotlog is not None:shotlog.close()
        for f in shotlogs.values():f.close()
        if livelog is not None:livelog.close()
        if framelog is not None:framelog.close()
        if not args.no_display:cv2.destroyAllWindows()
    summary=make_summary(final=True)
    if output is not None:save_json(output/'session.json',summary);print('Saved:',output,f'(stop: {stop_reason})')
    print(json.dumps({k:summary[k] for k in ('session_seconds','captured','missing_results','discarded_unreleased')},indent=1))
    print('tracking:',json.dumps({k:v for k,v in summary['tracking'].items() if k not in ('processing_ms','backlog_s')}))
    print('processing_ms:',summary['tracking']['processing_ms']);print('backlog_s:',summary['tracking']['backlog_s'])
    print('display_delay_s:',summary['display_delay_s']);print('result_margin_s:',summary['result_margin_s'])
    if errors:print('\n'.join(errors),file=sys.stderr);sys.exit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--camera-index',type=int,default=0)
    p.add_argument('--width',type=int,default=1280);p.add_argument('--height',type=int,default=720)
    p.add_argument('--fps',type=float,default=30.,help='nominal camera rate used as the tracker time base')
    p.add_argument('--video',help='process a video file paced at its own fps instead of a camera')
    p.add_argument('--size',choices=['s','m'],default='s');p.add_argument('--profile',choices=PROFILES,default='f')
    p.add_argument('--config',help='experiment config JSON (weights, thresholds); default configs/experiment_f.json')
    p.add_argument('--imgsz',type=int,default=960);p.add_argument('--device',choices=['cpu','cuda:0'],default='cuda:0')
    p.add_argument('--cpu-threads',type=int,default=4)
    p.add_argument('--delay',type=float,default=3.,help='fixed display delay after capture, seconds')
    p.add_argument('--lookahead',type=float,default=.4,help='smoother lookahead, seconds (at least --max-bridge)')
    p.add_argument('--max-bridge',type=float,default=.4,help='longest gap bridge interpolation fills, seconds')
    p.add_argument('--max-backlog',type=float,default=1.,help='skip frames older than this when newer ones wait, seconds')
    p.add_argument('--hold-margin',type=float,default=1.,help='extra seconds frames may wait for display before being discarded')
    p.add_argument('--display-scale',type=float,default=1.);p.add_argument('--no-display',action='store_true')
    p.add_argument('--checkpoint-s',type=float,default=30.,help='with --record, rewrite session.json every this many seconds while running')
    p.add_argument('--duration',type=float,default=0.,help='stop automatically after this many seconds (0 = until q/Esc or end of file)')
    p.add_argument('--record',help='directory; saves delayed.mp4, frames.jsonl, run_config.json, session.json')
    p.add_argument('--record-raw',action='store_true',help='also save the camera frames without drawings as raw.mp4 (needs --record)')
    p.add_argument('--roi-imgsz',type=int,default=0,help='YOLO on a crop around the predicted ball at this input size (0 = whole frame)')
    p.add_argument('--roi-full-every',type=int,default=5,help='every N-th YOLO call uses the whole frame even while tracking')
    p.add_argument('--max-interval',type=int,default=0,help='override adaptive max_interval (frames)')
    p.add_argument('--max-yolo-hz',type=float,default=0,help='override adaptive max_yolo_hz')
    p.add_argument('--frontend',choices=['lk','template','nolk'],default='lk',
                   help='System 1 of condition G: lk (default), template = colour template matching, nolk = ablation without LK (YOLO every --max-interval frames + constant-velocity prediction)')
    p.add_argument('--condition',choices=['G','B','D'],default='G',
                   help='G (default) = adaptive YOLO + System 1; B = baseline that runs full-frame YOLO on every processed frame (imgsz 960 only); '
                        'D = full-frame YOLO every detect_interval (3) frames, box held in between (midterm condition D, added 2026-12-17)')
    p.add_argument('--method',choices=['bridge','forward'],default='bridge',
                   help='fixed-lag output: bridge interpolation (default) or forward = causal output as is (use --lookahead 0)')
    p.add_argument('--rim',help='shot judgement: rim box x1,y1,x2,y2 in frame pixels')
    p.add_argument('--select-rim',action='store_true',help='shot judgement: drag a box around the rim on the first frame')
    p.add_argument('--shot-judge',choices=['v1','v1m0','v2'],default='v1m0',
                   help='shown on screen and written to shots.jsonl; all three are always logged as shots_<name>.jsonl')
    p.add_argument('--load-aware',action='store_true',help='skip YOLO (not the frame) when processing falls behind (v2/load_aware.py)')
    p.add_argument('--yolo-skip-backlog',type=float,default=.15,help='with --load-aware: backlog in seconds above which YOLO is skipped')
    a=p.parse_args()
    if (a.imgsz<32 or a.imgsz%32 or a.delay<0 or a.lookahead<0 or a.max_bridge<=0 or a.max_backlog<0
            or a.hold_margin<=0 or a.fps<=0 or a.display_scale<=0 or a.duration<0 or a.checkpoint_s<=0):
        p.error('Invalid settings')
    if a.condition=='D' and (a.method!='forward' or a.lookahead!=0):
        p.error('--condition D has no interpolation: use --method forward --lookahead 0')
    if a.condition in ('B','D') and (a.frontend!='lk' or a.roi_imgsz or a.max_interval or a.max_yolo_hz or a.imgsz!=960):
        p.error('--condition B/D runs full-frame YOLO on every frame at the val-selected imgsz 960; --frontend/--roi-*/--max-*/--imgsz are condition G options')
    if a.method=='bridge' and a.lookahead<a.max_bridge:p.error('--lookahead must be at least --max-bridge, or bridge cannot see its later anchor')
    if a.lookahead+a.max_backlog>a.delay:p.error('--lookahead + --max-backlog must not exceed --delay, or results arrive after display time')
    if a.no_display and not a.record:p.error('--no-display needs --record, otherwise nothing is produced')
    if a.record_raw and not a.record:p.error('--record-raw needs --record')
    if a.select_rim and a.no_display:p.error('--select-rim needs a display; use --rim instead')
    if a.load_aware and a.condition in ('B','D'):p.error('--load-aware needs a tracker between YOLO calls (condition G); conditions B and D have none')
    if a.load_aware and not 0<=a.yolo_skip_backlog<=a.max_backlog:p.error('--yolo-skip-backlog must be between 0 and --max-backlog')
    if a.roi_imgsz and (a.roi_imgsz%32 or a.roi_imgsz>a.imgsz):p.error('--roi-imgsz must be a multiple of 32 and <= --imgsz')
    run(a)
