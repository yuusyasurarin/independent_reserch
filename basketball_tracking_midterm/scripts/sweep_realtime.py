"""Measure real-time tracking at several settings under the CURRENT power condition.

The gym runs on battery, where the GPU is clocked down and the validated 960 px
setting cannot keep up with 30 fps. This runs realtime_tracking.py on the annotated
video (paced as a 30 fps camera) once per setting, scores each run against the
ground truth and writes one table. Power source, battery level and GPU clock are
stored per run, so battery and AC results are never mixed up.

Every number comes from an actual run. A failed or skipped setting is written as
failed/skipped, never filled in. Settings chosen from this table are development
choices on the same video the method was designed on, not an independent test.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, load_config, power_state, resolve, save_csv, save_json
from scripts.evaluate_realtime_log import evaluate
from scripts.research_g import PROFILES


def row_from(evaluation,session,label,imgsz,profile,run):
    t,b,power=evaluation['tracking'],evaluation['by_processing'],session['power']
    gpu=lambda p:(p.get('gpu') or {}).get('clock_mhz')
    return dict(label=label,status='ok',imgsz=imgsz,profile=profile,
        power_source_start=power['start']['source'],power_source_end=power['end']['source'],
        battery_percent_start=power['start']['battery_percent'],battery_percent_end=power['end']['battery_percent'],
        gpu_clock_mhz_start=gpu(power['start']),gpu_clock_mhz_end=gpu(power['end']),
        captured=session['captured'],drop_rate=session['tracking']['drop_rate'],
        measurement_fps=b['effective_measurement_fps'],yolo_calls=session['tracking']['yolo_calls'],
        processing_ms_median=session['tracking']['processing_ms']['median'],processing_ms_p95=session['tracking']['processing_ms']['p95'],
        tsr_iou_05=t['tsr_iou_05'],tsr_iou_03=t['tsr_iou_03'],output_rate_visible=t['output_rate_visible'],
        tsr_iou_05_processed=b['processed']['tsr_iou_05'],tsr_iou_05_skipped=b['skipped']['tsr_iou_05'],
        longest_unmeasured_s=b['longest_unmeasured_s'],longest_failure_at_05_s=t['longest_failure_at_05_s'],
        display_delay_median_s=session['display_delay_s']['median'],display_delay_p95_s=session['display_delay_s']['p95'],
        missing_results=session['missing_results'],run=str(run))


def main(args):
    cfg=load_config(args.config or ROOT/'configs/experiment_f.json')
    video=resolve(cfg['video']);out=resolve(args.output);out.mkdir(parents=True,exist_ok=True)
    table=out/'sweep.csv'
    if table.exists():raise FileExistsError(f'{table} exists; use a new --output so earlier measurements are not overwritten')
    rows=[];started=datetime.now(timezone.utc).isoformat()
    def save():
        keys=list(dict.fromkeys(k for r in rows for k in r))
        save_csv(table,[{k:r.get(k,'') for k in keys} for r in rows])
        save_json(out/'sweep.json',dict(started_utc=started,video=str(video),config=str(args.config or 'configs/experiment_f.json'),
            size=args.size,delay_s=args.delay,max_backlog_s=args.max_backlog,min_battery_percent=args.min_battery,rows=rows,
            scope='Paced-file development measurements on the annotated video under the power state recorded per row; '
                  'one run per setting, so small differences are not statistically established.'))
    for profile in args.profiles:
        for imgsz in args.imgsz:
            label=f'{args.size}_G_{profile}_{imgsz}'
            power=power_state()
            if power['source']=='battery' and power['battery_percent'] is not None and power['battery_percent']<args.min_battery:
                rows.append(dict(label=label,status=f'skipped: battery {power["battery_percent"]}% < {args.min_battery}%',imgsz=imgsz,profile=profile));save()
                print('SKIPPED',label,rows[-1]['status'],flush=True);continue
            target=out/label;before=set(target.glob('realtime_*')) if target.exists() else set()
            command=[sys.executable,str(ROOT/'scripts/realtime_tracking.py'),'--video',str(video),'--no-display','--record',str(target),
                     '--size',args.size,'--profile',profile,'--imgsz',str(imgsz),'--delay',str(args.delay),'--max-backlog',str(args.max_backlog)]
            if args.config:command+=['--config',str(args.config)]
            if args.duration:command+=['--duration',str(args.duration)]
            print('RUN',label,power,flush=True)
            done=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
            new=sorted(set(target.glob('realtime_*'))-before) if target.exists() else []
            if done.returncode or len(new)!=1 or not (new[0]/'session.json').is_file():
                rows.append(dict(label=label,status=f'failed: exit {done.returncode}',imgsz=imgsz,profile=profile));save()
                print('FAILED',label,done.stderr[-2000:],flush=True);continue
            session=json.loads((new[0]/'session.json').read_text(encoding='utf-8'))
            if args.duration:
                # A truncated run cannot be scored against the full ground truth; keep speed figures only.
                rows.append(dict(label=label,status='ok (speed only: --duration)',imgsz=imgsz,profile=profile,
                    power_source_start=session['power']['start']['source'],drop_rate=session['tracking']['drop_rate'],
                    processing_ms_median=session['tracking']['processing_ms']['median'],run=str(new[0])))
            else:
                rows.append(row_from(evaluate(new[0],args.config),session,label,imgsz,profile,new[0]))
            save();print('DONE',label,{k:rows[-1].get(k) for k in ('drop_rate','measurement_fps','tsr_iou_05','power_source_start','power_source_end')},flush=True)
    print('Saved:',table)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config',type=Path,help='experiment config; default configs/experiment_f.json (experiment10)')
    p.add_argument('--size',choices=['s','m'],default='s')
    p.add_argument('--imgsz',type=int,nargs='+',default=[960,800,704,640],help='detector input sizes (multiples of 32)')
    p.add_argument('--profiles',nargs='+',choices=PROFILES,default=['f'],help='YOLO call budgets: f=15/s, budget10=10/s, budget5=5/s')
    p.add_argument('--delay',type=float,default=3.);p.add_argument('--max-backlog',type=float,default=1.)
    p.add_argument('--min-battery',type=int,default=15,help='on battery, stop starting new runs below this charge (percent)')
    p.add_argument('--duration',type=float,default=0.,help='seconds per run for a quick speed-only check (no accuracy)')
    p.add_argument('--output',type=Path,required=True,help='new folder, e.g. results/realtime_battery_sweep')
    a=p.parse_args()
    if any(v<32 or v%32 for v in a.imgsz) or not 0<=a.min_battery<=100 or a.duration<0:p.error('Invalid settings')
    main(a)
