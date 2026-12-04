"""Accuracy of a triangulated 3D trajectory, measured against points of known court position.

Step 5 of the fisheye roadmap needs a number for "how many centimetres off is the 3D
position". Record the ball resting at places whose court coordinates you measured with a
tape (on a court line at a known height, hung in the rim, ...), note the time span of
each in camera A time, and list them in a CSV:

    label,start_s,end_s,x,y,z
    freethrow_A_floor,12.0,15.0,8.2,0.0,0.12

x, y, z are the ball CENTRE in the court frame of the court JSON (a ball on the floor has
z = its radius, about 0.12 m). Without --references only coverage is reported.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import save_json, stats
from src.stereo import reference_errors, trajectory_coverage


def main(args):
    with args.trajectory.open(encoding='utf-8-sig',newline='') as f:
        rows=[dict(time_s=float(r['time_s']),x=float(r['x']),y=float(r['y']),z=float(r['z'])) for r in csv.DictReader(f)]
    if not rows:raise ValueError('Trajectory is empty')
    rows.sort(key=lambda r:r['time_s'])
    start=rows[0]['time_s'] if args.start_s is None else args.start_s
    end=rows[-1]['time_s'] if args.end_s is None else args.end_s
    result=dict(trajectory=str(args.trajectory),samples=len(rows),
                coverage=dict(start_s=start,end_s=end,fps=args.fps,**trajectory_coverage(rows,start,end,args.fps)),
                note='Coverage counts every frame time in the span, including moments the ball is hidden from a camera.')
    if args.references:
        with args.references.open(encoding='utf-8-sig',newline='') as f:
            refs=[dict(label=r['label'],**{k:float(r[k]) for k in ('start_s','end_s','x','y','z')}) for r in csv.DictReader(f)]
        if not refs:raise ValueError('Reference file has no rows')
        errors=reference_errors(rows,refs);measured=[e for e in errors if e['samples']]
        result.update(references=errors,references_without_samples=[e['label'] for e in errors if not e['samples']],
                      error_3d_median_m_over_references=stats([e['error_3d_median_m'] for e in measured]),
                      error_horizontal_median_m_over_references=stats([e['error_horizontal_median_m'] for e in measured]),
                      error_vertical_mean_m_over_references=stats([e['error_vertical_mean_m'] for e in measured]))
    save_json(args.output,result)
    print(json.dumps(result,indent=1,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--trajectory',type=Path,required=True,help='CSV from triangulate_ball.py')
    p.add_argument('--references',type=Path,help='CSV: label,start_s,end_s,x,y,z')
    p.add_argument('--fps',type=float,default=30.)
    p.add_argument('--start-s',type=float,help='coverage span start; default first sample')
    p.add_argument('--end-s',type=float,help='coverage span end; default last sample')
    p.add_argument('--output',type=Path,required=True,help='JSON report')
    a=p.parse_args()
    if a.fps<=0:p.error('Invalid settings')
    main(a)
