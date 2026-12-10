import cv2,json,glob,math,numpy as np
from pathlib import Path
S=Path(__file__).parent;RES=Path(r'D:\自主研究\independent_reserch\basketball_tracking_lastterm\results\realtime_shot')
RUNS=[('R01','roi30/realtime_20261208T101516724907Z'),('R02','roi30/realtime_20261208T101858781776Z'),('R03','roi30/realtime_20261208T102050490351Z'),
('R04','roi30/realtime_20261208T102810736759Z'),('R05','g/realtime_20261208T103347056765Z'),('R06','template/realtime_20261208T104458394917Z'),
('R07','b/realtime_20261208T105257333838Z'),('R08','b/realtime_20261208T110151799802Z'),('R09','full30/realtime_20261208T111722164218Z'),('R10','template_roi30/realtime_20261208T112810968041Z')]
def segs(act,gap,minlen):
    out=[];s=None;last=-999
    for i,a in enumerate(act):
        if a:
            if s is None or i-last>gap:
                if s is not None:out.append((s,last))
                s=i
            last=i
    if s is not None:out.append((s,last))
    return [x for x in out if x[1]-x[0]+1>=minlen]
(S/'strips').mkdir(exist_ok=True);cands=[]
for rid,rel in RUNS:
    run=RES/rel;z=np.load(S/f'bm_{run.name}.npz');rim=json.load(open(run/'run_config.json',encoding='utf-8'))['rim']
    x1,y1,x2,y2=rim;cx=(x1+x2)/2;X1,X2,Y1,Y2=int(cx-150),int(cx+150),int(y1-190),int(y2+110)
    cap=cv2.VideoCapture(str(run/'delayed.mp4'));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for k,(a,b) in enumerate(segs(z['ball']>8,20,3)):
        s0,e0=max(0,a-9),min(n-1,b+24);step=max(3,math.ceil((e0-s0+1)/24))
        cap.set(cv2.CAP_PROP_POS_FRAMES,s0);tiles=[];i=s0
        while i<=e0:
            ok,f=cap.read()
            if not ok:break
            if (i-s0)%step==0:
                c=cv2.resize(f[Y1:Y2,X1:X2],(220,220));cv2.rectangle(c,(0,0),(52,15),(0,0,0),-1);cv2.putText(c,str(i),(2,12),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1);tiles.append(c)
            i+=1
        cols=8
        while len(tiles)%cols:tiles.append(np.zeros_like(tiles[0]))
        name=f'{rid}_{k:02d}';cv2.imwrite(str(S/'strips'/f'{name}.jpg'),np.vstack([np.hstack(tiles[j:j+cols]) for j in range(0,len(tiles),cols)]),[cv2.IMWRITE_JPEG_QUALITY,82])
        cands.append(dict(id=name,run=rel,seg=[int(a),int(b)],step=step))
json.dump(cands,open(S/'candidates.json','w'),indent=0);print(len(cands))
