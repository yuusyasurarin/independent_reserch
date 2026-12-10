"""Ball-coloured moving pixels above the rim (overlay colours masked); also big-motion (occlusion) signal.
ballmotion.py run_dir out.npz"""
import cv2,sys,json,numpy as np
from pathlib import Path
run=Path(sys.argv[1]);rim=json.load(open(run/'run_config.json',encoding='utf-8'))['rim']
x1,y1,x2,y2=rim;cx=(x1+x2)/2
X1,X2,Y1,Y2=int(cx-150),int(cx+150),int(y1-190),int(y2+20)
OV=np.array([(255,0,255),(0,150,255),(0,220,0),(255,200,0)],np.int16)
cap=cv2.VideoCapture(str(run/'delayed.mp4'));prev=[];ball=[];allm=[]
while True:
    ok,f=cap.read()
    if not ok:break
    c=f[Y1:Y2,X1:X2];ci=c.astype(np.int16)
    mask=np.zeros(c.shape[:2],bool)
    for o in OV:mask|=np.abs(ci-o).sum(2)<90
    mask=cv2.dilate(mask.astype(np.uint8),np.ones((5,5),np.uint8))>0
    hsv=cv2.cvtColor(c,cv2.COLOR_BGR2HSV);h,s,v=hsv[...,0],hsv[...,1],hsv[...,2]
    ballc=(h>=3)&(h<=22)&(s>=90)&(v>=50)&(v<=230)&~mask
    g=cv2.cvtColor(c,cv2.COLOR_BGR2GRAY);prev.append((g,mask))
    if len(prev)>3:prev.pop(0)
    if len(prev)<3:ball.append(0);allm.append(0);continue
    g0,m0=prev[0];d=(cv2.absdiff(g,g0)>28)&~(mask|m0)
    ball.append(int((d&ballc).sum()));allm.append(int(d.sum()))
np.savez(sys.argv[2],ball=np.array(ball),all=np.array(allm),box=np.array([X1,Y1,X2,Y2]))
b=np.array(ball);print(run.name,len(b),np.percentile(b,[50,90,99]).round(1),b.max())
