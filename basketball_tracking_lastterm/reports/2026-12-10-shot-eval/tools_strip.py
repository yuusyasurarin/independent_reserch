"""Tile rim-area crops of delayed.mp4 frames: strip.py video rim(x1,y1,x2,y2) start end step out.jpg [cols]"""
import cv2,sys,numpy as np
video,rim,start,end,step,out=sys.argv[1],[float(v) for v in sys.argv[2].split(',')],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),sys.argv[6]
cols=int(sys.argv[7]) if len(sys.argv)>7 else 8
x1,y1,x2,y2=rim;cx=(x1+x2)/2
X1,X2,Y1,Y2=int(cx-150),int(cx+150),int(y1-190),int(y2+110)
cap=cv2.VideoCapture(video);cap.set(cv2.CAP_PROP_POS_FRAMES,start);tiles=[];i=start
while i<=end:
    ok,f=cap.read()
    if not ok:break
    if (i-start)%step==0:
        c=cv2.resize(f[max(0,Y1):Y2,max(0,X1):X2],None,fx=1.0,fy=1.0)
        cv2.rectangle(c,(0,0),(70,18),(0,0,0),-1);cv2.putText(c,str(i),(3,14),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
        tiles.append(c)
    i+=1
while len(tiles)%cols:tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out,np.vstack([np.hstack(tiles[k:k+cols]) for k in range(0,len(tiles),cols)]),[cv2.IMWRITE_JPEG_QUALITY,85])
