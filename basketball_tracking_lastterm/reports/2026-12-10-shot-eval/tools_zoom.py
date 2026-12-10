"""zoom.py video rim start end out.jpg : every frame, tight crop around rim, 2.5x"""
import cv2,sys,numpy as np
video,rim,s,e,out=sys.argv[1],[float(v) for v in sys.argv[2].split(',')],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
x1,y1,x2,y2=rim;cx,cy=(x1+x2)/2,(y1+y2)/2
X1,Y1=int(cx-75),int(cy-70);cap=cv2.VideoCapture(video);cap.set(cv2.CAP_PROP_POS_FRAMES,s);tiles=[]
for i in range(s,e+1):
    ok,f=cap.read()
    if not ok:break
    c=cv2.resize(f[Y1:Y1+130,X1:X1+150],None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(c,(0,0),(48,15),(0,0,0),-1);cv2.putText(c,str(i),(2,12),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1);tiles.append(c)
cols=6
while len(tiles)%cols:tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out,np.vstack([np.hstack(tiles[k:k+cols]) for k in range(0,len(tiles),cols)]),[cv2.IMWRITE_JPEG_QUALITY,85])
