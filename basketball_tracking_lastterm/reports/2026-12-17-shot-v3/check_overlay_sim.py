"""学習で使う「描き込みを描いて消した画像」（12/14）と、テストの 12/08 の「描き込みを消した画像」を並べて見比べる（確認用）。"""
import sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from netlib import HERE, LT, Video, crop, draw_overlay, frames_of, remove_overlay, rim_of, run1214
rows = []
for slot, f in (("A04_roi30_173750", 7019), ("A02_g_172139", 304), ("A08_g_la_180032", 5576)):
    run = run1214(slot); fr = frames_of(run); rim = rim_of(run); img = Video(run/"raw.mp4").read(f)
    drawn = draw_overlay(img.copy(), fr, f, rim)
    rows.append(np.hstack([crop(img, rim), crop(drawn, rim), crop(remove_overlay(drawn, fr, f, rim), rim)])[:, :, ::-1])
run = next((LT/"results/realtime_shot/g").glob("realtime_*")); fr = frames_of(run); rim = rim_of(run); v = Video(run/"delayed.mp4")
for f in (2000, 4000, 6000):
    img = v.read(f); rows.append(np.hstack([np.full((224, 192, 3), 60, np.uint8), crop(img, rim)[:, :, ::-1], crop(remove_overlay(img, fr, f, rim), rim)[:, :, ::-1]]))
cv2.imencode(".png", np.vstack(rows))[1].tofile(str(HERE/"check_overlay_sim.png"))
