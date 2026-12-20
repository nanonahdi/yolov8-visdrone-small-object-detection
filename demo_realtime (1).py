"""Real-time detection demo with the fine-tuned YOLOv8 model (webcam / camera / video stream).

Examples
  python demo_realtime.py --weights best.pt --source 0 --save demo.mp4          # laptop webcam, record 20 s
  python demo_realtime.py --weights best.pt --source drone_video.mp4 --save demo.mp4
Press 'q' to stop. Boxes, class labels, confidence scores and the measured FPS are drawn on every frame.
Tip: the model was trained on aerial (drone) views, so point the webcam at a drone/street-from-above video
playing on another screen, or at toy vehicles / people seen from above, to get relevant detections.
"""
import argparse, time
import cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument('--weights', default='best.pt'); ap.add_argument('--source', default='0')
ap.add_argument('--conf', type=float, default=0.25); ap.add_argument('--imgsz', type=int, default=640)
ap.add_argument('--seconds', type=float, default=20); ap.add_argument('--save', default='demo.mp4')
ap.add_argument('--device', default=None, help="e.g. 0 for GPU, 'cpu'")
a = ap.parse_args()

model = YOLO(a.weights)
cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
assert cap.isOpened(), 'cannot open source'
W, H = int(cap.get(3)), int(cap.get(4))
frames, ema, t_start = [], None, time.time()
while cap.isOpened() and time.time() - t_start < a.seconds:
    ok, frame = cap.read()
    if not ok: break
    t0 = time.time()
    r = model.predict(frame, imgsz=a.imgsz, conf=a.conf, device=a.device, verbose=False)[0]
    ann = r.plot()                                   # boxes + class labels + confidence scores
    dt = time.time() - t0; ema = 1 / dt if ema is None else 0.9 * ema + 0.1 / dt
    cv2.putText(ann, f'FPS: {ema:.1f}  objects: {len(r.boxes)}', (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    cv2.imshow('YOLOv8 fine-tuned - real-time demo (q to quit)', ann)
    frames.append((time.time() - t_start, ann))
    if cv2.waitKey(1) & 0xFF == ord('q'): break
cap.release(); cv2.destroyAllWindows()
if frames and a.save:
    fps = max(1.0, len(frames) / (frames[-1][0] + 1e-6))      # real achieved frame rate -> video plays in real time
    vw = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
    for _, fr in frames: vw.write(fr)
    vw.release(); print(f'saved {a.save}: {len(frames)} frames @ {fps:.1f} fps ({frames[-1][0]:.1f} s)')
