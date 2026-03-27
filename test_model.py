from ultralytics import YOLO
import glob

model = YOLO('runs/detect/train2/weights/best.pt')
imgs = glob.glob('data/train/images/*')
print('images', len(imgs))
if imgs:
    res = model(imgs[0])[0]
    print('boxes', len(res.boxes))
    for box in res.boxes:
        print(box.cls, float(box.conf))
