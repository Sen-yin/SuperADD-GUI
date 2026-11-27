"""Draw bounding boxes and contours around detected anomalies."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from torchvision import transforms

from industrial.model import SuperADD

USER_ROOT = Path(r'C:\Users\Admin\Desktop\test')
OUT = Path('.downloads/anomalies_marked.png')

# load model
model = SuperADD.from_disk(Path('.downloads/user_model_full'))

abn_files = sorted((USER_ROOT / '异常').glob('*.jpg'))
print(f'marking {len(abn_files)} anomalies...')

# detect anomalies and draw
results = []
for f in abn_files:
    img = Image.open(f).convert('RGB')
    img_arr = np.array(img)
    
    # get anomaly map
    img_tensor = transforms.ToTensor()(img)
    amap, regions = model.predict(img_tensor)
    score = float(amap.max())
    
    # resize raw anomaly map (same scale as model threshold, no normalization)
    H_img, W_img = img_arr.shape[:2]
    amap_resized = cv2.resize(amap.astype(np.float32), (W_img, H_img), interpolation=cv2.INTER_LINEAR)
    
    # threshold 0.8 on raw anomaly score
    threshold = 0.8
    anomaly_mask = (amap_resized > threshold).astype(np.uint8)
    
    # find contours
    contours, _ = cv2.findContours(anomaly_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # draw on image
    marked = img_arr.copy()
    
    # draw filled anomaly regions in semi-transparent red
    overlay = marked.copy()
    overlay[anomaly_mask > 0] = [255, 100, 100]  # light red
    marked = cv2.addWeighted(marked, 0.7, overlay, 0.3, 0)
    
    # draw contours
    cv2.drawContours(marked, contours, -1, (0, 255, 0), 3)  # green contours
    
    # draw bounding boxes
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w * h > 100:  # only significant regions
            cv2.rectangle(marked, (x, y), (x + w, y + h), (255, 0, 0), 2)  # blue box
    
    # add score text
    cv2.putText(marked, f'Score: {score:.4f}', (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(marked, f'File: {f.name}', (20, 80), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    
    results.append((f.name, Image.fromarray(marked)))

# create contact sheet (1 column)
W, H = 620, 349
sheet = Image.new('RGB', (W, (H + 30) * len(results)), (18, 18, 22))
d = ImageDraw.Draw(sheet)

for i, (name, img_marked) in enumerate(results):
    y0 = i * (H + 30)
    img_resized = img_marked.resize((W, H), Image.LANCZOS)
    sheet.paste(img_resized, (0, y0))
    d.text((4, y0 + H + 4), name, fill=(215, 215, 225))

sheet.save(OUT)
print(f'saved {OUT} ({sheet.size})')
print('\n标注说明:')
print('  🔴 浅红色区域: 异常分布')
print('  🟩 绿色轮廓: 异常边界')
print('  🟦 蓝色方框: 异常边界框')
