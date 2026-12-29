import numpy as np
import cv2
import os

os.makedirs("assets", exist_ok=True)
h, w = 400, 600
img = np.zeros((h, w, 3), dtype=np.uint8)

# gradient background
for y in range(h):
    for x in range(w):
        img[y, x] = (
            int(255 * x / w),          # B
            int(255 * y / h),          # G
            int(255 * (x + y) / (w + h))  # R
        )

# colored rectangles
cv2.rectangle(img, (50, 50), (200, 200), (0, 0, 255), -1)      # red
cv2.rectangle(img, (250, 100), (400, 250), (0, 255, 0), -1)    # green
cv2.rectangle(img, (420, 150), (560, 350), (255, 0, 0), -1)    # blue
cv2.circle(img, (300, 300), 60, (255, 255, 255), -1)

cv2.imwrite("assets/sample.png", img)
print("Wrote assets/sample.png")