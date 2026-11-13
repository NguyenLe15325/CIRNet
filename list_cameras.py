"""Probe camera indices and show a preview of each so you know which is left/right."""
import os
os.environ.setdefault('OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS','0')
import cv2
from common import backend

found = []
for i in range(8):
    cap = cv2.VideoCapture(i, backend())
    if cap.isOpened():
        ok, frame = cap.read()
        if ok:
            found.append(i)
            print(f"index {i}: OK {frame.shape[1]}x{frame.shape[0]}")
            cv2.imshow(f"camera {i}  (press any key for next)", frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    cap.release()
print("Working indices:", found)
print("Hold your hand in front of the physical LEFT camera to see which index it is.")
