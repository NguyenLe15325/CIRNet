"""Shared helpers: camera opening and a simple stereo grabber."""
import platform
import cv2


def backend():
    s = platform.system()
    if s == "Windows":
        return cv2.CAP_MSMF
    if s == "Linux":
        return cv2.CAP_V4L2
    if s == "Darwin":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_ANY


def open_cam(index, width, height, fps=30):
    cap = cv2.VideoCapture(index, backend())
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {index}. Run list_cameras.py to find indices.")
    # MJPG uses far less USB bandwidth than raw YUY2, essential with 2 cams on one bus
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class StereoCam:
    def __init__(self, left_idx, right_idx, width, height, swap=False):
        if swap:
            left_idx, right_idx = right_idx, left_idx
        self.capL = open_cam(left_idx, width, height)
        self.capR = open_cam(right_idx, width, height)
        self.width = int(self.capL.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.capL.get(cv2.CAP_PROP_FRAME_HEIGHT))
        wr = int(self.capR.get(cv2.CAP_PROP_FRAME_WIDTH))
        hr = int(self.capR.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (self.width, self.height) != (width, height) or (wr, hr) != (self.width, self.height):
            print(f"[warn] requested {width}x{height}, got L={self.width}x{self.height} R={wr}x{hr}. "
                  f"Both cameras must use the SAME size for calibration and running.")

    def read(self):
        # grab() both first, then retrieve(): minimizes time offset between the two frames
        okL = self.capL.grab()
        okR = self.capR.grab()
        if not (okL and okR):
            return None
        okL, l = self.capL.retrieve()
        okR, r = self.capR.retrieve()
        if not (okL and okR):
            return None
        return l, r

    def release(self):
        self.capL.release()
        self.capR.release()
