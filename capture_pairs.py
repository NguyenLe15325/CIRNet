"""Step 1: capture checkerboard image pairs for stereo calibration.

SPACE = save pair (only when the board is found in BOTH cameras)
a     = toggle auto-capture (one pair every ~1.5 s while board visible)
q/ESC = quit
"""
import os
os.environ.setdefault('OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS','0')
import argparse, glob, time
import cv2
from common import StereoCam

p = argparse.ArgumentParser()
p.add_argument("--left", type=int, default=2)
p.add_argument("--right", type=int, default=1)
p.add_argument("--swap", action="store_true", help="swap left/right if they are reversed")
p.add_argument("--width", type=int, default=640)
p.add_argument("--height", type=int, default=480)
p.add_argument("--cols", type=int, default=8, help="INNER corners across (squares-1)")
p.add_argument("--rows", type=int, default=5, help="INNER corners down (squares-1)")
p.add_argument("--out", default="data/calib")
p.add_argument("--target", type=int, default=30)
p.add_argument("--min-sharpness", type=float, default=80.0,
               help="minimum Laplacian variance for both frames (0 disables)")
args = p.parse_args()

os.makedirs(args.out, exist_ok=True)
n = len(glob.glob(os.path.join(args.out, "left_*.png")))
pattern = (args.cols, args.rows)
flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE


def find(gray):
    ok, c = cv2.findChessboardCorners(gray, pattern, flags | cv2.CALIB_CB_FAST_CHECK)
    if not ok:
        return False, None
    ok, c = cv2.findChessboardCorners(gray, pattern, flags)
    return ok, c


cam = StereoCam(args.left, args.right, args.width, args.height, args.swap)
auto, last = False, 0.0
print("Move the board: vary distance, tilt, and cover all image corners. Aim for 25-40 pairs.")
while True:
    fr = cam.read()
    if fr is None:
        continue
    l, r = fr
    gl, gr = cv2.cvtColor(l, cv2.COLOR_BGR2GRAY), cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)
    okl, cl = find(gl)
    okr, cr = find(gr)
    both = okl and okr
    sharp_l = cv2.Laplacian(gl, cv2.CV_64F).var()
    sharp_r = cv2.Laplacian(gr, cv2.CV_64F).var()
    sharp_enough = args.min_sharpness <= 0 or min(sharp_l, sharp_r) >= args.min_sharpness

    vl, vr = l.copy(), r.copy()
    if okl: cv2.drawChessboardCorners(vl, pattern, cl, okl)
    if okr: cv2.drawChessboardCorners(vr, pattern, cr, okr)

    save = False
    if auto and both and sharp_enough and time.time() - last > 1.5:
        save = True
    key = cv2.waitKey(1) & 0xFF
    if key in (27, ord("q")):
        break
    if key == ord("a"):
        auto = not auto
    if key == 32 and both and sharp_enough:
        save = True

    if save:
        cv2.imwrite(os.path.join(args.out, f"left_{n:03d}.png"), l)
        cv2.imwrite(os.path.join(args.out, f"right_{n:03d}.png"), r)
        n += 1
        last = time.time()
        print(f"saved pair {n}")

    view = cv2.hconcat([vl, vr])
    color = (0, 255, 0) if both and sharp_enough else (0, 0, 255)
    cv2.putText(view, f"pairs: {n}/{args.target} L:{okl} R:{okr} sharp:{sharp_l:.0f}/{sharp_r:.0f} auto:{auto}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.imshow("capture (SPACE save, a auto, q quit)", view)

cam.release()
cv2.destroyAllWindows()
print(f"{n} pairs in {args.out}. Next: python calibrate.py --cols {args.cols} --rows {args.rows} --square <mm>")
