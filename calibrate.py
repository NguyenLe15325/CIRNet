"""Step 2: stereo calibration + rectification maps -> calib.npz"""
import argparse, glob, os
import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--dir", default="data/calib")
p.add_argument("--cols", type=int, default=8)
p.add_argument("--rows", type=int, default=5)
p.add_argument("--square", type=float, required=True, help="square size in MILLIMETERS (measure your print!)")
p.add_argument("--out", default="calib.npz")
p.add_argument("--blur-ratio", type=float, default=0.35,
               help="reject pairs whose sharpness is below this fraction of the median (0 disables)")
p.add_argument("--max-outlier-passes", type=int, default=3)
args = p.parse_args()

pattern = (args.cols, args.rows)
objp = np.zeros((args.cols * args.rows, 3), np.float32)
objp[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square

lfiles = sorted(glob.glob(os.path.join(args.dir, "left_*.png")))
rfiles = sorted(glob.glob(os.path.join(args.dir, "right_*.png")))
assert lfiles and len(lfiles) == len(rfiles), "No images, or left/right counts differ"

crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
obj_pts, ptsL, ptsR, used, sharpness = [], [], [], [], []
size = None
for lf, rf in zip(lfiles, rfiles):
    l, r = cv2.imread(lf), cv2.imread(rf)
    if l is None or r is None:
        print(f"skip {os.path.basename(lf)} (image could not be read)")
        continue
    gl, gr = cv2.cvtColor(l, cv2.COLOR_BGR2GRAY), cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)
    if gl.shape != gr.shape:
        print(f"skip {os.path.basename(lf)} (left/right image sizes differ)")
        continue
    size = gl.shape[::-1]
    okl, cl = cv2.findChessboardCorners(gl, pattern)
    okr, cr = cv2.findChessboardCorners(gr, pattern)
    if not (okl and okr):
        print(f"skip {os.path.basename(lf)} (board not found in both)")
        continue
    cl = cv2.cornerSubPix(gl, cl, (11, 11), (-1, -1), crit)
    cr = cv2.cornerSubPix(gr, cr, (11, 11), (-1, -1), crit)
    obj_pts.append(objp); ptsL.append(cl); ptsR.append(cr); used.append(lf)
    sharpness.append(min(cv2.Laplacian(gl, cv2.CV_64F).var(),
                         cv2.Laplacian(gr, cv2.CV_64F).var()))

assert obj_pts, "No usable image pairs found"
median_sharpness = float(np.median(sharpness))
if args.blur_ratio > 0:
    keep = [s >= median_sharpness * args.blur_ratio for s in sharpness]
    rejected = [os.path.basename(f) for f, ok in zip(used, keep) if not ok]
    if rejected:
        print(f"rejecting {len(rejected)} blurry pair(s): {', '.join(rejected)}")
    obj_pts = [p for p, ok in zip(obj_pts, keep) if ok]
    ptsL = [p for p, ok in zip(ptsL, keep) if ok]
    ptsR = [p for p, ok in zip(ptsR, keep) if ok]
    used = [f for f, ok in zip(used, keep) if ok]
    sharpness = [s for s, ok in zip(sharpness, keep) if ok]

print(f"Using {len(obj_pts)} pairs, image size {size}, "
      f"sharpness median={median_sharpness:.1f}")
assert len(obj_pts) >= 10, "Need at least ~10 good pairs (20-30 recommended)"

def robust_mono_calibration():
    for pass_no in range(args.max_outlier_passes + 1):
        rmsL, K1, D1, rvL, tvL = cv2.calibrateCamera(obj_pts, ptsL, size, None, None)
        rmsR, K2, D2, rvR, tvR = cv2.calibrateCamera(obj_pts, ptsR, size, None, None)
        errors = []
        for i, (op, lp, rp) in enumerate(zip(obj_pts, ptsL, ptsR)):
            projL, _ = cv2.projectPoints(op, rvL[i], tvL[i], K1, D1)
            projR, _ = cv2.projectPoints(op, rvR[i], tvR[i], K2, D2)
            errors.append(float(max(
                np.sqrt(np.mean(np.sum((lp.reshape(-1, 2) - projL.reshape(-1, 2)) ** 2, axis=1))),
                np.sqrt(np.mean(np.sum((rp.reshape(-1, 2) - projR.reshape(-1, 2)) ** 2, axis=1))))))
        median = float(np.median(errors))
        mad = float(np.median(np.abs(np.asarray(errors) - median)))
        threshold = max(0.8, median + 3.0 * max(mad, 0.05))
        bad = [i for i, error in enumerate(errors) if error > threshold]
        if not bad or pass_no == args.max_outlier_passes or len(obj_pts) - len(bad) < 10:
            return rmsL, K1, D1, rmsR, K2, D2
        print(f"rejecting mono outlier(s): "
              f"{', '.join(os.path.basename(used[i]) for i in bad)} "
              f"(threshold {threshold:.2f}px)")
        for i in reversed(bad):
            del obj_pts[i], ptsL[i], ptsR[i], used[i], sharpness[i]
    raise RuntimeError("unreachable")

def robust_stereo_calibration():
    for pass_no in range(args.max_outlier_passes + 1):
        rmsL, K1, D1, rmsR, K2, D2 = robust_mono_calibration()
        rms, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
            obj_pts, ptsL, ptsR, K1, D1, K2, D2, size,
            criteria=crit, flags=cv2.CALIB_FIX_INTRINSIC)
        R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(
            K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
        errors = []
        for cl, cr in zip(ptsL, ptsR):
            ul = cv2.undistortPoints(cl, K1, D1, R=R1, P=P1).reshape(-1, 2)
            ur = cv2.undistortPoints(cr, K2, D2, R=R2, P=P2).reshape(-1, 2)
            errors.append(float(np.sqrt(np.mean((ul[:, 1] - ur[:, 1]) ** 2))))
        median = float(np.median(errors))
        mad = float(np.median(np.abs(np.asarray(errors) - median)))
        threshold = max(0.8, median + 3.0 * max(mad, 0.05))
        bad = [i for i, error in enumerate(errors) if error > threshold]
        if not bad or pass_no == args.max_outlier_passes or len(obj_pts) - len(bad) < 10:
            print(f"mono RMS  left={rmsL:.3f}px  right={rmsR:.3f}px  (want < ~0.5)")
            return rms, K1, D1, K2, D2, R, T, E, F
        print(f"rejecting stereo outlier(s): "
              f"{', '.join(os.path.basename(used[i]) for i in bad)} "
              f"(vertical threshold {threshold:.2f}px)")
        for i in reversed(bad):
            del obj_pts[i], ptsL[i], ptsR[i], used[i], sharpness[i]
    raise RuntimeError("unreachable")

# 2) stereo extrinsics with intrinsics fixed
rms, K1, D1, K2, D2, R, T, E, F = robust_stereo_calibration()
baseline_m = float(np.linalg.norm(T)) / 1000.0
print(f"stereo RMS = {rms:.3f}px (want < ~0.6)")
print(f"baseline   = {baseline_m * 100:.2f} cm  <- compare with a ruler! If wrong, --square is wrong.")

# 3) rectify
R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, D1, K2, D2, size, R, T,
                                            flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
m1L, m2L = cv2.initUndistortRectifyMap(K1, D1, R1, P1, size, cv2.CV_16SC2)
m1R, m2R = cv2.initUndistortRectifyMap(K2, D2, R2, P2, size, cv2.CV_16SC2)
f_px = float(P1[0, 0])
print(f"rectified focal length = {f_px:.1f}px")

# 4) rectification quality: after rectifying, matching corners must share the same y
ydiff = []
for cl, cr in zip(ptsL, ptsR):
    ul = cv2.undistortPoints(cl, K1, D1, R=R1, P=P1).reshape(-1, 2)
    ur = cv2.undistortPoints(cr, K2, D2, R=R2, P=P2).reshape(-1, 2)
    ydiff.append(np.abs(ul[:, 1] - ur[:, 1]))
ydiff = np.concatenate(ydiff)
print(f"rectified vertical error: mean={ydiff.mean():.3f}px max={ydiff.max():.3f}px (want mean < ~0.5)")
if rms > 0.6 or ydiff.mean() > 0.5:
    print("WARNING: calibration is still outside the target. Recapture with a rigid, sharp board "
          "and more varied poses; verify left/right camera pairing and synchronization.")

np.savez(args.out, map1L=m1L, map2L=m2L, map1R=m1R, map2R=m2R, f=f_px, baseline_m=baseline_m,
         width=size[0], height=size[1], rms=rms, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T,
         R1=R1, R2=R2, P1=P1, P2=P2, Q=Q)
print(f"saved {args.out}")

# 5) visual check image: horizontal lines should cross the same features in both halves
l, r = cv2.imread(used[0]), cv2.imread(used[0].replace("left_", "right_"))
rl = cv2.remap(l, m1L, m2L, cv2.INTER_LINEAR)
rr = cv2.remap(r, m1R, m2R, cv2.INTER_LINEAR)
vis = cv2.hconcat([rl, rr])
for y in range(0, vis.shape[0], 30):
    cv2.line(vis, (0, y), (vis.shape[1], y), (0, 255, 0), 1)
cv2.imwrite("rectify_check.png", vis)
print("wrote rectify_check.png (open it: features must lie on the same green line in both halves)")
