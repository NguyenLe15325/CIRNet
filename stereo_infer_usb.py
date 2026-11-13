"""Run CIRNet inference continuously on two USB cameras.

The cameras should be calibrated with capture_pairs.py and calibrate.py first.
Press SPACE to save the current pair and disparity; press q or ESC to quit.
"""

import argparse
import os
from pathlib import Path
import time

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import numpy as np
import torch

from common import StereoCam
from utils.io import save_disparity
from utils.runtime import load_model, predict


def load_rectification(path, width, height):
    """Load and validate calibration maps for the active camera resolution."""
    with np.load(path) as calibration:
        required = (
            "map1L", "map2L", "map1R", "map2R", "width", "height", "f", "baseline_m"
        )
        missing = [key for key in required if key not in calibration]
        if missing:
            raise ValueError(f"calibration is missing keys: {', '.join(missing)}")
        calibrated_size = (int(calibration["width"]), int(calibration["height"]))
        if calibrated_size != (width, height):
            raise ValueError(
                f"calibration is {calibrated_size[0]}x{calibrated_size[1]}, "
                f"but cameras are {width}x{height}; use matching --width/--height"
            )
        maps = tuple(
            calibration[key] for key in ("map1L", "map2L", "map1R", "map2R")
        )
        return maps, float(calibration["f"]), float(calibration["baseline_m"])


def to_tensor(frame):
    """Convert an OpenCV BGR frame to the RGB CHW format expected by CIRNet."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float()


def disparity_preview(disparity):
    low, high = np.percentile(disparity, (2, 98))
    if high <= low:
        normalized = np.zeros(disparity.shape, dtype=np.uint8)
    else:
        normalized = np.clip((disparity - low) * 255.0 / (high - low), 0, 255).astype(
            np.uint8
        )
    return cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)


def distance_at_point(disparity, point, focal_length, baseline_m):
    """Return Z distance in meters from a rectified disparity pixel."""
    x, y = point
    value = float(disparity[y, x])
    if not np.isfinite(value) or value <= 0:
        return None
    distance = focal_length * baseline_m / value
    return distance if np.isfinite(distance) and distance > 0 else None


def save_current_frame(output, left, right, disparity):
    frame_dir = Path(output) / time.strftime("%Y%m%d_%H%M%S")
    suffix = 1
    while frame_dir.exists():
        frame_dir = Path(output) / f"{time.strftime('%Y%m%d_%H%M%S')}_{suffix}"
        suffix += 1
    frame_dir.mkdir(parents=True)
    if not cv2.imwrite(str(frame_dir / "left.png"), left):
        raise OSError(f"could not write {frame_dir / 'left.png'}")
    if not cv2.imwrite(str(frame_dir / "right.png"), right):
        raise OSError(f"could not write {frame_dir / 'right.png'}")
    save_disparity(frame_dir, disparity)
    return frame_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--left", type=int, default=2, help="left camera index")
    parser.add_argument("--right", type=int, default=1, help="right camera index")
    parser.add_argument("--swap", action="store_true")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--calibration", help="calib.npz from calibrate.py")
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/usb"),
        help="directory for frames saved with SPACE",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()

    model = load_model(args.checkpoint, args.device, args.iterations)
    cameras = StereoCam(args.left, args.right, args.width, args.height, args.swap)
    maps = None
    focal_length = baseline_m = None
    if args.calibration is not None:
        maps, focal_length, baseline_m = load_rectification(
            args.calibration, cameras.width, cameras.height
        )
    else:
        print("[warn] no calibration supplied; inference will use unrectified frames")

    selected_point = [None]

    def on_left_click(event, x, y, _flags, _userdata):
        if event == cv2.EVENT_LBUTTONDOWN and 0 <= x < cameras.width and 0 <= y < cameras.height:
            selected_point[0] = (x, y)

    if not args.no_display:
        cv2.namedWindow("CIRNet USB stereo")
        cv2.setMouseCallback("CIRNet USB stereo", on_left_click)

    last_time = time.perf_counter()
    try:
        while True:
            frames = cameras.read()
            if frames is None:
                print("[warn] failed to read a synchronized camera pair", flush=True)
                continue
            left, right = frames
            if maps is not None:
                map1_l, map2_l, map1_r, map2_r = maps
                left = cv2.remap(left, map1_l, map2_l, cv2.INTER_LINEAR)
                right = cv2.remap(right, map1_r, map2_r, cv2.INTER_LINEAR)

            disparity = predict(model, to_tensor(left), to_tensor(right)).numpy()
            now = time.perf_counter()
            fps = 1.0 / max(now - last_time, 1e-9)
            last_time = now

            if not args.no_display:
                preview = cv2.hconcat([left, right])
                point = selected_point[0]
                if point is not None:
                    cv2.circle(preview, point, 5, (0, 0, 255), 2)
                    if focal_length is None or baseline_m is None:
                        measurement = "distance unavailable: calibration required"
                    else:
                        distance = distance_at_point(
                            disparity, point, focal_length, baseline_m
                        )
                        measurement = (
                            f"distance: {distance:.2f} m"
                            if distance is not None
                            else "distance unavailable: invalid disparity"
                        )
                    cv2.putText(
                        preview,
                        measurement,
                        (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 0, 255),
                        2,
                    )
                cv2.putText(
                    preview,
                    f"{fps:.1f} FPS  click measure  SPACE save  q/ESC quit",
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("CIRNet USB stereo", preview)
                cv2.imshow("CIRNet disparity", disparity_preview(disparity))
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord(" "):
                    saved = save_current_frame(args.output, left, right, disparity)
                    print(f"saved {saved}", flush=True)
            else:
                print(f"{fps:.1f} FPS", flush=True)
    finally:
        cameras.release()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
