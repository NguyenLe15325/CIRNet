"""Inspect CompactCorrelationEncoding using a real stereo image pair.

Example:
    python demo.py --checkpoint weights/general_sceneflow.pth \
        --left path/to/left.png --right path/to/right.png --device cuda
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from core.cce import CompactCorrelationEncoding, correlation_volume
from core.layers import disparity_regression
from utils.runtime import InputPadder, load_model


def load_image(path):
    """Load an RGB image as a floating-point CHW tensor in [0, 255]."""
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        return torch.from_numpy(np.array(rgb, dtype="float32").transpose(2, 0, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--radius", type=int, default=4)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/cce_evidence.pt"),
        help="where to save the evidence tensor",
    )
    args = parser.parse_args()

    left = load_image(args.left)
    right = load_image(args.right)
    if left.shape != right.shape:
        raise ValueError(
            f"left and right must have the same shape, got "
            f"{tuple(left.shape)} and {tuple(right.shape)}"
        )

    model = load_model(args.checkpoint, args.device, iterations=4)
    device = next(model.parameters()).device
    left = left.unsqueeze(0).to(device)
    right = right.unsqueeze(0).to(device)

    # This is the same padding and normalization used by CIRNet.forward().
    padder = InputPadder(left.shape)
    left, right = padder.pad(left, right)
    left = ((left - model.mean) / model.std).contiguous()
    right = ((right - model.mean) / model.std).contiguous()

    with torch.inference_mode():
        images = torch.cat([left, right], dim=0)
        features = model.backbone(images)
        features_left = [torch.chunk(feature, 2, dim=0)[0] for feature in features]
        features_right = [torch.chunk(feature, 2, dim=0)[1] for feature in features]

        stem2 = model.stem_2(images)
        stem4 = model.stem_4(stem2)
        stem8 = model.stem_8(stem4)
        stem_4x, stem_4y = torch.chunk(stem4, 2, dim=0)
        stem_8x, stem_8y = torch.chunk(stem8, 2, dim=0)

        features_left[0] = torch.cat((features_left[0], stem_4x), dim=1)
        features_right[0] = torch.cat((features_right[0], stem_4y), dim=1)
        feat_left_4x = model.desc(model.conv4x(features_left[0]))
        feat_right_4x = model.desc(model.conv4x(features_right[0]))

        feat_left_8x = torch.cat((features_left[1], stem_8x), dim=1)
        feat_right_8x = torch.cat((features_right[1], stem_8y), dim=1)
        match_left_8x = model.desc(model.conv8x(feat_left_8x))
        match_right_8x = model.desc(model.conv8x(feat_right_8x))

        correlation = correlation_volume(
            match_left_8x, match_right_8x, model.max_disp // 8
        )
        geometry = model.geometry_aggregation(correlation, features_left)[0]
        init_disp = disparity_regression(
            torch.softmax(geometry, dim=1), model.max_disp // 8
        )
        disparity = torch.nn.functional.interpolate(
            init_disp * 2.0,
            size=feat_left_4x.shape[-2:],
            mode="nearest",
        )

        # geometry is [B, D, H/8, W/8]; CCE expects [B, C, D, H/8, W/8].
        lookup = CompactCorrelationEncoding(
            feat_left_4x,
            feat_right_4x,
            geometry.unsqueeze(1),
            radius=args.radius,
        )
        evidence = lookup(disparity)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(evidence.cpu(), args.output)

    print(f"left image:       {tuple(left.shape)}")
    print(f"left 4x features: {tuple(feat_left_4x.shape)}")
    print(f"geometry:         {tuple(geometry.shape)}")
    print(f"disparity:        {tuple(disparity.shape)}")
    print(f"evidence:         {tuple(evidence.shape)}")
    print(f"saved:            {args.output}")


if __name__ == "__main__":
    main()
