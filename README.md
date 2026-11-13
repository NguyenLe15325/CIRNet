# CIRNet (RA-L 2026)

**CIRNet: Compact Iterative Refinement Network for Real-time Stereo Matching** [![IEEE Xplore](https://img.shields.io/badge/IEEE-Paper-00629B?logo=ieee&logoColor=white)](https://ieeexplore.ieee.org/abstract/document/11560925)

Haopeng Wang, Zhanhong Chen, Yu Zhang, Yanbiao Sun, and Jigui Zhu


## Installation

Create and activate a conda environment:

   ```bash
   conda create -n cirnet python=3.12 -y
   conda activate cirnet
   ```

Install PyTorch 2.8.0 and torchvision 0.23.0 with CUDA 12.8:

   ```bash
   pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
   ```

Install the remaining dependencies:

   ```bash
   pip install -r requirements.txt
   ```



## Checkpoints

Download the checkpoints from [Hugging Face](https://huggingface.co/haopengwang073/CIRNet)
and place them in `weights/`:

| Model | Link |
| --- | --- | 
| SceneFlow generalization | [general_sceneflow.pth](https://huggingface.co/haopengwang073/CIRNet/resolve/main/general_sceneflow.pth?download=true) |
| Million-scaling generalization | [general_million_scaling.pth](https://huggingface.co/haopengwang073/CIRNet/resolve/main/general_million_scaling.pth?download=true) | 



## Evaluation

Supply the root of the selected dataset. Expected layouts:

```text
ETH3D/
  two_view_training/<scene>/{im0.png,im1.png}
  two_view_training_gt/<scene>/{disp0GT.pfm,mask0nocc.png}
Middlebury/
  MiddEval3/trainingQ/<scene>/{im0.png,im1.png,disp0GT.pfm,mask0nocc.png}
KITTI_2012/
  training/{colored_0,colored_1,disp_occ}/*_10.png
KITTI_2015/
  training/{image_2,image_3,disp_occ_0}/*_10.png
```

Evaluation use stereo_evaluate.py

```bash
python stereo_evaluate.py --dataset eth3d --root /path/to/ETH3D \
  --checkpoint weights/general_million_scaling.pth --device cuda \
  --output outputs/eth3d.json

python stereo_evaluate.py --dataset middlebury --root /path/to/Middlebury --resolution Q \
  --checkpoint weights/general_million_scaling.pth --device cuda \
  --output outputs/middlebury_q.json

python stereo_evaluate.py --dataset kitti2012 --root /path/to/KITTI_2012 \
  --checkpoint weights/general_million_scaling.pth --device cuda \
  --output outputs/kitti2012.json

python stereo_evaluate.py --dataset kitti2015 --root /path/to/KITTI_2015 \
  --checkpoint weights/general_million_scaling.pth --device cuda \
  --output outputs/kitti2015.json
```

## Inference

For two USB cameras, first calibrate the camera pair at the same resolution used
for inference:

```bash
python list_cameras.py
python capture_pairs.py --left 2 --right 1 --width 640 --height 480
python calibrate.py --dir data/calib --square 25 --out calib.npz
```

Then run live inference. Click a point in the left-camera image to measure its
distance, press `SPACE` to save the current pair and disparity, and press `q`
or `ESC` to quit:

```bash
python stereo_infer_usb.py \
  --checkpoint weights/general_sceneflow.pth \
  --left 2 --right 1 --width 640 --height 480 \
  --calibration calib.npz --device cuda --output outputs/usb
```

For meaningful stereo disparity, use the calibration file; without it the
script still runs but feeds unrectified frames to the model. Saved frames are
written only when `SPACE` is pressed.
```bash
python stereo_infer.py \
  --checkpoint weights/general_million_scaling.pth \
  --left /path/to/im0.png --right /path/to/im1.png \
  --output outputs/example --device cuda --iterations 4
```

The output directory contains:

- `disparity.npy`: float32 `[H, W]` disparity in original-image pixels.
- `disparity.pfm`: the same disparity, stored as a single-channel floating-point PFM.
- `disparity.png`: per-image min/max normalized grayscale preview, not metric disparity.



