# Advanced Lane Detection

A real-time lane detection pipeline built with Python and OpenCV. The project detects lane lines in dashcam footage, measures road curvature and vehicle offset, and overlays a live heads-up display on the output video.

This started as a study of the [Dt-Pham/Advanced-Lane-Lines](https://github.com/Dt-Pham/Advanced-Lane-Lines) project. The pipeline logic is rebuilt from scratch in a modular structure, with additional features layered on top.

---

## Demo

**Udacity challenge video**

![Lane detection on challenge video](data/test_images/test1.jpg)

---

## What it does

- Detects left and right lane lines using a sliding window search and polynomial fitting
- Measures lane curvature radius (in metres) and vehicle lateral offset from lane centre
- Classifies driving direction: straight, left curve, or right curve
- Warns when the vehicle drifts toward a lane edge
- Displays a live HUD: curvature, offset, direction arrow, FPS
- Handles any input video resolution (720p, 1080p, 4K)
- Falls back to an adaptive thresholding mode for cameras other than the Udacity dashcam

---

## How the pipeline works

Each frame goes through these stages in order:

```
Raw frame
    │
    ▼
1. Undistort          Remove lens distortion using a pre-calibrated camera matrix
    │
    ▼
2. Bird's-Eye Warp    Perspective transform — converts front view to top-down view
    │
    ▼
3. Threshold          Extract lane pixels using colour channel analysis (HLS + HSV)
    │
    ▼
4. Lane Detection     Sliding window search → fit a 2nd-degree polynomial to each lane
    │
    ▼
5. Measure            Compute curvature radius and vehicle offset in metres
    │
    ▼
6. Overlay            Inverse warp the lane fill back onto the original frame, draw HUD
    │
    ▼
Output frame
```

### Camera calibration

Before processing any video, the camera must be calibrated using a set of chessboard images. OpenCV finds the inner corners of each chessboard, computes the camera matrix and distortion coefficients, and saves them to `data/calibration.npz`. This only runs once — subsequent runs load from the cache.

### Thresholding

The pipeline uses two threshold modes:

**Original mode** (for the Udacity dashcam): isolates white lanes using the HLS L-channel and yellow lanes using the HSV H+V channels. Hard spatial masks keep only the relevant image region for each lane colour.

**Adaptive mode** (automatic fallback for other cameras): uses CLAHE-normalised luminance for white lanes, the LAB B-channel for yellow lanes, and Sobel-X edge detection for faded markings. A proportional trapezoid ROI replaces the hard pixel masks. Adaptive mode activates automatically when the original mode finds too few pixels.

### Lane detection

The bottom half of the thresholded image is histogrammed to find the starting position of each lane. Nine sliding windows climb upward from these base positions, collecting lane pixels. The windows recentre on the pixel mass if enough pixels are found. A 2nd-degree polynomial is fitted to the collected pixels for each side. The fit is only updated if at least 1500 pixels were found — below this the previous fit is held.

### Measurements

Curvature radius is computed from the polynomial coefficients using the standard formula. Vehicle offset is the distance (in metres) between the image centre and the lane centre at the bottom of the frame. Direction (straight / left / right) is determined from the sign and magnitude of the leading polynomial coefficient.

---

## Project structure

```
ase_lane_detection/
├── main.py                    # Entry point — CLI
├── requirements.txt
│
├── configs/
│   └── config.py              # All parameters in one place
│
├── pipeline/
│   ├── types.py               # Shared data types (LaneFit)
│   ├── calibration.py         # Camera calibration — save/load .npz
│   ├── thresholding.py        # Dual-mode thresholder
│   ├── perspective.py         # Bird's-eye view warp (forward + inverse)
│   ├── lane_finder.py         # Sliding window + polynomial fit
│   ├── measurements.py        # Curvature, offset, direction
│   ├── overlay.py             # HUD rendering
│   └── lane_pipeline.py       # Orchestrator — wires all stages together
│
├── utils/
│   ├── sanity.py              # Frame validation + temporal smoothing
│   └── fps_counter.py         # Rolling FPS counter
│
├── models/
│   └── dl_fallback.py         # UFLD ONNX inference stub (optional)
│
├── data/
│   ├── camera_cal/            # 20 chessboard calibration images
│   └── test_images/           # Test frames
│
├── tests/
│   ├── smoke_test.py          # 29 standalone tests (no pytest needed)
│   └── test_pipeline.py       # pytest version
│
└── scripts/
    ├── setup_arch.sh          # Arch Linux setup + dataset download
    └── colab_train_ufld.py    # Google Colab UFLD training guide
```

---

## Setup

### Arch Linux (one command)

```bash
chmod +x scripts/setup_arch.sh
./scripts/setup_arch.sh
```

This installs system dependencies, creates a virtual environment, installs Python packages, and downloads the Udacity calibration images and challenge video.

### Manual setup (any distro)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the calibration images (20 chessboard photos from the Udacity dashcam):

```bash
mkdir -p data/camera_cal
for i in $(seq 1 20); do
  wget -q "https://raw.githubusercontent.com/udacity/CarND-Advanced-Lane-Lines/master/camera_cal/calibration${i}.jpg" \
       -O "data/camera_cal/calibration${i}.jpg"
done
```

Download the challenge video:

```bash
wget "https://github.com/udacity/CarND-Advanced-Lane-Lines/raw/master/challenge_video.mp4" \
     -O data/challenge_video.mp4
```

---

## Usage

```bash
source .venv/bin/activate

# Process a video
python main.py --input data/challenge_video.mp4 --output data/output.mp4

# Process a video with live preview
python main.py --input data/challenge_video.mp4 --output data/output.mp4 --live

# Process a single image
python main.py --image data/test_images/test1.jpg --output data/out.jpg

# Force re-calibration (delete cached calibration and recompute)
python main.py --input data/challenge_video.mp4 --output data/output.mp4 --recalibrate

# Verbose logging
python main.py --input data/challenge_video.mp4 --output data/output.mp4 --log-level DEBUG
```

---

## Run the tests

```bash
python tests/smoke_test.py
# Expected: 29/29 passed — ALL PASS
```

---

## Configuration

All parameters are in `configs/config.py`. Key ones:

| Parameter | Default | Description |
|---|---|---|
| `chessboard_size` | `(9, 6)` | Inner corners on calibration board |
| `nwindows` | `9` | Sliding windows per lane |
| `margin` | `100` | Window half-width in pixels |
| `min_pixels_to_fit` | `1500` | Minimum pixels required to update polynomial |
| `smoothing_frames` | `7` | Frames to average over |
| `warning_threshold_m` | `0.35` | Offset (m) to trigger lane warning |

---

## Optional: Deep learning fallback

A stub for [Ultra-Fast Lane Detection](https://arxiv.org/abs/2004.11757) (UFLD) is included at `models/dl_fallback.py`. It activates when the classical pipeline fails on difficult frames. Training runs on Google Colab:

```bash
python scripts/colab_train_ufld.py   # prints the Colab cell guide
```

After training, place the exported model at `models/ufld_tusimple.onnx` and set `CFG.dl.enabled = True` in `configs/config.py`.

---

## Dependencies

- Python 3.10+
- OpenCV 4.8+
- NumPy
- MoviePy
- imageio + imageio-ffmpeg
- onnxruntime (for DL fallback)

---

## References

- [Dt-Pham/Advanced-Lane-Lines](https://github.com/Dt-Pham/Advanced-Lane-Lines) — original pipeline this project is based on
- [Udacity Self-Driving Car Nanodegree](https://github.com/udacity/CarND-Advanced-Lane-Lines) — calibration dataset and challenge video
- Qin et al. (2020) — [Ultra Fast Structure-aware Deep Lane Detection](https://arxiv.org/abs/2004.11757)
