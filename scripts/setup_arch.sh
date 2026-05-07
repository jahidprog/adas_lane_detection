#!/usr/bin/env bash
# =============================================================================
# scripts/setup_arch.sh
# =============================================================================
# Full Arch Linux environment setup for ASE Lane Detection
#
# What this does:
#   1. Updates system and installs system-level dependencies
#   2. Creates a Python virtual environment (venv)
#   3. Installs all Python packages
#   4. Downloads the Udacity camera_cal calibration dataset
#   5. Downloads the Udacity challenge video
#   6. Verifies the installation
#
# Usage:
#   chmod +x scripts/setup_arch.sh
#   ./scripts/setup_arch.sh
# =============================================================================

set -euo pipefail   # Exit on error, unbound variable, pipe failure

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$PROJECT_ROOT/.venv"
DATA_DIR="$PROJECT_ROOT/data"

echo "============================================================"
echo "  ASE Lane Detection — Arch Linux Setup"
echo "  Project root: $PROJECT_ROOT"
echo "============================================================"

# ---------------------------------------------------------------------------
# Step 1: System packages
# ---------------------------------------------------------------------------
echo ""
echo "[1/6] Installing system packages via pacman ..."
sudo pacman -Sy --noconfirm \
    python \
    python-pip \
    python-virtualenv \
    ffmpeg \
    wget \
    git \
    base-devel \
    opencv \
    hdf5

# GTK for OpenCV GUI (optional, needed for --live flag)
sudo pacman -S --noconfirm python-pyqt5 || true

echo "      System packages installed."

# ---------------------------------------------------------------------------
# Step 2: Python virtual environment
# ---------------------------------------------------------------------------
echo ""
echo "[2/6] Creating Python virtual environment at $VENV_DIR ..."
python -m venv "$VENV_DIR" --system-site-packages
# Note: --system-site-packages gives access to system-level opencv if needed

# Activate
source "$VENV_DIR/bin/activate"
pip install --upgrade pip setuptools wheel

echo "      Virtual environment ready."
echo "      Activate with:  source .venv/bin/activate"

# ---------------------------------------------------------------------------
# Step 3: Python packages
# ---------------------------------------------------------------------------
echo ""
echo "[3/6] Installing Python packages ..."
pip install \
    numpy>=1.24.0 \
    opencv-python-headless>=4.8.0 \
    moviepy>=1.0.3 \
    imageio>=2.31.0 \
    imageio-ffmpeg>=0.4.9 \
    tqdm>=4.66.0 \
    matplotlib>=3.8.0 \
    scipy>=1.11.0 \
    onnxruntime>=1.16.0  # CPU inference for DL fallback

echo "      Python packages installed."

# ---------------------------------------------------------------------------
# Step 4: Download Udacity calibration images (camera_cal)
# ---------------------------------------------------------------------------
echo ""
echo "[4/6] Downloading Udacity camera_cal dataset ..."
mkdir -p "$DATA_DIR/camera_cal"

# The Udacity Advanced Lane Lines repo contains 20 calibration images
# These are the chessboard images shot with the SAME dashcam as the challenge video
CAL_BASE="https://raw.githubusercontent.com/udacity/CarND-Advanced-Lane-Lines/master/camera_cal"

echo "      Downloading 20 chessboard calibration images ..."
for i in $(seq 1 20); do
    filename="calibration${i}.jpg"
    target="$DATA_DIR/camera_cal/$filename"
    if [ ! -f "$target" ]; then
        wget -q "$CAL_BASE/$filename" -O "$target" && echo "        ✓ $filename" || echo "        ✗ $filename (skipped)"
    else
        echo "        ↩  $filename (already exists)"
    fi
done

echo "      Calibration images ready in $DATA_DIR/camera_cal/"

# ---------------------------------------------------------------------------
# Step 5: Download challenge video
# ---------------------------------------------------------------------------
echo ""
echo "[5/6] Downloading challenge_video.mp4 ..."
VIDEO_URL="https://github.com/udacity/CarND-Advanced-Lane-Lines/raw/master/challenge_video.mp4"
VIDEO_PATH="$DATA_DIR/challenge_video.mp4"

if [ ! -f "$VIDEO_PATH" ]; then
    wget -q --show-progress "$VIDEO_URL" -O "$VIDEO_PATH"
    echo "      Video downloaded to $VIDEO_PATH"
else
    echo "      Video already exists, skipping."
fi

# Also download test images for single-frame debugging
echo ""
echo "      Downloading test images ..."
mkdir -p "$DATA_DIR/test_images"
TEST_BASE="https://raw.githubusercontent.com/udacity/CarND-Advanced-Lane-Lines/master/test_images"
for img in test1.jpg test2.jpg test3.jpg test4.jpg test5.jpg test6.jpg; do
    target="$DATA_DIR/test_images/$img"
    if [ ! -f "$target" ]; then
        wget -q "$TEST_BASE/$img" -O "$target" && echo "        ✓ $img" || true
    fi
done

# ---------------------------------------------------------------------------
# Step 6: Verify installation
# ---------------------------------------------------------------------------
echo ""
echo "[6/6] Verifying installation ..."
python -c "
import cv2, numpy, moviepy
print(f'  OpenCV:  {cv2.__version__}')
print(f'  NumPy:   {numpy.__version__}')
print(f'  MoviePy: {moviepy.__version__}')
print('  All imports OK.')
"

CAL_COUNT=$(ls "$DATA_DIR/camera_cal/"*.jpg 2>/dev/null | wc -l)
echo "  Calibration images: $CAL_COUNT / 20"

if [ -f "$VIDEO_PATH" ]; then
    SIZE=$(du -h "$VIDEO_PATH" | cut -f1)
    echo "  Challenge video: ✓ ($SIZE)"
else
    echo "  Challenge video: ✗ (not found — download manually)"
fi

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo ""
echo "============================================================"
echo "  Setup complete!"
echo ""
echo "  Next steps:"
echo "    1. source .venv/bin/activate"
echo "    2. python main.py \\"
echo "         --input  data/challenge_video.mp4 \\"
echo "         --output data/output.mp4 \\"
echo "         --live"
echo ""
echo "  For DL fallback training, see:"
echo "    scripts/colab_train_ufld.ipynb"
echo "============================================================"
