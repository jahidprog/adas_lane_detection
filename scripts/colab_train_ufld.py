# =============================================================================
# scripts/colab_train_ufld.py
# =============================================================================
# UFLD (Ultra-Fast Lane Detection) Training Script for Google Colab
#
# Instructions:
#   1. Upload this file to your Google Colab session
#   2. Run: !python colab_train_ufld.py
#   3. After training, download ufld_tusimple.onnx and place it at:
#        models/ufld_tusimple.onnx   (in your local project)
#   4. Set CFG.dl.enabled = True in configs/config.py
#
# Dataset: TuSimple Lane Detection Challenge
#   Download from: https://github.com/TuSimple/tusimple-benchmark
#   Or use the preprocessed version:
#   !gdown --id 1FlMqGCBirMqOFNT4VySWNkJgwJp5vYbP
#
# Runtime: GPU required. Colab T4 = ~3 hours for 100 epochs.
# =============================================================================

# ---- Colab environment setup ----
# Run these cells in order in Colab:

COLAB_SETUP = """
# Cell 1: Install dependencies
!pip install torch torchvision onnx onnxruntime tqdm

# Cell 2: Clone UFLD repo
!git clone https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2.git
%cd Ultra-Fast-Lane-Detection-v2

# Cell 3: Download TuSimple dataset
# (requires accepting TuSimple terms at https://github.com/TuSimple/tusimple-benchmark)
# After downloading, place in: /content/tusimple/
"""

# =============================================================================
# The following is the actual training + export code.
# Paste each section as a separate Colab cell.
# =============================================================================

CELL_TRAIN = '''
import subprocess, sys

# Install requirements from UFLD repo
subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], check=True)

# Modify the config for TuSimple
import json, os

config = {
    "dataset":       "tusimple",
    "data_root":     "/content/tusimple",
    "epoch":         100,
    "batch_size":    32,
    "optimizer":     "Adam",
    "learning_rate": 4e-4,
    "weight_decay":  1e-4,
    "num_lanes":     4,
    "train_gt":      "train_set/seg_label/list/train_gt.txt",
    "val_gt":        "val_set/seg_label/list/val_gt.txt",
}

with open("configs/tusimple_ufldv2.json", "w") as f:
    json.dump(config, f, indent=2)

print("Config written. Starting training ...")

# Run training
subprocess.run([
    sys.executable, "train.py",
    "configs/tusimple_ufldv2.json"
], check=True)
'''

CELL_EXPORT_ONNX = '''
import torch
import sys
sys.path.insert(0, "/content/Ultra-Fast-Lane-Detection-v2")

from model.model import parsingNet

# Load the trained checkpoint
checkpoint_path = "log/tusimple/best.pth"  # adjust path if needed
net = parsingNet(
    pretrained=False,
    backbone="18",
    num_lanes=4,
    griding_num=100,
)
state = torch.load(checkpoint_path, map_location="cpu")
net.load_state_dict(state["model"], strict=False)
net.eval()

# Export to ONNX
dummy_input = torch.randn(1, 3, 288, 800)
onnx_path = "/content/ufld_tusimple.onnx"

torch.onnx.export(
    net,
    dummy_input,
    onnx_path,
    export_params=True,
    opset_version=12,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={
        "input":  {0: "batch_size"},
        "output": {0: "batch_size"},
    }
)

print(f"ONNX model exported to: {onnx_path}")
print("Download this file and place it at:  models/ufld_tusimple.onnx")
'''

CELL_VERIFY = '''
import onnxruntime as ort
import numpy as np

session = ort.InferenceSession("/content/ufld_tusimple.onnx", providers=["CPUExecutionProvider"])
dummy = np.random.randn(1, 3, 288, 800).astype(np.float32)
output = session.run(None, {"input": dummy})
print(f"ONNX verification OK. Output shape: {output[0].shape}")
print("Expected: (1, 101, 56, 4)")
'''

# =============================================================================
# Print instructions when run
# =============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("  UFLD Colab Training Guide")
    print("=" * 70)
    print()
    print("This file documents the Colab training workflow.")
    print("Copy each CELL_* block into a separate Colab cell and run in order.")
    print()
    print("CELL_TRAIN:")
    print(CELL_TRAIN)
    print()
    print("CELL_EXPORT_ONNX:")
    print(CELL_EXPORT_ONNX)
    print()
    print("CELL_VERIFY:")
    print(CELL_VERIFY)
    print()
    print("After training:")
    print("  1. Download /content/ufld_tusimple.onnx from Colab")
    print("  2. Place at: models/ufld_tusimple.onnx")
    print("  3. Set CFG.dl.enabled = True in configs/config.py")
