"""
models/dl_fallback.py
=====================
Deep Learning Lane Detection Fallback (UFLD — Ultra-Fast Lane Detection)

This module wraps an ONNX-exported UFLD model for inference.
It is activated ONLY when the classical pipeline's sanity checker
reports sustained failures (controlled by CFG.dl.enabled).

Training happens in Google Colab (see scripts/colab_train_ufld.ipynb).
This file only handles inference on the local machine.

Model: Ultra-Fast-Lane-Detection (TuSimple variant)
  - Input:  (1, 3, 288, 800) float32 normalized
  - Output: (1, 101, 56, 4) — row anchors x lane candidates
  Paper: https://arxiv.org/abs/2004.11757

To enable:
  1. Train in Colab → export to ONNX → place at models/ufld_tusimple.onnx
  2. Set CFG.dl.enabled = True in configs/config.py
"""

import logging
import numpy as np
import cv2
from typing import Optional, List

from configs.config import CFG

logger = logging.getLogger(__name__)

# UFLD TuSimple row anchors (56 evenly spaced rows between y=160 and y=710)
TUSIMPLE_ROW_ANCHORS = [
    160, 170, 180, 190, 200, 210, 220, 230, 240, 250,
    260, 270, 280, 290, 300, 310, 320, 330, 340, 350,
    360, 370, 380, 390, 400, 410, 420, 430, 440, 450,
    460, 470, 480, 490, 500, 510, 520, 530, 540, 550,
    560, 570, 580, 590, 600, 610, 620, 630, 640, 650,
    660, 670, 680, 690, 700, 710,
]


class UFLDFallback:
    """
    Runs UFLD ONNX inference when the classical pipeline fails.

    Usage:
        fallback = UFLDFallback()
        if fallback.is_available():
            lane_points = fallback.detect(frame)
    """

    def __init__(self):
        self._session = None
        self._available = False

        if not CFG.dl.enabled:
            logger.info("DL fallback is disabled in config.")
            return

        self._try_load()

    def _try_load(self) -> None:
        """Attempt to load the ONNX model. Fail gracefully if unavailable."""
        try:
            import onnxruntime as ort
            session_opts = ort.SessionOptions()
            session_opts.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            )
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self._session = ort.InferenceSession(
                CFG.dl.model_path,
                sess_options=session_opts,
                providers=providers
            )
            self._available = True
            logger.info(
                f"UFLD model loaded from '{CFG.dl.model_path}' "
                f"[providers={self._session.get_providers()}]"
            )
        except Exception as e:
            logger.warning(
                f"DL fallback unavailable: {e}. "
                f"Classical pipeline will be used exclusively."
            )
            self._available = False

    def is_available(self) -> bool:
        return self._available

    def detect(self, frame: np.ndarray) -> Optional[List[np.ndarray]]:
        """
        Run lane detection on a single frame.

        Args:
            frame: BGR frame (any size — will be resized internally)

        Returns:
            List of lane polylines, each shape (N, 2) in pixel coords,
            or None on failure.
        """
        if not self._available:
            return None

        try:
            input_tensor = self._preprocess(frame)
            output = self._session.run(None, {"input": input_tensor})[0]
            return self._postprocess(output, frame.shape)
        except Exception as e:
            logger.error(f"UFLD inference failed: {e}")
            return None

    # ------------------------------------------------------------------
    # Pre / post processing
    # ------------------------------------------------------------------

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Resize, normalize, convert to float32 tensor (1, 3, H, W)."""
        target_h, target_w = CFG.dl.model_input_size
        resized = cv2.resize(frame, (target_w, target_h))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # ImageNet normalization
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normalized = (rgb - mean) / std

        # HWC → CHW → NCHW
        return normalized.transpose(2, 0, 1)[np.newaxis, ...]

    def _postprocess(
        self, output: np.ndarray, original_shape: tuple
    ) -> List[np.ndarray]:
        """
        Convert UFLD output tensor to pixel-space lane point lists.

        Output tensor shape: (1, 101, 56, 4)
          - 101: x-location probabilities (100 bins + 1 background)
          - 56:  row anchors
          - 4:   max lane candidates
        """
        h_orig, w_orig = original_shape[:2]
        target_h, target_w = CFG.dl.model_input_size

        # Squeeze batch dim → (101, 56, 4)
        pred = output[0]

        lane_points = []
        n_lanes = pred.shape[2]

        for lane_idx in range(n_lanes):
            lane = pred[:, :, lane_idx]  # (101, 56)

            # Softmax across x dimension, ignore last class (background)
            lane_softmax = np.exp(lane - lane.max(0, keepdims=True))
            lane_softmax /= lane_softmax.sum(0, keepdims=True)

            # Weighted expectation over x bins
            loc = lane_softmax[:-1].argmax(axis=0)   # (56,) — x bin index
            conf = lane_softmax[:-1].max(axis=0)      # (56,) — max probability

            # Filter by confidence threshold
            mask = conf > CFG.dl.confidence_threshold
            if mask.sum() < 2:
                continue

            # Scale x from model-space to original-image space
            x_scale = w_orig / target_w
            y_scale = h_orig / 720   # UFLD anchors are defined for 720px

            xs = (loc[mask] / 100.0 * target_w * x_scale).astype(int)
            ys = (np.array(TUSIMPLE_ROW_ANCHORS)[mask] * y_scale).astype(int)

            points = np.column_stack([xs, ys])
            lane_points.append(points)

        return lane_points if lane_points else None
