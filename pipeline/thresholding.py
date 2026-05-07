"""
pipeline/thresholding.py
========================
Exact reproduction of the original Dt-Pham Thresholding.py logic.

Original algorithm:
  - WHITE lanes: threshold_rel on HLS L-channel (0.8–1.0), keep RIGHT half only (x >= 750... wait no:
      right_lane[:,:750] = 0  means zero out columns 0..749, keep 750..1279)
  - YELLOW lanes: threshold_abs on HSV H-channel (hue 20–30) AND
                  threshold_rel on HSV V-channel (0.7–1.0), keep LEFT half only
      left_lane[:,550:] = 0  means zero out columns 550..end, keep 0..549
  - Output = left_lane | right_lane  (pixel value 255)

No CLAHE, no Sobel, no LAB. Exactly what the original does.
"""

import cv2
import numpy as np
from configs.config import CFG


def threshold_rel(img, lo, hi):
    """Threshold relative to the image's own min/max range."""
    vmin = np.min(img)
    vmax = np.max(img)
    vlo = vmin + (vmax - vmin) * lo
    vhi = vmin + (vmax - vmin) * hi
    return np.uint8((img >= vlo) & (img <= vhi)) * 255


def threshold_abs(img, lo, hi):
    """Absolute threshold."""
    return np.uint8((img >= lo) & (img <= hi)) * 255


class AdaptiveThresholder:
    """
    Wraps the original thresholding logic in our class interface.
    Input:  RGB image  (original uses mpimg.imread → RGB)
    Output: binary uint8 image (0 or 255)
    """

    def forward(self, img: np.ndarray) -> np.ndarray:
        """
        img: BGR image from OpenCV — we convert to RGB internally
             to match the original (which used mpimg.imread in RGB).
        """
        cfg = CFG.threshold

        # Convert BGR→RGB to match original mpimg.imread convention
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        hls = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HLS)
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)

        l_channel = hls[:, :, 1]
        h_channel = hls[:, :, 0]
        v_channel = hsv[:, :, 2]

        # White lane detection — bright L-channel, right portion of image
        right_lane = threshold_rel(l_channel, cfg.white_lo, cfg.white_hi)
        right_lane[:, :cfg.white_mask_right] = 0   # keep columns 750+

        # Yellow lane detection — yellow hue AND bright V, left portion
        left_lane = threshold_abs(h_channel, cfg.yellow_h_lo, cfg.yellow_h_hi)
        left_lane &= threshold_rel(v_channel, cfg.yellow_v_lo, cfg.yellow_v_hi)
        left_lane[:, cfg.yellow_mask_left:] = 0    # keep columns 0..549

        return left_lane | right_lane

    def debug_channels(self, img: np.ndarray) -> dict:
        """Return intermediate masks for debugging."""
        cfg = CFG.threshold
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        hls = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HLS)
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)

        l_ch = hls[:, :, 1]
        h_ch = hls[:, :, 0]
        v_ch = hsv[:, :, 2]

        right = threshold_rel(l_ch, cfg.white_lo, cfg.white_hi)
        right[:, :cfg.white_mask_right] = 0

        left = threshold_abs(h_ch, cfg.yellow_h_lo, cfg.yellow_h_hi)
        left &= threshold_rel(v_ch, cfg.yellow_v_lo, cfg.yellow_v_hi)
        left[:, cfg.yellow_mask_left:] = 0

        return {"white_lane": right, "yellow_lane": left, "combined": left | right}