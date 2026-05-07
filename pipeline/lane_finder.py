"""
pipeline/lane_finder.py
=======================
Lane detection — exact reproduction of original LaneLines.py logic.

Key differences from our previous version that are now FIXED:
  1. Sliding window uses CENTER-based windows (not bottom/top edges)
  2. Minimum 1500 pixels required before updating left_fit / right_fit
  3. ploty range is miny..maxy computed from actual detected pixels
  4. fit_poly draws horizontal lines (original style) not a filled poly
  5. State is held across frames (left_fit / right_fit persist)
"""

import cv2
import numpy as np
import logging
from enum import Enum, auto
from typing import Optional, Tuple

from configs.config import CFG
from pipeline.types import LaneFit

logger = logging.getLogger(__name__)


class DetectionState(Enum):
    COLD   = auto()
    WARM   = auto()
    FAILED = auto()


def hist(img):
    """Column-sum histogram of the bottom half of a binary image."""
    return np.sum(img[img.shape[0] // 2:, :], axis=0)


class LaneFinder:
    """
    Reproduces original LaneLines.py find_lane_pixels + fit_poly.
    Maintains left_fit / right_fit across frames (original behaviour).
    """

    def __init__(self):
        self.left_fit:  Optional[np.ndarray] = None   # [A,B,C] coefficients
        self.right_fit: Optional[np.ndarray] = None
        self._state = DetectionState.COLD
        self._consecutive_failures = 0

        # Hyperparameters — exact original values
        self.nwindows = CFG.lane_detect.nwindows   # 9
        self.margin   = CFG.lane_detect.margin     # 100
        self.minpix   = CFG.lane_detect.minpix     # 50
        self.min_pixels_to_fit = CFG.lane_detect.min_pixels_to_fit  # 1500

    @property
    def state(self): return self._state

    def reset(self):
        self.left_fit  = None
        self.right_fit = None
        self._state = DetectionState.COLD
        self._consecutive_failures = 0

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def forward(
        self, img: np.ndarray
    ) -> Tuple[Optional[LaneFit], Optional[LaneFit], np.ndarray]:
        """
        img: binary BEV image (H x W, uint8, 0 or 255)

        Returns: (left_lanefit, right_lanefit, out_img)
        out_img is the green-filled lane image in BEV space,
        ready for transform.backward() and addWeighted().
        """
        # Extract nonzero pixel positions (used by pixels_in_window)
        self._extract_features(img)
        out_img = self._fit_poly(img)

        # Package results as LaneFit objects for measurements module
        left  = None
        right = None
        if self.left_fit is not None:
            ploty = np.linspace(0, img.shape[0]-1, img.shape[0])
            lx = self.left_fit[0]*ploty**2 + self.left_fit[1]*ploty + self.left_fit[2]
            left  = LaneFit(coeffs=self.left_fit,
                            x_pixels=lx.astype(int),
                            y_pixels=ploty.astype(int))
        if self.right_fit is not None:
            ploty = np.linspace(0, img.shape[0]-1, img.shape[0])
            rx = self.right_fit[0]*ploty**2 + self.right_fit[1]*ploty + self.right_fit[2]
            right = LaneFit(coeffs=self.right_fit,
                            x_pixels=rx.astype(int),
                            y_pixels=ploty.astype(int))

        if left is not None and right is not None:
            self._state = DetectionState.WARM
            self._consecutive_failures = 0
        else:
            self._consecutive_failures += 1
            if self._consecutive_failures >= CFG.sanity.max_consecutive_failures:
                logger.warning(
                    f"Too many consecutive failures ({self._consecutive_failures}). "
                    f"Forcing COLD reset."
                )
                self.reset()

        return left, right, out_img

    # ------------------------------------------------------------------
    # Internal — matches original LaneLines methods exactly
    # ------------------------------------------------------------------

    def _extract_features(self, img: np.ndarray):
        self.img = img
        self.window_height = int(img.shape[0] // self.nwindows)
        nonzero  = img.nonzero()
        self.nonzeroy = np.array(nonzero[0])
        self.nonzerox = np.array(nonzero[1])

    def _pixels_in_window(self, center, margin, height):
        """Return pixels inside a window centred at 'center'."""
        topleft     = (center[0] - margin, center[1] - height // 2)
        bottomright = (center[0] + margin, center[1] + height // 2)
        condx = (topleft[0] <= self.nonzerox) & (self.nonzerox <= bottomright[0])
        condy = (topleft[1] <= self.nonzeroy) & (self.nonzeroy <= bottomright[1])
        return self.nonzerox[condx & condy], self.nonzeroy[condx & condy]

    def _find_lane_pixels(self, img):
        """Exact replica of original find_lane_pixels."""
        assert len(img.shape) == 2, "Expected binary 2D image"

        out_img = np.dstack((img, img, img))

        histogram    = hist(img)
        midpoint     = histogram.shape[0] // 2
        leftx_base   = np.argmax(histogram[:midpoint])
        rightx_base  = np.argmax(histogram[midpoint:]) + midpoint

        leftx_current  = leftx_base
        rightx_current = rightx_base
        # Original starts at bottom + half a window above it
        y_current = img.shape[0] + self.window_height // 2

        leftx, lefty, rightx, righty = [], [], [], []

        for _ in range(self.nwindows):
            y_current -= self.window_height
            center_left  = (leftx_current,  y_current)
            center_right = (rightx_current, y_current)

            good_left_x,  good_left_y  = self._pixels_in_window(center_left,  self.margin, self.window_height)
            good_right_x, good_right_y = self._pixels_in_window(center_right, self.margin, self.window_height)

            leftx.extend(good_left_x);   lefty.extend(good_left_y)
            rightx.extend(good_right_x); righty.extend(good_right_y)

            if len(good_left_x)  > self.minpix:
                leftx_current  = int(np.mean(good_left_x))
            if len(good_right_x) > self.minpix:
                rightx_current = int(np.mean(good_right_x))

        return leftx, lefty, rightx, righty, out_img

    def _fit_poly(self, img) -> np.ndarray:
        """Exact replica of original fit_poly — draws green horizontal lines."""
        leftx, lefty, rightx, righty, out_img = self._find_lane_pixels(img)

        # Only update fit if enough pixels found (original: > 1500)
        if len(lefty)  > self.min_pixels_to_fit:
            self.left_fit  = np.polyfit(lefty,  leftx,  2)
        if len(righty) > self.min_pixels_to_fit:
            self.right_fit = np.polyfit(righty, rightx, 2)

        # Can't draw without both fits
        if self.left_fit is None or self.right_fit is None:
            return out_img

        # ploty range: miny..maxy from actual pixel extents (original logic)
        maxy = img.shape[0] - 1
        miny = img.shape[0] // 3

        if len(lefty):
            maxy = max(maxy, np.max(lefty))
            miny = min(miny, np.min(lefty))
        if len(righty):
            maxy = max(maxy, np.max(righty))
            miny = min(miny, np.min(righty))

        ploty = np.linspace(miny, maxy, img.shape[0])

        left_fitx  = self.left_fit[0]  * ploty**2 + self.left_fit[1]  * ploty + self.left_fit[2]
        right_fitx = self.right_fit[0] * ploty**2 + self.right_fit[1] * ploty + self.right_fit[2]

        # Draw green horizontal lines between left and right lane (original style)
        for i, y in enumerate(ploty):
            l = int(left_fitx[i])
            r = int(right_fitx[i])
            y = int(y)
            cv2.line(out_img, (l, y), (r, y), (0, 255, 0))

        return out_img