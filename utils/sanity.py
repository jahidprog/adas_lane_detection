"""
utils/sanity.py
===============
Lane Sanity Checker + Temporal Smoothing

Two responsibilities:
  1. VALIDATE: Check that a new left/right fit pair is geometrically plausible
  2. SMOOTH:   Maintain a rolling buffer of accepted fits and return the average

Why smoothing?
  A single-frame polynomial fit is noisy — small pixel detection changes cause
  the rendered lane to jitter noticeably. Averaging over N frames removes this
  while keeping latency low.

Why validation before smoothing?
  If a bad frame (shadow dropout, occlusion) is averaged in, it corrupts N
  subsequent frames of output. We only average frames that pass the sanity gate.
"""

import logging
import numpy as np
from collections import deque
from typing import Optional, Tuple

from configs.config import CFG
from pipeline.types import LaneFit

logger = logging.getLogger(__name__)


class LaneSanityChecker:
    """
    Validates and smooths lane polynomial fits across frames.

    Usage:
        checker = LaneSanityChecker()
        left_smooth, right_smooth, valid = checker.update(left_fit, right_fit)
    """

    def __init__(self):
        n = CFG.sanity.smoothing_frames
        self._left_history:  deque = deque(maxlen=n)
        self._right_history: deque = deque(maxlen=n)

    def update(
        self,
        left_fit:  Optional[LaneFit],
        right_fit: Optional[LaneFit],
    ) -> Tuple[Optional[LaneFit], Optional[LaneFit], bool]:
        """
        Validate the current fit pair, add to history if valid, return
        time-averaged fits.

        Returns:
            (smoothed_left, smoothed_right, is_valid)
            If no history exists yet, returns the raw fits as-is.
        """
        if left_fit is None or right_fit is None:
            logger.debug("Sanity: one or both fits are None.")
            return self._best_estimate(), self._best_estimate_right(), False

        valid = self._is_valid(left_fit, right_fit)

        if valid:
            self._left_history.append(left_fit.coeffs)
            self._right_history.append(right_fit.coeffs)

        # Return smoothed average from history (or raw fit if no history yet)
        left_smooth  = self._smoothed_fit(self._left_history,  left_fit)
        right_smooth = self._smoothed_fit(self._right_history, right_fit)

        return left_smooth, right_smooth, valid

    def reset(self) -> None:
        self._left_history.clear()
        self._right_history.clear()

    # ------------------------------------------------------------------
    # Validation checks
    # ------------------------------------------------------------------

    def _is_valid(self, left_fit: LaneFit, right_fit: LaneFit) -> bool:
        """
        Returns True only if ALL checks pass:
          1. Lane width in BEV pixels is within expected range
          2. Lanes don't cross
          3. Coefficient delta from previous (if history exists) is within bounds
        """
        cfg = CFG.sanity
        h   = CFG.frame.height

        y_vals = np.linspace(0, h - 1, 20)
        lc = left_fit.coeffs
        rc = right_fit.coeffs

        left_x  = lc[0]*y_vals**2 + lc[1]*y_vals + lc[2]
        right_x = rc[0]*y_vals**2 + rc[1]*y_vals + rc[2]
        widths  = right_x - left_x

        # Check 1: Width bounds
        if np.any(widths < cfg.min_lane_width_px):
            logger.debug(f"Sanity FAIL: min width {widths.min():.0f}px < {cfg.min_lane_width_px}")
            return False
        if np.any(widths > cfg.max_lane_width_px):
            logger.debug(f"Sanity FAIL: max width {widths.max():.0f}px > {cfg.max_lane_width_px}")
            return False

        # Check 2: Lanes must not cross
        if np.any(widths <= 0):
            logger.debug("Sanity FAIL: lanes crossed")
            return False

        # Check 3: Coefficient continuity (only if we have history)
        if len(self._left_history) > 0:
            prev_lc = self._left_history[-1]
            if abs(lc[0] - prev_lc[0]) > cfg.max_coeff_jump:
                logger.debug(
                    f"Sanity FAIL: left A-coeff jump "
                    f"{abs(lc[0] - prev_lc[0]):.6f} > {cfg.max_coeff_jump}"
                )
                return False

        return True

    # ------------------------------------------------------------------
    # Smoothing
    # ------------------------------------------------------------------

    @staticmethod
    def _smoothed_fit(
        history: deque, raw_fit: Optional[LaneFit]
    ) -> Optional[LaneFit]:
        """Return a LaneFit with averaged coefficients from history."""
        if not history:
            return raw_fit
        avg_coeffs = np.mean(list(history), axis=0)
        return LaneFit(
            coeffs=avg_coeffs,
            x_pixels=raw_fit.x_pixels if raw_fit else np.array([]),
            y_pixels=raw_fit.y_pixels if raw_fit else np.array([]),
            detected=raw_fit.detected if raw_fit else False
        )

    def _best_estimate(self) -> Optional[LaneFit]:
        if not self._left_history:
            return None
        return LaneFit(
            coeffs=np.mean(list(self._left_history), axis=0),
            x_pixels=np.array([]), y_pixels=np.array([]), detected=False
        )

    def _best_estimate_right(self) -> Optional[LaneFit]:
        if not self._right_history:
            return None
        return LaneFit(
            coeffs=np.mean(list(self._right_history), axis=0),
            x_pixels=np.array([]), y_pixels=np.array([]), detected=False
        )
