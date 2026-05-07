"""
pipeline/measurements.py
========================
Exact reproduction of original measure_curvature() from LaneLines.py.

Original values:
  ym = 30/720
  xm = 3.7/700
  y_eval = 700 * ym   (evaluates at pixel row 700)
  pos = (1280//2 - (xl+xr)//2) * xm
"""

import numpy as np
import logging
from enum import Enum, auto
from typing import Optional

from configs.config import CFG
from pipeline.types import LaneFit

logger = logging.getLogger(__name__)


class DepartureState(Enum):
    CENTRED  = auto()
    WARNING  = auto()
    CRITICAL = auto()


class LaneMeasurements:

    def compute(
        self,
        left_fit:  Optional[LaneFit],
        right_fit: Optional[LaneFit],
        raw_left_coeffs:  Optional[np.ndarray] = None,
        raw_right_coeffs: Optional[np.ndarray] = None,
    ) -> dict:
        result = {
            "left_curvature_m":  None,
            "right_curvature_m": None,
            "avg_curvature_m":   None,
            "vehicle_offset_m":  None,
            "departure_state":   DepartureState.CENTRED,
            "lane_width_m":      None,
            "direction":         "F",   # F=straight, L=left, R=right
        }

        lc = raw_left_coeffs  if raw_left_coeffs  is not None else (left_fit.coeffs  if left_fit  else None)
        rc = raw_right_coeffs if raw_right_coeffs is not None else (right_fit.coeffs if right_fit else None)

        if lc is None or rc is None:
            return result

        ym = CFG.lane_detect.ym_per_pix   # 30/720
        xm = CFG.lane_detect.xm_per_pix   # 3.7/700
        y_eval = CFG.lane_detect.y_eval_px * ym   # 700 * ym

        # Curvature — original formula applied directly to pixel-space fit
        # (original does NOT re-fit in metric space)
        left_R  = ((1 + (2*lc[0]*y_eval + lc[1])**2)**1.5) / abs(2*lc[0]) if abs(lc[0]) > 1e-9 else 9999.0
        right_R = ((1 + (2*rc[0]*y_eval + rc[1])**2)**1.5) / abs(2*rc[0]) if abs(rc[0]) > 1e-9 else 9999.0

        result["left_curvature_m"]  = left_R
        result["right_curvature_m"] = right_R
        result["avg_curvature_m"]   = (left_R + right_R) / 2.0

        # Vehicle offset — original: xl = dot(left_fit, [700^2, 700, 1])
        xl = np.dot(lc, [700**2, 700, 1])
        xr = np.dot(rc, [700**2, 700, 1])
        pos = (1280 // 2 - (xl + xr) // 2) * xm
        result["vehicle_offset_m"] = pos
        result["lane_width_m"]     = (xr - xl) * xm

        # Direction (original logic)
        if abs(lc[0]) > abs(rc[0]):
            value = lc[0]
        else:
            value = rc[0]

        if abs(value) <= 0.00015:
            result["direction"] = "F"
        elif value < 0:
            result["direction"] = "L"
        else:
            result["direction"] = "R"

        # Departure state
        abs_offset = abs(pos)
        dep_cfg = CFG.departure
        if abs_offset >= dep_cfg.critical_threshold_m:
            result["departure_state"] = DepartureState.CRITICAL
        elif abs_offset >= dep_cfg.warning_threshold_m:
            result["departure_state"] = DepartureState.WARNING

        return result