"""
pipeline/types.py
=================
Shared data types used across pipeline modules.

Kept in a separate module to prevent circular imports:
  lane_finder.py  needs LaneSanityChecker  (from utils/sanity.py)
  utils/sanity.py needs LaneFit            (this file)

By placing LaneFit here, both modules can import it without depending on each other.
"""

import numpy as np


class LaneFit:
    """Holds polynomial coefficients + pixel arrays for one lane side."""
    __slots__ = ("coeffs", "x_pixels", "y_pixels", "detected")

    def __init__(
        self,
        coeffs:   np.ndarray,
        x_pixels: np.ndarray,
        y_pixels: np.ndarray,
        detected: bool = True
    ):
        self.coeffs    = coeffs      # [A, B, C] for x = Ay² + By + C
        self.x_pixels  = x_pixels
        self.y_pixels  = y_pixels
        self.detected  = detected
