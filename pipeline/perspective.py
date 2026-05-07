"""
pipeline/perspective.py
=======================
Exact reproduction of original PerspectiveTransformation.py.

src and dst points are identical to the original.
"""

import cv2
import numpy as np
import logging
from configs.config import CFG

logger = logging.getLogger(__name__)


class PerspectiveWarper:
    def __init__(self):
        src = CFG.perspective.src_points
        dst = CFG.perspective.dst_points
        self._M     = cv2.getPerspectiveTransform(src, dst)
        self._M_inv = cv2.getPerspectiveTransform(dst, src)
        self._size  = (CFG.frame.width, CFG.frame.height)
        logger.info(f"PerspectiveWarper | src={src.tolist()} | dst={dst.tolist()}")

    def forward(self, img: np.ndarray, flags=cv2.INTER_LINEAR) -> np.ndarray:
        """Front view → Bird's-Eye View."""
        return cv2.warpPerspective(img, self._M, self._size, flags=flags)

    def backward(self, img: np.ndarray, flags=cv2.INTER_LINEAR) -> np.ndarray:
        """Bird's-Eye View → Front view."""
        return cv2.warpPerspective(img, self._M_inv, self._size, flags=flags)

    def warp_points(self, points: np.ndarray) -> np.ndarray:
        pts = points.reshape(1, -1, 2).astype(np.float32)
        return cv2.perspectiveTransform(pts, self._M).reshape(-1, 2)

    @property
    def M(self):     return self._M.copy()
    @property
    def M_inv(self): return self._M_inv.copy()