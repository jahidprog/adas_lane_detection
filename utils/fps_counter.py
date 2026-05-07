"""
utils/fps_counter.py
====================
Real-time FPS counter using a rolling time window.
"""

import time
from collections import deque


class FPSCounter:
    """
    Measures frames-per-second using a rolling window of timestamps.

    Usage:
        fps_counter = FPSCounter(window=30)
        # in loop:
        fps_counter.tick()
        print(fps_counter.fps)
    """

    def __init__(self, window: int = 30):
        self._timestamps: deque = deque(maxlen=window)

    def tick(self) -> None:
        """Call once per processed frame."""
        self._timestamps.append(time.perf_counter())

    @property
    def fps(self) -> float:
        """Returns current FPS estimate. 0.0 if insufficient data."""
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed
