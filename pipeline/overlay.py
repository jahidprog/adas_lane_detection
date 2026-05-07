"""
pipeline/overlay.py
===================
Reproduces original LaneLines.plot() HUD exactly, then adds our extras.

Original plot() does:
  1. Dark widget box (400x500) top-left with red border
  2. Direction icon (left_turn.png / right_turn.png / straight.png) — we
     draw simple arrows instead since we don't bundle the PNG files
  3. "Keep Straight Ahead" / "Left Curve Ahead" / "Right Curve Ahead"
  4. "Curvature = XXXX m"  (shown only for L or R)
  5. "Good Lane Keeping"  in green
  6. "Vehicle is X.XX m away from center"

Our additions (additive only, do not change original layout):
  - FPS counter in widget box
  - Departure warning banner at top (critical only)
"""

import cv2
import numpy as np
import logging
from typing import Optional

from configs.config import CFG
from pipeline.types import LaneFit
from pipeline.measurements import DepartureState
from utils.fps_counter import FPSCounter

logger = logging.getLogger(__name__)


class HUDOverlay:

    def __init__(self):
        self._fps   = FPSCounter(window=30)
        self._dir_history = []   # rolling window for direction smoothing

    def draw(
        self,
        frame:        np.ndarray,   # original BGR frame (any size)
        warper,
        left_fit:     Optional[LaneFit],
        right_fit:    Optional[LaneFit],
        measurements: dict,
        bev_lane_img: np.ndarray,   # green-filled BEV image from lane_finder
    ) -> np.ndarray:
        """
        Composites the pipeline output exactly as the original does:
          out_img = addWeighted(original, 1, backward(bev_lane_img), 0.6, 0)
          out_img = plot(out_img)

        Then adds our FPS + departure banner on top.
        """
        self._fps.tick()

        orig_h, orig_w = frame.shape[:2]
        pipe_w, pipe_h = CFG.frame.width, CFG.frame.height

        # Work frame is already at pipeline resolution (resized in lane_pipeline)
        out_img = frame.copy()

        # --- Step 1: addWeighted (original: out_img * 1 + inv_warped * 0.6) ---
        if left_fit is not None and right_fit is not None:
            inv_warped = warper.backward(bev_lane_img)
            # Resize inv_warped to match frame if resolutions differ
            if inv_warped.shape[:2] != (orig_h, orig_w):
                inv_warped = cv2.resize(inv_warped, (orig_w, orig_h))
            out_img = cv2.addWeighted(out_img, 1, inv_warped, 0.6, 0)

        # --- Step 2: plot() equivalent ---
        out_img = self._plot(out_img, measurements)

        return out_img

    # ------------------------------------------------------------------
    # Exact replica of original plot()
    # ------------------------------------------------------------------

    def _plot(self, out_img: np.ndarray, meas: dict) -> np.ndarray:
        h, w = out_img.shape[:2]
        W, H = 400, 500

        # Dark widget box with red border (original)
        widget = np.copy(out_img[:H, :W])
        widget //= 2
        widget[0,  :]  = [0, 0, 255]
        widget[-1, :]  = [0, 0, 255]
        widget[:,  0]  = [0, 0, 255]
        widget[:, -1]  = [0, 0, 255]
        out_img[:H, :W] = widget

        direction = meas.get("direction", "F")
        lR = meas.get("left_curvature_m")
        rR = meas.get("right_curvature_m")
        pos = meas.get("vehicle_offset_m", 0.0) or 0.0

        # Direction icon — draw arrow since we don't have the PNG files
        self._draw_direction_icon(out_img, direction, W, H)

        # Text messages (original positions)
        font = cv2.FONT_HERSHEY_SIMPLEX
        if direction == "L":
            msg = "Left Curve Ahead"
        elif direction == "R":
            msg = "Right Curve Ahead"
        else:
            msg = "Keep Straight Ahead"

        cv2.putText(out_img, msg,
                    org=(10, 240), fontFace=font, fontScale=1,
                    color=(255, 255, 255), thickness=2)

        # Curvature (only shown for L or R in original)
        if direction in ("L", "R") and lR is not None and rR is not None:
            curv_val = min(lR, rR)
            curv_str = f"Curvature = {curv_val:.0f} m"
            cv2.putText(out_img, curv_str,
                        org=(10, 280), fontFace=font, fontScale=1,
                        color=(255, 255, 255), thickness=2)

        # Lane keeping status
        dep = meas.get("departure_state", DepartureState.CENTRED)
        if dep == DepartureState.CRITICAL:
            keeping_msg   = "! LANE DEPARTURE !"
            keeping_color = (0, 0, 255)
        elif dep == DepartureState.WARNING:
            keeping_msg   = "Lane Warning"
            keeping_color = (0, 165, 255)
        else:
            keeping_msg   = "Good Lane Keeping"
            keeping_color = (0, 255, 0)

        cv2.putText(out_img, keeping_msg,
                    org=(10, 400), fontFace=font, fontScale=1.2,
                    color=keeping_color, thickness=2)

        # Vehicle offset (original)
        cv2.putText(
            out_img,
            f"Vehicle is {abs(pos):.2f} m {'right' if pos > 0 else 'left'} of center",
            org=(10, 450), fontFace=font, fontScale=0.66,
            color=(255, 255, 255), thickness=2)

        # FPS (our addition — bottom of widget)
        fps = self._fps.fps
        fps_color = (0, 255, 0) if fps >= CFG.performance.target_fps * 0.9 else (0, 165, 255)
        cv2.putText(out_img, f"FPS: {fps:.1f}",
                    org=(10, 480), fontFace=font, fontScale=0.7,
                    color=fps_color, thickness=1)

        # Departure warning banner at top-centre (our addition)
        if dep == DepartureState.CRITICAL:
            self._draw_departure_banner(out_img, pos)

        return out_img

    def _draw_direction_icon(self, img, direction, W, H):
        """Draw a simple arrow icon replacing the original PNG icons."""
        cx, cy = W // 2 - 100 + W // 2, H // 4   # centre of icon area
        # Keep it compact inside the widget
        cx = min(cx, W - 60)
        color = (255, 255, 255)
        if direction == "L":
            pts = np.array([[cx+40,cy-30],[cx-40,cy],[cx+40,cy+30],[cx+10,cy]], np.int32)
            cv2.fillPoly(img, [pts], color)
        elif direction == "R":
            pts = np.array([[cx-40,cy-30],[cx+40,cy],[cx-40,cy+30],[cx-10,cy]], np.int32)
            cv2.fillPoly(img, [pts], color)
        else:  # straight
            pts = np.array([[cx-20,cy+40],[cx+20,cy+40],[cx+20,cy-10],
                            [cx+40,cy-10],[cx,cy-50],[cx-40,cy-10],[cx-20,cy-10]], np.int32)
            cv2.fillPoly(img, [pts], color)

    def _draw_departure_banner(self, frame, offset_m):
        """Critical departure banner — our addition."""
        h, w = frame.shape[:2]
        side = "RIGHT" if offset_m > 0 else "LEFT"
        text = f"! LANE DEPARTURE — {side} !"
        bx0, bx1 = w//2 - 320, w//2 + 320
        by0, by1 = 10, 48
        overlay = frame.copy()
        cv2.rectangle(overlay, (bx0, by0), (bx1, by1), (0, 0, 200), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        ts = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        tx = (w - ts[0]) // 2
        ty = by0 + (by1 - by0 + ts[1]) // 2
        cv2.putText(frame, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2, cv2.LINE_AA)