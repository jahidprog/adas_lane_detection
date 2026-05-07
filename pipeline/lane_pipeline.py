"""
pipeline/lane_pipeline.py
=========================
Orchestrator — wires stages in the EXACT original order:

  undistort → transform.forward (BEV) → threshold → lanelines.forward
  → transform.backward → addWeighted → lanelines.plot

This matches original FindLaneLines.forward() precisely.
"""

import cv2
import logging
import time
import numpy as np

from pipeline.calibration  import CameraCalibrator
from pipeline.thresholding import AdaptiveThresholder
from pipeline.perspective  import PerspectiveWarper
from pipeline.lane_finder  import LaneFinder
from pipeline.measurements import LaneMeasurements
from pipeline.overlay      import HUDOverlay
from models.dl_fallback    import UFLDFallback
from configs.config        import CFG

logger = logging.getLogger(__name__)


class LanePipeline:

    def __init__(self):
        self._calibrator   = CameraCalibrator()
        self._thresholder  = AdaptiveThresholder()
        self._warper       = PerspectiveWarper()
        self._lane_finder  = LaneFinder()
        self._measurements = LaneMeasurements()
        self._hud          = HUDOverlay()
        self._dl_fallback  = UFLDFallback()
        self._frame_count  = 0
        self._total_time_s = 0.0

    def initialise(self, calibration_image_dir: str) -> None:
        logger.info("Initialising LanePipeline ...")
        if not self._calibrator.load():
            logger.info(f"Running calibration on '{calibration_image_dir}' ...")
            rmse = self._calibrator.calibrate(calibration_image_dir)
            logger.info(f"Calibration complete. RMSE = {rmse:.4f} px")
        else:
            logger.info(f"Calibration loaded. RMSE = {self._calibrator.reprojection_rmse:.4f} px")
        logger.info("Pipeline ready.")

    def process(self, frame: np.ndarray) -> np.ndarray:
        """
        Process one BGR frame.

        Original pipeline order (EXACTLY):
          1. undistort
          2. transform.forward  → BEV (colour image)
          3. thresholding.forward → binary BEV
          4. lanelines.forward  → green-filled BEV lane image
          5. transform.backward → green fill in camera perspective
          6. addWeighted(original_undistorted, 1, green_fill, 0.6, 0)
          7. lanelines.plot     → draw HUD on result

        Handles any input resolution by resizing to 1280×720 for processing
        then resizing output back to original resolution.
        """
        t0 = time.perf_counter()

        # --- Resolution normalisation ---
        orig_h, orig_w = frame.shape[:2]
        pipe_w, pipe_h = CFG.frame.width, CFG.frame.height
        needs_resize   = (orig_w != pipe_w or orig_h != pipe_h)

        if needs_resize:
            work = cv2.resize(frame, (pipe_w, pipe_h), interpolation=cv2.INTER_LINEAR)
        else:
            work = frame.copy()

        # --- Stage 1: Undistort ---
        # Original CameraCalibration.undistort uses mpimg (RGB) input.
        # Our calibrator works in BGR — consistent since we never convert
        # to RGB at the top level. The calibration matrix is colour-agnostic.
        undistorted = self._calibrator.undistort(work)

        # --- Stage 2: BEV warp (on colour undistorted image) ---
        bev_colour = self._warper.forward(undistorted)

        # --- Stage 3: Threshold (on BEV colour image) ---
        # Original thresholds AFTER the warp — this is critical.
        binary_bev = self._thresholder.forward(bev_colour)

        # --- Stage 4: Lane detection → green BEV fill image ---
        left_fit, right_fit, bev_lane_img = self._lane_finder.forward(binary_bev)

        # --- Stage 5 & 6: Inverse warp + addWeighted ---
        # Done inside HUDOverlay.draw() which calls warper.backward()
        # This keeps the original addWeighted(out, 1, inv_lane, 0.6, 0) intact

        # --- Stage 7: Measurements ---
        measurements = self._measurements.compute(
            left_fit, right_fit,
            raw_left_coeffs  = self._lane_finder.left_fit,
            raw_right_coeffs = self._lane_finder.right_fit,
        )

        # --- Stage 8: HUD (plot equivalent) ---
        output = self._hud.draw(
            undistorted, self._warper,
            left_fit, right_fit,
            measurements, bev_lane_img
        )

        # --- Restore original resolution ---
        if needs_resize:
            output = cv2.resize(output, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        # --- Performance tracking ---
        elapsed = time.perf_counter() - t0
        self._total_time_s += elapsed
        self._frame_count  += 1
        if self._frame_count % 100 == 0:
            avg_ms = (self._total_time_s / self._frame_count) * 1000
            logger.info(
                f"Frame {self._frame_count}: "
                f"avg latency={avg_ms:.1f}ms  avg FPS={1000/avg_ms:.1f}"
            )

        return output

    def process_video(
        self,
        input_path:  str,
        output_path: str,
        show_live:   bool = False
    ) -> None:
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: '{input_path}'")

        fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        logger.info(
            f"Processing '{input_path}' → '{output_path}' "
            f"[{width}x{height} @ {fps:.1f}fps, {total} frames]"
        )

        frame_idx = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                output = self.process(frame)
                writer.write(output)
                frame_idx += 1

                if frame_idx % 50 == 0:
                    pct = 100 * frame_idx / total if total > 0 else 0
                    logger.info(f"  Progress: {frame_idx}/{total} ({pct:.0f}%)")

                if show_live:
                    cv2.imshow("Lane Detection", output)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            cap.release()
            writer.release()
            if show_live:
                cv2.destroyAllWindows()

        logger.info(f"Done. {frame_idx} frames processed. Output: '{output_path}'")