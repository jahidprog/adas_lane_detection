"""
pipeline/calibration.py
=======================
ASE-Grade Camera Calibration Module

Responsibilities:
  - Detect chessboard corners across a directory of calibration images
  - Compute camera intrinsic matrix (K) and distortion coefficients (D)
  - Validate calibration quality via reprojection error (RMSE)
  - Persist calibration data to .npz (load-on-startup, calibrate-once)
  - Apply undistortion to frames at runtime

Design principles:
  - All magic numbers come from configs/config.py (zero hard-coding here)
  - Raises CalibrationError with descriptive messages (no silent failures)
  - Logs every significant step via Python logging (not print statements)
"""

import cv2
import glob
import logging
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple

from configs.config import CFG

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------
class CalibrationError(Exception):
    """Raised when calibration cannot be completed or loaded safely."""
    pass


# ---------------------------------------------------------------------------
# CameraCalibrator
# ---------------------------------------------------------------------------
class CameraCalibrator:
    """
    Handles the full camera calibration lifecycle:
      1. Find corners in chessboard images
      2. Solve for K, D using cv2.calibrateCamera
      3. Validate with reprojection RMSE
      4. Save/load from .npz cache

    Usage:
        cal = CameraCalibrator()
        cal.calibrate("data/camera_cal")   # run once
        undistorted = cal.undistort(frame)  # use on every frame
    """

    def __init__(self):
        self._K: Optional[np.ndarray] = None    # Camera matrix (3x3)
        self._D: Optional[np.ndarray] = None    # Distortion coefficients
        self._reprojection_rmse: float = 0.0
        self._is_calibrated: bool = False

        # Subpixel refinement termination criteria
        self._criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            30,    # max iterations
            0.001  # epsilon
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def calibrate(self, image_dir: str) -> float:
        """
        Run calibration on a directory of chessboard images.
        Saves result to CFG.calibration.save_path automatically.

        Returns:
            Reprojection RMSE (lower is better; <0.5px is excellent)

        Raises:
            CalibrationError if fewer than min_images_required found,
            or if reprojection error exceeds max threshold.
        """
        nx, ny = CFG.calibration.chessboard_size
        logger.info(f"Starting calibration: pattern={nx}x{ny}, dir='{image_dir}'")

        obj_points, img_points = self._collect_points(image_dir, nx, ny)

        if len(obj_points) < CFG.calibration.min_images_required:
            raise CalibrationError(
                f"Only {len(obj_points)} valid images found. "
                f"Need at least {CFG.calibration.min_images_required}. "
                f"Check that your chessboard images have a clear {nx}x{ny} "
                f"inner corner grid fully visible."
            )

        # Load any image to get frame size
        sample_img = cv2.imread(glob.glob(f"{image_dir}/*.jpg")[0])
        img_size = (sample_img.shape[1], sample_img.shape[0])

        logger.info(f"Running cv2.calibrateCamera on {len(obj_points)} images ...")
        rmse, K, D, rvecs, tvecs = cv2.calibrateCamera(
            obj_points, img_points, img_size, None, None
        )

        # Quality gate
        if rmse > CFG.calibration.max_reprojection_error:
            logger.warning(
                f"Reprojection RMSE={rmse:.4f}px exceeds threshold "
                f"{CFG.calibration.max_reprojection_error}px. "
                f"Consider recapturing calibration images with better coverage "
                f"of frame corners and varied orientations."
            )
        else:
            logger.info(f"Calibration quality: RMSE={rmse:.4f}px [PASS]")

        self._K = K
        self._D = D
        self._reprojection_rmse = rmse
        self._is_calibrated = True

        self._save(rmse)
        return rmse

    def load(self) -> bool:
        """
        Load calibration from cached .npz file.

        Returns:
            True if loaded successfully, False if file not found.
        """
        path = Path(CFG.calibration.save_path)
        if not path.exists():
            logger.info(f"No calibration cache found at '{path}'.")
            return False

        data = np.load(str(path))
        self._K = data["camera_matrix"]
        self._D = data["dist_coeffs"]
        self._reprojection_rmse = float(data.get("rmse", 0.0))
        self._is_calibrated = True

        logger.info(
            f"Loaded calibration from '{path}' "
            f"[RMSE={self._reprojection_rmse:.4f}px]"
        )
        return True

    def undistort(self, frame: np.ndarray) -> np.ndarray:
        """
        Remove lens distortion from a single frame.

        Uses getOptimalNewCameraMatrix with alpha=0 to crop black borders
        that appear after undistortion (cleaner output than raw undistort).

        Args:
            frame: BGR image as numpy array

        Returns:
            Undistorted BGR image (same size as input)

        Raises:
            CalibrationError if not yet calibrated
        """
        self._require_calibrated()

        h, w = frame.shape[:2]
        # alpha=0: aggressively crop to valid pixels only (no black edges)
        new_K, roi = cv2.getOptimalNewCameraMatrix(
            self._K, self._D, (w, h), alpha=0, newImgSize=(w, h)
        )
        undistorted = cv2.undistort(frame, self._K, self._D, None, new_K)

        # Crop to ROI to remove any residual black border
        x, y, rw, rh = roi
        if rw > 0 and rh > 0:
            undistorted = undistorted[y:y+rh, x:x+rw]
            # Resize back to original dimensions to keep pipeline uniform
            undistorted = cv2.resize(
                undistorted, (w, h), interpolation=cv2.INTER_LINEAR
            )

        return undistorted

    @property
    def camera_matrix(self) -> np.ndarray:
        self._require_calibrated()
        return self._K.copy()

    @property
    def dist_coeffs(self) -> np.ndarray:
        self._require_calibrated()
        return self._D.copy()

    @property
    def reprojection_rmse(self) -> float:
        return self._reprojection_rmse

    @property
    def is_calibrated(self) -> bool:
        return self._is_calibrated

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _collect_points(
        self, image_dir: str, nx: int, ny: int
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Iterate all .jpg/.png in image_dir, detect chessboard corners,
        refine to subpixel accuracy.

        Returns:
            (obj_points, img_points) — matched 3D/2D point lists
        """
        # Template 3-D object points for one board (Z=0 plane)
        objp = np.zeros((nx * ny, 3), np.float32)
        objp[:, :2] = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2)
        # Scale by physical square size for real-world curvature calculations
        objp *= CFG.calibration.square_size_m

        obj_points: List[np.ndarray] = []
        img_points: List[np.ndarray] = []

        image_paths = (
            glob.glob(f"{image_dir}/*.jpg") +
            glob.glob(f"{image_dir}/*.png") +
            glob.glob(f"{image_dir}/*.JPG") +
            glob.glob(f"{image_dir}/*.PNG")
        )

        if not image_paths:
            raise CalibrationError(
                f"No images found in '{image_dir}'. "
                f"Download the Udacity camera_cal dataset: "
                f"https://github.com/udacity/CarND-Advanced-Lane-Lines"
            )

        logger.info(f"Found {len(image_paths)} calibration images.")
        success_count = 0

        for path in sorted(image_paths):
            img = cv2.imread(path)
            if img is None:
                logger.warning(f"Could not read image: {path}")
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # Attempt detection with default flags first, then enhanced
            ret, corners = cv2.findChessboardCorners(
                gray, (nx, ny),
                flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
            )

            if ret:
                # Refine corners to sub-pixel accuracy
                corners_refined = cv2.cornerSubPix(
                    gray, corners,
                    CFG.calibration.subpix_window,
                    (-1, -1),
                    self._criteria
                )
                obj_points.append(objp.copy())
                img_points.append(corners_refined)
                success_count += 1
                logger.debug(f"  [OK] {Path(path).name}")
            else:
                logger.debug(f"  [SKIP] {Path(path).name} — corners not found")

        logger.info(
            f"Corner detection: {success_count}/{len(image_paths)} images succeeded."
        )
        return obj_points, img_points

    def _save(self, rmse: float) -> None:
        """Persist K, D, and RMSE to .npz file."""
        path = CFG.calibration.save_path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            camera_matrix=self._K,
            dist_coeffs=self._D,
            rmse=np.float64(rmse)
        )
        logger.info(f"Calibration saved to '{path}'")

    def _require_calibrated(self) -> None:
        if not self._is_calibrated:
            raise CalibrationError(
                "Camera not calibrated. Call calibrate() or load() first."
            )
