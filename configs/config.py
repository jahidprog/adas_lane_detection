"""
configs/config.py
=================
Central configuration — all values matched to the original Dt-Pham pipeline.

Original src/dst, thresholding logic, and hyperparameters are preserved here
exactly. Our additions (HUD, departure warning, FPS) are additive only.
"""

from dataclasses import dataclass, field
from typing import Tuple
import numpy as np


@dataclass
class CalibrationConfig:
    chessboard_size: Tuple[int, int] = (9, 6)
    save_path: str = "data/calibration.npz"
    min_images_required: int = 15
    # Original uses simple findChessboardCorners, no subpix refinement
    max_reprojection_error: float = 1.5


@dataclass
class FrameConfig:
    width:  int = 1280
    height: int = 720


@dataclass
class PerspectiveConfig:
    # EXACT values from original PerspectiveTransformation.py
    src_points: np.ndarray = field(default_factory=lambda: np.float32([
        (550, 460),   # top-left
        (150, 720),   # bottom-left
        (1200, 720),  # bottom-right
        (770, 460),   # top-right
    ]))
    dst_points: np.ndarray = field(default_factory=lambda: np.float32([
        (100,   0),   # top-left
        (100, 720),   # bottom-left
        (1100, 720),  # bottom-right
        (1100,   0),  # top-right
    ]))


@dataclass
class ThresholdConfig:
    # Original Thresholding.py:
    #   right_lane = threshold_rel(l_channel, 0.8, 1.0)  → white lanes
    #   right_lane[:, :750] = 0                          → right side only
    #   left_lane  = threshold_abs(h_channel, 20, 30)    → yellow hue
    #   left_lane &= threshold_rel(v_channel, 0.7, 1.0)  → bright yellow only
    #   left_lane[:, 550:] = 0                           → left side only
    # These are reproduced exactly — no CLAHE, no Sobel, no LAB
    white_lo: float = 0.8   # threshold_rel lower bound for L-channel
    white_hi: float = 1.0
    yellow_h_lo: int = 20   # threshold_abs bounds for H-channel (hue of yellow)
    yellow_h_hi: int = 30
    yellow_v_lo: float = 0.7  # threshold_rel lower bound for V-channel
    yellow_v_hi: float = 1.0
    # Spatial masks (pixel columns)
    white_mask_right: int = 750   # zero out left side for white lane
    yellow_mask_left: int = 550   # zero out right side for yellow lane


@dataclass
class LaneDetectionConfig:
    nwindows: int = 9
    margin:   int = 100
    minpix:   int = 50
    # Original requires 1500+ pixels before updating the fit
    min_pixels_to_fit: int = 1500
    # Pixel-to-metre (original measure_curvature values)
    ym_per_pix: float = 30.0 / 720
    xm_per_pix: float = 3.7  / 700
    # y evaluation point for curvature (original uses 700)
    y_eval_px:  int = 700


@dataclass
class SanityConfig:
    smoothing_frames:        int   = 7
    max_consecutive_failures: int  = 15
    min_lane_width_px:       int   = 200
    max_lane_width_px:       int   = 1100
    max_coeff_jump:          float = 0.003


@dataclass
class DepartureConfig:
    warning_threshold_m:  float = 0.35
    critical_threshold_m: float = 0.60


@dataclass
class HUDConfig:
    panel_width:  int = 400
    panel_height: int = 500
    color_good:    Tuple[int,int,int] = (0, 255, 0)
    color_warning: Tuple[int,int,int] = (0, 200, 255)
    color_danger:  Tuple[int,int,int] = (0, 60, 255)
    color_text:    Tuple[int,int,int] = (255, 255, 255)
    font_scale:    float = 1.0
    font_thickness: int  = 2


@dataclass
class PerformanceConfig:
    target_fps: float = 25.0


@dataclass
class DLConfig:
    enabled:    bool  = False
    model_path: str   = "models/ufld_tusimple.onnx"
    confidence_threshold: float = 0.4
    model_input_size: Tuple[int,int] = (288, 800)


@dataclass
class MasterConfig:
    calibration: CalibrationConfig   = field(default_factory=CalibrationConfig)
    frame:       FrameConfig         = field(default_factory=FrameConfig)
    perspective: PerspectiveConfig   = field(default_factory=PerspectiveConfig)
    threshold:   ThresholdConfig     = field(default_factory=ThresholdConfig)
    lane_detect: LaneDetectionConfig = field(default_factory=LaneDetectionConfig)
    sanity:      SanityConfig        = field(default_factory=SanityConfig)
    departure:   DepartureConfig     = field(default_factory=DepartureConfig)
    hud:         HUDConfig           = field(default_factory=HUDConfig)
    performance: PerformanceConfig   = field(default_factory=PerformanceConfig)
    dl:          DLConfig            = field(default_factory=DLConfig)


CFG = MasterConfig()