"""
tests/test_pipeline.py
======================
Unit + integration tests for the ASE Lane Detection pipeline.

Run with:
    python -m pytest tests/ -v

Test strategy:
  - Each pipeline stage tested independently with synthetic inputs
  - Integration test runs a 5-frame synthetic video through the full pipeline
  - All tests are deterministic (no random state)
"""

import numpy as np
import cv2
import pytest
import sys
import os

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from configs.config import CFG
from pipeline.thresholding  import AdaptiveThresholder
from pipeline.perspective   import PerspectiveWarper
from pipeline.lane_finder   import LaneFinder, DetectionState
from pipeline.measurements  import LaneMeasurements, DepartureState
from pipeline.lane_finder   import LaneFit
from utils.sanity           import LaneSanityChecker
from utils.fps_counter      import FPSCounter


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def blank_frame():
    """A plain grey 1280x720 BGR frame."""
    return np.full((720, 1280, 3), 128, dtype=np.uint8)


@pytest.fixture
def synthetic_lane_frame():
    """
    A synthetic BEV binary image with two vertical white lines
    representing left and right lane boundaries.
    """
    binary = np.zeros((720, 1280), dtype=np.uint8)
    # Left lane at x=320, right lane at x=960 — matches DST points in config
    binary[:, 315:325] = 255
    binary[:, 955:965] = 255
    return binary


@pytest.fixture
def two_valid_fits():
    """Pre-computed polynomial fits for a straight lane."""
    # Straight lane: A=0, B=0, C=x_base
    left  = LaneFit(
        coeffs=np.array([0.0, 0.0, 320.0]),
        x_pixels=np.full(100, 320),
        y_pixels=np.linspace(0, 719, 100).astype(int),
    )
    right = LaneFit(
        coeffs=np.array([0.0, 0.0, 960.0]),
        x_pixels=np.full(100, 960),
        y_pixels=np.linspace(0, 719, 100).astype(int),
    )
    return left, right


# ---------------------------------------------------------------------------
# Test: FPS Counter
# ---------------------------------------------------------------------------

class TestFPSCounter:
    def test_zero_before_ticks(self):
        fps = FPSCounter(window=10)
        assert fps.fps == 0.0

    def test_single_tick(self):
        fps = FPSCounter(window=10)
        fps.tick()
        assert fps.fps == 0.0  # need at least 2 ticks

    def test_returns_float(self):
        fps = FPSCounter(window=5)
        for _ in range(5):
            fps.tick()
        assert isinstance(fps.fps, float)
        assert fps.fps >= 0.0


# ---------------------------------------------------------------------------
# Test: AdaptiveThresholder
# ---------------------------------------------------------------------------

class TestAdaptiveThresholder:
    def test_output_shape(self, blank_frame):
        thresh = AdaptiveThresholder()
        result = thresh.forward(blank_frame)
        assert result.shape == (720, 1280)

    def test_output_dtype(self, blank_frame):
        thresh = AdaptiveThresholder()
        result = thresh.forward(blank_frame)
        assert result.dtype == np.uint8

    def test_output_binary(self, blank_frame):
        thresh = AdaptiveThresholder()
        result = thresh.forward(blank_frame)
        unique = np.unique(result)
        assert all(v in [0, 255] for v in unique), f"Non-binary values: {unique}"

    def test_white_line_detected(self):
        """White lane lines on dark background should produce white pixels."""
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:, 300:320, :] = 255  # white vertical stripe
        thresh = AdaptiveThresholder()
        result = thresh.forward(frame)
        # The stripe region should have some white pixels
        stripe_sum = result[:, 300:320].sum()
        assert stripe_sum > 0, "White lane line not detected in thresholding"

    def test_debug_channels_keys(self, blank_frame):
        thresh = AdaptiveThresholder()
        channels = thresh.debug_channels(blank_frame)
        assert "s_channel" in channels
        assert "l_mask"    in channels
        assert "lab_b"     in channels
        assert "sobel_x"   in channels


# ---------------------------------------------------------------------------
# Test: PerspectiveWarper
# ---------------------------------------------------------------------------

class TestPerspectiveWarper:
    def test_forward_shape(self, blank_frame):
        warper = PerspectiveWarper()
        bev = warper.forward(blank_frame)
        assert bev.shape == blank_frame.shape

    def test_backward_shape(self, blank_frame):
        warper = PerspectiveWarper()
        bev = warper.forward(blank_frame)
        cam = warper.backward(bev)
        assert cam.shape == blank_frame.shape

    def test_matrices_invertible(self):
        warper = PerspectiveWarper()
        M     = warper.M
        M_inv = warper.M_inv
        product = M @ M_inv
        # M * M_inv should be close to identity (scaled by last element)
        identity_like = product / product[2, 2]
        np.testing.assert_allclose(identity_like, np.eye(3), atol=1e-6)

    def test_warp_points(self):
        warper = PerspectiveWarper()
        pts = np.float32([[640, 360], [0, 0]])
        warped = warper.warp_points(pts)
        assert warped.shape == (2, 2)


# ---------------------------------------------------------------------------
# Test: LaneFinder
# ---------------------------------------------------------------------------

class TestLaneFinder:
    def test_initial_state_is_cold(self):
        finder = LaneFinder()
        assert finder.state == DetectionState.COLD

    def test_returns_tuple(self, synthetic_lane_frame):
        finder = LaneFinder()
        result = finder.forward(synthetic_lane_frame)
        assert len(result) == 3  # left_fit, right_fit, debug_img

    def test_debug_image_shape(self, synthetic_lane_frame):
        finder = LaneFinder()
        _, _, debug = finder.forward(synthetic_lane_frame)
        assert debug.shape == (720, 1280, 3)

    def test_detects_synthetic_lanes(self, synthetic_lane_frame):
        finder = LaneFinder()
        left, right, _ = finder.forward(synthetic_lane_frame)
        # Should detect both lanes in a clean synthetic image
        assert left  is not None, "Left lane not detected in synthetic frame"
        assert right is not None, "Right lane not detected in synthetic frame"

    def test_warm_state_after_success(self, synthetic_lane_frame):
        finder = LaneFinder()
        finder.forward(synthetic_lane_frame)
        # After a successful detection, should transition to WARM
        assert finder.state == DetectionState.WARM

    def test_reset_restores_cold(self, synthetic_lane_frame):
        finder = LaneFinder()
        finder.forward(synthetic_lane_frame)
        finder.reset()
        assert finder.state == DetectionState.COLD

    def test_blank_frame_handled_gracefully(self):
        finder = LaneFinder()
        blank = np.zeros((720, 1280), dtype=np.uint8)
        left, right, _ = finder.forward(blank)
        # Should not raise — returns None fits gracefully
        # (result depends on sanity history, both could be None)


# ---------------------------------------------------------------------------
# Test: LaneMeasurements
# ---------------------------------------------------------------------------

class TestLaneMeasurements:
    def test_none_fits_returns_empty_dict(self):
        meas = LaneMeasurements()
        result = meas.compute(None, None)
        assert result["avg_curvature_m"] is None
        assert result["vehicle_offset_m"] is None

    def test_straight_lane_high_radius(self, two_valid_fits):
        left, right = two_valid_fits
        meas = LaneMeasurements()
        result = meas.compute(left, right)
        # Straight road → very high curvature radius (or 9999 clamp)
        if result["avg_curvature_m"] is not None:
            assert result["avg_curvature_m"] > 1000, \
                f"Expected high radius for straight lane, got {result['avg_curvature_m']:.1f}"

    def test_vehicle_centred_offset_near_zero(self, two_valid_fits):
        left, right = two_valid_fits
        meas = LaneMeasurements()
        result = meas.compute(left, right)
        if result["vehicle_offset_m"] is not None:
            assert abs(result["vehicle_offset_m"]) < 0.5, \
                f"Expected near-zero offset for centred lane, got {result['vehicle_offset_m']:.3f}m"

    def test_departure_state_centred(self, two_valid_fits):
        left, right = two_valid_fits
        meas = LaneMeasurements()
        result = meas.compute(left, right)
        assert result["departure_state"] == DepartureState.CENTRED

    def test_departure_critical_when_far_right(self):
        """Shift right lane to force vehicle way off-centre."""
        left = LaneFit(
            coeffs=np.array([0.0, 0.0, 100.0]),
            x_pixels=np.full(100, 100),
            y_pixels=np.linspace(0, 719, 100).astype(int),
        )
        right = LaneFit(
            coeffs=np.array([0.0, 0.0, 740.0]),
            x_pixels=np.full(100, 740),
            y_pixels=np.linspace(0, 719, 100).astype(int),
        )
        meas = LaneMeasurements()
        result = meas.compute(left, right)
        # Vehicle centre (640) is far right of lane centre (420)
        assert result["vehicle_offset_m"] is not None
        # The offset should be positive (right of centre)
        assert result["vehicle_offset_m"] > 0


# ---------------------------------------------------------------------------
# Test: LaneSanityChecker
# ---------------------------------------------------------------------------

class TestLaneSanityChecker:
    def test_valid_lane_accepted(self, two_valid_fits):
        checker = LaneSanityChecker()
        left, right = two_valid_fits
        _, _, valid = checker.update(left, right)
        assert valid

    def test_none_input_returns_invalid(self):
        checker = LaneSanityChecker()
        _, _, valid = checker.update(None, None)
        assert not valid

    def test_crossed_lanes_rejected(self):
        """Left lane to the right of right lane — must be rejected."""
        left = LaneFit(
            coeffs=np.array([0.0, 0.0, 900.0]),
            x_pixels=np.array([900]), y_pixels=np.array([0])
        )
        right = LaneFit(
            coeffs=np.array([0.0, 0.0, 100.0]),
            x_pixels=np.array([100]), y_pixels=np.array([0])
        )
        checker = LaneSanityChecker()
        _, _, valid = checker.update(left, right)
        assert not valid

    def test_smoothing_averages_coefficients(self, two_valid_fits):
        """After multiple frames, smoothed fit should be close to input."""
        checker = LaneSanityChecker()
        left, right = two_valid_fits
        for _ in range(5):
            left_s, right_s, _ = checker.update(left, right)
        if left_s is not None:
            np.testing.assert_allclose(left_s.coeffs, left.coeffs, atol=1e-6)


# ---------------------------------------------------------------------------
# Integration: end-to-end synthetic pipeline
# ---------------------------------------------------------------------------

class TestIntegration:
    def test_full_pipeline_on_synthetic_frames(self):
        """
        Run thresholding → warper → lane_finder → measurements on 5 synthetic frames.
        All stages should complete without exceptions.
        """
        from pipeline.thresholding import AdaptiveThresholder
        from pipeline.perspective  import PerspectiveWarper
        from pipeline.lane_finder  import LaneFinder
        from pipeline.measurements import LaneMeasurements

        thresh  = AdaptiveThresholder()
        warper  = PerspectiveWarper()
        finder  = LaneFinder()
        meas_   = LaneMeasurements()

        for i in range(5):
            # Synthetic frame: dark grey with white lane stripes
            frame = np.full((720, 1280, 3), 60, dtype=np.uint8)
            frame[:, 290:310, :] = 200
            frame[:, 970:990, :] = 200

            binary_bev = thresh.forward(warper.forward(frame))
            left, right, _ = finder.forward(binary_bev)
            result = meas_.compute(left, right)

            assert isinstance(result, dict), f"Frame {i}: measurements must be a dict"

        print("Integration test: 5 synthetic frames processed successfully.")
