"""
tests/smoke_test.py
===================
Standalone smoke test — runs without pytest.
Validates all modules import and core logic works correctly.

Usage:
    python tests/smoke_test.py
"""

import sys
import os
import traceback
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

PASS = "  ✓"
FAIL = "  ✗"
results = []

def check(name, fn):
    try:
        fn()
        print(f"{PASS} {name}")
        results.append((name, True))
    except Exception as e:
        print(f"{FAIL} {name}")
        print(f"       {e}")
        traceback.print_exc()
        results.append((name, False))

# -----------------------------------------------------------------------
print("\n=== ASE Lane Detection — Smoke Test ===\n")

# --- Imports ---
print("[Imports]")

def test_config_import():
    from configs.config import CFG, MasterConfig
    assert CFG is not None

def test_thresholder_import():
    from pipeline.thresholding import AdaptiveThresholder

def test_perspective_import():
    from pipeline.perspective import PerspectiveWarper

def test_lane_finder_import():
    from pipeline.lane_finder import LaneFinder, LaneFit, DetectionState

def test_measurements_import():
    from pipeline.measurements import LaneMeasurements, DepartureState

def test_sanity_import():
    from utils.sanity import LaneSanityChecker

def test_fps_import():
    from utils.fps_counter import FPSCounter

check("Config import",        test_config_import)
check("Thresholder import",   test_thresholder_import)
check("PerspectiveWarper import", test_perspective_import)
check("LaneFinder import",    test_lane_finder_import)
check("LaneMeasurements import", test_measurements_import)
check("LaneSanityChecker import", test_sanity_import)
check("FPSCounter import",    test_fps_import)

# --- FPS Counter ---
print("\n[FPS Counter]")

def test_fps_zero():
    from utils.fps_counter import FPSCounter
    f = FPSCounter(window=10)
    assert f.fps == 0.0

def test_fps_ticks():
    import time
    from utils.fps_counter import FPSCounter
    f = FPSCounter(window=10)
    for _ in range(5): f.tick()
    assert f.fps >= 0.0 and isinstance(f.fps, float)

check("FPS zero before ticks", test_fps_zero)
check("FPS after ticks",       test_fps_ticks)

# --- Thresholder ---
print("\n[AdaptiveThresholder]")

def test_thresh_shape():
    from pipeline.thresholding import AdaptiveThresholder
    t = AdaptiveThresholder()
    frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
    result = t.forward(frame)
    assert result.shape == (720, 1280), f"Got {result.shape}"

def test_thresh_binary():
    from pipeline.thresholding import AdaptiveThresholder
    t = AdaptiveThresholder()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    result = t.forward(frame)
    unique = np.unique(result)
    assert all(v in [0, 255] for v in unique)

def test_thresh_white_detected():
    # Original thresholder: white lane = threshold_rel on L-channel, col 750+
    # Yellow lane = H-channel hue 20-30, col 0-549
    # Test white lane: bright stripe in right half (col 800+) on dark bg
    from pipeline.thresholding import AdaptiveThresholder
    t = AdaptiveThresholder()
    # Create a realistic white lane frame: grey background, bright stripe on right
    frame = np.full((720, 1280, 3), 60, dtype=np.uint8)   # dark grey
    frame[:, 800:820, :] = 240                             # bright white stripe
    result = t.forward(frame)
    assert result[:, 800:820].sum() > 0, "White stripe not detected in right half"

check("Threshold output shape",   test_thresh_shape)
check("Threshold binary output",  test_thresh_binary)
check("Threshold detects white",  test_thresh_white_detected)

# --- PerspectiveWarper ---
print("\n[PerspectiveWarper]")

def test_warp_forward_shape():
    from pipeline.perspective import PerspectiveWarper
    w = PerspectiveWarper()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    result = w.forward(frame)
    assert result.shape == (720, 1280, 3)

def test_warp_backward_shape():
    from pipeline.perspective import PerspectiveWarper
    w = PerspectiveWarper()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bev = w.forward(frame)
    cam = w.backward(bev)
    assert cam.shape == (720, 1280, 3)

def test_matrices_invertible():
    from pipeline.perspective import PerspectiveWarper
    w = PerspectiveWarper()
    product = w.M @ w.M_inv
    identity_like = product / product[2, 2]
    np.testing.assert_allclose(identity_like, np.eye(3), atol=1e-5)

check("Warp forward shape",       test_warp_forward_shape)
check("Warp backward shape",      test_warp_backward_shape)
check("Warp matrices invertible", test_matrices_invertible)

# --- LaneFinder ---
print("\n[LaneFinder]")

def test_finder_initial_state():
    from pipeline.lane_finder import LaneFinder, DetectionState
    f = LaneFinder()
    assert f.state == DetectionState.COLD

def test_finder_returns_tuple():
    from pipeline.lane_finder import LaneFinder
    f = LaneFinder()
    binary = np.zeros((720, 1280), dtype=np.uint8)
    result = f.forward(binary)
    assert len(result) == 3

def test_finder_debug_shape():
    from pipeline.lane_finder import LaneFinder
    f = LaneFinder()
    binary = np.zeros((720, 1280), dtype=np.uint8)
    _, _, debug = f.forward(binary)
    assert debug.shape == (720, 1280, 3)

def test_finder_detects_synthetic_lanes():
    from pipeline.lane_finder import LaneFinder
    f = LaneFinder()
    binary = np.zeros((720, 1280), dtype=np.uint8)
    # Strong vertical lines matching the BEV lane positions
    binary[:, 315:325] = 255
    binary[:, 955:965] = 255
    left, right, _ = f.forward(binary)
    assert left  is not None, "Left lane not detected"
    assert right is not None, "Right lane not detected"

def test_finder_warm_after_success():
    from pipeline.lane_finder import LaneFinder, DetectionState
    f = LaneFinder()
    binary = np.zeros((720, 1280), dtype=np.uint8)
    binary[:, 315:325] = 255
    binary[:, 955:965] = 255
    f.forward(binary)
    assert f.state == DetectionState.WARM

def test_finder_reset():
    from pipeline.lane_finder import LaneFinder, DetectionState
    f = LaneFinder()
    binary = np.zeros((720, 1280), dtype=np.uint8)
    binary[:, 315:325] = 255
    binary[:, 955:965] = 255
    f.forward(binary)
    f.reset()
    assert f.state == DetectionState.COLD

check("Finder initial COLD state",     test_finder_initial_state)
check("Finder returns 3-tuple",        test_finder_returns_tuple)
check("Finder debug image shape",      test_finder_debug_shape)
check("Finder detects synthetic lanes",test_finder_detects_synthetic_lanes)
check("Finder WARM after success",     test_finder_warm_after_success)
check("Finder reset to COLD",          test_finder_reset)

# --- LaneMeasurements ---
print("\n[LaneMeasurements]")

def make_straight_fits():
    from pipeline.lane_finder import LaneFit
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

def test_meas_none_fits():
    from pipeline.measurements import LaneMeasurements
    m = LaneMeasurements()
    r = m.compute(None, None)
    assert r["avg_curvature_m"] is None

def test_meas_straight_high_radius():
    from pipeline.measurements import LaneMeasurements
    m = LaneMeasurements()
    left, right = make_straight_fits()
    r = m.compute(left, right)
    if r["avg_curvature_m"] is not None:
        assert r["avg_curvature_m"] > 500

def test_meas_centred_offset():
    from pipeline.measurements import LaneMeasurements
    m = LaneMeasurements()
    left, right = make_straight_fits()
    r = m.compute(left, right)
    if r["vehicle_offset_m"] is not None:
        assert abs(r["vehicle_offset_m"]) < 0.5

def test_meas_departure_centred():
    from pipeline.measurements import LaneMeasurements, DepartureState
    m = LaneMeasurements()
    left, right = make_straight_fits()
    r = m.compute(left, right)
    assert r["departure_state"] == DepartureState.CENTRED

check("Measurements: None fits",        test_meas_none_fits)
check("Measurements: high radius",      test_meas_straight_high_radius)
check("Measurements: centred offset",   test_meas_centred_offset)
check("Measurements: CENTRED state",    test_meas_departure_centred)

# --- Sanity Checker ---
print("\n[LaneSanityChecker]")

def test_sanity_valid_accepted():
    from utils.sanity import LaneSanityChecker
    s = LaneSanityChecker()
    left, right = make_straight_fits()
    _, _, valid = s.update(left, right)
    assert valid

def test_sanity_none_rejected():
    from utils.sanity import LaneSanityChecker
    s = LaneSanityChecker()
    _, _, valid = s.update(None, None)
    assert not valid

def test_sanity_crossed_rejected():
    from utils.sanity import LaneSanityChecker
    from pipeline.lane_finder import LaneFit
    s = LaneSanityChecker()
    left  = LaneFit(coeffs=np.array([0.0, 0.0, 900.0]), x_pixels=np.array([900]), y_pixels=np.array([360]))
    right = LaneFit(coeffs=np.array([0.0, 0.0, 100.0]), x_pixels=np.array([100]), y_pixels=np.array([360]))
    _, _, valid = s.update(left, right)
    assert not valid

check("Sanity: valid fit accepted",    test_sanity_valid_accepted)
check("Sanity: None rejected",         test_sanity_none_rejected)
check("Sanity: crossed lanes rejected",test_sanity_crossed_rejected)

# --- Integration ---
print("\n[Integration: 5-frame pipeline]")

def test_integration():
    from pipeline.thresholding import AdaptiveThresholder
    from pipeline.perspective  import PerspectiveWarper
    from pipeline.lane_finder  import LaneFinder
    from pipeline.measurements import LaneMeasurements

    thresh  = AdaptiveThresholder()
    warper  = PerspectiveWarper()
    finder  = LaneFinder()
    meas_   = LaneMeasurements()

    for i in range(5):
        frame = np.full((720, 1280, 3), 60, dtype=np.uint8)
        frame[:, 290:310, :] = 200
        frame[:, 970:990, :] = 200
        binary_bev = thresh.forward(warper.forward(frame))
        left, right, _ = finder.forward(binary_bev)
        result = meas_.compute(left, right)
        assert isinstance(result, dict)

check("5-frame integration run", test_integration)

# -----------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------
passed = sum(1 for _, ok in results if ok)
total  = len(results)
failed = total - passed

print(f"\n{'='*45}")
print(f"  Results: {passed}/{total} passed", end="")
if failed:
    print(f"  ({failed} FAILED)")
    for name, ok in results:
        if not ok:
            print(f"    ✗ {name}")
else:
    print("  — ALL PASS ✓")
print(f"{'='*45}\n")

sys.exit(0 if failed == 0 else 1)