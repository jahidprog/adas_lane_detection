"""
main.py
=======
ASE-Grade Lane Detection System — Main Entry Point

Usage examples:
    # Process a video file
    python main.py --input data/challenge_video.mp4 --output data/output.mp4

    # Process a video and show live preview
    python main.py --input data/challenge_video.mp4 --output data/output.mp4 --live

    # Force re-calibration (ignore cached calibration)
    python main.py --input data/challenge_video.mp4 --output data/output.mp4 --recalibrate

    # Process a single image (for debugging)
    python main.py --image data/test_images/test1.jpg --output data/output_frames/test1_out.jpg
"""

import argparse
import logging
import sys
import cv2
import numpy as np
from pathlib import Path

from pipeline.lane_pipeline import LanePipeline
from configs.config import CFG


# ---------------------------------------------------------------------------
# Logging setup — structured, file + console
# ---------------------------------------------------------------------------
def setup_logging(level: str = "INFO") -> None:
    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    datefmt = "%H:%M:%S"
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=fmt,
        datefmt=datefmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("data/lane_detection.log", mode="a"),
        ]
    )


# ---------------------------------------------------------------------------
# CLI argument parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="ASE-Grade Advanced Lane Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    p.add_argument("--input",        type=str, help="Input video file path")
    p.add_argument("--image",        type=str, help="Single image to process (debug mode)")
    p.add_argument("--output",       type=str, required=True, help="Output file path")
    p.add_argument("--cal-dir",      type=str, default="data/camera_cal",
                   help="Directory of chessboard calibration images (default: data/camera_cal)")
    p.add_argument("--recalibrate",  action="store_true",
                   help="Delete cached calibration and re-run from scratch")
    p.add_argument("--live",         action="store_true",
                   help="Show live preview window during video processing")
    p.add_argument("--log-level",    type=str, default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                   help="Logging verbosity (default: INFO)")
    p.add_argument("--debug-thresh", action="store_true",
                   help="Save thresholding debug frames alongside output")
    return p


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    parser = build_parser()
    args   = parser.parse_args()

    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)

    logger.info("=" * 60)
    logger.info("  ASE Lane Detection System")
    logger.info("=" * 60)

    # Validate inputs
    if not args.input and not args.image:
        logger.error("Provide either --input (video) or --image (single frame).")
        return 1

    # Delete cached calibration if forced
    if args.recalibrate:
        cal_path = Path(CFG.calibration.save_path)
        if cal_path.exists():
            cal_path.unlink()
            logger.info(f"Deleted cached calibration at '{cal_path}'.")

    # Ensure output directory exists
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    # Initialise pipeline
    pipeline = LanePipeline()
    pipeline.initialise(args.cal_dir)

    # --- Process single image ---
    if args.image:
        logger.info(f"Processing single image: '{args.image}'")
        frame = cv2.imread(args.image)
        if frame is None:
            logger.error(f"Cannot read image: '{args.image}'")
            return 1

        output = pipeline.process(frame)
        cv2.imwrite(args.output, output)
        logger.info(f"Saved output to '{args.output}'")

        if args.live:
            cv2.imshow("Lane Detection", output)
            logger.info("Press any key to close.")
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return 0

    # --- Process video ---
    if args.input:
        if not Path(args.input).exists():
            logger.error(f"Input video not found: '{args.input}'")
            return 1

        pipeline.process_video(
            input_path=args.input,
            output_path=args.output,
            show_live=args.live
        )
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
