"""Camera preprocessing pipeline for AutoSense.

Reads KITTI image_00 frames, applies grayscale + Gaussian blur preprocessing,
and writes processed images plus a status JSON report.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import cv2


LOGGER = logging.getLogger("cnn_model")


def configure_logging(verbose: bool) -> None:
    """Configure console logging for the script."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s [%(levelname)s] %(message)s")


def find_drive_root(base_dir: Path) -> Path:
    """Find a KITTI drive root that contains image_00 data."""
    base_dir = base_dir.resolve()
    if (base_dir / "image_00" / "data").is_dir():
        return base_dir

    candidates: List[Path] = []
    for image_dir in base_dir.rglob("image_00"):
        if (image_dir / "data").is_dir():
            candidates.append(image_dir.parent)

    if not candidates:
        raise FileNotFoundError(
            f"Could not find drive root with image_00/data under: {base_dir}"
        )

    candidates.sort(key=lambda item: len(item.parts))
    LOGGER.debug("Discovered drive roots: %s", candidates)
    return candidates[0]


def preprocess_image(input_path: Path, output_path: Path) -> None:
    """Read one image, apply grayscale + blur, and save the result."""
    frame = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Could not decode image: {input_path}")

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    success = cv2.imwrite(str(output_path), blurred)
    if not success:
        raise IOError(f"Could not write preprocessed image: {output_path}")


def write_status(status_path: Path, payload: Dict[str, object]) -> None:
    """Write preprocessing status JSON."""
    status_path.parent.mkdir(parents=True, exist_ok=True)
    with status_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Preprocess KITTI images for AutoSense.")
    parser.add_argument(
        "--drive-root",
        default="kitti_raw/extracted/2011_09_26_drive_0070_sync",
        help="Base directory containing a KITTI drive root.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/processed_images",
        help="Output directory for processed images.",
    )
    parser.add_argument(
        "--status-file",
        default="data/cnn_preprocess_status.json",
        help="Status JSON output path.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for image preprocessing."""
    args = parse_args()
    configure_logging(args.verbose)

    drive_root = find_drive_root(Path(args.drive_root))
    input_dir = drive_root / "image_00" / "data"
    output_dir = Path(args.output_dir)
    status_file = Path(args.status_file)

    image_files = sorted(input_dir.glob("*.png"), key=lambda path: int(path.stem))
    if not image_files:
        raise FileNotFoundError(f"No PNG frames found in: {input_dir}")

    processed_count = 0
    failed_files: List[str] = []

    for image_path in image_files:
        destination = output_dir / image_path.name
        try:
            preprocess_image(image_path, destination)
            processed_count += 1
        except Exception as exc:  # pylint: disable=broad-except
            LOGGER.warning("Failed to preprocess %s: %s", image_path.name, exc)
            failed_files.append(image_path.name)

    status_payload: Dict[str, object] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "processed_count": processed_count,
        "failed_count": len(failed_files),
        "failed_files": failed_files,
    }
    write_status(status_file, status_payload)

    LOGGER.info("Processed %d images. Failed: %d", processed_count, len(failed_files))
    LOGGER.info("Status written to: %s", status_file)


if __name__ == "__main__":
    main()
