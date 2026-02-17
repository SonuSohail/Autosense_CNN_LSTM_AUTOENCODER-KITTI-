"""Simple handcrafted object prediction for AutoSense.

This module predicts binary labels (`vehicle`, `non_vehicle`) from processed
grayscale images using Laplacian variance and histogram entropy features.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd


LOGGER = logging.getLogger("predict_objects")


def configure_logging(verbose: bool) -> None:
    """Configure console logging for the script."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s [%(levelname)s] %(message)s")


def compute_features(image_path: Path) -> Dict[str, float]:
    """Compute handcrafted features for one grayscale image."""
    frame = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if frame is None:
        raise ValueError(f"Could not decode image: {image_path}")

    laplacian_var = float(cv2.Laplacian(frame, cv2.CV_64F).var())

    histogram = cv2.calcHist([frame], [0], None, [32], [0, 256]).flatten().astype(float)
    histogram_sum = float(histogram.sum())
    if histogram_sum <= 0:
        entropy = 0.0
    else:
        probs = histogram / histogram_sum
        entropy = float(-(probs * np.log2(probs + 1e-12)).sum())

    return {"laplacian_var": laplacian_var, "entropy": entropy}


def z_score(values: np.ndarray) -> np.ndarray:
    """Compute numerically stable z-score."""
    mean = float(np.mean(values))
    std = float(np.std(values))
    if std < 1e-9:
        return np.zeros_like(values)
    return (values - mean) / std


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Generate simple object predictions.")
    parser.add_argument(
        "--processed-dir",
        default="data/processed_images",
        help="Directory containing processed grayscale images.",
    )
    parser.add_argument(
        "--before-output",
        default="data/before_predictions.csv",
        help="Output CSV path for baseline predictions.",
    )
    parser.add_argument(
        "--after-output",
        default="data/after_predictions.csv",
        help="Output CSV path for improved predictions.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for handcrafted image predictions."""
    args = parse_args()
    configure_logging(args.verbose)

    processed_dir = Path(args.processed_dir)
    before_path = Path(args.before_output)
    after_path = Path(args.after_output)

    if not processed_dir.exists():
        raise FileNotFoundError(f"Processed image directory not found: {processed_dir}")

    image_files = sorted(processed_dir.glob("*.png"), key=lambda path: int(path.stem))
    if not image_files:
        raise FileNotFoundError(f"No processed PNG images found in: {processed_dir}")

    rows: List[Dict[str, object]] = []
    skipped = 0
    for image_path in image_files:
        try:
            features = compute_features(image_path)
            rows.append(
                {
                    "image": image_path.name,
                    "laplacian_var": features["laplacian_var"],
                    "entropy": features["entropy"],
                }
            )
        except Exception as exc:  # pylint: disable=broad-except
            LOGGER.warning("Skipping image %s due to feature error: %s", image_path.name, exc)
            skipped += 1

    if not rows:
        raise ValueError("No valid image features extracted. Cannot generate predictions.")

    features_df = pd.DataFrame(rows)
    lap_values = features_df["laplacian_var"].to_numpy(dtype=float)
    entropy_values = features_df["entropy"].to_numpy(dtype=float)

    before_threshold = float(np.median(lap_values))
    before_predictions = np.where(lap_values >= before_threshold, "vehicle", "non_vehicle")

    score = 0.7 * z_score(lap_values) + 0.3 * z_score(entropy_values)
    after_threshold = float(np.median(score))
    after_predictions = np.where(score >= after_threshold, "vehicle", "non_vehicle")

    before_df = features_df[["image"]].copy()
    before_df["prediction"] = before_predictions

    after_df = features_df[["image"]].copy()
    after_df["prediction"] = after_predictions

    before_path.parent.mkdir(parents=True, exist_ok=True)
    before_df.to_csv(before_path, index=False)
    after_df.to_csv(after_path, index=False)

    LOGGER.info("Created %s with %d rows.", before_path, len(before_df))
    LOGGER.info("Created %s with %d rows.", after_path, len(after_df))
    if skipped:
        LOGGER.warning("Skipped %d image(s) due to read/feature errors.", skipped)


if __name__ == "__main__":
    main()
