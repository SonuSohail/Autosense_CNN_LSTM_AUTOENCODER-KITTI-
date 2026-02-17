"""Evaluate prediction quality against ground truth for AutoSense."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score


LOGGER = logging.getLogger("evaluate_metrics")


def configure_logging(verbose: bool) -> None:
    """Configure console logging for the script."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s [%(levelname)s] %(message)s")


def load_predictions(path: Path, warnings: List[str]) -> Optional[pd.DataFrame]:
    """Load prediction CSV or return None when absent/invalid."""
    if not path.exists():
        message = f"Prediction file missing: {path}"
        warnings.append(message)
        LOGGER.warning(message)
        return None

    frame = pd.read_csv(path)
    required = {"image", "prediction"}
    if not required.issubset(frame.columns):
        message = f"Prediction file {path} missing required columns {sorted(required)}."
        warnings.append(message)
        LOGGER.warning(message)
        return None
    return frame


def compute_metrics(ground_truth: pd.DataFrame, predictions: pd.DataFrame) -> Tuple[Optional[Dict[str, float]], int]:
    """Compute accuracy/precision/recall for one prediction set."""
    merged = ground_truth.merge(predictions, left_on="image_name", right_on="image", how="inner")
    if merged.empty:
        return None, 0

    y_true = merged["label"]
    y_pred = merged["prediction"]

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label="vehicle", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label="vehicle", zero_division=0)),
    }
    return metrics, int(len(merged))


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Evaluate prediction metrics for AutoSense.")
    parser.add_argument("--ground-truth", default="data/ground_truth.csv", help="Ground truth CSV path.")
    parser.add_argument("--before", default="data/before_predictions.csv", help="Before predictions CSV path.")
    parser.add_argument("--after", default="data/after_predictions.csv", help="After predictions CSV path.")
    parser.add_argument("--output", default="data/metrics.json", help="Output metrics JSON path.")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for metrics evaluation."""
    args = parse_args()
    configure_logging(args.verbose)

    ground_truth_path = Path(args.ground_truth)
    before_path = Path(args.before)
    after_path = Path(args.after)
    output_path = Path(args.output)

    if not ground_truth_path.exists():
        raise FileNotFoundError(f"Ground truth CSV not found: {ground_truth_path}")

    ground_truth = pd.read_csv(ground_truth_path)
    required_gt = {"image_name", "label"}
    if not required_gt.issubset(ground_truth.columns):
        raise ValueError(f"Ground truth CSV must include columns: {sorted(required_gt)}")

    warnings: List[str] = []
    before_predictions = load_predictions(before_path, warnings)
    after_predictions = load_predictions(after_path, warnings)

    before_metrics: Optional[Dict[str, float]] = None
    after_metrics: Optional[Dict[str, float]] = None
    matched_before = 0
    matched_after = 0

    if before_predictions is not None:
        before_metrics, matched_before = compute_metrics(ground_truth, before_predictions)
        if before_metrics is None:
            warning = "No overlapping rows between ground truth and before predictions."
            warnings.append(warning)
            LOGGER.warning(warning)

    if after_predictions is not None:
        after_metrics, matched_after = compute_metrics(ground_truth, after_predictions)
        if after_metrics is None:
            warning = "No overlapping rows between ground truth and after predictions."
            warnings.append(warning)
            LOGGER.warning(warning)

    delta = None
    if before_metrics and after_metrics:
        delta = {
            "accuracy": after_metrics["accuracy"] - before_metrics["accuracy"],
            "precision": after_metrics["precision"] - before_metrics["precision"],
            "recall": after_metrics["recall"] - before_metrics["recall"],
        }

    payload: Dict[str, object] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "ground_truth_rows": int(len(ground_truth)),
            "matched_before_rows": matched_before,
            "matched_after_rows": matched_after,
        },
        "warnings": warnings,
        "before": before_metrics,
        "after": after_metrics,
        "delta": delta,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    LOGGER.info("Created %s.", output_path)


if __name__ == "__main__":
    main()
