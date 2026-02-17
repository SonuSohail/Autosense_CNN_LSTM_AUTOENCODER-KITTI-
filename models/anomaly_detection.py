"""Anomaly detection for fused AutoSense output."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor


LOGGER = logging.getLogger("anomaly_detection")


def configure_logging(verbose: bool) -> None:
    """Configure console logging for the script."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s [%(levelname)s] %(message)s")


def detect_rule_anomalies(frame: pd.DataFrame) -> pd.DataFrame:
    """Create boolean anomaly columns from threshold rules."""
    frame = frame.copy()
    frame["rule_speed_high"] = frame["speed_smooth"] > 35.0
    frame["rule_accel_high"] = frame["acceleration_smooth"] > 6.0
    frame["rule_distance_low"] = frame["distance_m"] < 2.0
    frame["rule_obj_vel_high"] = frame["object_velocity"].abs() > 20.0
    frame["rule_confidence_low"] = frame["confidence"] < 0.35
    return frame


def detect_autoencoder_anomalies(frame: pd.DataFrame) -> pd.DataFrame:
    """Add optional autoencoder-style anomaly flag using MLP reconstruction."""
    frame = frame.copy()
    features = frame[
        ["speed_smooth", "acceleration_smooth", "distance_m", "object_velocity", "confidence"]
    ].copy()
    features = features.fillna(features.median(numeric_only=True))

    model = MLPRegressor(
        hidden_layer_sizes=(8, 4, 8),
        activation="relu",
        solver="adam",
        max_iter=400,
        random_state=42,
    )
    model.fit(features, features)
    reconstruction = model.predict(features)
    reconstruction_error = ((features.to_numpy() - reconstruction) ** 2).mean(axis=1)

    threshold = float(np.percentile(reconstruction_error, 95.0))
    frame["autoencoder_error"] = reconstruction_error
    frame["rule_autoencoder"] = reconstruction_error > threshold
    LOGGER.info("Autoencoder reconstruction threshold: %.6f", threshold)
    return frame


def collect_anomalies(frame: pd.DataFrame, include_autoencoder: bool) -> Dict[str, object]:
    """Create anomaly report with per-rule counts and detailed records."""
    rule_columns = [
        "rule_speed_high",
        "rule_accel_high",
        "rule_distance_low",
        "rule_obj_vel_high",
        "rule_confidence_low",
    ]
    if include_autoencoder and "rule_autoencoder" in frame.columns:
        rule_columns.append("rule_autoencoder")

    records: List[Dict[str, object]] = []
    rule_counts = {rule_name: int(frame[rule_name].sum()) for rule_name in rule_columns}

    for _, row in frame.iterrows():
        violated = [rule_name for rule_name in rule_columns if bool(row[rule_name])]
        if not violated:
            continue
        item: Dict[str, object] = {
            "time": str(row["time"]),
            "speed_smooth": float(row["speed_smooth"]),
            "acceleration_smooth": float(row["acceleration_smooth"]),
            "distance_m": float(row["distance_m"]),
            "object_velocity": float(row["object_velocity"]),
            "confidence": float(row["confidence"]),
            "violated_rules": violated,
        }
        if include_autoencoder and "autoencoder_error" in row:
            item["autoencoder_error"] = float(row["autoencoder_error"])
        records.append(item)

    summary = {
        "total_frames": int(len(frame)),
        "anomalies_detected": int(len(records)),
        "anomaly_rate": float(len(records) / len(frame)) if len(frame) else 0.0,
        "by_rule": rule_counts,
    }
    return {"summary": summary, "anomalies": records}


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Detect anomalies from fused AutoSense output.")
    parser.add_argument(
        "--input",
        default="data/fused_final_output.csv",
        help="Input fused output CSV path.",
    )
    parser.add_argument(
        "--output",
        default="data/anomalies.json",
        help="Output anomalies JSON path.",
    )
    parser.add_argument(
        "--use-autoencoder",
        action="store_true",
        help="Enable optional autoencoder-style anomaly scoring.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for anomaly detection."""
    args = parse_args()
    configure_logging(args.verbose)

    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.exists():
        raise FileNotFoundError(f"Input fused CSV not found: {input_path}")

    frame = pd.read_csv(input_path)
    required = {
        "time",
        "speed_smooth",
        "acceleration_smooth",
        "distance_m",
        "object_velocity",
        "confidence",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Input CSV missing required columns: {missing}")

    frame = detect_rule_anomalies(frame)
    if args.use_autoencoder:
        frame = detect_autoencoder_anomalies(frame)

    report = collect_anomalies(frame, include_autoencoder=args.use_autoencoder)
    report["generated_at"] = datetime.now(timezone.utc).isoformat()
    report["thresholds"] = {
        "speed_smooth_gt": 35.0,
        "acceleration_smooth_gt": 6.0,
        "distance_m_lt": 2.0,
        "object_velocity_abs_gt": 20.0,
        "confidence_lt": 0.35,
        "autoencoder_enabled": bool(args.use_autoencoder),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    LOGGER.info("Created %s.", output_path)


if __name__ == "__main__":
    main()
