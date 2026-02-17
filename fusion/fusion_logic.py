"""Sensor fusion logic for AutoSense.

Merges smoothed motion output with LiDAR distance and computes:
- object_velocity
- confidence (Bayesian-inspired weighted combination)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


LOGGER = logging.getLogger("fusion_logic")


def configure_logging(verbose: bool) -> None:
    """Configure console logging for the script."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s [%(levelname)s] %(message)s")


def require_columns(frame: pd.DataFrame, required: Iterable[str], frame_name: str) -> None:
    """Validate that required columns exist in a DataFrame."""
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{frame_name} is missing required columns: {missing}")


def parse_time_column(frame: pd.DataFrame, frame_name: str) -> pd.DataFrame:
    """Parse and clean timestamp column."""
    frame = frame.copy()
    frame["time"] = pd.to_datetime(frame["time"], errors="coerce")
    dropped = int(frame["time"].isna().sum())
    if dropped:
        LOGGER.warning("Dropped %d row(s) with invalid timestamps from %s.", dropped, frame_name)
    return frame.dropna(subset=["time"]).sort_values("time")


def compute_confidence(merged: pd.DataFrame) -> pd.Series:
    """Compute Bayesian-inspired confidence from fused motion signals."""
    speed = merged["speed_smooth"].to_numpy(dtype=float)
    acceleration = merged["acceleration_smooth"].to_numpy(dtype=float)
    distance = merged["distance_m"].to_numpy(dtype=float)
    object_velocity = merged["object_velocity"].to_numpy(dtype=float)

    consistency = np.exp(-np.abs(object_velocity - speed) / (np.abs(speed) + 1.0))
    distance_term = np.clip(distance / 50.0, 0.0, 1.0)
    stability = np.exp(-np.abs(acceleration) / 5.0)

    likelihood = 0.45 * consistency + 0.35 * distance_term + 0.20 * stability
    prior = 0.6
    denominator = (prior * likelihood) + ((1.0 - prior) * (1.0 - likelihood)) + 1e-9
    confidence = (prior * likelihood) / denominator
    return pd.Series(np.clip(confidence, 0.0, 1.0), index=merged.index)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Fuse smoothed motion with LiDAR distance.")
    parser.add_argument(
        "--lstm-input",
        default="data/fused_lstm_output.csv",
        help="Path to fused LSTM-like output CSV.",
    )
    parser.add_argument(
        "--lidar-input",
        default="data/lidar_data.csv",
        help="Path to LiDAR CSV.",
    )
    parser.add_argument(
        "--output",
        default="data/fused_final_output.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for sensor fusion."""
    args = parse_args()
    configure_logging(args.verbose)

    lstm_path = Path(args.lstm_input)
    lidar_path = Path(args.lidar_input)
    output_path = Path(args.output)

    if not lstm_path.exists():
        raise FileNotFoundError(f"LSTM output CSV not found: {lstm_path}")
    if not lidar_path.exists():
        raise FileNotFoundError(f"LiDAR CSV not found: {lidar_path}")

    lstm = pd.read_csv(lstm_path)
    lidar = pd.read_csv(lidar_path)

    require_columns(
        lstm,
        ["time", "speed_smooth", "acceleration_smooth"],
        "fused_lstm_output.csv",
    )
    require_columns(lidar, ["time", "distance_m"], "lidar_data.csv")

    lstm = parse_time_column(lstm, "fused_lstm_output.csv")
    lidar = parse_time_column(lidar, "lidar_data.csv")

    merged = pd.merge_asof(
        lstm,
        lidar,
        on="time",
        direction="nearest",
        tolerance=pd.Timedelta(milliseconds=150),
    )

    merged["distance_m"] = merged["distance_m"].interpolate(limit_direction="both")
    merged["distance_m"] = merged["distance_m"].bfill().ffill()
    median_distance = merged["distance_m"].median()
    if pd.isna(median_distance):
        median_distance = 0.0
    merged["distance_m"] = merged["distance_m"].fillna(float(median_distance))

    dt_seconds = merged["time"].diff().dt.total_seconds()
    distance_diff = merged["distance_m"].diff()
    merged["object_velocity"] = -(distance_diff / dt_seconds.replace(0, np.nan))
    merged["object_velocity"] = (
        merged["object_velocity"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    )

    merged["confidence"] = compute_confidence(merged)

    output = merged[
        [
            "time",
            "speed_smooth",
            "acceleration_smooth",
            "distance_m",
            "object_velocity",
            "confidence",
        ]
    ].copy()
    output["time"] = output["time"].dt.strftime("%Y-%m-%d %H:%M:%S.%f")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    LOGGER.info("Created %s with %d rows.", output_path, len(output))


if __name__ == "__main__":
    main()
