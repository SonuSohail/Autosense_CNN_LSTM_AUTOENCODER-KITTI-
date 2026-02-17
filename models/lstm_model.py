"""Temporal smoothing stage for AutoSense.

This simulates LSTM-like temporal smoothing using rolling averages over merged
GPS and IMU streams.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


LOGGER = logging.getLogger("lstm_model")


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
    if "time" not in frame.columns:
        raise ValueError(f"{frame_name} must include a 'time' column.")
    frame = frame.copy()
    frame["time"] = pd.to_datetime(frame["time"], errors="coerce")
    dropped = int(frame["time"].isna().sum())
    if dropped:
        LOGGER.warning("Dropped %d row(s) with invalid timestamps from %s.", dropped, frame_name)
    return frame.dropna(subset=["time"]).sort_values("time")


def smooth_signals(gps: pd.DataFrame, imu: pd.DataFrame, window: int) -> pd.DataFrame:
    """Merge GPS+IMU by nearest time and apply rolling temporal smoothing."""
    merged = pd.merge_asof(
        gps,
        imu,
        on="time",
        direction="nearest",
        tolerance=pd.Timedelta(milliseconds=100),
    )

    for axis in ("ax", "ay", "az"):
        merged[axis] = merged[axis].interpolate(limit_direction="both").fillna(0.0)

    merged["speed_mps"] = merged["speed_mps"].interpolate(limit_direction="both").fillna(0.0)
    merged["acceleration_mag"] = np.sqrt(
        merged["ax"] ** 2 + merged["ay"] ** 2 + merged["az"] ** 2
    )

    merged["speed_smooth"] = merged["speed_mps"].rolling(window=window, min_periods=1).mean()
    merged["acceleration_smooth"] = merged["acceleration_mag"].rolling(
        window=window, min_periods=1
    ).mean()
    return merged


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Generate rolling-smoothed AutoSense motion data.")
    parser.add_argument("--gps", default="data/gps_data.csv", help="Path to GPS CSV.")
    parser.add_argument("--imu", default="data/imu_data.csv", help="Path to IMU CSV.")
    parser.add_argument(
        "--output",
        default="data/fused_lstm_output.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=5,
        help="Rolling window size for smoothing.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for temporal smoothing."""
    args = parse_args()
    configure_logging(args.verbose)

    gps_path = Path(args.gps)
    imu_path = Path(args.imu)
    output_path = Path(args.output)

    if not gps_path.exists():
        raise FileNotFoundError(f"GPS CSV not found: {gps_path}")
    if not imu_path.exists():
        raise FileNotFoundError(f"IMU CSV not found: {imu_path}")

    gps = pd.read_csv(gps_path)
    imu = pd.read_csv(imu_path)

    require_columns(gps, ["time", "latitude", "longitude", "speed_mps"], "GPS CSV")
    require_columns(imu, ["time", "ax", "ay", "az"], "IMU CSV")

    gps = parse_time_column(gps, "GPS CSV")
    imu = parse_time_column(imu, "IMU CSV")

    if gps.empty or imu.empty:
        raise ValueError("GPS or IMU data is empty after timestamp cleaning.")

    merged = smooth_signals(gps, imu, window=max(1, args.window))
    output = merged[["time", "latitude", "longitude", "speed_smooth", "acceleration_smooth"]].copy()
    output["time"] = output["time"].dt.strftime("%Y-%m-%d %H:%M:%S.%f")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    LOGGER.info("Created %s with %d rows.", output_path, len(output))


if __name__ == "__main__":
    main()
