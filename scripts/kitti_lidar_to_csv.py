"""Convert KITTI LiDAR frames into a per-frame distance CSV.

This script computes a robust nearest-object proxy using the 5th percentile of
valid forward-point ranges in each `.bin` frame and writes:
`time,distance_m`.
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np


LOGGER = logging.getLogger("kitti_lidar_to_csv")


def configure_logging(verbose: bool) -> None:
    """Configure console logging for the script."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s [%(levelname)s] %(message)s")


def _has_lidar_data(lidar_dir: Path) -> bool:
    """Check whether a LiDAR directory contains frame files."""
    return (lidar_dir / "data").is_dir() or any(lidar_dir.glob("*.bin"))


def find_drive_root(base_dir: Path) -> Path:
    """Find the KITTI drive root that contains LiDAR and image data."""
    base_dir = base_dir.resolve()

    for lidar_name in ("velodyne_points", "velodyne"):
        direct = base_dir / lidar_name
        if direct.is_dir() and _has_lidar_data(direct):
            return base_dir

    candidates: List[Path] = []
    for lidar_name in ("velodyne_points", "velodyne"):
        for lidar_dir in base_dir.rglob(lidar_name):
            root = lidar_dir.parent
            if _has_lidar_data(lidar_dir) and (root / "image_00").exists():
                candidates.append(root)

    if not candidates:
        raise FileNotFoundError(
            f"Could not find drive root with LiDAR data under: {base_dir}"
        )

    candidates.sort(key=lambda item: len(item.parts))
    LOGGER.debug("Discovered drive roots: %s", candidates)
    return candidates[0]


def resolve_lidar_paths(drive_root: Path) -> Tuple[Path, Path]:
    """Resolve LiDAR frame directory and timestamps file."""
    candidates = [
        (drive_root / "velodyne_points" / "data", drive_root / "velodyne_points" / "timestamps.txt"),
        (drive_root / "velodyne" / "data", drive_root / "velodyne" / "timestamps.txt"),
        (drive_root / "velodyne", drive_root / "velodyne" / "timestamps.txt"),
    ]

    for data_dir, timestamps_path in candidates:
        if data_dir.is_dir():
            if not timestamps_path.exists():
                raise FileNotFoundError(f"LiDAR timestamps not found: {timestamps_path}")
            return data_dir, timestamps_path

    raise FileNotFoundError(f"Could not resolve LiDAR directory under: {drive_root}")


def load_timestamps(timestamps_path: Path) -> List[str]:
    """Load per-frame timestamps from KITTI timestamps file."""
    with timestamps_path.open("r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def sorted_lidar_files(data_dir: Path) -> List[Path]:
    """Return LiDAR frame files sorted by numeric frame index."""
    files = list(data_dir.glob("*.bin"))
    files.sort(key=lambda path: int(path.stem))
    return files


def compute_robust_nearest_distance(frame_path: Path) -> float:
    """Compute 5th percentile distance from valid forward LiDAR points."""
    points = np.fromfile(frame_path, dtype=np.float32)
    if points.size < 4:
        return float("nan")

    if points.size % 4 != 0:
        LOGGER.warning("Unexpected LiDAR frame shape in %s. Truncating tail values.", frame_path)
        points = points[: points.size - (points.size % 4)]

    points = points.reshape((-1, 4))
    xyz = points[:, :3]
    ranges = np.linalg.norm(xyz, axis=1)
    valid = np.isfinite(ranges) & (xyz[:, 0] > 0.0)

    if not np.any(valid):
        return float("nan")

    return float(np.percentile(ranges[valid], 5.0))


def build_rows(lidar_files: Iterable[Path], timestamps: List[str]) -> List[Dict[str, object]]:
    """Build per-frame LiDAR distance rows aligned with timestamps."""
    rows: List[Dict[str, object]] = []
    dropped_frames = 0
    no_valid_points = 0

    for frame_file in lidar_files:
        try:
            frame_idx = int(frame_file.stem)
        except ValueError:
            LOGGER.warning("Skipping non-numeric LiDAR file name: %s", frame_file.name)
            dropped_frames += 1
            continue

        if frame_idx >= len(timestamps):
            LOGGER.warning(
                "Skipping frame %s: timestamp index out of range (len=%d)",
                frame_file.name,
                len(timestamps),
            )
            dropped_frames += 1
            continue

        distance_m = compute_robust_nearest_distance(frame_file)
        if np.isnan(distance_m):
            no_valid_points += 1
            LOGGER.warning("No valid forward points in frame: %s", frame_file.name)

        rows.append(
            {
                "time": timestamps[frame_idx],
                "distance_m": None if np.isnan(distance_m) else distance_m,
            }
        )

    if dropped_frames:
        LOGGER.warning("Dropped %d frame(s) during LiDAR CSV creation.", dropped_frames)
    if no_valid_points:
        LOGGER.warning("Found %d frame(s) without valid forward points.", no_valid_points)
    return rows


def write_csv(output_path: Path, rows: List[Dict[str, object]]) -> None:
    """Write LiDAR rows to CSV with required output schema."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["time", "distance_m"])
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Convert KITTI LiDAR data to CSV.")
    parser.add_argument(
        "--drive-root",
        default="kitti_raw/extracted/2011_09_26_drive_0070_sync",
        help="Base directory containing a KITTI drive root.",
    )
    parser.add_argument(
        "--output",
        default="data/lidar_data.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for LiDAR CSV generation."""
    args = parse_args()
    configure_logging(args.verbose)

    drive_root = find_drive_root(Path(args.drive_root))
    lidar_data_dir, timestamps_path = resolve_lidar_paths(drive_root)

    LOGGER.info("Using drive root: %s", drive_root)
    LOGGER.info("Using LiDAR directory: %s", lidar_data_dir)

    timestamps = load_timestamps(timestamps_path)
    lidar_files = sorted_lidar_files(lidar_data_dir)

    if not lidar_files:
        raise FileNotFoundError(f"No LiDAR frames found in: {lidar_data_dir}")

    if len(lidar_files) != len(timestamps):
        LOGGER.warning(
            "Frame count mismatch: %d LiDAR files vs %d timestamps.",
            len(lidar_files),
            len(timestamps),
        )

    rows = build_rows(lidar_files, timestamps)
    write_csv(Path(args.output), rows)
    LOGGER.info("Created %s with %d rows.", args.output, len(rows))


if __name__ == "__main__":
    main()
