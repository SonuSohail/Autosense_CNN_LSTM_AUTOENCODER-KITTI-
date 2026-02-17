"""Convert KITTI OXTS IMU data into a CSV file.

This script reads `oxts/timestamps.txt` plus `oxts/data/*.txt` and writes:
`time,ax,ay,az,wx,wy,wz`.
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from typing import Dict, Iterable, List


LOGGER = logging.getLogger("kitti_imu_to_csv")


def configure_logging(verbose: bool) -> None:
    """Configure console logging for the script."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s [%(levelname)s] %(message)s")


def find_drive_root(base_dir: Path) -> Path:
    """Find the KITTI drive root that contains OXTS data."""
    base_dir = base_dir.resolve()
    direct_oxts = base_dir / "oxts" / "data"
    if direct_oxts.is_dir():
        return base_dir

    candidates: List[Path] = []
    for oxts_dir in base_dir.rglob("oxts"):
        root = oxts_dir.parent
        if (oxts_dir / "data").is_dir() and (root / "image_00").exists():
            candidates.append(root)

    if not candidates:
        raise FileNotFoundError(
            f"Could not find drive root with OXTS data under: {base_dir}"
        )

    candidates.sort(key=lambda item: len(item.parts))
    LOGGER.debug("Discovered drive roots: %s", candidates)
    return candidates[0]


def load_timestamps(timestamps_path: Path) -> List[str]:
    """Load per-frame timestamps from KITTI timestamps file."""
    if not timestamps_path.exists():
        raise FileNotFoundError(f"Timestamps file not found: {timestamps_path}")
    with timestamps_path.open("r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def sorted_oxts_files(data_dir: Path) -> List[Path]:
    """Return OXTS frame files sorted by numeric frame index."""
    files = list(data_dir.glob("*.txt"))
    files.sort(key=lambda path: int(path.stem))
    return files


def parse_imu_fields(oxts_line: str, file_path: Path) -> Dict[str, float]:
    """Parse accelerometer and angular-rate fields from one OXTS row."""
    values = oxts_line.strip().split()
    if len(values) <= 19:
        raise ValueError(f"Unexpected OXTS format in {file_path}")
    return {
        "ax": float(values[11]),
        "ay": float(values[12]),
        "az": float(values[13]),
        "wx": float(values[17]),
        "wy": float(values[18]),
        "wz": float(values[19]),
    }


def build_rows(oxts_files: Iterable[Path], timestamps: List[str]) -> List[Dict[str, object]]:
    """Build output rows aligned by frame index between files and timestamps."""
    rows: List[Dict[str, object]] = []
    dropped_frames = 0

    for frame_file in oxts_files:
        try:
            frame_idx = int(frame_file.stem)
        except ValueError:
            LOGGER.warning("Skipping non-numeric OXTS file name: %s", frame_file.name)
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

        try:
            line = frame_file.read_text(encoding="utf-8").strip()
            parsed = parse_imu_fields(line, frame_file)
        except Exception as exc:  # pylint: disable=broad-except
            LOGGER.warning("Skipping frame %s due to parse error: %s", frame_file.name, exc)
            dropped_frames += 1
            continue

        rows.append(
            {
                "time": timestamps[frame_idx],
                "ax": parsed["ax"],
                "ay": parsed["ay"],
                "az": parsed["az"],
                "wx": parsed["wx"],
                "wy": parsed["wy"],
                "wz": parsed["wz"],
            }
        )

    if dropped_frames:
        LOGGER.warning("Dropped %d frame(s) during IMU CSV creation.", dropped_frames)
    return rows


def write_csv(output_path: Path, rows: List[Dict[str, object]]) -> None:
    """Write IMU rows to CSV with required output schema."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["time", "ax", "ay", "az", "wx", "wy", "wz"],
        )
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Convert KITTI OXTS IMU data to CSV.")
    parser.add_argument(
        "--drive-root",
        default="kitti_raw/extracted/2011_09_26_drive_0070_sync",
        help="Base directory containing a KITTI drive root.",
    )
    parser.add_argument(
        "--output",
        default="data/imu_data.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for IMU CSV generation."""
    args = parse_args()
    configure_logging(args.verbose)

    drive_root = find_drive_root(Path(args.drive_root))
    oxts_dir = drive_root / "oxts"
    data_dir = oxts_dir / "data"
    timestamps_path = oxts_dir / "timestamps.txt"

    LOGGER.info("Using drive root: %s", drive_root)
    timestamps = load_timestamps(timestamps_path)
    oxts_files = sorted_oxts_files(data_dir)

    if not oxts_files:
        raise FileNotFoundError(f"No OXTS data frames found in: {data_dir}")

    if len(oxts_files) != len(timestamps):
        LOGGER.warning(
            "Frame count mismatch: %d OXTS files vs %d timestamps.",
            len(oxts_files),
            len(timestamps),
        )

    rows = build_rows(oxts_files, timestamps)
    write_csv(Path(args.output), rows)
    LOGGER.info("Created %s with %d rows.", args.output, len(rows))


if __name__ == "__main__":
    main()
