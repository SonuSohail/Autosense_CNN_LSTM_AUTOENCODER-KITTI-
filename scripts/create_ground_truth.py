"""Create frame-level ground-truth labels for AutoSense.

Priority:
1) Use KITTI detection labels from `data_object_label_2` if available.
2) Fallback to `tracklet_labels.xml` (from extracted files or tracklets ZIP).

Output schema: `image_name,label` where label is `vehicle` or `non_vehicle`.
"""

from __future__ import annotations

import argparse
import csv
import logging
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set
from xml.etree import ElementTree as ET


LOGGER = logging.getLogger("create_ground_truth")
VEHICLE_CLASSES = {"car", "van", "truck", "tram", "misc"}


def configure_logging(verbose: bool) -> None:
    """Configure console logging for the script."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s [%(levelname)s] %(message)s")


def is_vehicle_label(raw_label: str) -> bool:
    """Return True when a class label should be treated as vehicle."""
    return raw_label.strip().lower() in VEHICLE_CLASSES


def find_drive_root(base_dir: Path) -> Path:
    """Find the KITTI drive root that contains image_00 data."""
    base_dir = base_dir.resolve()
    if (base_dir / "image_00" / "data").is_dir():
        return base_dir

    candidates: List[Path] = []
    for image_dir in base_dir.rglob("image_00"):
        root = image_dir.parent
        if (image_dir / "data").is_dir():
            candidates.append(root)

    if not candidates:
        raise FileNotFoundError(
            f"Could not find drive root with image_00/data under: {base_dir}"
        )

    candidates.sort(key=lambda item: len(item.parts))
    LOGGER.debug("Discovered drive roots: %s", candidates)
    return candidates[0]


def sorted_image_files(image_data_dir: Path) -> List[Path]:
    """Return image files sorted by numeric frame index."""
    files = list(image_data_dir.glob("*.png"))
    files.sort(key=lambda path: int(path.stem))
    return files


def resolve_label2_dir(label2_base: Path) -> Optional[Path]:
    """Resolve a `label_2` directory from different common roots."""
    label2_base = label2_base.resolve()
    candidates = [
        label2_base,
        label2_base / "label_2",
        label2_base / "training" / "label_2",
    ]
    for candidate in candidates:
        if candidate.is_dir() and candidate.name == "label_2":
            return candidate

    if label2_base.is_dir():
        for candidate in label2_base.rglob("label_2"):
            if candidate.is_dir():
                return candidate
    return None


def labels_from_label2(label2_dir: Path, image_files: Iterable[Path]) -> Dict[str, str]:
    """Build binary labels from KITTI detection label_2 files."""
    labels: Dict[str, str] = {}
    missing_label_files = 0

    for image_path in image_files:
        label_file = label2_dir / f"{image_path.stem}.txt"
        frame_label = "non_vehicle"

        if label_file.exists():
            try:
                for line in label_file.read_text(encoding="utf-8").splitlines():
                    tokens = line.strip().split()
                    if tokens and is_vehicle_label(tokens[0]):
                        frame_label = "vehicle"
                        break
            except Exception as exc:  # pylint: disable=broad-except
                LOGGER.warning("Could not parse label file %s: %s", label_file, exc)
        else:
            missing_label_files += 1

        labels[image_path.name] = frame_label

    if missing_label_files:
        LOGGER.warning(
            "Missing %d label_2 files. Those frames default to 'non_vehicle'.",
            missing_label_files,
        )
    return labels


def find_tracklet_xml(extracted_search_root: Path) -> Optional[Path]:
    """Search for extracted `tracklet_labels.xml` starting from a root."""
    search_roots = [extracted_search_root.resolve()]
    search_roots.extend(list(extracted_search_root.resolve().parents[:3]))

    seen: Set[Path] = set()
    for root in search_roots:
        if root in seen or not root.exists() or not root.is_dir():
            continue
        seen.add(root)
        for candidate in root.rglob("tracklet_labels.xml"):
            if candidate.is_file():
                return candidate
    return None


def load_tracklet_xml(extracted_search_root: Path, tracklets_zip_path: Path) -> ET.Element:
    """Load tracklet XML from extracted files, or fallback to ZIP file."""
    extracted_xml = find_tracklet_xml(extracted_search_root)
    if extracted_xml:
        LOGGER.info("Using extracted tracklet XML: %s", extracted_xml)
        return ET.parse(extracted_xml).getroot()

    if not tracklets_zip_path.exists():
        raise FileNotFoundError(
            f"tracklet_labels.xml not found in extracted data and ZIP missing: {tracklets_zip_path}"
        )

    with zipfile.ZipFile(tracklets_zip_path, "r") as archive:
        xml_members = [name for name in archive.namelist() if name.endswith("tracklet_labels.xml")]
        if not xml_members:
            raise FileNotFoundError(
                f"No tracklet_labels.xml found inside ZIP: {tracklets_zip_path}"
            )
        with archive.open(xml_members[0]) as xml_handle:
            xml_content = xml_handle.read()
            LOGGER.info("Using tracklet XML from ZIP: %s (%s)", tracklets_zip_path, xml_members[0])
            return ET.fromstring(xml_content)


def parse_tracklet_vehicle_frames(xml_root: ET.Element) -> Set[int]:
    """Extract frame indices that contain vehicle-like tracklets."""
    tracklets_node = xml_root.find("tracklets")
    if tracklets_node is None and xml_root.tag == "tracklets":
        tracklets_node = xml_root
    if tracklets_node is None:
        raise ValueError("Could not locate <tracklets> node in tracklet XML.")

    vehicle_frames: Set[int] = set()
    for tracklet in tracklets_node.findall("item"):
        object_type = (tracklet.findtext("objectType") or "").strip()
        if not is_vehicle_label(object_type):
            continue

        first_frame_raw = tracklet.findtext("first_frame")
        if first_frame_raw is None:
            continue
        try:
            first_frame = int(first_frame_raw)
        except ValueError:
            LOGGER.warning("Invalid first_frame value '%s' in tracklet.", first_frame_raw)
            continue

        poses = tracklet.find("poses")
        if poses is None:
            continue
        pose_items = poses.findall("item")

        for offset, _ in enumerate(pose_items):
            vehicle_frames.add(first_frame + offset)

    return vehicle_frames


def labels_from_tracklets(image_files: Iterable[Path], vehicle_frames: Set[int]) -> Dict[str, str]:
    """Build binary labels from vehicle frame indices extracted from tracklets."""
    labels: Dict[str, str] = {}
    for image_path in image_files:
        try:
            frame_idx = int(image_path.stem)
        except ValueError:
            LOGGER.warning("Non-numeric image frame name encountered: %s", image_path.name)
            frame_idx = -1
        labels[image_path.name] = "vehicle" if frame_idx in vehicle_frames else "non_vehicle"
    return labels


def write_ground_truth(output_path: Path, image_files: Iterable[Path], labels: Dict[str, str]) -> None:
    """Write final ground-truth CSV with one row per image frame."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_name", "label"])
        writer.writeheader()
        for image_path in image_files:
            writer.writerow(
                {
                    "image_name": image_path.name,
                    "label": labels.get(image_path.name, "non_vehicle"),
                }
            )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Create AutoSense ground truth labels CSV.")
    parser.add_argument(
        "--drive-root",
        default="kitti_raw/extracted/2011_09_26_drive_0070_sync",
        help="Base directory containing a KITTI drive root.",
    )
    parser.add_argument(
        "--label2-dir",
        default="kitti_raw/data_object_label_2",
        help="Path to KITTI detection labels root or label_2 directory.",
    )
    parser.add_argument(
        "--tracklets-zip",
        default="kitti_raw/zips/2011_09_26_drive_0070_tracklets.zip",
        help="Tracklets ZIP path for fallback XML parsing.",
    )
    parser.add_argument(
        "--output",
        default="data/ground_truth.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for ground-truth creation."""
    args = parse_args()
    configure_logging(args.verbose)

    drive_root = find_drive_root(Path(args.drive_root))
    image_data_dir = drive_root / "image_00" / "data"
    image_files = sorted_image_files(image_data_dir)
    if not image_files:
        raise FileNotFoundError(f"No image files found in: {image_data_dir}")

    label2_dir = resolve_label2_dir(Path(args.label2_dir))
    output_path = Path(args.output)

    if label2_dir:
        LOGGER.info("Using detection labels from: %s", label2_dir)
        labels = labels_from_label2(label2_dir, image_files)
    else:
        LOGGER.warning(
            "Detection labels not found at %s. Falling back to tracklet labels.",
            args.label2_dir,
        )
        xml_root = load_tracklet_xml(Path(args.drive_root), Path(args.tracklets_zip))
        vehicle_frames = parse_tracklet_vehicle_frames(xml_root)
        labels = labels_from_tracklets(image_files, vehicle_frames)

    write_ground_truth(output_path, image_files, labels)
    LOGGER.info("Created %s with %d rows.", output_path, len(image_files))


if __name__ == "__main__":
    main()
