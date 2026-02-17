"""Flask backend for the AutoSense dashboard."""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from flask import Flask, jsonify, send_from_directory


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
LOGGER = logging.getLogger("autosense_backend")

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
FRONTEND_DIR = ROOT_DIR / "frontend"
PROCESSED_IMAGE_DIR = DATA_DIR / "processed_images"
KITTI_EXTRACTED_DIR = ROOT_DIR / "kitti_raw" / "extracted"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

app = Flask(__name__)


@app.after_request
def add_cors_headers(response: Any) -> Any:
    """Add permissive CORS headers for dashboard API usage."""
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type,Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET,OPTIONS"
    return response


def file_mtime(path: Path) -> float:
    """Return file modification time for cache keying."""
    return path.stat().st_mtime


@lru_cache(maxsize=64)
def read_csv_cached(path_str: str, mtime: float) -> pd.DataFrame:
    """Read a CSV file and cache by path and mtime."""
    _ = mtime
    return pd.read_csv(path_str)


@lru_cache(maxsize=64)
def read_json_cached(path_str: str, mtime: float) -> Dict[str, Any]:
    """Read a JSON file and cache by path and mtime."""
    _ = mtime
    with Path(path_str).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_csv(path: Path) -> Optional[pd.DataFrame]:
    """Load a CSV with mtime-aware caching, returning None when absent/invalid."""
    if not path.exists():
        return None
    try:
        frame = read_csv_cached(str(path.resolve()), file_mtime(path))
        return frame.copy()
    except Exception as exc:  # pylint: disable=broad-except
        LOGGER.warning("Could not load CSV %s: %s", path, exc)
        return None


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    """Load a JSON with mtime-aware caching, returning None when absent/invalid."""
    if not path.exists():
        return None
    try:
        data = read_json_cached(str(path.resolve()), file_mtime(path))
        return dict(data)
    except Exception as exc:  # pylint: disable=broad-except
        LOGGER.warning("Could not load JSON %s: %s", path, exc)
        return None


def is_supported_image(filename: str) -> bool:
    """Validate a filename and allow only known image extensions."""
    normalized = Path(filename).name
    if normalized != filename:
        return False
    return Path(normalized).suffix.lower() in IMAGE_EXTENSIONS


@lru_cache(maxsize=1)
def discover_raw_image_dir() -> Optional[Path]:
    """Discover the first KITTI raw camera directory that contains image frames."""
    if not KITTI_EXTRACTED_DIR.exists():
        return None

    candidates = sorted(
        path for path in KITTI_EXTRACTED_DIR.rglob("image_02/data") if path.is_dir()
    )
    return candidates[0] if candidates else None


def list_image_files(directory: Optional[Path]) -> List[str]:
    """List image filenames from a directory, sorted lexicographically."""
    if directory is None or not directory.exists():
        return []
    return sorted(
        file.name
        for file in directory.iterdir()
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    )


def warning_response(key: str, message: str) -> Dict[str, Any]:
    """Return a standard empty payload with warning message."""
    return {key: [], "warning": message}


def safe_float(value: Any) -> Optional[float]:
    """Convert value to float safely for JSON serialization."""
    try:
        if pd.isna(value):
            return None
        return float(value)
    except Exception:  # pylint: disable=broad-except
        return None


def health_status_from_ratios(missing_ratio: float, anomaly_ratio: float) -> str:
    """Map missing/anomaly ratios to health status labels."""
    if missing_ratio > 0.20 or anomaly_ratio > 0.15:
        return "faulty"
    if missing_ratio > 0.05 or anomaly_ratio > 0.05:
        return "degraded"
    return "healthy"


def health_score(status: str) -> int:
    """Map status label to integer score for charting."""
    return {"healthy": 2, "degraded": 1, "faulty": 0}.get(status, 0)


def compute_gps_health(gps: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """Compute GPS sensor health using missing data and drift/jump checks."""
    if gps is None:
        return {
            "sensor": "GPS",
            "status": "faulty",
            "score": 0,
            "details": {"reason": "gps_data.csv not found."},
        }

    required = {"time", "latitude", "longitude", "speed_mps"}
    if not required.issubset(gps.columns):
        return {
            "sensor": "GPS",
            "status": "faulty",
            "score": 0,
            "details": {"reason": "gps_data.csv missing required columns."},
        }

    frame = gps[["time", "latitude", "longitude", "speed_mps"]].copy()
    frame["time"] = pd.to_datetime(frame["time"], errors="coerce")
    missing_ratio = float(frame[["time", "latitude", "longitude", "speed_mps"]].isna().mean().mean())
    frame = frame.dropna(subset=["time", "latitude", "longitude"]).sort_values("time")

    if len(frame) < 2:
        status = health_status_from_ratios(missing_ratio, 1.0 if len(frame) == 0 else 0.0)
        return {
            "sensor": "GPS",
            "status": status,
            "score": health_score(status),
            "details": {
                "missing_ratio": missing_ratio,
                "jump_ratio": 0.0,
                "rows": int(len(frame)),
            },
        }

    lat_rad = np.radians(frame["latitude"].to_numpy(dtype=float))
    lon_rad = np.radians(frame["longitude"].to_numpy(dtype=float))
    dlat = np.diff(lat_rad, prepend=lat_rad[0])
    dlon = np.diff(lon_rad, prepend=lon_rad[0])
    avg_lat = (lat_rad + np.roll(lat_rad, 1)) / 2.0
    avg_lat[0] = lat_rad[0]

    earth_radius_m = 6371000.0
    step_distance = earth_radius_m * np.sqrt((dlat ** 2) + ((np.cos(avg_lat) * dlon) ** 2))

    dt = frame["time"].diff().dt.total_seconds().to_numpy(dtype=float)
    dt[0] = np.nan
    step_speed = np.divide(
        step_distance,
        dt,
        out=np.full_like(step_distance, np.nan, dtype=float),
        where=np.isfinite(dt) & (dt > 0),
    )

    jump_flags = (step_distance > 25.0) | (step_speed > 80.0)
    jump_flags[0] = False
    jump_ratio = float(np.nanmean(jump_flags.astype(float))) if len(jump_flags) else 0.0

    status = health_status_from_ratios(missing_ratio, jump_ratio)
    return {
        "sensor": "GPS",
        "status": status,
        "score": health_score(status),
        "details": {
            "missing_ratio": missing_ratio,
            "jump_ratio": jump_ratio,
            "rows": int(len(frame)),
        },
    }


def compute_imu_health(imu: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """Compute IMU health based on missing values and motion spikes."""
    if imu is None:
        return {
            "sensor": "IMU",
            "status": "faulty",
            "score": 0,
            "details": {"reason": "imu_data.csv not found."},
        }

    required = {"time", "ax", "ay", "az", "wx", "wy", "wz"}
    if not required.issubset(imu.columns):
        return {
            "sensor": "IMU",
            "status": "faulty",
            "score": 0,
            "details": {"reason": "imu_data.csv missing required columns."},
        }

    frame = imu[["time", "ax", "ay", "az", "wx", "wy", "wz"]].copy()
    frame["time"] = pd.to_datetime(frame["time"], errors="coerce")
    missing_ratio = float(frame.isna().mean().mean())
    frame = frame.dropna(subset=["ax", "ay", "az", "wx", "wy", "wz"])

    if frame.empty:
        return {
            "sensor": "IMU",
            "status": "faulty",
            "score": 0,
            "details": {
                "missing_ratio": missing_ratio,
                "spike_ratio": 1.0,
                "rows": 0,
            },
        }

    accel_mag = np.sqrt(frame["ax"] ** 2 + frame["ay"] ** 2 + frame["az"] ** 2)
    gyro_mag = np.sqrt(frame["wx"] ** 2 + frame["wy"] ** 2 + frame["wz"] ** 2)
    spike_flags = (accel_mag > 20.0) | (gyro_mag > 2.0)
    spike_ratio = float(spike_flags.mean())

    status = health_status_from_ratios(missing_ratio, spike_ratio)
    return {
        "sensor": "IMU",
        "status": status,
        "score": health_score(status),
        "details": {
            "missing_ratio": missing_ratio,
            "spike_ratio": spike_ratio,
            "rows": int(len(frame)),
        },
    }


def compute_lidar_health(lidar: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """Compute LiDAR health using missing values and distance outliers."""
    if lidar is None:
        return {
            "sensor": "LiDAR",
            "status": "faulty",
            "score": 0,
            "details": {"reason": "lidar_data.csv not found."},
        }

    required = {"time", "distance_m"}
    if not required.issubset(lidar.columns):
        return {
            "sensor": "LiDAR",
            "status": "faulty",
            "score": 0,
            "details": {"reason": "lidar_data.csv missing required columns."},
        }

    frame = lidar[["time", "distance_m"]].copy()
    frame["time"] = pd.to_datetime(frame["time"], errors="coerce")
    missing_ratio = float(frame.isna().mean().mean())
    distances = frame["distance_m"].dropna().astype(float)

    if distances.empty:
        return {
            "sensor": "LiDAR",
            "status": "faulty",
            "score": 0,
            "details": {
                "missing_ratio": missing_ratio,
                "outlier_ratio": 1.0,
                "rows": 0,
            },
        }

    outlier_ratio = float(((distances < 1.0) | (distances > 80.0)).mean())
    status = health_status_from_ratios(missing_ratio, outlier_ratio)
    return {
        "sensor": "LiDAR",
        "status": status,
        "score": health_score(status),
        "details": {
            "missing_ratio": missing_ratio,
            "outlier_ratio": outlier_ratio,
            "rows": int(len(distances)),
        },
    }


@app.route("/")
def index() -> Any:
    """Serve dashboard frontend."""
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/fusion_images/raw/<path:filename>")
def fusion_raw_image(filename: str) -> Any:
    """Serve a raw KITTI camera frame by filename."""
    if not is_supported_image(filename):
        return jsonify({"error": "Invalid image filename."}), 400

    raw_dir = discover_raw_image_dir()
    if raw_dir is None:
        return jsonify({"error": "Raw image directory not found."}), 404
    return send_from_directory(str(raw_dir), filename)


@app.route("/fusion_images/processed/<path:filename>")
def fusion_processed_image(filename: str) -> Any:
    """Serve a processed image frame by filename."""
    if not is_supported_image(filename):
        return jsonify({"error": "Invalid image filename."}), 400
    if not PROCESSED_IMAGE_DIR.exists():
        return jsonify({"error": "Processed image directory not found."}), 404
    return send_from_directory(str(PROCESSED_IMAGE_DIR), filename)


@app.route("/fusion_image_compare")
def fusion_image_compare() -> Any:
    """Return before/after image URLs for a shared raw vs processed frame."""
    raw_dir = discover_raw_image_dir()
    raw_files = list_image_files(raw_dir)
    processed_files = list_image_files(PROCESSED_IMAGE_DIR)
    common_files = sorted(set(raw_files).intersection(processed_files))
    warnings: List[str] = []

    if common_files:
        selected = common_files[len(common_files) // 2]
        return jsonify(
            {
                "frame": selected,
                "before_url": f"/fusion_images/raw/{selected}",
                "after_url": f"/fusion_images/processed/{selected}",
                "count": len(common_files),
                "warnings": warnings,
            }
        )

    before_url = None
    after_url = None
    selected = None

    if raw_files:
        selected = raw_files[len(raw_files) // 2]
        before_url = f"/fusion_images/raw/{selected}"
    else:
        warnings.append("Raw camera images not found.")

    if processed_files:
        selected = selected or processed_files[len(processed_files) // 2]
        after_url = f"/fusion_images/processed/{selected}"
    else:
        warnings.append("Processed images not found.")

    if raw_files and processed_files and not common_files:
        warnings.append("Raw and processed images do not share frame filenames.")

    return jsonify(
        {
            "frame": selected,
            "before_url": before_url,
            "after_url": after_url,
            "count": 0,
            "warnings": warnings,
        }
    )


@app.route("/trajectory")
def trajectory() -> Any:
    """Return trajectory data for charting."""
    frame = load_csv(DATA_DIR / "fused_lstm_output.csv")
    if frame is None:
        return jsonify(warning_response("trajectory", "fused_lstm_output.csv not found."))

    required = ["time", "latitude", "longitude"]
    if not set(required).issubset(frame.columns):
        return jsonify(
            warning_response(
                "trajectory",
                "fused_lstm_output.csv is missing required columns.",
            )
        )

    clean = frame[required].dropna()
    records = clean.to_dict("records")
    return jsonify({"trajectory": records, "count": len(records)})


@app.route("/motion")
def motion() -> Any:
    """Return speed and radar velocity profiles."""
    frame = load_csv(DATA_DIR / "fused_final_output.csv")
    if frame is None:
        return jsonify(warning_response("motion", "fused_final_output.csv not found."))

    required = {"time", "speed_smooth", "object_velocity", "distance_m"}
    if not required.issubset(frame.columns):
        return jsonify(
            warning_response(
                "motion",
                "fused_final_output.csv is missing required columns.",
            )
        )

    clean = frame[["time", "speed_smooth", "object_velocity", "distance_m"]].dropna(subset=["time"])
    return jsonify({"motion": clean.to_dict("records"), "count": int(len(clean))})


@app.route("/confidence")
def confidence() -> Any:
    """Return confidence-over-time values."""
    frame = load_csv(DATA_DIR / "fused_final_output.csv")
    if frame is None:
        return jsonify(warning_response("confidence", "fused_final_output.csv not found."))

    required = {"time", "confidence"}
    if not required.issubset(frame.columns):
        return jsonify(
            warning_response(
                "confidence",
                "fused_final_output.csv is missing required columns.",
            )
        )

    clean = frame[["time", "confidence"]].dropna(subset=["time"])
    return jsonify({"confidence": clean.to_dict("records"), "count": int(len(clean))})


@app.route("/accuracy")
def accuracy() -> Any:
    """Return evaluation metrics JSON."""
    metrics = load_json(DATA_DIR / "metrics.json")
    if metrics is None:
        return jsonify(
            {
                "before": None,
                "after": None,
                "delta": None,
                "warnings": ["metrics.json not found."],
            }
        )
    return jsonify(metrics)


@app.route("/anomalies")
def anomalies() -> Any:
    """Return anomaly detection JSON."""
    data = load_json(DATA_DIR / "anomalies.json")
    if data is None:
        return jsonify(
            {
                "summary": {
                    "total_frames": 0,
                    "anomalies_detected": 0,
                    "anomaly_rate": 0.0,
                    "by_rule": {},
                },
                "anomalies": [],
                "warnings": ["anomalies.json not found."],
            }
        )
    return jsonify(data)


@app.route("/summary")
def summary() -> Any:
    """Return high-level summary metrics for dashboard cards."""
    warnings = []
    summary_payload: Dict[str, Any] = {}

    fused = load_csv(DATA_DIR / "fused_final_output.csv")
    if fused is None:
        warnings.append("fused_final_output.csv not found.")
    else:
        summary_payload["frame_count"] = int(len(fused))
        if "confidence" in fused.columns:
            summary_payload["avg_confidence"] = safe_float(fused["confidence"].mean())
        if "speed_smooth" in fused.columns:
            summary_payload["max_speed_mps"] = safe_float(fused["speed_smooth"].max())
            summary_payload["avg_speed_mps"] = safe_float(fused["speed_smooth"].mean())
        if "distance_m" in fused.columns:
            summary_payload["min_distance_m"] = safe_float(fused["distance_m"].min())
            summary_payload["avg_distance_m"] = safe_float(fused["distance_m"].mean())

    metrics = load_json(DATA_DIR / "metrics.json")
    if metrics is None:
        warnings.append("metrics.json not found.")
    else:
        before = metrics.get("before") if isinstance(metrics.get("before"), dict) else None
        after = metrics.get("after") if isinstance(metrics.get("after"), dict) else None
        summary_payload["accuracy_before"] = safe_float(before.get("accuracy")) if before else None
        summary_payload["accuracy_after"] = safe_float(after.get("accuracy")) if after else None

    anomaly_data = load_json(DATA_DIR / "anomalies.json")
    if anomaly_data is None:
        warnings.append("anomalies.json not found.")
    else:
        anomaly_summary = anomaly_data.get("summary", {})
        summary_payload["anomalies_detected"] = anomaly_summary.get("anomalies_detected")
        summary_payload["anomaly_rate"] = anomaly_summary.get("anomaly_rate")

    return jsonify({"summary": summary_payload, "warnings": warnings})


@app.route("/sensor_health")
def sensor_health() -> Any:
    """Return per-sensor health states based on data quality thresholds."""
    gps = load_csv(DATA_DIR / "gps_data.csv")
    imu = load_csv(DATA_DIR / "imu_data.csv")
    lidar = load_csv(DATA_DIR / "lidar_data.csv")

    sensors = [
        compute_gps_health(gps),
        compute_imu_health(imu),
        compute_lidar_health(lidar),
    ]
    overall_score = min(sensor["score"] for sensor in sensors) if sensors else 0
    overall = {2: "healthy", 1: "degraded", 0: "faulty"}.get(overall_score, "faulty")

    return jsonify(
        {
            "sensors": sensors,
            "overall": overall,
            "count": len(sensors),
        }
    )


@app.route("/anomaly_timeline")
def anomaly_timeline() -> Any:
    """Aggregate anomaly counts over time for timeline visualization."""
    anomaly_data = load_json(DATA_DIR / "anomalies.json")
    if anomaly_data is None:
        return jsonify(
            {
                "times": [],
                "timeline": [],
                "rule_series": {},
                "warnings": ["anomalies.json not found."],
            }
        )

    anomalies = anomaly_data.get("anomalies", [])
    if not isinstance(anomalies, list) or not anomalies:
        return jsonify({"times": [], "timeline": [], "rule_series": {}, "count": 0})

    frame = pd.DataFrame(anomalies)
    if "time" not in frame.columns:
        return jsonify(
            {
                "times": [],
                "timeline": [],
                "rule_series": {},
                "warnings": ["Anomaly records are missing 'time' field."],
            }
        )

    frame["time"] = pd.to_datetime(frame["time"], errors="coerce")
    frame = frame.dropna(subset=["time"])
    if frame.empty:
        return jsonify(
            {
                "times": [],
                "timeline": [],
                "rule_series": {},
                "warnings": ["No valid anomaly timestamps found."],
            }
        )

    frame["bucket"] = frame["time"].dt.floor("s")
    total_counts = frame.groupby("bucket").size().sort_index()
    times = [timestamp.strftime("%Y-%m-%d %H:%M:%S") for timestamp in total_counts.index]
    timeline = [
        {"time": timestamp, "count": int(count)}
        for timestamp, count in zip(times, total_counts.tolist())
    ]

    rule_series: Dict[str, List[int]] = {}
    if "violated_rules" in frame.columns:
        exploded = frame[["bucket", "violated_rules"]].explode("violated_rules")
        exploded = exploded.dropna(subset=["violated_rules"])
        if not exploded.empty:
            grouped = (
                exploded.groupby(["bucket", "violated_rules"])
                .size()
                .unstack(fill_value=0)
                .reindex(total_counts.index, fill_value=0)
            )
            for rule_name in grouped.columns:
                rule_series[str(rule_name)] = [int(value) for value in grouped[rule_name].tolist()]

    return jsonify(
        {
            "times": times,
            "timeline": timeline,
            "rule_series": rule_series,
            "count": len(timeline),
        }
    )


@app.route("/motion_comparison")
def motion_comparison() -> Any:
    """Return raw GPS speed vs smoothed speed for direct comparison."""
    gps = load_csv(DATA_DIR / "gps_data.csv")
    fused = load_csv(DATA_DIR / "fused_lstm_output.csv")

    if gps is None or fused is None:
        return jsonify(
            {
                "comparison": [],
                "warnings": ["gps_data.csv or fused_lstm_output.csv not found."],
            }
        )

    required_gps = {"time", "speed_mps"}
    required_fused = {"time", "speed_smooth"}
    if not required_gps.issubset(gps.columns) or not required_fused.issubset(fused.columns):
        return jsonify(
            {
                "comparison": [],
                "warnings": ["Input CSVs missing required speed columns."],
            }
        )

    gps_frame = gps[["time", "speed_mps"]].copy()
    fused_frame = fused[["time", "speed_smooth"]].copy()
    gps_frame["time"] = pd.to_datetime(gps_frame["time"], errors="coerce")
    fused_frame["time"] = pd.to_datetime(fused_frame["time"], errors="coerce")
    gps_frame = gps_frame.dropna(subset=["time"]).sort_values("time")
    fused_frame = fused_frame.dropna(subset=["time"]).sort_values("time")

    if gps_frame.empty or fused_frame.empty:
        return jsonify({"comparison": [], "warnings": ["No valid timestamps for motion comparison."]})

    merged = pd.merge_asof(
        gps_frame,
        fused_frame,
        on="time",
        direction="nearest",
        tolerance=pd.Timedelta(milliseconds=150),
    )
    merged = merged.dropna(subset=["speed_mps", "speed_smooth"])
    merged["time"] = merged["time"].dt.strftime("%Y-%m-%d %H:%M:%S.%f")

    return jsonify(
        {
            "comparison": merged.rename(
                columns={"speed_mps": "raw_speed", "speed_smooth": "smoothed_speed"}
            ).to_dict("records"),
            "count": int(len(merged)),
        }
    )


@app.route("/correlation_data")
def correlation_data() -> Any:
    """Return scatter datasets for confidence-speed and confidence-distance analysis."""
    fused = load_csv(DATA_DIR / "fused_final_output.csv")
    if fused is None:
        return jsonify(
            {
                "confidence_vs_speed": [],
                "confidence_vs_distance": [],
                "warnings": ["fused_final_output.csv not found."],
            }
        )

    required = {"time", "speed_smooth", "distance_m", "confidence"}
    if not required.issubset(fused.columns):
        return jsonify(
            {
                "confidence_vs_speed": [],
                "confidence_vs_distance": [],
                "warnings": ["fused_final_output.csv missing required columns."],
            }
        )

    clean = fused[["time", "speed_smooth", "distance_m", "confidence"]].dropna()
    if clean.empty:
        return jsonify({"confidence_vs_speed": [], "confidence_vs_distance": [], "count": 0})

    speed_points = [
        {
            "x": float(row.speed_smooth),
            "y": float(row.confidence),
            "time": str(row.time),
        }
        for row in clean.itertuples(index=False)
    ]
    distance_points = [
        {
            "x": float(row.distance_m),
            "y": float(row.confidence),
            "time": str(row.time),
        }
        for row in clean.itertuples(index=False)
    ]

    return jsonify(
        {
            "confidence_vs_speed": speed_points,
            "confidence_vs_distance": distance_points,
            "count": int(len(clean)),
        }
    )


@app.route("/trajectory_animation")
def trajectory_animation() -> Any:
    """Return ordered trajectory points for temporal animation."""
    frame = load_csv(DATA_DIR / "fused_lstm_output.csv")
    if frame is None:
        return jsonify(warning_response("trajectory", "fused_lstm_output.csv not found."))

    required = {"time", "latitude", "longitude"}
    if not required.issubset(frame.columns):
        return jsonify(
            {
                "trajectory": [],
                "warnings": ["fused_lstm_output.csv missing required columns."],
            }
        )

    clean = frame[["time", "latitude", "longitude"]].dropna()
    records = [
        {
            "time": str(row.time),
            "lat": float(row.latitude),
            "lon": float(row.longitude),
        }
        for row in clean.itertuples(index=False)
    ]
    return jsonify({"trajectory": records, "count": int(len(records))})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
