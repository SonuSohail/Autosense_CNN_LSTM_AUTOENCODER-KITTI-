# AutoSense

AutoSense is a reproducible multi-sensor fusion and motion analysis pipeline built on KITTI raw data.
It covers:
- raw KITTI conversion to CSV
- camera preprocessing and lightweight object prediction
- temporal smoothing and sensor fusion
- evaluation and anomaly detection
- Flask + Chart.js dashboard

## Repository Layout

```text
AUTOSENSE/
  kitti_raw/
    zips/
    extracted/
  data/
  scripts/
  models/
  fusion/
  backend/
  frontend/
  requirements.txt
```

## Requirements

- Python 3.10+
- KITTI raw files available under `kitti_raw/`

Install dependencies:

```bash
pip install -r requirements.txt
```

Notes:
- `Chart.js` is loaded via CDN in `frontend/index.html` (not installed with pip).

## Dataset Path Assumptions

Scripts auto-discover the actual drive root beneath the provided base path, including nested layouts such as:

`kitti_raw/extracted/2011_09_26_drive_0070_sync/2011_09_26/2011_09_26_drive_0070_sync`

Ground-truth generation logic:
- uses `data_object_label_2` when available
- otherwise falls back to `tracklet_labels.xml` (extracted or from ZIP)

## End-to-End Run Order

Run from repo root:

```bash
python scripts/kitti_gps_to_csv.py
python scripts/kitti_imu_to_csv.py
python scripts/kitti_lidar_to_csv.py
python scripts/create_ground_truth.py

python models/cnn_model.py
python models/lstm_model.py
python fusion/fusion_logic.py
python models/predict_objects.py
python models/evaluate_metrics.py
python models/anomaly_detection.py
```

Then start backend:

```bash
python backend/app.py
```

Open dashboard:

`http://127.0.0.1:5000/`

## Output Artifacts

Generated files are written under `data/`:

- `gps_data.csv`
- `imu_data.csv`
- `lidar_data.csv`
- `ground_truth.csv`
- `processed_images/`
- `cnn_preprocess_status.json`
- `fused_lstm_output.csv`
- `fused_final_output.csv`
- `before_predictions.csv`
- `after_predictions.csv`
- `metrics.json`
- `anomalies.json`

## Backend API

- `GET /` dashboard HTML
- `GET /trajectory`
- `GET /motion`
- `GET /confidence`
- `GET /accuracy`
- `GET /anomalies`
- `GET /summary`

CSV/JSON reads are cached with file-mtime-aware LRU keys for repeated requests.

## Troubleshooting

1. Missing timestamps or frame mismatch warnings
- The converters skip invalid frames and continue.
- Check `kitti_raw/extracted/.../timestamps.txt` files and frame file counts.

2. Missing detection labels
- `create_ground_truth.py` falls back to tracklets ZIP/XML.
- If both are missing, provide `data_object_label_2` or tracklets ZIP.

3. Empty dashboard panels
- Some upstream file may be missing.
- Re-run pipeline in the run order above.

4. Missing predictions during evaluation
- `evaluate_metrics.py` writes warnings and returns partial metrics instead of crashing.

5. Optional autoencoder anomalies
- Enable with:

```bash
python models/anomaly_detection.py --use-autoencoder
```
