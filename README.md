# Calibration Files

This folder collects the camera calibration scripts and generated reports.

## Layout

- `scripts/`
  - `offline_eye_to_hand_calibration.py`: original reference script.
  - `joint_session_camera_calibration.py`: 2026-04-15 multi-camera joint calibration.
  - `recalibrate_top_camera_20260420.py`: 2026-04-20 top-camera recalibration using exact frame timestamps.
- `reports/`
  - `calibration_report_20260415.json`: front/top calibration report from the 2026-04-15 sessions.
  - `top_camera_calibration_report_20260420.json`: updated top-camera calibration report from `session_20260420_085239`.

## Usage

### joint_session_camera_calibration.py
This script performs a joint calibration of multiple fixed cameras against a robot base using ArUco markers. It is now parameterized to accept paths rather than having them hardcoded.

```bash
python scripts/joint_session_camera_calibration.py \
  --front-json /path/to/front/data/dataset_...json \
  --front-video /path/to/front/raw_videos/front_camera_raw.mp4 \
  --top-json /path/to/top/data/dataset_...json \
  --top-video /path/to/top/raw_videos/top_camera_raw.mp4 \
  --holdout-json /path/to/holdout/data/dataset_...json \
  --holdout-video /path/to/holdout/raw_videos/top_camera_raw.mp4 \
  --output reports/calibration_output.json
```

**Important Note on Camera Intrinsics**
The camera intrinsic parameters (`fx`, `fy`, `cx`, `cy`, `dist`) are hardcoded in `main()` inside the script. **You must modify the script** to update these intrinsic values to match the correct resolution and specifics of the cameras you are using before running the calibration.

## Notes

- The older reference scripts still use absolute paths, but `joint_session_camera_calibration.py` now supports dynamic path passing relative to your data structure.
- Re-running the scripts will write reports back into `calibration/reports/`.
