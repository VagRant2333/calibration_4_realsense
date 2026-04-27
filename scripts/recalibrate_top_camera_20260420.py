#!/opt/anaconda3/bin/python3
"""
Recalibrate the fixed top camera from session_20260420_085239.

Key differences from the earlier 2026-04-15 run:
1. Use `video_metadata.json` frame timestamps instead of a linear frame/time map.
2. Recalibrate only the top camera with a robust single-camera optimization:
       T_base_ee_i @ T_ee_marker = T_base_top @ T_top_marker_i
3. Use the user-supplied 640x480 intrinsics for top_camera (serial
   406122071439), rather than approximating them from the earlier 1280x720 run.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares


SESSION_DIR = Path("/Volumes/VagRantDisk/session_20260420_085239")
DATASET_PATH = SESSION_DIR / "data" / "dataset_20260420_085239.json"
VIDEO_METADATA_PATH = SESSION_DIR / "video_metadata.json"
TOP_VIDEO_PATH = SESSION_DIR / "raw_videos" / "top_camera_raw.mp4"
OUTPUT_PATH = Path("/Volumes/VagRantDisk/calibration/reports/top_camera_calibration_report_20260420.json")

MARKER_SIZE_M = 0.132
MARKER_ID = 0
MARKER_DICT = cv2.aruco.DICT_6X6_1000
FRAME_SEARCH_RADIUS = 60


@dataclass
class Sample:
    sample_id: int
    matched_frame: int
    frame_time_offset_s: float
    T_base_ee: np.ndarray
    T_top_marker: np.ndarray
    pnp_reprojection_error_px: float
    marker_area_px: float


def transform_from_rt(R: np.ndarray, t: Sequence[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def invert_transform(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def quaternion_xyzw_to_rotation_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    q = q / np.linalg.norm(q)
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotation_matrix_to_quaternion_xyzw(R: np.ndarray) -> np.ndarray:
    trace = np.trace(R)
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    return q / np.linalg.norm(q)


def transform_to_jsonable(T: np.ndarray) -> Dict[str, List[List[float]]]:
    return {
        "matrix": np.asarray(T, dtype=float).round(12).tolist(),
        "translation_m": np.asarray(T[:3, 3], dtype=float).round(12).tolist(),
        "rotation_matrix": np.asarray(T[:3, :3], dtype=float).round(12).tolist(),
        "quaternion_xyzw": rotation_matrix_to_quaternion_xyzw(T[:3, :3]).round(12).tolist(),
    }


def pose_to_vector(T: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(T[:3, :3])
    return np.concatenate([rvec.reshape(3), T[:3, 3].reshape(3)])


def vector_to_pose(v: Sequence[float]) -> np.ndarray:
    rvec = np.asarray(v[:3], dtype=np.float64).reshape(3, 1)
    R, _ = cv2.Rodrigues(rvec)
    return transform_from_rt(R, np.asarray(v[3:6], dtype=np.float64))


def summarize(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "max": float(np.max(arr)),
    }


def robot_pose_from_entry(entry: Dict) -> np.ndarray:
    ee = entry["ee"]["wx250s"]
    pos = ee["position"]
    quat = ee["orientation"]
    R = quaternion_xyzw_to_rotation_matrix(quat["x"], quat["y"], quat["z"], quat["w"])
    return transform_from_rt(R, [pos["x"], pos["y"], pos["z"]])


def build_top_intrinsics_640x480() -> np.ndarray:
    # User-supplied true 640x480 intrinsics for top_camera serial 406122071439.
    return np.array(
        [
            [604.40673828125, 0.0, 331.038360595703],
            [0.0, 604.261901855469, 248.706893920898],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def nearest_index(sorted_values: Sequence[float], x: float) -> int:
    idx = bisect_left(sorted_values, x)
    candidates = []
    if idx < len(sorted_values):
        candidates.append((abs(sorted_values[idx] - x), idx))
    if idx > 0:
        candidates.append((abs(sorted_values[idx - 1] - x), idx - 1))
    candidates.sort()
    return candidates[0][1]


def detect_marker_pose(frame: np.ndarray, K: np.ndarray, D: np.ndarray, object_points: np.ndarray) -> Tuple[np.ndarray, float, float]:
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(MARKER_DICT))
    corners_list, ids, _ = detector.detectMarkers(frame)
    if ids is None or len(ids) == 0:
        raise ValueError("marker_not_found")
    ids_flat = ids.flatten()
    matches = [i for i, value in enumerate(ids_flat) if int(value) == MARKER_ID]
    if not matches:
        raise ValueError("marker_id_not_found")

    corners = np.asarray(corners_list[matches[0]], dtype=np.float64).reshape(4, 2)
    ok, rvec, tvec = cv2.solvePnP(
        object_points,
        corners,
        K,
        D,
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(
            object_points,
            corners,
            K,
            D,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    if not ok:
        raise ValueError("solvepnp_failed")

    projected, _ = cv2.projectPoints(object_points, rvec, tvec, K, D)
    reproj_error = float(np.mean(np.linalg.norm(projected.reshape(-1, 2) - corners, axis=1)))
    marker_area_px = float(abs(cv2.contourArea(corners.astype(np.float32))))
    R_top_marker, _ = cv2.Rodrigues(rvec)
    return transform_from_rt(R_top_marker, tvec.reshape(3)), reproj_error, marker_area_px


def collect_samples(K: np.ndarray, D: np.ndarray, object_points: np.ndarray) -> Tuple[List[Sample], Dict]:
    payload = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    metadata = json.loads(VIDEO_METADATA_PATH.read_text(encoding="utf-8"))
    entries = payload["data"]
    marks = [entry for entry in entries if entry.get("mark") == 1]
    frame_times = metadata["frame_timestamps"]["top_camera"]

    cap = cv2.VideoCapture(str(TOP_VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {TOP_VIDEO_PATH}")

    samples: List[Sample] = []
    misses = []
    for entry in marks:
        anchor_idx = nearest_index(frame_times, entry["t"])
        best = None
        best_sample = None
        for delta in range(-FRAME_SEARCH_RADIUS, FRAME_SEARCH_RADIUS + 1):
            frame_idx = min(len(frame_times) - 1, max(0, anchor_idx + delta))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                continue
            try:
                T_top_marker, reproj, area = detect_marker_pose(frame, K, D, object_points)
            except Exception:
                continue
            dt = frame_times[frame_idx] - entry["t"]
            score = (abs(dt), reproj, -area, abs(delta))
            if best is None or score < best:
                best = score
                best_sample = Sample(
                    sample_id=int(entry["id"]),
                    matched_frame=frame_idx,
                    frame_time_offset_s=dt,
                    T_base_ee=robot_pose_from_entry(entry),
                    T_top_marker=T_top_marker,
                    pnp_reprojection_error_px=reproj,
                    marker_area_px=area,
                )
        if best_sample is None:
            misses.append(int(entry["id"]))
            continue
        samples.append(best_sample)

    cap.release()
    return samples, {
        "total_marked_entries": len(marks),
        "matched_samples": len(samples),
        "missed_mark_ids": misses,
        "frame_time_offset_ms": summarize([abs(sample.frame_time_offset_s) * 1000.0 for sample in samples]),
        "pnp_reprojection_error_px": summarize([sample.pnp_reprojection_error_px for sample in samples]),
    }


def initial_seed(samples: Sequence[Sample]) -> Tuple[np.ndarray, np.ndarray]:
    R_gripper2base = []
    t_gripper2base = []
    R_target2cam = []
    t_target2cam = []
    for sample in samples:
        T_gripper2base = invert_transform(sample.T_base_ee)
        R_gripper2base.append(T_gripper2base[:3, :3])
        t_gripper2base.append(T_gripper2base[:3, 3].reshape(3, 1))
        R_target2cam.append(sample.T_top_marker[:3, :3])
        t_target2cam.append(sample.T_top_marker[:3, 3].reshape(3, 1))

    R_out, t_out = cv2.calibrateHandEye(
        R_gripper2base,
        t_gripper2base,
        R_target2cam,
        t_target2cam,
        method=cv2.CALIB_HAND_EYE_PARK,
    )
    T_base_top = transform_from_rt(R_out, np.asarray(t_out).reshape(3))
    T_ee_marker = invert_transform(samples[0].T_base_ee) @ T_base_top @ samples[0].T_top_marker
    return T_base_top, T_ee_marker


def optimize_transforms(samples: Sequence[Sample], T_base_top_seed: np.ndarray, T_ee_marker_seed: np.ndarray) -> Tuple[least_squares, np.ndarray, np.ndarray]:
    x0 = np.concatenate([pose_to_vector(T_base_top_seed), pose_to_vector(T_ee_marker_seed)])

    def residuals(x: np.ndarray) -> np.ndarray:
        T_base_top = vector_to_pose(x[:6])
        T_ee_marker = vector_to_pose(x[6:12])
        residual_list = []
        for sample in samples:
            delta = invert_transform(sample.T_base_ee @ T_ee_marker) @ (T_base_top @ sample.T_top_marker)
            rvec, _ = cv2.Rodrigues(delta[:3, :3])
            residual_list.extend((delta[:3, 3] * 1000.0).tolist())
            residual_list.extend((rvec.reshape(3) * 180.0 / np.pi).tolist())
        return np.asarray(residual_list, dtype=np.float64)

    opt = least_squares(
        residuals,
        x0,
        loss="soft_l1",
        f_scale=10.0,
        max_nfev=1000,
    )
    return opt, vector_to_pose(opt.x[:6]), vector_to_pose(opt.x[6:12])


def evaluate_samples(samples: Sequence[Sample], T_base_top: np.ndarray, T_ee_marker: np.ndarray) -> List[Dict]:
    metrics = []
    for sample in samples:
        delta = invert_transform(sample.T_base_ee @ T_ee_marker) @ (T_base_top @ sample.T_top_marker)
        rvec, _ = cv2.Rodrigues(delta[:3, :3])
        metrics.append(
            {
                "sample_id": sample.sample_id,
                "matched_frame": sample.matched_frame,
                "frame_time_offset_ms": float(sample.frame_time_offset_s * 1000.0),
                "pnp_reprojection_error_px": sample.pnp_reprojection_error_px,
                "translation_error_mm": float(np.linalg.norm(delta[:3, 3]) * 1000.0),
                "rotation_error_deg": float(np.linalg.norm(rvec) * 180.0 / np.pi),
            }
        )
    return metrics


def robust_fit(samples: List[Sample]) -> Dict:
    T_base_top_seed, T_ee_marker_seed = initial_seed(samples)
    rounds = []
    current = list(samples)

    for round_idx in range(5):
        opt, T_base_top, T_ee_marker = optimize_transforms(current, T_base_top_seed, T_ee_marker_seed)
        metrics = evaluate_samples(current, T_base_top, T_ee_marker)
        rounds.append(
            {
                "round_index": round_idx,
                "count": len(current),
                "optimizer_cost": float(opt.cost),
                "translation_error_mm": summarize([m["translation_error_mm"] for m in metrics]),
                "rotation_error_deg": summarize([m["rotation_error_deg"] for m in metrics]),
            }
        )

        ranked = sorted(metrics, key=lambda item: item["translation_error_mm"] + 8.0 * item["rotation_error_deg"])
        keep_n = max(10, int(round(len(ranked) * 0.8)))
        keep_ids = {item["sample_id"] for item in ranked[:keep_n]}
        next_samples = [sample for sample in current if sample.sample_id in keep_ids]
        if len(next_samples) == len(current):
            return {
                "rounds": rounds,
                "used_samples": current,
                "T_base_top": T_base_top,
                "T_ee_marker": T_ee_marker,
                "metrics": metrics,
                "optimizer_cost": float(opt.cost),
            }

        current = next_samples
        T_base_top_seed = T_base_top
        T_ee_marker_seed = T_ee_marker

    # Final re-fit on the trimmed sample set so metrics and transforms are aligned.
    opt, T_base_top, T_ee_marker = optimize_transforms(current, T_base_top_seed, T_ee_marker_seed)
    metrics = evaluate_samples(current, T_base_top, T_ee_marker)
    return {
        "rounds": rounds,
        "used_samples": current,
        "T_base_top": T_base_top,
        "T_ee_marker": T_ee_marker,
        "metrics": metrics,
        "optimizer_cost": float(opt.cost),
    }


def main() -> int:
    K_assumed = build_top_intrinsics_640x480()
    D = np.zeros((5, 1), dtype=np.float64)
    half_size = MARKER_SIZE_M * 0.5
    object_points = np.array(
        [
            [-half_size, half_size, 0.0],
            [half_size, half_size, 0.0],
            [half_size, -half_size, 0.0],
            [-half_size, -half_size, 0.0],
        ],
        dtype=np.float64,
    )

    samples, collection = collect_samples(K_assumed, D, object_points)
    fit = robust_fit(samples)

    report = {
        "session": str(SESSION_DIR),
        "method": {
            "type": "single_camera_eye_to_hand_with_exact_frame_timestamps",
            "notes": [
                "Frame matching uses video_metadata.json top_camera frame timestamps.",
                "Only top_camera is recalibrated in this run.",
                "This run uses the user-supplied true 640x480 intrinsics for top_camera serial 406122071439.",
            ],
        },
        "assumed_intrinsics": {
            "resolution": [640, 480],
            "K": K_assumed.round(12).tolist(),
            "D": D.reshape(-1).round(12).tolist(),
        },
        "board": {
            "aruco_dictionary": "DICT_6X6_1000",
            "marker_id": MARKER_ID,
            "marker_size_m": MARKER_SIZE_M,
        },
        "collection": collection,
        "fit_rounds": fit["rounds"],
        "results": {
            "T_base_top_camera": transform_to_jsonable(fit["T_base_top"]),
            "T_top_camera_base": transform_to_jsonable(invert_transform(fit["T_base_top"])),
            "T_ee_marker": transform_to_jsonable(fit["T_ee_marker"]),
            "T_marker_ee": transform_to_jsonable(invert_transform(fit["T_ee_marker"])),
            "used_sample_ids": [sample.sample_id for sample in fit["used_samples"]],
            "final_optimizer_cost": fit["optimizer_cost"],
        },
        "quality": {
            "translation_error_mm": summarize([m["translation_error_mm"] for m in fit["metrics"]]),
            "rotation_error_deg": summarize([m["rotation_error_deg"] for m in fit["metrics"]]),
            "pnp_reprojection_error_px": summarize([m["pnp_reprojection_error_px"] for m in fit["metrics"]]),
            "per_sample": fit["metrics"],
        },
    }

    OUTPUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote report: {OUTPUT_PATH}")
    print("Assumed K (640x480):")
    print(np.array_str(K_assumed, precision=6, suppress_small=True))
    print("T_base_top_camera:")
    print(np.array_str(fit["T_base_top"], precision=6, suppress_small=True))
    print("T_ee_marker:")
    print(np.array_str(fit["T_ee_marker"], precision=6, suppress_small=True))
    print("Used sample ids:", [sample.sample_id for sample in fit["used_samples"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
