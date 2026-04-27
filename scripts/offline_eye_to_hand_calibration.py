#!/usr/bin/env python3
"""
Offline eye-to-hand calibration for a fixed camera observing a marker mounted
on the robot end-effector.

Coordinate convention used throughout this script:
    T_A_B transforms points from frame B into frame A.

Frames used here:
    base   : UR base frame
    ee     : robot end-effector frame from proprio JSON
    cam    : camera optical frame used for the image/intrinsics
    marker : ArUco marker frame returned by solvePnP

Known per sample:
    T_base_ee
    T_cam_marker

Unknown constants:
    T_base_cam
    T_ee_marker

This is an eye-to-hand configuration. We solve it with cv2.calibrateHandEye by
feeding the inverse robot pose (T_ee_base) and the marker pose (T_cam_marker).
With that mapping, the returned transform numerically corresponds to T_base_cam.

Example:
    python3 tools/offline_eye_to_hand_calibration.py \
        --dataset-dir /home/ef/Documents/data/data_for_calibration/front_camera_first_frame_with_proprio \
        --fx 604.9498901367188 --fy 604.7959594726562 \
        --cx 334.1553039550781 --cy 246.67364501953125 \
        --marker-size-m 0.132 \
        --aruco-dict DICT_6X6_1000 \
        --marker-id 0
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


ARUCO_DICTS = {
    name: getattr(cv2.aruco, name)
    for name in dir(cv2.aruco)
    if name.startswith("DICT_")
}

HAND_EYE_METHODS = {
    "TSAI": cv2.CALIB_HAND_EYE_TSAI,
    "PARK": cv2.CALIB_HAND_EYE_PARK,
    "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
    "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


@dataclass
class Sample:
    session_id: str
    image_path: Path
    proprio_path: Path
    T_base_ee: np.ndarray
    frame_id: str
    T_cam_marker: Optional[np.ndarray] = None
    reprojection_error_px: Optional[float] = None
    marker_corners_px: Optional[np.ndarray] = None
    reject_reason: Optional[str] = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline eye-to-hand calibration from image/proprio pairs."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Directory containing *_front_camera_first_frame.png and *_proprio.json pairs.",
    )
    parser.add_argument(
        "--camera-info",
        type=Path,
        help="Optional JSON or ROS-style YAML-ish camera info file.",
    )
    parser.add_argument("--fx", type=float, help="Camera focal length fx.")
    parser.add_argument("--fy", type=float, help="Camera focal length fy.")
    parser.add_argument("--cx", type=float, help="Camera principal point cx.")
    parser.add_argument("--cy", type=float, help="Camera principal point cy.")
    parser.add_argument(
        "--dist",
        type=str,
        default="0,0,0,0,0",
        help="Comma-separated distortion coefficients. Default: 0,0,0,0,0",
    )
    parser.add_argument(
        "--marker-size-m",
        type=float,
        required=True,
        help="Marker side length in meters.",
    )
    parser.add_argument(
        "--aruco-dict",
        type=str,
        default="DICT_6X6_1000",
        choices=sorted(ARUCO_DICTS.keys()),
        help="OpenCV ArUco dictionary constant name.",
    )
    parser.add_argument(
        "--marker-id",
        type=int,
        default=0,
        help="ArUco marker id to detect.",
    )
    parser.add_argument(
        "--arm-key",
        type=str,
        default="arm_left",
        help="Key inside sample.ee to use as the end-effector pose.",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="PARK",
        choices=sorted(HAND_EYE_METHODS.keys()),
        help="OpenCV hand-eye calibration method.",
    )
    parser.add_argument(
        "--max-reprojection-px",
        type=float,
        default=3.0,
        help="Reject detections with reprojection error above this threshold.",
    )
    parser.add_argument(
        "--max-marker-consistency-translation-mm",
        type=float,
        default=40.0,
        help="Reject samples whose implied T_ee_marker translation deviates more than this.",
    )
    parser.add_argument(
        "--max-marker-consistency-rotation-deg",
        type=float,
        default=6.0,
        help="Reject samples whose implied T_ee_marker rotation deviates more than this.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output report path. Default: <dataset-dir>/offline_eye_to_hand_report.json",
    )
    return parser.parse_args()


def parse_number_list(text: str) -> List[float]:
    return [float(part.strip()) for part in text.split(",") if part.strip()]


def parse_camera_info_file(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    text = path.read_text(encoding="utf-8")

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None

    if isinstance(payload, dict):
        return camera_info_from_mapping(payload)

    camera_matrix_match = re.search(
        r"camera_matrix:\s*(?:.|\n)*?data:\s*\[([^\]]+)\]",
        text,
        flags=re.MULTILINE,
    )
    distortion_match = re.search(
        r"distortion_coefficients:\s*(?:.|\n)*?data:\s*\[([^\]]+)\]",
        text,
        flags=re.MULTILINE,
    )
    k_match = re.search(r"^\s*k:\s*\[([^\]]+)\]", text, flags=re.MULTILINE | re.IGNORECASE)
    d_match = re.search(r"^\s*d:\s*\[([^\]]+)\]", text, flags=re.MULTILINE | re.IGNORECASE)

    if camera_matrix_match or k_match:
        k_values = parse_number_list(
            camera_matrix_match.group(1) if camera_matrix_match else k_match.group(1)
        )
        d_values = parse_number_list(
            distortion_match.group(1) if distortion_match else (d_match.group(1) if d_match else "")
        )
        return k_and_d_from_lists(k_values, d_values)

    raise ValueError(f"Unsupported camera info format: {path}")


def camera_info_from_mapping(mapping: Dict) -> Tuple[np.ndarray, np.ndarray]:
    if all(key in mapping for key in ("fx", "fy", "cx", "cy")):
        dist = mapping.get("dist", mapping.get("d", [0, 0, 0, 0, 0]))
        K = np.array(
            [
                [float(mapping["fx"]), 0.0, float(mapping["cx"])],
                [0.0, float(mapping["fy"]), float(mapping["cy"])],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return K, np.asarray(dist, dtype=np.float64).reshape(-1, 1)

    if "camera_matrix" in mapping:
        k_values = mapping["camera_matrix"].get("data", [])
        d_values = mapping.get("distortion_coefficients", {}).get("data", [])
        return k_and_d_from_lists(k_values, d_values)

    if "k" in mapping:
        return k_and_d_from_lists(mapping["k"], mapping.get("d", []))

    raise ValueError("Unsupported camera info JSON structure.")


def k_and_d_from_lists(k_values: Sequence[float], d_values: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    if len(k_values) != 9:
        raise ValueError(f"Expected 9 camera matrix values, got {len(k_values)}")
    K = np.asarray(k_values, dtype=np.float64).reshape(3, 3)
    D = np.asarray(d_values, dtype=np.float64).reshape(-1, 1)
    return K, D


def load_intrinsics(args: argparse.Namespace) -> Tuple[np.ndarray, np.ndarray]:
    if args.camera_info:
        return parse_camera_info_file(args.camera_info)

    cli_values = [args.fx, args.fy, args.cx, args.cy]
    if any(value is None for value in cli_values):
        raise ValueError("Provide either --camera-info or all of --fx --fy --cx --cy.")

    dist = np.asarray(parse_number_list(args.dist), dtype=np.float64).reshape(-1, 1)
    K = np.array(
        [
            [args.fx, 0.0, args.cx],
            [0.0, args.fy, args.cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return K, dist


def transform_from_rt(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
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
    norm = np.linalg.norm(q)
    if norm == 0:
        raise ValueError("Zero quaternion is not valid.")
    x, y, z, w = q / norm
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


def mean_rotation_matrix(rotations: Sequence[np.ndarray]) -> np.ndarray:
    quaternions = []
    for R in rotations:
        q = rotation_matrix_to_quaternion_xyzw(R)
        if quaternions and np.dot(q, quaternions[0]) < 0:
            q = -q
        quaternions.append(q)
    q_mean = np.mean(np.asarray(quaternions), axis=0)
    q_mean = q_mean / np.linalg.norm(q_mean)
    return quaternion_xyzw_to_rotation_matrix(*q_mean)


def mean_transform(transforms: Sequence[np.ndarray]) -> np.ndarray:
    if not transforms:
        raise ValueError("Cannot average an empty transform list.")
    R_mean = mean_rotation_matrix([T[:3, :3] for T in transforms])
    t_mean = np.mean([T[:3, 3] for T in transforms], axis=0)
    return transform_from_rt(R_mean, t_mean)


def rotation_error_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    R_delta = R_a.T @ R_b
    trace = np.clip((np.trace(R_delta) - 1.0) * 0.5, -1.0, 1.0)
    return math.degrees(math.acos(trace))


def load_samples(dataset_dir: Path, arm_key: str) -> List[Sample]:
    image_paths = sorted(dataset_dir.glob("*_front_camera_first_frame.png"))
    samples = []

    for image_path in image_paths:
        session_id = image_path.name.replace("_front_camera_first_frame.png", "")
        proprio_path = dataset_dir / f"{session_id}_proprio.json"
        if not proprio_path.exists():
            samples.append(
                Sample(
                    session_id=session_id,
                    image_path=image_path,
                    proprio_path=proprio_path,
                    T_base_ee=np.eye(4),
                    frame_id="",
                    reject_reason="missing_proprio_json",
                )
            )
            continue

        payload = json.loads(proprio_path.read_text(encoding="utf-8"))
        ee = payload.get("sample", {}).get("ee", {}).get(arm_key)
        if not ee:
            samples.append(
                Sample(
                    session_id=session_id,
                    image_path=image_path,
                    proprio_path=proprio_path,
                    T_base_ee=np.eye(4),
                    frame_id="",
                    reject_reason=f"missing_ee_{arm_key}",
                )
            )
            continue

        pos = ee["position"]
        quat = ee["orientation"]
        R = quaternion_xyzw_to_rotation_matrix(
            quat["x"], quat["y"], quat["z"], quat["w"]
        )
        t = np.array([pos["x"], pos["y"], pos["z"]], dtype=np.float64)
        samples.append(
            Sample(
                session_id=session_id,
                image_path=image_path,
                proprio_path=proprio_path,
                T_base_ee=transform_from_rt(R, t),
                frame_id=ee.get("frame_id", ""),
            )
        )

    return samples


def detect_marker_pose(
    image_path: Path,
    K: np.ndarray,
    D: np.ndarray,
    marker_size_m: float,
    aruco_dict_name: str,
    marker_id: int,
) -> Tuple[np.ndarray, float, np.ndarray]:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("failed_to_load_image")

    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICTS[aruco_dict_name])
    detector = cv2.aruco.ArucoDetector(aruco_dict)
    corners_list, ids, _ = detector.detectMarkers(image)

    if ids is None or len(ids) == 0:
        raise ValueError("marker_not_found")

    ids_flat = ids.flatten()
    matches = [idx for idx, current_id in enumerate(ids_flat) if int(current_id) == marker_id]
    if not matches:
        raise ValueError(f"marker_id_{marker_id}_not_found")
    if len(matches) > 1:
        raise ValueError(f"marker_id_{marker_id}_appeared_multiple_times")

    corners = np.asarray(corners_list[matches[0]], dtype=np.float64).reshape(4, 2)
    half_size = marker_size_m * 0.5
    object_points = np.array(
        [
            [-half_size, half_size, 0.0],
            [half_size, half_size, 0.0],
            [half_size, -half_size, 0.0],
            [-half_size, -half_size, 0.0],
        ],
        dtype=np.float64,
    )

    success, rvec, tvec = cv2.solvePnP(
        object_points,
        corners,
        K,
        D,
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    if not success:
        success, rvec, tvec = cv2.solvePnP(
            object_points,
            corners,
            K,
            D,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    if not success:
        raise ValueError("solvepnp_failed")

    projected, _ = cv2.projectPoints(object_points, rvec, tvec, K, D)
    projected = projected.reshape(-1, 2)
    reproj_error = float(np.mean(np.linalg.norm(projected - corners, axis=1)))

    R_cam_marker, _ = cv2.Rodrigues(rvec)
    T_cam_marker = transform_from_rt(R_cam_marker, tvec.reshape(3))
    return T_cam_marker, reproj_error, corners


def run_hand_eye(samples: Sequence[Sample], method_name: str) -> np.ndarray:
    valid = [sample for sample in samples if sample.reject_reason is None]
    if len(valid) < 3:
        raise ValueError("Need at least 3 valid samples for hand-eye calibration.")

    R_input = []
    t_input = []
    R_target2cam = []
    t_target2cam = []
    for sample in valid:
        T_ee_base = invert_transform(sample.T_base_ee)
        # Eye-to-hand mapping:
        #   OpenCV documents that calibrateHandEye can also solve a static-camera,
        #   marker-on-gripper setup by passing the suitable transforms. Numerically
        #   we provide T_ee_base = inv(T_base_ee) and interpret the returned result
        #   as T_base_cam.
        R_input.append(T_ee_base[:3, :3])
        t_input.append(T_ee_base[:3, 3].reshape(3, 1))
        R_target2cam.append(sample.T_cam_marker[:3, :3])
        t_target2cam.append(sample.T_cam_marker[:3, 3].reshape(3, 1))

    R_out, t_out = cv2.calibrateHandEye(
        R_input,
        t_input,
        R_target2cam,
        t_target2cam,
        method=HAND_EYE_METHODS[method_name],
    )
    return transform_from_rt(np.asarray(R_out, dtype=np.float64), np.asarray(t_out, dtype=np.float64).reshape(3))


def estimate_ee_marker(samples: Sequence[Sample], T_base_cam: np.ndarray) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    valid = [sample for sample in samples if sample.reject_reason is None]
    implied_transforms = [
        invert_transform(sample.T_base_ee) @ T_base_cam @ sample.T_cam_marker for sample in valid
    ]
    T_ee_marker_mean = mean_transform(implied_transforms)

    deviations = []
    for sample, T_ee_marker_i in zip(valid, implied_transforms):
        translation_error_m = float(
            np.linalg.norm(T_ee_marker_i[:3, 3] - T_ee_marker_mean[:3, 3])
        )
        rotation_error = rotation_error_deg(
            T_ee_marker_mean[:3, :3],
            T_ee_marker_i[:3, :3],
        )
        deviations.append(
            {
                "session_id": sample.session_id,
                "translation_error_m": translation_error_m,
                "rotation_error_deg": rotation_error,
            }
        )
    return T_ee_marker_mean, deviations


def apply_rejection_rules(
    samples: List[Sample],
    max_reprojection_px: float,
    max_marker_consistency_translation_mm: float,
    max_marker_consistency_rotation_deg: float,
    ee_marker_deviations: Iterable[Dict[str, float]],
) -> None:
    deviation_by_session = {item["session_id"]: item for item in ee_marker_deviations}
    for sample in samples:
        if sample.reject_reason is not None:
            continue
        if sample.reprojection_error_px is not None and sample.reprojection_error_px > max_reprojection_px:
            sample.reject_reason = (
                f"reprojection_error_{sample.reprojection_error_px:.3f}_gt_{max_reprojection_px:.3f}"
            )
            continue
        deviation = deviation_by_session.get(sample.session_id)
        if deviation is None:
            sample.reject_reason = "missing_marker_consistency"
            continue
        if deviation["translation_error_m"] * 1000.0 > max_marker_consistency_translation_mm:
            sample.reject_reason = (
                "marker_consistency_translation_"
                f"{deviation['translation_error_m'] * 1000.0:.3f}_mm_gt_"
                f"{max_marker_consistency_translation_mm:.3f}_mm"
            )
            continue
        if deviation["rotation_error_deg"] > max_marker_consistency_rotation_deg:
            sample.reject_reason = (
                "marker_consistency_rotation_"
                f"{deviation['rotation_error_deg']:.3f}_deg_gt_"
                f"{max_marker_consistency_rotation_deg:.3f}_deg"
            )


def compute_pose_consistency_metrics(
    samples: Sequence[Sample],
    T_base_cam: np.ndarray,
    T_ee_marker: np.ndarray,
) -> List[Dict[str, float]]:
    metrics = []
    for sample in samples:
        if sample.reject_reason is not None:
            continue
        T_cam_marker_pred = invert_transform(T_base_cam) @ sample.T_base_ee @ T_ee_marker
        translation_error_m = float(
            np.linalg.norm(T_cam_marker_pred[:3, 3] - sample.T_cam_marker[:3, 3])
        )
        rotation_error = rotation_error_deg(
            sample.T_cam_marker[:3, :3],
            T_cam_marker_pred[:3, :3],
        )
        metrics.append(
            {
                "session_id": sample.session_id,
                "translation_error_m": translation_error_m,
                "rotation_error_deg": rotation_error,
                "reprojection_error_px": sample.reprojection_error_px,
            }
        )
    return metrics


def summarize_metric(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {"mean": float("nan"), "median": float("nan"), "max": float("nan")}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "max": float(np.max(arr)),
    }


def transform_to_jsonable(T: np.ndarray) -> Dict[str, List[List[float]]]:
    return {
        "matrix": np.asarray(T, dtype=float).round(12).tolist(),
        "translation_m": np.asarray(T[:3, 3], dtype=float).round(12).tolist(),
        "rotation_matrix": np.asarray(T[:3, :3], dtype=float).round(12).tolist(),
    }


def main() -> int:
    args = parse_args()
    output_path = args.output or (args.dataset_dir / "offline_eye_to_hand_report.json")

    try:
        K, D = load_intrinsics(args)
    except Exception as exc:
        print(f"Failed to load intrinsics: {exc}", file=sys.stderr)
        return 2

    samples = load_samples(args.dataset_dir, args.arm_key)
    if not samples:
        print("No samples found in dataset directory.", file=sys.stderr)
        return 2

    for sample in samples:
        if sample.reject_reason is not None:
            continue
        if sample.frame_id != "base_link":
            sample.reject_reason = f"unexpected_ee_frame_{sample.frame_id}"
            continue
        try:
            T_cam_marker, reproj_error, corners = detect_marker_pose(
                sample.image_path,
                K,
                D,
                args.marker_size_m,
                args.aruco_dict,
                args.marker_id,
            )
            sample.T_cam_marker = T_cam_marker
            sample.reprojection_error_px = reproj_error
            sample.marker_corners_px = corners
        except Exception as exc:
            sample.reject_reason = str(exc)

    initially_valid = [sample for sample in samples if sample.reject_reason is None]
    if len(initially_valid) < 3:
        print("Not enough valid detections to run hand-eye calibration.", file=sys.stderr)
        return 3

    try:
        T_base_cam_initial = run_hand_eye(samples, args.method)
        T_ee_marker_initial, ee_marker_deviations = estimate_ee_marker(samples, T_base_cam_initial)
    except Exception as exc:
        print(f"Initial hand-eye solve failed: {exc}", file=sys.stderr)
        return 4

    apply_rejection_rules(
        samples,
        max_reprojection_px=args.max_reprojection_px,
        max_marker_consistency_translation_mm=args.max_marker_consistency_translation_mm,
        max_marker_consistency_rotation_deg=args.max_marker_consistency_rotation_deg,
        ee_marker_deviations=ee_marker_deviations,
    )

    final_valid = [sample for sample in samples if sample.reject_reason is None]
    if len(final_valid) < 3:
        print("Outlier rejection left fewer than 3 samples.", file=sys.stderr)
        return 5

    try:
        T_base_cam = run_hand_eye(samples, args.method)
        T_ee_marker, ee_marker_deviations_final = estimate_ee_marker(samples, T_base_cam)
    except Exception as exc:
        print(f"Final hand-eye solve failed: {exc}", file=sys.stderr)
        return 6

    pose_consistency = compute_pose_consistency_metrics(samples, T_base_cam, T_ee_marker)
    valid_samples = [sample for sample in samples if sample.reject_reason is None]
    rejected_samples = [sample for sample in samples if sample.reject_reason is not None]

    report = {
        "dataset_dir": str(args.dataset_dir),
        "camera_intrinsics": {
            "K": K.round(12).tolist(),
            "D": D.reshape(-1).round(12).tolist(),
        },
        "aruco": {
            "dictionary": args.aruco_dict,
            "marker_id": args.marker_id,
            "marker_size_m": args.marker_size_m,
        },
        "frame_convention": {
            "T_A_B": "transform from frame B into frame A",
            "T_base_ee": "robot base to end-effector from proprio",
            "T_cam_marker": "camera optical frame to marker from ArUco PnP",
            "T_base_cam": "robot base to fixed camera optical frame",
            "T_ee_marker": "end-effector to marker, estimated from solved T_base_cam",
        },
        "method": {
            "opencv_function": "cv2.calibrateHandEye",
            "method": args.method,
            "mapping": (
                "Eye-to-hand mapping: pass T_ee_base = inv(T_base_ee) as the "
                "robot input sequence and interpret the returned transform as T_base_cam."
            ),
        },
        "counts": {
            "total_samples": len(samples),
            "initially_valid_samples": len(initially_valid),
            "final_valid_samples": len(valid_samples),
            "rejected_samples": len(rejected_samples),
        },
        "results": {
            "T_base_cam": transform_to_jsonable(T_base_cam),
            "T_ee_marker": transform_to_jsonable(T_ee_marker),
            "T_base_cam_initial": transform_to_jsonable(T_base_cam_initial),
            "T_ee_marker_initial": transform_to_jsonable(T_ee_marker_initial),
        },
        "quality_metrics": {
            "detection_reprojection_error_px": summarize_metric(
                [sample.reprojection_error_px for sample in valid_samples if sample.reprojection_error_px is not None]
            ),
            "implied_T_ee_marker_translation_error_mm": summarize_metric(
                [item["translation_error_m"] * 1000.0 for item in ee_marker_deviations_final]
            ),
            "implied_T_ee_marker_rotation_error_deg": summarize_metric(
                [item["rotation_error_deg"] for item in ee_marker_deviations_final]
            ),
            "pose_consistency_translation_error_mm": summarize_metric(
                [item["translation_error_m"] * 1000.0 for item in pose_consistency]
            ),
            "pose_consistency_rotation_error_deg": summarize_metric(
                [item["rotation_error_deg"] for item in pose_consistency]
            ),
        },
        "accepted_samples": [
            {
                "session_id": sample.session_id,
                "image_path": str(sample.image_path),
                "proprio_path": str(sample.proprio_path),
                "frame_id": sample.frame_id,
                "reprojection_error_px": sample.reprojection_error_px,
            }
            for sample in valid_samples
        ],
        "rejected_samples": [
            {
                "session_id": sample.session_id,
                "image_path": str(sample.image_path),
                "proprio_path": str(sample.proprio_path),
                "frame_id": sample.frame_id,
                "reject_reason": sample.reject_reason,
            }
            for sample in rejected_samples
        ],
        "per_sample_pose_consistency": pose_consistency,
    }

    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote calibration report: {output_path}")
    print(f"Total samples         : {len(samples)}")
    print(f"Initially valid       : {len(initially_valid)}")
    print(f"Final valid           : {len(valid_samples)}")
    print(f"Rejected              : {len(rejected_samples)}")
    print("T_base_cam:")
    print(np.array2string(T_base_cam, formatter={"float_kind": lambda x: f"{x: .8f}"}))
    print("T_ee_marker:")
    print(np.array2string(T_ee_marker, formatter={"float_kind": lambda x: f"{x: .8f}"}))
    print("Pose consistency translation error [mm]:", report["quality_metrics"]["pose_consistency_translation_error_mm"])
    print("Pose consistency rotation error [deg] :", report["quality_metrics"]["pose_consistency_rotation_error_deg"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
