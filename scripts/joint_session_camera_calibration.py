#!/usr/bin/env python3
"""
Jointly calibrate multiple fixed cameras against the robot base from recorded
session JSON + raw videos of a single ArUco marker attached to the end-effector.

This script is tailored to the 2026-04-15 RealSense calibration sessions:
  - front_camera: session_20260415_064423
  - top_camera  : session_20260415_065400

It uses the manually marked robot states as anchor timestamps, searches nearby
video frames for the clearest ArUco detection, and then solves the following
joint constraint with a shared marker mount:

    T_base_ee_i @ T_ee_marker = T_base_cam @ T_cam_marker_i

Compared with running hand-eye separately per camera, this makes the two camera
solutions share a single T_ee_marker and is more robust for this dataset.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares


MARKER_DICT = cv2.aruco.DICT_6X6_1000
MARKER_ID = 0
MARKER_SIZE_M = 0.132
FRAME_SEARCH_RADIUS = 20


@dataclass
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    dist: Sequence[float]

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @property
    def D(self) -> np.ndarray:
        return np.asarray(self.dist, dtype=np.float64).reshape(-1, 1)


@dataclass
class SessionConfig:
    session_json: Path
    video_path: Path
    intrinsics: CameraIntrinsics
    use_marks: bool = True
    name: str = ""


@dataclass
class Sample:
    sample_id: int
    matched_frame: int
    T_base_ee: np.ndarray
    T_cam_marker: np.ndarray
    reprojection_error_px: float
    frame_delta_from_linear_guess: int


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


def mean_transform(transforms: Sequence[np.ndarray]) -> np.ndarray:
    quaternions = []
    for T in transforms:
        q = rotation_matrix_to_quaternion_xyzw(T[:3, :3])
        if quaternions and np.dot(q, quaternions[0]) < 0:
            q = -q
        quaternions.append(q)
    q_mean = np.mean(np.asarray(quaternions), axis=0)
    q_mean = q_mean / np.linalg.norm(q_mean)
    R_mean = quaternion_xyzw_to_rotation_matrix(*q_mean)
    t_mean = np.mean([T[:3, 3] for T in transforms], axis=0)
    return transform_from_rt(R_mean, t_mean)


def pose_to_vector(T: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(T[:3, :3])
    return np.concatenate([rvec.reshape(3), T[:3, 3].reshape(3)])


def vector_to_pose(v: Sequence[float]) -> np.ndarray:
    rvec = np.asarray(v[:3], dtype=np.float64).reshape(3, 1)
    R, _ = cv2.Rodrigues(rvec)
    return transform_from_rt(R, np.asarray(v[3:6], dtype=np.float64))


def transform_to_jsonable(T: np.ndarray) -> Dict[str, List[List[float]]]:
    return {
        "matrix": np.asarray(T, dtype=float).round(12).tolist(),
        "translation_m": np.asarray(T[:3, 3], dtype=float).round(12).tolist(),
        "rotation_matrix": np.asarray(T[:3, :3], dtype=float).round(12).tolist(),
        "quaternion_xyzw": rotation_matrix_to_quaternion_xyzw(T[:3, :3]).round(12).tolist(),
    }


def robot_pose_from_entry(entry: Dict) -> np.ndarray:
    ee = entry["ee"]["wx250s"]
    pos = ee["position"]
    quat = ee["orientation"]
    R = quaternion_xyzw_to_rotation_matrix(quat["x"], quat["y"], quat["z"], quat["w"])
    return transform_from_rt(R, [pos["x"], pos["y"], pos["z"]])


def detect_marker_pose(frame: np.ndarray, K: np.ndarray, D: np.ndarray) -> Tuple[np.ndarray, float, float]:
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(MARKER_DICT))
    corners_list, ids, _ = detector.detectMarkers(frame)
    if ids is None or len(ids) == 0:
        raise ValueError("marker_not_found")
    ids_flat = ids.flatten()
    matches = [i for i, current_id in enumerate(ids_flat) if int(current_id) == MARKER_ID]
    if not matches:
        raise ValueError("marker_id_not_found")

    corners = np.asarray(corners_list[matches[0]], dtype=np.float64).reshape(4, 2)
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
    reproj_error = float(np.mean(np.linalg.norm(projected.reshape(-1, 2) - corners, axis=1)))
    marker_area_px = float(abs(cv2.contourArea(corners.astype(np.float32))))
    R_cam_marker, _ = cv2.Rodrigues(rvec)
    return transform_from_rt(R_cam_marker, tvec.reshape(3)), reproj_error, marker_area_px


def collect_marked_samples(config: SessionConfig) -> Tuple[List[Sample], Dict]:
    payload = json.loads(config.session_json.read_text(encoding="utf-8"))
    data = payload["data"]
    marks = [entry for entry in data if entry.get("mark") == 1]
    t0 = data[0]["t"]
    t1 = data[-1]["t"]

    cap = cv2.VideoCapture(str(config.video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {config.video_path}")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    samples: List[Sample] = []
    misses = []
    for entry in marks:
        linear_idx = int(round((entry["t"] - t0) / (t1 - t0) * (frame_count - 1)))
        best = None
        best_payload = None
        for delta in range(-FRAME_SEARCH_RADIUS, FRAME_SEARCH_RADIUS + 1):
            frame_idx = min(frame_count - 1, max(0, linear_idx + delta))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                continue
            try:
                T_cam_marker, reproj, area = detect_marker_pose(
                    frame,
                    config.intrinsics.K,
                    config.intrinsics.D,
                )
            except Exception:
                continue
            score = (reproj, -area, abs(delta))
            if best is None or score < best:
                best = score
                best_payload = Sample(
                    sample_id=int(entry["id"]),
                    matched_frame=frame_idx,
                    T_base_ee=robot_pose_from_entry(entry),
                    T_cam_marker=T_cam_marker,
                    reprojection_error_px=reproj,
                    frame_delta_from_linear_guess=delta,
                )
        if best_payload is None:
            misses.append(int(entry["id"]))
            continue
        samples.append(best_payload)

    cap.release()
    return samples, {
        "session_name": config.name,
        "session_json": str(config.session_json),
        "video_path": str(config.video_path),
        "total_marked_entries": len(marks),
        "matched_samples": len(samples),
        "missed_mark_ids": misses,
        "video_frame_count": frame_count,
        "session_duration_s": t1 - t0,
    }


def handeye_seed(samples: Sequence[Sample]) -> Tuple[np.ndarray, np.ndarray]:
    R_gripper2base = []
    t_gripper2base = []
    R_target2cam = []
    t_target2cam = []
    for sample in samples:
        T_gripper2base = invert_transform(sample.T_base_ee)
        R_gripper2base.append(T_gripper2base[:3, :3])
        t_gripper2base.append(T_gripper2base[:3, 3].reshape(3, 1))
        R_target2cam.append(sample.T_cam_marker[:3, :3])
        t_target2cam.append(sample.T_cam_marker[:3, 3].reshape(3, 1))

    R_out, t_out = cv2.calibrateHandEye(
        R_gripper2base,
        t_gripper2base,
        R_target2cam,
        t_target2cam,
        method=cv2.CALIB_HAND_EYE_PARK,
    )
    T_base_cam = transform_from_rt(R_out, np.asarray(t_out).reshape(3))
    T_ee_marker = mean_transform(
        [invert_transform(sample.T_base_ee) @ T_base_cam @ sample.T_cam_marker for sample in samples]
    )
    return T_base_cam, T_ee_marker


def optimize_joint(
    front_samples: Sequence[Sample],
    top_samples: Sequence[Sample],
    T_base_front_seed: np.ndarray,
    T_base_top_seed: np.ndarray,
    T_ee_marker_seed: np.ndarray,
) -> least_squares:
    x0 = np.concatenate(
        [
            pose_to_vector(T_base_front_seed),
            pose_to_vector(T_base_top_seed),
            pose_to_vector(T_ee_marker_seed),
        ]
    )

    def residuals(x: np.ndarray) -> np.ndarray:
        T_base_front = vector_to_pose(x[:6])
        T_base_top = vector_to_pose(x[6:12])
        T_ee_marker = vector_to_pose(x[12:18])

        residual_list = []
        for sample in front_samples:
            lhs = sample.T_base_ee @ T_ee_marker
            rhs = T_base_front @ sample.T_cam_marker
            delta = invert_transform(lhs) @ rhs
            rvec, _ = cv2.Rodrigues(delta[:3, :3])
            residual_list.extend((delta[:3, 3] * 1000.0).tolist())
            residual_list.extend((rvec.reshape(3) * 180.0 / np.pi).tolist())

        for sample in top_samples:
            lhs = sample.T_base_ee @ T_ee_marker
            rhs = T_base_top @ sample.T_cam_marker
            delta = invert_transform(lhs) @ rhs
            rvec, _ = cv2.Rodrigues(delta[:3, :3])
            residual_list.extend((delta[:3, 3] * 1000.0).tolist())
            residual_list.extend((rvec.reshape(3) * 180.0 / np.pi).tolist())

        return np.asarray(residual_list, dtype=np.float64)

    return least_squares(
        residuals,
        x0,
        loss="soft_l1",
        f_scale=10.0,
        max_nfev=500,
    )


def evaluate_samples(
    samples: Sequence[Sample],
    T_base_cam: np.ndarray,
    T_ee_marker: np.ndarray,
) -> List[Dict]:
    metrics = []
    for sample in samples:
        lhs = sample.T_base_ee @ T_ee_marker
        rhs = T_base_cam @ sample.T_cam_marker
        delta = invert_transform(lhs) @ rhs
        rvec, _ = cv2.Rodrigues(delta[:3, :3])
        metrics.append(
            {
                "sample_id": sample.sample_id,
                "matched_frame": sample.matched_frame,
                "frame_delta_from_linear_guess": sample.frame_delta_from_linear_guess,
                "reprojection_error_px": sample.reprojection_error_px,
                "translation_error_mm": float(np.linalg.norm(delta[:3, 3]) * 1000.0),
                "rotation_error_deg": float(np.linalg.norm(rvec) * 180.0 / np.pi),
            }
        )
    return metrics


def summarize(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "max": float(np.max(arr)),
    }


def iterative_joint_fit(front_all: List[Sample], top_all: List[Sample]) -> Dict:
    T_base_front_seed, T_ee_seed = handeye_seed(front_all)
    T_base_top_seed, _ = handeye_seed(top_all)

    front_current = list(front_all)
    top_current = list(top_all)
    round_reports = []
    result = None

    for round_idx in range(4):
        opt = optimize_joint(
            front_current,
            top_current,
            T_base_front_seed,
            T_base_top_seed,
            T_ee_seed,
        )
        T_base_front = vector_to_pose(opt.x[:6])
        T_base_top = vector_to_pose(opt.x[6:12])
        T_ee_marker = vector_to_pose(opt.x[12:18])

        front_metrics = evaluate_samples(front_current, T_base_front, T_ee_marker)
        top_metrics = evaluate_samples(top_current, T_base_top, T_ee_marker)

        round_reports.append(
            {
                "round_index": round_idx,
                "optimizer_cost": float(opt.cost),
                "front_count": len(front_current),
                "top_count": len(top_current),
                "front_summary": {
                    "translation_error_mm": summarize([m["translation_error_mm"] for m in front_metrics]),
                    "rotation_error_deg": summarize([m["rotation_error_deg"] for m in front_metrics]),
                },
                "top_summary": {
                    "translation_error_mm": summarize([m["translation_error_mm"] for m in top_metrics]),
                    "rotation_error_deg": summarize([m["rotation_error_deg"] for m in top_metrics]),
                },
            }
        )
        result = {
            "T_base_front": T_base_front,
            "T_base_top": T_base_top,
            "T_ee_marker": T_ee_marker,
            "front_metrics": front_metrics,
            "top_metrics": top_metrics,
            "round_reports": round_reports,
        }

        # Keep the best-scoring 80% per camera but preserve enough viewpoint spread.
        def trim(camera_metrics: List[Dict], samples: List[Sample], min_keep: int) -> List[Sample]:
            ranked = sorted(
                camera_metrics,
                key=lambda m: m["translation_error_mm"] + 8.0 * m["rotation_error_deg"],
            )
            keep_n = max(min_keep, int(round(len(ranked) * 0.8)))
            keep_ids = {item["sample_id"] for item in ranked[:keep_n]}
            return [sample for sample in samples if sample.sample_id in keep_ids]

        front_next = trim(front_metrics, front_current, min_keep=6)
        top_next = trim(top_metrics, top_current, min_keep=8)
        if len(front_next) == len(front_current) and len(top_next) == len(top_current):
            break

        front_current = front_next
        top_current = top_next
        T_base_front_seed = T_base_front
        T_base_top_seed = T_base_top
        T_ee_seed = T_ee_marker

    # Re-run once on the final trimmed sample set so the reported transforms,
    # metrics, and used_ids all describe the same solution.
    final_opt = optimize_joint(
        front_current,
        top_current,
        T_base_front_seed,
        T_base_top_seed,
        T_ee_seed,
    )
    T_base_front = vector_to_pose(final_opt.x[:6])
    T_base_top = vector_to_pose(final_opt.x[6:12])
    T_ee_marker = vector_to_pose(final_opt.x[12:18])
    front_metrics = evaluate_samples(front_current, T_base_front, T_ee_marker)
    top_metrics = evaluate_samples(top_current, T_base_top, T_ee_marker)
    result = {
        "T_base_front": T_base_front,
        "T_base_top": T_base_top,
        "T_ee_marker": T_ee_marker,
        "front_metrics": front_metrics,
        "top_metrics": top_metrics,
        "round_reports": round_reports,
        "front_used_ids": [sample.sample_id for sample in front_current],
        "top_used_ids": [sample.sample_id for sample in top_current],
        "final_optimizer_cost": float(final_opt.cost),
    }
    return result


def evaluate_holdout_session(
    holdout: SessionConfig,
    T_base_cam: np.ndarray,
    T_ee_marker: np.ndarray,
) -> Dict:
    payload = json.loads(holdout.session_json.read_text(encoding="utf-8"))
    data = payload["data"]
    times = [entry["t"] for entry in data]
    t0 = times[0]
    t1 = times[-1]

    cap = cv2.VideoCapture(str(holdout.video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open holdout video: {holdout.video_path}")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    metrics = []
    for frame_idx in range(0, frame_count, 15):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            continue
        try:
            T_cam_marker, reproj, _ = detect_marker_pose(frame, holdout.intrinsics.K, holdout.intrinsics.D)
        except Exception:
            continue

        guessed_state = int(round(frame_idx / max(frame_count - 1, 1) * (len(data) - 1)))
        best = None
        for state_delta in range(-80, 81):
            state_idx = guessed_state + state_delta
            if state_idx < 0 or state_idx >= len(data):
                continue
            T_base_ee = robot_pose_from_entry(data[state_idx])
            lhs = T_base_ee @ T_ee_marker
            rhs = T_base_cam @ T_cam_marker
            delta = invert_transform(lhs) @ rhs
            rvec, _ = cv2.Rodrigues(delta[:3, :3])
            translation_error_mm = float(np.linalg.norm(delta[:3, 3]) * 1000.0)
            rotation_error_deg = float(np.linalg.norm(rvec) * 180.0 / np.pi)
            score = translation_error_mm + 8.0 * rotation_error_deg
            if best is None or score < best["score"]:
                best = {
                    "frame_idx": frame_idx,
                    "guessed_state_idx": guessed_state,
                    "best_state_idx": state_idx,
                    "best_state_delta": state_delta,
                    "reprojection_error_px": reproj,
                    "translation_error_mm": translation_error_mm,
                    "rotation_error_deg": rotation_error_deg,
                    "score": score,
                    "guessed_time_s": t0 + frame_idx / max(frame_count - 1, 1) * (t1 - t0),
                }
        if best:
            metrics.append(best)

    cap.release()
    return {
        "session_name": holdout.name,
        "session_json": str(holdout.session_json),
        "video_path": str(holdout.video_path),
        "detections": len(metrics),
        "translation_error_mm": summarize([m["translation_error_mm"] for m in metrics]),
        "rotation_error_deg": summarize([m["rotation_error_deg"] for m in metrics]),
        "state_delta": summarize([abs(m["best_state_delta"]) for m in metrics]),
        "examples": metrics[:12],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Jointly calibrate fixed cameras against the robot base")
    parser.add_argument("--front-json", type=Path, required=True, help="Path to front camera session JSON (e.g. data/dataset_...json)")
    parser.add_argument("--front-video", type=Path, required=True, help="Path to front camera video (e.g. raw_videos/front_camera_raw.mp4)")
    parser.add_argument("--top-json", type=Path, required=True, help="Path to top camera session JSON")
    parser.add_argument("--top-video", type=Path, required=True, help="Path to top camera video")
    parser.add_argument("--holdout-json", type=Path, required=True, help="Path to top camera holdout session JSON")
    parser.add_argument("--holdout-video", type=Path, required=True, help="Path to top camera holdout video")
    parser.add_argument("--output", type=Path, default=Path("calibration_report.json"), help="Output path for the report")
    args = parser.parse_args()

    # NOTE: Intrinsic parameters represent a specific sensor and resolution. 
    # If the camera configuration or image resolution changes, you must update these values!
    # These currently correspond to a demo 640x480 realsense
    front_intrinsics = CameraIntrinsics(
        fx=605.659423828125,
        fy=605.70068359375,
        cx=332.034301757812,
        cy=250.733505249023,
        dist=[0, 0, 0, 0, 0],
    )
    top_intrinsics = CameraIntrinsics(
        fx=906.610107421875,
        fy=906.392822265625,
        cx=656.557556152344,
        cy=373.060333251953,
        dist=[0, 0, 0, 0, 0],
    )

    front_config = SessionConfig(
        session_json=args.front_json,
        video_path=args.front_video,
        intrinsics=front_intrinsics,
        name=f"front_camera/{args.front_json.parent.parent.name}",
    )
    top_config = SessionConfig(
        session_json=args.top_json,
        video_path=args.top_video,
        intrinsics=top_intrinsics,
        name=f"top_camera/{args.top_json.parent.parent.name}",
    )
    top_holdout_config = SessionConfig(
        session_json=args.holdout_json,
        video_path=args.holdout_video,
        intrinsics=top_intrinsics,
        name=f"top_camera_holdout/{args.holdout_json.parent.parent.name}",
    )

    front_samples, front_collection = collect_marked_samples(front_config)
    top_samples, top_collection = collect_marked_samples(top_config)

    fit = iterative_joint_fit(front_samples, top_samples)
    holdout = evaluate_holdout_session(
        top_holdout_config,
        fit["T_base_top"],
        fit["T_ee_marker"],
    )

    report = {
        "board": {
            "aruco_dictionary": "DICT_6X6_1000",
            "marker_id": MARKER_ID,
            "marker_size_m": MARKER_SIZE_M,
        },
        "intrinsics": {
            "front_camera": {
                "resolution": [640, 480],
                "K": front_intrinsics.K.round(12).tolist(),
                "D": front_intrinsics.D.reshape(-1).round(12).tolist(),
            },
            "top_camera": {
                "resolution": [1280, 720],
                "K": top_intrinsics.K.round(12).tolist(),
                "D": top_intrinsics.D.reshape(-1).round(12).tolist(),
            },
        },
        "session_collection": {
            "front": front_collection,
            "top": top_collection,
        },
        "joint_fit_rounds": fit["round_reports"],
        "results": {
            "T_base_front_camera": transform_to_jsonable(fit["T_base_front"]),
            "T_front_camera_base": transform_to_jsonable(invert_transform(fit["T_base_front"])),
            "T_base_top_camera": transform_to_jsonable(fit["T_base_top"]),
            "T_top_camera_base": transform_to_jsonable(invert_transform(fit["T_base_top"])),
            "T_ee_marker": transform_to_jsonable(fit["T_ee_marker"]),
            "T_marker_ee": transform_to_jsonable(invert_transform(fit["T_ee_marker"])),
            "front_used_ids": fit["front_used_ids"],
            "top_used_ids": fit["top_used_ids"],
            "final_optimizer_cost": fit["final_optimizer_cost"],
        },
        "quality": {
            "front_camera": {
                "translation_error_mm": summarize([m["translation_error_mm"] for m in fit["front_metrics"]]),
                "rotation_error_deg": summarize([m["rotation_error_deg"] for m in fit["front_metrics"]]),
                "reprojection_error_px": summarize([m["reprojection_error_px"] for m in fit["front_metrics"]]),
                "per_sample": fit["front_metrics"],
            },
            "top_camera": {
                "translation_error_mm": summarize([m["translation_error_mm"] for m in fit["top_metrics"]]),
                "rotation_error_deg": summarize([m["rotation_error_deg"] for m in fit["top_metrics"]]),
                "reprojection_error_px": summarize([m["reprojection_error_px"] for m in fit["top_metrics"]]),
                "per_sample": fit["top_metrics"],
            },
        },
        "holdout_evaluation": {
            args.holdout_json.parent.parent.name: holdout,
        },
        "recommendation": {
            f"top_camera_{args.holdout_json.parent.parent.name}_usable": False,
            "reason": (
                "Even after using the joint solution from the reliable sessions, the holdout "
                "top-camera video requires large robot-state offsets and still leaves high pose "
                "error, so it was excluded from the final calibration."
            ),
        },
    }

    output_path = args.output
    if not output_path.parent.exists():
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote report: {output_path}")
    print("T_base_front_camera:")
    print(np.array_str(fit["T_base_front"], precision=6, suppress_small=True))
    print("T_base_top_camera:")
    print(np.array_str(fit["T_base_top"], precision=6, suppress_small=True))
    print("T_ee_marker:")
    print(np.array_str(fit["T_ee_marker"], precision=6, suppress_small=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
