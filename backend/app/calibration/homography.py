from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class CalibrationResult:
    is_valid: bool
    homography_matrix: Optional[List[List[float]]]
    reprojection_error_m: Optional[float]
    reprojection_error_px: Optional[float]
    condition_number: Optional[float]
    validation_message: str


def _min_normalized_triangle_ratio(points: np.ndarray) -> float:
    """Return smallest normalized triangle area ratio across all triples of points."""
    n = len(points)
    min_ratio = float("inf")
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                v1 = points[j] - points[i]
                v2 = points[k] - points[i]
                norm_prod = float(np.linalg.norm(v1) * np.linalg.norm(v2))
                if norm_prod < 1e-6:
                    return 0.0
                area2 = abs(float(v1[0] * v2[1] - v1[1] * v2[0]))
                ratio = area2 / norm_prod
                if ratio < min_ratio:
                    min_ratio = ratio
    return min_ratio


def _has_duplicate_points(points: np.ndarray, min_dist: float) -> bool:
    n = len(points)
    for i in range(n):
        for j in range(i + 1, n):
            if float(np.linalg.norm(points[i] - points[j])) < min_dist:
                return True
    return False


def _local_jacobian_det(H: np.ndarray, u: float, v: float) -> float:
    """Determinant of Jacobian of projective transform at pixel (u, v)."""
    w = H[2, 0] * u + H[2, 1] * v + H[2, 2]
    if abs(w) < 1e-9:
        return 0.0
    x = (H[0, 0] * u + H[0, 1] * v + H[0, 2]) / w
    y = (H[1, 0] * u + H[1, 1] * v + H[1, 2]) / w
    dx_du = (H[0, 0] - x * H[2, 0]) / w
    dx_dv = (H[0, 1] - x * H[2, 1]) / w
    dy_du = (H[1, 0] - y * H[2, 0]) / w
    dy_dv = (H[1, 1] - y * H[2, 1]) / w
    return float(dx_du * dy_dv - dx_dv * dy_du)


def validate_and_compute_homography(
    image_points: Sequence[Sequence[float]],
    world_points: Sequence[Sequence[float]],
) -> CalibrationResult:
    """Validate ground-plane point correspondences and compute planar homography."""
    if len(image_points) < 4 or len(world_points) < 4:
        return CalibrationResult(
            is_valid=False,
            homography_matrix=None,
            reprojection_error_m=None,
            reprojection_error_px=None,
            condition_number=None,
            validation_message="At least 4 non-collinear ground-plane point correspondences are required.",
        )

    if len(image_points) != len(world_points):
        return CalibrationResult(
            is_valid=False,
            homography_matrix=None,
            reprojection_error_m=None,
            reprojection_error_px=None,
            condition_number=None,
            validation_message="Image points and real-world points must have the same count.",
        )

    img_arr = np.asarray(image_points, dtype=np.float64)
    wld_arr = np.asarray(world_points, dtype=np.float64)
    if img_arr.shape[1] != 2 or wld_arr.shape[1] != 2:
        return CalibrationResult(
            is_valid=False,
            homography_matrix=None,
            reprojection_error_m=None,
            reprojection_error_px=None,
            condition_number=None,
            validation_message="Each calibration point must have exactly 2 coordinates.",
        )

    if not np.all(np.isfinite(img_arr)) or not np.all(np.isfinite(wld_arr)):
        return CalibrationResult(
            is_valid=False,
            homography_matrix=None,
            reprojection_error_m=None,
            reprojection_error_px=None,
            condition_number=None,
            validation_message="Calibration coordinates contain NaN or infinite values.",
        )

    if _has_duplicate_points(img_arr, min_dist=5.0):
        return CalibrationResult(
            is_valid=False,
            homography_matrix=None,
            reprojection_error_m=None,
            reprojection_error_px=None,
            condition_number=None,
            validation_message="Duplicate or overly close image points detected (< 5 px apart).",
        )

    if _has_duplicate_points(wld_arr, min_dist=0.1):
        return CalibrationResult(
            is_valid=False,
            homography_matrix=None,
            reprojection_error_m=None,
            reprojection_error_px=None,
            condition_number=None,
            validation_message="Duplicate or overly close real-world coordinates detected (< 0.1 m apart).",
        )

    if _min_normalized_triangle_ratio(img_arr) < 0.03:
        return CalibrationResult(
            is_valid=False,
            homography_matrix=None,
            reprojection_error_m=None,
            reprojection_error_px=None,
            condition_number=None,
            validation_message="Degenerate image geometry: at least three calibration points are nearly collinear.",
        )

    if _min_normalized_triangle_ratio(wld_arr) < 0.03:
        return CalibrationResult(
            is_valid=False,
            homography_matrix=None,
            reprojection_error_m=None,
            reprojection_error_px=None,
            condition_number=None,
            validation_message="Degenerate real-world geometry: at least three ground coordinates are nearly collinear.",
        )

    method = 0 if len(img_arr) == 4 else cv2.LMEDS
    H, _ = cv2.findHomography(img_arr, wld_arr, method=method)
    if H is None or not np.all(np.isfinite(H)):
        return CalibrationResult(
            is_valid=False,
            homography_matrix=None,
            reprojection_error_m=None,
            reprojection_error_px=None,
            condition_number=None,
            validation_message="Failed to solve planar homography from provided points.",
        )

    det_h = float(np.linalg.det(H))
    if abs(det_h) < 1e-12:
        return CalibrationResult(
            is_valid=False,
            homography_matrix=None,
            reprojection_error_m=None,
            reprojection_error_px=None,
            condition_number=None,
            validation_message="Singular homography matrix (determinant near zero).",
        )

    cond = float(np.linalg.cond(H))
    if not np.isfinite(cond) or cond > 1e7:
        return CalibrationResult(
            is_valid=False,
            homography_matrix=None,
            reprojection_error_m=None,
            reprojection_error_px=None,
            condition_number=cond if np.isfinite(cond) else None,
            validation_message="Ill-conditioned homography geometry (condition number exceeds safe limit).",
        )

    # Ensure consistent projective orientation across calibration points (rejects bow-tie / horizon flip)
    jac_signs = [_local_jacobian_det(H, float(pt[0]), float(pt[1])) for pt in img_arr]
    if any(abs(j) < 1e-11 for j in jac_signs):
        return CalibrationResult(
            is_valid=False,
            homography_matrix=None,
            reprojection_error_m=None,
            reprojection_error_px=None,
            condition_number=cond,
            validation_message="Degenerate projective mapping near horizon line within calibration region.",
        )
    if not (all(j > 0 for j in jac_signs) or all(j < 0 for j in jac_signs)):
        return CalibrationResult(
            is_valid=False,
            homography_matrix=None,
            reprojection_error_m=None,
            reprojection_error_px=None,
            condition_number=cond,
            validation_message="Self-intersecting or twisted point ordering detected. Match corner order consistently.",
        )

    H_inv = np.linalg.inv(H)
    proj_world = cv2.perspectiveTransform(img_arr.reshape(-1, 1, 2), H).reshape(-1, 2)
    proj_img = cv2.perspectiveTransform(wld_arr.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
    err_m = float(np.sqrt(np.mean(np.sum((proj_world - wld_arr) ** 2, axis=1))))
    err_px = float(np.sqrt(np.mean(np.sum((proj_img - img_arr) ** 2, axis=1))))

    if err_m > 1.0 or err_px > 25.0:
        return CalibrationResult(
            is_valid=False,
            homography_matrix=None,
            reprojection_error_m=err_m,
            reprojection_error_px=err_px,
            condition_number=cond,
            validation_message=(
                f"High reprojection error ({err_m:.3f} m / {err_px:.1f} px). "
                "Verify that all points lie on a single flat ground plane and match in order."
            ),
        )

    return CalibrationResult(
        is_valid=True,
        homography_matrix=H.tolist(),
        reprojection_error_m=round(err_m, 4),
        reprojection_error_px=round(err_px, 2),
        condition_number=round(cond, 2),
        validation_message=(
            f"Valid planar homography computed (RMS error: {err_m:.3f} m, {err_px:.2f} px)."
        ),
    )


def pixel_to_world(H: Sequence[Sequence[float]], u: float, v: float) -> Tuple[float, float]:
    mat = np.asarray(H, dtype=np.float64)
    pt = np.array([[[float(u), float(v)]]], dtype=np.float64)
    out = cv2.perspectiveTransform(pt, mat)[0, 0]
    return float(out[0]), float(out[1])


def world_to_pixel(H: Sequence[Sequence[float]], x: float, y: float) -> Tuple[float, float]:
    mat = np.linalg.inv(np.asarray(H, dtype=np.float64))
    pt = np.array([[[float(x), float(y)]]], dtype=np.float64)
    out = cv2.perspectiveTransform(pt, mat)[0, 0]
    return float(out[0]), float(out[1])


def transform_polygon_to_world(
    H: Sequence[Sequence[float]],
    polygon_px: Sequence[Sequence[float]],
) -> List[List[float]]:
    if not polygon_px:
        return []
    mat = np.asarray(H, dtype=np.float64)
    arr = np.asarray(polygon_px, dtype=np.float64).reshape(-1, 1, 2)
    out = cv2.perspectiveTransform(arr, mat).reshape(-1, 2)
    return [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in out]


def render_calibration_preview(
    frame_bgr: np.ndarray,
    H: Sequence[Sequence[float]],
    image_points: Sequence[Sequence[float]],
    world_points: Sequence[Sequence[float]],
    road_regions: Optional[List[Dict[str, Any]]] = None,
    conflict_zones: Optional[List[Dict[str, Any]]] = None,
) -> np.ndarray:
    """Create a side-by-side preview of projected ground grid and top-down BEV ground plane."""
    h_img, w_img = frame_bgr.shape[:2]
    left = frame_bgr.copy()
    mat = np.asarray(H, dtype=np.float64)
    mat_inv = np.linalg.inv(mat)

    wld_arr = np.asarray(world_points, dtype=np.float64)
    min_x, max_x = float(np.min(wld_arr[:, 0])) - 2.0, float(np.max(wld_arr[:, 0])) + 2.0
    min_y, max_y = float(np.min(wld_arr[:, 1])) - 2.0, float(np.max(wld_arr[:, 1])) + 2.0
    span_x = max(max_x - min_x, 4.0)
    span_y = max(max_y - min_y, 4.0)

    # Project 1-metre grid lines back onto camera frame
    grid_color = (212, 182, 6)  # Teal-amber in BGR
    for gx in np.arange(np.floor(min_x), np.ceil(max_x) + 1, 1.0):
        pts_w = np.array([[[gx, min_y]], [[gx, max_y]]], dtype=np.float64)
        pts_px = cv2.perspectiveTransform(pts_w, mat_inv).reshape(-1, 2)
        p1 = tuple(np.round(pts_px[0]).astype(int))
        p2 = tuple(np.round(pts_px[1]).astype(int))
        if all(abs(c) < 10000 for c in (*p1, *p2)):
            cv2.line(left, p1, p2, grid_color, 1, cv2.LINE_AA)
    for gy in np.arange(np.floor(min_y), np.ceil(max_y) + 1, 1.0):
        pts_w = np.array([[[min_x, gy]], [[max_x, gy]]], dtype=np.float64)
        pts_px = cv2.perspectiveTransform(pts_w, mat_inv).reshape(-1, 2)
        p1 = tuple(np.round(pts_px[0]).astype(int))
        p2 = tuple(np.round(pts_px[1]).astype(int))
        if all(abs(c) < 10000 for c in (*p1, *p2)):
            cv2.line(left, p1, p2, grid_color, 1, cv2.LINE_AA)

    # Draw road regions and conflict zones on camera view
    overlay = left.copy()
    for reg in road_regions or []:
        poly = reg.get("polygon_px") or []
        if len(poly) >= 3:
            pts = np.round(np.asarray(poly, dtype=np.float64)).astype(np.int32)
            cv2.fillPoly(overlay, [pts], (235, 99, 37))
            cv2.polylines(left, [pts], True, (235, 99, 37), 2, cv2.LINE_AA)
    for cz in conflict_zones or []:
        poly = cz.get("polygon_px") or []
        if len(poly) >= 3:
            pts = np.round(np.asarray(poly, dtype=np.float64)).astype(np.int32)
            cv2.fillPoly(overlay, [pts], (38, 120, 245))
            cv2.polylines(left, [pts], True, (0, 165, 255), 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.22, left, 0.78, 0, left)

    for idx, (ipt, wpt) in enumerate(zip(image_points, world_points), start=1):
        px = (int(round(ipt[0])), int(round(ipt[1])))
        cv2.circle(left, px, 7, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(left, px, 5, (37, 99, 235), -1, cv2.LINE_AA)
        cv2.putText(
            left,
            f"P{idx} ({wpt[0]:.1f}m,{wpt[1]:.1f}m)",
            (px[0] + 8, max(20, px[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            left,
            f"P{idx} ({wpt[0]:.1f}m,{wpt[1]:.1f}m)",
            (px[0] + 8, max(20, px[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (11, 23, 57),
            1,
            cv2.LINE_AA,
        )

    # Top-down BEV canvas on the right
    bev_w = max(420, int(round(h_img * 0.75)))
    bev = np.full((h_img, bev_w, 3), 248, dtype=np.uint8)
    pad = 44
    scale = min((bev_w - 2 * pad) / span_x, (h_img - 2 * pad) / span_y)

    def to_bev(xw: float, yw: float) -> Tuple[int, int]:
        bx = int(round(pad + (xw - min_x) * scale))
        by = int(round(h_img - pad - (yw - min_y) * scale))
        return bx, by

    for gx in np.arange(np.floor(min_x), np.ceil(max_x) + 1, 1.0):
        p1, p2 = to_bev(float(gx), min_y), to_bev(float(gx), max_y)
        cv2.line(bev, p1, p2, (226, 232, 240), 1)
    for gy in np.arange(np.floor(min_y), np.ceil(max_y) + 1, 1.0):
        p1, p2 = to_bev(min_x, float(gy)), to_bev(max_x, float(gy))
        cv2.line(bev, p1, p2, (226, 232, 240), 1)

    bev_overlay = bev.copy()
    for reg in road_regions or []:
        poly = reg.get("polygon_world") or transform_polygon_to_world(H, reg.get("polygon_px") or [])
        if len(poly) >= 3:
            pts = np.array([to_bev(p[0], p[1]) for p in poly], dtype=np.int32)
            cv2.fillPoly(bev_overlay, [pts], (219, 234, 254))
            cv2.polylines(bev, [pts], True, (37, 99, 235), 2, cv2.LINE_AA)
    for cz in conflict_zones or []:
        poly = cz.get("polygon_world") or transform_polygon_to_world(H, cz.get("polygon_px") or [])
        if len(poly) >= 3:
            pts = np.array([to_bev(p[0], p[1]) for p in poly], dtype=np.int32)
            cv2.fillPoly(bev_overlay, [pts], (254, 243, 199))
            cv2.polylines(bev, [pts], True, (217, 119, 6), 2, cv2.LINE_AA)
    cv2.addWeighted(bev_overlay, 0.5, bev, 0.5, 0, bev)

    for idx, wpt in enumerate(world_points, start=1):
        pt = to_bev(float(wpt[0]), float(wpt[1]))
        cv2.circle(bev, pt, 6, (13, 148, 136), -1, cv2.LINE_AA)
        cv2.putText(
            bev,
            f"P{idx} ({wpt[0]:.1f},{wpt[1]:.1f})",
            (pt[0] + 6, pt[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (11, 23, 57),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(bev, "Top-Down Ground Plane (1m grid)", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (11, 23, 57), 2, cv2.LINE_AA)

    left_resized = cv2.resize(left, (int(round(w_img * (h_img / h_img))), h_img))
    return np.hstack([left_resized, bev])
