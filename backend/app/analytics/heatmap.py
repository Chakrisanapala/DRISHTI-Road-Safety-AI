from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np


SEVERITY_WEIGHTS: Dict[str, float] = {
    "Critical": 4.0,
    "High": 3.0,
    "Moderate": 2.0,
    "Low": 1.0,
    "Insufficient evidence": 0.4,
}


def compute_spatial_heatmap_data(
    frame_width: int,
    frame_height: int,
    events: Sequence[Dict[str, Any]],
    trajectory_points: Sequence[Dict[str, Any]],
    conflict_zones: Optional[Sequence[Dict[str, Any]]] = None,
    grid_cols: int = 24,
    grid_rows: int = 14,
) -> Dict[str, Any]:
    """
    Compute spatial conflict density, traffic exposure volume, and exposure-normalized
    conflict rate (conflicts per 100 tracked observations) across an image grid and defined zones.
    """
    conflict_grid = np.zeros((grid_rows, grid_cols), dtype=np.float64)
    raw_count_grid = np.zeros((grid_rows, grid_cols), dtype=np.int32)
    exposure_grid = np.zeros((grid_rows, grid_cols), dtype=np.int32)

    cell_w = max(1.0, frame_width / grid_cols)
    cell_h = max(1.0, frame_height / grid_rows)

    for pt in trajectory_points:
        u = float(pt["ground_u"])
        v = float(pt["ground_v"])
        col = min(grid_cols - 1, max(0, int(u // cell_w)))
        row = min(grid_rows - 1, max(0, int(v // cell_h)))
        exposure_grid[row, col] += 1

    for ev in events:
        u = float(ev["image_u"])
        v = float(ev["image_v"])
        col = min(grid_cols - 1, max(0, int(u // cell_w)))
        row = min(grid_rows - 1, max(0, int(v // cell_h)))
        w = SEVERITY_WEIGHTS.get(str(ev.get("risk_level", "Low")), 1.0)
        conflict_grid[row, col] += w
        raw_count_grid[row, col] += 1

    # Exposure-normalized rate (only reliable where cell has >= 5 tracked observations)
    rate_grid = np.zeros((grid_rows, grid_cols), dtype=np.float64)
    min_exposure_for_rate = 5
    for r in range(grid_rows):
        for c in range(grid_cols):
            if exposure_grid[r, c] >= min_exposure_for_rate and raw_count_grid[r, c] > 0:
                rate_grid[r, c] = round((raw_count_grid[r, c] / exposure_grid[r, c]) * 100.0, 2)

    zone_stats: List[Dict[str, Any]] = []
    for cz in conflict_zones or []:
        zid = cz["id"]
        zname = cz["name"]
        poly = np.asarray(cz.get("polygon_px") or [], dtype=np.float32)
        z_events = [e for e in events if e.get("conflict_zone_id") == zid]
        # Fallback spatial containment check if events happened inside zone polygon
        if len(poly) >= 3:
            poly_i = poly.reshape((-1, 1, 2))
            extra_events = [
                e
                for e in events
                if e.get("conflict_zone_id") != zid
                and cv2.pointPolygonTest(poly_i, (float(e["image_u"]), float(e["image_v"])), False) >= 0
            ]
            z_events = z_events + extra_events
            exposure_obs = sum(
                1
                for pt in trajectory_points
                if cv2.pointPolygonTest(poly_i, (float(pt["ground_u"]), float(pt["ground_v"])), False) >= 0
            )
        else:
            exposure_obs = 0

        crit_n = sum(1 for e in z_events if e.get("risk_level") == "Critical")
        high_n = sum(1 for e in z_events if e.get("risk_level") == "High")
        norm_rate = (
            round((len(z_events) / exposure_obs) * 100.0, 2)
            if exposure_obs >= min_exposure_for_rate
            else None
        )
        zone_stats.append(
            {
                "zone_id": zid,
                "zone_name": zname,
                "total_conflicts": len(z_events),
                "critical_count": crit_n,
                "high_count": high_n,
                "exposure_observations": exposure_obs,
                "conflicts_per_100_observations": norm_rate,
            }
        )

    # Identify hotspots for summary cards
    hotspots: List[Dict[str, Any]] = []
    for r in range(grid_rows):
        for c in range(grid_cols):
            if raw_count_grid[r, c] > 0:
                hotspots.append(
                    {
                        "row": r,
                        "col": c,
                        "center_u": round((c + 0.5) * cell_w, 1),
                        "center_v": round((r + 0.5) * cell_h, 1),
                        "conflict_count": int(raw_count_grid[r, c]),
                        "severity_weight": round(float(conflict_grid[r, c]), 2),
                        "exposure_observations": int(exposure_grid[r, c]),
                        "exposure_normalized_rate": float(rate_grid[r, c])
                        if exposure_grid[r, c] >= min_exposure_for_rate
                        else None,
                    }
                )
    hotspots.sort(key=lambda h: (-h["severity_weight"], -h["conflict_count"]))

    return {
        "grid_cols": grid_cols,
        "grid_rows": grid_rows,
        "frame_width": frame_width,
        "frame_height": frame_height,
        "min_exposure_for_rate": min_exposure_for_rate,
        "conflict_weight_grid": conflict_grid.tolist(),
        "conflict_count_grid": raw_count_grid.tolist(),
        "exposure_grid": exposure_grid.tolist(),
        "normalized_rate_grid": rate_grid.tolist(),
        "zone_stats": zone_stats,
        "top_hotspots": hotspots[:8],
    }


def render_heatmap_overlay(
    background_bgr: np.ndarray,
    events: Sequence[Dict[str, Any]],
    output_path: Path,
    conflict_zones: Optional[Sequence[Dict[str, Any]]] = None,
) -> Path:
    """Render Gaussian-smoothed spatial conflict heatmap onto the original video frame."""
    h, w = background_bgr.shape[:2]
    heat = np.zeros((h, w), dtype=np.float32)

    sigma = max(24.0, min(w, h) * 0.065)
    for ev in events:
        u = int(round(float(ev["image_u"])))
        v = int(round(float(ev["image_v"])))
        if 0 <= u < w and 0 <= v < h:
            weight = SEVERITY_WEIGHTS.get(str(ev.get("risk_level", "Low")), 1.0)
            cv2.circle(heat, (u, v), int(sigma * 0.5), float(weight), -1)

    if float(np.max(heat)) > 0:
        ksize = int(sigma * 2.5) | 1
        heat_blur = cv2.GaussianBlur(heat, (ksize, ksize), sigmaX=sigma * 0.65)
        heat_norm = np.uint8(np.clip((heat_blur / (np.max(heat_blur) + 1e-6)) * 255.0, 0, 255))
        heat_color = cv2.applyColorMap(heat_norm, cv2.COLORMAP_JET)
        mask = (heat_norm > 18).astype(np.float32)[..., None] * 0.58
        blended = background_bgr.astype(np.float32) * (1.0 - mask) + heat_color.astype(np.float32) * mask
        canvas = np.clip(blended, 0, 255).astype(np.uint8)
    else:
        canvas = background_bgr.copy()

    for cz in conflict_zones or []:
        poly = np.round(np.asarray(cz.get("polygon_px") or [], dtype=np.float64)).astype(np.int32)
        if len(poly) >= 3:
            cv2.polylines(canvas, [poly], True, (20, 184, 166), 2, cv2.LINE_AA)

    for ev in events:
        u = int(round(float(ev["image_u"])))
        v = int(round(float(ev["image_v"])))
        risk = str(ev.get("risk_level", "Low"))
        color = (38, 38, 220) if risk == "Critical" else (6, 119, 217) if risk == "High" else (235, 99, 37)
        cv2.circle(canvas, (u, v), 8, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, (u, v), 6, color, -1, cv2.LINE_AA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)
    return output_path
