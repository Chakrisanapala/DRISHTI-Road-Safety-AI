from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


# Default representative safety-envelope radii (metres), configurable via settings.
DEFAULT_ENVELOPE_RADII_M: Dict[str, float] = {
    "pedestrian": 0.45,
    "ambiguous_person_rider": 0.60,
    "motorcycle_rider": 0.80,
    "cyclist": 0.70,
    "motorcycle": 0.85,
    "bicycle": 0.70,
    "car": 1.35,
    "bus": 1.95,
    "truck": 2.00,
}


def envelope_radius_for_class(object_class: str, custom_radii: Optional[Dict[str, float]] = None) -> float:
    if custom_radii and object_class in custom_radii:
        return float(custom_radii[object_class])
    return DEFAULT_ENVELOPE_RADII_M.get(object_class, 0.85)


@dataclass
class TTCResult:
    ttc_sec: Optional[float]
    t_cpa_sec: Optional[float]
    predicted_separation_m: Optional[float]
    predicted_envelope_gap_m: Optional[float]
    current_distance_m: float
    closing_speed_mps: float
    collision_predicted: bool
    status: str
    uncertainty_note: Optional[str] = None


def compute_instantaneous_ttc(
    pos_a: Tuple[float, float],
    vel_a: Tuple[float, float],
    radius_a: float,
    pos_b: Tuple[float, float],
    vel_b: Tuple[float, float],
    radius_b: float,
    max_horizon_sec: float = 12.0,
    eps_vel: float = 0.05,
    has_uncertainty: bool = False,
) -> TTCResult:
    """
    Compute instantaneous Time-to-Collision (TTC) and Time-to-Closest-Approach (t_CPA)
    between two circular safety envelopes under a constant-velocity motion model.

    Distinguishes:
    - zero relative velocity
    - diverging trajectories (negative closest-approach time)
    - parallel movement without predicted collision
    - closest approach outside safety envelopes (predicted_separation > R_a + R_b)
    - actual collision course (ttc_sec <= t_cpa_sec)
    """
    dx = float(pos_a[0] - pos_b[0])
    dy = float(pos_a[1] - pos_b[1])
    dvx = float(vel_a[0] - vel_b[0])
    dvy = float(vel_a[1] - vel_b[1])

    r_sum = max(0.2, float(radius_a) + float(radius_b))
    dist_sq = dx * dx + dy * dy
    dist = math.sqrt(dist_sq)
    dv_sq = dvx * dvx + dvy * dvy
    dv_norm = math.sqrt(dv_sq)
    dot_pv = dx * dvx + dy * dvy

    uncertainty_note = (
        "Includes predicted/uncertain track state or ambiguous rider classification."
        if has_uncertainty
        else None
    )

    if dist <= r_sum:
        return TTCResult(
            ttc_sec=0.0,
            t_cpa_sec=0.0,
            predicted_separation_m=round(dist, 4),
            predicted_envelope_gap_m=0.0,
            current_distance_m=round(dist, 4),
            closing_speed_mps=round(-dot_pv / dv_norm if dv_norm > eps_vel else 0.0, 4),
            collision_predicted=True,
            status="already_overlapping",
            uncertainty_note=uncertainty_note,
        )

    if dv_norm < eps_vel:
        return TTCResult(
            ttc_sec=None,
            t_cpa_sec=None,
            predicted_separation_m=round(dist, 4),
            predicted_envelope_gap_m=round(max(0.0, dist - r_sum), 4),
            current_distance_m=round(dist, 4),
            closing_speed_mps=0.0,
            collision_predicted=False,
            status="zero_relative_velocity",
            uncertainty_note=uncertainty_note,
        )

    closing_speed = -dot_pv / dv_norm
    t_cpa_raw = -dot_pv / dv_sq

    if t_cpa_raw <= 0.0:
        return TTCResult(
            ttc_sec=None,
            t_cpa_sec=round(t_cpa_raw, 4),
            predicted_separation_m=round(dist, 4),
            predicted_envelope_gap_m=round(max(0.0, dist - r_sum), 4),
            current_distance_m=round(dist, 4),
            closing_speed_mps=round(closing_speed, 4),
            collision_predicted=False,
            status="diverging",
            uncertainty_note=uncertainty_note,
        )

    cpa_dx = dx + dvx * t_cpa_raw
    cpa_dy = dy + dvy * t_cpa_raw
    d_cpa = math.sqrt(cpa_dx * cpa_dx + cpa_dy * cpa_dy)
    env_gap = max(0.0, d_cpa - r_sum)

    # Check parallel co-directional motion
    va_norm = math.hypot(vel_a[0], vel_a[1])
    vb_norm = math.hypot(vel_b[0], vel_b[1])
    is_parallel = False
    if va_norm > 0.2 and vb_norm > 0.2:
        cos_theta = (vel_a[0] * vel_b[0] + vel_a[1] * vel_b[1]) / (va_norm * vb_norm)
        if cos_theta > 0.94:
            is_parallel = True

    if d_cpa > r_sum:
        return TTCResult(
            ttc_sec=None,
            t_cpa_sec=round(t_cpa_raw, 4),
            predicted_separation_m=round(d_cpa, 4),
            predicted_envelope_gap_m=round(env_gap, 4),
            current_distance_m=round(dist, 4),
            closing_speed_mps=round(closing_speed, 4),
            collision_predicted=False,
            status="parallel_no_collision" if is_parallel else "no_predicted_collision",
            uncertainty_note=uncertainty_note,
        )

    # Solve ||dp + t * dv||^2 = r_sum^2 -> a*t^2 + b*t + c = 0
    a = dv_sq
    b = 2.0 * dot_pv
    c = dist_sq - r_sum * r_sum
    discriminant = max(0.0, b * b - 4.0 * a * c)
    t_contact = (-b - math.sqrt(discriminant)) / (2.0 * a)

    if t_contact < 0.0:
        t_contact = 0.0

    if t_contact > max_horizon_sec:
        return TTCResult(
            ttc_sec=None,
            t_cpa_sec=round(t_cpa_raw, 4),
            predicted_separation_m=round(d_cpa, 4),
            predicted_envelope_gap_m=0.0,
            current_distance_m=round(dist, 4),
            closing_speed_mps=round(closing_speed, 4),
            collision_predicted=False,
            status="beyond_horizon",
            uncertainty_note=uncertainty_note,
        )

    return TTCResult(
        ttc_sec=round(t_contact, 4),
        t_cpa_sec=round(t_cpa_raw, 4),
        predicted_separation_m=round(d_cpa, 4),
        predicted_envelope_gap_m=0.0,
        current_distance_m=round(dist, 4),
        closing_speed_mps=round(closing_speed, 4),
        collision_predicted=True,
        status="collision_predicted",
        uncertainty_note=uncertainty_note,
    )
