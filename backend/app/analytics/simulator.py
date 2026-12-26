from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.safety.engine import EnrichedPoint, EnrichedTrack, analyze_safety_interactions
from app.safety.risk_classifier import RiskThresholds


VEHICLE_SPEED_CLASSES = {"motorcycle", "motorcycle_rider", "car", "bus", "truck", "bicycle", "cyclist"}
PEDESTRIAN_CLASSES = {"pedestrian", "ambiguous_person_rider"}


def _clone_and_transform_tracks(
    tracks: Sequence[EnrichedTrack],
    speed_scale_factor: float,
    pedestrian_time_shift_sec: float,
    crossing_shift_m: float,
    interaction_gap_delta_sec: float,
) -> List[EnrichedTrack]:
    """
    Create counterfactual modified trajectories under stated kinematic assumptions:
    - Vehicle speed scaling slows/accelerates motorized tracks proportionally along their path
      relative to each track's entry timestamp (t_new = t0 + (t - t0) / speed_scale_factor).
    - Pedestrian timing shift + interaction gap shifts pedestrian arrival/departure timestamps.
    - Crossing relocation translates pedestrian crossing paths laterally along world X (m).
    """
    scale = max(0.35, min(1.5, float(speed_scale_factor)))
    total_ped_shift = float(pedestrian_time_shift_sec) + float(interaction_gap_delta_sec)
    shift_x = float(crossing_shift_m)

    modified: List[EnrichedTrack] = []
    for trk in tracks:
        if not trk.points:
            continue
        t0 = trk.points[0].timestamp_sec
        is_ped = trk.semantic_class in PEDESTRIAN_CLASSES
        is_veh = trk.semantic_class in VEHICLE_SPEED_CLASSES

        new_pts: List[EnrichedPoint] = []
        for idx, pt in enumerate(trk.points):
            t_new = pt.timestamp_sec
            vx_new = pt.vx_mps
            vy_new = pt.vy_mps
            spd_new = pt.speed_mps
            wx_new = pt.world_x
            wy_new = pt.world_y

            if is_veh and abs(scale - 1.0) > 1e-4:
                t_new = t0 + (pt.timestamp_sec - t0) / scale
                if vx_new is not None and vy_new is not None:
                    vx_new = round(vx_new * scale, 3)
                    vy_new = round(vy_new * scale, 3)
                    spd_new = round(math.hypot(vx_new, vy_new), 3)

            if is_ped:
                t_new = pt.timestamp_sec + total_ped_shift
                if wx_new is not None and abs(shift_x) > 1e-4:
                    wx_new = round(wx_new + shift_x, 4)

            new_pts.append(
                EnrichedPoint(
                    frame_idx=idx,  # re-indexed monotonically per counterfactual timeline alignment
                    timestamp_sec=round(t_new, 4),
                    bbox=list(pt.bbox),
                    ground_u=pt.ground_u,
                    ground_v=pt.ground_v,
                    world_x=wx_new,
                    world_y=wy_new,
                    vx_mps=vx_new,
                    vy_mps=vy_new,
                    speed_mps=spd_new,
                    speed_px_per_sec=pt.speed_px_per_sec,
                    heading_deg=pt.heading_deg,
                    confidence=pt.confidence,
                    is_predicted=pt.is_predicted,
                )
            )

        modified.append(
            EnrichedTrack(
                track_id=trk.track_id,
                semantic_class=trk.semantic_class,
                raw_class=trk.raw_class,
                mean_confidence=trk.mean_confidence,
                rider_association_score=trk.rider_association_score,
                uncertainty_flag=trk.uncertainty_flag,
                associated_vehicle_track_id=trk.associated_vehicle_track_id,
                points=new_pts,
            )
        )

    # Align counterfactual evaluations on uniform 0.2s temporal grid so TTC shares matching frame indices
    return _resample_tracks_for_counterfactual(modified, dt_step=0.2)


def _resample_tracks_for_counterfactual(tracks: Sequence[EnrichedTrack], dt_step: float = 0.2) -> List[EnrichedTrack]:
    """Interpolate counterfactual world positions/velocities onto common discrete evaluation steps."""
    if not tracks:
        return []
    t_min = min(t.points[0].timestamp_sec for t in tracks if t.points)
    resampled: List[EnrichedTrack] = []

    for trk in tracks:
        pts = trk.points
        if len(pts) < 2:
            resampled.append(trk)
            continue
        t_start = pts[0].timestamp_sec
        t_end = pts[-1].timestamp_sec
        new_pts: List[EnrichedPoint] = []
        k_start = max(0, int(math.ceil((t_start - t_min) / dt_step)))
        k_end = max(k_start, int(math.floor((t_end - t_min) / dt_step)))

        p_idx = 0
        for k in range(k_start, k_end + 1):
            tq = t_min + k * dt_step
            while p_idx < len(pts) - 2 and pts[p_idx + 1].timestamp_sec < tq:
                p_idx += 1
            p0, p1 = pts[p_idx], pts[min(p_idx + 1, len(pts) - 1)]
            span = max(1e-6, p1.timestamp_sec - p0.timestamp_sec)
            alpha = max(0.0, min(1.0, (tq - p0.timestamp_sec) / span)) if p1 != p0 else 0.0

            def _lerp(a: Optional[float], b: Optional[float]) -> Optional[float]:
                if a is None or b is None:
                    return a
                return round(a + alpha * (b - a), 4)

            new_pts.append(
                EnrichedPoint(
                    frame_idx=k,
                    timestamp_sec=round(tq, 4),
                    bbox=p0.bbox,
                    ground_u=p0.ground_u + alpha * (p1.ground_u - p0.ground_u),
                    ground_v=p0.ground_v + alpha * (p1.ground_v - p0.ground_v),
                    world_x=_lerp(p0.world_x, p1.world_x),
                    world_y=_lerp(p0.world_y, p1.world_y),
                    vx_mps=_lerp(p0.vx_mps, p1.vx_mps),
                    vy_mps=_lerp(p0.vy_mps, p1.vy_mps),
                    speed_mps=_lerp(p0.speed_mps, p1.speed_mps),
                    speed_px_per_sec=p0.speed_px_per_sec,
                    heading_deg=p0.heading_deg,
                    confidence=p0.confidence,
                    is_predicted=p0.is_predicted or p1.is_predicted,
                )
            )

        if len(new_pts) >= 2:
            resampled.append(
                EnrichedTrack(
                    track_id=trk.track_id,
                    semantic_class=trk.semantic_class,
                    raw_class=trk.raw_class,
                    mean_confidence=trk.mean_confidence,
                    rider_association_score=trk.rider_association_score,
                    uncertainty_flag=trk.uncertainty_flag,
                    associated_vehicle_track_id=trk.associated_vehicle_track_id,
                    points=new_pts,
                )
            )
        else:
            resampled.append(trk)

    return resampled


def _summarize_output(out) -> Dict[str, Any]:
    valid_ttcs = [e.min_ttc_sec for e in out.events if e.min_ttc_sec is not None]
    valid_pets = [e.pet_sec for e in out.events if e.pet_sec is not None]
    seps = [e.min_predicted_separation_m for e in out.events if e.min_predicted_separation_m is not None]
    severity_counts: Dict[str, int] = {"Critical": 0, "High": 0, "Moderate": 0, "Low": 0, "Insufficient evidence": 0}
    for e in out.events:
        severity_counts[e.risk_level] = severity_counts.get(e.risk_level, 0) + 1

    return {
        "eligible_interactions": out.eligible_interactions,
        "near_miss_count": out.near_miss_count,
        "critical_count": out.critical_count,
        "min_ttc_sec": round(min(valid_ttcs), 3) if valid_ttcs else None,
        "mean_ttc_sec": round(sum(valid_ttcs) / len(valid_ttcs), 3) if valid_ttcs else None,
        "min_pet_sec": round(min(valid_pets), 3) if valid_pets else None,
        "mean_pet_sec": round(sum(valid_pets) / len(valid_pets), 3) if valid_pets else None,
        "min_predicted_separation_m": round(min(seps), 3) if seps else None,
        "severity_breakdown": severity_counts,
        "events": [
            {
                "track_id_a": e.track_id_a,
                "track_id_b": e.track_id_b,
                "role_a": e.role_a,
                "role_b": e.role_b,
                "min_ttc_sec": e.min_ttc_sec,
                "pet_sec": e.pet_sec,
                "min_predicted_separation_m": e.min_predicted_separation_m,
                "risk_level": e.risk_level,
                "explanation_text": e.explanation_text,
            }
            for e in out.events
        ],
    }


def run_intervention_simulation(
    tracks: Sequence[EnrichedTrack],
    is_calibrated: bool,
    conflict_zones: Optional[Sequence[Tuple[str, str, List[List[float]]]]],
    speed_scale_factor: float = 0.75,
    pedestrian_time_shift_sec: float = 0.0,
    crossing_shift_m: float = 0.0,
    interaction_gap_delta_sec: float = 0.0,
    thresholds: Optional[RiskThresholds] = None,
) -> Dict[str, Any]:
    """
    Re-evaluate surrogate safety measures under hypothetical traffic-engineering interventions.
    Explicitly labels all results as hypothetical and reports assumptions and limitations.
    """
    if not is_calibrated:
        raise ValueError(
            "Intervention simulation requires valid metric camera calibration (homography)."
        )

    baseline_tracks = _resample_tracks_for_counterfactual(tracks, dt_step=0.2)
    orig_out = analyze_safety_interactions(
        baseline_tracks, is_calibrated=True, conflict_zones=conflict_zones, thresholds=thresholds
    )
    mod_tracks = _clone_and_transform_tracks(
        tracks,
        speed_scale_factor=speed_scale_factor,
        pedestrian_time_shift_sec=pedestrian_time_shift_sec,
        crossing_shift_m=crossing_shift_m,
        interaction_gap_delta_sec=interaction_gap_delta_sec,
    )

    shifted_zones: List[Tuple[str, str, List[List[float]]]] = []
    for zid, zname, poly in conflict_zones or []:
        shifted_zones.append((zid, zname, [[p[0] + crossing_shift_m, p[1]] for p in poly]))

    sim_out = analyze_safety_interactions(
        mod_tracks, is_calibrated=True, conflict_zones=shifted_zones, thresholds=thresholds
    )

    orig_sum = _summarize_output(orig_out)
    sim_sum = _summarize_output(sim_out)

    assumptions = [
        "HYPOTHETICAL COUNTERFACTUAL: Simulated values reflect kinematic rescaling of observed trajectories, not measured real-world trials.",
        f"Motorized approach speed scaled by {speed_scale_factor:.2f}x along each vehicle's observed spatial path.",
        f"Pedestrian crossing timing shifted by {pedestrian_time_shift_sec + interaction_gap_delta_sec:+.2f} s; crosswalk shifted by {crossing_shift_m:+.2f} m along road X-axis.",
        "Assumes other road users do not change paths or secondary braking behavior in response to the intervention.",
        "Does not predict crash-reduction percentages or establish causal effectiveness.",
    ]

    return {
        "hypothetical_notice": "HYPOTHETICAL SCENARIO ANALYSIS — NOT A CAUSAL OR REAL-WORLD CRASH PREDICTION.",
        "parameters": {
            "speed_scale_factor": speed_scale_factor,
            "pedestrian_time_shift_sec": pedestrian_time_shift_sec,
            "crossing_shift_m": crossing_shift_m,
            "interaction_gap_delta_sec": interaction_gap_delta_sec,
        },
        "original": orig_sum,
        "simulated": sim_sum,
        "deltas": {
            "near_miss_count_delta": sim_sum["near_miss_count"] - orig_sum["near_miss_count"],
            "critical_count_delta": sim_sum["critical_count"] - orig_sum["critical_count"],
            "min_ttc_delta_sec": (
                round(sim_sum["min_ttc_sec"] - orig_sum["min_ttc_sec"], 3)
                if sim_sum["min_ttc_sec"] is not None and orig_sum["min_ttc_sec"] is not None
                else None
            ),
            "min_pet_delta_sec": (
                round(sim_sum["min_pet_sec"] - orig_sum["min_pet_sec"], 3)
                if sim_sum["min_pet_sec"] is not None and orig_sum["min_pet_sec"] is not None
                else None
            ),
        },
        "assumptions": assumptions,
    }
