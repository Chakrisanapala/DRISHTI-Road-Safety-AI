from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.calibration.homography import pixel_to_world
from app.safety.pet import PETResult, TrajectorySample, compute_pet_between_tracks
from app.safety.risk_classifier import RISK_RANK, RiskThresholds, classify_interaction_risk
from app.safety.ttc import TTCResult, compute_instantaneous_ttc, envelope_radius_for_class


TWO_WHEELER_CLASSES = {"motorcycle", "bicycle", "motorcycle_rider", "cyclist"}
VRU_CLASSES = {"pedestrian", "ambiguous_person_rider", "bicycle", "cyclist"}


def _human_role_label(semantic_class: str, track_id: int) -> str:
    prefix_map = {
        "pedestrian": f"Pedestrian P{track_id:02d}",
        "motorcycle": f"Motorcycle M{track_id:02d}",
        "motorcycle_rider": f"Motorcycle Rider MR{track_id:02d}",
        "bicycle": f"Bicycle B{track_id:02d}",
        "cyclist": f"Cyclist C{track_id:02d}",
        "car": f"Car V{track_id:02d}",
        "bus": f"Bus V{track_id:02d}",
        "truck": f"Truck V{track_id:02d}",
        "ambiguous_person_rider": f"Unresolved Person/Rider U{track_id:02d}",
    }
    return prefix_map.get(semantic_class, f"{semantic_class.title()} T{track_id:02d}")


@dataclass
class EnrichedPoint:
    frame_idx: int
    timestamp_sec: float
    bbox: List[float]
    ground_u: float
    ground_v: float
    world_x: Optional[float]
    world_y: Optional[float]
    vx_mps: Optional[float]
    vy_mps: Optional[float]
    speed_mps: Optional[float]
    speed_px_per_sec: float
    heading_deg: Optional[float]
    confidence: float
    is_predicted: bool


@dataclass
class EnrichedTrack:
    track_id: int
    semantic_class: str
    raw_class: str
    mean_confidence: float
    rider_association_score: Optional[float]
    uncertainty_flag: bool
    associated_vehicle_track_id: Optional[int]
    points: List[EnrichedPoint] = field(default_factory=list)

    @property
    def first_timestamp(self) -> float:
        return self.points[0].timestamp_sec if self.points else 0.0

    @property
    def last_timestamp(self) -> float:
        return self.points[-1].timestamp_sec if self.points else 0.0

    @property
    def observation_count(self) -> int:
        return sum(1 for p in self.points if not p.is_predicted)

    @property
    def predicted_count(self) -> int:
        return sum(1 for p in self.points if p.is_predicted)

    @property
    def mean_speed_mps(self) -> Optional[float]:
        vals = [p.speed_mps for p in self.points if p.speed_mps is not None]
        return round(float(np.mean(vals)), 3) if vals else None

    @property
    def max_speed_mps(self) -> Optional[float]:
        vals = [p.speed_mps for p in self.points if p.speed_mps is not None]
        return round(float(np.max(vals)), 3) if vals else None


@dataclass
class DetectedEvent:
    start_timestamp_sec: float
    peak_timestamp_sec: float
    end_timestamp_sec: float
    track_id_a: int
    track_id_b: int
    role_a: str
    role_b: str
    conflict_zone_id: Optional[str]
    conflict_zone_name: Optional[str]
    min_ttc_sec: Optional[float]
    t_cpa_sec: Optional[float]
    pet_sec: Optional[float]
    simultaneous_occupancy: bool
    min_predicted_separation_m: Optional[float]
    min_observed_distance_m: Optional[float]
    min_pixel_distance: float
    world_x: Optional[float]
    world_y: Optional[float]
    image_u: float
    image_v: float
    peak_frame_idx: int
    risk_level: str
    confidence_score: float
    limitations_text: str
    explanation_text: str


@dataclass
class SafetyAnalysisOutput:
    tracks: List[EnrichedTrack]
    events: List[DetectedEvent]
    eligible_interactions: int
    near_miss_count: int
    critical_count: int
    pedestrian_count: int
    two_wheeler_count: int
    ambiguous_rider_count: int
    data_quality: Dict[str, object]


def enrich_tracks_with_kinematics(
    raw_tracks: Sequence[dict],
    homography_matrix: Optional[Sequence[Sequence[float]]],
    velocity_window_sec: float = 0.8,
) -> List[EnrichedTrack]:
    """
    Project tracked ground-contact points into calibrated world coordinates (if valid H exists)
    and compute timestamp-accurate smoothed velocities via local linear regression.

    Without valid calibration, world coordinates and physical speeds remain None.
    """
    is_calibrated = homography_matrix is not None
    enriched: List[EnrichedTrack] = []

    for trk in raw_tracks:
        pts_raw = trk["points"]
        if not pts_raw:
            continue

        world_coords: List[Tuple[Optional[float], Optional[float]]] = []
        for p in pts_raw:
            if is_calibrated:
                wx, wy = pixel_to_world(homography_matrix, p["ground_u"], p["ground_v"])
                world_coords.append((wx, wy))
            else:
                world_coords.append((None, None))

        e_points: List[EnrichedPoint] = []
        for idx, p in enumerate(pts_raw):
            t_cur = float(p["timestamp_sec"])
            u_cur, v_cur = float(p["ground_u"]), float(p["ground_v"])

            # Pixel speed using closest prior point
            speed_px = 0.0
            if idx > 0:
                dt_px = max(1e-3, t_cur - float(pts_raw[idx - 1]["timestamp_sec"]))
                du = u_cur - float(pts_raw[idx - 1]["ground_u"])
                dv = v_cur - float(pts_raw[idx - 1]["ground_v"])
                speed_px = math.hypot(du, dv) / dt_px

            vx_mps: Optional[float] = None
            vy_mps: Optional[float] = None
            speed_mps: Optional[float] = None
            heading_deg: Optional[float] = None

            if is_calibrated:
                win_indices = [
                    j
                    for j, q in enumerate(pts_raw)
                    if abs(float(q["timestamp_sec"]) - t_cur) <= velocity_window_sec
                ]
                if len(win_indices) >= 2:
                    ts = np.array([float(pts_raw[j]["timestamp_sec"]) - t_cur for j in win_indices])
                    xs = np.array([float(world_coords[j][0]) for j in win_indices])
                    ys = np.array([float(world_coords[j][1]) for j in win_indices])
                    t_var = float(np.sum((ts - ts.mean()) ** 2))
                    if t_var > 1e-6:
                        vx_mps = float(np.sum((ts - ts.mean()) * (xs - xs.mean())) / t_var)
                        vy_mps = float(np.sum((ts - ts.mean()) * (ys - ys.mean())) / t_var)
                    else:
                        vx_mps, vy_mps = 0.0, 0.0
                else:
                    vx_mps, vy_mps = 0.0, 0.0

                # Clamp extreme calibration edge artifacts to physically plausible urban max (35 m/s)
                spd = math.hypot(vx_mps, vy_mps)
                if spd > 35.0:
                    scale = 35.0 / spd
                    vx_mps *= scale
                    vy_mps *= scale
                    spd = 35.0
                speed_mps = round(spd, 3)
                if spd > 0.15:
                    heading_deg = round(math.degrees(math.atan2(vy_mps, vx_mps)), 1)
                vx_mps = round(vx_mps, 3)
                vy_mps = round(vy_mps, 3)

            wx, wy = world_coords[idx]
            e_points.append(
                EnrichedPoint(
                    frame_idx=int(p["frame_idx"]),
                    timestamp_sec=round(t_cur, 4),
                    bbox=[round(float(c), 2) for c in p["bbox"]],
                    ground_u=round(u_cur, 2),
                    ground_v=round(v_cur, 2),
                    world_x=round(wx, 4) if wx is not None else None,
                    world_y=round(wy, 4) if wy is not None else None,
                    vx_mps=vx_mps,
                    vy_mps=vy_mps,
                    speed_mps=speed_mps,
                    speed_px_per_sec=round(speed_px, 2),
                    heading_deg=heading_deg,
                    confidence=round(float(p["confidence"]), 4),
                    is_predicted=bool(p.get("is_predicted", False)),
                )
            )

        confs = [p.confidence for p in e_points if not p.is_predicted] or [p.confidence for p in e_points]
        r_scores = [
            p["rider_association_score"]
            for p in pts_raw
            if p.get("rider_association_score") is not None
        ]
        enriched.append(
            EnrichedTrack(
                track_id=int(trk["track_id"]),
                semantic_class=str(trk["semantic_class"]),
                raw_class=str(trk["raw_class"]),
                mean_confidence=round(float(np.mean(confs)), 4),
                rider_association_score=round(float(np.mean(r_scores)), 4) if r_scores else None,
                uncertainty_flag=(str(trk["semantic_class"]) == "ambiguous_person_rider"),
                associated_vehicle_track_id=trk.get("associated_vehicle_track_id"),
                points=e_points,
            )
        )

    return enriched


def _is_eligible_pair(track_a: EnrichedTrack, track_b: EnrichedTrack, all_track_ids: set[int]) -> bool:
    """
    Determine whether a pair of road users should be evaluated for safety conflict.

    - Excludes riders paired with their own associated motorcycle/bicycle.
    - Excludes mounted riders from generating duplicate conflict pairs when their
      associated vehicle track is already present in the scene.
    - Focuses on pairs involving at least one vulnerable road user or two-wheeler.
    """
    if (
        track_a.associated_vehicle_track_id == track_b.track_id
        or track_b.associated_vehicle_track_id == track_a.track_id
    ):
        return False

    # Avoid duplicate conflict counting for rider + mount (evaluate mount vs others when mount is tracked)
    if (
        track_a.semantic_class in {"motorcycle_rider", "cyclist"}
        and track_a.associated_vehicle_track_id is not None
        and track_a.associated_vehicle_track_id in all_track_ids
    ):
        return False
    if (
        track_b.semantic_class in {"motorcycle_rider", "cyclist"}
        and track_b.associated_vehicle_track_id is not None
        and track_b.associated_vehicle_track_id in all_track_ids
    ):
        return False

    # Suppress rider + motorcycle pair if they remain co-located as one unit
    rider_classes = {"motorcycle_rider", "cyclist"}
    mount_classes = {"motorcycle", "bicycle"}
    if (
        (track_a.semantic_class in rider_classes and track_b.semantic_class in mount_classes)
        or (track_b.semantic_class in rider_classes and track_a.semantic_class in mount_classes)
    ):
        pts_a = {p.frame_idx: p for p in track_a.points}
        pts_b = {p.frame_idx: p for p in track_b.points}
        shared = set(pts_a.keys()) & set(pts_b.keys())
        if shared:
            px_dists = [
                math.hypot(pts_a[f].ground_u - pts_b[f].ground_u, pts_a[f].ground_v - pts_b[f].ground_v)
                for f in shared
            ]
            if float(np.median(px_dists)) < 55.0:
                return False

    cls_pair = {track_a.semantic_class, track_b.semantic_class}
    has_vru_or_tw = bool(cls_pair & (VRU_CLASSES | TWO_WHEELER_CLASSES))
    return has_vru_or_tw


def _build_explanation(
    track_a: EnrichedTrack,
    track_b: EnrichedTrack,
    min_ttc: Optional[float],
    t_cpa: Optional[float],
    pet_res: Optional[PETResult],
    min_sep: Optional[float],
    risk_level: str,
    is_calibrated: bool,
) -> str:
    label_a = _human_role_label(track_a.semantic_class, track_a.track_id)
    label_b = _human_role_label(track_b.semantic_class, track_b.track_id)

    if not is_calibrated:
        return (
            f"{label_a} and {label_b} passed in close image proximity under uncalibrated mode. "
            "Calibrate the camera ground plane to compute physical TTC, PET, and speed."
        )

    parts: List[str] = []
    if pet_res is not None:
        if pet_res.simultaneous_occupancy:
            parts.append(
                f"{label_a} and {label_b} occupied {pet_res.conflict_zone_name} simultaneously (PET = 0.0 s)."
            )
        else:
            parts.append(
                f"{pet_res.second_user_role.replace('_', ' ').title()} crossed {pet_res.conflict_zone_name} "
                f"shortly after {pet_res.first_user_role.replace('_', ' ')} exited it. "
                f"Estimated PET was {pet_res.pet_sec:.2f} s."
            )

    if min_ttc is not None:
        cpa_txt = f" (closest approach at {t_cpa:.2f} s)" if t_cpa is not None else ""
        parts.append(
            f"Constant-velocity motion model estimated minimum TTC of {min_ttc:.2f} s{cpa_txt}."
        )
    elif min_sep is not None:
        parts.append(f"Minimum predicted center separation was {min_sep:.2f} m without direct envelope collision.")

    if risk_level == "Insufficient evidence":
        parts.append("Flagged as insufficient evidence due to calibration, confidence, or track-length limits.")

    return " ".join(parts) if parts else f"Interaction detected between {label_a} and {label_b}."


def analyze_safety_interactions(
    tracks: Sequence[EnrichedTrack],
    is_calibrated: bool,
    conflict_zones: Optional[Sequence[Tuple[str, str, List[List[float]]]]] = None,
    thresholds: Optional[RiskThresholds] = None,
    dedup_window_sec: float = 3.0,
) -> SafetyAnalysisOutput:
    """
    Evaluate all eligible pairs of tracked road users, compute frame-level TTC and
    trajectory-level PET, classify risk transparently, and deduplicate overlapping frames.
    """
    th = thresholds or RiskThresholds()
    events: List[DetectedEvent] = []
    eligible_count = 0

    all_track_ids = {t.track_id for t in tracks}
    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            ta, tb = tracks[i], tracks[j]
            if not _is_eligible_pair(ta, tb, all_track_ids):
                continue

            # Ensure temporal proximity within 8 seconds
            if ta.last_timestamp < tb.first_timestamp - 8.0 or tb.last_timestamp < ta.first_timestamp - 8.0:
                continue

            eligible_count += 1
            pts_a_map = {p.frame_idx: p for p in ta.points}
            pts_b_map = {p.frame_idx: p for p in tb.points}
            shared_frames = sorted(set(pts_a_map.keys()) & set(pts_b_map.keys()))

            ra = envelope_radius_for_class(ta.semantic_class)
            rb = envelope_radius_for_class(tb.semantic_class)

            # Evaluate PET if calibrated
            pet_res: Optional[PETResult] = None
            if is_calibrated:
                sa = [
                    TrajectorySample(p.timestamp_sec, p.world_x, p.world_y, p.is_predicted)
                    for p in ta.points
                    if p.world_x is not None and p.world_y is not None
                ]
                sb = [
                    TrajectorySample(p.timestamp_sec, p.world_x, p.world_y, p.is_predicted)
                    for p in tb.points
                    if p.world_x is not None and p.world_y is not None
                ]
                pet_res = compute_pet_between_tracks(
                    sa, ta.semantic_class, ra, sb, tb.semantic_class, rb, conflict_zones=conflict_zones
                )

            # Frame-by-frame TTC & separation evaluation + temporal window clustering for deduplication
            frame_records: List[Tuple[EnrichedPoint, EnrichedPoint, Optional[TTCResult], float]] = []
            for fidx in shared_frames:
                pa = pts_a_map[fidx]
                pb = pts_b_map[fidx]
                px_dist = math.hypot(pa.ground_u - pb.ground_u, pa.ground_v - pb.ground_v)
                ttc_res: Optional[TTCResult] = None
                if (
                    is_calibrated
                    and pa.world_x is not None
                    and pa.world_y is not None
                    and pb.world_x is not None
                    and pb.world_y is not None
                    and pa.vx_mps is not None
                    and pa.vy_mps is not None
                    and pb.vx_mps is not None
                    and pb.vy_mps is not None
                ):
                    ttc_res = compute_instantaneous_ttc(
                        (pa.world_x, pa.world_y),
                        (pa.vx_mps, pa.vy_mps),
                        ra,
                        (pb.world_x, pb.world_y),
                        (pb.vx_mps, pb.vy_mps),
                        rb,
                        has_uncertainty=pa.is_predicted or pb.is_predicted or ta.uncertainty_flag or tb.uncertainty_flag,
                    )
                frame_records.append((pa, pb, ttc_res, px_dist))

            # Build deduplicated interaction episode(s)
            has_ambiguous = (
                ta.semantic_class == "ambiguous_person_rider"
                or tb.semantic_class == "ambiguous_person_rider"
                or ta.uncertainty_flag
                or tb.uncertainty_flag
            )

            if is_calibrated:
                relevant = [
                    rec
                    for rec in frame_records
                    if rec[2] is not None
                    and (
                        (rec[2].ttc_sec is not None and rec[2].ttc_sec <= th.low_ttc_sec)
                        or rec[2].current_distance_m <= 3.0
                    )
                ]
            else:
                relevant = [rec for rec in frame_records if rec[3] <= 80.0]

            if not relevant and pet_res is None:
                continue

            # Split into episodes separated by > dedup_window_sec
            episodes: List[List[Tuple[EnrichedPoint, EnrichedPoint, Optional[TTCResult], float]]] = []
            if relevant:
                episodes.append([relevant[0]])
                for rec in relevant[1:]:
                    if rec[0].timestamp_sec - episodes[-1][-1][0].timestamp_sec <= dedup_window_sec:
                        episodes[-1].append(rec)
                    else:
                        episodes.append([rec])
            else:
                # PET-only crossing event (users crossed zone sequentially with no shared frame proximity)
                episodes.append([])

            for ep_idx, ep in enumerate(episodes):
                # Attach PET only to the chronologically closest episode
                ep_pet: Optional[PETResult] = pet_res if ep_idx == 0 else None
                if ep:
                    valid_ttcs = [r[2].ttc_sec for r in ep if r[2] is not None and r[2].ttc_sec is not None]
                    min_ttc = min(valid_ttcs) if valid_ttcs else None
                    # Pick peak frame (lowest TTC, else lowest observed distance)
                    peak_rec = min(
                        ep,
                        key=lambda r: (
                            r[2].ttc_sec if (r[2] and r[2].ttc_sec is not None) else 999.0,
                            r[2].current_distance_m if r[2] else r[3],
                        ),
                    )
                    t_cpa = peak_rec[2].t_cpa_sec if peak_rec[2] else None
                    seps = [
                        r[2].predicted_separation_m
                        for r in ep
                        if r[2] is not None and r[2].predicted_separation_m is not None
                    ]
                    min_pred_sep = min(seps) if seps else None
                    obs_dists = [r[2].current_distance_m for r in ep if r[2] is not None]
                    min_obs_dist = min(obs_dists) if obs_dists else None
                    min_px_dist = min(r[3] for r in ep)
                    pred_ratio = sum(1 for r in ep if r[0].is_predicted or r[1].is_predicted) / max(len(ep), 1)
                    start_t = ep[0][0].timestamp_sec
                    peak_t = peak_rec[0].timestamp_sec
                    end_t = ep[-1][0].timestamp_sec
                    peak_fidx = peak_rec[0].frame_idx
                    mid_wx = (
                        0.5 * (peak_rec[0].world_x + peak_rec[1].world_x)
                        if peak_rec[0].world_x is not None and peak_rec[1].world_x is not None
                        else None
                    )
                    mid_wy = (
                        0.5 * (peak_rec[0].world_y + peak_rec[1].world_y)
                        if peak_rec[0].world_y is not None and peak_rec[1].world_y is not None
                        else None
                    )
                    mid_u = 0.5 * (peak_rec[0].ground_u + peak_rec[1].ground_u)
                    mid_v = 0.5 * (peak_rec[0].ground_v + peak_rec[1].ground_v)
                else:
                    assert ep_pet is not None
                    min_ttc = None
                    t_cpa = None
                    min_pred_sep = None
                    min_obs_dist = None
                    min_px_dist = 0.0
                    pred_ratio = 0.0
                    start_t = min(ep_pet.occupancy_window_a[0], ep_pet.occupancy_window_b[0])
                    peak_t = ep_pet.second_enter_sec
                    end_t = max(ep_pet.occupancy_window_a[1], ep_pet.occupancy_window_b[1])
                    # Pick nearest frame from either track to peak_t
                    all_pts = ta.points + tb.points
                    nearest = min(all_pts, key=lambda p: abs(p.timestamp_sec - peak_t))
                    peak_fidx = nearest.frame_idx
                    mid_wx, mid_wy = ep_pet.conflict_point
                    mid_u, mid_v = nearest.ground_u, nearest.ground_v

                cls_res = classify_interaction_risk(
                    min_ttc_sec=min_ttc,
                    pet_sec=ep_pet.pet_sec if ep_pet else None,
                    simultaneous_occupancy=ep_pet.simultaneous_occupancy if ep_pet else False,
                    min_predicted_separation_m=min_pred_sep,
                    is_calibrated=is_calibrated,
                    obs_count_a=ta.observation_count,
                    obs_count_b=tb.observation_count,
                    mean_conf_a=ta.mean_confidence,
                    mean_conf_b=tb.mean_confidence,
                    has_ambiguous_rider=has_ambiguous,
                    predicted_ratio=pred_ratio,
                    thresholds=th,
                )

                # Ignore completely benign "Normal" interactions (keeps eligible_count accurate without noise)
                if cls_res.risk_level == "Normal":
                    continue

                explanation = _build_explanation(
                    ta,
                    tb,
                    min_ttc,
                    t_cpa,
                    ep_pet,
                    min_pred_sep,
                    cls_res.risk_level,
                    is_calibrated,
                )

                events.append(
                    DetectedEvent(
                        start_timestamp_sec=round(start_t, 3),
                        peak_timestamp_sec=round(peak_t, 3),
                        end_timestamp_sec=round(end_t, 3),
                        track_id_a=ta.track_id,
                        track_id_b=tb.track_id,
                        role_a=ta.semantic_class,
                        role_b=tb.semantic_class,
                        conflict_zone_id=ep_pet.conflict_zone_id if ep_pet else None,
                        conflict_zone_name=ep_pet.conflict_zone_name if ep_pet else None,
                        min_ttc_sec=round(min_ttc, 3) if min_ttc is not None else None,
                        t_cpa_sec=round(t_cpa, 3) if t_cpa is not None else None,
                        pet_sec=round(ep_pet.pet_sec, 3) if ep_pet else None,
                        simultaneous_occupancy=ep_pet.simultaneous_occupancy if ep_pet else False,
                        min_predicted_separation_m=round(min_pred_sep, 3) if min_pred_sep is not None else None,
                        min_observed_distance_m=round(min_obs_dist, 3) if min_obs_dist is not None else None,
                        min_pixel_distance=round(min_px_dist, 2),
                        world_x=round(mid_wx, 3) if mid_wx is not None else None,
                        world_y=round(mid_wy, 3) if mid_wy is not None else None,
                        image_u=round(mid_u, 2),
                        image_v=round(mid_v, 2),
                        peak_frame_idx=peak_fidx,
                        risk_level=cls_res.risk_level,
                        confidence_score=cls_res.confidence_score,
                        limitations_text=" | ".join(cls_res.limitations),
                        explanation_text=explanation,
                    )
                )

    events.sort(key=lambda e: (-RISK_RANK.get(e.risk_level, 0), e.peak_timestamp_sec))

    ped_count = sum(1 for t in tracks if t.semantic_class == "pedestrian")
    tw_count = sum(1 for t in tracks if t.semantic_class in {"motorcycle", "bicycle"})
    amb_count = sum(1 for t in tracks if t.semantic_class == "ambiguous_person_rider")
    near_miss_count = sum(
        1 for e in events if e.risk_level in {"Critical", "High", "Moderate", "Low"}
    )
    crit_count = sum(1 for e in events if e.risk_level == "Critical")

    all_pts = [p for t in tracks for p in t.points]
    mean_conf = float(np.mean([p.confidence for p in all_pts])) if all_pts else 0.0
    pred_frac = (
        sum(1 for p in all_pts if p.is_predicted) / len(all_pts) if all_pts else 0.0
    )

    quality = {
        "is_calibrated": is_calibrated,
        "mean_detection_confidence": round(mean_conf, 3),
        "occluded_prediction_ratio": round(pred_frac, 3),
        "ambiguous_rider_tracks": amb_count,
        "total_points": len(all_pts),
        "uncalibrated_warning": None
        if is_calibrated
        else "Camera is uncalibrated; speeds, metres, TTC, and PET are withheld.",
    }

    return SafetyAnalysisOutput(
        tracks=list(tracks),
        events=events,
        eligible_interactions=eligible_count,
        near_miss_count=near_miss_count,
        critical_count=crit_count,
        pedestrian_count=ped_count,
        two_wheeler_count=tw_count,
        ambiguous_rider_count=amb_count,
        data_quality=quality,
    )
