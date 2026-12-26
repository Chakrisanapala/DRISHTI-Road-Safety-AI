from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.analytics.simulator import run_intervention_simulation
from app.calibration.homography import pixel_to_world, validate_and_compute_homography
from app.detection.detector import validate_and_inspect_video
from app.detection.rider_association import RawDetection, disambiguate_riders
from app.safety.engine import analyze_safety_interactions, enrich_tracks_with_kinematics
from app.safety.pet import TrajectorySample, compute_pet_between_tracks
from app.safety.risk_classifier import RiskThresholds, classify_interaction_risk
from app.safety.ttc import compute_instantaneous_ttc
from app.tracking.bytetrack import ByteTracker


def test_homography_valid_and_degenerate_rejection():
    img_pts = [[160, 660], [1120, 660], [930, 260], [350, 260]]
    wld_pts = [[0, 0], [24, 0], [24, 14], [0, 14]]
    res = validate_and_compute_homography(img_pts, wld_pts)
    assert res.is_valid is True
    assert res.homography_matrix is not None
    assert res.reprojection_error_m is not None and res.reprojection_error_m < 0.05

    wx, wy = pixel_to_world(res.homography_matrix, 640, 660)
    assert abs(wx - 12.0) < 0.2
    assert abs(wy - 0.0) < 0.2

    # Collinear points rejected
    collinear = validate_and_compute_homography(
        [[100, 100], [200, 100], [300, 100], [400, 200]],
        [[0, 0], [5, 0], [10, 0], [10, 5]],
    )
    assert collinear.is_valid is False

    # Fewer than 4 points rejected
    too_few = validate_and_compute_homography([[0, 0], [100, 0], [100, 100]], [[0, 0], [5, 0], [5, 5]])
    assert too_few.is_valid is False

    # Twisted bow-tie ordering rejected
    twisted = validate_and_compute_homography(
        [[160, 660], [1120, 660], [350, 260], [930, 260]],
        [[0, 0], [24, 0], [24, 14], [0, 14]],
    )
    assert twisted.is_valid is False


def test_rider_association_and_uncertainty():
    dets = [
        RawDetection(3, "motorcycle", 0.90, [200, 300, 280, 360]),
        RawDetection(0, "person", 0.88, [215, 250, 265, 345]),  # rider sitting on motorcycle
        RawDetection(0, "person", 0.91, [420, 290, 455, 370]),  # separated pedestrian
        RawDetection(0, "person", 0.72, [270, 295, 305, 372]),  # partial ambiguous overlap at edge
    ]
    out = disambiguate_riders(dets)
    assert out[0].semantic_class == "motorcycle"
    assert out[1].semantic_class == "motorcycle_rider"
    assert out[1].associated_vehicle_idx == 0
    assert out[1].uncertainty_flag is False
    assert out[2].semantic_class == "pedestrian"
    assert out[3].semantic_class == "ambiguous_person_rider"
    assert out[3].uncertainty_flag is True


def test_bytetrack_occlusion_recovery():
    tracker = ByteTracker(high_thresh=0.45, low_thresh=0.15, max_lost_seconds=1.5, min_hits=2)

    # Frame 0..2: steady movement
    for k in range(3):
        x = 100 + k * 25
        dets = disambiguate_riders([RawDetection(3, "motorcycle", 0.9, [x, 300, x + 60, 350])])
        tracker.update(dets, frame_idx=k, timestamp_sec=k * 0.2)

    # Frame 3..4: temporary occlusion (missed detection)
    tracker.update([], frame_idx=3, timestamp_sec=0.6)
    tracker.update([], frame_idx=4, timestamp_sec=0.8)

    # Frame 5: re-acquired via low-confidence detection (Stage 2 ByteTrack recovery)
    x5 = 100 + 5 * 25
    dets5 = disambiguate_riders([RawDetection(3, "motorcycle", 0.24, [x5, 300, x5 + 60, 350])])
    tracker.update(dets5, frame_idx=5, timestamp_sec=1.0)

    tracks = tracker.finalize()
    assert len(tracks) == 1
    assert tracks[0].track_id == 1
    assert any(obs.is_predicted for obs in tracks[0].history)
    assert len(tracks[0].history) == 6


def test_ttc_edge_cases():
    # 1. Collision predicted vs t_CPA distinction
    res_col = compute_instantaneous_ttc((0.0, 0.0), (10.0, 0.0), 0.85, (20.0, 0.5), (0.0, 0.0), 0.45)
    assert res_col.collision_predicted is True
    assert res_col.ttc_sec is not None and res_col.t_cpa_sec is not None
    assert res_col.ttc_sec < res_col.t_cpa_sec  # envelope contact occurs before closest center approach!

    # 2. Zero relative velocity
    res_zero = compute_instantaneous_ttc((0.0, 0.0), (2.0, 0.0), 0.85, (4.0, 0.0), (2.0, 0.0), 0.45)
    assert res_zero.collision_predicted is False
    assert res_zero.ttc_sec is None
    assert res_zero.status == "zero_relative_velocity"

    # 3. Diverging trajectories (negative collision time)
    res_div = compute_instantaneous_ttc((0.0, 0.0), (-5.0, 0.0), 0.85, (3.0, 0.0), (2.0, 0.0), 0.45)
    assert res_div.collision_predicted is False
    assert res_div.ttc_sec is None
    assert res_div.status == "diverging"

    # 4. Parallel movement with lateral clearance > R_sum
    res_par = compute_instantaneous_ttc((0.0, 0.0), (8.0, 0.0), 0.85, (2.0, 2.0), (1.5, 0.0), 0.45)
    assert res_par.collision_predicted is False
    assert res_par.ttc_sec is None
    assert res_par.status == "parallel_no_collision"
    assert res_par.predicted_separation_m == pytest.approx(2.0, abs=0.05)

    # 5. Stationary pedestrian safe to the side vs directly in path
    res_stat_safe = compute_instantaneous_ttc((0.0, 0.0), (8.0, 0.0), 0.85, (10.0, 2.2), (0.0, 0.0), 0.45)
    assert res_stat_safe.collision_predicted is False
    assert res_stat_safe.ttc_sec is None

    res_stat_hit = compute_instantaneous_ttc((0.0, 0.0), (8.0, 0.0), 0.85, (10.0, 0.3), (0.0, 0.0), 0.45)
    assert res_stat_hit.collision_predicted is True
    assert res_stat_hit.ttc_sec is not None and 1.0 < res_stat_hit.ttc_sec < 1.3


def test_pet_simultaneous_and_variable_timestamps():
    zone = [("cz1", "Crosswalk", [[9.0, 4.0], [11.0, 4.0], [11.0, 8.0], [9.0, 8.0]])]

    # Sequential crossing with variable frame sampling (dt = 0.3s and 0.7s)
    ped = [
        TrajectorySample(0.0, 10.0, 2.5),
        TrajectorySample(0.3, 10.0, 4.0),
        TrajectorySample(1.0, 10.0, 9.5),  # exits around t ~ 0.86s
    ]
    mc = [
        TrajectorySample(1.5, 5.0, 6.0),
        TrajectorySample(2.2, 8.0, 6.0),
        TrajectorySample(2.9, 13.0, 6.0),  # enters around t ~ 2.22s
    ]
    pet_seq = compute_pet_between_tracks(ped, "pedestrian", 0.45, mc, "motorcycle", 0.85, conflict_zones=zone)
    assert pet_seq is not None
    assert pet_seq.simultaneous_occupancy is False
    assert 0.5 < pet_seq.pet_sec < 2.0

    # Simultaneous occupancy
    mc_sim = [
        TrajectorySample(0.1, 6.0, 6.0),
        TrajectorySample(0.6, 10.0, 6.0),
        TrajectorySample(1.1, 14.0, 6.0),
    ]
    pet_sim = compute_pet_between_tracks(ped, "pedestrian", 0.45, mc_sim, "motorcycle", 0.85, conflict_zones=zone)
    assert pet_sim is not None
    assert pet_sim.simultaneous_occupancy is True
    assert pet_sim.pet_sec == 0.0


def test_risk_classification_and_deduplication():
    th = RiskThresholds()
    uncal = classify_interaction_risk(0.5, 0.3, False, 0.4, False, 10, 10, 0.9, 0.9, False, 0.0, th)
    assert uncal.risk_level == "Insufficient evidence"

    low_conf = classify_interaction_risk(0.5, 0.3, False, 0.4, True, 10, 10, 0.25, 0.9, False, 0.0, th)
    assert low_conf.risk_level == "Insufficient evidence"

    crit = classify_interaction_risk(0.8, 1.2, False, 0.3, True, 10, 10, 0.9, 0.9, False, 0.0, th)
    assert crit.risk_level == "Critical"

    # Deduplication across 12 shared frames into 1 event
    cal = validate_and_compute_homography(
        [[160, 660], [1120, 660], [930, 260], [350, 260]],
        [[0, 0], [24, 0], [24, 14], [0, 14]],
    )
    assert cal.homography_matrix is not None
    H_inv = np.linalg.inv(np.asarray(cal.homography_matrix))

    def to_px(wx: float, wy: float):
        pt = cv2.perspectiveTransform(np.array([[[wx, wy]]], dtype=np.float64), H_inv)[0, 0]
        return float(pt[0]), float(pt[1])

    ped_pts = []
    mc_pts = []
    for k in range(15):
        t = k * 0.2
        pu, pv = to_px(12.0, 3.0 + k * 0.3)
        mu, mv = to_px(4.0 + k * 1.1, 6.0)
        ped_pts.append({"frame_idx": k, "timestamp_sec": t, "bbox": [pu - 10, pv - 40, pu + 10, pv], "ground_u": pu, "ground_v": pv, "confidence": 0.9})
        mc_pts.append({"frame_idx": k, "timestamp_sec": t, "bbox": [mu - 20, mv - 30, mu + 20, mv], "ground_u": mu, "ground_v": mv, "confidence": 0.9})

    raw_tracks = [
        {"track_id": 1, "semantic_class": "pedestrian", "raw_class": "person", "points": ped_pts},
        {"track_id": 2, "semantic_class": "motorcycle", "raw_class": "motorcycle", "points": mc_pts},
    ]
    enriched = enrich_tracks_with_kinematics(raw_tracks, cal.homography_matrix)
    out = analyze_safety_interactions(enriched, is_calibrated=True)
    assert len(out.events) == 1
    assert out.events[0].risk_level in {"Critical", "High"}

    # Simulation consistency: reducing motorcycle speed to 0.5x increases safety margin
    sim_res = run_intervention_simulation(
        enriched, is_calibrated=True, conflict_zones=None, speed_scale_factor=0.5, pedestrian_time_shift_sec=1.5
    )
    assert "HYPOTHETICAL" in sim_res["hypothetical_notice"]
    assert sim_res["simulated"]["critical_count"] <= sim_res["original"]["critical_count"]


def test_video_validation_errors(tmp_path: Path):
    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not a video", encoding="utf-8")
    with pytest.raises(ValueError):
        validate_and_inspect_video(bad_ext)

    empty_mp4 = tmp_path / "empty.mp4"
    empty_mp4.write_bytes(b"")
    with pytest.raises(ValueError):
        validate_and_inspect_video(empty_mp4)
