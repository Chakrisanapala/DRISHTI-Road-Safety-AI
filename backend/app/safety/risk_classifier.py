from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class RiskThresholds:
    """
    Provisional, literature-informed surrogate safety thresholds (configurable).

    Sources:
    - Gettman & Head (2003), FHWA-RD-03-050 (SSAM default TTC <= 1.5s, PET <= 5.0s)
    - Hydén (1987), Swedish Traffic Conflicts Technique severity hierarchy
    - Allen, Shin, & Cooper (1978), TRR 667 (Post-Encroachment Time definition)
    - Johnsson, Laureshyn, & De Ceunynck (2018), Transport Reviews (VRU SSM review)
    - Kathuria & Vedagiri (2020), pedestrian-vehicle mixed-traffic conflict thresholds in India

    NOTE: These thresholds classify surrogate conflict severity only; they are NOT
    calibrated crash or injury probabilities.
    """

    critical_ttc_sec: float = 1.0
    high_ttc_sec: float = 1.5
    moderate_ttc_sec: float = 2.5
    low_ttc_sec: float = 4.0

    critical_pet_sec: float = 0.8
    high_pet_sec: float = 1.5
    moderate_pet_sec: float = 2.5
    low_pet_sec: float = 4.0

    close_separation_m: float = 1.2
    min_track_observations: int = 3
    min_mean_confidence: float = 0.35


RISK_RANK: Dict[str, int] = {
    "Critical": 5,
    "High": 4,
    "Moderate": 3,
    "Low": 2,
    "Insufficient evidence": 1,
    "Normal": 0,
}


@dataclass
class RiskClassification:
    risk_level: str
    confidence_score: float
    limitations: List[str]
    triggered_rules: List[str]


def classify_interaction_risk(
    min_ttc_sec: Optional[float],
    pet_sec: Optional[float],
    simultaneous_occupancy: bool,
    min_predicted_separation_m: Optional[float],
    is_calibrated: bool,
    obs_count_a: int,
    obs_count_b: int,
    mean_conf_a: float,
    mean_conf_b: float,
    has_ambiguous_rider: bool,
    predicted_ratio: float,
    thresholds: Optional[RiskThresholds] = None,
) -> RiskClassification:
    """
    Transparent rule-based risk classification grounded in calibrated TTC/PET and data quality.
    Never upgrades uncalibrated or low-quality fragments to Critical/High.
    """
    th = thresholds or RiskThresholds()
    limitations: List[str] = [
        "Thresholds are provisional research parameters, not calibrated crash or injury probabilities."
    ]
    triggered: List[str] = []

    quality_score = min(mean_conf_a, mean_conf_b)
    if predicted_ratio > 0.4:
        quality_score *= max(0.35, 1.0 - 0.5 * predicted_ratio)
        limitations.append(f"{predicted_ratio * 100:.0f}% of interaction frames used Kalman occlusion prediction.")

    if has_ambiguous_rider:
        quality_score *= 0.7
        limitations.append("Includes ambiguous person/rider detection overlapping a two-wheeler.")

    if not is_calibrated:
        limitations.append(
            "Uncalibrated camera mode: physical metres, speeds, TTC, and PET cannot be computed."
        )
        return RiskClassification(
            risk_level="Insufficient evidence",
            confidence_score=round(min(0.45, quality_score), 3),
            limitations=limitations,
            triggered_rules=["uncalibrated_camera_mode"],
        )

    if obs_count_a < th.min_track_observations or obs_count_b < th.min_track_observations:
        limitations.append(
            f"Short track length ({min(obs_count_a, obs_count_b)} observations < {th.min_track_observations} minimum)."
        )
        return RiskClassification(
            risk_level="Insufficient evidence",
            confidence_score=round(min(0.40, quality_score), 3),
            limitations=limitations,
            triggered_rules=["insufficient_track_observations"],
        )

    if min(mean_conf_a, mean_conf_b) < th.min_mean_confidence:
        limitations.append(
            f"Low detector confidence ({min(mean_conf_a, mean_conf_b):.2f} < {th.min_mean_confidence:.2f})."
        )
        return RiskClassification(
            risk_level="Insufficient evidence",
            confidence_score=round(min(0.45, quality_score), 3),
            limitations=limitations,
            triggered_rules=["low_detection_confidence"],
        )

    if has_ambiguous_rider and (min_ttc_sec is None or min_ttc_sec > th.critical_ttc_sec):
        limitations.append("Ambiguous person-rider association prevents reliable pedestrian classification.")
        return RiskClassification(
            risk_level="Insufficient evidence",
            confidence_score=round(min(0.50, quality_score), 3),
            limitations=limitations,
            triggered_rules=["ambiguous_rider_pedestrian_state"],
        )

    # Critical
    if simultaneous_occupancy:
        triggered.append("simultaneous_conflict_zone_occupancy (PET=0.0s)")
        return RiskClassification(
            risk_level="Critical",
            confidence_score=round(quality_score, 3),
            limitations=limitations,
            triggered_rules=triggered,
        )
    if min_ttc_sec is not None and min_ttc_sec <= th.critical_ttc_sec:
        triggered.append(f"min_TTC={min_ttc_sec:.2f}s <= {th.critical_ttc_sec:.2f}s (provisional critical)")
        return RiskClassification(
            risk_level="Critical",
            confidence_score=round(quality_score, 3),
            limitations=limitations,
            triggered_rules=triggered,
        )
    if pet_sec is not None and pet_sec <= th.critical_pet_sec:
        triggered.append(f"PET={pet_sec:.2f}s <= {th.critical_pet_sec:.2f}s (provisional critical)")
        return RiskClassification(
            risk_level="Critical",
            confidence_score=round(quality_score, 3),
            limitations=limitations,
            triggered_rules=triggered,
        )

    # High
    if min_ttc_sec is not None and min_ttc_sec <= th.high_ttc_sec:
        triggered.append(f"min_TTC={min_ttc_sec:.2f}s <= {th.high_ttc_sec:.2f}s (SSAM reference 1.5s)")
        return RiskClassification("High", round(quality_score, 3), limitations, triggered)
    if pet_sec is not None and pet_sec <= th.high_pet_sec:
        triggered.append(f"PET={pet_sec:.2f}s <= {th.high_pet_sec:.2f}s")
        return RiskClassification("High", round(quality_score, 3), limitations, triggered)

    # Moderate
    if min_ttc_sec is not None and min_ttc_sec <= th.moderate_ttc_sec:
        triggered.append(f"min_TTC={min_ttc_sec:.2f}s <= {th.moderate_ttc_sec:.2f}s")
        return RiskClassification("Moderate", round(quality_score, 3), limitations, triggered)
    if pet_sec is not None and pet_sec <= th.moderate_pet_sec:
        triggered.append(f"PET={pet_sec:.2f}s <= {th.moderate_pet_sec:.2f}s")
        return RiskClassification("Moderate", round(quality_score, 3), limitations, triggered)
    if min_predicted_separation_m is not None and min_predicted_separation_m <= th.close_separation_m and min_ttc_sec is not None:
        triggered.append(f"predicted_separation={min_predicted_separation_m:.2f}m <= {th.close_separation_m:.2f}m")
        return RiskClassification("Moderate", round(quality_score, 3), limitations, triggered)

    # Low
    if min_ttc_sec is not None and min_ttc_sec <= th.low_ttc_sec:
        triggered.append(f"min_TTC={min_ttc_sec:.2f}s <= {th.low_ttc_sec:.2f}s")
        return RiskClassification("Low", round(quality_score, 3), limitations, triggered)
    if pet_sec is not None and pet_sec <= th.low_pet_sec:
        triggered.append(f"PET={pet_sec:.2f}s <= {th.low_pet_sec:.2f}s")
        return RiskClassification("Low", round(quality_score, 3), limitations, triggered)

    return RiskClassification("Normal", round(quality_score, 3), limitations, ["outside_conflict_thresholds"])
