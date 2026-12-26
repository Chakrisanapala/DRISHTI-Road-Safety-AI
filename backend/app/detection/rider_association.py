from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence


@dataclass
class RawDetection:
    class_id: int
    raw_class: str
    confidence: float
    bbox: List[float]  # [x1, y1, x2, y2]


@dataclass
class DisambiguatedDetection:
    class_id: int
    raw_class: str
    semantic_class: str
    confidence: float
    bbox: List[float]
    rider_association_score: Optional[float]
    uncertainty_flag: bool
    associated_vehicle_idx: Optional[int]
    association_reason: str


def _box_area(b: Sequence[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _intersection_area(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def compute_rider_association_score(
    person_bbox: Sequence[float],
    two_wheeler_bbox: Sequence[float],
) -> tuple[float, str]:
    """
    Estimate likelihood that a detected `person` is riding a detected two-wheeler.

    Combines:
    - Intersection-over-Person (IoP): how much of the person box sits inside/overlapping the mount.
    - Horizontal alignment: centered above or closely overlapping horizontally with the mount.
    - Vertical riding posture: person upper torso sits above/at upper mount and feet do not extend
      far below the mount's ground contact line.
    """
    px1, py1, px2, py2 = person_bbox
    mx1, my1, mx2, my2 = two_wheeler_bbox

    p_area = _box_area(person_bbox)
    m_w = max(1.0, mx2 - mx1)
    m_h = max(1.0, my2 - my1)
    p_w = max(1.0, px2 - px1)
    p_h = max(1.0, py2 - py1)

    inter = _intersection_area(person_bbox, two_wheeler_bbox)
    iop = inter / max(p_area, 1.0)

    x_overlap = max(0.0, min(px2, mx2) - max(px1, mx1))
    x_overlap_ratio = x_overlap / max(min(p_w, m_w), 1.0)

    p_cx = 0.5 * (px1 + px2)
    m_cx = 0.5 * (mx1 + mx2)
    delta_x_norm = abs(p_cx - m_cx) / m_w

    # Horizontal proximity requirement: if separated horizontally with minimal overlap, not a rider
    if iop < 0.02 and x_overlap_ratio < 0.25:
        return 0.0, "disjoint_from_two_wheeler"

    horiz_score = max(0.0, 1.0 - max(0.0, delta_x_norm - 0.15) / 0.85)

    p_cy = 0.5 * (py1 + py2)
    m_cy = 0.5 * (my1 + my2)
    feet_offset = (py2 - my2) / m_h
    head_offset = (py1 - my1) / p_h

    # Riders sit astride/above the mount; pedestrians walking in front extend noticeably below my2
    if feet_offset > 0.20:
        # Clearly standing closer to the camera than the motorcycle tires -> foreground pedestrian
        return round(0.15 * min(1.0, iop / 0.45), 4), f"foreground_feet_offset={feet_offset:.2f}"
    if p_cy <= m_cy + 0.18 * m_h and head_offset <= 0.45:
        vert_score = 1.0 if feet_offset <= 0.12 else 0.75
    else:
        vert_score = 0.35

    iop_score = min(1.0, iop / 0.45)
    score = 0.50 * iop_score + 0.30 * horiz_score + 0.20 * vert_score
    score = max(0.0, min(1.0, score))

    reason = (
        f"IoP={iop:.2f}, x_align={horiz_score:.2f}, posture={vert_score:.2f}, score={score:.2f}"
    )
    return round(score, 4), reason


def disambiguate_riders(
    detections: Sequence[RawDetection],
    rider_threshold: float = 0.55,
    ambiguous_threshold: float = 0.25,
) -> List[DisambiguatedDetection]:
    """
    Separate true pedestrians from motorcycle/bicycle riders with explicit uncertainty handling.

    - score >= rider_threshold: classified as `motorcycle_rider` or `cyclist`
    - ambiguous_threshold <= score < rider_threshold: classified as `ambiguous_person_rider`
      with `uncertainty_flag=True`
    - score < ambiguous_threshold: classified as `pedestrian`
    """
    two_wheeler_indices = [
        idx for idx, d in enumerate(detections) if d.raw_class in ("motorcycle", "bicycle")
    ]
    results: List[DisambiguatedDetection] = []

    for idx, det in enumerate(detections):
        if det.raw_class != "person":
            results.append(
                DisambiguatedDetection(
                    class_id=det.class_id,
                    raw_class=det.raw_class,
                    semantic_class=det.raw_class,
                    confidence=det.confidence,
                    bbox=list(det.bbox),
                    rider_association_score=None,
                    uncertainty_flag=False,
                    associated_vehicle_idx=None,
                    association_reason="vehicle_or_non_person",
                )
            )
            continue

        best_score = 0.0
        best_idx: Optional[int] = None
        best_reason = "no_nearby_two_wheeler"

        for tw_idx in two_wheeler_indices:
            score, reason = compute_rider_association_score(det.bbox, detections[tw_idx].bbox)
            if score > best_score:
                best_score = score
                best_idx = tw_idx
                best_reason = reason

        if best_idx is not None and best_score >= rider_threshold:
            mount_cls = detections[best_idx].raw_class
            sem_cls = "motorcycle_rider" if mount_cls == "motorcycle" else "cyclist"
            results.append(
                DisambiguatedDetection(
                    class_id=det.class_id,
                    raw_class="person",
                    semantic_class=sem_cls,
                    confidence=det.confidence,
                    bbox=list(det.bbox),
                    rider_association_score=best_score,
                    uncertainty_flag=False,
                    associated_vehicle_idx=best_idx,
                    association_reason=f"associated_with_{mount_cls} ({best_reason})",
                )
            )
        elif best_idx is not None and best_score >= ambiguous_threshold:
            results.append(
                DisambiguatedDetection(
                    class_id=det.class_id,
                    raw_class="person",
                    semantic_class="ambiguous_person_rider",
                    confidence=det.confidence,
                    bbox=list(det.bbox),
                    rider_association_score=best_score,
                    uncertainty_flag=True,
                    associated_vehicle_idx=best_idx,
                    association_reason=f"uncertain_rider_overlap ({best_reason})",
                )
            )
        else:
            results.append(
                DisambiguatedDetection(
                    class_id=det.class_id,
                    raw_class="person",
                    semantic_class="pedestrian",
                    confidence=det.confidence,
                    bbox=list(det.bbox),
                    rider_association_score=best_score if best_idx is not None else 0.0,
                    uncertainty_flag=False,
                    associated_vehicle_idx=None,
                    association_reason=best_reason,
                )
            )

    return results
