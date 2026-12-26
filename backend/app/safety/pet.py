from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union


@dataclass
class TrajectorySample:
    timestamp_sec: float
    x: float
    y: float
    is_predicted: bool = False


@dataclass
class PETResult:
    pet_sec: float
    simultaneous_occupancy: bool
    conflict_zone_id: Optional[str]
    conflict_zone_name: str
    conflict_point: Tuple[float, float]
    first_user_role: str
    second_user_role: str
    first_exit_sec: float
    second_enter_sec: float
    occupancy_window_a: Tuple[float, float]
    occupancy_window_b: Tuple[float, float]


def _extract_zone_intervals(
    samples: Sequence[TrajectorySample],
    zone_geom,
    user_radius_m: float,
) -> List[Tuple[float, float]]:
    """
    Compute continuous [t_enter, t_exit] intervals where a buffered track footprint
    intersects a target spatial conflict geometry using actual segment timestamps.
    """
    if len(samples) < 2 or zone_geom is None or zone_geom.is_empty:
        if len(samples) == 1:
            pt = Point(samples[0].x, samples[0].y).buffer(user_radius_m)
            if pt.intersects(zone_geom):
                return [(samples[0].timestamp_sec, samples[0].timestamp_sec)]
        return []

    expanded_zone = zone_geom.buffer(user_radius_m)
    intervals: List[Tuple[float, float]] = []

    for i in range(len(samples) - 1):
        s0, s1 = samples[i], samples[i + 1]
        dt = s1.timestamp_sec - s0.timestamp_sec
        if dt <= 0:
            continue

        if abs(s1.x - s0.x) < 1e-6 and abs(s1.y - s0.y) < 1e-6:
            if Point(s0.x, s0.y).intersects(expanded_zone):
                intervals.append((s0.timestamp_sec, s1.timestamp_sec))
            continue

        seg = LineString([(s0.x, s0.y), (s1.x, s1.y)])
        inter = seg.intersection(expanded_zone)
        if inter.is_empty:
            continue

        geoms = list(inter.geoms) if hasattr(inter, "geoms") else [inter]
        for g in geoms:
            if g.is_empty:
                continue
            coords = list(g.coords)
            if not coords:
                continue
            fracs = [seg.project(Point(c[0], c[1]), normalized=True) for c in coords]
            t_in = s0.timestamp_sec + min(fracs) * dt
            t_out = s0.timestamp_sec + max(fracs) * dt
            intervals.append((t_in, t_out))

    if not intervals:
        return []

    intervals.sort(key=lambda iv: iv[0])
    merged: List[Tuple[float, float]] = [intervals[0]]
    for t_in, t_out in intervals[1:]:
        prev_in, prev_out = merged[-1]
        if t_in <= prev_out + 0.15:
            merged[-1] = (prev_in, max(prev_out, t_out))
        else:
            merged.append((t_in, t_out))
    return merged


def _build_swept_footprint(samples: Sequence[TrajectorySample], radius_m: float):
    if not samples:
        return None
    if len(samples) == 1:
        return Point(samples[0].x, samples[0].y).buffer(radius_m)
    pts = [(s.x, s.y) for s in samples]
    # Remove consecutive zero-length duplicates while preserving shape
    filtered = [pts[0]]
    for p in pts[1:]:
        if abs(p[0] - filtered[-1][0]) > 1e-6 or abs(p[1] - filtered[-1][1]) > 1e-6:
            filtered.append(p)
    if len(filtered) == 1:
        return Point(filtered[0]).buffer(radius_m)
    return LineString(filtered).buffer(radius_m)


def compute_pet_between_tracks(
    samples_a: Sequence[TrajectorySample],
    role_a: str,
    radius_a: float,
    samples_b: Sequence[TrajectorySample],
    role_b: str,
    radius_b: float,
    conflict_zones: Optional[Sequence[Tuple[str, str, List[List[float]]]]] = None,
    max_pet_sec: float = 8.0,
) -> Optional[PETResult]:
    """
    Compute Post-Encroachment Time (PET) across defined conflict zones and/or
    overlapping swept footprints using actual timestamps.

    Distinguishes simultaneous occupancy (PET = 0.0, simultaneous_occupancy=True)
    from sequential positive PET.
    """
    if not samples_a or not samples_b:
        return None

    candidates: List[Tuple[Optional[str], str, object, float, float]] = []

    # 1. User-defined conflict zones (e.g., pedestrian crosswalks / intersection box)
    for zone_id, zone_name, poly_world in conflict_zones or []:
        if len(poly_world) >= 3:
            poly = Polygon(poly_world)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if not poly.is_empty:
                candidates.append((zone_id, zone_name, poly, radius_a, radius_b))

    # 2. Automatic swept-footprint conflict overlap (zero-assumption conflict point)
    fp_a = _build_swept_footprint(samples_a, radius_a)
    fp_b = _build_swept_footprint(samples_b, radius_b)
    if fp_a is not None and fp_b is not None:
        overlap = fp_a.intersection(fp_b)
        if not overlap.is_empty:
            # Measure center passage through the overlap core (so radius=0 for center vs overlap)
            candidates.append((None, "Swept Trajectory Overlap", overlap, 0.25, 0.25))

    best: Optional[PETResult] = None

    for zone_id, zone_name, geom, ra, rb in candidates:
        ivs_a = _extract_zone_intervals(samples_a, geom, ra)
        ivs_b = _extract_zone_intervals(samples_b, geom, rb)
        if not ivs_a or not ivs_b:
            continue

        centroid = geom.centroid
        cpt = (round(float(centroid.x), 3), round(float(centroid.y), 3))

        for a_in, a_out in ivs_a:
            for b_in, b_out in ivs_b:
                overlap_start = max(a_in, b_in)
                overlap_end = min(a_out, b_out)
                if overlap_start <= overlap_end:
                    # Guard against large polygonal zones flagging distant users on opposite ends:
                    # require either swept-footprint overlap (zone_id is None) OR close spatial proximity
                    # during the shared time window.
                    if zone_id is not None:
                        sa_win = [s for s in samples_a if overlap_start - 0.3 <= s.timestamp_sec <= overlap_end + 0.3] or [
                            min(samples_a, key=lambda s: abs(s.timestamp_sec - overlap_start))
                        ]
                        sb_win = [s for s in samples_b if overlap_start - 0.3 <= s.timestamp_sec <= overlap_end + 0.3] or [
                            min(samples_b, key=lambda s: abs(s.timestamp_sec - overlap_start))
                        ]
                        min_win_d = min(
                            ((pa.x - pb.x) ** 2 + (pa.y - pb.y) ** 2) ** 0.5
                            for pa in sa_win
                            for pb in sb_win
                        )
                        if min_win_d > (radius_a + radius_b + 0.65):
                            continue
                    # Simultaneous occupancy inside conflict zone
                    res = PETResult(
                        pet_sec=0.0,
                        simultaneous_occupancy=True,
                        conflict_zone_id=zone_id,
                        conflict_zone_name=zone_name,
                        conflict_point=cpt,
                        first_user_role=role_a if a_in <= b_in else role_b,
                        second_user_role=role_b if a_in <= b_in else role_a,
                        first_exit_sec=round(overlap_start, 3),
                        second_enter_sec=round(overlap_start, 3),
                        occupancy_window_a=(round(a_in, 3), round(a_out, 3)),
                        occupancy_window_b=(round(b_in, 3), round(b_out, 3)),
                    )
                else:
                    if a_out < b_in:
                        pet = b_in - a_out
                        first_role, second_role = role_a, role_b
                        first_exit, second_enter = a_out, b_in
                    else:
                        pet = a_in - b_out
                        first_role, second_role = role_b, role_a
                        first_exit, second_enter = b_out, a_in

                    if pet > max_pet_sec:
                        continue

                    res = PETResult(
                        pet_sec=round(pet, 4),
                        simultaneous_occupancy=False,
                        conflict_zone_id=zone_id,
                        conflict_zone_name=zone_name,
                        conflict_point=cpt,
                        first_user_role=first_role,
                        second_user_role=second_role,
                        first_exit_sec=round(first_exit, 3),
                        second_enter_sec=round(second_enter, 3),
                        occupancy_window_a=(round(a_in, 3), round(a_out, 3)),
                        occupancy_window_b=(round(b_in, 3), round(b_out, 3)),
                    )

                if best is None:
                    best = res
                else:
                    # Prefer lower PET; on tie prefer explicit named conflict zone
                    if res.pet_sec < best.pet_sec - 1e-4 or (
                        abs(res.pet_sec - best.pet_sec) <= 1e-4
                        and res.conflict_zone_id is not None
                        and best.conflict_zone_id is None
                    ):
                        best = res

    return best
