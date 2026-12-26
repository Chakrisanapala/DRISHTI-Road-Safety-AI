from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from app.detection.rider_association import DisambiguatedDetection


def _bbox_to_xyah(bbox: Sequence[float]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    a = w / h
    return np.array([cx, cy, a, h], dtype=np.float64)


def _xyah_to_bbox(xyah: Sequence[float]) -> List[float]:
    cx, cy, a, h = xyah[:4]
    h = max(2.0, float(h))
    w = max(2.0, float(a) * h)
    return [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h]


def _iou_matrix(boxes_a: Sequence[Sequence[float]], boxes_b: Sequence[Sequence[float]]) -> np.ndarray:
    if not boxes_a or not boxes_b:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = np.maximum(1e-6, (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None]
    area_b = np.maximum(1e-6, (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None, :]
    union = np.maximum(1e-6, area_a + area_b - inter)
    return inter / union


def _classes_compatible(cls_a: str, cls_b: str) -> bool:
    person_group = {"pedestrian", "motorcycle_rider", "cyclist", "ambiguous_person_rider"}
    if cls_a in person_group and cls_b in person_group:
        return True
    return cls_a == cls_b


class BoxKalmanFilter:
    """Constant-velocity Kalman filter over [cx, cy, aspect_ratio, height] with variable dt."""

    def __init__(self, xyah: np.ndarray) -> None:
        self.mean = np.zeros(8, dtype=np.float64)
        self.mean[:4] = xyah
        h = max(10.0, float(xyah[3]))
        pos_var = (0.05 * h) ** 2
        vel_var = (8.0 * h) ** 2
        self.cov = np.diag([pos_var, pos_var, 0.05, pos_var, vel_var, vel_var, 0.5, vel_var])
        self._H = np.eye(4, 8, dtype=np.float64)

    def predict(self, dt: float) -> np.ndarray:
        dt = max(1e-3, min(float(dt), 2.0))
        F = np.eye(8, dtype=np.float64)
        for i in range(4):
            F[i, i + 4] = dt
        h = max(10.0, float(self.mean[3]))
        pos_std = 0.05 * h * dt
        vel_std = 1.5 * h * dt
        Q = np.diag([
            pos_std ** 2,
            pos_std ** 2,
            (1e-2 * dt) ** 2,
            pos_std ** 2,
            vel_std ** 2,
            vel_std ** 2,
            (5e-2 * dt) ** 2,
            vel_std ** 2,
        ])
        self.mean = F @ self.mean
        self.mean[2] = max(0.15, min(5.0, self.mean[2]))
        self.mean[3] = max(6.0, self.mean[3])
        self.cov = F @ self.cov @ F.T + Q
        return _xyah_to_bbox(self.mean[:4])

    def update(self, bbox: Sequence[float]) -> None:
        z = _bbox_to_xyah(bbox)
        h = max(10.0, float(z[3]))
        R = np.diag([(0.05 * h) ** 2, (0.05 * h) ** 2, 1e-2, (0.05 * h) ** 2])
        y = z - self._H @ self.mean
        S = self._H @ self.cov @ self._H.T + R
        K = self.cov @ self._H.T @ np.linalg.inv(S)
        self.mean = self.mean + K @ y
        self.cov = (np.eye(8) - K @ self._H) @ self.cov


@dataclass
class TrackObservation:
    frame_idx: int
    timestamp_sec: float
    bbox: List[float]
    ground_u: float
    ground_v: float
    confidence: float
    semantic_class: str
    raw_class: str
    rider_association_score: Optional[float]
    uncertainty_flag: bool
    associated_vehicle_det_idx: Optional[int]
    is_predicted: bool = False


@dataclass
class STrack:
    track_id: int
    kf: BoxKalmanFilter
    semantic_class: str
    raw_class: str
    confidence: float
    last_frame_idx: int
    last_timestamp_sec: float
    hits: int = 1
    lost_frames: int = 0
    state: str = "tentative"  # tentative | confirmed | lost | removed
    history: List[TrackObservation] = field(default_factory=list)
    _pending_predictions: List[TrackObservation] = field(default_factory=list)
    _class_votes: Dict[str, int] = field(default_factory=dict)

    @property
    def current_bbox(self) -> List[float]:
        return _xyah_to_bbox(self.kf.mean[:4])

    def record_class_vote(self, sem_cls: str) -> None:
        self._class_votes[sem_cls] = self._class_votes.get(sem_cls, 0) + 1
        # Prioritize unambiguous classifications over ambiguous when tie or strong support
        if sem_cls != "ambiguous_person_rider":
            self.semantic_class = max(
                self._class_votes.items(),
                key=lambda kv: (kv[1], 1 if kv[0] != "ambiguous_person_rider" else 0),
            )[0]
        elif not self._class_votes:
            self.semantic_class = sem_cls

    def predict_to(self, frame_idx: int, timestamp_sec: float) -> List[float]:
        dt = max(1e-3, timestamp_sec - self.last_timestamp_sec)
        pred_bbox = self.kf.predict(dt)
        self.last_frame_idx = frame_idx
        self.last_timestamp_sec = timestamp_sec
        return pred_bbox

    def update_with_detection(
        self,
        det: DisambiguatedDetection,
        det_idx: int,
        frame_idx: int,
        timestamp_sec: float,
    ) -> None:
        # Flush occluded predictions only when track is re-acquired!
        if self._pending_predictions:
            self.history.extend(self._pending_predictions)
            self._pending_predictions.clear()

        self.kf.update(det.bbox)
        self.confidence = det.confidence
        self.raw_class = det.raw_class
        self.record_class_vote(det.semantic_class)
        self.last_frame_idx = frame_idx
        self.last_timestamp_sec = timestamp_sec
        self.hits += 1
        self.lost_frames = 0
        if self.hits >= 2:
            self.state = "confirmed"

        gu = 0.5 * (det.bbox[0] + det.bbox[2])
        gv = det.bbox[3]
        self.history.append(
            TrackObservation(
                frame_idx=frame_idx,
                timestamp_sec=timestamp_sec,
                bbox=list(det.bbox),
                ground_u=gu,
                ground_v=gv,
                confidence=det.confidence,
                semantic_class=det.semantic_class,
                raw_class=det.raw_class,
                rider_association_score=det.rider_association_score,
                uncertainty_flag=det.uncertainty_flag,
                associated_vehicle_det_idx=det.associated_vehicle_idx,
                is_predicted=False,
            )
        )

    def mark_missed(self, frame_idx: int, timestamp_sec: float) -> None:
        self.lost_frames += 1
        if self.state in ("confirmed", "lost"):
            self.state = "lost"
            pred_bbox = self.current_bbox
            self._pending_predictions.append(
                TrackObservation(
                    frame_idx=frame_idx,
                    timestamp_sec=timestamp_sec,
                    bbox=pred_bbox,
                    ground_u=0.5 * (pred_bbox[0] + pred_bbox[2]),
                    ground_v=pred_bbox[3],
                    confidence=max(0.1, self.confidence * 0.5),
                    semantic_class=self.semantic_class,
                    raw_class=self.raw_class,
                    rider_association_score=None,
                    uncertainty_flag=True,
                    associated_vehicle_det_idx=None,
                    is_predicted=True,
                )
            )
        elif self.state == "tentative":
            self.state = "removed"


class ByteTracker:
    """
    Two-stage ByteTrack multi-object tracker using Kalman motion + IoU Hungarian matching.

    Stage 1 matches high-confidence detections (>= high_thresh).
    Stage 2 recovers partially occluded objects using low-confidence detections (>= low_thresh).
    """

    def __init__(
        self,
        high_thresh: float = 0.45,
        low_thresh: float = 0.15,
        iou_thresh_high: float = 0.25,
        iou_thresh_low: float = 0.30,
        max_lost_seconds: float = 2.0,
        min_hits: int = 2,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.iou_thresh_high = iou_thresh_high
        self.iou_thresh_low = iou_thresh_low
        self.max_lost_seconds = max_lost_seconds
        self.min_hits = min_hits

        self._next_track_id = 1
        self._active_tracks: List[STrack] = []
        self._completed_tracks: List[STrack] = []

    def _associate(
        self,
        tracks: List[STrack],
        detections: List[Tuple[int, DisambiguatedDetection]],
        iou_thresh: float,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))

        t_boxes = [t.current_bbox for t in tracks]
        d_boxes = [d[1].bbox for d in detections]
        ious = _iou_matrix(t_boxes, d_boxes)

        cost = 1.0 - ious
        for ti, trk in enumerate(tracks):
            for di, (_, det) in enumerate(detections):
                if not _classes_compatible(trk.semantic_class, det.semantic_class):
                    cost[ti, di] = 1e6

        row_ind, col_ind = linear_sum_assignment(cost)
        matches: List[Tuple[int, int]] = []
        unmatched_tracks = set(range(len(tracks)))
        unmatched_dets = set(range(len(detections)))

        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < 1.0 - iou_thresh and ious[r, c] >= iou_thresh:
                matches.append((r, c))
                unmatched_tracks.discard(r)
                unmatched_dets.discard(c)

        return matches, sorted(unmatched_tracks), sorted(unmatched_dets)

    def update(
        self,
        detections: Sequence[DisambiguatedDetection],
        frame_idx: int,
        timestamp_sec: float,
    ) -> List[STrack]:
        for trk in self._active_tracks:
            trk.predict_to(frame_idx, timestamp_sec)

        high_dets: List[Tuple[int, DisambiguatedDetection]] = []
        low_dets: List[Tuple[int, DisambiguatedDetection]] = []
        for idx, det in enumerate(detections):
            if det.confidence >= self.high_thresh:
                high_dets.append((idx, det))
            elif det.confidence >= self.low_thresh:
                low_dets.append((idx, det))

        # Stage 1: match confirmed & lost tracks first, then tentative
        confirmed_pool = [t for t in self._active_tracks if t.state in ("confirmed", "lost")]
        tentative_pool = [t for t in self._active_tracks if t.state == "tentative"]

        matches_1, unm_conf, unm_high_idx = self._associate(
            confirmed_pool, high_dets, self.iou_thresh_high
        )
        for ti, di in matches_1:
            orig_idx, det = high_dets[di]
            confirmed_pool[ti].update_with_detection(det, orig_idx, frame_idx, timestamp_sec)

        # Stage 2: associate remaining confirmed/lost tracks with low-confidence detections
        rem_tracks = [confirmed_pool[i] for i in unm_conf]
        matches_2, unm_rem_idx, _ = self._associate(rem_tracks, low_dets, self.iou_thresh_low)
        for ti, di in matches_2:
            orig_idx, det = low_dets[di]
            rem_tracks[ti].update_with_detection(det, orig_idx, frame_idx, timestamp_sec)

        for ti in unm_rem_idx:
            rem_tracks[ti].mark_missed(frame_idx, timestamp_sec)

        # Match tentative tracks with remaining high-confidence detections
        rem_high_dets = [high_dets[i] for i in unm_high_idx]
        matches_3, unm_tent_idx, new_det_idx = self._associate(
            tentative_pool, rem_high_dets, self.iou_thresh_high
        )
        for ti, di in matches_3:
            orig_idx, det = rem_high_dets[di]
            tentative_pool[ti].update_with_detection(det, orig_idx, frame_idx, timestamp_sec)

        for ti in unm_tent_idx:
            tentative_pool[ti].mark_missed(frame_idx, timestamp_sec)

        # Spawn new tentative tracks for unmatched high-confidence detections
        for di in new_det_idx:
            orig_idx, det = rem_high_dets[di]
            kf = BoxKalmanFilter(_bbox_to_xyah(det.bbox))
            trk = STrack(
                track_id=self._next_track_id,
                kf=kf,
                semantic_class=det.semantic_class,
                raw_class=det.raw_class,
                confidence=det.confidence,
                last_frame_idx=frame_idx,
                last_timestamp_sec=timestamp_sec,
                hits=0,
                state="tentative",
            )
            self._next_track_id += 1
            trk.update_with_detection(det, orig_idx, frame_idx, timestamp_sec)
            if self.min_hits <= 1:
                trk.state = "confirmed"
            self._active_tracks.append(trk)

        # Archive expired lost tracks & discard stale unconfirmed tracks
        still_active: List[STrack] = []
        for trk in self._active_tracks:
            last_obs_ts = trk.history[-1].timestamp_sec if trk.history else trk.last_timestamp_sec
            lost_duration = timestamp_sec - last_obs_ts
            if trk.state == "removed":
                if trk.hits >= self.min_hits:
                    self._completed_tracks.append(trk)
                continue
            if trk.state == "lost" and lost_duration > self.max_lost_seconds:
                trk._pending_predictions.clear()
                self._completed_tracks.append(trk)
                continue
            still_active.append(trk)

        self._active_tracks = still_active
        return [t for t in self._active_tracks if t.state == "confirmed"]

    def finalize(self) -> List[STrack]:
        """Return all confirmed tracks (with >= min_hits observations)."""
        all_tracks: List[STrack] = []
        for trk in self._completed_tracks + self._active_tracks:
            trk._pending_predictions.clear()
            if len(trk.history) >= self.min_hits:
                all_tracks.append(trk)
        all_tracks.sort(key=lambda t: t.track_id)
        return all_tracks
