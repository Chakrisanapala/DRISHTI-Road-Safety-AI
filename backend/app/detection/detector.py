from __future__ import annotations

import os
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.core.config import get_settings
from app.detection.rider_association import RawDetection


# COCO class indices relevant to urban road safety
COCO_TARGET_CLASSES: Dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".webm", ".mkv", ".ogv"}


@dataclass
class VideoMetadata:
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    file_size_bytes: int


def transcode_to_browser_mp4(input_path: Path, output_path: Path) -> bool:
    """Transcode a video to H.264 MP4 using bundled imageio-ffmpeg so HTML5 <video> plays reliably."""
    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return False

    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(input_path),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "24",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(output_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=180,
            check=False,
        )
        return proc.returncode == 0 and output_path.exists() and output_path.stat().st_size > 1000
    except Exception:
        return False


def validate_and_inspect_video(
    video_path: Path,
    thumbnail_path: Optional[Path] = None,
) -> VideoMetadata:
    """Validate decoder compatibility, extract metadata, and save a preview thumbnail."""
    if not video_path.exists() or not video_path.is_file():
        raise ValueError("Video file does not exist.")

    ext = video_path.suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{ext}'. Allowed formats: MP4, AVI, MOV (plus WEBM/OGV)."
        )

    size_bytes = video_path.stat().st_size
    if size_bytes <= 0:
        raise ValueError("Uploaded video file is empty.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError("Video decoder could not open the file. Verify codec and container format.")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        ret, first_frame = cap.read()
        if not ret or first_frame is None or first_frame.size == 0:
            raise ValueError("Video contains no decodable frames.")

        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]

        # Handle containers where frame_count or fps is reported inaccurately
        if fps <= 0.1 or fps > 240.0 or np.isnan(fps):
            fps = 25.0

        if frame_count <= 0:
            counted = 1
            while True:
                ok = cap.grab()
                if not ok:
                    break
                counted += 1
                if counted > 15000:
                    break
            frame_count = counted

        duration_sec = round(frame_count / fps, 3)

        if thumbnail_path is not None:
            thumbnail_path.parent.mkdir(parents=True, exist_ok=True)
            # Pick a representative frame slightly into the video (~10% or frame 5) if available
            target_idx = min(max(0, frame_count // 10), max(0, frame_count - 1))
            if target_idx > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                ok_t, thumb_frame = cap.read()
                if ok_t and thumb_frame is not None:
                    first_frame = thumb_frame
            cv2.imwrite(str(thumbnail_path), first_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    finally:
        cap.release()

    return VideoMetadata(
        width=width,
        height=height,
        fps=round(fps, 3),
        frame_count=frame_count,
        duration_sec=duration_sec,
        file_size_bytes=size_bytes,
    )


class YOLODetector:
    """
    Thread-safe CPU-optimized YOLO11n detector with optional ONNX Runtime acceleration.
    Prioritizes vulnerable road users (pedestrians) and two-wheelers (motorcycles, bicycles).
    """

    _lock = threading.Lock()
    _models: Dict[str, object] = {}

    def __init__(self, use_onnx: bool = False, inference_width: int = 640) -> None:
        self.settings = get_settings()
        self.use_onnx = use_onnx
        self.inference_width = max(320, min(1280, int(inference_width)))

    def _get_model(self):
        pt_path = Path(self.settings.model_path)
        onnx_path = Path(self.settings.onnx_model_path)

        key = f"onnx:{onnx_path}" if self.use_onnx and onnx_path.exists() else f"pt:{pt_path}"
        if key in self._models:
            return self._models[key], ("onnx" if key.startswith("onnx:") else "pytorch")

        with self._lock:
            if key in self._models:
                return self._models[key], ("onnx" if key.startswith("onnx:") else "pytorch")

            from ultralytics import YOLO

            # Ensure CPU execution
            os.environ.setdefault("OMP_NUM_THREADS", "4")

            if self.use_onnx:
                if not onnx_path.exists():
                    if not pt_path.exists():
                        pt_model = YOLO("yolo11n.pt")
                        pt_path.parent.mkdir(parents=True, exist_ok=True)
                        default_downloaded = Path("yolo11n.pt")
                        if default_downloaded.exists() and not pt_path.exists():
                            default_downloaded.replace(pt_path)
                    base_model = YOLO(str(pt_path if pt_path.exists() else "yolo11n.pt"))
                    exported = base_model.export(format="onnx", imgsz=self.inference_width, simplify=False)
                    exported_path = Path(str(exported))
                    if exported_path.exists() and exported_path.resolve() != onnx_path.resolve():
                        exported_path.replace(onnx_path)
                if onnx_path.exists():
                    model = YOLO(str(onnx_path), task="detect")
                    self._models[f"onnx:{onnx_path}"] = model
                    return model, "onnx"

            if pt_path.exists():
                model = YOLO(str(pt_path))
            else:
                pt_path.parent.mkdir(parents=True, exist_ok=True)
                model = YOLO("yolo11n.pt")
                local_file = Path("yolo11n.pt")
                if local_file.exists() and local_file.resolve() != pt_path.resolve():
                    local_file.replace(pt_path)

            self._models[f"pt:{pt_path}"] = model
            return model, "pytorch"

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: float = 0.35,
    ) -> Tuple[List[RawDetection], str]:
        """
        Detect traffic classes on a single frame.
        Uses low stage-2 floor (min(0.15, conf_threshold * 0.5)) so ByteTrack can recover
        occluded pedestrians and two-wheelers without polluting high-confidence tracks.
        """
        model, backend = self._get_model()
        stage2_floor = max(0.12, min(0.20, conf_threshold * 0.55))

        results = model.predict(
            source=frame_bgr,
            conf=stage2_floor,
            iou=0.50,
            imgsz=self.inference_width,
            classes=list(COCO_TARGET_CLASSES.keys()),
            device="cpu",
            verbose=False,
        )

        detections: List[RawDetection] = []
        if not results:
            return detections, backend

        res = results[0]
        if res.boxes is None or len(res.boxes) == 0:
            return detections, backend

        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)

        for box, conf, cid in zip(xyxy, confs, clss):
            if cid not in COCO_TARGET_CLASSES:
                continue
            raw_cls = COCO_TARGET_CLASSES[cid]
            c_val = float(conf)
            # Keep Stage-2 low-confidence candidates only for priority VRU / two-wheeler classes
            if c_val < conf_threshold and raw_cls not in ("person", "motorcycle", "bicycle"):
                continue
            detections.append(
                RawDetection(
                    class_id=int(cid),
                    raw_class=raw_cls,
                    confidence=round(c_val, 4),
                    bbox=[round(float(v), 2) for v in box.tolist()],
                )
            )

        return detections, backend
