from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.database import Base, engine
from app.main import app


@pytest.fixture(scope="module")
def client():
    Base.metadata.create_all(bind=engine)
    with TestClient(app) as c:
        yield c


def _make_tiny_mp4(path: Path, frames: int = 12, fps: float = 10.0) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    for i in range(frames):
        frame = np.full((360, 640, 3), 180, dtype=np.uint8)
        cv2.rectangle(frame, (50 + i * 20, 160), (90 + i * 20, 220), (30, 60, 180), -1)
        writer.write(frame)
    writer.release()
    return path


def test_health_and_diagnostics(client: TestClient):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    d = client.get("/api/system/diagnostics")
    assert d.status_code == 200
    assert "opencv_version" in d.json()
    assert len(d.json()["privacy_guarantees"]) >= 3


def test_calibration_api_validation_and_crud(client: TestClient):
    # Invalid collinear points
    bad = client.post(
        "/api/calibrations/validate",
        json={
            "image_points": [[10, 10], [20, 10], [30, 10], [40, 50]],
            "world_points": [[0, 0], [5, 0], [10, 0], [10, 5]],
        },
    )
    assert bad.status_code == 200
    assert bad.json()["is_valid"] is False

    # Valid profile creation & cleanup
    create = client.post(
        "/api/calibrations",
        json={
            "name": "Pytest Calibration",
            "image_points": [[100, 300], [540, 300], [460, 120], [180, 120]],
            "world_points": [[0, 0], [20, 0], [20, 12], [0, 12]],
            "road_regions": [],
            "conflict_zones": [
                {"name": "Test Crosswalk", "zone_type": "pedestrian_crossing", "polygon_px": [[260, 280], [360, 280], [340, 140], [280, 140]]}
            ],
        },
    )
    assert create.status_code == 200
    cal_id = create.json()["id"]
    assert create.json()["is_valid"] is True

    del_res = client.delete(f"/api/calibrations/{cal_id}")
    assert del_res.status_code == 200


def test_upload_invalid_and_end_to_end_synthetic_and_reports(client: TestClient, tmp_path: Path):
    # Reject invalid upload extension
    bad = client.post(
        "/api/videos/upload",
        files={"file": ("bad.exe", b"mz123", "application/octet-stream")},
    )
    assert bad.status_code == 400

    # Valid tiny upload
    vid_file = _make_tiny_mp4(tmp_path / "sample_test.mp4")
    with vid_file.open("rb") as fh:
        up = client.post("/api/videos/upload", files={"file": ("sample_test.mp4", fh, "video/mp4")})
    assert up.status_code == 200
    vid_id = up.json()["id"]

    # Uncalibrated analysis job start & completion
    job_res = client.post(
        "/api/jobs",
        json={
            "video_id": vid_id,
            "calibration_profile_id": None,
            "confidence_threshold": 0.4,
            "sample_fps": 5.0,
            "inference_width": 480,
            "use_onnx": False,
            "detection_mode": "yolo",
        },
    )
    assert job_res.status_code == 200
    job_id = job_res.json()["id"]

    for _ in range(40):
        status = client.get(f"/api/jobs/{job_id}").json()["status"]
        if status in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.25)

    final_job = client.get(f"/api/jobs/{job_id}").json()
    assert final_job["status"] == "completed"
    assert final_job["is_calibrated_run"] is False

    # Dashboard, Analytics, Settings, and PDF/CSV Report generation
    assert client.get("/api/dashboard/overview?source_filter=all").status_code == 200
    assert client.get("/api/analytics/summary?source_filter=all").status_code == 200
    assert client.get("/api/settings").status_code == 200

    pdf_res = client.post(
        "/api/reports/generate",
        json={"job_id": job_id, "source_filter": "all", "title": "Pytest Report", "format": "pdf"},
    )
    assert pdf_res.status_code == 200
    dl = client.get(pdf_res.json()["download_url"])
    assert dl.status_code == 200
    assert dl.content[:4] == b"%PDF"

    csv_res = client.post(
        "/api/reports/generate",
        json={"job_id": job_id, "source_filter": "all", "title": "Pytest CSV", "format": "csv"},
    )
    assert csv_res.status_code == 200
    assert client.get(csv_res.json()["download_url"]).status_code == 200

    # Clean up test records
    assert client.delete(f"/api/jobs/{job_id}").status_code == 200
    assert client.delete(f"/api/videos/{vid_id}").status_code == 200
