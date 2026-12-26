# DRISHTI Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Object Detection** | Ultralytics YOLO11n (`yolo11n.pt` / `yolo11n.onnx`), PyTorch CPU (`2.16.0+cpu`), ONNX Runtime (`1.32.0`) | Lightweight CPU inference on pedestrians, motorcycles, bicycles, cars, buses, and trucks |
| **Rider Disambiguation** | Custom Geometric & Posture Scorer (`rider_association.py`) | Distinguishes exposed pedestrians from mounted motorcycle/bicycle riders with explicit uncertainty handling |
| **Multi-Object Tracking** | Custom Two-Stage ByteTrack + Variable-`dt` Kalman Filter (`bytetrack.py`) | Preserves track IDs across temporary occlusions using actual frame timestamps |
| **Camera Calibration** | OpenCV Planar Homography (`cv2.findHomography`), Geometry Conditioning | Converts ground-contact points `(u, v)` to road coordinates `(X, Y)` in metres with collinear/bow-tie rejection |
| **Surrogate Safety Engine** | SciPy + Shapely + Custom Kinematic Models (`ttc.py`, `pet.py`, `risk_classifier.py`) | Envelope-based TTC, time-to-closest-approach (`t_CPA`), timestamp-interpolated PET, deduplication, provisional risk classification |
| **Backend & Database** | Python 3.11.16, FastAPI (`0.168.5`), SQLAlchemy (`2.1.10`), SQLite (WAL mode), Pydantic (`2.14.4`) | REST API, Swagger `/docs`, background video jobs, range-streamed MP4 playback, 11 relational tables |
| **Video & Reporting** | OpenCV (`5.1.0`), `imageio-ffmpeg` (`0.8.2`), ReportLab (`5.2.0`), `python-docx` (`1.2.0`), Matplotlib | Browser-compatible H.264 MP4 annotation, privacy-masked evidence export, PDF safety reports, CSV export |
| **Frontend UI** | React 18, TypeScript 5, Vite 6, Tailwind CSS 3.4, Recharts, Lucide React, HTML5 Canvas & SVG | 8-page transportation intelligence platform with interactive overlays and calibration studio |
