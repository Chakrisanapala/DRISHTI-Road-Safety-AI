from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Application configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_prefix="DRISHTI_",
        env_file=str(ROOT_DIR / ".env"),
        extra="ignore",
    )

    app_name: str = "DRISHTI"
    app_version: str = "1.0.0"
    env: str = "development"
    host: str = "127.0.0.1"
    port: int = 8000

    database_url: str = f"sqlite:///{(ROOT_DIR / 'data' / 'drishti.db').as_posix()}"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    max_upload_mb: int = 250
    default_confidence: float = 0.35
    default_sample_fps: float = 5.0
    inference_width: int = 640
    model_path: str = str(ROOT_DIR / "models" / "yolo11n.pt")
    onnx_model_path: str = str(ROOT_DIR / "models" / "yolo11n.onnx")
    use_onnx: bool = False
    data_retention_days: int = 30

    @property
    def cors_origin_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def root_dir(self) -> Path:
        return ROOT_DIR

    @property
    def data_dir(self) -> Path:
        return ROOT_DIR / "data"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def outputs_dir(self) -> Path:
        return self.data_dir / "outputs"

    @property
    def samples_dir(self) -> Path:
        return self.data_dir / "samples"

    @property
    def synthetic_dir(self) -> Path:
        return self.data_dir / "synthetic"

    @property
    def calibration_dir(self) -> Path:
        return self.data_dir / "calibration"

    @property
    def models_dir(self) -> Path:
        return ROOT_DIR / "models"

    def ensure_directories(self) -> None:
        for path in (
            self.data_dir,
            self.uploads_dir,
            self.outputs_dir,
            self.samples_dir,
            self.synthetic_dir,
            self.calibration_dir,
            self.models_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
