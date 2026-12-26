from __future__ import annotations

import json
from typing import Any, Dict

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models.entities import SystemSetting
from app.safety.risk_classifier import RiskThresholds


DEFAULT_THRESHOLD_CONFIG: Dict[str, Any] = {
    "critical_ttc_sec": 1.0,
    "high_ttc_sec": 1.5,
    "moderate_ttc_sec": 2.5,
    "low_ttc_sec": 4.0,
    "critical_pet_sec": 0.8,
    "high_pet_sec": 1.5,
    "moderate_pet_sec": 2.5,
    "low_pet_sec": 4.0,
    "close_separation_m": 1.2,
    "min_track_observations": 3,
    "min_mean_confidence": 0.35,
}


def get_runtime_settings(db: Session) -> Dict[str, Any]:
    cfg = get_settings()
    defaults: Dict[str, Any] = {
        "confidence_threshold": cfg.default_confidence,
        "sample_fps": cfg.default_sample_fps,
        "inference_width": cfg.inference_width,
        "use_onnx": cfg.use_onnx,
        "data_retention_days": cfg.data_retention_days,
        **DEFAULT_THRESHOLD_CONFIG,
    }
    rows = db.query(SystemSetting).all()
    for row in rows:
        try:
            defaults[row.key] = json.loads(row.value_json)
        except Exception:
            pass
    return defaults


def get_risk_thresholds(db: Session) -> RiskThresholds:
    data = get_runtime_settings(db)
    return RiskThresholds(
        critical_ttc_sec=float(data["critical_ttc_sec"]),
        high_ttc_sec=float(data["high_ttc_sec"]),
        moderate_ttc_sec=float(data["moderate_ttc_sec"]),
        low_ttc_sec=float(data["low_ttc_sec"]),
        critical_pet_sec=float(data["critical_pet_sec"]),
        high_pet_sec=float(data["high_pet_sec"]),
        moderate_pet_sec=float(data["moderate_pet_sec"]),
        low_pet_sec=float(data["low_pet_sec"]),
        close_separation_m=float(data["close_separation_m"]),
        min_track_observations=int(data["min_track_observations"]),
        min_mean_confidence=float(data["min_mean_confidence"]),
    )


def update_runtime_settings(db: Session, updates: Dict[str, Any]) -> Dict[str, Any]:
    for key, val in updates.items():
        if val is None:
            continue
        existing = db.get(SystemSetting, key)
        if existing:
            existing.value_json = json.dumps(val)
        else:
            db.add(
                SystemSetting(
                    key=key,
                    value_json=json.dumps(val),
                    description=f"User-configured parameter: {key}",
                )
            )
    db.commit()
    return get_runtime_settings(db)
