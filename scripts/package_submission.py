"""Create clean reproducible submission/DRISHTI_Project.zip and verify extraction in temp dir."""
from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_DIRS = {
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    "dist",
    ".git",
    "submission",
}
EXCLUDE_FILES = {".env", "drishti.db", "drishti.db-shm", "drishti.db-wal"}


def should_include(path: Path) -> bool:
    rel = path.relative_to(ROOT)
    parts = rel.parts
    if any(p in EXCLUDE_DIRS for p in parts):
        return False
    if path.name in EXCLUDE_FILES:
        return False
    if path.suffix in {".pyc", ".pyo", ".pt", ".onnx", ".sqlite", ".db"}:
        return False
    if len(parts) >= 2 and parts[0] == "data" and parts[1] in {"uploads", "outputs"}:
        if path.name != ".gitkeep":
            return False
    # Exclude oversized sample files (> 10 MB) while keeping small CC BY-SA sample (< 5 MB) and attribution
    if path.is_file() and path.stat().st_size > 10 * 1024 * 1024:
        return False
    return True


def build_zip() -> Path:
    zip_path = ROOT / "submission" / "DRISHTI_Project.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()

    count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(ROOT.rglob("*")):
            if p.is_file() and should_include(p):
                arcname = Path("DRISHTI") / p.relative_to(ROOT)
                zf.write(p, arcname.as_posix())
                count += 1

    # Verify clean extraction into temp dir
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp)
        extracted_root = Path(tmp) / "DRISHTI"
        assert (extracted_root / "setup.bat").exists(), "Missing setup.bat in ZIP"
        assert (extracted_root / "start.bat").exists(), "Missing start.bat in ZIP"
        assert (extracted_root / "backend" / "requirements.txt").exists(), "Missing backend/requirements.txt"
        assert (extracted_root / "frontend" / "package.json").exists(), "Missing frontend/package.json"
        assert not (extracted_root / "backend" / ".venv").exists(), ".venv leaked into ZIP"
        assert not (extracted_root / "frontend" / "node_modules").exists(), "node_modules leaked into ZIP"

    size_mb = round(zip_path.stat().st_size / (1024 * 1024), 2)
    print(f"Verified ZIP created: {zip_path} ({count} files, {size_mb} MB)")
    return zip_path


if __name__ == "__main__":
    build_zip()
