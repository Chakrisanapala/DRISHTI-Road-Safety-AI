"""Fetch legally redistributable public sample traffic video(s) from Wikimedia Commons."""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.detection.detector import transcode_to_browser_mp4, validate_and_inspect_video


SAMPLES = [
    {
        "id": "real_sample_queens_crosswalk",
        "title": "Cars turning left against Walk signal, Northern Boulevard at 33rd Street, Queens, New York",
        "url": "https://upload.wikimedia.org/wikipedia/commons/7/7e/Cars_turning_left_against_Walk_signal%2C_Northern_Boulevard_at_33rd_Street%2C_Queens%2C_New_York.webm",
        "filename": "queens_crosswalk_sample.webm",
        "mp4_name": "queens_crosswalk_sample.mp4",
        "license": "CC BY-SA 4.0",
        "author": "Minh Nguyen",
        "source_page": "https://commons.wikimedia.org/wiki/File:Cars_turning_left_against_Walk_signal,_Northern_Boulevard_at_33rd_Street,_Queens,_New_York.webm",
        "include_in_repo": True,
    },
    {
        "id": "real_sample_chiang_mai",
        "title": "A intersection with traffic in Chiang Mai, Thailand",
        "url": "https://upload.wikimedia.org/wikipedia/commons/2/21/A_intersection_with_traffic_in_Chiang_Mai%2C_Thailand.ogv",
        "filename": "chiang_mai_intersection.ogv",
        "mp4_name": "chiang_mai_intersection.mp4",
        "license": "CC BY-SA 4.0",
        "author": "Amada44",
        "source_page": "https://commons.wikimedia.org/wiki/File:A_intersection_with_traffic_in_Chiang_Mai,_Thailand.ogv",
        "include_in_repo": False,
    },
]


def download_sample(item: dict, samples_dir: Path) -> dict:
    samples_dir.mkdir(parents=True, exist_ok=True)
    raw_path = samples_dir / item["filename"]
    mp4_path = samples_dir / item["mp4_name"]
    thumb_path = samples_dir / f"{item['id']}_thumb.jpg"

    if not mp4_path.exists():
        if not raw_path.exists():
            req = urllib.request.Request(
                item["url"],
                headers={"User-Agent": "DRISHTI-RoadSafety-Benchmark/1.0"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp, raw_path.open("wb") as out:
                out.write(resp.read())
        if transcode_to_browser_mp4(raw_path, mp4_path):
            raw_path.unlink(missing_ok=True)
        else:
            mp4_path = raw_path

    meta = validate_and_inspect_video(mp4_path, thumbnail_path=thumb_path)
    return {
        **item,
        "local_path": str(mp4_path),
        "thumbnail_path": str(thumb_path),
        "width": meta.width,
        "height": meta.height,
        "fps": meta.fps,
        "duration_sec": meta.duration_sec,
        "file_size_bytes": meta.file_size_bytes,
    }


def main(include_large: bool = False) -> None:
    samples_dir = ROOT / "data" / "samples"
    results = []
    for item in SAMPLES:
        if not item["include_in_repo"] and not include_large:
            continue
        try:
            info = download_sample(item, samples_dir)
            results.append(info)
            print(f"Prepared sample: {info['local_path']} ({info['width']}x{info['height']}, {info['duration_sec']}s)")
        except Exception as exc:
            print(f"Warning: could not fetch {item['id']}: {exc}")

    (samples_dir / "samples_manifest.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    md_lines = [
        "# Public Traffic Sample Attribution & Licensing\n",
        "All public footage used for real-video verification is sourced from Wikimedia Commons under permissive Creative Commons licenses.\n",
    ]
    for r in results:
        md_lines.append(
            f"- **{r['title']}**  \n"
            f"  Author: {r['author']} | License: {r['license']} | Source: {r['source_page']}  \n"
            f"  Local File: `{Path(r['local_path']).name}` ({r['width']}x{r['height']}, {r['duration_sec']} s)"
        )
    (samples_dir / "ATTRIBUTION.md").write_text("\n".join(md_lines), encoding="utf-8")


if __name__ == "__main__":
    main(include_large="--all" in sys.argv)
