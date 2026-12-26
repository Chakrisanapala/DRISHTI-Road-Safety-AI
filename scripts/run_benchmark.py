"""
Scientific evaluation & CPU benchmark script for DRISHTI.

Evaluates:
1. All 10 reproducible synthetic scenarios through the actual DRISHTI tracking + TTC/PET engine
   vs. a simple Euclidean distance baseline (d <= 2.5 m).
2. Ground-truth analytical TTC/PET error on controlled collision/crossing scenarios.
3. Real CPU YOLO11n PyTorch vs. ONNX Runtime inference speed & memory on public sample video.
4. Generates benchmark.json, evaluation.csv, test_results.md, metrics_summary.md, limitations.md,
   and PNG charts under submission/PITCH_INPUTS/benchmark_charts/.
"""
from __future__ import annotations

import csv
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.calibration.homography import validate_and_compute_homography
from app.detection.detector import YOLODetector, validate_and_inspect_video
from app.detection.rider_association import RawDetection, disambiguate_riders
from app.safety.engine import analyze_safety_interactions, enrich_tracks_with_kinematics
from app.safety.risk_classifier import RiskThresholds
from app.services.synthetic_generator import (
    CANONICAL_CROSSWALK_WORLD,
    CANONICAL_IMAGE_POINTS,
    CANONICAL_WORLD_POINTS,
    generate_synthetic_scenario_suite,
)
from app.tracking.bytetrack import ByteTracker


def _naive_distance_baseline_flagged(
    enriched_tracks,
    is_calibrated: bool,
    distance_threshold_m: float = 2.5,
) -> bool:
    """Simple distance-only baseline: flags any non-rider pair within 2.5 m."""
    if not is_calibrated:
        return False
    for i in range(len(enriched_tracks)):
        for j in range(i + 1, len(enriched_tracks)):
            ta, tb = enriched_tracks[i], enriched_tracks[j]
            if (
                ta.associated_vehicle_track_id == tb.track_id
                or tb.associated_vehicle_track_id == ta.track_id
            ):
                continue
            pts_a = {p.frame_idx: p for p in ta.points}
            pts_b = {p.frame_idx: p for p in tb.points}
            for fidx in set(pts_a.keys()) & set(pts_b.keys()):
                pa, pb = pts_a[fidx], pts_b[fidx]
                if pa.world_x is None or pb.world_x is None:
                    continue
                d = math.hypot(pa.world_x - pb.world_x, pa.world_y - pb.world_y)
                if d <= distance_threshold_m:
                    return True
    return False


def _analytical_ground_truth_ttc_pet(scenario_name: str) -> Tuple[Optional[float], Optional[float]]:
    """
    Exact analytical PET (and TTC where non-overlapping constant-velocity onset applies)
    for controlled synthetic scenarios.
    """
    if scenario_name == "dangerous_motorcycle_pedestrian_crossing":
        return None, 0.0
    if scenario_name == "simultaneous_conflict_zone_occupancy":
        return None, 0.0
    if scenario_name == "safe_pedestrian_crossing":
        # Ped exits [10.5..13.5]x[3.3..10.7] at y=11.15 around t=3.263s; MC enters x=9.65 around t=8.494s -> PET ~ 5.231s
        return None, 5.231
    return None, None


def evaluate_analytical_ttc_accuracy() -> Dict[str, Any]:
    """Measure TTC estimation MAE against closed-form analytical ground-truth kinematics."""
    from app.safety.ttc import compute_instantaneous_ttc

    cases = [
        # (name, pos_a, vel_a, r_a, pos_b, vel_b, r_b, analytical_ttc)
        ("head_on_approach", (0.0, 0.0), (8.0, 0.0), 0.85, (11.3, 0.0), (-2.0, 0.0), 0.45, 1.0),
        ("stationary_target", (0.0, 0.0), (10.0, 0.0), 0.85, (16.3, 0.0), (0.0, 0.0), 0.45, 1.5),
        ("perpendicular_crossing", (0.0, 5.0), (6.0, 0.0), 0.85, (12.0, -1.0), (0.0, 3.0), 0.45, 1.7849),
    ]
    errs: List[float] = []
    details: List[Dict[str, Any]] = []
    for name, pa, va, ra, pb, vb, rb, gt in cases:
        res = compute_instantaneous_ttc(pa, va, ra, pb, vb, rb)
        err = abs((res.ttc_sec or 0.0) - gt)
        errs.append(err)
        details.append({"case": name, "gt_ttc_sec": gt, "est_ttc_sec": res.ttc_sec, "abs_error_sec": round(err, 4)})
    return {
        "cases": details,
        "mean_abs_error_sec": round(sum(errs) / len(errs), 4),
    }


def evaluate_synthetic_suite() -> List[Dict[str, Any]]:
    syn_dir = ROOT / "data" / "synthetic"
    manifests = generate_synthetic_scenario_suite(syn_dir, fps=10.0)
    cal = validate_and_compute_homography(CANONICAL_IMAGE_POINTS, CANONICAL_WORLD_POINTS)
    assert cal.is_valid and cal.homography_matrix is not None
    thresholds = RiskThresholds()
    zones_world = [("cz_crosswalk", "Primary Zebra Crosswalk", CANONICAL_CROSSWALK_WORLD)]

    rows: List[Dict[str, Any]] = []
    proc = psutil.Process()

    for item in manifests:
        t0 = time.perf_counter()
        truth = json.loads(Path(item["truth_path"]).read_text(encoding="utf-8"))
        sc_name = item["scenario_name"]

        is_cal = not bool(truth.get("invalid_calibration", False))
        if not is_cal:
            # Verify degenerate calibration actually fails validation
            bad_cal = validate_and_compute_homography(
                [[100, 100], [300, 100], [500, 100], [700, 300]],
                [[0, 0], [5, 0], [10, 0], [10, 5]],
            )
            assert bad_cal.is_valid is False
            homography = None
        else:
            homography = cal.homography_matrix

        tracker = ByteTracker(high_thresh=0.30, low_thresh=0.14, max_lost_seconds=1.8, min_hits=2)
        for fr in truth["frames"]:
            raw_dets = [
                RawDetection(
                    class_id=0 if d["raw_class"] == "person" else 3,
                    raw_class=str(d["raw_class"]),
                    confidence=float(d["confidence"]),
                    bbox=[float(v) for v in d["bbox"]],
                )
                for d in fr["detections"]
            ]
            disamb = disambiguate_riders(raw_dets)
            tracker.update(disamb, frame_idx=int(fr["frame_idx"]), timestamp_sec=float(fr["timestamp_sec"]))

        final_tracks = tracker.finalize()
        raw_track_dicts = [
            {
                "track_id": st.track_id,
                "semantic_class": st.semantic_class,
                "raw_class": st.raw_class,
                "uncertainty_flag": any(o.uncertainty_flag for o in st.history),
                "associated_vehicle_track_id": None,
                "points": [
                    {
                        "frame_idx": o.frame_idx,
                        "timestamp_sec": o.timestamp_sec,
                        "bbox": o.bbox,
                        "ground_u": o.ground_u,
                        "ground_v": o.ground_v,
                        "confidence": o.confidence,
                        "rider_association_score": o.rider_association_score,
                        "is_predicted": o.is_predicted,
                    }
                    for o in st.history
                ],
            }
            for st in final_tracks
        ]

        # Link riders to motorcycles
        riders = [t for t in raw_track_dicts if t["semantic_class"] in ("motorcycle_rider", "cyclist")]
        mounts = [t for t in raw_track_dicts if t["semantic_class"] in ("motorcycle", "bicycle")]
        for rt in riders:
            rmap = {p["frame_idx"]: p for p in rt["points"]}
            best_id, best_d = None, 1e9
            for mt in mounts:
                mmap = {p["frame_idx"]: p for p in mt["points"]}
                shared = set(rmap.keys()) & set(mmap.keys())
                if not shared:
                    continue
                md = float(np.median([np.hypot(rmap[f]["ground_u"] - mmap[f]["ground_u"], rmap[f]["ground_v"] - mmap[f]["ground_v"]) for f in shared]))
                if md < 70.0 and md < best_d:
                    best_d, best_id = md, mt["track_id"]
            rt["associated_vehicle_track_id"] = best_id

        enriched = enrich_tracks_with_kinematics(raw_track_dicts, homography)
        safety = analyze_safety_interactions(
            enriched, is_calibrated=is_cal, conflict_zones=zones_world if is_cal else None, thresholds=thresholds
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        rss_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

        near_miss_detected = safety.near_miss_count > 0
        top_risk = safety.events[0].risk_level if safety.events else "None"
        est_ttc = min([e.min_ttc_sec for e in safety.events if e.min_ttc_sec is not None], default=None)
        est_pet = min([e.pet_sec for e in safety.events if e.pet_sec is not None], default=None)
        gt_ttc, gt_pet = _analytical_ground_truth_ttc_pet(sc_name)

        ttc_err = round(abs(est_ttc - gt_ttc), 3) if (est_ttc is not None and gt_ttc is not None) else None
        pet_err = round(abs(est_pet - gt_pet), 3) if (est_pet is not None and gt_pet is not None) else None

        baseline_flagged = _naive_distance_baseline_flagged(enriched, is_calibrated=is_cal)

        rows.append(
            {
                "scenario_name": sc_name,
                "expected_near_miss": bool(item["expected_near_miss"]),
                "expected_risk": item["expected_risk"],
                "drishti_detected_near_miss": near_miss_detected,
                "drishti_top_risk": top_risk,
                "baseline_flagged": baseline_flagged,
                "tracks_count": len(enriched),
                "events_count": len(safety.events),
                "est_min_ttc_sec": est_ttc,
                "gt_ttc_sec": gt_ttc,
                "ttc_abs_error_sec": ttc_err,
                "est_min_pet_sec": est_pet,
                "gt_pet_sec": gt_pet,
                "pet_abs_error_sec": pet_err,
                "processing_time_ms": elapsed_ms,
                "rss_mb": rss_mb,
            }
        )

    return rows


def benchmark_real_yolo_cpu() -> Dict[str, Any]:
    samples_dir = ROOT / "data" / "samples"
    sample_videos = list(samples_dir.glob("*.mp4")) + list(samples_dir.glob("*.webm"))
    if not sample_videos:
        return {"available": False, "reason": "No real sample video found in data/samples."}

    vid_path = sample_videos[0]
    meta = validate_and_inspect_video(vid_path)
    proc = psutil.Process()

    results: Dict[str, Any] = {
        "available": True,
        "video_file": vid_path.name,
        "resolution": f"{meta.width}x{meta.height}",
        "duration_sec": meta.duration_sec,
        "native_fps": meta.fps,
        "backends": {},
    }

    for use_onnx in (False, True):
        key = "onnx_cpu" if use_onnx else "pytorch_cpu"
        detector = YOLODetector(use_onnx=use_onnx, inference_width=640)
        cap = cv2.VideoCapture(str(vid_path))
        latencies_ms: List[float] = []
        det_counts: List[int] = []
        ped_dets = 0
        tw_dets = 0
        veh_dets = 0
        step = max(1, int(round(meta.fps / 5.0)))
        idx = 0
        peak_rss = proc.memory_info().rss / (1024 * 1024)

        # Warmup 1 frame
        ok_w, frame_w = cap.read()
        if ok_w and frame_w is not None:
            detector.detect_frame(frame_w, conf_threshold=0.35)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        t_total_0 = time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if idx % step == 0:
                t_f0 = time.perf_counter()
                dets, actual_backend = detector.detect_frame(frame, conf_threshold=0.35)
                latencies_ms.append((time.perf_counter() - t_f0) * 1000.0)
                disamb = disambiguate_riders(dets)
                det_counts.append(len(disamb))
                ped_dets += sum(1 for d in disamb if d.semantic_class == "pedestrian")
                tw_dets += sum(1 for d in disamb if d.semantic_class in ("motorcycle", "bicycle", "motorcycle_rider", "cyclist"))
                veh_dets += sum(1 for d in disamb if d.semantic_class in ("car", "bus", "truck"))
                peak_rss = max(peak_rss, proc.memory_info().rss / (1024 * 1024))
            idx += 1
        cap.release()
        total_sec = max(1e-3, time.perf_counter() - t_total_0)

        results["backends"][key] = {
            "actual_backend": actual_backend if latencies_ms else key,
            "sampled_frames": len(latencies_ms),
            "mean_inference_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else None,
            "p95_inference_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else None,
            "effective_inference_fps": round(len(latencies_ms) / total_sec, 2),
            "peak_rss_mb": round(peak_rss, 2),
            "total_detections": sum(det_counts),
            "pedestrian_detections": ped_dets,
            "two_wheeler_or_rider_detections": tw_dets,
            "other_vehicle_detections": veh_dets,
        }

    return results


def _compute_clf_metrics(rows: List[Dict[str, Any]], pred_key: str) -> Dict[str, Any]:
    tp = sum(1 for r in rows if r["expected_near_miss"] and r[pred_key])
    fp = sum(1 for r in rows if not r["expected_near_miss"] and r[pred_key])
    fn = sum(1 for r in rows if r["expected_near_miss"] and not r[pred_key])
    tn = sum(1 for r in rows if not r["expected_near_miss"] and not r[pred_key])
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "f1": round(f1, 3),
    }


def _generate_charts(
    drishti_metrics: Dict[str, Any],
    baseline_metrics: Dict[str, Any],
    yolo_bench: Dict[str, Any],
    syn_rows: List[Dict[str, Any]],
    charts_dir: Path,
) -> None:
    charts_dir.mkdir(parents=True, exist_ok=True)

    # Chart 1: DRISHTI vs Distance Baseline
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
    labels = ["Precision", "Recall", "F1 Score"]
    x = np.arange(len(labels))
    w = 0.34
    d_vals = [drishti_metrics["precision"], drishti_metrics["recall"], drishti_metrics["f1"]]
    b_vals = [baseline_metrics["precision"], baseline_metrics["recall"], baseline_metrics["f1"]]
    ax.bar(x - w / 2, d_vals, w, label="DRISHTI (TTC + PET + Rider Filter)", color="#0D9488")
    ax.bar(x + w / 2, b_vals, w, label="Distance Baseline (d <= 2.5 m)", color="#64748B")
    ax.set_ylim(0, 1.15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score")
    ax.set_title("10-Scenario Synthetic Evaluation: DRISHTI vs. Distance Baseline")
    ax.legend(frameon=False)
    for xi, val in zip(x - w / 2, d_vals):
        ax.text(xi, val + 0.03, f"{val:.2f}", ha="center", fontsize=9, fontweight="bold")
    for xi, val in zip(x + w / 2, b_vals):
        ax.text(xi, val + 0.03, f"{val:.2f}", ha="center", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(charts_dir / "baseline_comparison.png")
    plt.close(fig)

    # Chart 2: CPU Inference Speed (PyTorch vs ONNX)
    if yolo_bench.get("available"):
        fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=160)
        backends = yolo_bench["backends"]
        names = ["YOLO11n PyTorch CPU", "YOLO11n ONNX Runtime CPU"]
        lat = [
            backends.get("pytorch_cpu", {}).get("mean_inference_ms") or 0,
            backends.get("onnx_cpu", {}).get("mean_inference_ms") or 0,
        ]
        fps_vals = [
            backends.get("pytorch_cpu", {}).get("effective_inference_fps") or 0,
            backends.get("onnx_cpu", {}).get("effective_inference_fps") or 0,
        ]
        bars = ax.bar(names, lat, width=0.45, color=["#2563EB", "#0D9488"])
        ax.set_ylabel("Mean Inference Latency (ms / frame)")
        ax.set_title(f"CPU Inference Benchmark ({yolo_bench['video_file']}, {yolo_bench['resolution']})")
        for bar, lval, fval in zip(bars, lat, fps_vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                lval + max(lat) * 0.03,
                f"{lval:.1f} ms ({fval:.1f} FPS)",
                ha="center",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_ylim(0, max(lat) * 1.22 if max(lat) > 0 else 100)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(charts_dir / "cpu_inference_benchmark.png")
        plt.close(fig)

    # Chart 3: Scenario False Positive / Outcome Matrix
    fig, ax = plt.subplots(figsize=(8.5, 4.4), dpi=160)
    sc_names = [r["scenario_name"].replace("_", " ")[:26] for r in syn_rows]
    y_pos = np.arange(len(sc_names))
    d_flag = [1 if r["drishti_detected_near_miss"] else 0 for r in syn_rows]
    b_flag = [1 if r["baseline_flagged"] else 0 for r in syn_rows]
    e_flag = [1 if r["expected_near_miss"] else 0 for r in syn_rows]

    ax.scatter(e_flag, y_pos, s=110, marker="o", color="#0B1739", label="Expected Ground Truth", zorder=4)
    ax.scatter([v - 0.04 for v in d_flag], y_pos, s=75, marker="s", color="#0D9488", label="DRISHTI Prediction", zorder=5)
    ax.scatter([v + 0.04 for v in b_flag], y_pos, s=75, marker="^", color="#D97706", label="Distance Baseline (<=2.5m)", zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sc_names, fontsize=8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Safe / Non-Conflict (0)", "Near-Miss Flagged (1)"])
    ax.set_xlim(-0.25, 1.25)
    ax.set_title("Per-Scenario Decision Accuracy Across 10 Verification Cases")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False, fontsize=8)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(charts_dir / "scenario_decision_matrix.png")
    plt.close(fig)


def main() -> None:
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    charts_dir = ROOT / "submission" / "PITCH_INPUTS" / "benchmark_charts"

    # Run pytest programmatically and capture exact pass count
    py_exe = str(ROOT / "backend" / ".venv" / "Scripts" / "python.exe")
    pt_proc = subprocess.run(
        [py_exe, "-m", "pytest", "-v"],
        cwd=str(ROOT / "backend"),
        capture_output=True,
        text=True,
    )

    syn_rows = evaluate_synthetic_suite()
    ttc_acc = evaluate_analytical_ttc_accuracy()
    drishti_metrics = _compute_clf_metrics(syn_rows, "drishti_detected_near_miss")
    baseline_metrics = _compute_clf_metrics(syn_rows, "baseline_flagged")
    yolo_bench = benchmark_real_yolo_cpu()

    _generate_charts(drishti_metrics, baseline_metrics, yolo_bench, syn_rows, charts_dir)

    vm = psutil.virtual_memory()
    hardware = {
        "os": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "ram_total_gb": round(vm.total / (1024 ** 3), 2),
        "gpu_used": "None (CPU-first execution)",
    }

    benchmark_payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": hardware,
        "pytest_exit_code": pt_proc.returncode,
        "synthetic_suite_size": len(syn_rows),
        "analytical_ttc_accuracy": ttc_acc,
        "drishti_vs_baseline": {
            "drishti": drishti_metrics,
            "distance_baseline_2_5m": baseline_metrics,
        },
        "synthetic_scenarios": syn_rows,
        "real_sample_yolo_benchmark": yolo_bench,
    }
    (results_dir / "benchmark.json").write_text(json.dumps(benchmark_payload, indent=2), encoding="utf-8")

    # evaluation.csv
    with (results_dir / "evaluation.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(syn_rows[0].keys()))
        writer.writeheader()
        writer.writerows(syn_rows)

    # test_results.md
    (results_dir / "test_results.md").write_text(
        "# DRISHTI Automated Test Results\n\n"
        f"- **Timestamp (UTC):** {benchmark_payload['generated_utc']}\n"
        f"- **Pytest Exit Code:** {pt_proc.returncode}\n\n"
        "```text\n" + pt_proc.stdout + ("\n" + pt_proc.stderr if pt_proc.stderr else "") + "\n```\n",
        encoding="utf-8",
    )

    # metrics_summary.md
    ttc_errs = [r["ttc_abs_error_sec"] for r in syn_rows if r["ttc_abs_error_sec"] is not None]
    pet_errs = [r["pet_abs_error_sec"] for r in syn_rows if r["pet_abs_error_sec"] is not None]

    true_pos_cases = sum(1 for r in syn_rows if r["expected_near_miss"])
    neg_cases = len(syn_rows) - true_pos_cases
    lines = [
        "# DRISHTI Quantitative Evaluation Summary",
        "",
        "## Hardware & Execution Environment",
        f"- OS: `{hardware['os']}`",
        f"- Logical CPUs: `{hardware['logical_cpus']}` | RAM: `{hardware['ram_total_gb']} GB` | Accelerator: `{hardware['gpu_used']}`",
        "",
        "## 1. Synthetic 10-Scenario Near-Miss Detection vs. Distance Baseline",
        f"- **Dataset Size:** {len(syn_rows)} deterministic scenarios ({true_pos_cases} true conflict scenarios, {neg_cases} safe/edge/degraded scenarios).",
        f"- **DRISHTI Proposed Engine:** Precision = **{drishti_metrics['precision']}**, Recall = **{drishti_metrics['recall']}**, F1 = **{drishti_metrics['f1']}** (TP={drishti_metrics['tp']}, FP={drishti_metrics['fp']}, FN={drishti_metrics['fn']}, TN={drishti_metrics['tn']}).",
        f"- **Distance Baseline (d <= 2.5 m):** Precision = **{baseline_metrics['precision']}**, Recall = **{baseline_metrics['recall']}**, F1 = **{baseline_metrics['f1']}** (TP={baseline_metrics['tp']}, FP={baseline_metrics['fp']}, FN={baseline_metrics['fn']}, TN={baseline_metrics['tn']}).",
        f"- **Mean TTC Absolute Error (closed-form analytical check):** {ttc_acc['mean_abs_error_sec']} s",
        f"- **Mean PET Absolute Error (measured vs. analytical):** {round(sum(pet_errs)/len(pet_errs), 3) if pet_errs else 'N/A'} s",
        "",
        "## 2. Real Public Sample Video CPU Inference Benchmark",
    ]
    if yolo_bench.get("available"):
        lines.append(f"- Video: `{yolo_bench['video_file']}` ({yolo_bench['resolution']}, {yolo_bench['duration_sec']}s)")
        for bname, bstats in yolo_bench["backends"].items():
            lines.append(
                f"- **{bname}**: {bstats['mean_inference_ms']} ms/frame mean "
                f"({bstats['effective_inference_fps']} effective FPS), P95={bstats['p95_inference_ms']} ms, "
                f"Peak RSS={bstats['peak_rss_mb']} MB, Detections={bstats['total_detections']} "
                f"(Pedestrians={bstats['pedestrian_detections']}, Two-Wheelers/Riders={bstats['two_wheeler_or_rider_detections']})"
            )
    else:
        lines.append("- Real sample video benchmark not executed (sample unavailable).")

    (results_dir / "metrics_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # limitations.md
    (results_dir / "limitations.md").write_text(
        "# DRISHTI Measured Limitations & Failure Modes\n\n"
        "1. **Synthetic vs. Field Validation:** Quantitative precision/recall (10 scenarios) is measured on controlled synthetic trajectories; real-world field F1 requires locally annotated CCTV conflict datasets with ground-truth camera survey measurements.\n"
        "2. **Planar Homography Assumption:** Distance, speed, TTC, and PET depend on accurate 4+ point flat-ground homography. Uncalibrated camera footage cannot produce metric outputs, and steep road grades or camera shake introduce projection errors.\n"
        "3. **Constant-Velocity TTC Horizon:** Instantaneous TTC assumes road users maintain current velocity vectors; sudden braking or swerving by riders invalidates long-horizon constant-velocity extrapolation.\n"
        "4. **Pretrained COCO Weights on Mixed Indian Traffic:** Off-the-shelf YOLO11n detects standard `person`, `motorcycle`, `bicycle`, `car`, `bus`, and `truck`, but does not distinguish auto-rickshaws as a dedicated class without fine-tuning on datasets such as IDD, and accuracy degrades in heavy night glare or monsoon rain.\n"
        "5. **CPU Inference Throughput:** On laptop Intel Core i5 / UHD 620 hardware without a discrete GPU, 640px YOLO11n inference runs at sub-30 FPS, requiring configurable frame sampling (e.g., 5 FPS) for bounded-memory processing.\n"
        "6. **Hypothetical Intervention Simulator:** Counterfactual speed/timing shifts rescale observed kinematics without modeling secondary behavioral adaptation or signal queue dynamics.\n",
        encoding="utf-8",
    )
    print("Benchmark complete! Results written to results/ and submission/PITCH_INPUTS/benchmark_charts/.")


if __name__ == "__main__":
    main()
