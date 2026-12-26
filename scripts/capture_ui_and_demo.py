"""Fast live UI verification and screenshot capture for all 8 DRISHTI pages."""
from __future__ import annotations

import os
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _wait_http(url: str, timeout_sec: float = 45.0) -> None:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status < 500:
                    return
        except Exception:
            time.sleep(0.4)
    raise TimeoutError(f"Service did not become ready at {url}")


def main() -> None:
    py_exe = str(ROOT / "backend" / ".venv" / "Scripts" / "python.exe")
    backend_proc = subprocess.Popen(
        [py_exe, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(ROOT / "backend"),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    frontend_proc = subprocess.Popen(
        ["cmd", "/c", "npm run dev -- --host 127.0.0.1 --port 5173"],
        cwd=str(ROOT / "frontend"),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        _wait_http("http://127.0.0.1:8000/api/health", timeout_sec=45)
        _wait_http("http://127.0.0.1:5173", timeout_sec=45)

        from playwright.sync_api import sync_playwright

        screenshots_dir = ROOT / "screenshots"
        pitch_dir = ROOT / "submission" / "PITCH_INPUTS"
        screenshots_dir.mkdir(parents=True, exist_ok=True)
        pitch_dir.mkdir(parents=True, exist_ok=True)

        errors: list[str] = []
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)

            # Render architecture.svg -> architecture.png
            svg_page = browser.new_page(viewport={"width": 1160, "height": 660})
            svg_page.goto((pitch_dir / "architecture.svg").resolve().as_uri())
            svg_page.locator("svg").screenshot(path=str(pitch_dir / "architecture.png"))
            svg_page.close()

            ctx = browser.new_context(viewport={"width": 1440, "height": 900})
            page = ctx.new_page()
            page.on("pageerror", lambda err: errors.append(f"PAGEERROR: {err}"))
            page.on("console", lambda msg: errors.append(f"CONSOLE {msg.type}: {msg.text}") if msg.type == "error" else None)

            nav = page.get_by_role("navigation")
            page.goto("http://127.0.0.1:5173", wait_until="networkidle")
            page.wait_for_timeout(1200)
            page.screenshot(path=str(pitch_dir / "dashboard_screenshot.png"))
            page.screenshot(path=str(screenshots_dir / "01_dashboard.png"))

            # Video Analysis
            nav.get_by_role("button", name="Video Analysis").click()
            page.wait_for_timeout(1200)
            danger_btn = page.locator("button", has_text="Dangerous Motorcycle-Pedestrian")
            if danger_btn.count() > 0:
                danger_btn.first.click()
                page.wait_for_timeout(1000)
            page.screenshot(path=str(pitch_dir / "video_analysis_screenshot.png"))
            page.screenshot(path=str(screenshots_dir / "02_video_analysis.png"))

            # Calibration Studio
            nav.get_by_role("button", name="Calibration Studio").click()
            page.wait_for_timeout(1000)
            cal_select = page.locator("select").first
            for opt in cal_select.locator("option").all():
                if "1280x720" in opt.inner_text():
                    val = opt.get_attribute("value")
                    if val:
                        cal_select.select_option(val)
                        break
            saved_prof = page.locator("button", has_text="Synthetic Intersection Canonical Calibration")
            if saved_prof.count() > 0:
                saved_prof.first.click()
                page.wait_for_timeout(1200)
            page.screenshot(path=str(screenshots_dir / "03_calibration_studio.png"))

            # Near-Miss Explorer — open first Critical conflict
            nav.get_by_role("button", name="Near-Miss Explorer").click()
            page.wait_for_timeout(1200)
            crit_card = page.locator("main button", has_text="Critical")
            if crit_card.count() > 0:
                crit_card.first.click()
                page.wait_for_timeout(1200)
            page.screenshot(path=str(pitch_dir / "near_miss_screenshot.png"))
            page.screenshot(path=str(screenshots_dir / "04_near_miss_explorer.png"))

            # Risk Heatmap
            nav.get_by_role("button", name="Risk Heatmap").click()
            page.wait_for_timeout(1500)
            hm_select = page.locator("select").first
            opts = hm_select.locator("option").all()
            print("Heatmap options count:", len(opts))
            for opt in opts:
                txt = opt.inner_text()
                if "0 events" not in txt and "Select completed" not in txt:
                    val = opt.get_attribute("value")
                    if val:
                        hm_select.select_option(val)
                        break
            page.wait_for_timeout(1500)
            page.screenshot(path=str(pitch_dir / "heatmap_screenshot.png"))
            page.screenshot(path=str(screenshots_dir / "05_risk_heatmap.png"))

            # Intervention Simulator
            nav.get_by_role("button", name="Intervention Simulator").click()
            page.wait_for_timeout(1500)
            sim_select = page.locator("select").first
            for opt in sim_select.locator("option").all():
                txt = opt.inner_text()
                if "dangerous" in txt.lower() or "multi-actor" in txt.lower():
                    val = opt.get_attribute("value")
                    if val:
                        sim_select.select_option(val)
                        break
            page.get_by_role("button", name="Run Hypothetical Simulation").click()
            page.wait_for_timeout(1800)
            page.screenshot(path=str(pitch_dir / "simulator_screenshot.png"))
            page.screenshot(path=str(screenshots_dir / "06_intervention_simulator.png"))

            # Analytics & Reports
            nav.get_by_role("button", name="Analytics & Reports").click()
            page.wait_for_timeout(1500)
            page.screenshot(path=str(screenshots_dir / "07_analytics_reports.png"))

            # Data & Settings
            nav.get_by_role("button", name="Data & Settings").click()
            page.wait_for_timeout(1500)
            page.screenshot(path=str(screenshots_dir / "08_settings_diagnostics.png"))

            ctx.close()
            browser.close()
            print("Browser console/page errors:", errors if errors else "NONE")
    finally:
        for proc in (frontend_proc, backend_proc):
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                proc.terminate()
                proc.wait(timeout=10)


if __name__ == "__main__":
    main()
