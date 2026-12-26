# DRISHTI Automated Test Results

- **Timestamp (UTC):** 2026-12-26T18:34:16.107604+00:00
- **Pytest Exit Code:** 0

```text
============================= test session starts =============================
platform win32 -- Python 3.11.16, pytest-9.2.0, pluggy-1.7.0 -- D:\Desktop\IIT\DRISHTI\backend\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: D:\Desktop\IIT\DRISHTI\backend
configfile: pytest.ini
testpaths: tests
plugins: anyio-4.16.0
collecting ... collected 10 items

tests/test_api_and_pipeline.py::test_health_and_diagnostics PASSED       [ 10%]
tests/test_api_and_pipeline.py::test_calibration_api_validation_and_crud PASSED [ 20%]
tests/test_api_and_pipeline.py::test_upload_invalid_and_end_to_end_synthetic_and_reports PASSED [ 30%]
tests/test_drishti_core.py::test_homography_valid_and_degenerate_rejection PASSED [ 40%]
tests/test_drishti_core.py::test_rider_association_and_uncertainty PASSED [ 50%]
tests/test_drishti_core.py::test_bytetrack_occlusion_recovery PASSED     [ 60%]
tests/test_drishti_core.py::test_ttc_edge_cases PASSED                   [ 70%]
tests/test_drishti_core.py::test_pet_simultaneous_and_variable_timestamps PASSED [ 80%]
tests/test_drishti_core.py::test_risk_classification_and_deduplication PASSED [ 90%]
tests/test_drishti_core.py::test_video_validation_errors PASSED          [100%]

============================= 10 passed in 15.69s =============================

```
