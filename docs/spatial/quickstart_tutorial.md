# SpaceTeknopoliVision — Operator & Developer Quickstart Guide (Phase 23)

Welcome to **SpaceTeknopoliVision Spatial Intelligence**. This tutorial guides you from initial setup and sensor calibration check through real-time 3D mapping, entity management, spatial question answering, and field diagnostic bundle generation.

---

## 1. Installation & Environment Verification
Ensure you have a C++20 compiler and Python 3.10+ installed.

```bash
# Clone the repository
git clone https://github.com/SpaceTeknopoliVision/SpaceTeknopoliVision.git
cd SpaceTeknopoliVision

# Verify C++20 build and unit tests
make test

# Verify all spatial Python components
pytest tests/python/test_spatial*.py
```

---

## 2. Onboarding & Sensor Calibration Check
Before running spatial SLAM, check your target hardware profile and sensor calibration:

```bash
# Run automated onboarding checklist
stv session operator onboard --profile robotics_rgbd

# Inspect camera calibration parameters
stv session operator check-calib --width 640 --height 480 --fx 525.0 --fy 525.0 --cx 320.0 --cy 240.0 --min-depth 0.2 --max-depth 8.0
```

If calibration is nominal, you will receive:
```text
========================================
  Camera Calibration Sanity Check
========================================
Status       : VALID
HFOV / VFOV  : 62.7 / 49.1 deg
Action/Fix   : Calibration nominal. Ready for spatial odometry.
```

---

## 3. Running a Live Spatial Session
Run spatial SLAM and entity tracking on a synthetic stream or recorded dataset:

```bash
# Record 100 frames of synthetic RGB-D spatial session
stv session record --session-id quickstart_demo --frames 100 --source synthetic --fps 30

# Inspect recorded session integrity and frame count
stv session inspect --session-dir artifacts/sessions/quickstart_demo
```

---

## 4. Launching the Operator Console UI
Launch the embedded local web console to inspect the 3D world and manage entities:

```bash
# Start operator dashboard on port 8080
stv session operator ui --port 8080 --profile robotics_rgbd
```
Open [http://127.0.0.1:8080/](http://127.0.0.1:8080/) in your browser to view:
- System & camera status
- 3D spatial entity inspector
- Interactive rename, merge, and split controls
- Event timeline and evidence scrubber

---

## 5. Human-in-the-Loop Entity Disambiguation
Operators can easily correct entity misclassifications from the CLI or Web UI:

```bash
# 1. Search existing entities
stv session operator entity search --query "mug"

# 2. Rename entity to a user-friendly alias
stv session operator entity rename --id "entity_001" --new-name "Blue Coffee Mug"

# 3. Merge duplicate entities detected in different angles
stv session operator entity merge --source "entity_002" --target "entity_001" --notes "Operator confirmed identical mug"

# 4. View immutable audit trail
stv session operator entity history --id "entity_001"
```

---

## 6. Spatial Vision-RAG & Evidence Playback
Ask grounded questions about your environment:

```bash
# Query the location and last known state of an object
stv session rag query --query "Where did I leave my keys?" --json
```

Inspect the temporal event history and retrieve synchronized camera evidence:
```bash
stv session operator timeline --limit 10
```

---

## 7. Generating an Airgapped Diagnostic Bundle
When troubleshooting field issues, generate a PII-sanitized diagnostic bundle:

```bash
stv session operator diag-bundle --output quickstart_diag.zip --session-dir artifacts/sessions/quickstart_demo
```
This produces `quickstart_diag.zip` containing hardware specs, calibration reports, recent telemetry frames, and PII-redacted logs (IPs, emails, tokens masked).
