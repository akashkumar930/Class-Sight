# Attention Engine (CV) - Semester I
Owner: Amrit Raj

Reads the webcam, finds the face, and outputs a few numbers per frame.
Video never leaves the device. Only numbers are saved or sent.

## Setup
Use Python 3.10 to 3.12 (MediaPipe does not support newer versions yet).

    pip install -r requirements.txt
    python test_engine.py     # checks the maths, no camera needed
    python demo.py            # live webcam demo

In the demo press `c` to calibrate (10 sec, follow the on-screen text), `p` to pause or resume, `q` to quit.
If the camera does not open, try `python demo.py --camera 1`.

## Files
- engine.py       all the logic (landmarks, EAR, blink, PERCLOS, head pose, gaze, calibration)
- demo.py         webcam demo, writes the CSV and 1-per-second JSONL
- test_engine.py  tests using fake landmarks
- calibration.json  created after you calibrate, loaded automatically next time

## How each part works
- Landmarks: MediaPipe Face Mesh, refine_landmarks=True (adds iris points).
- EAR: eye height / eye width from 6 points per eye, both eyes averaged.
- Blink: eyes closed for 0.04 to 0.5 sec. Longer than that is a long closure, not a blink.
- PERCLOS: share of the last 60 sec (time weighted) with eyes closed.
  Eye is "closed" when EAR < 0.6 x your open-eye EAR (closed_ratio, tune it).
  The strict P80 definition would be 0.2, so say in the report which one you used.
- Head pose: 6 landmarks + OpenCV solvePnP gives yaw, pitch, roll in degrees.
- Gaze: iris position between the eye corners. gaze_x 0 to 1 (0.5 = centre), gaze_y same.
  Rough on/off-screen signal only, not exact pixels.
- Calibration: look at centre, left, right, top, bottom. Saves your open-eye EAR,
  neutral head pose and the gaze and head ranges. on_screen uses these ranges plus a small margin.

## Direction words
The demo shows plain words instead of angles: Head = LEFT / RIGHT / UP / DOWN / CENTER,
Eyes = LEFT / RIGHT / UP / DOWN / CENTER / CLOSED. Left and right are the person's own left and right.
The demo window is mirrored like a selfie. The numbers (yaw, pitch, gaze) are still saved in the CSV for the model.
If left/right or up/down ever come out reversed, flip YAW_RIGHT_SIGN or PITCH_UP_SIGN at the top of engine.py.

## Two faces
The engine looks for up to 2 faces and follows the biggest (closest) one. face_count in the CSV shows when a second person was in the frame.

## Output (give this to Avanish and Akash)
Per frame (CSV): ts, face_found, face_count, ear, eyes_closed, closed_s, blink, blink_rate, perclos,
head_dir, eye_dir, yaw, pitch, roll, gaze_x, gaze_y, on_screen, calibrated

Per second (JSONL, this goes to the backend):
ts, face_found_frac, max_faces, head_dir, eye_dir, ear_mean, ear_min, perclos, blinks, blink_rate, closed_s,
yaw, pitch, gaze_x, gaze_y, on_screen_frac, calibrated

Missing values are null when no face is found.

## Known limits (good to write in the report)
- Spectacles, low light and cheap webcams reduce accuracy. That is Sem II robustness work.
- gaze_y is noisier than gaze_x because eyelids move the eye shape.
- Yaw sign (left or right) depends on camera convention. Only the size matters for on_screen.
- Thresholds are per person, so always calibrate first.

## Before you show mam
1. Run test_engine.py (should print "ok" 6 times).
2. Run demo.py, calibrate, then show: blink, close eyes 2 sec, turn head, look away.
3. Show the CSV and JSONL in the output folder.
