"""
Run the attention engine on your webcam.
  python demo.py
Keys:  c = calibrate (10 sec)   p = pause / resume   q = quit
Writes:  output/features_<time>.csv   (every frame, for Avanish's dataset)
         output/payload_<time>.jsonl  (1 record/second, what the backend gets)
"""
import argparse
import csv
import json
import os
import time

import cv2

from engine import (AttentionEngine, Calibration, Calibrator, SecondAggregator,
                    FEATURE_KEYS, R_EYE, L_EYE, R_IRIS, L_IRIS, send_record)


def put(img, text, y, color=(0, 255, 0)):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--out", default="output")
    ap.add_argument("--calib", default="calibration.json")
    ap.add_argument("--student", default="", help="student name; sends records to the dashboard server")
    ap.add_argument("--post", default="http://localhost:8000/api/telemetry")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cal = Calibration.load(args.calib) if os.path.exists(args.calib) else None
    engine = AttentionEngine(calibration=cal)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Cannot open camera. Try --camera 1")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    csv_f = open(os.path.join(args.out, f"features_{stamp}.csv"), "w", newline="")
    writer = csv.DictWriter(csv_f, fieldnames=FEATURE_KEYS)
    writer.writeheader()
    jl = open(os.path.join(args.out, f"payload_{stamp}.jsonl"), "w")
    agg = SecondAggregator()
    calibrator, msg = None, ""
    paused = False

    while True:
        if paused:
            k = cv2.waitKey(30) & 0xFF
            if k == ord("p"):
                paused = False
            elif k == ord("q"):
                break
            continue
        ok, frame = cap.read()
        if not ok:
            break
        ts = time.time()
        f = engine.process(frame, ts)
        writer.writerow({k: f[k] for k in FEATURE_KEYS})
        p = agg.add(f)
        if p:
            jl.write(json.dumps(p) + "\n")
            if args.student:
                send_record(args.post, p, args.student)

        banner = ""
        if calibrator is not None:
            _, text, done = calibrator.status(ts)
            if done:
                try:
                    engine.calibration = calibrator.finish()
                    engine.calibration.save(args.calib)
                    msg = "Calibration saved"
                except ValueError as e:
                    msg = str(e)
                calibrator = None
            else:
                calibrator.add(f, ts)
                banner = text

        # overlay
        if engine.last_pts is not None:
            for i in R_EYE + L_EYE + [R_IRIS, L_IRIS]:
                x, y = engine.last_pts[i]
                cv2.circle(frame, (int(x), int(y)), 1, (0, 255, 255), -1)
        frame = cv2.flip(frame, 1)      # mirror view, like a selfie: your left is on the left
        word = lambda v: (v or "-").upper()
        if f["face_found"]:
            put(frame, "ON SCREEN" if f["on_screen"] else "OFF SCREEN", 25,
                (0, 255, 0) if f["on_screen"] else (0, 0, 255))
            put(frame, f"Head: {word(f['head_dir'])}", 55)
            put(frame, f"Eyes: {word(f['eye_dir'])}", 85)
            put(frame, f"Blinks per minute: {f['blink_rate']:.0f}", 115)
            put(frame, f"Eye openness: {f['ear']:.2f}", 145)
            put(frame, f"Eyes closed (last minute): {f['perclos'] * 100:.0f}%", 175)
            if f["eyes_closed"] and f["closed_s"] > 0.5:
                put(frame, f"EYES CLOSED {f['closed_s']:.1f}s", 205, (0, 0, 255))
            if f["face_count"] > 1:
                put(frame, f"{f['face_count']} faces - following the biggest", 235, (0, 165, 255))
        else:
            put(frame, "No face", 25, (0, 0, 255))
        put(frame, "calibrated" if engine.calibration.calibrated else "NOT calibrated - press c",
            frame.shape[0] - 40, (255, 255, 0))
        if banner:
            put(frame, banner, frame.shape[0] - 10, (0, 200, 255))
        elif msg:
            put(frame, msg, frame.shape[0] - 10, (0, 200, 255))

        cv2.imshow("Attention engine", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("p"):
            paused = True
            calibrator = None
            put(frame, "PAUSED - press p to resume", 150, (0, 0, 255))
            cv2.imshow("Attention engine", frame)
        if k == ord("c") and calibrator is None and not paused:
            calibrator = Calibrator()
            calibrator.start(time.time())
            msg = ""

    cap.release()
    csv_f.close()
    jl.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
