"""
Master Live Test Script
Runs all 4 custom AI models simultaneously on a video file.
"""

import cv2
import numpy as np
from pathlib import Path
import sys
import time

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from vehicle_detector import VehicleDetector
from helmet_detector import HelmetDetector
from traffic_light_detector import TrafficLightDetector
from lpr_detector import LPRDetector
from config import DATA_DIR, OUTPUT_DIR

def run_live_test(video_source=0):
    """
    Run the full AI pipeline on a video source
    """
    print("\n" + "="*60)
    print(" STARTING TRAFFIC VIOLATION SYSTEM (MASTER RUN)")
    print("="*60)

    # Initialize all detectors
    print("  Initializing AI Engines...")
    vd = VehicleDetector()
    hd = HelmetDetector()
    tld = TrafficLightDetector()
    lprd = LPRDetector()

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"❌ Could not open video source: {video_source}")
        return

    # Prepare output
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(OUTPUT_DIR / 'master_test_result.mp4'), fourcc, 20.0, (1280, 720))

    cv2.namedWindow("MASTER SYSTEM - Integrated AI", cv2.WINDOW_NORMAL)

    print("\n🎥 CLIP PROCESSING STARTED...")
    print("Press 'q' to stop.")

    frame_count = 0
    vehicles = []
    traffic_lights = []
    helmet_violations = []
    plates = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        frame_count += 1
        # Resize for consistent display
        frame = cv2.resize(frame, (1280, 720))
        start_time = time.time()

        # Only process every 3rd frame to avoid lag, but display every frame
        if frame_count % 3 == 0:
            # 1. Detect Vehicles
            vehicles = vd.detect(frame)

            # 2. Detect Traffic Lights
            traffic_lights = tld.detect_traffic_lights(frame)

            # 3. Detect Helmet Violations
            helmet_violations = hd.detect_no_helmet_violation(frame, vehicles)

            # 4. Detect License Plates (LPR)
            plates = lprd.detect_and_read(frame)

        # --- DRAWING RESULTS (using last known detections) ---
        # Draw base detections
        frame = vd.draw_detections(frame, vehicles)
        frame = tld.draw_traffic_lights(frame, traffic_lights)
        frame = hd.draw_violations(frame, helmet_violations)
        frame = lprd.draw_lpr(frame, plates)

        # Calculate FPS
        elapsed = time.time() - start_time
        fps = 1.0 / elapsed if elapsed > 0 else 0

        # UI Overlays
        cv2.rectangle(frame, (20, 20), (350, 160), (0, 0, 0), -1)
        cv2.putText(frame, f"FPS: {fps:.1f}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Vehicles: {len(vehicles)}", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Violations: {len(helmet_violations)}", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, "SYSTEM: ACTIVE", (30, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow("MASTER SYSTEM - Integrated AI", frame)
        out.write(frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("\n" + "="*60)
    print("✅ TEST COMPLETE. Video saved to outputs/master_test_result.mp4")
    print("="*60)

if __name__ == "__main__":
    # Use demo video from project root
    video_path = Path(__file__).parent / "test_video.mp4"

    if video_path.exists():
        source = str(video_path)
        print(f"✅ Using demo video: {video_path}")
    else:
        source = 0  # Fallback to webcam
        print("⚠️  Demo video not found, falling back to WEBCAM...")

    run_live_test(source)
