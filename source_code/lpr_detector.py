"""
License Plate Recognition Module
Detects license plates using custom AI and reads characters using EasyOCR
"""

import cv2
import numpy as np
from ultralytics import YOLO
import easyocr
from pathlib import Path
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent))
from config import LPR_MODEL, LPR_CONFIDENCE_THRESHOLD

class LPRDetector:
    """License Plate Recognition using custom YOLOv8 and EasyOCR"""

    def __init__(self, model_path=None):
        if model_path is None:
            model_path = LPR_MODEL

        # Load detector
        try:
            self.model = YOLO(str(model_path))
            print(f"✓ Loaded LPR AI: {model_path}")
        except Exception as e:
            print(f"✗ Could not load LPR AI, using generic: {e}")
            self.model = YOLO('yolov8n.pt')

        # Initialize OCR with progress message (it downloads models on first run)
        print("📥 Initializing OCR Engine (This may take 1 min on first run)...")
        import torch
        use_gpu = torch.cuda.is_available()
        self.reader = easyocr.Reader(['en'], gpu=use_gpu)
        print(f"✓ OCR Engine Ready (Using {'GPU' if use_gpu else 'CPU'})")
        self.confidence_threshold = LPR_CONFIDENCE_THRESHOLD

    def detect_and_read(self, frame):
        """
        Detect license plates and read their text.
        Throttled to only OCR the top 2 largest plates for performance.
        """
        results = self.model(frame, conf=self.confidence_threshold)

        detections = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0])
                area = (x2 - x1) * (y2 - y1)
                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'conf': conf,
                    'area': area
                })

        # Priority OCR: Sort by area (largest first) and take top 2
        detections = sorted(detections, key=lambda x: x['area'], reverse=True)[:2]

        lp_results = []
        for det in detections:
            x1, y1, x2, y2 = det['bbox']

            # Crop the plate
            plate_crop = frame[y1:y2, x1:x2]
            if plate_crop.size == 0: continue

            # Read text using OCR
            text = self._read_text(plate_crop)

            lp_results.append({
                'bbox': [x1, y1, x2, y2],
                'text': text,
                'confidence': det['conf']
            })

        return lp_results

    def _read_text(self, plate_img):
        """Preprocess and read text from plate image"""
        # Convert to grayscale
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)

        # EasyOCR read
        results = self.reader.readtext(gray)

        # Join detected text fragments
        full_text = "".join([res[1] for res in results])
        return full_text.upper().replace(" ", "")

    def draw_lpr(self, frame, lp_results):
        """Draw license plate results on frame"""
        annotated_frame = frame.copy()
        for lp in lp_results:
            x1, y1, x2, y2 = lp['bbox']
            text = lp['text']

            # Draw box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 255, 0), 2)

            # Draw text背景
            cv2.rectangle(annotated_frame, (x1, y1 - 25), (x2, y1), (255, 255, 0), -1)
            cv2.putText(annotated_frame, text, (x1 + 5, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        return annotated_frame

if __name__ == "__main__":
    print("LPR Detector initialized")
    detector = LPRDetector()
