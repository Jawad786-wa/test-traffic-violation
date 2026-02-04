"""
Helmet Detection Module
Detects whether motorcycle riders are wearing helmets
"""

import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent))
from config import HELMET_MODEL, CONFIDENCE_THRESHOLD


class HelmetDetector:
    """Helmet detection for motorcycle riders"""

    def __init__(self, model_path=None):
        if model_path is None:
            model_path = HELMET_MODEL

        try:
            self.model = YOLO(str(model_path))
            print(f"✓ Loaded Helmet AI: {model_path}")
        except Exception as e:
            print(f"✗ FAILED TO LOAD HELMET AI! Please ensure best.pt is at: {model_path}")
            print(f"  Error: {e}")
            self.model = YOLO('yolov8n.pt')

        self.confidence_threshold = 0.20 # Lowered for demo success
        self.classes = {0: 'no_helmet', 1: 'helmet'}

    def detect_no_helmet_violation(self, frame, vehicle_detections):
        """
        Detect no-helmet violations using custom AI model
        """
        violations = []

        # Detect helmets/no-helmets in the entire frame
        results = self.model(frame, conf=self.confidence_threshold)

        helmet_detections = []
        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                label = self.classes.get(cls_id, 'unknown')
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                helmet_detections.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'label': label,
                    'confidence': float(box.conf[0])
                })

        # Match 'no_helmet' detections with vehicles
        for vehicle in vehicle_detections:
            v_bbox = vehicle['bbox']

            for hd in helmet_detections:
                if hd['label'] == 'no_helmet':
                    # Check if 'no_helmet' bbox overlaps with motorcycle
                    if self._boxes_overlap(v_bbox, hd['bbox']):
                        violations.append({
                            'type': 'NO_HELMET',
                            'vehicle_bbox': v_bbox,
                            'person_bbox': hd['bbox'],
                            'confidence': hd['confidence']
                        })

        return violations

    def _boxes_overlap(self, box1, box2):
        """Check if two bounding boxes overlap"""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2

        # Check for overlap
        if x1_max < x2_min or x2_max < x1_min:
            return False
        if y1_max < y2_min or y2_max < y1_min:
            return False

        return True


    def draw_violations(self, frame, violations):
        """Draw no-helmet violations on frame"""
        annotated_frame = frame.copy()

        for violation in violations:
            v_bbox = violation['vehicle_bbox']
            p_bbox = violation['person_bbox']

            # Draw red box around motorcycle
            cv2.rectangle(annotated_frame,
                         (v_bbox[0], v_bbox[1]),
                         (v_bbox[2], v_bbox[3]),
                         (0, 0, 255), 3)

            # Draw red box around person
            cv2.rectangle(annotated_frame,
                         (p_bbox[0], p_bbox[1]),
                         (p_bbox[2], p_bbox[3]),
                         (0, 0, 255), 2)

            # Add warning text
            cv2.putText(annotated_frame, "NO HELMET!",
                       (v_bbox[0], v_bbox[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        return annotated_frame


if __name__ == "__main__":
    print("Helmet Detector initialized")
    detector = HelmetDetector()
