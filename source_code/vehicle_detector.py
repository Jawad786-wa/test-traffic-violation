"""
Vehicle Detection Module using YOLOv8
Detects vehicles, motorcycles, and other objects in traffic scenes
"""

import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))
from config import VEHICLE_MODEL, CONFIDENCE_THRESHOLD, IOU_THRESHOLD


class VehicleDetector:
    """Vehicle detection using YOLOv8"""

    def __init__(self, model_path=None):
        """
        Initialize the vehicle detector

        Args:
            model_path: Path to custom trained model, or None to use pretrained
        """
        if model_path is None:
            model_path = VEHICLE_MODEL

        # Load high-accuracy custom model
        try:
            self.model = YOLO(str(model_path))
            print(f"✓ Loaded Master Vehicle AI: {model_path}")
        except Exception as e:
            print(f"✗ FAILED TO LOAD VEHICLE AI! Please ensure best.pt is at: {model_path}")
            print(f"  Error: {e}")
            self.model = YOLO('yolov8n.pt')

        # Custom Model classes (detect from model)
        self.vehicle_classes = {}
        # Comprehensive list of labels to treat as "vehicles" for the system
        target_names = [
            'vehicle', 'car', 'motorcycle', 'bus', 'truck',
            'motorbike', 'auto-rickshaw', 'cycle', 'bicycle',
            'van', 'pickup', 'tractor'
        ]

        for idx, name in self.model.names.items():
            if name.lower() in target_names:
                self.vehicle_classes[idx] = name

        # If no target classes found (unlikely), default to class 0
        if not self.vehicle_classes:
            self.vehicle_classes = {idx: name for idx, name in self.model.names.items() if idx < 10}

        print(f"  System monitoring classes: {self.vehicle_classes}")

        self.confidence_threshold = 0.25 # Overriding for better detection
        self.iou_threshold = IOU_THRESHOLD

    def detect(self, frame):
        """
        Detect vehicles in a frame

        Args:
            frame: Input image/frame (numpy array)

        Returns:
            detections: List of detection dictionaries with bbox, class, confidence
        """
        # Run inference
        results = self.model(frame, conf=self.confidence_threshold, iou=self.iou_threshold)

        detections = []

        for result in results:
            boxes = result.boxes

            for box in boxes:
                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                # Get class and confidence
                cls_id = int(box.cls[0])
                confidence = float(box.conf[0])

                # Filter for vehicles only
                if cls_id in self.vehicle_classes:
                    detection = {
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'class_id': cls_id,
                        'class_name': self.vehicle_classes[cls_id],
                        'confidence': confidence
                    }
                    detections.append(detection)

        return detections

    def draw_detections(self, frame, detections):
        """
        Draw bounding boxes on frame

        Args:
            frame: Input frame
            detections: List of detections

        Returns:
            annotated_frame: Frame with drawn boxes
        """
        annotated_frame = frame.copy()

        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            class_name = det['class_name']
            confidence = det['confidence']

            # Draw bounding box
            color = (0, 255, 0)  # Green
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)

            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            cv2.putText(annotated_frame, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        return annotated_frame


def test_detector():
    """Test the vehicle detector"""
    print("Testing Vehicle Detector...")

    detector = VehicleDetector()

    # Create a test image (you can replace with actual image)
    test_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    detections = detector.detect(test_frame)
    print(f"Detected {len(detections)} vehicles")

    return detector


if __name__ == "__main__":
    test_detector()
