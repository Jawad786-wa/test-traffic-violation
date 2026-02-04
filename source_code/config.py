"""
Configuration settings for Traffic Violation Detection System
"""

import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
DATABASE_DIR = BASE_DIR / "database"

# Model settings
# Custom Trained Models (Best weights from Kaggle)
# Fallback to pretrained yolov8n for vehicle detection backbone (proven 100x more reliable in diagnostics)
VEHICLE_MODEL = "yolov8n.pt" 
HELMET_MODEL = MODEL_DIR / "helmet_detector" / "weights" / "best.pt"
TRAFFIC_LIGHT_MODEL = MODEL_DIR / "traffic_light_detector" / "weights" / "best.pt"
LPR_MODEL = MODEL_DIR / "lpr_detector" / "weights" / "best.pt"

YOLO_MODEL = VEHICLE_MODEL 
CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45

# Detection settings
DETECT_VEHICLES = True
DETECT_HELMETS = True
DETECT_TRAFFIC_LIGHTS = True
DETECT_LANES = True

# Violation types
VIOLATIONS = {
    "NO_HELMET": "No Helmet Violation",
    "RED_LIGHT": "Red Light Violation",
    "OVER_SPEED": "Over Speeding",
    "LANE_VIOLATION": "Lane Violation",
    "ILLEGAL_UTURN": "Illegal U-Turn"
}

# Speed detection settings
SPEED_LIMIT_KMH = 60  # Default speed limit
FRAME_RATE = 30  # Frames per second
PIXEL_TO_METER_RATIO = 0.05  # Calibration factor

# License Plate Recognition
LPR_ENABLED = True
OCR_ENGINE = "easyocr"  # Options: easyocr, tesseract
LPR_CONFIDENCE_THRESHOLD = 0.6

# Database settings
DATABASE_NAME = "violations.db"
DATABASE_PATH = DATABASE_DIR / DATABASE_NAME

# Video processing
VIDEO_EXTENSIONS = ['.mp4', '.avi', '.mov', '.mkv']
FRAME_SKIP = 2  # Process every Nth frame for performance
MAX_FRAME_WIDTH = 1280
MAX_FRAME_HEIGHT = 720

# Output settings
SAVE_EVIDENCE = True
EVIDENCE_FORMAT = "jpg"
SAVE_ANNOTATED_VIDEO = True

# GUI settings
STREAMLIT_PORT = 8501
DASHBOARD_TITLE = "Traffic Violation Detection System"

# Logging
LOG_LEVEL = "INFO"
LOG_FILE = BASE_DIR / "logs" / "system.log"

# Alert settings
ALERT_ENABLED = False
ALERT_EMAIL = ""  # Email for alerts (optional)
