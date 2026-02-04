"""
Speed Estimation Module
Estimates vehicle speed using optical flow and tracking
"""

import cv2
import numpy as np
from collections import defaultdict
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent.parent))
from config.config import SPEED_LIMIT_KMH, FRAME_RATE, PIXEL_TO_METER_RATIO


class SpeedEstimator:
    """Estimate vehicle speed using tracking"""
    
    def __init__(self, speed_limit=SPEED_LIMIT_KMH, fps=FRAME_RATE):
        """
        Initialize speed estimator
        
        Args:
            speed_limit: Speed limit in km/h
            fps: Frame rate of video
        """
        self.speed_limit = speed_limit
        self.fps = fps
        self.pixel_to_meter = PIXEL_TO_METER_RATIO
        
        # Track vehicle positions
        self.vehicle_tracks = defaultdict(list)
        self.vehicle_speeds = {}
        self.next_vehicle_id = 0
    
    def estimate_speed(self, vehicle_detections, frame_number):
        """
        Estimate speed of detected vehicles
        
        Args:
            vehicle_detections: List of vehicle detections
            frame_number: Current frame number
            
        Returns:
            speed_violations: List of speeding violations
        """
        speed_violations = []
        
        # Match detections to existing tracks
        for detection in vehicle_detections:
            bbox = detection['bbox']
            center = self._get_bbox_center(bbox)
            
            # Find matching track or create new one
            vehicle_id = self._match_or_create_track(center, bbox)
            
            # Add position to track
            self.vehicle_tracks[vehicle_id].append({
                'frame': frame_number,
                'center': center,
                'bbox': bbox
            })
            
            # Calculate speed if enough history
            if len(self.vehicle_tracks[vehicle_id]) >= 10:
                speed = self._calculate_speed(vehicle_id)
                self.vehicle_speeds[vehicle_id] = speed
                
                # Check for speeding violation
                if speed > self.speed_limit:
                    speed_violations.append({
                        'type': 'OVER_SPEED',
                        'vehicle_id': vehicle_id,
                        'vehicle_bbox': bbox,
                        'speed': speed,
                        'speed_limit': self.speed_limit,
                        'confidence': detection['confidence']
                    })
        
        # Clean old tracks
        self._cleanup_old_tracks(frame_number)
        
        return speed_violations
    
    def _get_bbox_center(self, bbox):
        """Get center point of bounding box"""
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        return (center_x, center_y)
    
    def _match_or_create_track(self, center, bbox):
        """Match detection to existing track or create new one"""
        min_distance = float('inf')
        matched_id = None
        
        # Try to match with existing tracks
        for vehicle_id, track in self.vehicle_tracks.items():
            if len(track) > 0:
                last_center = track[-1]['center']
                distance = np.sqrt((center[0] - last_center[0])**2 + 
                                 (center[1] - last_center[1])**2)
                
                # If close enough, consider it the same vehicle
                if distance < 100 and distance < min_distance:
                    min_distance = distance
                    matched_id = vehicle_id
        
        # Create new track if no match found
        if matched_id is None:
            matched_id = self.next_vehicle_id
            self.next_vehicle_id += 1
        
        return matched_id
    
    def _calculate_speed(self, vehicle_id):
        """
        Calculate vehicle speed in km/h
        
        Args:
            vehicle_id: ID of tracked vehicle
            
        Returns:
            speed: Speed in km/h
        """
        track = self.vehicle_tracks[vehicle_id]
        
        if len(track) < 2:
            return 0
        
        # Use last 10 positions for more stable estimate
        recent_track = track[-10:]
        
        # Calculate total distance traveled
        total_distance_pixels = 0
        for i in range(1, len(recent_track)):
            prev_center = recent_track[i-1]['center']
            curr_center = recent_track[i]['center']
            
            distance = np.sqrt((curr_center[0] - prev_center[0])**2 + 
                             (curr_center[1] - prev_center[1])**2)
            total_distance_pixels += distance
        
        # Convert to meters
        total_distance_meters = total_distance_pixels * self.pixel_to_meter
        
        # Calculate time elapsed
        frames_elapsed = len(recent_track) - 1
        time_seconds = frames_elapsed / self.fps
        
        if time_seconds == 0:
            return 0
        
        # Calculate speed in m/s then convert to km/h
        speed_ms = total_distance_meters / time_seconds
        speed_kmh = speed_ms * 3.6
        
        return speed_kmh
    
    def _cleanup_old_tracks(self, current_frame, max_age=30):
        """Remove tracks that haven't been updated recently"""
        tracks_to_remove = []
        
        for vehicle_id, track in self.vehicle_tracks.items():
            if len(track) > 0:
                last_frame = track[-1]['frame']
                if current_frame - last_frame > max_age:
                    tracks_to_remove.append(vehicle_id)
        
        for vehicle_id in tracks_to_remove:
            del self.vehicle_tracks[vehicle_id]
            if vehicle_id in self.vehicle_speeds:
                del self.vehicle_speeds[vehicle_id]
    
    def draw_speed_violations(self, frame, violations):
        """Draw speed violations on frame"""
        annotated_frame = frame.copy()
        
        for violation in violations:
            bbox = violation['vehicle_bbox']
            speed = violation['speed']
            limit = violation['speed_limit']
            
            # Draw red box
            cv2.rectangle(annotated_frame, 
                         (bbox[0], bbox[1]), 
                         (bbox[2], bbox[3]), 
                         (0, 0, 255), 3)
            
            # Draw speed info
            text = f"SPEEDING: {speed:.1f} km/h (Limit: {limit})"
            cv2.putText(annotated_frame, text, 
                       (bbox[0], bbox[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        return annotated_frame


if __name__ == "__main__":
    print("Speed Estimator initialized")
    estimator = SpeedEstimator()
