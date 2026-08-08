"""
===========================================
Smart Navigation AI - Smooth Live Camera
===========================================

Uses multi-threading so the camera stream stays smooth
while the AI processes in the background.

Usage:
    python main.py --esp32           # Connect to ESP32-CAM
    python main.py --test            # Use local webcam

Author: Smart Nav AI Team
Version: 1.2.0 (Threaded Performance)
"""

import sys
import time
import argparse
import cv2
import numpy as np
import requests
import threading
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent))

from config.settings import get_config, reset_config
from src.utils.logger import setup_logger, get_logger
from src.detection import create_detector, DetectionResult, DangerLevel
from src.tts import create_tts_engine, SpeechPriority

logger = get_logger(__name__)

# ==========================================
# VOICE ALERTS (All include "Warning")
# ==========================================
DANGER_ALERTS = {
    0: "Warning, person detected nearby",
    1: "Warning, bicycle detected ahead",
    2: "Warning, car detected ahead",
    3: "Warning, motorcycle detected",
    5: "Warning, bus detected ahead",
    7: "Warning, truck detected ahead",
    9: "Warning, traffic light ahead",
    11: "Warning, stop sign ahead",
}

# Colors for bounding boxes (BGR format)
COLORS = {
    DangerLevel.CRITICAL: (0, 0, 255),      # Red
    DangerLevel.HIGH: (0, 100, 255),         # Orange
    DangerLevel.MEDIUM: (0, 255, 255),       # Yellow
    DangerLevel.LOW: (0, 255, 0),            # Green
    DangerLevel.SAFE: (255, 255, 255),       # White
}

def parse_arguments():
    parser = argparse.ArgumentParser(description="Smart Navigation AI - Live Camera")
    parser.add_argument("--esp32", action="store_true", help="Connect to ESP32-CAM")
    parser.add_argument("--esp32-ip", type=str, default="192.168.4.1", help="ESP32 IP")
    parser.add_argument("--test", action="store_true", help="Use local webcam for testing")
    parser.add_argument("--confidence", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--debug", action="store_true", help="Debug logging")
    return parser.parse_args()


class SmartNavSystem:
    """Manages threads for smooth camera and background AI processing."""
    
    def __init__(self, detector, tts_engine, args):
        self.detector = detector
        self.tts_engine = tts_engine
        self.args = args
        
        # Threading locks and shared variables
        self.frame_lock = threading.Lock()
        self.latest_frame = None
        self.latest_result = DetectionResult()
        
        # Control flags
        self.running = False
        
        # TTS Cooldown: {class_id: last_spoken_timestamp}
        self.spoken_tracker = defaultdict(float)
        self.cooldown_seconds = 5.0 
        
        # Video capture (for webcam mode)
        self.cap = None
        self.esp32_url = f"http://{args.esp32_ip}/capture"

    def start(self):
        """Starts the camera and AI threads."""
        self.running = True
        
        # 1. Start Camera Thread
        cam_thread = threading.Thread(target=self._camera_loop, daemon=True)
        cam_thread.start()
        
        # 2. Start AI Thread
        ai_thread = threading.Thread(target=self._ai_loop, daemon=True)
        ai_thread.start()
        
        # 3. Run Display on Main Thread (Required for OpenCV GUI)
        self._display_loop()

    def _camera_loop(self):
        """Continuously grabs frames at max speed (Background Thread)."""
        if self.args.test:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                logger.error("Failed to open webcam.")
                self.running = False
                return
        else:
            try:
                requests.get(f"http://{self.args.esp32_ip}/", timeout=3)
                logger.info("ESP32-CAM connected!")
            except Exception as e:
                logger.error(f"ESP32 Connection failed: {e}")
                self.running = False
                return

        logger.info("Camera thread started.")
        while self.running:
            frame = None
            
            if self.args.test:
                ret, frame = self.cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue
            else:
                try:
                    resp = requests.get(self.esp32_url, timeout=5)
                    if resp.status_code == 200:
                        img_array = np.array(bytearray(resp.content), dtype=np.uint8)
                        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                except:
                    pass # Keep showing last frame if network hiccups
            
            # Safely update the shared frame
            if frame is not None:
                with self.frame_lock:
                    self.latest_frame = frame
                    
            # Tiny sleep to prevent this thread from hogging 100% CPU
            time.sleep(0.001)

    def _ai_loop(self):
        """Continuously runs detection on the latest frame (Background Thread)."""
        logger.info("AI thread started.")
        
        while self.running:
            frame_to_process = None
            
            # Safely grab the latest frame
            with self.frame_lock:
                if self.latest_frame is not None:
                    frame_to_process = self.latest_frame.copy()
            
            if frame_to_process is not None:
                # Run AI Detection
                result = self.detector.detect(frame_to_process, confidence_threshold=self.args.confidence)
                
                # Process TTS Alerts
                self._process_alerts(result)
                
                # Safely update the shared result
                with self.frame_lock:
                    self.latest_result = result
            else:
                time.sleep(0.05)

    def _process_alerts(self, result):
        """Checks for dangers and triggers TTS with cooldown."""
        if not self.tts_engine:
            return
            
        current_time = time.time()
        
        for det in result.detections:
            if det.class_id in DANGER_ALERTS:
                # Check cooldown
                if (current_time - self.spoken_tracker[det.class_id]) > self.cooldown_seconds:
                    alert_text = DANGER_ALERTS[det.class_id]
                    
                    # Speak the alert
                    self.tts_engine.speak(
                        alert_text, 
                        priority=SpeechPriority.DANGER, 
                        is_danger=True
                    )
                    
                    # Reset cooldown timer for this object
                    self.spoken_tracker[det.class_id] = current_time

    def _display_loop(self):
        """Draws boxes and shows the window (Main Thread)."""
        window_name = "Smart Nav AI - Live Feed"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        
        logger.info("Display window open. Press 'q' to quit.")
        
        while self.running:
            frame = None
            result = None
            
            # Safely grab latest frame and result
            with self.frame_lock:
                if self.latest_frame is not None:
                    frame = self.latest_frame.copy()
                    result = self.latest_result
            
            if frame is not None:
                # Draw boxes if we have results
                if result:
                    frame = self._draw_boxes(frame, result)
                
                # Show the frame
                cv2.imshow(window_name, frame)
            
            # Handle key press (1ms delay to keep GUI responsive)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.running = False
                
        cv2.destroyAllWindows()

    def _draw_boxes(self, frame, result):
        """Draws bounding boxes and HUD overlay."""
        for det in result.detections:
            color = COLORS.get(det.danger_level, (255, 255, 255))
            
            # Draw thick box
            cv2.rectangle(frame, (det.bbox.x1, det.bbox.y1), (det.bbox.x2, det.bbox.y2), color, 3)
            
            # Label text
            label = f"{det.class_name} {det.confidence:.0%}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.8
            thickness = 2
            (text_width, text_height), _ = cv2.getTextSize(label, font, font_scale, thickness)
            
            # Black background for text
            cv2.rectangle(frame, 
                          (det.bbox.x1, det.bbox.y1 - text_height - 10), 
                          (det.bbox.x1 + text_width, det.bbox.y1), 
                          color, -1)
            
            # White text
            cv2.putText(frame, label, (det.bbox.x1, det.bbox.y1 - 5), font, font_scale, (0, 0, 0), thickness)
        
        # Draw HUD (Stats)
        cv2.rectangle(frame, (0, 0), (400, 70), (0, 0, 0), -1)
        fps_text = f"FPS: {result.fps:.1f} | AI Speed: {result.inference_time:.0f}ms"
        det_text = f"Objects: {len(result.detections)} | Dangers: {len(result.danger_detections)}"
        
        cv2.putText(frame, fps_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, det_text, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        return frame

    def stop(self):
        """Stops all threads and cleans up."""
        self.running = False
        if self.cap is not None:
            self.cap.release()
        if self.tts_engine:
            self.tts_engine.stop_worker()


def main():
    args = parse_arguments()
    reset_config()
    config = get_config()
    
    setup_logger(log_level="DEBUG" if args.debug else "INFO", debug_mode=args.debug)
    
    logger.info("="*60)
    logger.info("Smart Navigation AI - Smooth Live Camera")
    logger.info("="*60)

    # Init Detector
    logger.info("[1/2] Loading AI Detector...")
    try:
        detector = create_detector()
    except Exception as e:
        logger.error(f"Failed to load detector: {e}")
        sys.exit(1)

    # Init TTS
    logger.info("[2/2] Loading Voice Engine...")
    try:
        tts_engine = create_tts_engine()
    except Exception as e:
        logger.warning(f"Failed to load TTS: {e}. Running silent.")
        tts_engine = None

    # Start System
    system = SmartNavSystem(detector, tts_engine, args)
    
    try:
        system.start()
    except KeyboardInterrupt:
        pass
    finally:
        logger.info("Shutting down...")
        system.stop()

if __name__ == "__main__":
    main()