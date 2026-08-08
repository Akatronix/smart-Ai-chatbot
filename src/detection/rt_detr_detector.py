"""
===========================================
RT-DETR Detector Implementation
===========================================

Real-Time Detection Transformer (RT-DETR) implementation.
RT-DETR is Baidu's transformer-based detector that outperforms YOLO
in accuracy while maintaining real-time performance.

Author: Smart Nav AI Team
Version: 1.0.1
"""

import time
from typing import Optional, List, Dict
import numpy as np
from pathlib import Path

from .base_detector import (
    BaseDetector, Detection, DetectionResult, 
    BoundingBox, DangerLevel
)

from src.utils.logger import get_logger

logger = get_logger(__name__)


# RT-DETR model URLs and configs
RT_DETR_MODELS = {
    "rt_detr_l": {
        "url": "https://github.com/lyuwenyu/storage/releases/download/v0.1.0/rtdetr_l.pt",
        "default_path": "rtdetr_l.pt",
        "input_size": (640, 640),
        "description": "RT-DETR Large - Best accuracy, moderate speed"
    },
    "rt_detr_x": {
        "url": "https://github.com/lyuwenyu/storage/releases/download/v0.1.0/rtdetr_x.pt",
        "default_path": "rtdetr_x.pt",
        "input_size": (640, 640),
        "description": "RT-DETR Extra Large - Highest accuracy, slower"
    }
}

# COCO class names (80 classes)
COCO_CLASSES = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane",
    5: "bus", 6: "train", 7: "truck", 8: "boat", 9: "traffic light",
    10: "fire hydrant", 11: "stop sign", 12: "parking meter", 13: "bench",
    14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow",
    20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe", 24: "backpack",
    25: "umbrella", 26: "handbag", 27: "tie", 28: "suitcase", 29: "frisbee",
    30: "skis", 31: "snowboard", 32: "sports ball", 33: "kite", 34: "baseball bat",
    35: "baseball glove", 36: "skateboard", 37: "surfboard", 38: "tennis racket",
    39: "bottle", 40: "wine glass", 41: "cup", 42: "fork", 43: "knife",
    44: "spoon", 45: "bowl", 46: "banana", 47: "apple", 48: "sandwich",
    49: "orange", 50: "broccoli", 51: "carrot", 52: "hot dog", 53: "pizza",
    54: "donut", 55: "cake", 56: "chair", 57: "couch", 58: "potted plant",
    59: "bed", 60: "dining table", 61: "toilet", 62: "tv", 63: "laptop",
    64: "mouse", 65: "remote", 66: "keyboard", 67: "cell phone", 68: "microwave",
    69: "oven", 70: "toaster", 71: "sink", 72: "refrigerator", 73: "book",
    74: "clock", 75: "vase", 76: "scissors", 77: "teddy bear", 78: "hair drier",
    79: "toothbrush"
}

# Danger levels for specific classes
DANGER_MAPPING = {
    2: DangerLevel.CRITICAL,   # car
    3: DangerLevel.CRITICAL,   # motorcycle
    5: DangerLevel.CRITICAL,   # bus
    7: DangerLevel.CRITICAL,   # truck
    1: DangerLevel.CRITICAL,   # bicycle
    0: DangerLevel.HIGH,       # person
    9: DangerLevel.HIGH,       # traffic light
    11: DangerLevel.HIGH,      # stop sign
    10: DangerLevel.MEDIUM,    # fire hydrant
    12: DangerLevel.MEDIUM,    # parking meter
    13: DangerLevel.MEDIUM,    # bench
    58: DangerLevel.MEDIUM,    # potted plant
    39: DangerLevel.LOW,       # bottle
    40: DangerLevel.LOW,       # wine glass
    41: DangerLevel.LOW,       # cup
}


class RTDETRDetector(BaseDetector):
    """
    RT-DETR based object detector.
    """
    
    def __init__(self, config=None, model_variant: str = "rt_detr_l"):
        super().__init__(config)
        self._model_variant = model_variant
        self._class_names = COCO_CLASSES.copy()
        self._danger_mapping = DANGER_MAPPING
        self._device = "cpu"  # Default to CPU
        
        logger.info(f"RT-DETR Detector initialized with variant: {model_variant}")
    
    def load_model(self, model_path: Optional[str] = None) -> bool:
        try:
            from ultralytics import RTDETR
            
            if model_path is None:
                model_path = self._get_default_model_path()
            
            logger.info(f"Loading RT-DETR model from: {model_path}")
            start_time = time.time()
            
            # 1. Determine device
            self._device = self._config.device if self._config else "cpu"
            if self._device == "auto":
                self._device = self._detect_best_device()
            
            # 2. Load model WITHOUT device argument (Ultralytics v8.4+ rule)
            self._model = RTDETR(model_path)
            
            # 3. Move to device and set half precision AFTER loading
            if self._device != "cpu":
                try:
                    self._model.to(self._device)
                    if self._config and self._config.half_precision:
                        self._model.half()
                except Exception as e:
                    logger.warning(f"Could not move to {self._device}, using CPU. Error: {e}")
                    self._device = "cpu"
            
            load_time = time.time() - start_time
            logger.info(f"RT-DETR model loaded in {load_time:.2f}s on device: {self._device}")
            
            self._is_loaded = True
            return True
            
        except ImportError:
            logger.error("Ultralytics package not installed. Run: pip install ultralytics")
            return False
        except Exception as e:
            logger.error(f"Failed to load RT-DETR model: {e}")
            return False
    
    def _get_default_model_path(self) -> str:
        if self._model_variant in RT_DETR_MODELS:
            return RT_DETR_MODELS[self._model_variant]["default_path"]
        return "rtdetr_l.pt"
    
    def _detect_best_device(self) -> str:
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
        return "cpu"
    
    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        return frame
    
    def detect(
        self,
        frame: np.ndarray,
        confidence_threshold: Optional[float] = None
    ) -> DetectionResult:
        if not self._is_loaded or self._model is None:
            logger.error("Model not loaded. Call load_model() first.")
            return DetectionResult()
        
        result = DetectionResult()
        result.frame_width = frame.shape[1]
        result.frame_height = frame.shape[0]
        
        conf_thresh = confidence_threshold or (
            self._config.confidence_threshold if self._config else 0.5
        )
        
        try:
            prep_start = time.time()
            preprocessed = self.preprocess(frame)
            result.preprocessing_time = (time.time() - prep_start) * 1000
            
            infer_start = time.time()
            
            # Pass device during predict(), NOT init()
            predictions = self._model(
                preprocessed,
                conf=conf_thresh,
                verbose=False,
                device=self._device
            )
            
            result.inference_time = (time.time() - infer_start) * 1000
            result.total_time = result.preprocessing_time + result.inference_time
            
            self._update_fps()
            result.fps = self._current_fps
            
            if predictions and len(predictions) > 0:
                result.detections = self._parse_predictions(
                    predictions[0],
                    frame.shape[:2],
                    conf_thresh
                )
                result.detections = self._filter_by_class(result.detections)
                self._assess_danger_zones(result.detections, frame.shape[:2])
            
            logger.debug(
                f"Detection: {len(result.detections)} objects, "
                f"{result.inference_time:.1f}ms, {result.fps:.1f} FPS"
            )
            
        except Exception as e:
            logger.error(f"Detection failed: {e}")
        
        return result
    
    def _parse_predictions(self, prediction, frame_shape: tuple, conf_threshold: float) -> List[Detection]:
        detections = []
        boxes = prediction.boxes
        
        if boxes is None or len(boxes) == 0:
            return detections
        
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            
            if confidence < conf_threshold:
                continue
            
            class_name = self._class_names.get(class_id, f"unknown_{class_id}")
            bbox = BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
            
            detection = Detection(
                class_id=class_id,
                class_name=class_name,
                confidence=confidence,
                bbox=bbox
            )
            
            if class_id in self._danger_mapping:
                detection.danger_level = self._danger_mapping[class_id]
            
            detections.append(detection)
        
        return detections
    
    def _assess_danger_zones(self, detections: List[Detection], frame_shape: tuple) -> None:
        frame_height = frame_shape[0]
        
        if self._config:
            danger_zone = self._config.danger_zone_height
            warning_zone = self._config.warning_zone_height
        else:
            danger_zone = 100
            warning_zone = 200
        
        for det in detections:
            dist_from_bottom = det.bbox.distance_from_bottom(frame_height)
            
            if dist_from_bottom < danger_zone:
                levels = list(DangerLevel)
                current_idx = levels.index(det.danger_level)
                if current_idx < len(levels) - 1:
                    det.danger_level = levels[current_idx + 1]
            elif dist_from_bottom < warning_zone:
                if det.danger_level == DangerLevel.SAFE:
                    det.danger_level = DangerLevel.LOW
    
    def get_model_info(self) -> Dict:
        info = {
            "name": f"RT-DETR ({self._model_variant})",
            "loaded": self._is_loaded,
            "num_classes": len(self._class_names),
            "device": self._device,
            "variant_info": RT_DETR_MODELS.get(self._model_variant, {})
        }
        return info