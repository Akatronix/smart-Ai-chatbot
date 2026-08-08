"""
===========================================
YOLO Fallback Detector Implementation
===========================================

YOLOv8 implementation as a fallback option.
Optimized for edge deployment on Raspberry Pi.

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
from .rt_detr_detector import COCO_CLASSES, DANGER_MAPPING

from src.utils.logger import get_logger

logger = get_logger(__name__)


YOLO_MODELS = {
    "yolov8n": {"path": "yolov8n.pt", "size_mb": 6.3, "mAP": 37.3, "description": "YOLOv8 Nano"},
    "yolov8s": {"path": "yolov8s.pt", "size_mb": 22.5, "mAP": 44.9, "description": "YOLOv8 Small"},
    "yolov8m": {"path": "yolov8m.pt", "size_mb": 52.0, "mAP": 50.2, "description": "YOLOv8 Medium"}
}


class YOLODetector(BaseDetector):
    """
    YOLOv8 based object detector.
    """
    
    def __init__(self, config=None, model_variant: str = "yolov8n"):
        super().__init__(config)
        self._model_variant = model_variant
        self._class_names = COCO_CLASSES.copy()
        self._danger_mapping = DANGER_MAPPING
        self._use_openvino = False
        self._device = "cpu"  # Default to CPU
        
        logger.info(f"YOLO Detector initialized with variant: {model_variant}")
    
    def load_model(self, model_path: Optional[str] = None) -> bool:
        try:
            from ultralytics import YOLO
            
            if model_path is None:
                model_path = YOLO_MODELS.get(self._model_variant, YOLO_MODELS["yolov8n"])["path"]
            
            logger.info(f"Loading YOLO model from: {model_path}")
            start_time = time.time()
            
            # 1. Determine device
            self._device = self._config.device if self._config else "cpu"
            if self._device == "auto":
                self._device = self._detect_best_device()
            
            # 2. Load model WITHOUT device argument (Ultralytics v8.4+ rule)
            self._model = YOLO(model_path)
            
            # 3. Move to device and set half precision AFTER loading
            if self._device != "cpu":
                try:
                    self._model.to(self._device)
                    if self._config and self._config.half_precision:
                        self._model.half()
                except Exception as e:
                    logger.warning(f"Could not move to {self._device}, using CPU. Error: {e}")
                    self._device = "cpu"

            # Apply optimization settings
            self._apply_optimizations()
            
            load_time = time.time() - start_time
            logger.info(f"YOLO model loaded in {load_time:.2f}s on device: {self._device}")
            
            self._is_loaded = True
            return True
            
        except ImportError:
            logger.error("Ultralytics package not installed. Run: pip install ultralytics")
            return False
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            return False
    
    def _detect_best_device(self) -> str:
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
        return "cpu"
    
    def _try_openvino_optimization(self) -> bool:
        try:
            import openvino
            self._use_openvino = True
            return True
        except ImportError:
            self._use_openvino = False
            return False
    
    def _apply_optimizations(self) -> None:
        if self._model is None:
            return
        if hasattr(self._model, 'overrides'):
            self._model.overrides.update({
                'conf': 0.25,
                'iou': 0.45,
                'max_det': 50,
                'verbose': False
            })
    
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
                iou=self._config.nms_threshold if self._config else 0.45,
                max_det=self._config.max_detections if self._config else 50,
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
                f"YOLO Detection: {len(result.detections)} objects, "
                f"{result.inference_time:.1f}ms, {result.fps:.1f} FPS"
            )
            
        except Exception as e:
            logger.error(f"YOLO detection failed: {e}")
        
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
            "name": f"YOLOv8 ({self._model_variant})",
            "loaded": self._is_loaded,
            "num_classes": len(self._class_names),
            "device": self._device,
            "variant_info": YOLO_MODELS.get(self._model_variant, {}),
            "openvino": self._use_openvino
        }
        return info