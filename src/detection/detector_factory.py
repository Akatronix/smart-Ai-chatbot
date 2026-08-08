"""
===========================================
Detector Factory
===========================================

Factory class for creating appropriate detector instances.

Author: Smart Nav AI Team
Version: 1.1.1 (Lets Ultralytics handle downloads natively)
"""

from typing import Optional
from .base_detector import BaseDetector
from .rt_detr_detector import RTDETRDetector
from .yolo_fallback import YOLODetector

from config.settings import DetectionModel, get_config, EnvironmentType
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DetectorFactory:
    """Factory for creating object detector instances."""
    
    _model_registry = {
        DetectionModel.RT_DETR_L: ("rtdetr-l.pt", RTDETRDetector),  # Ultralytics standard names
        DetectionModel.RT_DETR_X: ("rtdetr-x.pt", RTDETRDetector),
        DetectionModel.YOLOV8N: ("yolov8n.pt", YOLODetector),
        DetectionModel.YOLOV8S: ("yolov8s.pt", YOLODetector),
        DetectionModel.YOLOV8M: ("yolov8m.pt", YOLODetector),
    }
    
    @classmethod
    def create_detector(
        cls,
        model_type: Optional[DetectionModel] = None,
        model_path: Optional[str] = None
    ) -> BaseDetector:
        config = get_config()
        selected_model = model_type or config.detection.model_type
        
        if selected_model == DetectionModel.AUTO:
            detector = cls._create_with_auto_fallback(config, model_path)
        else:
            detector = cls._create_specific(selected_model, config, model_path)
        
        if detector is None or not detector.is_loaded:
            raise RuntimeError("Failed to create any detector.")
        
        if config.detection.classes_to_detect:
            detector.set_target_classes(config.detection.classes_to_detect)
        
        logger.info(f"Detector created successfully: {detector}")
        return detector
    
    @classmethod
    def _create_with_auto_fallback(cls, config, model_path: Optional[str]) -> Optional[BaseDetector]:
        # Environment-specific priorities
        if config.environment == EnvironmentType.RASPBERRY_PI:
            priority = [DetectionModel.YOLOV8N]  # Lightest for Pi
        else:
            # Windows/Dev: RT-DETR (Better accuracy), YOLOv8n (Fallback speed)
            priority = [DetectionModel.RT_DETR_L, DetectionModel.YOLOV8N]
        
        for model_type in priority:
            logger.info(f"Trying model: {model_type.value}")
            detector = cls._create_specific(model_type, config, model_path)
            if detector and detector.is_loaded:
                return detector
            logger.warning(f"Failed to load {model_type.value}, trying next...")
        
        return None
    
    @classmethod
    def _create_specific(
        cls,
        model_type: DetectionModel,
        config,
        model_path: Optional[str]
    ) -> Optional[BaseDetector]:
        if model_type not in cls._model_registry:
            logger.error(f"Unknown model type: {model_type}")
            return None
        
        default_path, detector_class = cls._model_registry[model_type]
        model_path = model_path or default_path
        
        try:
            # Instantiate the correct class
            if detector_class == RTDETRDetector:
                variant = "rt_detr_l" if "rtdetr-l" in model_path else "rt_detr_x"
                detector = RTDETRDetector(config=config.detection, model_variant=variant)
            else:
                variant = model_path.replace(".pt", "")
                detector = YOLODetector(config=config.detection, model_variant=variant)
            
            # Let Ultralytics handle downloading automatically!
            logger.info(f"Loading model: {model_path} (will auto-download if missing)")
            if not detector.load_model(model_path):
                logger.warning(f"Failed to load model: {model_type.value}")
                return None
            
            return detector
            
        except Exception as e:
            logger.error(f"Error creating {model_type.value}: {e}")
            return None


def create_detector(
    model_type: Optional[str] = None,
    model_path: Optional[str] = None
) -> BaseDetector:
    if model_type:
        try:
            model_enum = DetectionModel(model_type)
        except ValueError:
            logger.warning(f"Unknown model type '{model_type}', using AUTO")
            model_enum = DetectionModel.AUTO
    else:
        model_enum = DetectionModel.AUTO
    
    return DetectorFactory.create_detector(model_enum, model_path)