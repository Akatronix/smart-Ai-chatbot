"""
===========================================
Detection Module
===========================================

Object detection components for the Smart Navigation AI system.
Supports RT-DETR (preferred) and YOLOv8 (fallback) models.
"""

from .base_detector import (
    BaseDetector,
    Detection,
    DetectionResult,
    BoundingBox,
    DangerLevel,
    ObjectCategory
)

from .rt_detr_detector import RTDETRDetector
from .yolo_fallback import YOLODetector
from .detector_factory import DetectorFactory, create_detector

__all__ = [
    "BaseDetector",
    "Detection",
    "DetectionResult", 
    "BoundingBox",
    "DangerLevel",
    "ObjectCategory",
    "RTDETRDetector",
    "YOLODetector",
    "DetectorFactory",
    "create_detector"
]