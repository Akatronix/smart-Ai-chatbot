"""
===========================================
Base Detector Abstract Class
===========================================

Defines the interface for all object detection implementations.
All detector classes must inherit from this base class.

Author: Smart Nav AI Team
Version: 1.0.0
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Optional, Tuple, Any
import numpy as np
import time
from pathlib import Path


class DangerLevel(Enum):
    """Danger level classification for detected objects."""
    SAFE = "safe"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ObjectCategory(Enum):
    """Categories of objects for navigation safety."""
    VEHICLE = "vehicle"
    PEDESTRIAN = "pedestrian"
    OBSTACLE = "obstacle"  # Static objects like poles, trees
    HAZARD = "hazard"  # Potholes, flooded areas, drainage
    INFRASTRUCTURE = "infrastructure"  # Buildings, signs
    NATURE = "nature"  # Trees, bushes
    UNKNOWN = "unknown"


@dataclass
class BoundingBox:
    """
    Bounding box representation.
    
    Attributes:
        x1: Left x-coordinate
        y1: Top y-coordinate
        x2: Right x-coordinate
        y2: Bottom y-coordinate
    """
    x1: int
    y1: int
    x2: int
    y2: int
    
    @property
    def width(self) -> int:
        """Box width."""
        return self.x2 - self.x1
    
    @property
    def height(self) -> int:
        """Box height."""
        return self.y2 - self.y1
    
    @property
    def center(self) -> Tuple[int, int]:
        """Box center point."""
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)
    
    @property
    def area(self) -> int:
        """Box area in pixels."""
        return self.width * self.height
    
    def distance_from_bottom(self, frame_height: int) -> int:
        """
        Calculate distance from bottom of frame.
        Objects closer to bottom are physically closer to user.
        
        Args:
            frame_height: Height of the frame in pixels
        
        Returns:
            Distance in pixels from bottom of frame
        """
        return frame_height - self.y2
    
    def iou(self, other: "BoundingBox") -> float:
        """
        Calculate Intersection over Union (IoU) with another box.
        
        Args:
            other: Another bounding box
        
        Returns:
            IoU value between 0 and 1
        """
        # Intersection
        x_left = max(self.x1, other.x1)
        y_top = max(self.y1, other.y1)
        x_right = min(self.x2, other.x2)
        y_bottom = min(self.y2, other.y2)
        
        if x_right < x_left or y_bottom < y_top:
            return 0.0
        
        intersection = (x_right - x_left) * (y_bottom - y_top)
        
        # Union
        union = self.area + other.area - intersection
        
        return intersection / union if union > 0 else 0.0


@dataclass
class Detection:
    """
    Single object detection result.
    
    Attributes:
        class_id: Numeric class identifier
        class_name: Human-readable class name
        confidence: Detection confidence score (0-1)
        bbox: Bounding box coordinates
        category: Object category for navigation
        danger_level: Assessed danger level
        distance_estimate: Estimated distance in meters (if available)
        track_id: Tracking ID across frames (if tracking enabled)
    """
    class_id: int
    class_name: str
    confidence: float
    bbox: BoundingBox
    category: ObjectCategory = ObjectCategory.UNKNOWN
    danger_level: DangerLevel = DangerLevel.SAFE
    distance_estimate: Optional[float] = None
    track_id: Optional[int] = None
    
    def __post_init__(self):
        """Automatically categorize and assess danger."""
        self.category = self._classify_category()
        self.danger_level = self._assess_danger_level()
    
    def _classify_category(self) -> ObjectCategory:
        """Classify the detected object into a navigation category."""
        # Vehicle classes (COCO: 2=car, 3=motorcycle, 5=bus, 7=truck)
        vehicle_classes = [2, 3, 5, 7]
        
        # Pedestrian classes (COCO: 0=person)
        pedestrian_classes = [0]
        
        # Obstacle classes (COCO: 1=bicycle, 4=airplane, 9=boat, etc.)
        obstacle_classes = [1, 62, 63, 64, 67]  # chair, couch, bed, etc.
        
        # Infrastructure classes
        infrastructure_classes = [9, 11, 13, 14, 15, 16]  # traffic light, stop sign, etc.
        
        if self.class_id in vehicle_classes:
            return ObjectCategory.VEHICLE
        elif self.class_id in pedestrian_classes:
            return ObjectCategory.PEDESTRIAN
        elif self.class_id in obstacle_classes:
            return ObjectCategory.OBSTACLE
        elif self.class_id in infrastructure_classes:
            return ObjectCategory.INFRASTRUCTURE
        else:
            return ObjectCategory.UNKNOWN
    
    def _assess_danger_level(self) -> DangerLevel:
        """
        Assess danger level based on object category and confidence.
        This is a basic assessment; more sophisticated methods can override.
        """
        if self.category == ObjectCategory.VEHICLE:
            return DangerLevel.CRITICAL
        elif self.category == ObjectCategory.HAZARD:
            return DangerLevel.HIGH
        elif self.category == ObjectCategory.PEDESTRIAN:
            return DangerLevel.MEDIUM
        elif self.category == ObjectCategory.OBSTACLE:
            return DangerLevel.LOW
        else:
            return DangerLevel.SAFE
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert detection to dictionary for serialization."""
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 3),
            "bbox": {
                "x1": self.bbox.x1,
                "y1": self.bbox.y1,
                "x2": self.bbox.x2,
                "y2": self.bbox.y2
            },
            "category": self.category.value,
            "danger_level": self.danger_level.value,
            "distance_estimate": self.distance_estimate,
            "track_id": self.track_id
        }


@dataclass
class DetectionResult:
    """
    Complete detection result for a single frame.
    
    Attributes:
        detections: List of individual detections
        frame_width: Width of the processed frame
        frame_height: Height of the processed frame
        inference_time: Time taken for inference in milliseconds
        preprocessing_time: Time for preprocessing in milliseconds
        total_time: Total processing time in milliseconds
        fps: Achieved frames per second
    """
    detections: List[Detection] = field(default_factory=list)
    frame_width: int = 0
    frame_height: int = 0
    inference_time: float = 0.0
    preprocessing_time: float = 0.0
    total_time: float = 0.0
    fps: float = 0.0
    
    @property
    def danger_detections(self) -> List[Detection]:
        """Get only danger-level detections (MEDIUM and above)."""
        danger_levels = {DangerLevel.MEDIUM, DangerLevel.HIGH, DangerLevel.CRITICAL}
        return [d for d in self.detections if d.danger_level in danger_levels]
    
    @property
    def critical_detections(self) -> List[Detection]:
        """Get only critical-level detections."""
        return [d for d in self.detections if d.danger_level == DangerLevel.CRITICAL]
    
    @property
    def vehicle_detections(self) -> List[Detection]:
        """Get only vehicle detections."""
        return [d for d in self.detections if d.category == ObjectCategory.VEHICLE]
    
    @property
    def has_danger(self) -> bool:
        """Check if any dangerous objects detected."""
        return len(self.danger_detections) > 0
    
    @property
    def has_critical_danger(self) -> bool:
        """Check if any critical danger detected."""
        return len(self.critical_detections) > 0
    
    def get_nearest_danger(self) -> Optional[Detection]:
        """
        Get the nearest dangerous object based on vertical position.
        Objects lower in frame are physically closer.
        """
        if not self.danger_detections:
            return None
        return max(
            self.danger_detections,
            key=lambda d: d.bbox.y2  # Higher y2 = closer to bottom = nearer
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary."""
        return {
            "detections": [d.to_dict() for d in self.detections],
            "frame_size": {"width": self.frame_width, "height": self.frame_height},
            "timing": {
                "inference_ms": round(self.inference_time, 2),
                "preprocessing_ms": round(self.preprocessing_time, 2),
                "total_ms": round(self.total_time, 2),
                "fps": round(self.fps, 1)
            },
            "summary": {
                "total_detections": len(self.detections),
                "danger_count": len(self.danger_detections),
                "critical_count": len(self.critical_detections),
                "has_danger": self.has_danger,
                "has_critical": self.has_critical_danger
            }
        }


class BaseDetector(ABC):
    """
    Abstract base class for object detectors.
    
    All detector implementations must inherit from this class
    and implement the required abstract methods.
    """
    
    def __init__(self, config=None):
        """
        Initialize the detector.
        
        Args:
            config: Detection configuration object
        """
        self._config = config
        self._model = None
        self._is_loaded = False
        self._class_names: Dict[int, str] = {}
        self._target_classes: Optional[List[int]] = None
        self._frame_count = 0
        self._last_fps_time = time.time()
        self._current_fps = 0.0
    
    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded and ready."""
        return self._is_loaded
    
    @property
    def class_names(self) -> Dict[int, str]:
        """Get class name mapping."""
        return self._class_names
    
    @property
    def model_name(self) -> str:
        """Get the name of the model."""
        return self.__class__.__name__
    
    @abstractmethod
    def load_model(self, model_path: Optional[str] = None) -> bool:
        """
        Load the detection model.
        
        Args:
            model_path: Path to model weights (None for default)
        
        Returns:
            True if loading successful, False otherwise
        """
        pass
    
    @abstractmethod
    def detect(
        self,
        frame: np.ndarray,
        confidence_threshold: Optional[float] = None
    ) -> DetectionResult:
        """
        Run detection on a single frame.
        
        Args:
            frame: Input image as numpy array (BGR format)
            confidence_threshold: Override confidence threshold
        
        Returns:
            DetectionResult object containing all detections
        """
        pass
    
    @abstractmethod
    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess frame for model input.
        
        Args:
            frame: Raw input frame
        
        Returns:
            Preprocessed frame
        """
        pass
    
    def set_target_classes(self, class_ids: List[int]) -> None:
        """
        Set specific classes to detect.
        
        Args:
            class_ids: List of class IDs to detect
        """
        self._target_classes = class_ids
    
    def reset_target_classes(self) -> None:
        """Reset to detect all classes."""
        self._target_classes = None
    
    def _update_fps(self) -> None:
        """Update FPS calculation."""
        self._frame_count += 1
        current_time = time.time()
        elapsed = current_time - self._last_fps_time
        
        if elapsed >= 1.0:
            self._current_fps = self._frame_count / elapsed
            self._frame_count = 0
            self._last_fps_time = current_time
    
    def _filter_by_class(self, detections: List[Detection]) -> List[Detection]:
        """Filter detections by target classes if set."""
        if self._target_classes is None:
            return detections
        return [d for d in detections if d.class_id in self._target_classes]
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(loaded={self._is_loaded})"