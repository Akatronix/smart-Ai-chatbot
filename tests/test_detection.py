"""
===========================================
Detection Module Tests
===========================================
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.detection import (
    BoundingBox, Detection, DetectionResult,
    DangerLevel, ObjectCategory
)


class TestBoundingBox:
    """Tests for BoundingBox class."""
    
    def test_create_bounding_box(self):
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=200)
        assert bbox.x1 == 10
        assert bbox.y1 == 20
        assert bbox.x2 == 100
        assert bbox.y2 == 200
    
    def test_bounding_box_properties(self):
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=200)
        assert bbox.width == 90
        assert bbox.height == 180
        assert bbox.area == 16200
        assert bbox.center == (55, 110)
    
    def test_distance_from_bottom(self):
        bbox = BoundingBox(x1=10, y1=400, x2=100, y2=480)
        frame_height = 640
        distance = bbox.distance_from_bottom(frame_height)
        assert distance == 160
    
    def test_iou_identical_boxes(self):
        bbox1 = BoundingBox(x1=10, y1=10, x2=100, y2=100)
        bbox2 = BoundingBox(x1=10, y1=10, x2=100, y2=100)
        assert bbox1.iou(bbox2) == 1.0
    
    def test_iou_no_overlap(self):
        bbox1 = BoundingBox(x1=10, y1=10, x2=50, y2=50)
        bbox2 = BoundingBox(x1=60, y1=60, x2=100, y2=100)
        assert bbox1.iou(bbox2) == 0.0
    
    def test_iou_partial_overlap(self):
        bbox1 = BoundingBox(x1=0, y1=0, x2=100, y2=100)
        bbox2 = BoundingBox(x1=50, y1=50, x2=150, y2=150)
        # Intersection: 50x50 = 2500
        # Union: 10000 + 10000 - 2500 = 17500
        # IoU: 2500/17500 ≈ 0.143
        iou = bbox1.iou(bbox2)
        assert 0.14 < iou < 0.15


class TestDetection:
    """Tests for Detection class."""
    
    def test_create_detection(self):
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=200)
        det = Detection(
            class_id=2,
            class_name="car",
            confidence=0.95,
            bbox=bbox
        )
        assert det.class_id == 2
        assert det.class_name == "car"
        assert det.confidence == 0.95
        assert det.category == ObjectCategory.VEHICLE
        assert det.danger_level == DangerLevel.CRITICAL
    
    def test_person_detection(self):
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=200)
        det = Detection(
            class_id=0,
            class_name="person",
            confidence=0.85,
            bbox=bbox
        )
        assert det.category == ObjectCategory.PEDESTRIAN
        assert det.danger_level == DangerLevel.HIGH
    
    def test_to_dict(self):
        bbox = BoundingBox(x1=10, y1=20, x2=100, y2=200)
        det = Detection(
            class_id=2,
            class_name="car",
            confidence=0.95,
            bbox=bbox
        )
        d = det.to_dict()
        assert d["class_id"] == 2
        assert d["class_name"] == "car"
        assert "bbox" in d
        assert "danger_level" in d


class TestDetectionResult:
    """Tests for DetectionResult class."""
    
    def _create_sample_detections(self):
        """Helper to create sample detections."""
        bbox1 = BoundingBox(x1=10, y1=400, x2=100, y2=500)  # Near bottom
        bbox2 = BoundingBox(x1=200, y1=50, x2=300, y2=150)  # Near top
        
        return [
            Detection(class_id=2, class_name="car", confidence=0.95, bbox=bbox1),
            Detection(class_id=56, class_name="chair", confidence=0.7, bbox=bbox2),
        ]
    
    def test_detection_result_properties(self):
        dets = self._create_sample_detections()
        result = DetectionResult(
            detections=dets,
            frame_width=640,
            frame_height=480
        )
        
        assert len(result.detections) == 2
        assert len(result.danger_detections) == 1
        assert len(result.critical_detections) == 1
        assert result.has_danger == True
        assert result.has_critical_danger == True
    
    def test_get_nearest_danger(self):
        dets = self._create_sample_detections()
        result = DetectionResult(detections=dets, frame_height=480)
        
        nearest = result.get_nearest_danger()
        assert nearest.class_name == "car"
    
    def test_to_dict(self):
        dets = self._create_sample_detections()
        result = DetectionResult(
            detections=dets,
            frame_width=640,
            frame_height=480,
            inference_time=50.0,
            fps=20.0
        )
        
        d = result.to_dict()
        assert "detections" in d
        assert "timing" in d
        assert "summary" in d
        assert d["summary"]["total_detections"] == 2


class TestDangerLevel:
    """Tests for DangerLevel enum."""
    
    def test_danger_levels(self):
        assert DangerLevel.SAFE.value == "safe"
        assert DangerLevel.LOW.value == "low"
        assert DangerLevel.MEDIUM.value == "medium"
        assert DangerLevel.HIGH.value == "high"
        assert DangerLevel.CRITICAL.value == "critical"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])