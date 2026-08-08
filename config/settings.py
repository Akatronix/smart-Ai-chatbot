"""
===========================================
Configuration Settings Module
===========================================

This module contains all configurable parameters for the Smart Navigation AI system.
Settings are organized by component and can be overridden via environment variables.

Author: Smart Nav AI Team
Version: 1.0.0
"""

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Optional, Tuple
from pathlib import Path


class EnvironmentType(Enum):
    """Deployment environment types."""
    DEVELOPMENT = "development"
    RASPBERRY_PI = "raspberry_pi"
    PRODUCTION = "production"


class DetectionModel(Enum):
    """Available detection model types."""
    RT_DETR_L = "rt_detr_l"
    RT_DETR_X = "rt_detr_x"
    YOLOV8N = "yolov8n"
    YOLOV8S = "yolov8s"
    YOLOV8M = "yolov8m"
    AUTO = "auto"


class TTSEngine(Enum):
    """Available TTS engine types."""
    PYTTSX3 = "pyttsx3"
    EDGE_TTS = "edge_tts"
    AUTO = "auto"


@dataclass
class DetectionConfig:
    """
    Object Detection Configuration.
    
    Attributes:
        model_type: Type of detection model to use
        confidence_threshold: Minimum confidence score for detections
        nms_threshold: Non-maximum suppression threshold
        input_size: Input image size for the model (width, height)
        max_detections: Maximum number of detections per frame
        enable_tracking: Enable object tracking across frames
        classes_to_detect: List of specific class IDs to detect (None = all)
        half_precision: Use FP16 for faster inference (GPU only)
        device: Device to run inference on (auto, cpu, cuda, openvino)
    """
    model_type: DetectionModel = DetectionModel.AUTO
    confidence_threshold: float = 0.5
    nms_threshold: float = 0.45
    input_size: Tuple[int, int] = (640, 640)
    max_detections: int = 50
    enable_tracking: bool = True
    classes_to_detect: Optional[List[int]] = None
    half_precision: bool = True
    device: str = "auto"
    
    # Danger zone thresholds (in pixels from bottom of frame)
    danger_zone_height: int = 100
    warning_zone_height: int = 200
    
    # Model paths
    model_cache_dir: str = "models"
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0.0 and 1.0")
        if not 0.0 <= self.nms_threshold <= 1.0:
            raise ValueError("nms_threshold must be between 0.0 and 1.0")
        if self.max_detections < 1:
            raise ValueError("max_detections must be at least 1")


@dataclass
class TTSConfig:
    """
    Text-to-Speech Configuration.
    
    Attributes:
        engine: TTS engine to use
        rate: Speech rate (words per minute)
        volume: Speech volume (0.0 to 1.0)
        voice_id: Specific voice ID (None = default)
        language: Language code for voice selection
        gender: Preferred voice gender
        enable_cache: Cache synthesized audio
        cache_dir: Directory for cached audio files
        priority_queue: Enable priority-based speech queue
        interrupt_on_danger: Interrupt current speech for danger alerts
    """
    engine: TTSEngine = TTSEngine.AUTO
    rate: int = 180
    volume: float = 0.9
    voice_id: Optional[str] = None
    language: str = "en-US"
    gender: str = "Female"
    enable_cache: bool = True
    cache_dir: str = "cache/tts"
    priority_queue: bool = True
    interrupt_on_danger: bool = True
    
    # Danger alert settings
    danger_prefix: str = "WARNING! "
    danger_rate: int = 220  # Faster for urgency
    danger_volume: float = 1.0
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        if not 50 <= self.rate <= 400:
            raise ValueError("rate must be between 50 and 400")
        if not 0.0 <= self.volume <= 1.0:
            raise ValueError("volume must be between 0.0 and 1.0")


@dataclass
class ESP32Config:
    """
    ESP32-CAM Connection Configuration.
    
    Attributes:
        ip_address: IP address of ESP32-CAM access point
        capture_endpoint: HTTP endpoint for image capture
        sensors_endpoint: HTTP endpoint for sensor data
        connection_timeout: HTTP request timeout in seconds
        max_retries: Maximum connection retry attempts
        retry_delay: Delay between retries in seconds
    """
    ip_address: str = "192.168.4.1"
    capture_endpoint: str = "/capture"
    sensors_endpoint: str = "/sensors"
    connection_timeout: int = 5
    max_retries: int = 3
    retry_delay: float = 1.0
    
    @property
    def capture_url(self) -> str:
        """Full URL for image capture."""
        return f"http://{self.ip_address}{self.capture_endpoint}"
    
    @property
    def sensors_url(self) -> str:
        """Full URL for sensor data."""
        return f"http://{self.ip_address}{self.sensors_endpoint}"


@dataclass
class SystemConfig:
    """
    Main System Configuration.
    
    This is the top-level configuration that contains all sub-configurations
    and system-wide settings.
    """
    # Environment
    environment: EnvironmentType = EnvironmentType.DEVELOPMENT
    debug_mode: bool = True
    log_level: str = "INFO"
    
    # Component configs
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    esp32: ESP32Config = field(default_factory=ESP32Config)
    
    # Paths
    base_dir: Path = field(default_factory=lambda: Path(__file__).parent.parent)
    data_dir: str = "data"
    logs_dir: str = "logs"
    
    # Performance
    target_fps: int = 15
    enable_profiling: bool = False
    
    # Safety
    emergency_stop_key: str = "escape"
    auto_shutdown_timeout: int = 3600  # 1 hour
    
    def get_model_path(self, model_name: str) -> Path:
        """Get full path for a model file."""
        return self.base_dir / self.detection.model_cache_dir / model_name
    
    def get_cache_path(self, filename: str) -> Path:
        """Get full path for a cache file."""
        return self.base_dir / self.tts.cache_dir / filename
    
    @classmethod
    def from_env(cls) -> "SystemConfig":
        """Create configuration from environment variables."""
        config = cls()
        
        # Environment type
        env_str = os.getenv("SMART_NAV_ENV", "development")
        try:
            config.environment = EnvironmentType(env_str)
        except ValueError:
            config.environment = EnvironmentType.DEVELOPMENT
        
        # Detection settings
        if det_model := os.getenv("DETECTION_MODEL"):
            try:
                config.detection.model_type = DetectionModel(det_model)
            except ValueError:
                pass
        if conf := os.getenv("DETECTION_CONFIDENCE"):
            config.detection.confidence_threshold = float(conf)
        if device := os.getenv("DETECTION_DEVICE"):
            config.detection.device = device
        
        # TTS settings
        if tts_engine := os.getenv("TTS_ENGINE"):
            try:
                config.tts.engine = TTSEngine(tts_engine)
            except ValueError:
                pass
        if rate := os.getenv("TTS_RATE"):
            config.tts.rate = int(rate)
        
        # ESP32 settings
        if esp_ip := os.getenv("ESP32_IP"):
            config.esp32.ip_address = esp_ip
        
        # Debug mode
        config.debug_mode = os.getenv("DEBUG", "true").lower() == "true"
        
        return config
    
    def adapt_to_environment(self) -> None:
        """
        Automatically adjust settings based on detected environment.
        
        This method modifies configuration to optimize performance
        for the current hardware platform.
        """
        import platform
        import sys
        
        system = platform.system().lower()
        machine = platform.machine().lower()
        
        # Detect Raspberry Pi
        is_raspberry_pi = (
            system == "linux" and 
            ("arm" in machine or "aarch64" in machine) and
            self._check_raspberry_pi()
        )
        
        if is_raspberry_pi:
            self.environment = EnvironmentType.RASPBERRY_PI
            self._optimize_for_raspberry_pi()
        elif system == "windows":
            self.environment = EnvironmentType.DEVELOPMENT
            self._optimize_for_development()
        else:
            self.environment = EnvironmentType.PRODUCTION
            self._optimize_for_production()
        
        print(f"[Config] Environment detected: {self.environment.value}")
        print(f"[Config] System: {system}, Machine: {machine}")
    
    def _check_raspberry_pi(self) -> bool:
        """Check if running on a Raspberry Pi."""
        try:
            with open("/proc/device-tree/model", "r") as f:
                model = f.read().lower()
                return "raspberry pi" in model
        except (FileNotFoundError, PermissionError):
            return False
    
    def _optimize_for_raspberry_pi(self) -> None:
        """Optimize settings for Raspberry Pi 4."""
        # Use lighter model
        if self.detection.model_type == DetectionModel.AUTO:
            self.detection.model_type = DetectionModel.YOLOV8N
        
        # Disable half precision (no GPU)
        self.detection.half_precision = False
        self.detection.device = "cpu"
        
        # Lower FPS target
        self.target_fps = 10
        
        # Use offline TTS
        if self.tts.engine == TTSEngine.AUTO:
            self.tts.engine = TTSEngine.PYTTSX3
        
        # Reduce input size for faster inference
        self.detection.input_size = (416, 416)
        
        print("[Config] Optimized for Raspberry Pi 4")
    
    def _optimize_for_development(self) -> None:
        """Optimize settings for development on Windows PC."""
        # FORCE RT-DETR (Better than YOLO for accuracy)
        if self.detection.model_type == DetectionModel.AUTO:
            self.detection.model_type = DetectionModel.RT_DETR_L
        
        # Enable GPU if available
        if self.detection.device == "auto":
            self.detection.device = "cuda" if self._cuda_available() else "cpu"
        
        # Higher FPS for testing
        self.target_fps = 15
        
        # Use better TTS
        if self.tts.engine == TTSEngine.AUTO:
            self.tts.engine = TTSEngine.EDGE_TTS
        
        print(f"[Config] Optimized for development - Primary Model: RT-DETR-L (device: {self.detection.device})")



    def _optimize_for_production(self) -> None:
        """Optimize settings for production deployment."""
        if self.detection.model_type == DetectionModel.AUTO:
            self.detection.model_type = DetectionModel.RT_DETR_L
        
        if self.detection.device == "auto":
            self.detection.device = "cuda" if self._cuda_available() else "cpu"
        
        self.target_fps = 15
        self.debug_mode = False
        
        print(f"[Config] Optimized for production (device: {self.detection.device})")
    
    def _cuda_available(self) -> bool:
        """Check if CUDA is available."""
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False


# Global configuration instance
_config: Optional[SystemConfig] = None


def get_config() -> SystemConfig:
    """
    Get the global configuration instance.
    
    Returns:
        SystemConfig: The global configuration object.
    """
    global _config
    if _config is None:
        _config = SystemConfig.from_env()
        _config.adapt_to_environment()
    return _config


def reset_config() -> None:
    """Reset the global configuration (useful for testing)."""
    global _config
    _config = None