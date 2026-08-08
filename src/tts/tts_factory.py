"""
===========================================
TTS Factory
===========================================

Factory class for creating appropriate TTS engine instances.

Author: Smart Nav AI Team
Version: 1.0.0
"""

import platform
from typing import Optional
from .base_tts import BaseTTS
from .pyttsx3_engine import Pyttsx3Engine
from .edge_tts_engine import EdgeTTSEngine

from config.settings import TTSEngine, get_config, EnvironmentType
from src.utils.logger import get_logger

logger = get_logger(__name__)


class TTSFactory:
    """
    Factory for creating TTS engine instances.
    
    Handles automatic engine selection based on:
    - Environment (development vs Raspberry Pi)
    - Network availability
    - User preferences
    """
    
    # Engine class mappings
    _engine_registry = {
        TTSEngine.PYTTSX3: Pyttsx3Engine,
        TTSEngine.EDGE_TTS: EdgeTTSEngine,
    }
    
    @classmethod
    def create_engine(
        cls,
        engine_type: Optional[TTSEngine] = None
    ) -> BaseTTS:
        """
        Create and initialize a TTS engine.
        
        Args:
            engine_type: Specific engine type (None for auto)
        
        Returns:
            Initialized BaseTTS instance
        
        Raises:
            RuntimeError: If no suitable engine can be initialized
        """
        config = get_config()
        selected_engine = engine_type or config.tts.engine
        
        # Handle AUTO selection
        if selected_engine == TTSEngine.AUTO:
            engine = cls._create_with_auto_fallback(config)
        else:
            engine = cls._create_specific(selected_engine, config)
        
        if engine is None or not engine.is_initialized:
            raise RuntimeError(
                "Failed to create any TTS engine. "
                "Check your configuration and dependencies."
            )
        
        # Start the worker thread
        engine.start()
        
        logger.info(f"TTS engine created successfully: {engine}")
        return engine
    
    @classmethod
    def _create_with_auto_fallback(cls, config) -> Optional[BaseTTS]:
        """
        Try creating engines with intelligent fallback.
        
        Args:
            config: System configuration
        
        Returns:
            First successfully created engine, or None
        """
        # On Raspberry Pi, prefer offline engine
        if config.environment == EnvironmentType.RASPBERRY_PI:
            priority = [
                TTSEngine.PYTTSX3,  # Offline first
                TTSEngine.EDGE_TTS,  # Online fallback
            ]
        else:
            # On development/production, prefer better quality
            priority = [
                TTSEngine.EDGE_TTS,  # Better quality first
                TTSEngine.PYTTSX3,  # Offline fallback
            ]
        
        for engine_type in priority:
            logger.info(f"Trying TTS engine: {engine_type.value}")
            engine = cls._create_specific(engine_type, config)
            if engine and engine.is_initialized:
                return engine
            logger.warning(f"Failed to initialize {engine_type.value}, trying next...")
        
        return None
    
    @classmethod
    def _create_specific(
        cls,
        engine_type: TTSEngine,
        config
    ) -> Optional[BaseTTS]:
        """
        Create a specific TTS engine type.
        
        Args:
            engine_type: Engine type to create
            config: System configuration
        
        Returns:
            Created engine or None if failed
        """
        if engine_type not in cls._engine_registry:
            logger.error(f"Unknown engine type: {engine_type}")
            return None
        
        engine_class = cls._engine_registry[engine_type]
        
        try:
            # Create instance
            engine = engine_class(config=config.tts)
            
            # Initialize
            if not engine.initialize():
                logger.warning(f"Failed to initialize {engine_type.value}")
                return None
            
            return engine
            
        except Exception as e:
            logger.error(f"Error creating {engine_type.value}: {e}")
            return None
    
    @classmethod
    def get_available_engines(cls) -> list:
        """Get list of available engine types."""
        return list(cls._engine_registry.keys())
    
    @classmethod
    def check_engine_availability(cls, engine_type: TTSEngine) -> dict:
        """
        Check if a specific engine is available.
        
        Args:
            engine_type: Engine type to check
        
        Returns:
            Dictionary with availability info
        """
        result = {
            "type": engine_type.value,
            "available": False,
            "reason": None
        }
        
        try:
            if engine_type == TTSEngine.PYTTSX3:
                import pyttsx3
                result["available"] = True
            elif engine_type == TTSEngine.EDGE_TTS:
                import edge_tts
                import pygame
                result["available"] = True
        except ImportError as e:
            result["reason"] = f"Missing dependency: {e}"
        except Exception as e:
            result["reason"] = str(e)
        
        return result


def create_tts_engine(engine_type: Optional[str] = None) -> BaseTTS:
    """
    Convenience function to create a TTS engine.
    
    Args:
        engine_type: Engine type string (e.g., "pyttsx3", "edge_tts")
    
    Returns:
        Initialized TTS engine
    """
    if engine_type:
        try:
            engine_enum = TTSEngine(engine_type)
        except ValueError:
            logger.warning(f"Unknown engine type '{engine_type}', using AUTO")
            engine_enum = TTSEngine.AUTO
    else:
        engine_enum = TTSEngine.AUTO
    
    return TTSFactory.create_engine(engine_enum)