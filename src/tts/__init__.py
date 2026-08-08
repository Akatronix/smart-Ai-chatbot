"""
===========================================
TTS Module
===========================================

Text-to-Speech components for the Smart Navigation AI system.
Supports pyttsx3 (offline) and Edge TTS (online) engines.
"""

from .base_tts import (
    BaseTTS,
    SpeechMessage,
    SpeechPriority,
    TTSStats
)

from .pyttsx3_engine import Pyttsx3Engine
from .edge_tts_engine import EdgeTTSEngine
from .tts_factory import TTSFactory, create_tts_engine

__all__ = [
    "BaseTTS",
    "SpeechMessage",
    "SpeechPriority",
    "TTSStats",
    "Pyttsx3Engine",
    "EdgeTTSEngine",
    "TTSFactory",
    "create_tts_engine"
]