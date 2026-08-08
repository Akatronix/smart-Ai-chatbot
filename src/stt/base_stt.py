"""
===========================================
Base STT (Speech-to-Text) Abstract Class
===========================================
"""

from abc import ABC, abstractmethod
from typing import Optional

class BaseSTT(ABC):
    def __init__(self, config=None):
        self._is_initialized = False
        self._config = config

    @property
    def is_initialized(self) -> bool:
        return self._is_initialized

    @abstractmethod
    def initialize(self) -> bool:
        pass

    @abstractmethod
    def listen(self, timeout: int = 5, phrase_time_limit: int = 10) -> Optional[str]:
        """
        Listen to microphone and return transcribed text.
        Returns None if silence is detected.
        """
        pass

    def cleanup(self) -> None:
        self._is_initialized = False