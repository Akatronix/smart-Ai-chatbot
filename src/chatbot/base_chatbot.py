"""
===========================================
Base Chatbot Abstract Class
===========================================
"""

from abc import ABC, abstractmethod
from typing import Optional

class BaseChatbot(ABC):
    def __init__(self, config=None):
        self._is_initialized = False
        self._config = config
        self._history = [] # Keep conversation context

    @property
    def is_initialized(self) -> bool:
        return self._is_initialized

    @abstractmethod
    def initialize(self) -> bool:
        pass

    @abstractmethod
    def chat(self, user_message: str) -> Optional[str]:
        """
        Send a message to the AI and get a text response.
        """
        pass

    def clear_history(self):
        self._history = []