"""
===========================================
Base TTS Abstract Class
===========================================

Defines the interface for all Text-to-Speech implementations.
Supports priority queuing, interruption, and caching.

Author: Smart Nav AI Team
Version: 1.0.0
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List, Callable
from pathlib import Path
import time
import threading
import queue
from collections import OrderedDict


class SpeechPriority(Enum):
    """Priority levels for speech messages."""
    LOW = 1
    NORMAL = 2
    HIGH = 3
    DANGER = 4  # Highest priority - interrupts everything


class SpeechMessage:
    """
    A speech message with priority and metadata.
    
    Attributes:
        text: Text to speak
        priority: Message priority
        is_danger: Whether this is a danger alert
        rate_override: Override speech rate (None = use default)
        volume_override: Override volume (None = use default)
        timestamp: When message was created
        callback: Optional callback when speech completes
    """
    
    def __init__(
        self,
        text: str,
        priority: SpeechPriority = SpeechPriority.NORMAL,
        is_danger: bool = False,
        rate_override: Optional[int] = None,
        volume_override: Optional[float] = None,
        callback: Optional[Callable] = None
    ):
        self.text = text
        self.priority = priority
        self.is_danger = is_danger
        self.rate_override = rate_override
        self.volume_override = volume_override
        self.timestamp = time.time()
        self.callback = callback
    
    def __lt__(self, other: "SpeechMessage") -> bool:
        """Compare for priority queue (lower number = lower priority)."""
        return self.priority.value < other.priority.value
    
    def __repr__(self) -> str:
        return f"SpeechMessage('{self.text[:30]}...', priority={self.priority.name})"


@dataclass
class TTSStats:
    """
    TTS engine statistics.
    
    Attributes:
        total_messages: Total messages processed
        total_characters: Total characters spoken
        total_speak_time: Total time spent speaking
        cache_hits: Number of cache hits
        cache_misses: Number of cache misses
        interruptions: Number of times speech was interrupted
        errors: Number of errors encountered
    """
    total_messages: int = 0
    total_characters: int = 0
    total_speak_time: float = 0.0
    cache_hits: int = 0
    cache_misses: int = 0
    interruptions: int = 0
    errors: int = 0


class BaseTTS(ABC):
    """
    Abstract base class for Text-to-Speech engines.
    
    Features:
    - Priority-based message queue
    - Interrupt current speech for danger alerts
    - Optional caching of synthesized audio
    - Thread-safe operation
    - Statistics tracking
    """
    
    def __init__(self, config=None):
        """
        Initialize TTS engine.
        
        Args:
            config: TTS configuration object
        """
        self._config = config
        self._is_initialized = False
        self._is_speaking = False
        self._should_stop = False
        self._current_message: Optional[SpeechMessage] = None
        
        # Message queue (priority queue)
        self._message_queue: queue.PriorityQueue = queue.PriorityQueue()
        
        # Cache for synthesized audio (LRU)
        self._cache: OrderedDict = OrderedDict()
        self._cache_max_size = 100
        
        # Statistics
        self._stats = TTSStats()
        
        # Threading
        self._worker_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._speak_event = threading.Event()
        
        # Voice properties
        self._rate = 180
        self._volume = 0.9
        self._voice_id = None
    
    @property
    def is_initialized(self) -> bool:
        """Check if TTS engine is initialized."""
        return self._is_initialized
    
    @property
    def is_speaking(self) -> bool:
        """Check if currently speaking."""
        return self._is_speaking
    
    @property
    def stats(self) -> TTSStats:
        """Get TTS statistics."""
        return self._stats
    
    @property
    def engine_name(self) -> str:
        """Get engine name."""
        return self.__class__.__name__
    
    @abstractmethod
    def initialize(self) -> bool:
        """
        Initialize the TTS engine.
        
        Returns:
            True if successful, False otherwise
        """
        pass
    
    @abstractmethod
    def _speak_text(
        self,
        text: str,
        rate: Optional[int] = None,
        volume: Optional[float] = None
    ) -> bool:
        """
        Internal method to speak text (engine-specific).
        
        Args:
            text: Text to speak
            rate: Speech rate override
            volume: Volume override
        
        Returns:
            True if successful
        """
        pass
    
    @abstractmethod
    def get_available_voices(self) -> List[dict]:
        """
        Get list of available voices.
        
        Returns:
            List of voice info dictionaries
        """
        pass
    
    @abstractmethod
    def set_voice(self, voice_id: str) -> bool:
        """
        Set the active voice.
        
        Args:
            voice_id: Voice identifier
        
        Returns:
            True if successful
        """
        pass
    
    def speak(
        self,
        text: str,
        priority: SpeechPriority = SpeechPriority.NORMAL,
        is_danger: bool = False,
        wait: bool = False,
        callback: Optional[Callable] = None
    ) -> None:
        """
        Queue a message for speaking.
        
        Args:
            text: Text to speak
            priority: Message priority
            is_danger: Whether this is a danger alert
            wait: If True, block until speaking completes
            callback: Optional callback when done
        """
        if not self._is_initialized:
            self._stats.errors += 1
            return
        
        # Create message
        message = SpeechMessage(
            text=text,
            priority=priority,
            is_danger=is_danger,
            rate_override=self._config.danger_rate if is_danger else None,
            volume_override=self._config.danger_volume if is_danger else None,
            callback=callback
        )
        
        # Handle danger interruption
        if is_danger and self._config and self._config.interrupt_on_danger:
            self._interrupt_current_speech()
        
        # Add to queue
        self._message_queue.put(message)
        self._speak_event.set()
        
        # Wait if requested
        if wait:
            self._wait_for_message(message)
    
    def speak_danger(self, text: str) -> None:
        """
        Speak a danger alert (highest priority).
        
        Args:
            text: Danger message text
        """
        self.speak(
            text=text,
            priority=SpeechPriority.DANGER,
            is_danger=True
        )
    
    def stop(self) -> None:
        """Stop current speech and clear queue."""
        self._should_stop = True
        self._interrupt_current_speech()
        
        # Clear queue
        while not self._message_queue.empty():
            try:
                self._message_queue.get_nowait()
            except queue.Empty:
                break
        
        self._speak_event.clear()
    
    def start(self) -> None:
        """Start the TTS worker thread."""
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        
        self._should_stop = False
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            daemon=True,
            name="TTS-Worker"
        )
        self._worker_thread.start()
    
    def stop_worker(self) -> None:
        """Stop the TTS worker thread."""
        self.stop()
        self._should_stop = True
        self._speak_event.set()
        
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
        
        self._worker_thread = None
    
    def _worker_loop(self) -> None:
        """Main worker loop for processing speech queue."""
        while not self._should_stop:
            try:
                # Wait for message
                self._speak_event.wait(timeout=0.5)
                self._speak_event.clear()
                
                if self._should_stop:
                    break
                
                # Get next message (non-blocking)
                try:
                    message = self._message_queue.get_nowait()
                except queue.Empty:
                    continue
                
                # Process message
                self._process_message(message)
                self._message_queue.task_done()
                
            except Exception as e:
                self._stats.errors += 1
    
    def _process_message(self, message: SpeechMessage) -> None:
        """
        Process a single speech message.
        
        Args:
            message: Message to process
        """
        with self._lock:
            self._is_speaking = True
            self._current_message = message
        
        start_time = time.time()
        
        try:
            # Check cache if enabled
            cached = self._get_from_cache(message.text)
            
            if cached is not None:
                self._play_cached_audio(cached)
                self._stats.cache_hits += 1
            else:
                # Speak the text
                success = self._speak_text(
                    message.text,
                    message.rate_override,
                    message.volume_override
                )
                
                if not success:
                    self._stats.errors += 1
                
                self._stats.cache_misses += 1
            
            # Update stats
            speak_time = time.time() - start_time
            self._stats.total_messages += 1
            self._stats.total_characters += len(message.text)
            self._stats.total_speak_time += speak_time
            
            # Call callback if provided
            if message.callback:
                try:
                    message.callback(message.text, True)
                except:
                    pass
                    
        except Exception as e:
            self._stats.errors += 1
            if message.callback:
                try:
                    message.callback(message.text, False)
                except:
                    pass
        finally:
            with self._lock:
                self._is_speaking = False
                self._current_message = None
    
    def _interrupt_current_speech(self) -> None:
        """Interrupt the current speech."""
        with self._lock:
            if self._is_speaking:
                self._stats.interruptions += 1
                self._should_stop_speaking = True
    
    @abstractmethod
    def _should_stop_speaking(self) -> None:
        """Engine-specific method to stop current speech."""
        pass
    
    def _get_from_cache(self, text: str):
        """
        Get cached audio for text.
        
        Args:
            text: Text to look up
        
        Returns:
            Cached audio data or None
        """
        if not self._config or not self._config.enable_cache:
            return None
        
        with self._lock:
            if text in self._cache:
                # Move to end (most recently used)
                self._cache.move_to_end(text)
                return self._cache[text]
        
        return None
    
    def _add_to_cache(self, text: str, audio_data) -> None:
        """
        Add audio to cache.
        
        Args:
            text: Text key
            audio_data: Audio data to cache
        """
        if not self._config or not self._config.enable_cache:
            return
        
        with self._lock:
            if len(self._cache) >= self._cache_max_size:
                # Remove oldest
                self._cache.popitem(last=False)
            self._cache[text] = audio_data
    
    def _play_cached_audio(self, audio_data) -> None:
        """
        Play cached audio data.
        
        Args:
            audio_data: Audio data to play
        """
        # Override in subclasses if caching is supported
        # Default: just speak the text again
        pass
    
    def _wait_for_message(self, message: SpeechMessage, timeout: float = 30.0) -> None:
        """
        Wait for a specific message to finish speaking.
        
        Args:
            message: Message to wait for
            timeout: Maximum wait time
        """
        start = time.time()
        while time.time() - start < timeout:
            with self._lock:
                if self._current_message is None:
                    return
            time.sleep(0.1)
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(initialized={self._is_initialized})"