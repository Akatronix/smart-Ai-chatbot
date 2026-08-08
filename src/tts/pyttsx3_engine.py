"""
===========================================
pyttsx3 TTS Engine Implementation
===========================================

Offline TTS engine using pyttsx3.
Best for Raspberry Pi deployment where internet may be unreliable.

Advantages:
- Completely offline
- Low latency
- No network dependency
- Works on all platforms

Disadvantages:
- Less natural voice quality
- Limited voice options

Author: Smart Nav AI Team
Version: 1.0.0
"""

import time
import threading
from typing import Optional, List, Dict
import pyttsx3
from pathlib import Path

from .base_tts import BaseTTS, SpeechPriority, SpeechMessage
from src.utils.logger import get_logger

logger = get_logger(__name__)


class Pyttsx3Engine(BaseTTS):
    """
    pyttsx3-based Text-to-Speech engine.
    
    This engine uses system TTS backends:
    - Windows: SAPI5
    - macOS: NSSpeechSynthesizer
    - Linux: eSpeak
    """
    
    def __init__(self, config=None):
        """
        Initialize pyttsx3 engine.
        
        Args:
            config: TTS configuration
        """
        super().__init__(config)
        self._engine: Optional[pyttsx3.Engine] = None
        self._voices: List[Dict] = []
        self._stop_flag = False
        
        logger.info("pyttsx3 TTS Engine created")
    
    def initialize(self) -> bool:
        """
        Initialize the pyttsx3 engine.
        
        Returns:
            True if successful
        """
        try:
            # Create engine instance
            self._engine = pyttsx3.init()
            
            # Get available voices
            self._voices = self._get_voice_list()
            logger.info(f"Found {len(self._voices)} voices")
            
            # Apply configuration
            if self._config:
                self._rate = self._config.rate
                self._volume = self._config.volume
                
                # Try to set preferred voice
                if self._config.voice_id:
                    self.set_voice(self._config.voice_id)
                else:
                    self._select_default_voice()
                
                # Set rate and volume
                self._engine.setProperty('rate', self._rate)
                self._engine.setProperty('volume', self._volume)
            
            # Register event handlers
            self._engine.connect('started-word', self._on_word_start)
            self._engine.connect('finished-utterance', self._on_utterance_end)
            self._engine.connect('error', self._on_error)
            
            self._is_initialized = True
            logger.info("pyttsx3 engine initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize pyttsx3: {e}")
            return False
    
    def _get_voice_list(self) -> List[Dict]:
        """Get list of available voices with details."""
        voices = []
        try:
            for voice in self._engine.getProperty('voices'):
                voices.append({
                    'id': voice.id,
                    'name': voice.name,
                    'languages': voice.languages if hasattr(voice, 'languages') else [],
                    'gender': voice.gender if hasattr(voice, 'gender') else 'unknown'
                })
        except Exception as e:
            logger.error(f"Error getting voices: {e}")
        return voices
    
    def _select_default_voice(self) -> None:
        """Select a suitable default voice."""
        if not self._voices:
            return
        
        # Try to find a female English voice
        for voice in self._voices:
            name_lower = voice['name'].lower()
            if 'female' in name_lower or 'zira' in name_lower or 'samantha' in name_lower:
                self._engine.setProperty('voice', voice['id'])
                logger.info(f"Selected voice: {voice['name']}")
                return
        
        # Try to find any English voice
        for voice in self._voices:
            if 'english' in voice['name'].lower() or 'en' in str(voice.get('languages', '')).lower():
                self._engine.setProperty('voice', voice['id'])
                logger.info(f"Selected voice: {voice['name']}")
                return
        
        # Use first available
        self._engine.setProperty('voice', self._voices[0]['id'])
        logger.info(f"Selected default voice: {self._voices[0]['name']}")
    
    def _speak_text(
        self,
        text: str,
        rate: Optional[int] = None,
        volume: Optional[float] = None
    ) -> bool:
        """
        Speak text using pyttsx3.
        
        Args:
            text: Text to speak
            rate: Rate override
            volume: Volume override
        
        Returns:
            True if successful
        """
        if not self._engine:
            return False
        
        try:
            self._stop_flag = False
            
            # Apply overrides
            current_rate = rate if rate else self._rate
            current_volume = volume if volume else self._volume
            
            self._engine.setProperty('rate', current_rate)
            self._engine.setProperty('volume', current_volume)
            
            # Speak
            self._engine.say(text)
            self._engine.runAndWait()
            
            return not self._stop_flag
            
        except Exception as e:
            logger.error(f"pyttsx3 speak error: {e}")
            return False
    
    def _should_stop_speaking(self) -> None:
        """Stop current speech."""
        self._stop_flag = True
        if self._engine:
            try:
                self._engine.stop()
            except:
                pass
    
    def get_available_voices(self) -> List[Dict]:
        """Get list of available voices."""
        return self._voices
    
    def set_voice(self, voice_id: str) -> bool:
        """
        Set the active voice.
        
        Args:
            voice_id: Voice identifier
        
        Returns:
            True if successful
        """
        if not self._engine:
            return False
        
        try:
            # Check if voice exists
            for voice in self._voices:
                if voice['id'] == voice_id or voice_id in voice['id']:
                    self._engine.setProperty('voice', voice['id'])
                    self._voice_id = voice['id']
                    logger.info(f"Voice set to: {voice['name']}")
                    return True
            
            logger.warning(f"Voice not found: {voice_id}")
            return False
            
        except Exception as e:
            logger.error(f"Error setting voice: {e}")
            return False
    
    def set_rate(self, rate: int) -> None:
        """
        Set speech rate.
        
        Args:
            rate: Words per minute (50-400)
        """
        self._rate = max(50, min(400, rate))
        if self._engine:
            self._engine.setProperty('rate', self._rate)
    
    def set_volume(self, volume: float) -> None:
        """
        Set speech volume.
        
        Args:
            volume: Volume level (0.0-1.0)
        """
        self._volume = max(0.0, min(1.0, volume))
        if self._engine:
            self._engine.setProperty('volume', self._volume)
    
    # Event handlers
    def _on_word_start(self, name, location, length):
        """Handle word start event."""
        pass  # Can be used for word highlighting
    
    def _on_utterance_end(self, name, completed):
        """Handle utterance end event."""
        pass
    
    def _on_error(self, name, exception):
        """Handle error event."""
        logger.error(f"pyttsx3 error: {exception}")
        self._stats.errors += 1
    
    def cleanup(self) -> None:
        """Clean up engine resources."""
        if self._engine:
            try:
                self._engine.stop()
            except:
                pass
        self._is_initialized = False