"""
===========================================
TTS Module Tests
===========================================
"""

import pytest
import sys
import time
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.tts import (
    SpeechMessage,
    SpeechPriority,
    TTSStats
)


class TestSpeechMessage:
    """Tests for SpeechMessage class."""
    
    def test_create_message(self):
        msg = SpeechMessage(
            text="Hello world",
            priority=SpeechPriority.NORMAL
        )
        assert msg.text == "Hello world"
        assert msg.priority == SpeechPriority.NORMAL
        assert msg.is_danger == False
    
    def test_danger_message(self):
        msg = SpeechMessage(
            text="Warning! Car ahead!",
            priority=SpeechPriority.DANGER,
            is_danger=True
        )
        assert msg.is_danger == True
        assert msg.priority == SpeechPriority.DANGER
    
    def test_message_comparison(self):
        msg_low = SpeechMessage(text="Low", priority=SpeechPriority.LOW)
        msg_high = SpeechMessage(text="High", priority=SpeechPriority.HIGH)
        
        # Lower priority should be "less than" higher priority
        assert msg_low < msg_high
    
    def test_message_repr(self):
        msg = SpeechMessage(text="This is a test message", priority=SpeechPriority.NORMAL)
        repr_str = repr(msg)
        assert "This is a test message" in repr_str
        assert "NORMAL" in repr_str


class TestSpeechPriority:
    """Tests for SpeechPriority enum."""
    
    def test_priority_order(self):
        assert SpeechPriority.LOW.value < SpeechPriority.NORMAL.value
        assert SpeechPriority.NORMAL.value < SpeechPriority.HIGH.value
        assert SpeechPriority.HIGH.value < SpeechPriority.DANGER.value
    
    def test_priority_values(self):
        assert SpeechPriority.LOW.value == 1
        assert SpeechPriority.NORMAL.value == 2
        assert SpeechPriority.HIGH.value == 3
        assert SpeechPriority.DANGER.value == 4


class TestTTSStats:
    """Tests for TTSStats class."""
    
    def test_initial_stats(self):
        stats = TTSStats()
        assert stats.total_messages == 0
        assert stats.total_characters == 0
        assert stats.cache_hits == 0
        assert stats.errors == 0
    
    def test_update_stats(self):
        stats = TTSStats()
        stats.total_messages += 1
        stats.total_characters += 10
        stats.cache_hits += 1
        
        assert stats.total_messages == 1
        assert stats.total_characters == 10
        assert stats.cache_hits == 1


class TestPyttsx3Engine:
    """Tests for pyttsx3 engine (requires pyttsx3 installed)."""
    
    @pytest.fixture(scope="class")
    def engine(self):
        """Create engine instance for testing."""
        try:
            from src.tts import Pyttsx3Engine
            from config.settings import TTSConfig
            
            config = TTSConfig(rate=150, volume=0.5)
            engine = Pyttsx3Engine(config=config)
            if engine.initialize():
                yield engine
                engine.cleanup()
            else:
                pytest.skip("pyttsx3 initialization failed")
        except ImportError:
            pytest.skip("pyttsx3 not installed")
    
    def test_engine_initialized(self, engine):
        assert engine.is_initialized == True
    
    def test_get_voices(self, engine):
        voices = engine.get_available_voices()
        assert isinstance(voices, list)
        assert len(voices) > 0
    
    def test_set_rate(self, engine):
        engine.set_rate(200)
        assert engine._rate == 200
    
    def test_set_volume(self, engine):
        engine.set_volume(0.8)
        assert engine._volume == 0.8
    
    def test_rate_bounds(self, engine):
        engine.set_rate(10)  # Below min
        assert engine._rate == 50  # Should clamp to min
        
        engine.set_rate(500)  # Above max
        assert engine._rate == 400  # Should clamp to max


class TestEdgeTTSEngine:
    """Tests for Edge TTS engine (requires edge-tts and pygame installed)."""
    
    @pytest.fixture(scope="class")
    def engine(self):
        """Create engine instance for testing."""
        try:
            from src.tts import EdgeTTSEngine
            from config.settings import TTSConfig
            
            config = TTSConfig(rate=150, volume=0.5)
            engine = EdgeTTSEngine(config=config)
            if engine.initialize():
                yield engine
                engine.cleanup()
            else:
                pytest.skip("Edge TTS initialization failed")
        except ImportError as e:
            pytest.skip(f"Missing dependency: {e}")
    
    def test_engine_initialized(self, engine):
        assert engine.is_initialized == True
    
    def test_get_voices(self, engine):
        voices = engine.get_available_voices()
        assert isinstance(voices, list)
        # Should have many voices available
        assert len(voices) > 50


if __name__ == "__main__":
    pytest.main([__file__, "-v"])