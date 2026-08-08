"""
===========================================
Edge TTS Engine Implementation (Fixed)
===========================================
"""

import asyncio
import tempfile
import time
from typing import Optional, List, Dict
from pathlib import Path
import pygame
import edge_tts

from .base_tts import BaseTTS, SpeechPriority
from src.utils.logger import get_logger

logger = get_logger(__name__)

EDGE_VOICES = {
    "en-US-Female-1": "en-US-JennyNeural",
    "en-US-Female-2": "en-US-AriaNeural",
    "en-US-Male-1": "en-US-GuyNeural",
    "en-US-Male-2": "en-US-DavisNeural",
}


class EdgeTTSEngine(BaseTTS):
    """Microsoft Edge TTS engine."""
    
    def __init__(self, config=None):
        super().__init__(config)
        self._voice = "en-US-JennyNeural"
        self._temp_dir = Path(tempfile.gettempdir()) / "smart_nav_tts"
        self._temp_dir.mkdir(exist_ok=True)
        self._pygame_initialized = False
        self._stop_flag = False
        
        logger.info("Edge TTS Engine created")
    
    def initialize(self) -> bool:
        try:
            pygame.mixer.init(frequency=24000, size=-16, channels=1, buffer=2048)
            self._pygame_initialized = True
            
            if self._config:
                self._rate = self._config.rate
                self._volume = self._config.volume
                
                if self._config.voice_id:
                    self._voice = self._config.voice_id
                elif self._config.gender.lower() == "male":
                    self._voice = EDGE_VOICES.get("en-US-Male-1", "en-US-GuyNeural")
                else:
                    self._voice = EDGE_VOICES.get("en-US-Female-1", "en-US-JennyNeural")
            
            self._voices = self._get_voice_list()
            self._is_initialized = True
            logger.info(f"Edge TTS initialized with voice: {self._voice}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize Edge TTS: {e}")
            return False
    
    async def _get_voices_async(self) -> List[Dict]:
        voices = []
        try:
            voices_list = await edge_tts.list_voices()
            for v in voices_list:
                voices.append({
                    'id': v['ShortName'],
                    'name': v['FriendlyName'],
                    'locale': v['Locale'],
                    'gender': v['Gender']
                })
        except Exception as e:
            logger.error(f"Error listing voices: {e}")
        return voices
    
    def _get_voice_list(self) -> List[Dict]:
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                voices = loop.run_until_complete(self._get_voices_async())
            finally:
                # FIX: Properly close the loop to prevent Windows RuntimeError
                loop.run_until_complete(loop.shutdown_asyncgens())
                loop.close()
            return voices
        except Exception as e:
            logger.error(f"Error getting voices: {e}")
            return []
    
    async def _synthesize_async(self, text: str, output_path: Path, rate: Optional[str] = None, volume: Optional[str] = None) -> bool:
        try:
            kwargs = {"text": text, "voice": self._voice}
            if rate is not None:
                kwargs["rate"] = rate
            if volume is not None:
                kwargs["volume"] = volume
                
            communicate = edge_tts.Communicate(**kwargs)
            await communicate.save(str(output_path))
            return True
        except Exception as e:
            logger.error(f"Synthesis error: {e}")
            return False
    
    def _speak_text(self, text: str, rate: Optional[int] = None, volume: Optional[float] = None) -> bool:
        if not self._is_initialized:
            return False
        
        try:
            rate_str = None
            if rate is not None:
                rate_diff = rate - 180  
                rate_str = f"+{rate_diff}%" if rate_diff >= 0 else f"{rate_diff}%"
            
            vol_str = None
            if volume is not None:
                vol_diff = int((volume - 0.5) * 100)
                vol_str = f"+{vol_diff}%" if vol_diff >= 0 else f"{vol_diff}%"
            
            temp_file = self._temp_dir / f"tts_{int(time.time() * 1000)}.mp3"
            
            self._stop_flag = False
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                success = loop.run_until_complete(
                    self._synthesize_async(text, temp_file, rate_str, vol_str)
                )
            finally:
                # FIX: Properly close the loop to prevent Windows RuntimeError
                loop.run_until_complete(loop.shutdown_asyncgens())
                loop.close()
            
            if not success:
                return False
            
            self._play_audio_file(temp_file)
            self._add_to_cache(text, temp_file)
            
            if not self._config or not self._config.enable_cache:
                try:
                    temp_file.unlink()
                except:
                    pass
            
            return True
            
        except Exception as e:
            logger.error(f"Edge TTS speak error: {e}")
            return False
    
    def _play_audio_file(self, file_path: Path) -> None:
        if not self._pygame_initialized:
            return
        try:
            pygame.mixer.music.load(str(file_path))
            pygame.mixer.music.play()
            
            while pygame.mixer.music.get_busy() and not self._stop_flag:
                time.sleep(0.05)
            
            pygame.mixer.music.stop()
            pygame.mixer.music.unload()
        except Exception as e:
            logger.error(f"Audio playback error: {e}")
    
    def _play_cached_audio(self, audio_data) -> None:
        if isinstance(audio_data, Path) and audio_data.exists():
            self._play_audio_file(audio_data)
    
    def _should_stop_speaking(self) -> None:
        self._stop_flag = True
        if self._pygame_initialized:
            try:
                pygame.mixer.music.stop()
            except:
                pass
    
    def get_available_voices(self) -> List[Dict]:
        return self._voices
    
    def set_voice(self, voice_id: str) -> bool:
        if voice_id in EDGE_VOICES:
            self._voice = EDGE_VOICES[voice_id]
            logger.info(f"Voice set to: {self._voice}")
            return True
        
        for v in self._voices:
            if voice_id.lower() in v['id'].lower() or voice_id.lower() in v['name'].lower():
                self._voice = v['id']
                logger.info(f"Voice set to: {v['name']}")
                return True
        
        logger.warning(f"Voice not found: {voice_id}")
        return False
    
    def cleanup(self) -> None:
        self.stop()
        if self._pygame_initialized:
            try:
                pygame.mixer.quit()
            except:
                pass
        try:
            for f in self._temp_dir.glob("*.mp3"):
                f.unlink()
        except:
            pass
        self._is_initialized = False