# """
# ===========================================
# Whisper STT Engine
# ===========================================
# Uses OpenAI's Whisper for highly accurate, noise-resistant speech-to-text.
# """

# import speech_recognition as sr
# from typing import Optional

# # ADD THIS MISSING IMPORT:
# from .base_stt import BaseSTT

# from src.utils.logger import get_logger

# logger = get_logger(__name__)

# class WhisperEngine(BaseSTT):
#     def __init__(self, config=None):
#         super().__init__(config)
#         self.recognizer = sr.Recognizer()
#         self.microphone = None
        
#         # Tuning for noisy environments (Noise Cancellation)
#         self.recognizer.energy_threshold = 300     # Ignore background hum
#         self.recognizer.dynamic_energy_threshold = True
#         self.recognizer.pause_threshold = 0.8      # Wait 0.8s of silence to finalize sentence

#     def initialize(self) -> bool:
#         try:
#             self.microphone = sr.Microphone()
            
#             # Calibrate to ambient room noise for automatic noise cancellation
#             logger.info("Calibrating microphone for background noise... (Stay quiet for 1 second)")
#             with self.microphone as source:
#                 self.recognizer.adjust_for_ambient_noise(source, duration=1)
#             logger.info(f"Microphone calibrated. Energy threshold set to: {self.recognizer.energy_threshold}")
            
#             self._is_initialized = True
#             return True
#         except Exception as e:
#             logger.error(f"Failed to initialize microphone: {e}")
#             return False

#     def listen(self, timeout: int = 5, phrase_time_limit: int = 10) -> Optional[str]:
#         if not self._is_initialized:
#             logger.error("STT not initialized")
#             return None

#         try:
#             with self.microphone as source:
#                 logger.debug("Listening for speech...")
#                 # Listen until timeout or silence
#                 audio = self.recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
            
#             logger.debug("Processing audio...")
#             # Use Whisper (works offline, excellent noise handling)
#             text = self.recognizer.recognize_whisper(audio, model="base", language="english")
#             logger.info(f"User said: '{text}'")
#             return text.strip()
            
#         except sr.WaitTimeoutError:
#             logger.debug("No speech detected (Timeout)")
#             return None
#         except sr.UnknownValueError:
#             logger.debug("Audio not clear enough to transcribe")
#             return None
#         except Exception as e:
#             logger.error(f"STT Error: {e}")
#             return None

#     def cleanup(self) -> None:
#         super().cleanup()





"""
===========================================
Google Cloud STT Engine
===========================================
Uses Google's free web speech API. Fast, accurate, no large downloads.
"""

import speech_recognition as sr
from typing import Optional
from .base_stt import BaseSTT
from src.utils.logger import get_logger

logger = get_logger(__name__)

class WhisperEngine(BaseSTT):
    def __init__(self, config=None):
        super().__init__(config)
        self.recognizer = sr.Recognizer()
        self.microphone = None
        
        # Tuning for noisy environments
        self.recognizer.energy_threshold = 300
        self.recognizer.dynamic_energy_threshold = True
        self.recognizer.pause_threshold = 1.5      # Wait 1.5s of silence to finalize sentence (prevents cut-offs)

    def initialize(self) -> bool:
        try:
            self.microphone = sr.Microphone()
            
            logger.info("Calibrating microphone for background noise... (Stay quiet for 1 second)")
            with self.microphone as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=1)
            logger.info(f"Microphone calibrated. Energy threshold set to: {self.recognizer.energy_threshold}")
            
            self._is_initialized = True
            return True
        except Exception as e:
            logger.error(f"Failed to initialize microphone: {e}")
            return False

    def listen(self, timeout: int = 5, phrase_time_limit: int = 10) -> Optional[str]:
        if not self._is_initialized:
            logger.error("STT not initialized")
            return None

        try:
            with self.microphone as source:
                logger.debug("Listening for speech...")
                audio = self.recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
            
            logger.debug("Processing audio via Google Speech API...")
            # Use Google's free cloud API (No massive downloads required!)
            text = self.recognizer.recognize_google(audio)
            logger.debug(f"User said: '{text}'")
            return text.strip()
            
        except sr.WaitTimeoutError:
            logger.debug("No speech detected (Timeout)")
            return None
        except sr.UnknownValueError:
            logger.debug("Audio not clear enough to transcribe")
            return None
        except Exception as e:
            logger.debug(f"STT Error: {e}")
            return None

    def cleanup(self) -> None:
        super().cleanup()