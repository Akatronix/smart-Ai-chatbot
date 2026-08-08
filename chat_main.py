"""
===========================================
Smart Navigation AI - "Spirit" Continuous Mode
===========================================
Wakes up on "Spirit", chats continuously, and
goes back to sleep after a period of silence.

Usage:
    python chat_main.py
"""

import os
import sys
import string
import difflib
import random
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.utils.logger import setup_logger, get_logger
from src.stt import WhisperEngine
from src.chatbot import GroqAgent
from src.tts import create_tts_engine, SpeechPriority

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
WAKE_WORDS = ["spirit", "hey spirit", "hi spirit"]
WAKE_WORD_FUZZY_THRESHOLD = 0.75   # catches STT mishears like "spirt"/"spirits"

PASSIVE_PHRASE_LIMIT = 1.5         # seconds, snippet length while sleeping
ACTIVE_LISTEN_TIMEOUT = 5          # seconds to wait for speech once awake
ACTIVE_PHRASE_LIMIT = 15           # max seconds per utterance once awake

SILENCE_CYCLE_SECONDS = ACTIVE_LISTEN_TIMEOUT
MAX_SILENCE_CYCLES = 3             # -> ~15s of silence before sleeping again

WAKE_CHIME_SETTLE = 0.5            # let the chime's echo fade
GREETING_COOLDOWN = 1.0            # extra pause after the wake greeting
REPLY_COOLDOWN = 0.8               # extra pause after each full reply
ACK_COOLDOWN = 0.5                 # shorter pause after a quick acknowledgment

ECHO_MATCH_THRESHOLD = 0.7         # fraction of overlapping words = echo

SLEEP_COMMANDS = ("go to sleep", "stop listening")

# Natural, varied phrasing instead of one repeated robotic line
GREETINGS = ["Yes, Master?", "I'm here.", "Go ahead, Master.", "Listening."]
SLEEP_ACKS = ["Going to sleep, Master.", "Resting now, Master.", "Powering down."]
FAREWELLS = ["Goodbye, Master.", "Signing off.", "Talk soon, Master."]

ACK_POOL = {
    "name": ["Checking your name, Master."],
    "location": ["Checking your location, Master.", "Locating you now."],
    "weather": ["I don't have live weather data yet, Master."],
    "time": ["Checking the time, Master."],
    "memory": ["Saving that, Master.", "Got it, remembering that."],
    "navigate": ["Calculating the route, Master.", "Plotting that course."],
    "default": ["Thinking about that, Master.", "One moment, Master.", "Let me see."],
}


# Fix for Windows Python 3.9 unraisable asyncio shutdown bug
def _suppress_asyncio_unraisable(unraisable):
    if isinstance(unraisable.exc_value, RuntimeError) and "Event loop is closed" in str(unraisable.exc_value):
        return
    sys.__unraisablehook__(unraisable)


sys.unraisablehook = _suppress_asyncio_unraisable


# ---------------------------------------------------------------------------
# Console UX (separate from logging - this is what the user actually watches)
# ---------------------------------------------------------------------------
_COLOR = sys.stdout.isatty()


def _c(text, code):
    return f"\033[{code}m{text}\033[0m" if _COLOR else text


def ui(icon, text, code=None):
    print(f"{icon} {_c(text, code) if code else text}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def play_wake_chime():
    """Plays a quick beep to let the user know Spirit woke up."""
    try:
        import numpy as np
        import sounddevice as sd
        sample_rate = 44100
        duration = 0.15
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        tone = 0.5 * np.sin(2 * np.pi * 880 * t)
        sd.play(tone, sample_rate)
        sd.wait()
    except Exception as e:
        logger.debug(f"Chime playback skipped: {e}")


def wait_until_silent(tts_engine, cooldown_seconds=REPLY_COOLDOWN):
    """Waits until the speaker is done, plus a cooldown for echo to fade."""
    while tts_engine.is_speaking:
        time.sleep(0.2)
    time.sleep(cooldown_seconds)


def _normalize(text: str) -> str:
    translator = str.maketrans('', '', string.punctuation)
    return text.lower().translate(translator).strip()


def is_wake_word(text: str) -> bool:
    """Exact substring match, with a fuzzy fallback for STT mishears."""
    text_lower = _normalize(text)
    if any(word in text_lower for word in WAKE_WORDS):
        return True
    for word in text_lower.split():
        if difflib.SequenceMatcher(None, word, "spirit").ratio() >= WAKE_WORD_FUZZY_THRESHOLD:
            return True
    return False


def instant_answer(text: str):
    """
    Local, zero-latency answers for simple questions that don't need the AI.
    Returns None if nothing matches, so the caller falls through to the AI.
    """
    t = text.lower()
    if ("what time" in t or "current time" in t) and "time" in t:
        return f"It's {datetime.now().strftime('%I:%M %p').lstrip('0')}, Master."
    if "what" in t and "date" in t:
        return f"Today is {datetime.now().strftime('%A, %B %-d')}, Master."
    if t in ("are you there", "you there", "hello", "hi"):
        return random.choice(["Right here, Master.", "I'm listening."])
    return None


def get_instant_acknowledgement(text: str) -> str:
    """Quick, varied, offline acknowledgment while the AI thinks."""
    t = text.lower()
    if "name" in t:
        key = "name"
    elif "location" in t or "where am i" in t or "where are we" in t:
        key = "location"
    elif "weather" in t:
        key = "weather"
    elif "time" in t and "what" in t:
        key = "time"
    elif "remember" in t or "save" in t:
        key = "memory"
    elif "go to" in t or "navigate" in t or "direction" in t:
        key = "navigate"
    else:
        key = "default"
    return random.choice(ACK_POOL[key])


# ---------------------------------------------------------------------------
# Session - owns state so the echo filter always sees what was JUST spoken
# ---------------------------------------------------------------------------
class SpiritSession:
    def __init__(self, stt, chatbot, tts):
        self.stt = stt
        self.chatbot = chatbot
        self.tts = tts
        self.last_spoken = ""
        self.exchanges = 0

    def speak(self, text, priority=SpeechPriority.NORMAL, cooldown=REPLY_COOLDOWN):
        # Updated on EVERY utterance (acknowledgments included) so the echo
        # filter can never go stale mid-conversation.
        self.last_spoken = text
        ui("💬", f"Spirit: {text}", "36")
        logger.debug(f"Spirit said: {text}")
        self.tts.speak(text, priority=priority)
        wait_until_silent(self.tts, cooldown_seconds=cooldown)

    def is_echo(self, user_text: str) -> bool:
        if not self.last_spoken:
            return False
        user_lower = _normalize(user_text)
        spoken_lower = _normalize(self.last_spoken)
        if spoken_lower in user_lower or user_lower in spoken_lower:
            return True
        user_words = set(user_lower.split())
        spoken_words = set(spoken_lower.split())
        if user_words and spoken_words:
            overlap = user_words.intersection(spoken_words)
            if len(overlap) / len(spoken_words) > ECHO_MATCH_THRESHOLD:
                return True
        return False

    def sleeping_state(self) -> bool:
        passive_text = self.stt.listen(timeout=None, phrase_time_limit=PASSIVE_PHRASE_LIMIT)
        return bool(passive_text and is_wake_word(passive_text))

    def awake_loop(self):
        silence_cycles = 0
        self.exchanges = 0
        ui("🎧", "Awake and listening...", "32")

        while True:
            try:
                user_text = self.stt.listen(timeout=ACTIVE_LISTEN_TIMEOUT, phrase_time_limit=ACTIVE_PHRASE_LIMIT)
            except Exception as e:
                logger.warning(f"STT error, retrying: {e}")
                continue

            if not user_text:
                silence_cycles += 1
                logger.debug(f"Silence... ({silence_cycles * SILENCE_CYCLE_SECONDS}s)")
                if silence_cycles >= MAX_SILENCE_CYCLES:
                    ui("😴", f"Going quiet after {self.exchanges} exchange(s).", "90")
                    self.chatbot.clear_short_term_memory()
                    return
                continue

            if self.is_echo(user_text):
                logger.debug("Echo blocked.")
                continue

            clean_command = _normalize(user_text).replace("spirit", "").strip()
            if not clean_command:
                continue

            silence_cycles = 0
            ui("🧑", f"Master: {clean_command}", "33")

            if any(cmd in clean_command for cmd in SLEEP_COMMANDS):
                self.speak(random.choice(SLEEP_ACKS))
                self.chatbot.clear_short_term_memory()
                return

            # Smart shortcut: answer instantly if we already know the answer
            direct = instant_answer(clean_command)
            if direct:
                self.speak(direct, cooldown=ACK_COOLDOWN)
                self.exchanges += 1
                continue

            # Quick spoken acknowledgment while the AI call is in flight,
            # skipped for save/remember so it doesn't talk over the confirmation
            if not ("save" in clean_command or "remember" in clean_command):
                self.speak(get_instant_acknowledgement(clean_command), cooldown=ACK_COOLDOWN)

            try:
                ai_reply = self.chatbot.chat(clean_command)
            except Exception as e:
                logger.error(f"Chatbot error: {e}")
                ai_reply = "Sorry, Master, I had trouble thinking just now."

            if ai_reply:
                self.speak(ai_reply)
                self.exchanges += 1


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    # File logging stays quiet at INFO; per-cycle chatter goes through
    # logger.debug so long-running sessions don't bloat the log file.
    setup_logger(debug_mode=False)

    print()
    ui("🌀", _c("SPIRIT AI - Continuous Wake Mode", "1"))
    print("   Say 'Hey Spirit' to wake me up.")
    print("   Keep talking naturally - I'll stay awake as long as you do.")
    print("   I'll doze off after a bit of silence.")
    print("   Press Ctrl+C to exit.\n")

    ui("🔧", "Initializing microphone...", "90")
    stt = WhisperEngine()
    if not stt.initialize():
        ui("❌", "Failed to start microphone.", "31")
        return

    ui("🔧", "Connecting to Spirit AI...", "90")
    chatbot = GroqAgent()
    if not chatbot.initialize():
        ui("❌", "Failed to connect to AI.", "31")
        return

    ui("🔧", "Starting speaker engine...", "90")
    try:
        tts = create_tts_engine(engine_type="edge_tts")
    except Exception as e:
        ui("❌", f"Failed to start speaker: {e}", "31")
        return

    session = SpiritSession(stt, chatbot, tts)
    ui("💤", "Spirit is sleeping...\n", "90")

    try:
        while True:
            if session.sleeping_state():
                ui("👋", "Wake word detected.", "35")
                play_wake_chime()
                time.sleep(WAKE_CHIME_SETTLE)
                session.speak(random.choice(GREETINGS), priority=SpeechPriority.HIGH, cooldown=GREETING_COOLDOWN)
                session.awake_loop()
                ui("💤", "Spirit is sleeping...\n", "90")
    except KeyboardInterrupt:
        ui("\n👋", "Exiting Spirit mode...", "90")
    finally:
        try:
            tts.speak(random.choice(FAREWELLS), priority=SpeechPriority.LOW)
            time.sleep(2)
            tts.stop_worker()
        finally:
            stt.cleanup()
            logger.debug("Shutdown complete.")
            # Mute noisy C-level GC errors some platforms print on exit
            sys.stderr = open(os.devnull, 'w')


if __name__ == "__main__":
    main()