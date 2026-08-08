"""
===========================================
Ollama Local AI Agent
===========================================
100% Free, Offline, Unlimited AI running locally.
"""

import ollama
from typing import Optional
from .base_chatbot import BaseChatbot
from src.utils.logger import get_logger

logger = get_logger(__name__)

NAV_SYSTEM_PROMPT = """
You are an AI assistant built into a smart navigation device for a visually impaired user.
Your primary goal is to provide FAST, CONCISE, and SAFE responses.

RULES:
1. Be extremely brief. Do not give long explanations. 1-2 sentences max.
2. NEVER use visual phrases like "As you can see", "Look at", "In the image".
3. If asked about surroundings, rely on the context provided to you (if any).
4. Prioritize safety. If they ask to cross a street, remind them to listen for traffic.
5. Use clear, simple language.
"""

class OllamaAgent(BaseChatbot):
    def __init__(self, config=None):
        super().__init__(config)
        # self.model_name = 'llama3.2:3b'
        self.model_name = 'phi3:mini'

    def initialize(self) -> bool:
        try:
            # Simply check if the Ollama background app is running
            # We don't need to strictly check the model list here
            ollama.list()
            
            self._is_initialized = True
            logger.info(f"Ollama Local AI initialized (Model: {self.model_name}).")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize Ollama. Is it running in your system tray? Error: {e}")
            return False

    def chat(self, user_message: str) -> Optional[str]:
        if not self._is_initialized or not user_message:
            return None

        try:
            # Format history for Ollama
            messages = [{'role': 'system', 'content': NAV_SYSTEM_PROMPT}]
            
            for i in range(0, len(self._history), 2):
                if i < len(self._history):
                    messages.append({'role': 'user', 'content': self._history[i]})
                if i + 1 < len(self._history):
                    messages.append({'role': 'assistant', 'content': self._history[i+1]})
            
            # Add current message
            messages.append({'role': 'user', 'content': user_message})
            
            # Send to local Ollama (NO INTERNET NEEDED!)
            response = ollama.chat(model=self.model_name, messages=messages)
            
            ai_reply = response['message']['content'].strip()
            
            # Update history
            self._history.append(user_message)
            self._history.append(ai_reply)
            if len(self._history) > 20:
                self._history = self._history[-20:]
            
            logger.info(f"AI Reply: '{ai_reply}'")
            return ai_reply
            
        except Exception as e:
            error_str = str(e)
            # If the model isn't downloaded yet, tell the user
            if "not found" in error_str.lower() or "pull" in error_str.lower():
                logger.error(f"Model missing. Please open CMD and run: ollama pull {self.model_name}")
                return f"Sorry, I need to download my brain first. Open your command prompt and type: ollama pull {self.model_name}"
            
            logger.error(f"Ollama Chat Error: {e}")
            return "I'm sorry, my local brain had a small error."