"""
===========================================
Google Gemini AI Agent (New SDK)
===========================================
Uses the latest google-genai package for fast AI responses.
"""

import os
from typing import Optional
from google import genai
from google.genai import types

# FIX: Import BaseChatbot
from .base_chatbot import BaseChatbot

from src.utils.logger import get_logger

logger = get_logger(__name__)

# System instructions tailored for a blind navigation assistant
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

class GeminiAgent(BaseChatbot):
    def __init__(self, config=None):
        super().__init__(config)
        self.client = None
        # self.model_name = 'gemini-2.0-flash'
        self.model_name = 'gemini-1.5-flash-latest'

    def initialize(self) -> bool:
        try:
            # Load API key from .env file
            from dotenv import load_dotenv
            load_dotenv()
            
            api_key = os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("GOOGLE_API_KEY not found in .env file")
            
            # Initialize new Google GenAI Client
            self.client = genai.Client(api_key=api_key)
            
            self._is_initialized = True
            logger.info(f"Gemini AI Agent initialized (Model: {self.model_name}).")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize Gemini: {e}")
            return False

    def chat(self, user_message: str) -> Optional[str]:
        if not self._is_initialized or not user_message or not self.client:
            return None

        try:
            # Send to Gemini with history for context
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=self._history + [user_message],
                config=types.GenerateContentConfig(
                    system_instruction=NAV_SYSTEM_PROMPT
                )
            )
            
            ai_reply = response.text.strip()
            
            # Update history manually for the new SDK format
            self._history.append(user_message)
            self._history.append(ai_reply)
            
            # Keep history from getting too large (limit to last 10 exchanges)
            if len(self._history) > 20:
                self._history = self._history[-20:]
            
            logger.info(f"AI Reply: '{ai_reply}'")
            return ai_reply
            
        except Exception as e:
            logger.error(f"Gemini Chat Error: {e}")
            return "I'm sorry, I lost connection to my brain. Please try again."