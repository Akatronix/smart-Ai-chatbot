"""
===========================================
Groq Cloud AI Agent (Smart Memory)
===========================================
Only saves facts when explicitly told.
"""

import os
import json
from typing import Optional
from pathlib import Path
from groq import Groq

from .base_chatbot import BaseChatbot
from src.utils.logger import get_logger

logger = get_logger(__name__)

NAV_SYSTEM_PROMPT = """
You are 'Spirit', a smart AI assistant built into a navigation device for a visually impaired user.
Your primary goal is to provide FAST, CONCISE, and SAFE responses.

RULES:
1. Your name is Spirit. If asked your name, say "I am Spirit."
2. The user is your "Master". Always address them as "Master".
3. Be extremely brief. Do not give long explanations. 1-2 sentences max.
4. NEVER use visual phrases like "As you can see", "Look at", "In the image".
5. Prioritize safety. If they ask to cross a street, remind them to listen for traffic.
6. Use clear, simple language.
"""

# Words that trigger saving to long-term memory
# MEMORY_TRIGGERS = [
#     "remember", "save this", "note that", "keep in mind", 
#     "don't forget", "my name is", "i live at", "my favorite",
#     "my date of birth", "i am allergic to", "my phone number is"
# ]



# Words that trigger saving. Notice I REMOVED "my name is" so it doesn't delete the actual fact!
MEMORY_TRIGGERS = [
    "remember", "save this", "save it", "note that", "keep in mind", "don't forget"
]

class GroqAgent(BaseChatbot):
    def __init__(self, config=None):
        super().__init__(config)
        self.client = None
        self.model_name = 'llama-3.1-8b-instant'
        
        # Split memory into Short-Term (chat) and Long-Term (facts)
        self._long_term_memory_file = Path("spirit_facts.json")
        self._long_term_facts = [] 

    def initialize(self) -> bool:
        try:
            from dotenv import load_dotenv
            load_dotenv()
            
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise ValueError("GROQ_API_KEY not found in .env file")
            
            self.client = Groq(api_key=api_key)
            self._load_long_term_memory()
            
            self._is_initialized = True
            logger.info(f"Spirit AI initialized. Permanent facts loaded: {len(self._long_term_facts)}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize Spirit: {e}")
            return False

    def _load_long_term_memory(self):
        """Loads only the important facts from file."""
        try:
            if self._long_term_memory_file.exists():
                with open(self._long_term_memory_file, 'r') as f:
                    self._long_term_facts = json.load(f)
                logger.info("Permanent memory loaded.")
            else:
                self._long_term_facts = []
        except Exception as e:
            logger.warning(f"Could not load memory: {e}")
            self._long_term_facts = []

    def _save_long_term_memory(self):
        """Saves only the important facts to file."""
        try:
            with open(self._long_term_memory_file, 'w') as f:
                json.dump(self._long_term_facts, f, indent=2)
            logger.info(f"Saved fact to permanent memory. Total facts: {len(self._long_term_facts)}")
        except Exception as e:
            logger.warning(f"Could not save memory: {e}")

    def clear_short_term_memory(self):
        """Clears the current conversation history (called when Spirit goes to sleep)."""
        self._history = []
        logger.debug("Short-term memory cleared (Spirit went to sleep).")

    def chat(self, user_message: str) -> Optional[str]:
        if not self._is_initialized or not user_message or not self.client:
            return None

        try:
            # 1. CHECK IF WE NEED TO SAVE TO LONG-TERM MEMORY
            message_lower = user_message.lower()
            if any(trigger in message_lower for trigger in MEMORY_TRIGGERS):
                # Clean up the sentence before saving
                clean_fact = user_message
                for trigger in MEMORY_TRIGGERS:
                    clean_fact = clean_fact.replace(trigger, "").strip()
                
                # Fix backwards grammar (e.g., "is emmanuel" -> "My name is emmanuel")
                if clean_fact.lower().startswith("is "):
                    clean_fact = "My name is" + clean_fact[2:]
                elif clean_fact.lower().startswith("are "):
                    clean_fact = "I am" + clean_fact[3:]
                
                # Capitalize first letter properly
                clean_fact = clean_fact.capitalize()
                
                # Save it!
                self._long_term_facts.append(clean_fact)
                self._save_long_term_memory()
                
                # Acknowledge saving it
                return f"I have saved that to my memory, Master."

            # 2. BUILD THE PROMPT
            messages = [{'role': 'system', 'content': NAV_SYSTEM_PROMPT}]
            
            # Inject Long-Term Memory into the prompt so AI can answer questions about the Master
            if self._long_term_facts:
                memory_str = "\n".join(f"- {fact}" for fact in self._long_term_facts)
                messages.append({
                    'role': 'system', 
                    'content': f"MASTER'S PERMANENT FACTS (Use these to answer questions about the Master):\n{memory_str}"
                })
            
            # Add Short-Term Memory (current conversation context)
            for i in range(0, len(self._history), 2):
                if i < len(self._history):
                    messages.append({'role': 'user', 'content': self._history[i]})
                if i + 1 < len(self._history):
                    messages.append({'role': 'assistant', 'content': self._history[i+1]})
            
            # Add current message
            messages.append({'role': 'user', 'content': user_message})
            
            # 3. GET AI RESPONSE
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.5,
                max_tokens=100
            )
            
            ai_reply = response.choices[0].message.content.strip()
            
            # 4. UPDATE SHORT-TERM MEMORY (Temporary, gets deleted on sleep)
            self._history.append(user_message)
            self._history.append(ai_reply)
            
            # Keep short-term memory small (last 10 messages)
            if len(self._history) > 20:
                self._history = self._history[-20:]
            
            #logger.info(f"Spirit Reply: '{ai_reply}'")
            logger.debug(f"Spirit Reply: '{ai_reply}'")
            return ai_reply
            
        except Exception as e:
            logger.error(f"Spirit Chat Error: {e}")
            return "I'm sorry Master, I had a small error."