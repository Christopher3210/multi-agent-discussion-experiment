# llm/model_manager.py
# Model manager using OpenAI API (gpt-3.5-turbo for cost efficiency)

import os
from openai import OpenAI


class ModelManager:
    """
    Language model manager using OpenAI API.

    Usage:
        manager = ModelManager()  # reads OPENAI_API_KEY from env
        response = manager.chat_once("gpt35", system_prompt, user_prompt)
    """

    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "No OpenAI API key. Set OPENAI_API_KEY env var or pass api_key."
            )

        self.client = OpenAI(api_key=self.api_key)

        # All agent model_keys map to gpt-3.5-turbo for cost efficiency
        self.model_map = {
            "llama": "gpt-3.5-turbo",
            "mistral": "gpt-3.5-turbo",
            "gpt35": "gpt-3.5-turbo",
            "gpt4": "gpt-4-turbo-preview",
        }
        print("[ModelManager] Using OpenAI API (gpt-3.5-turbo)")

    def chat_once(
        self,
        model_key: str,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
    ) -> str:
        model_name = self.model_map.get(model_key, "gpt-3.5-turbo")

        try:
            response = self.client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=max_new_tokens,
                temperature=temperature,
            )
            return response.choices[0].message.content.strip()

        except Exception as e:
            print(f"[ModelManager] OpenAI API error: {e}")
            return "I apologize, but I encountered an error generating my response."
