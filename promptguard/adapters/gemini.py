import os

import urllib3

from .base import BaseLLMAdapter
from ..http_client import HTTPStatusError, post_json


class GeminiAdapter(BaseLLMAdapter):

    def __init__(self, model: str = "gemini-flash-lite-latest"):
        self.model = model
        self.api_url = (
            "https://generativelanguage.googleapis.com/v1beta/"
            f"models/{self.model}:generateContent"
        )

    def name(self) -> str:
        return f"Gemini ({self.model})"

    def send(self, prompt: str, api_key: str = None) -> str:
        resolved_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not resolved_key:
            raise ValueError(
                "No Gemini API key provided. "
                "Pass it as api_key=... or set the GEMINI_API_KEY environment variable."
            )

        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}],
                }
            ]
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": resolved_key,
        }
        try:
            result = post_json(self.api_url, payload, headers=headers, timeout=60)
            parts = result["candidates"][0]["content"].get("parts", [])
            text_parts = [part.get("text", "") for part in parts if part.get("text")]
            return "\n".join(text_parts).strip()
        except HTTPStatusError as e:
            raise Exception(f"Gemini API error {e.status}: {e.body}")
        except urllib3.exceptions.HTTPError as e:
            raise ConnectionError(f"Could not reach Gemini API: {e}")
        except Exception as e:
            raise Exception(f"Gemini request failed: {e}")
