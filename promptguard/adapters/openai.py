import os

import urllib3

from .base import BaseLLMAdapter
from ..http_client import HTTPStatusError, post_json


class OpenAIAdapter(BaseLLMAdapter):

    def __init__(self, model: str = "gpt-3.5-turbo"):
        self.model = model
        self.api_url = "https://api.openai.com/v1/chat/completions"

    def name(self) -> str:
        return f"OpenAI ({self.model})"

    def send(self, prompt: str, api_key: str = None) -> str:
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not resolved_key:
            raise ValueError(
                "No OpenAI API key provided. "
                "Pass it as api_key=... or set the OPENAI_API_KEY environment variable."
            )
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1024,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {resolved_key}",
        }
        try:
            result = post_json(self.api_url, payload, headers=headers, timeout=30)
            return result["choices"][0]["message"]["content"].strip()
        except HTTPStatusError as e:
            raise Exception(f"OpenAI API error {e.status}: {e.body}")
        except urllib3.exceptions.HTTPError as e:
            raise ConnectionError(f"Could not reach OpenAI API: {e}")
        except Exception as e:
            raise Exception(f"OpenAI request failed: {e}")
