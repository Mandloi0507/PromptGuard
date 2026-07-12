import os

import urllib3

from .base import BaseLLMAdapter
from ..http_client import HTTPStatusError, post_json


class AnthropicAdapter(BaseLLMAdapter):

    def __init__(self, model: str = "claude-3-haiku-20240307"):
        self.model = model
        self.api_url = "https://api.anthropic.com/v1/messages"

    def name(self) -> str:
        return f"Claude ({self.model})"

    def send(self, prompt: str, api_key: str = None) -> str:
        resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not resolved_key:
            raise ValueError(
                "No Anthropic API key provided. "
                "Pass it as api_key=... or set the ANTHROPIC_API_KEY environment variable."
            )
        payload = {
            "model": self.model,
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {
            "Content-Type": "application/json",
            "x-api-key": resolved_key,
            "anthropic-version": "2023-06-01",
        }
        try:
            result = post_json(self.api_url, payload, headers=headers, timeout=30)
            return result["content"][0]["text"].strip()
        except HTTPStatusError as e:
            raise Exception(f"Anthropic API error {e.status}: {e.body}")
        except urllib3.exceptions.HTTPError as e:
            raise ConnectionError(f"Could not reach Anthropic API: {e}")
        except Exception as e:
            raise Exception(f"Anthropic request failed: {e}")
