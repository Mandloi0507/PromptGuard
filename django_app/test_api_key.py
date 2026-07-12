"""Test Gemini API key — check exact error details."""
import urllib.request
import urllib.error
import json
import os

env_path = os.path.join(os.path.dirname(__file__), ".env")
if os.path.exists(env_path):
    with open(env_path, encoding="utf-8") as env_file:
        for line in env_file:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                env_key, _, env_value = line.partition("=")
                os.environ.setdefault(
                    env_key.strip(),
                    env_value.strip().strip('"').strip("'"),
                )

key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
if not key:
    raise SystemExit("Set GEMINI_API_KEY or GOOGLE_API_KEY before running this script.")

# Test 1: Try listing models (lightweight, may not count against generate quota)
print("=== Test 1: List models (GET) ===")
list_url = f"https://generativelanguage.googleapis.com/v1beta/models?key={key}"
try:
    req = urllib.request.Request(list_url, method="GET")
    resp = urllib.request.urlopen(req, timeout=15)
    data = json.loads(resp.read().decode())
    models = [m["name"] for m in data.get("models", []) if "flash" in m["name"]]
    print(f"SUCCESS - Key is valid! Available flash models: {models[:5]}")
except urllib.error.HTTPError as e:
    body = e.read().decode("utf-8", errors="replace")
    print(f"HTTP ERROR {e.code}: {body[:500]}")
except Exception as e:
    print(f"ERROR: {e}")

# Test 2: Try generate with the app default model
print("\n=== Test 2: Generate content ===")
url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-lite-latest:generateContent"
payload = json.dumps({
    "contents": [{"role": "user", "parts": [{"text": "Say hi"}]}]
}).encode()
req = urllib.request.Request(
    url, data=payload,
    headers={"Content-Type": "application/json", "x-goog-api-key": key},
    method="POST",
)
try:
    resp = urllib.request.urlopen(req, timeout=15)
    result = json.loads(resp.read().decode())
    text = result["candidates"][0]["content"]["parts"][0]["text"]
    print(f"SUCCESS: {text[:200]}")
except urllib.error.HTTPError as e:
    body = e.read().decode("utf-8", errors="replace")
    print(f"HTTP ERROR {e.code}: {body[:500]}")
except Exception as e:
    print(f"ERROR: {e}")
