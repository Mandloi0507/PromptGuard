| Component | Specification |
| --- | --- |
| CPU / RAM | AMD Ryzen 7 7435HS (8C/16T), 23.69 GB RAM |
| Local ML Classifier | protectai/deberta-v3-base-prompt-injection-v2 @ 90c9989b (184.4M params, CPU) |
| Calibrator | Temperature Scaling (T = 5.837437) |
| External Classifier | Google Gemini gemini-2.5-flash (temperature=0.1) |
| Downstream Local LLM | Ollama llama3 (Exp 7 controlled ASR) |
