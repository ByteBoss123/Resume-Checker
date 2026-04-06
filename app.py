"""
Hugging Face Spaces entry point.
HF Spaces expects the app to be in app.py and uses port 7860.
"""
import uvicorn
from main import app  # noqa: F401 — re-exported for uvicorn

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=7860)
