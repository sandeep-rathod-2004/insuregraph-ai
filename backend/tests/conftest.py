import os

import pytest


os.environ["AI_PROVIDER"] = "openai"
os.environ["APP_ENV"] = "test"
os.environ["DATABASE_URL"] = "sqlite://"
os.environ["DATABASE_AUTO_CREATE"] = "true"
os.environ["STORAGE_BACKEND"] = "local"
os.environ["REDIS_URL"] = "redis://localhost:6379/0"
os.environ["CELERY_ENABLED"] = "false"
os.environ["CORS_ORIGINS"] = (
    "http://localhost:5173,http://127.0.0.1:5173,https://frontend.example.test"
)
os.environ["MAX_UPLOAD_MB"] = "25"
os.environ["MAX_UPLOAD_REQUEST_MB"] = "32"


@pytest.fixture(autouse=True)
def isolate_default_provider(monkeypatch, request):
    if request.node.get_closest_marker("live_provider"):
        return

    import app.providers as provider_module

    monkeypatch.setattr(provider_module, "OPENAI_API_KEY", "")
    monkeypatch.setattr(provider_module, "GEMINI_API_KEY", "")
