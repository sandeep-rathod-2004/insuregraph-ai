import os

import pytest


os.environ["AI_PROVIDER"] = "openai"
os.environ["DATABASE_URL"] = "sqlite://"
os.environ["DATABASE_AUTO_CREATE"] = "true"


@pytest.fixture(autouse=True)
def isolate_default_provider(monkeypatch, request):
    if request.node.get_closest_marker("live_provider"):
        return

    import app.providers as provider_module

    monkeypatch.setattr(provider_module, "OPENAI_API_KEY", "")
    monkeypatch.setattr(provider_module, "GEMINI_API_KEY", "")
