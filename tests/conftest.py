"""Shared test setup."""
import pytest


@pytest.fixture(autouse=True)
def open_api_by_default(monkeypatch):
    """Whatever ACCESS_KEY the developer has in .env, API tests start with the key switched off
    (everything open). Tests of the access control set their own key and limiter."""
    from app import config

    monkeypatch.setattr(config, "ACCESS_KEY", "")
