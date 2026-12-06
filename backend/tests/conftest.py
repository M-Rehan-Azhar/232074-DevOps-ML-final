import json
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))


@pytest.fixture(scope="session")
def client():
    from app import app
    return app.test_client()


@pytest.fixture()
def payload():
    return json.loads((BACKEND / "test_payload.json").read_text(encoding="utf-8"))
