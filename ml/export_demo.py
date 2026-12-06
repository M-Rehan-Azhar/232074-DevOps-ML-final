"""Export static demo data for the GitHub Pages build of the frontend.

GitHub Pages serves static files only: it cannot run Flask or the model. This
script calls the real API in-process for the sample record and saves the
responses, so the Pages site can show genuine model output for that record.

Run from the project root after ml/train.py:
    python ml/export_demo.py
"""

from __future__ import annotations

import json
import sys

from common import ROOT

sys.path.insert(0, str(ROOT / "backend"))
from app import app  # noqa: E402

OUT = ROOT / "frontend" / "public" / "demo"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    payload = json.loads((ROOT / "backend" / "test_payload.json").read_text(encoding="utf-8"))
    client = app.test_client()
    responses = {
        "health.json": client.get("/api/health"),
        "model-card.json": client.get("/api/model-card"),
        "predict-sample.json": client.post("/api/predict", json=payload),
        "plan-sample.json": client.post("/api/plan", json=payload),
    }
    for name, response in responses.items():
        assert response.status_code == 200, (name, response.status_code)
        (OUT / name).write_text(json.dumps(response.get_json(), indent=1), encoding="utf-8")
        print("wrote", (OUT / name).relative_to(ROOT))


if __name__ == "__main__":
    main()
