"""Flask REST API for the Reach-Adjusted Virality predictor.

Endpoints (all JSON):
    GET  /api/health      liveness + model version (also /health for Docker)
    GET  /api/schema      input fields, allowed categories and ranges
    GET  /api/model-card  evaluation metrics, baselines, data notes
    POST /api/predict     17 inputs -> reach + RAV probabilities + explanation
    POST /api/plan        17 inputs -> best posting plans (hour/day/media/hashtags)
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS

from virality_model import INPUT_FEATURES, ViralityService

BASE = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", BASE / "models"))
SERVICE = ViralityService(MODEL_DIR)
CARD = SERVICE.card
SCHEMA = SERVICE.schema
DISCLAIMER = ("Research prototype. Probabilities are calibrated on held-out accounts "
              "from one public dataset and are not a guarantee of real-world reach.")

app = Flask(__name__)
app.json.sort_keys = False
# Only needed when the browser calls Flask directly (manual Section 4 style).
# Through the Angular dev proxy or the nginx container the call is same-origin.
CORS(app, origins=os.environ.get("CORS_ORIGINS", "http://localhost:4200").split(","))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def validate(data) -> tuple[dict | None, tuple | None]:
    """Return (clean_record, None) or (None, (error_body, status))."""
    if not isinstance(data, dict):
        return None, ({"error": "Expected a JSON object"}, 400)
    data = dict(data)
    weekend = data.pop("is_weekend", None)  # optional, derived server-side
    missing = [f for f in INPUT_FEATURES if f not in data]
    extra = [f for f in data if f not in INPUT_FEATURES]
    if missing or extra:
        return None, ({"error": "Input schema mismatch", "missing": missing, "extra": extra}, 400)
    problems = {}
    clean = {}
    for name in INPUT_FEATURES:
        rule, value = SCHEMA[name], data[name]
        if rule["kind"] == "category":
            text = str(value)
            if text not in rule["options"]:
                problems[name] = f"must be one of {rule['options']}"
            clean[name] = text
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                problems[name] = "must be a number"
            elif not math.isfinite(value):
                problems[name] = "must be a finite number"
            elif value < rule["min"] or value > rule["max"]:
                problems[name] = f"must be between {rule['min']} and {rule['max']}"
            clean[name] = value
    if weekend is not None and "day_of_week" not in problems:
        expected = int(str(data["day_of_week"]) in ("5", "6"))
        if weekend not in (0, 1) or int(weekend) != expected:
            problems["is_weekend"] = "is derived from day_of_week (5 = Sat, 6 = Sun)"
    if problems:
        return None, ({"error": "Invalid input values", "fields": problems}, 400)
    return clean, None


@app.get("/health")
@app.get("/api/health")
def health():
    return jsonify(status="ok", model_version=CARD["model_version"],
                   heads=list(SERVICE.heads), features=len(INPUT_FEATURES))


@app.get("/api/schema")
def schema():
    return jsonify(features=INPUT_FEATURES, schema=SCHEMA,
                   thresholds={k: h["threshold"] for k, h in SERVICE.heads.items()})


@app.get("/api/model-card")
def model_card():
    card = {k: v for k, v in CARD.items() if k not in ("schema", "follower_quantiles")}
    card["heads"] = {k: {kk: vv for kk, vv in h.items() if kk != "calibration"}
                     for k, h in CARD["heads"].items()}
    return jsonify(card)


@app.post("/api/predict")
def predict():
    record, err = validate(request.get_json(silent=True))
    if err:
        return jsonify(err[0]), err[1]
    try:
        result = SERVICE.predict(record)
        result["explanation"] = {"rav": SERVICE.explain(record, "rav"),
                                 "reach": SERVICE.explain(record, "reach")}
        result["disclaimer"] = DISCLAIMER
        return jsonify(result)
    except Exception:  # pragma: no cover - logged for operators
        app.logger.exception("Prediction failed")
        return jsonify(error="Prediction processing failed"), 500


@app.post("/api/plan")
def plan():
    record, err = validate(request.get_json(silent=True))
    if err:
        return jsonify(err[0]), err[1]
    try:
        return jsonify(SERVICE.plan(record, "rav"))
    except Exception:  # pragma: no cover
        app.logger.exception("Planning failed")
        return jsonify(error="Planning failed"), 500


if __name__ == "__main__":
    # Development server. In Docker the app runs under gunicorn (see Dockerfile).
    app.run(host=os.environ.get("FLASK_HOST", "127.0.0.1"),
            port=int(os.environ.get("PORT", "5000")), debug=False)
