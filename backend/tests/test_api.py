def test_health(client):
    body = client.get("/api/health").get_json()
    assert body["status"] == "ok" and set(body["heads"]) == {"reach", "rav"}
    assert client.get("/health").status_code == 200


def test_schema_and_model_card(client):
    schema = client.get("/api/schema").get_json()
    assert len(schema["features"]) == 17
    card = client.get("/api/model-card").get_json()
    assert "calibration" not in card["heads"]["rav"]
    assert card["heads"]["rav"]["test_metrics"]["roc_auc"] > 0.5


def test_predict_valid(client, payload):
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200, response.get_json()
    body = response.get_json()
    for head in ("reach", "rav"):
        r = body[head]
        assert 0.0 <= r["probability"] <= 1.0
        assert r["prediction"] == int(r["probability"] >= r["threshold"])
    assert 0 <= body["audience_percentile"] <= 100
    assert len(body["explanation"]["rav"]) == 6


def test_predict_missing_feature(client, payload):
    payload.pop("platform")
    assert client.post("/api/predict", json=payload).status_code == 400


def test_predict_invalid_json(client):
    r = client.post("/api/predict", data="not-json", content_type="application/json")
    assert r.status_code == 400


def test_target_and_outcome_columns_rejected(client, payload):
    for leak in ("is_viral", "likes", "viral_coefficient"):
        r = client.post("/api/predict", json=dict(payload, **{leak: 1}))
        assert r.status_code == 400 and leak in r.get_json()["extra"]


def test_unknown_category_and_range(client, payload):
    r = client.post("/api/predict", json=dict(payload, platform="MySpace"))
    assert r.status_code == 400 and "platform" in r.get_json()["fields"]
    r = client.post("/api/predict", json=dict(payload, toxicity_score=500))
    assert r.status_code == 400
    r = client.post("/api/predict", json=dict(payload, sentiment_negative=-0.2))
    assert r.status_code == 400


def test_is_weekend_optional_but_consistent(client, payload):
    payload["day_of_week"] = 6
    assert client.post("/api/predict", json=dict(payload, is_weekend=1)).status_code == 200
    r = client.post("/api/predict", json=dict(payload, is_weekend=0))
    assert r.status_code == 400 and "is_weekend" in r.get_json()["fields"]


def test_plan_is_evidence_gated(client, payload):
    from app import CARD
    body = client.post("/api/plan", json=payload).get_json()
    assert set(body["levers"]) == {"hour_of_day", "day_of_week", "media_type", "num_hashtags"}
    supported = [k for k, v in CARD["lever_evidence"].items() if v["supported"]]
    assert body["supported_levers"] == supported
    if not supported:
        # No lever has statistical support -> nothing may be recommended.
        assert body["verdict"] == "no_supported_lever" and body["plans"] == []
    for plan in body["plans"]:
        for lever in set(body["levers"]) - set(supported):
            assert str(plan["settings"][lever]) == str(payload[lever])
    assert body["ungated_optimum"]["probability"] >= body["current"] - 1e-9
