from api.app import create_app
from intelliserve import config

def client():
    return create_app().test_client()

HEADERS = {"X-API-Key": config.API_KEY}

def test_health_needs_no_key():
    r = client().get("/health")
    assert r.status_code == 200 and r.get_json()["status"] == "ok"

def test_classify_returns_valid_category():
    r = client().post("/v1/classify", json={"text": "technician never came and nobody answered"}, headers=HEADERS)
    data = r.get_json()
    assert r.status_code == 200
    assert data["category"] in {"pricing", "no_show", "service_quality", "booking", "support", "app", "vague"}
    assert 0 <= data["confidence"] <= 1

def test_missing_text_is_rejected():
    r = client().post("/v1/classify", json={}, headers=HEADERS)
    assert r.status_code == 422

def test_too_long_text_is_rejected():
    r = client().post("/v1/classify", json={"text": "a" * (config.MAX_TEXT_CHARS + 1)}, headers=HEADERS)
    assert r.status_code == 422

def test_wrong_api_key_is_rejected():
    r = client().post("/v1/classify", json={"text": "late technician"}, headers={"X-API-Key": "wrong"})
    assert r.status_code == 401
