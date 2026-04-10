"""
Integration tests for the FastAPI backend API.

These tests use FastAPI's TestClient where possible, or skip
gracefully when dependencies (database, GPU) are unavailable.

Run: pytest tests/integration/test_api.py -v

Note: Some tests require a running PostgreSQL database and
model weights. Tests that cannot run will be skipped
automatically with a clear reason.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

# Try to import FastAPI app -- this may fail if DB is not running
# or dependencies are missing
try:
    from fastapi.testclient import TestClient
    from backend.main import app
    BACKEND_IMPORTABLE = True
    _import_error = None
except Exception as e:
    BACKEND_IMPORTABLE = False
    _import_error = str(e)


def backend_available():
    """Check if the backend can be imported and initialized."""
    return BACKEND_IMPORTABLE


skip_reason = (
    f"Backend cannot be imported: {_import_error}"
    if not BACKEND_IMPORTABLE
    else ""
)


@pytest.mark.skipif(not backend_available(), reason=skip_reason)
class TestHealthEndpoint:

    @pytest.fixture
    def client(self):
        return TestClient(app)

    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_returns_status_field(self, client):
        response = client.get("/health")
        data = response.json()
        assert "status" in data
        assert data["status"] in ["healthy", "starting"]

    def test_health_returns_initialized_field(self, client):
        response = client.get("/health")
        data = response.json()
        assert "initialized" in data
        assert isinstance(data["initialized"], bool)


@pytest.mark.skipif(not backend_available(), reason=skip_reason)
class TestModelsEndpoint:

    @pytest.fixture
    def client(self):
        return TestClient(app)

    def test_models_returns_200(self, client):
        response = client.get("/api/models")
        assert response.status_code == 200

    def test_models_returns_list(self, client):
        response = client.get("/api/models")
        data = response.json()
        assert "models" in data
        assert isinstance(data["models"], list)

    def test_each_model_has_required_fields(self, client):
        response = client.get("/api/models")
        data = response.json()
        for model in data["models"]:
            assert "key" in model
            assert "display_name" in model
            assert "available" in model


@pytest.mark.skipif(not backend_available(), reason=skip_reason)
class TestTranslateEndpoint:

    @pytest.fixture
    def client(self):
        return TestClient(app)

    def test_translate_rejects_empty_body(self, client):
        response = client.post("/api/translate", json={})
        assert response.status_code == 422

    def test_translate_rejects_empty_string(self, client):
        response = client.post("/api/translate", json={"sas_code": ""})
        assert response.status_code == 422

    def test_translate_accepts_valid_sas(self, client):
        response = client.post("/api/translate", json={
            "sas_code": "proc sort data=mydata; by name; run;"
        })
        # 200 if model loaded, 503 if service not initialized
        assert response.status_code in [200, 503]

    def test_translate_response_has_python_code(self, client):
        response = client.post("/api/translate", json={
            "sas_code": "proc sort data=mydata; by name; run;"
        })
        if response.status_code == 200:
            data = response.json()
            assert "python_code" in data
            assert "success" in data
            assert "warnings" in data


@pytest.mark.skipif(not backend_available(), reason=skip_reason)
class TestSwitchModelEndpoint:

    @pytest.fixture
    def client(self):
        return TestClient(app)

    def test_switch_rejects_empty_body(self, client):
        response = client.post("/api/switch-model", json={})
        assert response.status_code == 422

    def test_switch_rejects_invalid_model(self, client):
        response = client.post("/api/switch-model", json={
            "model_key": "nonexistent-model-12345"
        })
        assert response.status_code in [400, 500, 503]


@pytest.mark.skipif(not backend_available(), reason=skip_reason)
class TestFeedbackEndpoint:

    @pytest.fixture
    def client(self):
        return TestClient(app)

    def test_feedback_rejects_empty_body(self, client):
        response = client.post("/api/feedback", json={})
        assert response.status_code == 422

    def test_feedback_requires_translation_id(self, client):
        response = client.post("/api/feedback", json={
            "helpful": True,
            "comment": "Test"
        })
        assert response.status_code == 422

    def test_feedback_requires_helpful_field(self, client):
        response = client.post("/api/feedback", json={
            "translation_id": 1,
            "comment": "Test"
        })
        assert response.status_code == 422
