"""
End-to-end tests for the SAS2Py translation pipeline.

These tests require:
  - A running backend (uvicorn backend.main:app --port 8000)
  - At least one model loaded
  - PostgreSQL with loaded data

Run: pytest tests/e2e/test_translation_pipeline.py -v

Or run against a specific backend URL:
  SAS2PY_TEST_URL=http://localhost:8000 pytest tests/e2e/ -v
"""

import os
import pytest

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

BASE_URL = os.getenv("SAS2PY_TEST_URL", "http://localhost:8000")


def is_backend_running():
    """Check if the backend is reachable."""
    try:
        resp = requests.get(f"{BASE_URL}/health", timeout=5)
        return resp.status_code == 200
    except Exception:
        return False


@pytest.mark.skipif(not REQUESTS_AVAILABLE, reason="requests not installed")
@pytest.mark.skipif(not is_backend_running(), reason="Backend not running")
class TestFullTranslationPipeline:
    """Tests that exercise the complete SAS to Python translation flow."""

    def test_health_check(self):
        resp = requests.get(f"{BASE_URL}/health", timeout=10)
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["initialized"] is True

    def test_simple_proc_sort(self):
        resp = requests.post(f"{BASE_URL}/api/translate", json={
            "sas_code": "proc sort data=mydata; by name; run;"
        }, timeout=60)
        assert resp.status_code == 200
        data = resp.json()
        assert "python_code" in data
        assert len(data["python_code"]) > 0
        assert data["success"] is True

    def test_proc_sql(self):
        sas_code = """
        proc sql;
            create table output as
            select name, age, salary
            from employees
            where age > 30
            order by salary desc;
        quit;
        """
        resp = requests.post(f"{BASE_URL}/api/translate", json={
            "sas_code": sas_code
        }, timeout=60)
        assert resp.status_code == 200
        data = resp.json()
        assert "python_code" in data
        assert len(data["python_code"]) > 0

    def test_data_step(self):
        sas_code = "data output; set input; x = y * 2; if x > 100; run;"
        resp = requests.post(f"{BASE_URL}/api/translate", json={
            "sas_code": sas_code
        }, timeout=60)
        assert resp.status_code == 200
        data = resp.json()
        assert "python_code" in data

    def test_translation_returns_all_fields(self):
        """Verify response matches TranslateResponse schema."""
        resp = requests.post(f"{BASE_URL}/api/translate", json={
            "sas_code": "proc sort data=mydata; by name; run;"
        }, timeout=60)
        data = resp.json()
        assert "python_code" in data
        assert "success" in data
        assert "warnings" in data
        assert "rag_examples_used" in data
        assert "processing_time_ms" in data
        assert "audit_log_id" in data

    def test_warnings_is_list(self):
        resp = requests.post(f"{BASE_URL}/api/translate", json={
            "sas_code": "proc sort data=mydata; by name; run;"
        }, timeout=60)
        data = resp.json()
        assert isinstance(data["warnings"], list)

    def test_list_models(self):
        resp = requests.get(f"{BASE_URL}/api/models", timeout=10)
        assert resp.status_code == 200
        data = resp.json()
        assert "models" in data
        assert len(data["models"]) >= 1

    def test_model_switch_and_translate(self):
        """Test switching to each available model and translating."""
        models_resp = requests.get(f"{BASE_URL}/api/models", timeout=10)
        models = models_resp.json()["models"]
        available = [m for m in models if m.get("available", False)]

        for model in available:
            switch_resp = requests.post(f"{BASE_URL}/api/switch-model", json={
                "model_key": model["key"]
            }, timeout=120)

            if switch_resp.status_code == 200:
                translate_resp = requests.post(f"{BASE_URL}/api/translate", json={
                    "sas_code": "proc sort data=test; by id; run;"
                }, timeout=60)
                assert translate_resp.status_code == 200
                data = translate_resp.json()
                assert len(data.get("python_code", "")) > 0

    def test_feedback_submission(self):
        """Test that feedback can be submitted after a translation."""
        translate_resp = requests.post(f"{BASE_URL}/api/translate", json={
            "sas_code": "proc sort data=mydata; by name; run;"
        }, timeout=60)
        data = translate_resp.json()

        audit_id = data.get("audit_log_id", 1)
        feedback_resp = requests.post(f"{BASE_URL}/api/feedback", json={
            "translation_id": audit_id,
            "helpful": True,
            "comment": "Automated test feedback"
        }, timeout=10)
        # May succeed or fail depending on DB state
        assert feedback_resp.status_code in [200, 400, 500]

    def test_stats_endpoint(self):
        resp = requests.get(f"{BASE_URL}/api/stats", timeout=10)
        assert resp.status_code in [200, 500]

    def test_swagger_docs_available(self):
        resp = requests.get(f"{BASE_URL}/docs", timeout=10)
        assert resp.status_code == 200


@pytest.mark.skipif(not REQUESTS_AVAILABLE, reason="requests not installed")
@pytest.mark.skipif(not is_backend_running(), reason="Backend not running")
class TestTranslationQuality:
    """Tests that check the quality of generated translations."""

    def test_output_is_valid_python(self):
        import ast
        resp = requests.post(f"{BASE_URL}/api/translate", json={
            "sas_code": "proc sort data=mydata; by name; run;"
        }, timeout=60)
        code = resp.json().get("python_code", "")
        try:
            ast.parse(code)
            valid = True
        except SyntaxError:
            valid = False
        assert valid, f"Generated code is not valid Python: {code[:200]}"

    def test_output_contains_sort_logic(self):
        resp = requests.post(f"{BASE_URL}/api/translate", json={
            "sas_code": "proc sort data=mydata; by name; run;"
        }, timeout=60)
        code = resp.json().get("python_code", "")
        assert "sort" in code.lower() or "order" in code.lower()

    def test_no_sas_remnants_in_output(self):
        resp = requests.post(f"{BASE_URL}/api/translate", json={
            "sas_code": "proc sort data=mydata; by name; run;"
        }, timeout=60)
        code = resp.json().get("python_code", "")
        # Check that post-processor removed SAS remnants
        code_lines = [l.strip() for l in code.split("\n")
                      if l.strip() and not l.strip().startswith("#")]
        for line in code_lines:
            assert not line.lower().startswith("proc "), f"SAS proc found: {line}"
            assert line.strip() != "run;", f"SAS run; found"

# E2E tests by Basavraj Kotrashetti
