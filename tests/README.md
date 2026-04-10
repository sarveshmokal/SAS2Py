# Tests

## Structure

    tests/
    |-- unit/                            Tests individual components in isolation
    |   |-- test_validator.py            Syntax validation, import detection, SAS remnant checks
    |   |-- test_post_processor.py       FIM token removal, SAS leak cleanup, code fence removal
    |   +-- test_dependency_analyzer.py  SAS construct detection (macros, procs, rsubmit)
    |
    |-- integration/                     Tests API endpoints with mocked services
    |   +-- test_api.py                  Health, models, translate, switch, feedback, stats endpoints
    |
    +-- e2e/                             Full pipeline tests against running backend
        +-- test_translation_pipeline.py Translation quality, model switching, feedback flow

## Running Tests

### Unit tests (no GPU, no database required):

    pytest tests/unit/ -v

### Integration tests (requires installed dependencies):

    pytest tests/integration/ -v

### End-to-end tests (requires running backend with model loaded):

    # Start the backend first:
    uvicorn backend.main:app --port 8000

    # Then run e2e tests:
    pytest tests/e2e/ -v

    # Or against a remote backend:
    SAS2PY_TEST_URL=https://your-tunnel-url.trycloudflare.com pytest tests/e2e/ -v

### All tests:

    pytest tests/ -v

## Writing New Tests

- Unit tests should not require GPU, database, or network access
- Integration tests can use FastAPI TestClient (in-process, no server needed)
- E2E tests run against a live backend URL and require all infrastructure
- Use pytest fixtures for shared setup
- Use pytest.mark.skipif to skip tests when dependencies are unavailable
