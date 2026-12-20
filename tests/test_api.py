from fastapi.testclient import TestClient

from darpan import SCHEMA_VERSION, __version__
from darpan_api.main import app


def test_health() -> None:
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "version": __version__,
        "schema_version": SCHEMA_VERSION,
    }
