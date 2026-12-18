
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from src.api.config import get_settings
from src.api.security import verify_api_key


app = FastAPI()


@app.get("/protected")
def protected_route(
    authenticated: bool = Depends(verify_api_key)
):
    return {
        "success": True,
        "message": "Authentication successful"
    }


client = TestClient(app)


def test_missing_api_key():
    response = client.get("/protected")

    assert response.status_code == 401
    assert response.json()["detail"]["error"]["code"] == "MISSING_API_KEY"


def test_invalid_api_key():
    response = client.get(
        "/protected",
        headers={"X-API-Key": "wrong-api-key"}
    )

    assert response.status_code == 401
    assert response.json()["detail"]["error"]["code"] == "INVALID_API_KEY"


def test_valid_api_key():
    api_key = get_settings().api_key

    response = client.get(
        "/protected",
        headers={"X-API-Key": api_key}
    )

    assert response.status_code == 200
    assert response.json()["success"] is True
