import pytest
from fastapi.testclient import TestClient

from App import app

client = TestClient(app)

VALID = {
    "age": 30, "weight": 70, "height": 1.75, "income_lpa": 10,
    "smoker": False, "city": "Mumbai", "occupation": "retired",
}


def test_valid_input():
    assert client.post("/predict", json=VALID).status_code == 200


@pytest.mark.parametrize("field, value", [
    ("age", -5), ("age", 500), ("age", "abc"),
    ("height", 0), ("weight", 0), ("occupation", "xyz"),
])
def test_invalid_input(field, value):
    response = client.post("/predict", json={**VALID, field: value})
    assert response.status_code == 422


def test_health():
    assert client.get("/health").status_code == 200


@pytest.mark.parametrize("city", ["mumbai", " MUMBAI ", "Bombay"])
def test_city_spelling_does_not_change_prediction(city):
    expected = client.post("/predict", json=VALID).json()
    assert client.post("/predict", json={**VALID, "city": city}).json() == expected
