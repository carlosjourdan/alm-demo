import json
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.main import app


@patch("app.parse.claude_parser.Anthropic")
def test_parse_views_returns_structured_items(mock_anthropic, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    mock_client = MagicMock()
    mock_anthropic.return_value = mock_client
    mock_client.messages.create.return_value = MagicMock(
        content=[
            MagicMock(
                text=json.dumps(
                    {
                        "items": [
                            {
                                "name": "MAG rocks",
                                "picking": {"MAG7": 1.0, "SP493": -1.0},
                                "expected_return": 0.05,
                                "confidence": 0.7,
                            }
                        ],
                        "notes": None,
                    }
                )
            )
        ]
    )

    client = TestClient(app)
    response = client.post(
        "/parse",
        json={"kind": "views", "text": "MAG7 will beat SP493 by 5%, fairly confident"},
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["items"]) == 1
    assert body["items"][0]["name"] == "MAG rocks"


@patch("app.parse.claude_parser.Anthropic")
def test_parse_liabilities_returns_structured_items(mock_anthropic, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    mock_client = MagicMock()
    mock_anthropic.return_value = mock_client
    mock_client.messages.create.return_value = MagicMock(
        content=[
            MagicMock(
                text=json.dumps(
                    {
                        "items": [
                            {
                                "name": "college fund",
                                "exposure": 0.25,
                                "idiosyncratic_vol": 0.06,
                                "factor_loadings": {"GFI": 0.5, "SP493": 0.3},
                            }
                        ],
                        "notes": None,
                    }
                )
            )
        ]
    )

    client = TestClient(app)
    response = client.post(
        "/parse",
        json={"kind": "liabilities", "text": "College fund $250k in 12 years"},
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["items"]) == 1
    assert body["items"][0]["name"] == "college fund"
    assert body["items"][0]["exposure"] == 0.25


@patch("app.parse.claude_parser.Anthropic")
def test_parse_invalid_json_returns_422(mock_anthropic, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    mock_client = MagicMock()
    mock_anthropic.return_value = mock_client
    mock_client.messages.create.return_value = MagicMock(
        content=[MagicMock(text="not json")]
    )

    client = TestClient(app)
    response = client.post(
        "/parse", json={"kind": "views", "text": "something"}
    )
    assert response.status_code == 422


@patch("app.parse.claude_parser.Anthropic")
def test_parse_schema_violation_returns_422(mock_anthropic, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    mock_client = MagicMock()
    mock_anthropic.return_value = mock_client
    # Valid JSON but confidence out of range — should fail Pydantic validation
    mock_client.messages.create.return_value = MagicMock(
        content=[
            MagicMock(
                text=json.dumps(
                    {
                        "items": [
                            {
                                "name": "bad view",
                                "picking": {"MAG7": 1.0},
                                "expected_return": 0.05,
                                "confidence": 2.0,
                            }
                        ],
                        "notes": None,
                    }
                )
            )
        ]
    )

    client = TestClient(app)
    response = client.post(
        "/parse", json={"kind": "views", "text": "something"}
    )
    assert response.status_code == 422
