"""End-to-end integration tests.

These tests boot the real FastAPI app and exercise the WebSocket compute
channel + the /parse endpoint with the real Anthropic API. They require
ANTHROPIC_API_KEY in the environment (loaded from repo-root .env).

Marked with @pytest.mark.e2e — run with `uv run pytest -m e2e`.
Skipped automatically if ANTHROPIC_API_KEY is not set.
"""
import json
import os
from pathlib import Path

import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient

# Load .env from repo root before importing the app
load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")

from app.main import app

has_api_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
requires_api_key = pytest.mark.skipif(
    not has_api_key, reason="ANTHROPIC_API_KEY not set"
)


@pytest.fixture
def client():
    return TestClient(app)


def test_e2e_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_e2e_ws_full_state(client):
    """Send a full state with views and liabilities, verify all output fields."""
    state = {
        "views": [
            {
                "name": "MAG rocks",
                "picking": {"MAG7": 1.0, "SP493": -1.0},
                "expected_return": 0.05,
                "confidence": 0.5,
            }
        ],
        "liabilities": [
            {
                "name": "retirement",
                "exposure": 0.3,
                "idiosyncratic_vol": 0.06,
                "factor_loadings": {"SP493": 0.5, "GFI": 0.3},
            }
        ],
        "allow_shorting": False,
    }

    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps(state))
        data = json.loads(ws.receive_text())

    assert "mkt_returns" in data
    assert "bl_returns" in data
    assert "no_liability_weights" in data
    assert "recommended_weights" in data
    assert "metrics" in data
    assert set(data["mkt_returns"].keys()) == {
        "MAG7", "SP493", "MSCI_EU", "MSCI_JP", "MSCI_CN", "GFI",
    }
    # Recommended portfolio should pin the liability exposure
    assert abs(data["recommended_weights"]["retirement"] - 0.3) < 1e-3
    # Standard assets sum to 1
    standard_sum = sum(
        w for k, w in data["recommended_weights"].items() if k != "retirement"
    )
    assert abs(standard_sum - 1.0) < 1e-3
    # Metrics structure
    assert data["metrics"]["shortfall_flag"] in {"low", "medium", "high"}


def test_e2e_ws_empty_state(client):
    """Empty state should return market-prior portfolio."""
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"views": [], "liabilities": []}))
        data = json.loads(ws.receive_text())

    # With no views, BL returns equal market-implied prior
    for k in data["mkt_returns"]:
        assert abs(data["bl_returns"][k] - data["mkt_returns"][k]) < 1e-9
    # No liabilities → recommended equals no-liability portfolio
    assert data["recommended_weights"] == data["no_liability_weights"]


@requires_api_key
def test_e2e_parse_views_real_llm(client):
    """Hit /parse with a real Anthropic call and validate the returned views."""
    response = client.post(
        "/parse",
        json={
            "kind": "views",
            "text": "I think MAG7 will outperform SP493 by about 5% over the next year. Fairly confident.",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert "items" in body
    assert len(body["items"]) >= 1

    view = body["items"][0]
    assert "name" in view
    assert "picking" in view
    assert "expected_return" in view
    assert "confidence" in view
    assert 0.0 <= view["confidence"] <= 1.0
    # The picking should reference MAG7 and SP493
    factors_with_signal = {k for k, v in view["picking"].items() if abs(v) > 1e-6}
    assert "MAG7" in factors_with_signal or "SP493" in factors_with_signal


@requires_api_key
def test_e2e_parse_liabilities_real_llm(client):
    """Hit /parse with a liabilities prompt and validate the result."""
    response = client.post(
        "/parse",
        json={
            "kind": "liabilities",
            "text": "Client needs $250k in 12 years for college tuition.",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert "items" in body
    assert len(body["items"]) >= 1

    lia = body["items"][0]
    assert "name" in lia
    assert "exposure" in lia
    assert "idiosyncratic_vol" in lia
    assert "factor_loadings" in lia
    assert 0.0 < lia["exposure"] <= 1.0
    assert lia["idiosyncratic_vol"] >= 0


@requires_api_key
def test_e2e_full_flow_parsed_views_then_compute(client):
    """Parse views via real LLM, feed into compute via WS, get a valid portfolio."""
    # Step 1: parse natural-language views
    parse_response = client.post(
        "/parse",
        json={
            "kind": "views",
            "text": "I'm very confident that MAG7 will return 6% more than the broad market this year.",
        },
    )
    assert parse_response.status_code == 200
    parsed = parse_response.json()
    assert len(parsed["items"]) >= 1

    # Step 2: feed parsed views into the WS pipeline
    state = {
        "views": parsed["items"],
        "liabilities": [],
        "allow_shorting": False,
    }
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps(state))
        outputs = json.loads(ws.receive_text())

    assert "recommended_weights" in outputs
    # Weights should sum to ~1
    total = sum(outputs["recommended_weights"].values())
    assert abs(total - 1.0) < 1e-3
