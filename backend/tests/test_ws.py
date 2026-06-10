import json

from fastapi.testclient import TestClient

from app.main import app


def test_ws_returns_outputs_for_empty_state():
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"views": [], "liabilities": []}))
        msg = ws.receive_text()
        data = json.loads(msg)
        assert "mkt_returns" in data
        assert "bl_returns" in data
        assert "recommended_weights" in data


def test_ws_invalid_state_returns_error():
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"views": "not a list"}))
        msg = ws.receive_text()
        data = json.loads(msg)
        assert "error" in data
