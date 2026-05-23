import json
import logging

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from app.compute.pipeline import compute_outputs
from app.schemas import AppState

log = logging.getLogger(__name__)


async def handle_ws(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            raw = await ws.receive_text()
            try:
                state = AppState.model_validate_json(raw)
            except ValidationError as e:
                await ws.send_text(
                    json.dumps({"error": "invalid state", "detail": e.errors()})
                )
                continue

            try:
                outputs = compute_outputs(state)
            except Exception as e:  # solver failures, missing data, etc.
                log.exception("compute failed")
                await ws.send_text(json.dumps({"error": "compute failed", "detail": str(e)}))
                continue

            await ws.send_text(outputs.model_dump_json())
    except WebSocketDisconnect:
        return
