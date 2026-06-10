import json

from fastapi import APIRouter, HTTPException
from pydantic import ValidationError

from app.parse.claude_parser import parse_with_claude
from app.schemas import Liability, ParseRequest, ParseResponse, View

router = APIRouter()


@router.post("/parse", response_model=ParseResponse)
def parse(req: ParseRequest) -> ParseResponse:
    try:
        raw = parse_with_claude(req.kind, req.text)
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=422, detail=f"LLM returned invalid JSON: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM call failed: {e}")

    item_cls = View if req.kind == "views" else Liability
    try:
        items = [item_cls.model_validate(it) for it in raw.get("items", [])]
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=f"LLM output did not match schema: {e.errors()}")

    return ParseResponse(items=items, notes=raw.get("notes"))
