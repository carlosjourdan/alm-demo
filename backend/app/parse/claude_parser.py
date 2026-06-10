import json
import os
from typing import Any

from anthropic import Anthropic

from app.parse.prompts import LIABILITIES_PROMPT, VIEWS_PROMPT


def _client() -> Anthropic:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not set")
    return Anthropic(api_key=api_key)


def parse_with_claude(kind: str, text: str) -> dict[str, Any]:
    system_prompt = VIEWS_PROMPT if kind == "views" else LIABILITIES_PROMPT

    response = _client().messages.create(
        model="claude-haiku-4-5",
        max_tokens=1024,
        system=[
            {
                "type": "text",
                "text": system_prompt,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": text}],
    )

    raw = response.content[0].text.strip()
    # Strip markdown code fences if the model wraps the JSON in ```json ... ```
    if raw.startswith("```"):
        lines = raw.splitlines()
        # Drop the opening fence line (```json or ```) and the closing ``` line
        inner_lines = lines[1:]
        if inner_lines and inner_lines[-1].strip() == "```":
            inner_lines = inner_lines[:-1]
        raw = "\n".join(inner_lines).strip()
    return json.loads(raw)
