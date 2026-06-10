Black Litterman / ALM Portfolio Optimization

This repo hosts two applications:

- **`dash/`** — original Dash demo, kept as a frozen reference.
  ```bash
  cd dash && uv sync && uv run main.py
  ```
  Open http://127.0.0.1:8050/

- **`backend/` + `frontend/`** — wealth-advisor narrative app (FastAPI + static React). To run locally:
  ```bash
  # terminal 1 — backend
  cd backend && uv sync
  export ANTHROPIC_API_KEY=...   # required for the /parse LLM endpoint
  uv run uvicorn app.main:app --reload --port 8000

  # terminal 2 — frontend
  cd frontend && npm install && npm run dev
  ```
  Open http://localhost:5173/

Or use the convenience dev script:
```bash
./scripts/dev.sh
```

The two apps share the data files under `data/`.
