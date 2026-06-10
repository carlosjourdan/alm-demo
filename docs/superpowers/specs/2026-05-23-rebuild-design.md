# Rebuild — Design Spec

- **Date:** 2026-05-23
- **Status:** Approved (ready for implementation plan)
- **Replaces:** the current Dash app in `dash/` (kept side-by-side as legacy reference, not modified)

## 1. Goal

Build a web app that lets a **wealth advisor walk a client through how their stated views, combined with the client's liabilities, change a recommended portfolio**.

The current `dash/` app exposes Black-Litterman and ALM mechanics as a teaching dashboard. The rebuild keeps the same math but reframes the product around the advisor-client conversation: views and liabilities are inputs the client provides (often in natural language), and the screen tells the story of how each input shifts the answer.

## 2. Persona and primary action

- **Primary user:** wealth advisor presenting to a client.
- **Primary action each session:** express new client views, see the resulting portfolio.
- **Not in scope:** institutional ALM workflows, multi-client portfolio management, self-service retail.

## 3. The 5-stop narrative

The entire app is a single vertical narrative. There is no sidebar. A top step-indicator (1·2·3·4·5) shows progress and lets the advisor jump between stops; each stop has a "Continue →" button after its input is valid. Compute runs continuously over WebSocket as inputs change, so by the time the advisor clicks Continue, results are already current.

| # | Stop | Kind | What it shows |
|---|------|------|---------------|
| 1 | **Your views** | Input | Dual-mode entry (Describe / Form). Editable structured view cards. |
| 2 | **…shifted expected returns** | Effect | Bar comparison: market-implied prior vs. BL posterior. |
| 3 | **Target portfolio with no liabilities** | Anchor | Asset-only max-Sharpe optimum under BL returns. Teaching anchor for step 5. |
| 4 | **Your liabilities** | Input | Dual-mode entry (Describe / Form). Editable structured liability cards. |
| 5 | **…shifted the recommended portfolio** | Result | ALM-aware portfolio + side-by-side comparison with step 3 + metrics tile. |

Each input stop has the same dual-input pattern (see §6). Each effect/result stop renders charts via visx; visual treatment is intentionally **not specified** in this spec — it will be iterated after the skeleton works (see §10).

## 4. Architecture

```
┌─────────────────────────┐        WS /ws (compute)          ┌────────────────────────┐
│  frontend/              │ ───────────────────────────────► │  backend/              │
│  Vite + React + TS      │    {state} → {outputs} stream    │  FastAPI + uvicorn     │
│  visx · Tailwind        │                                  │  Python (uv)           │
│  Zustand store          │ ◄─── POST /parse (LLM) ────────► │  compute/ + parse/     │
└─────────────────────────┘                                  └────────────────────────┘
              │                                                          │
              │  static build (no Node server)                           │
              ▼                                                          ▼
       served by any static host                              reads ../data/global/*.pkl
                                                              (unchanged, shared with dash/)
```

**Transport: WebSocket.** Stateless per message — each client message carries the full app state (views, liabilities, settings); each server reply carries the full derived outputs. No server-side session storage.

**LLM parsing: separate REST endpoint.** Natural-language parsing happens via `POST /parse`, not over the WS channel, because it's a discrete async operation with a different latency profile and doesn't need the compute pipeline.

## 5. Backend (`backend/`)

### 5.1 Module layout

```
backend/
├── pyproject.toml
├── uv.lock
├── .python-version
└── app/
    ├── main.py            # FastAPI app, route wiring
    ├── ws.py              # WebSocket /ws handler
    ├── routes.py          # POST /parse, GET /health
    ├── schemas.py         # Pydantic models (shared by WS + /parse + compute)
    ├── compute/
    │   ├── __init__.py
    │   ├── data.py        # loads pickles from ../data/global/
    │   ├── bl.py          # Black-Litterman: market prior, posterior returns, posterior cov
    │   ├── alm.py         # AlmEfficientFrontier wrapper + extended-factor construction
    │   └── pipeline.py    # compute_outputs(state) -> outputs (the WS handler calls this)
    └── parse/
        ├── __init__.py
        ├── claude_parser.py   # Anthropic SDK; structured-output prompts for views & liabilities
        └── prompts.py         # the system prompts (one for views, one for liabilities)
```

### 5.2 Compute code source

`bl.py` and `alm.py` are **copied** (not symlinked or imported) from `dash/`. Rationale:

- Keeps `dash/` runnable as a frozen reference without coupling to the rebuild's evolution.
- Avoids a shared `compute/` Python package that both apps depend on (which would complicate `dash/`'s pyproject and `uv.lock`).
- Cost: a bug fix has to be applied twice. Acceptable because `dash/` is legacy and not actively developed.

Posterior covariance and `tau` consistency fixes from the recent commit `89fadda` are carried over.

### 5.3 Pydantic schemas (`app/schemas.py`)

```python
class View(BaseModel):
    name: str
    picking: dict[str, float]      # {risk_factor: weight}, e.g. {"MAG7": 1, "SP493": -1}
    expected_return: float          # excess return, decimal
    confidence: float               # 0..1

class Liability(BaseModel):
    name: str
    exposure: float                 # weight assigned to the synthetic factor
    idiosyncratic_vol: float        # annualized
    factor_loadings: dict[str, float]   # {risk_factor: loading}, like extended risk factors

class AppState(BaseModel):
    views: list[View]
    liabilities: list[Liability]
    allow_shorting: bool = False
    tau: float = 0.01
    delta: float = 2.5

class Outputs(BaseModel):
    mkt_returns: dict[str, float]
    bl_returns: dict[str, float]
    no_liability_weights: dict[str, float]   # step 3
    recommended_weights: dict[str, float]    # step 5 (ALM-aware)
    metrics: Metrics

class Metrics(BaseModel):
    expected_return: float
    expected_risk: float
    shortfall_flag: Literal["low", "medium", "high"]
```

These are the contract between the frontend, the WS handler, the compute pipeline, and the LLM parser. The parser returns objects that match `View` / `Liability` exactly — no special-case downstream code. The exact `Liability` field set will be finalized when porting `update_extended_risk_factors_store` from `dash/alm.py:205`; any field present in the current Dash flow stays in the schema.

### 5.4 `/ws` handler

On each incoming JSON message:
1. Validate as `AppState`.
2. Call `pipeline.compute_outputs(state) -> Outputs`.
3. Send `Outputs` back as JSON.

Errors (validation, infeasible solve, etc.) are returned as `{"error": "...", "code": "..."}` without closing the socket.

### 5.5 `/parse` endpoint

`POST /parse`:
```json
{ "kind": "views" | "liabilities", "text": "free-form prose" }
```

Returns:
```json
{ "items": [<View | Liability>, ...], "notes": "optional model-generated caveats" }
```

Uses the Anthropic SDK with `claude-haiku-4-5`. The system prompt instructs the model to return a JSON object matching the schema and to flag ambiguity in `notes`. Prompt caching is applied to the system prompt (it's identical across calls).

API key from `ANTHROPIC_API_KEY` env var.

## 6. Frontend (`frontend/`)

### 6.1 Stack

- **Build:** Vite
- **Language:** TypeScript
- **UI:** React (functional components, hooks)
- **State:** Zustand store with two slices — `inputs` (views, liabilities, settings) and `outputs` (latest compute result). A WS client middleware syncs inputs → server and outputs ← server.
- **Styling:** Tailwind
- **Charts:** visx (composed primitives — scales, axes, bars, paths)

### 6.2 Component layout

```
frontend/src/
├── App.tsx                # top-level: step indicator + active stop
├── main.tsx
├── store/
│   ├── store.ts           # Zustand store
│   ├── ws-client.ts       # WebSocket client + reconnect logic
│   └── types.ts           # mirrors backend Pydantic models
├── stops/
│   ├── Stop1Views.tsx
│   ├── Stop2Returns.tsx
│   ├── Stop3NoLiability.tsx
│   ├── Stop4Liabilities.tsx
│   └── Stop5Recommended.tsx
├── inputs/
│   ├── DualInput.tsx      # toggle + textarea + form, used by Stop 1 and Stop 4
│   ├── ViewsForm.tsx      # structured form for views (picking matrix)
│   ├── LiabilitiesForm.tsx# structured form for liabilities
│   └── parseClient.ts     # calls POST /parse
└── lib/
    ├── visx/              # thin wrappers around visx scales/axes for our color palette
    └── format.ts          # percentage/currency formatters
```

### 6.3 Dual-input pattern (`DualInput.tsx`)

Both stop 1 and stop 4 use the same component, parameterized by `kind: "views" | "liabilities"`.

- **Default mode: Describe.** A textarea, "Interpret →" button (or Cmd+Enter). Clicking calls `parseClient.ts → POST /parse`. While waiting, button is in a loading state.
- **After parse:** interpreted items appear below as editable cards (excess return / confidence / picking vector for views; exposure / idiosyncratic vol / factor loadings for liabilities). Each field is editable inline. There is a "+ add manually" affordance for missed items.
- **Form mode toggle:** flips to a structured table (picking-matrix for views, factor table for liabilities) that mirrors the current Dash UI exactly, for quant power users.
- **Both modes mutate the same store slice.** Toggling between them preserves data.

### 6.4 Progression mechanism

- **Step indicator** at top: pill bar showing 1·2·3·4·5 with the current stop highlighted. Each pill is clickable to jump.
- **Continue button** inside each stop. Disabled until the stop's inputs are valid (e.g., stop 1 requires at least one view, stop 4 requires at least one liability — or an explicit "no liabilities" toggle).
- **Reveal animation:** clicking "Continue →" or a step-indicator pill scrolls the target stop into view and fades it in (CSS transition). Previously-visited stops remain visible above; the advisor can scroll up to refer back. Unvisited stops are not yet rendered.

### 6.5 WS client behavior

- Open on app mount.
- Reconnect with exponential backoff on close (capped at 5s).
- Debounce outgoing state sends by 100ms to coalesce rapid edits.
- On reconnect, immediately re-send the current state to resync.
- Error responses (`{"error": "...", "code": "..."}`) are surfaced inline at the affected stop as a small banner; they do not advance the step indicator or overwrite the last good `Outputs`.

## 7. Repo layout

```
alm-demo/
├── backend/
├── frontend/
├── dash/                # legacy, untouched
├── data/                # unchanged, shared
├── data.xlsx            # source spreadsheet, unchanged
├── docs/superpowers/specs/2026-05-23-rebuild-design.md
├── README.md            # updated with three sections: dash/, backend/, frontend/
├── LICENSE
└── .gitignore           # adds backend/.venv, frontend/node_modules, .superpowers/
```

## 8. Data flow

1. Page loads. Frontend opens WS to `/ws`.
2. State store is empty (no views, no liabilities, `allow_shorting=false`). Frontend sends initial state; server returns market-prior outputs (everything downstream is zero/empty).
3. Advisor types views in stop 1 textarea → "Interpret" → `POST /parse` → structured view cards appear → store updates → WS send → server returns updated `Outputs` with `bl_returns` and `no_liability_weights` populated.
4. Advisor advances to stop 4, enters liabilities the same way. Store updates → WS send → server returns full `Outputs` including `recommended_weights` and `metrics`.
5. Any inline edit (excess return, confidence, exposure) propagates through the same path. WS round-trip is the only state-sync mechanism.

## 9. Testing

### 9.1 Backend
- **`compute/` unit tests** (pytest): given a known `AppState`, `pipeline.compute_outputs` returns expected `Outputs`. Includes BL posterior tests (with and without views) and ALM tests (with and without liabilities). Use a fixture loading `data/global/`.
- **`/parse` tests**: mock the Anthropic SDK. Verify that valid LLM output is returned as parsed Pydantic objects; invalid JSON surfaces a 422 with a `notes` field; missing required fields surfaces a 422.
- **`/ws` integration test**: a single test using FastAPI's `TestClient` that sends one state message and asserts the returned `Outputs` shape.

### 9.2 Frontend
- **Vitest** for the store + WS client logic. Tests cover: WS message handling, optimistic input updates, parse-result-merge, reconnect behavior.
- No visual regression tests yet (charts will iterate too rapidly).

### 9.3 Smoke / manual
- A one-liner script (`scripts/dev.sh`) starts both backend and frontend for local exercising.

## 10. Explicitly out of scope (v1)

- **Chart visual polish.** Each chart inside a stop renders with default visx styling; the design pass on each chart happens after the skeleton is working end-to-end.
- **Scroll-driven animation.** The reveal is a simple fade-in tied to the step indicator click. No IntersectionObserver, no scroll-bound effects.
- **PDF / screenshot export.**
- **Multi-portfolio, multi-client, persistence.** Single in-memory session per page load.
- **Auth, deployment, CI.** Local dev only. `README.md` documents `uv run` and `npm run dev`.

## 11. Risks and open questions deferred to implementation

- **LLM parse latency.** Claude Haiku averages ~1s; if the UI feels sluggish, we may switch to streaming responses or to a smaller deterministic parser for common patterns.
- **Liability translation.** Mapping *"$250k in 12 years for college"* to `Liability(exposure, idiosyncratic_vol, factor_loadings)` is a heuristic baked into the LLM prompt. The first implementation will use a hand-tuned prompt with worked examples; we'll iterate against real advisor scenarios.
- **Allow-shorting toggle placement.** Currently planned as a small option in the step indicator's settings menu; may move into stop 1 if it feels misplaced.
- **Stop 3 framing.** The "no-liabilities" portfolio is a teaching anchor; if advisors find it confusing in practice we may collapse it into stop 5 as a small "what we'd otherwise do" callout.

## 12. Definition of done (v1)

- A user can open the app at `localhost:5173`, see the step indicator at stop 1.
- They can type a sentence describing views, click Interpret, see structured cards, edit them, and click Continue.
- Stops 2, 3 render the expected charts (default visx styling) populated from real BL posterior outputs.
- They can type a sentence describing liabilities at stop 4, see structured cards, click Continue.
- Stop 5 renders the recommended portfolio + step-3 comparison + metrics tile.
- All inline edits trigger WS recompute within ~250ms.
- `dash/` still runs unchanged via `cd dash && uv run main.py`.
