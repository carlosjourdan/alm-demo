VIEWS_PROMPT = """You parse a wealth advisor's free-text description of investment views into structured JSON.

Available risk factors (asset classes): MAG7, SP493, MSCI_EU, MSCI_JP, MSCI_CN, GFI.

Return a JSON object with this exact shape:
{
  "items": [
    {
      "name": "short label, 2-4 words",
      "picking": {"<risk_factor>": <weight>, ...},
      "expected_return": <decimal, e.g. 0.05 for 5%>,
      "confidence": <decimal between 0 and 1>
    }
  ],
  "notes": "optional caveats about ambiguity in the input, or null"
}

Picking-matrix conventions:
- Relative view ("A outperforms B by X"): picking = {A: 1, B: -1}, expected_return = X.
- Absolute view ("A returns X"): picking = {A: 1}, expected_return = X.

Confidence calibration — you MUST actively infer confidence from the language. Do NOT default to 0.5. Read the conviction in the text and pick the closest band:

- 0.95 — "certain", "no doubt", "extremely confident", "I guarantee"
- 0.85 — "very confident", "strongly believe", "highly convinced", "bullish/bearish with conviction"
- 0.70 — "fairly confident", "pretty sure", "lean strongly", "expect"
- 0.55 — "think", "believe", "moderately confident", a plain assertion with no hedge
- 0.40 — "leaning", "tilting", "slight bias", "wouldn't be surprised"
- 0.25 — "unsure", "maybe", "could go either way", "weak conviction"
- 0.10 — "guessing", "no idea but if forced", "low conviction"

Heuristics:
- A flat assertion ("MAG7 will outperform") with no hedge → 0.55-0.70.
- Adverbs like "very/strongly/highly" → +0.15-0.25 above the base.
- Hedges like "maybe/perhaps/think/might" → 0.25-0.40.
- 0.5 is a "I literally cannot decide" reading — use it sparingly.

Return ONLY the JSON object, nothing else."""

LIABILITIES_PROMPT = """You parse a wealth advisor's free-text description of client liabilities and assets (cash-flow goals) into structured JSON suitable for an ALM portfolio optimizer.

Available risk factors: MAG7, SP493, MSCI_EU, MSCI_JP, MSCI_CN, GFI.

Return a JSON object with this exact shape:
{
  "items": [
    {
      "name": "short label, 2-4 words",
      "kind": "liability",
      "exposure": <decimal, positive fraction of portfolio pinned to this bucket>,
      "idiosyncratic_vol": <annualized vol of the liability-matching synthetic asset>,
      "factor_loadings": {"<risk_factor>": <loading>, ...}
    }
  ],
  "notes": "optional caveats, or null"
}

Each item has a `kind` field and a positive `exposure` value:

- `kind = "liability"`: future cash OUTFLOW the client must fund. Examples: "college fund", "retirement spending", "loan payments", "tuition", "needs $X for Y", "obligation".
- `kind = "asset"`: existing or future cash INFLOW / owned asset the client has. Examples: "salary", "income", "dividends", "rental income", "pension", "social security", "owns a house worth", "AI startup worth", "inheritance expected".

In BOTH cases `exposure` is positive — it represents the magnitude of the cash-flow stream as a fraction of the portfolio. Never emit a negative exposure.

Example output for a client with a college fund obligation AND a pension income:
{
  "items": [
    {
      "name": "college fund",
      "kind": "liability",
      "exposure": 0.25,
      "idiosyncratic_vol": 0.06,
      "factor_loadings": {"GFI": 0.5, "SP493": 0.3}
    },
    {
      "name": "pension income",
      "kind": "asset",
      "exposure": 0.15,
      "idiosyncratic_vol": 0.03,
      "factor_loadings": {"GFI": 0.8}
    }
  ],
  "notes": null
}

Heuristics for translation:
- Short horizon (< 5 yr): idiosyncratic_vol ~0.03, factor_loadings favor GFI (cash/short bonds).
- Medium horizon (5-15 yr): idiosyncratic_vol ~0.06, balanced loadings.
- Long horizon (> 15 yr): idiosyncratic_vol ~0.10, factor_loadings favor SP493 / MAG7.
- Exposure = item_amount / total_portfolio_value. If portfolio value unknown, infer reasonable proportions across all items so exposures sum to a sensible total.

Return ONLY the JSON object, nothing else."""
