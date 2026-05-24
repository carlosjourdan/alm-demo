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

LIABILITIES_PROMPT = """You parse a wealth advisor's free-text description of client liabilities (cash-flow goals) into structured JSON suitable for an ALM portfolio optimizer.

Available risk factors: MAG7, SP493, MSCI_EU, MSCI_JP, MSCI_CN, GFI.

Return a JSON object with this exact shape:
{
  "items": [
    {
      "name": "short label, 2-4 words",
      "exposure": <decimal, fraction of portfolio pinned to this liability bucket>,
      "idiosyncratic_vol": <annualized vol of the liability-matching synthetic asset>,
      "factor_loadings": {"<risk_factor>": <loading>, ...}
    }
  ],
  "notes": "optional caveats, or null"
}

Sign convention for `exposure` — the most important rule:
- POSITIVE exposure: a future cash OUTFLOW the client must fund. Examples: "college fund", "retirement spending", "loan payments", "tuition", "needs $X for Y", "liability", "obligation".
- NEGATIVE exposure: a future cash INFLOW or already-held asset that OFFSETS funding needs. Examples: "salary", "income", "dividends", "rental income", "pension", "social security", "owns a house worth", "asset", "inheritance expected", "bond coupons". These reduce the net liability the portfolio must match.
- An advisor describing a client's full picture often mixes both — emit one item per stream/asset, with the appropriate sign.

Heuristics for translation:
- Short horizon (< 5 yr): idiosyncratic_vol ~0.03, factor_loadings favor GFI (cash/short bonds).
- Medium horizon (5-15 yr): idiosyncratic_vol ~0.06, balanced loadings.
- Long horizon (> 15 yr): idiosyncratic_vol ~0.10, factor_loadings favor SP493 / MAG7.
- |Exposure| = item_amount / total_portfolio_value. If portfolio value unknown, infer reasonable proportions across all items so |exposures| sum to a sensible total (positives can exceed negatives; the optimizer handles both).

Return ONLY the JSON object, nothing else."""
