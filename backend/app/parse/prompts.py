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
- Confidence: "very confident" = 0.9, "fairly confident" = 0.7, "leaning" = 0.5, "unsure" = 0.3.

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

Heuristics for translation:
- Short horizon (< 5 yr): idiosyncratic_vol ~0.03, factor_loadings favor GFI (cash/short bonds).
- Medium horizon (5-15 yr): idiosyncratic_vol ~0.06, balanced loadings.
- Long horizon (> 15 yr): idiosyncratic_vol ~0.10, factor_loadings favor SP493 / MAG7.
- Exposure = liability_amount / total_portfolio_value. If portfolio value unknown, infer reasonable proportions across goals so they sum to <= 1.

Return ONLY the JSON object, nothing else."""
