import numpy as np
import pandas as pd

from app.compute.alm_frontier import AlmEfficientFrontier


def test_alm_pins_benchmark_weights():
    cov = pd.DataFrame(
        np.eye(4) * 0.04,
        index=["a", "b", "bench1", "bench2"],
        columns=["a", "b", "bench1", "bench2"],
    )
    expected_returns = pd.Series([0.05, 0.06, 0.04, 0.03], index=cov.index)

    ef = AlmEfficientFrontier(
        expected_returns=expected_returns,
        cov_matrix=cov,
        n_benchmark_assets=2,
        benchmkar_weights=[0.3, 0.2],
        weight_bounds=(0, 1),
    )
    weights = ef.min_volatility()

    assert weights["bench1"] == 0.3
    assert weights["bench2"] == 0.2
    assert abs((weights["a"] + weights["b"]) - 1.0) < 1e-6
