import warnings

import cvxpy as cp
import numpy as np
import pypfopt.objective_functions as objective_functions
from pypfopt.efficient_frontier import EfficientFrontier


class AlmEfficientFrontier(EfficientFrontier):
    def __init__(self, *args, n_benchmark_assets=0, benchmkar_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        benchmkar_weights = benchmkar_weights or []
        assert len(benchmkar_weights) == n_benchmark_assets
        assert n_benchmark_assets < self.n_assets
        self.n_benchmark_assets = n_benchmark_assets
        self.benchmark_weights = benchmkar_weights

    def _make_weight_sum_constraint(self, is_market_neutral):
        standard_assets_selector = [
            i < self.n_assets - self.n_benchmark_assets for i in range(self.n_assets)
        ]

        if is_market_neutral:
            portfolio_possible = np.any(self._lower_bounds < 0)
            if not portfolio_possible:
                warnings.warn(
                    "Market neutrality requires shorting - bounds have been amended",
                    RuntimeWarning,
                )
                self._map_bounds_to_constraints((-1, 1))
                del self._constraints[0]
                del self._constraints[0]
            self.add_constraint(lambda w: cp.sum(w[standard_assets_selector]) == 0)
        else:
            self.add_constraint(lambda w: cp.sum(w[standard_assets_selector]) == 1)

        for i in range(self.n_benchmark_assets):
            self.add_constraint(
                lambda w, i=i: w[(self.n_assets - self.n_benchmark_assets) + i]
                == self.benchmark_weights[i]
            )

        self._market_neutral = is_market_neutral

    def min_volatility(self):
        self._objective = objective_functions.portfolio_variance(
            self._w, self.cov_matrix
        )
        for obj in self._additional_objectives:
            self._objective += obj

        self._make_weight_sum_constraint(is_market_neutral=False)
        return self._solve_cvxpy_opt_problem()
