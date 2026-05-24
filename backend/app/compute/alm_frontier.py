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

    def max_sharpe(self, risk_free_rate=0.0):
        """
        Override max_sharpe to inject ALM benchmark-pinning constraints.

        pypfopt's base max_sharpe does NOT call _make_weight_sum_constraint;
        it replaces self._constraints wholesale with transformed ones. We
        must inject ALM constraints (standard-asset sum and benchmark pins)
        directly into the transformed constraint set.

        In the Cornuejols-Tutuncu variable substitution, the solved variable
        is w_tilde = w / k, so after solving: weights = w_tilde / k.
        Constraints in the transformed problem must be scaled by k:
          - sum(w_tilde[standard]) == k   (instead of sum(all) == k)
          - w_tilde[benchmark_i] == benchmark_weights[i] * k
        """
        if not isinstance(risk_free_rate, (int, float)):
            raise ValueError("risk_free_rate should be numeric")

        if max(self.expected_returns) <= risk_free_rate:
            raise ValueError(
                "at least one of the assets must have an expected return exceeding the risk-free rate"
            )

        self._risk_free_rate = risk_free_rate

        self._objective = cp.quad_form(self._w, self.cov_matrix, assume_PSD=True)
        k = cp.Variable()

        if len(self._additional_objectives) > 0:
            warnings.warn(
                "max_sharpe transforms the optimization problem so additional objectives may not work as expected."
            )
        for obj in self._additional_objectives:
            self._objective += obj

        # Transform the existing bounds constraints (scaled by k).
        new_constraints = []
        for constr in self._constraints:
            if isinstance(constr, cp.constraints.nonpos.Inequality):
                if isinstance(
                    constr.args[0], cp.expressions.constants.constant.Constant
                ):
                    new_constraints.append(constr.args[1] >= constr.args[0] * k)
                else:
                    new_constraints.append(constr.args[0] <= constr.args[1] * k)
            elif isinstance(constr, cp.constraints.zero.Equality):
                new_constraints.append(constr.args[0] == constr.args[1] * k)
            else:
                raise TypeError(
                    "Please check that your constraints are in a suitable format"
                )

        # Identify standard vs benchmark asset indices.
        n_standard = self.n_assets - self.n_benchmark_assets
        standard_selector = list(range(n_standard))

        # Transformed max-Sharpe problem with ALM constraints:
        #   (mu - rf)^T w == 1   (return normalisation)
        #   sum(w[standard]) == k  (standard assets sum to k in transformed space)
        #   w[benchmark_i] == benchmark_weight_i * k  (pinned exposures)
        #   k >= 0
        self._constraints = [
            (self.expected_returns - risk_free_rate).T @ self._w == 1,
            cp.sum(self._w[standard_selector]) == k,
            k >= 0,
        ] + new_constraints

        for i in range(self.n_benchmark_assets):
            bench_idx = n_standard + i
            bw = self.benchmark_weights[i]
            self._constraints.append(self._w[bench_idx] == bw * k)

        self._solve_cvxpy_opt_problem()
        # Inverse-transform
        self.weights = (self._w.value / k.value).round(16) + 0.0
        return self._make_output_weights()

    def min_volatility(self):
        """Minimise the volatility of the standard-asset block (not the full extended
        portfolio). Pinned benchmark assets are fixed; this gives the correct
        'minimum feasible std-asset σ' for use as a probe floor."""
        n_std = self.n_assets - self.n_benchmark_assets
        cov = (
            self.cov_matrix
            if isinstance(self.cov_matrix, np.ndarray)
            else self.cov_matrix.values
        )
        std_cov = cov[:n_std, :n_std]
        std_indices = list(range(n_std))

        self._objective = cp.quad_form(self._w[std_indices], std_cov)
        for obj in self._additional_objectives:
            self._objective += obj

        self._make_weight_sum_constraint(is_market_neutral=False)
        return self._solve_cvxpy_opt_problem()

    def efficient_risk(self, target_volatility, market_neutral=False):
        """Maximise return for a target VOLATILITY of the standard-asset block.

        The pinned benchmark assets contribute to total portfolio variance but are
        not bounded by target_volatility — the user only controls the standard
        allocation. This matches the UI's mental model where the slider is the
        risk of the active investment decisions.
        """
        target_variance = target_volatility ** 2
        n_std = self.n_assets - self.n_benchmark_assets

        cov = (
            self.cov_matrix
            if isinstance(self.cov_matrix, np.ndarray)
            else self.cov_matrix.values
        )
        std_cov = cov[:n_std, :n_std]
        std_indices = list(range(n_std))

        self.add_constraint(
            lambda w: cp.quad_form(w[std_indices], std_cov) <= target_variance
        )
        self._objective = -self._w @ self.expected_returns
        self._make_weight_sum_constraint(market_neutral)
        return self._solve_cvxpy_opt_problem()
