# liger - Helper functions for the Likert General Regressor project
# Copyright (C) 2024  Chris Reeves
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.


from cfgspec import Derived, searched_b, searched_f
import numpy as np
from numpy.typing import ArrayLike

from liger.tpot.specs import linear_model as specs


def alpha_max(X: ArrayLike, y: ArrayLike, **_) -> float:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    centered_X = X - X.mean(0)
    centered_y = y - y.mean(0)
    return np.abs(centered_X.T @ centered_y).max() / y.shape[0]


BAYESIAN_RIDGE = specs.BayesianRidgeSpec(
    alpha_1=searched_f(1e-6, 1e-3, log=True),
    alpha_2=searched_f(1e-6, 1e-3, log=True),
    lambda_1=searched_f(1e-6, 1e-3, log=True),
    lambda_2=searched_f(1e-6, 1e-3, log=True),
)

ELASTIC_NET = specs.ElasticNetSpec(
    alpha=searched_f(
        Derived(lambda **c: alpha_max(**c) * 1e-4),
        Derived(lambda **c: alpha_max(**c) * 1e2),
        log=True
    ),
    l1_ratio=searched_f(1e-2, 1.0, log=True),
    max_iter=5000,
)

LASSO = specs.LassoSpec(
    alpha=searched_f(
        Derived(lambda **c: alpha_max(**c) * 1e-4),
        Derived(alpha_max),
        log=True,
    ),
    fit_intercept=True,
    max_iter=5000,
    tol=0.0001,
)

LASSO_LARS = specs.LassoLarsSpec(
    alpha=searched_f(
        Derived(lambda **c: alpha_max(**c) * 1e-4),
        Derived(alpha_max),
        log=True,
    ),
    max_iter=5000,
)

RIDGE_CV = specs.RidgeCVSpec(
    alphas=[1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4],
)

RIDGE_CV_MULTI_OUTPUT = RIDGE_CV.replace(alpha_per_target=searched_b())
