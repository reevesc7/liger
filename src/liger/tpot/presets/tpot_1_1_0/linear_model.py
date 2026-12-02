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


from liger.tpot.spaces import (
    searched_b,
    searched_c,
    searched_f,
    searched_i,
)
from liger.tpot.specs import linear_model as specs


ARD_REGRESSION = specs.ARDRegressionSpec(
    alpha_1=searched_f((1.0e-10, 1.0e-3), log=True),
    alpha_2=searched_f((1.0e-10, 1.0e-3), log=True),
    lambda_1=searched_f((1.0e-10, 1.0e-3), log=True),
    lambda_2=searched_f((1.0e-10, 1.0e-3), log=True),
    threshold_lambda=searched_i((1 * 10 ** 3, 1 * 10 ** 5)),
)

ELASTIC_NET = specs.ElasticNetSpec(
    alpha=searched_f((0.0, 1.0)),
    l1_ratio=searched_f((0.0, 1.0)),
)

ELASTIC_NET_CV = specs.ElasticNetCVSpec(
    l1_ratio=[value * 0.05 for value in range(21)],
)

LARS = specs.LarsSpec()

LASSO = specs.LassoSpec(
    alpha=searched_f((0.0, 1.0)),
    fit_intercept=True,
    tol=0.0001,
)

LASSO_LARS = specs.LassoLarsSpec(
    alpha=searched_f((0.0, 1.0)),
    eps=searched_f((1.0e-5, 1.0e-1), log=True),
)

LASSO_LARS_CV = specs.LassoLarsCVSpec()

LOGISTIC_REGRESSION = specs.LogisticRegressionSpec(
    C=searched_f((0.01, 1.0e5), log=True),
    l1_ratio=searched_f((0.0, 1.0)),
    dual=False,
    solver="saga",
    class_weight=searched_c((None, "balanced")),
    max_iter=1000,
)

PASSIVE_AGGRESSIVE_CLASSIFIER = specs.SGDClassifierSpec(
    loss=searched_c(("hinge", "squared_hinge")),
    penalty=None,
    learning_rate=searched_c(("pa1", "pa2")),
    eta0=searched_f((1.0e-5, 10), log=True),
    average=searched_b(),
)

RIDGE = specs.RidgeSpec(
    alpha=searched_f((0.0, 1.0)),
    fit_intercept=True,
    tol=searched_f((1.0e-5, 1.0e-1), log=True),
    solver=searched_c(("auto", "svd", "cholesky", "lsqr", "sparse_cg", "sag", "saga")),
)

RIDGE_CV = specs.RidgeCVSpec()

SGD_CLASSIFIER = specs.SGDClassifierSpec(
    loss="modified_huber",
    penalty="elasticnet",
    alpha=searched_f((1.0e-5, 0.01), log=True),
    l1_ratio=searched_f((0.0, 1.0)),
    fit_intercept=True,
    learning_rate=searched_c(("invscaling", "constant", "optimal")),
    eta0=searched_f((0.01, 1.0)),
    power_t=searched_f((1.0e-5, 100.0), log=True),
    class_weight=searched_c((None, "balanced")),
)

SGD_REGRESSOR = specs.SGDRegressorSpec(
    loss=searched_c((
        "epsilon_insensitive",
        "squared_epsilon_insensitive",
        "huber",
        "squared_error",
    )),
    penalty=searched_c(("l1", "l2", "elasticnet")),
    alpha=searched_f((1.0e-7, 1.0e-1), log=True),
    l1_ratio=searched_f((1.0e-7, 1.0), log=True),
    fit_intercept=True,
    epsilon=searched_f((1.0e-5, 1.0e-1), log=True),
    learning_rate=searched_c(("optimal", "invscaling", "constant")),
    eta0=searched_f((1.0e-7, 1.0e-1), log=True),
    power_t=searched_f((1.0e-5, 1.0), log=True),
    average=searched_b(),
)
