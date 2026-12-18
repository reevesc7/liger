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


from cfgspec import Composed, Derived, searched_b, searched_c, searched_f, searched_i
import numpy as np
from numpy.typing import ArrayLike

from liger.tpot.specs import (
    cluster,
    cross_decomposition,
    decomposition,
    ensemble,
    kernel_approximation,
    kernel_ridge,
    linear_model,
    multioutput,
    neighbors,
    neural_network,
    passthrough,
    preprocessing,
    svm,
)


########## REGRESSORS ##########


def fold_n_samples(X: ArrayLike, cv: int, **_) -> int:
    return np.asarray(X).shape[0] * (cv - 1) // cv


PLS_REGRESSION = cross_decomposition.PLSRegressionSpec(
    n_components=searched_i(1, Derived(lambda X, cv, **_: max(2, min(
        100,
        fold_n_samples(X, cv),
        X.shape[1],
    ))), log=True),
    scale=searched_b(),
)


BAGGING_REGRESSOR = ensemble.BaggingRegressorSpec(
    n_estimators=searched_i(3, 100, log=True),
    max_samples=searched_f(0.1, 1.0),
    max_features=searched_f(0.1, 1.0),
    bootstrap=searched_c(True, False),
    bootstrap_features=searched_c(True, False),
)


BAGGING_REGRESSOR_MORE_SAMPLES = BAGGING_REGRESSOR.replace(
    max_samples=searched_f(0.2, 1.0),
)


BAGGING_REGRESSOR_LESS_ESTIMATORS = BAGGING_REGRESSOR.replace(
    n_estimators=searched_i(3, 30, log=True),
)


def mean_mse(y: ArrayLike, **_) -> float:
    y = np.asarray(y)
    means = y.mean(axis=0)
    return np.mean((y - means) ** 2)


HIST_GRADIENT_BOOSTING_REGRESSOR = ensemble.HistGradientBoostingRegressorSpec(
    learning_rate=searched_f(1e-2, 0.5, log=True),
    max_iter=400,
    min_samples_leaf=searched_i(5, 100, log=True),
    max_leaf_nodes=searched_i(4, 64, log=True),
    l2_regularization=searched_f(1e-4, 1e1, log=True),
    max_features=searched_f(0.05, 0.8),
    early_stopping=searched_b(),
    validation_fraction=searched_f(0.1, 0.3),
    n_iter_no_change=searched_i(5, 30),
    tol=Derived(lambda **c: 1e-4 * mean_mse(**c)),
)


KERNEL_RIDGE = kernel_ridge.KernelRidgeSpec(
    alpha=searched_f(1e-5, 1e2, log=True),
    kernel=searched_c("poly", "rbf", "laplacian", "cosine"),
    gamma=searched_f(1e-5, 1e2, log=True),
    degree=searched_i(1, 3),
    coef0=searched_f(0.0, 1.0),
)


BAYESIAN_RIDGE = linear_model.BayesianRidgeSpec()


def alpha_max(X: ArrayLike, y: ArrayLike, **_) -> float:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    centered_X = X - X.mean(0)
    centered_y = y - y.mean(0)
    return np.abs(centered_X.T @ centered_y).max() / y.shape[0]


ELASTIC_NET = linear_model.ElasticNetSpec(
    alpha=searched_f(
        Derived(lambda **c: alpha_max(**c) * 1e-4),
        Derived(lambda **c: alpha_max(**c) * 1e2),
        log=True
    ),
    l1_ratio=searched_f(1e-2, 1.0, log=True),
    max_iter=5000,
)


LASSO = linear_model.LassoSpec(
    alpha=searched_f(
        Derived(lambda **c: alpha_max(**c) * 1e-4),
        Derived(lambda **c: alpha_max(**c) * 30.0),
        log=True,
    ),
    fit_intercept=True,
    max_iter=5000,
    tol=0.0001,
)


LASSO_LARS = linear_model.LassoLarsSpec(
    alpha=searched_f(
        Derived(lambda **c: alpha_max(**c) * 1e-4),
        Derived(lambda **c: alpha_max(**c) * 30.0),
        log=True,
    ),
    max_iter=5000,
    fit_path=False,
)


RIDGE_CV = linear_model.RidgeCVSpec(
    alphas=np.logspace(-3, 5, 17),
)


RIDGE_CV_MULTI_OUTPUT = RIDGE_CV.replace(alpha_per_target=searched_b())


MULTI_OUTPUT_REGRESSOR = multioutput.MultiOutputRegressorSpec()


K_NEIGHBORS_REGRESSOR = neighbors.KNeighborsRegressorSpec(
    n_neighbors=searched_i(
        1,
        Derived(lambda **c: min(100, fold_n_samples(**c))),
        log=True,
    ),
    weights=searched_c("uniform", "distance"),
    p=searched_i(1, 3),
    metric=searched_c("minkowski", "cosine"),
)


K_NEIGHBORS_REGRESSOR_LESS_NEIGHBORS = K_NEIGHBORS_REGRESSOR.replace(
    n_neighbors=searched_i(
        1,
        Derived(lambda **c: min(80, fold_n_samples(**c))),
        log=True,
    ),
)


def block(n_layers: int, layers_size: int) -> list[int]:
    return [layers_size] * n_layers


MLP_REGRESSOR = neural_network.MLPRegressorSpec(
    hidden_layer_sizes=Composed({
        "n_layers": searched_i(1, 3),
        "layers_size": searched_i(16, 512, log=True),
    }, block),
    activation=searched_c("tanh", "relu"),
    alpha=searched_f(1e-5, 1e2, log=True),
    learning_rate_init=searched_f(1e-4, 1e-2, log=True),
    max_iter=searched_i(200, 1000, log=True),
    tol=Derived(lambda **c: 1e-4 * mean_mse(**c)),
    early_stopping=searched_b(),
    validation_fraction=searched_f(0.1, 0.2),
    n_iter_no_change=32,
)


def mean_target_std(y: ArrayLike, **_) -> float:
    return np.asarray(y).std(axis=0).mean()


LINEAR_SVR = svm.LinearSVRSpec(
    epsilon=searched_f(
        Derived(lambda **c: 1e-4 * mean_target_std(**c)),
        Derived(lambda **c: 0.5 * mean_target_std(**c)),
        log=True,
    ),
    C=searched_f(1e-1, 1e4, log=True),
    loss=searched_c("epsilon_insensitive", "squared_epsilon_insensitive"),
    intercept_scaling=searched_f(1.0, 1e2, log=True),
    dual="auto",
    max_iter=5000,
)


SVR = svm.SVRSpec(
    kernel=searched_c("linear", "poly", "rbf"),
    degree=searched_i(1, 3),
    gamma=searched_f(1e-5, 1e2, log=True),
    coef0=searched_f(0.0, 1.0),
    C=searched_f(1e-2, 1e5, log=True),
    epsilon=searched_f(
        Derived(lambda **c: 1e-4 * mean_target_std(**c)),
        Derived(lambda **c: 0.5 * mean_target_std(**c)),
        log=True,
    ),
    shrinking=searched_b(),
    max_iter=80000,
)


SVR_NO_LINEAR = SVR.replace(
    kernel=searched_c("poly", "rbf"),
)


########## TRANSFORMERS ##########


FEATURE_AGGLOMERATION = cluster.FeatureAgglomerationSpec(
    n_clusters=searched_i(2, Derived(lambda X, **_: max(3, X.shape[1] // 2)), log=True),
    metric=searched_c("l1", "l2", "cosine"),
    linkage=searched_c("ward", "complete", "average"),
    pooling_func=searched_c(np.mean, np.median),
)


FAST_ICA = decomposition.FastICASpec(
    n_components=searched_i(2, Derived(lambda X, cv, **_: max(3, min(
        128,
        fold_n_samples(X, cv),
        X.shape[1],
    ))), log=True),
    algorithm=searched_c("parallel", "deflation"),
    fun=searched_c("logcosh", "exp", "cube"),
    max_iter=1000,
)


def keep_fraction(residual: float) -> float:
    return 1.0 - residual


PCA = decomposition.PCASpec(
    n_components=Composed(
        {"residual": searched_f(1e-3, 0.5, log=True)},
        keep_fraction,
    ),
    whiten=searched_b(),
)


TRUNCATED_SVD = decomposition.TruncatedSVDSpec(
    n_components=searched_i(1, Derived(lambda X, cv, **_: max(2, min(
        200,
        fold_n_samples(X, cv) - 1,
        X.shape[1] - 1,
    ))), log=True),
    algorithm=searched_c("arpack", "randomized"),
    n_iter=searched_i(2, 8),
    n_oversamples=searched_i(1, 30),
)


NYSTROEM = kernel_approximation.NystroemSpec(
    kernel=searched_c("linear", "poly", "rbf", "cosine", "laplacian"),
    gamma=searched_f(1e-5, 1e2, log=True),
    coef0=searched_f(0.0, 1.0),
    degree=searched_i(1, 3),
    n_components=searched_i(
        16,
        Derived(lambda **c: max(17, fold_n_samples(**c))),
        log=True,
    ),
)


RBF_SAMPLER = kernel_approximation.RBFSamplerSpec(
    gamma=searched_f(1e-4, 1e1, log=True),
    n_components=searched_i(32, 2048, log=True),
)


PASSTHROUGH = passthrough.LgPassthroughSpec()


BINARIZER = preprocessing.BinarizerSpec()


MAX_ABS_SCALER = preprocessing.MaxAbsScalerSpec()


MIN_MAX_SCALER = preprocessing.MinMaxScalerSpec()


NORMALIZER = preprocessing.NormalizerSpec(
    norm=searched_c("l1", "l2", "max"),
)


POWER_TRANSFORMER = preprocessing.PowerTransformerSpec()


QUANTILE_TRANSFORMER = preprocessing.QuantileTransformerSpec(
    n_quantiles=searched_i(
        10,
        Derived(lambda **c: max(11, fold_n_samples(**c))),
        log=True
    ),
    output_distribution=searched_c("uniform", "normal"),
)


ROBUST_SCALER = preprocessing.RobustScalerSpec(
    quantile_range=(searched_f(1.0, 30.0), searched_f(70.0, 99.0)),
)


STANDARD_SCALER = preprocessing.StandardScalerSpec()
