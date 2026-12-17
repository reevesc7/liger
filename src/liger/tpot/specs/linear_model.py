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


from collections.abc import Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Iterable, Protocol

from cfgspec import DEFAULT, Field, Gate, Spec
from cfgspec.rules import In, Is, Not
from numpy.typing import ArrayLike

from ._vocab import N_JOBS, RANDOM_STATE


class CVSplitterLike(Protocol):
    def split(self, x, y, groups, /) -> Any: ...
    def get_n_splits(self, x, y, groups, /) -> Any: ...


@dataclass(frozen=True, kw_only=True)
class ARDRegressionSpec(Spec):
    max_iter: Field | int = DEFAULT
    tol: Field | float = DEFAULT
    alpha_1: Field | float = DEFAULT
    alpha_2: Field | float = DEFAULT
    lambda_1: Field | float = DEFAULT
    lambda_2: Field | float = DEFAULT
    compute_score: Field | bool = DEFAULT
    threshold_lambda: Field | float = DEFAULT
    fit_intercept: Field | bool = DEFAULT
    copy_X: Field | bool = DEFAULT
    verbose: Field | bool = DEFAULT


@dataclass(frozen=True, kw_only=True)
class BayesianRidgeSpec(Spec):
    max_iter: Field | int = DEFAULT
    tol: Field | float = DEFAULT
    alpha_1: Field | float = DEFAULT
    alpha_2: Field | float = DEFAULT
    lambda_1: Field | float = DEFAULT
    lambda_2: Field | float = DEFAULT
    alpha_init: Field | float | None = DEFAULT
    lambda_init: Field | float | None = DEFAULT
    compute_score: Field | bool = DEFAULT
    fit_intercept: Field | bool = DEFAULT
    copy_X: Field | bool = DEFAULT
    verbose: Field | bool = DEFAULT


@dataclass(frozen=True, kw_only=True)
class ElasticNetSpec(Spec):
    alpha: Field | float = DEFAULT
    l1_ratio: Field | float = DEFAULT
    fit_intercept: Field | bool = DEFAULT
    precompute: (
        Field | bool | Sequence[Field | Sequence[Field | bool]] | ArrayLike
    ) = DEFAULT
    max_iter: Field | int = DEFAULT
    copy_X: Field | bool = DEFAULT
    tol: Field | float = DEFAULT
    warm_start: Field | bool = DEFAULT
    positive: Field | bool = DEFAULT
    random_state: Field | int | None = RANDOM_STATE
    selection: Field | str = DEFAULT


@dataclass(frozen=True, kw_only=True)
class ElasticNetCVSpec(Spec):
    l1_ratio: Field | float | list[Field | float] = DEFAULT
    eps: Field | float = DEFAULT
    alphas: Field | int | Sequence[Field | float] | ArrayLike = DEFAULT
    fit_intercept: Field | bool = DEFAULT
    precompute: (
        Field | bool | str | Sequence[Field | Sequence[Field | bool]] | ArrayLike
    ) = DEFAULT
    max_iter: Field | int = DEFAULT
    tol: Field | float = DEFAULT
    cv: Field | int | CVSplitterLike | Iterable | None = DEFAULT
    copy_X: Field | bool = DEFAULT
    verbose: Field | bool | int = DEFAULT
    n_jobs: Field | int | None = N_JOBS
    positive: Field | bool = DEFAULT
    random_state: Field | int | None = RANDOM_STATE
    selection: Field | str = DEFAULT


@dataclass(frozen=True, kw_only=True)
class LarsSpec(Spec):
    fit_intercept: Field | bool = DEFAULT
    verbose: Field | bool | int = DEFAULT
    precompute: (
        Field | bool | str | Sequence[Field | Sequence[Field | bool]] | ArrayLike
    ) = DEFAULT
    n_nonzero_coefs: Field | float | int = DEFAULT
    eps: Field | float = DEFAULT
    copy_X: Field | bool = DEFAULT
    fit_path: Field | bool = DEFAULT
    jitter: Field | float | None = DEFAULT
    random_state: Field | int | None = RANDOM_STATE


@dataclass(frozen=True, kw_only=True)
class LassoSpec(Spec):
    alpha: Field | float = DEFAULT
    fit_intercept: Field | bool = DEFAULT
    precompute: (
        Field | bool | Sequence[Field | Sequence[Field | bool]] | ArrayLike
    ) = DEFAULT
    copy_X: Field | bool = DEFAULT
    max_iter: Field | int = DEFAULT
    tol: Field | float = DEFAULT
    warm_start: Field | bool = DEFAULT
    positive: Field | bool = DEFAULT
    random_state: Field | int | None = RANDOM_STATE
    selection: Field | str = DEFAULT


@dataclass(frozen=True, kw_only=True)
class LassoLarsSpec(Spec):
    alpha: Field | float = DEFAULT
    fit_intercept: Field | bool = DEFAULT
    verbose: Field | bool | int = DEFAULT
    precompute: (
        Field | bool | str | Sequence[Field | Sequence[Field | bool]] | ArrayLike
    ) = DEFAULT
    max_iter: Field | int = DEFAULT
    eps: Field | float = DEFAULT
    copy_X: Field | bool = DEFAULT
    fit_path: Field | bool = DEFAULT
    positive: Field | bool = DEFAULT
    jitter: Field | float | None = DEFAULT
    random_state: Field | int | None = RANDOM_STATE


@dataclass(frozen=True, kw_only=True)
class LassoLarsCVSpec(Spec):
    fit_intercept: Field | bool = DEFAULT
    verbose: Field | bool | int = DEFAULT
    max_iter: Field | int = DEFAULT
    precompute: Field | bool | str = DEFAULT
    cv: Field | int | CVSplitterLike | Iterable | None = DEFAULT
    max_n_alphas: Field | int = DEFAULT
    n_jobs: Field | int | None = DEFAULT
    eps: Field | float = DEFAULT
    copy_X: Field | bool = DEFAULT
    positive: Field | bool = DEFAULT


@dataclass(frozen=True, kw_only=True)
class LogisticRegressionSpec(Spec):
    gates = MappingProxyType({
        "l1_ratio": Gate(In("solver", frozenset({"liblinear", "saga"}))),
        "intercept_scaling": Gate(
            Is("solver", "liblinear") & Is("fit_intercept", True)
        ),
        "verbose": Gate(In("solver", frozenset({"lbfgs", "liblinear"}))),
        "warm_start": Gate(Not("solver", "liblinear")),
    })

    # NOTE: Conditionals on 'solver' are complex and not fully implemented here
    #       - [x] 'l1_ratio must be 0.0 unless 'solver' in {"liblinear", "saga"}.
    #       - [ ] If 'solver' == "liblinear", 'l1_ratio' must be in {0.0, 1.0}.
    #       - [ ] If 'solver' == "liblinear", 'C' must be < infinity.
    C: Field | float = DEFAULT
    l1_ratio: Field | float = DEFAULT
    dual: Field | bool = DEFAULT
    tol: Field | float = DEFAULT
    fit_intercept: Field | bool = DEFAULT
    intercept_scaling: Field | float = DEFAULT
    class_weight: Field | str | dict = DEFAULT
    random_state: Field | int | None = RANDOM_STATE
    solver: Field | str = DEFAULT
    max_iter: Field | int = DEFAULT
    verbose: Field | int = DEFAULT
    warm_start: Field | bool = DEFAULT


@dataclass(frozen=True, kw_only=True)
class RidgeSpec(Spec):
    alpha: Field | float | Sequence[Field | float] | ArrayLike = DEFAULT
    fit_intercept: Field | bool = DEFAULT
    copy_X: Field | bool = DEFAULT
    max_iter: Field | int = DEFAULT
    tol: Field | float = DEFAULT
    solver: Field | str = DEFAULT
    positive: Field | bool = DEFAULT
    random_state: Field | int | None = RANDOM_STATE


@dataclass(frozen=True, kw_only=True)
class RidgeCVSpec(Spec):
    gates = MappingProxyType({
        "store_cv_results": Gate(Is("cv", None)),
        "alpha_per_target": Gate(Is("cv", None)),
    })

    alphas: Field | Sequence[Field | float] | ArrayLike = DEFAULT
    fit_intercept: Field | bool = DEFAULT
    scoring: Field | str | Callable | None = DEFAULT
    cv: Field | int | CVSplitterLike | Iterable | None = DEFAULT
    gcv_mode: Field | str = DEFAULT
    store_cv_results: Field | bool = DEFAULT
    alpha_per_target: Field | bool = DEFAULT


@dataclass(frozen=True, kw_only=True)
class SGDClassifierSpec(Spec):
    gates = MappingProxyType({
        "l1_ratio": Gate(Is("penalty", "elasticnet")),
        "tol": Gate(Is("early_stopping", True)),
        "epsilon": Gate(In("loss", frozenset({
            "huber",
            "epsilon_insensitive",
            "squared_epsilon_insensitive",
        }))),
        "random_state": Gate(Is("shuffle", True)),
        "eta0": Gate(Not("learning_rate", "optimal")),
        "power_t": Gate(Is("learning_rate", "invscaling")),
        "validation_fraction": Gate(Is("early_stopping", True)),
        "n_iter_no_change": Gate(Is("early_stopping", True)),
    })

    loss: Field | str = DEFAULT
    penalty: Field | str | None = DEFAULT
    alpha: Field | float = DEFAULT
    l1_ratio: Field | float = DEFAULT
    fit_intercept: Field | bool = DEFAULT
    max_iter: Field | int = DEFAULT
    tol: Field | float | None = DEFAULT
    shuffle: Field | bool = DEFAULT
    verbose: Field | int = DEFAULT
    epsilon: Field | float = DEFAULT
    n_jobs: Field | int | None = N_JOBS
    random_state: Field | int | None = RANDOM_STATE
    # NOTE: 'learning_rate' may be in {"pa1", "pa2"} only if 'loss' == "hinge".
    learning_rate: Field | str = DEFAULT
    eta0: Field | float = DEFAULT
    power_t: Field | float = DEFAULT
    early_stopping: Field | bool = DEFAULT
    validation_fraction: Field | float = DEFAULT
    n_iter_no_change: Field | int = DEFAULT
    class_weight: Field | str | dict | None = DEFAULT
    warm_start: Field | bool = DEFAULT
    average: Field | bool | int = DEFAULT


@dataclass(frozen=True, kw_only=True)
class SGDRegressorSpec(Spec):
    gates = MappingProxyType({
        "l1_ratio": Gate(Is("penalty", "elasticnet")),
        "tol": Gate(Is("early_stopping", True)),
        "epsilon": Gate(In("loss", frozenset({
            "huber",
            "epsilon_insensitive",
            "squared_epsilon_insensitive",
        }))),
        "random_state": Gate(Is("shuffle", True)),
        "eta0": Gate(Not("learning_rate", "optimal")),
        "power_t": Gate(Is("learning_rate", "invscaling")),
        "validation_fraction": Gate(Is("early_stopping", True)),
        "n_iter_no_change": Gate(Is("early_stopping", True)),
    })

    loss: Field | str = DEFAULT
    penalty: Field | str | None = DEFAULT
    alpha: Field | float = DEFAULT
    l1_ratio: Field | float = DEFAULT
    fit_intercept: Field | bool = DEFAULT
    max_iter: Field | int = DEFAULT
    tol: Field | float | None = DEFAULT
    shuffle: Field | bool = DEFAULT
    verbose: Field | int = DEFAULT
    epsilon: Field | float = DEFAULT
    random_state: Field | int | None = RANDOM_STATE
    # NOTE: 'learning_rate' may be in {"pa1", "pa2"} only if
    #       'loss' == "epsilon_insensitive".
    learning_rate: Field | str = DEFAULT
    eta0: Field | float = DEFAULT
    power_t: Field | float = DEFAULT
    early_stopping: Field | bool = DEFAULT
    validation_fraction: Field | float = DEFAULT
    n_iter_no_change: Field | int = DEFAULT
    warm_start: Field | bool = DEFAULT
    average: Field | bool | int = DEFAULT
