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
from typing import Any, Callable, Protocol

from cfgspec import DEFAULT, Field, Gate, Spec
from cfgspec.rules import In, Is, Not
from numpy.typing import ArrayLike

from ._vocab import N_JOBS, RANDOM_STATE


class EstimatorLike(Protocol):
    def fit(self, x, y, /) -> Any: ...
    def predict_proba(self, x, /) -> Any: ...


@dataclass(frozen=True, kw_only=True)
class AdaBoostClassifierSpec(Spec):
    n_estimators: Field | int = DEFAULT
    learning_rate: Field | float = DEFAULT
    random_state: Field | int | None = RANDOM_STATE


@dataclass(frozen=True, kw_only=True)
class AdaBoostRegressorSpec(Spec):
    n_estimators: Field | int = DEFAULT
    learning_rate: Field | float = DEFAULT
    loss: Field | str = DEFAULT
    random_state: Field | int | None = RANDOM_STATE


@dataclass(frozen=True, kw_only=True)
class BaggingClassifierSpec(Spec):
    activations = MappingProxyType({
        "oob_score": Gate(Is("bootstrap", True)),
    })

    n_estimators: Field | int = DEFAULT
    max_samples: Field | float | int | None = DEFAULT
    max_features: Field | float | int = DEFAULT
    bootstrap: Field | bool = DEFAULT
    bootstrap_features: Field | bool = DEFAULT
    oob_score: Field | bool = DEFAULT
    warm_start: Field | bool = DEFAULT
    n_jobs: Field | int = N_JOBS
    random_state: Field | int | None = RANDOM_STATE
    verbose: Field | int = DEFAULT


@dataclass(frozen=True, kw_only=True)
class BaggingRegressorSpec(Spec):
    activations = MappingProxyType({
        "oob_score": Gate(Is("bootstrap", True)),
    })

    n_estimators: Field | int = DEFAULT
    max_samples: Field | float | int | None = DEFAULT
    max_features: Field | float | int = DEFAULT
    bootstrap: Field | bool = DEFAULT
    bootstrap_features: Field | bool = DEFAULT
    oob_score: Field | bool = DEFAULT
    warm_start: Field | bool = DEFAULT
    n_jobs: Field | int = N_JOBS
    random_state: Field | int | None = RANDOM_STATE
    verbose: Field | int = DEFAULT


@dataclass(frozen=True, kw_only=True)
class ExtraTreesClassifierSpec(Spec):
    activations = MappingProxyType({
        "oob_score": Gate(Is("bootstrap", True)),
        "max_samples": Gate(Is("bootstrap", True)),
    })

    n_estimators: Field | int = DEFAULT
    criterion: Field | str = DEFAULT
    max_depth: Field | int | None = DEFAULT
    min_samples_split: Field | float | int = DEFAULT
    min_samples_leaf: Field | float | int = DEFAULT
    min_weight_fraction_leaf: Field | float = DEFAULT
    max_features: Field | float | int | str | None = DEFAULT
    max_leaf_nodes: Field | int | None = DEFAULT
    min_impurity_decrease: Field | float = DEFAULT
    bootstrap: Field | bool = DEFAULT
    oob_score: Field | bool | Callable = DEFAULT
    n_jobs: Field | int = N_JOBS
    random_state: Field | int | None = RANDOM_STATE
    verbose: Field | int = DEFAULT
    warm_start: Field | bool = DEFAULT
    class_weight: Field | dict | list[dict] | str | None = DEFAULT
    ccp_alpha: Field | float = DEFAULT
    max_samples: Field | float | int | None = DEFAULT
    monotonic_cst: Field | Sequence[Field | int] | ArrayLike | None = DEFAULT


@dataclass(frozen=True, kw_only=True)
class ExtraTreesRegressorSpec(Spec):
    activations = MappingProxyType({
        "oob_score": Gate(Is("bootstrap", True)),
        "max_samples": Gate(Is("bootstrap", True)),
    })

    n_estimators: Field | int = DEFAULT
    criterion: Field | str = DEFAULT
    max_depth: Field | int | None = DEFAULT
    min_samples_split: Field | float | int = DEFAULT
    min_samples_leaf: Field | float | int = DEFAULT
    min_weight_fraction_leaf: Field | float = DEFAULT
    max_features: Field | float | int | str | None = DEFAULT
    max_leaf_nodes: Field | int | None = DEFAULT
    min_impurity_decrease: Field | float = DEFAULT
    bootstrap: Field | bool = DEFAULT
    oob_score: Field | bool | Callable = DEFAULT
    n_jobs: Field | int = N_JOBS
    random_state: Field | int | None = RANDOM_STATE
    verbose: Field | int = DEFAULT
    warm_start: Field | bool = DEFAULT
    ccp_alpha: Field | float = DEFAULT
    max_samples: Field | float | int | None = DEFAULT
    monotonic_cst: Field | Sequence[Field | int] | ArrayLike | None = DEFAULT


@dataclass(frozen=True, kw_only=True)
class GradientBoostingClassifierSpec(Spec):
    activations = MappingProxyType({
        "validation_fraction": Gate(Not("n_iter_no_change", None)),
        "tol": Gate(Not("n_iter_no_change", None)),
    })

    loss: Field | str = DEFAULT
    learning_rate: Field | float = DEFAULT
    n_estimators: Field | int = DEFAULT
    subsample: Field | float = DEFAULT
    min_samples_split: Field | float | int = DEFAULT
    min_samples_leaf: Field | float | int = DEFAULT
    min_weight_fraction_leaf: Field | float = DEFAULT
    max_depth: Field | int | None = DEFAULT
    min_impurity_decrease: Field | float = DEFAULT
    init: Field | EstimatorLike | str | None = DEFAULT
    random_state: Field | int | None = RANDOM_STATE
    max_features: Field | float | int | str | None = DEFAULT
    verbose: Field | int = DEFAULT
    max_leaf_nodes: Field | int | None = DEFAULT
    warm_start: Field | bool = DEFAULT
    validation_fraction: Field | float = DEFAULT
    n_iter_no_change: Field | int | None = DEFAULT
    tol: Field | float = DEFAULT
    ccp_alpha: Field | float = DEFAULT


@dataclass(frozen=True, kw_only=True)
class GradientBoostingRegressorSpec(Spec):
    activations = MappingProxyType({
        "alpha": Gate(In("loss", frozenset({"huber", "quantile"}))),
        "validation_fraction": Gate(Not("n_iter_no_change", None)),
        "tol": Gate(Not("n_iter_no_change", None)),
    })

    loss: Field | str = DEFAULT
    learning_rate: Field | float = DEFAULT
    n_estimators: Field | int = DEFAULT
    subsample: Field | float = DEFAULT
    min_samples_split: Field | float | int = DEFAULT
    min_samples_leaf: Field | float | int = DEFAULT
    min_weight_fraction_leaf: Field | float = DEFAULT
    max_depth: Field | int | None = DEFAULT
    min_impurity_decrease: Field | float = DEFAULT
    init: Field | EstimatorLike | str | None = DEFAULT
    random_state: Field | int | None = RANDOM_STATE
    max_features: Field | float | int | str | None = DEFAULT
    alpha: Field | float = DEFAULT
    verbose: Field | int = DEFAULT
    max_leaf_nodes: Field | int | None = DEFAULT
    warm_start: Field | bool = DEFAULT
    validation_fraction: Field | float = DEFAULT
    n_iter_no_change: Field | int | None = DEFAULT
    tol: Field | float = DEFAULT
    ccp_alpha: Field | float = DEFAULT


@dataclass(frozen=True, kw_only=True)
class HistGradientBoostingClassifierSpec(Spec):
    activations = MappingProxyType({
        "validation_fraction": Gate(Not("early_stopping", False)),
        "n_iter_no_change": Gate(Not("early_stopping", False)),
        "tol": Gate(Not("early_stopping", False)),
    })

    loss: Field | str = DEFAULT
    learning_rate: Field | float = DEFAULT
    max_iter: Field | int = DEFAULT
    max_leaf_nodes: Field | int | None = DEFAULT
    max_depth: Field | int | None = DEFAULT
    min_samples_leaf: Field | int = DEFAULT
    l2_regularization: Field | float = DEFAULT
    max_features: Field | float | None = DEFAULT
    max_bins: Field | int = DEFAULT
    categorical_features: (
        Field | str | Sequence[Field | bool | int | str] | ArrayLike | None
    ) = DEFAULT
    monotonic_cst: (
        Field | dict[str, int] | Sequence[Field | int] | ArrayLike | None
    ) = DEFAULT
    interaction_cst: Field | str | Sequence | None = DEFAULT
    warm_start: Field | bool = DEFAULT
    early_stopping: Field | bool | str = DEFAULT
    scoring: Field | str | Callable | None = DEFAULT
    validation_fraction: Field | float | None = DEFAULT
    n_iter_no_change: Field | int = DEFAULT
    tol: Field | float = DEFAULT
    verbose: Field | int = DEFAULT
    random_state: Field | int | None = RANDOM_STATE
    class_weight: Field | dict | str | None = DEFAULT


@dataclass(frozen=True, kw_only=True)
class HistGradientBoostingRegressorSpec(Spec):
    activations = MappingProxyType({
        "validation_fraction": Gate(Not("early_stopping", False)),
        "n_iter_no_change": Gate(Not("early_stopping", False)),
        "tol": Gate(Not("early_stopping", False)),
    })

    loss: Field | str = DEFAULT
    quantile: Field | float | None = DEFAULT
    learning_rate: Field | float = DEFAULT
    max_iter: Field | int = DEFAULT
    max_leaf_nodes: Field | int | None = DEFAULT
    max_depth: Field | int | None = DEFAULT
    min_samples_leaf: Field | int = DEFAULT
    l2_regularization: Field | float = DEFAULT
    max_features: Field | float | None = DEFAULT
    max_bins: Field | int = DEFAULT
    categorical_features: (
        Field | str | Sequence[Field | bool | int | str] | ArrayLike | None
    ) = DEFAULT
    monotonic_cst: (
        Field | dict[str, int] | Sequence[Field | int] | ArrayLike | None
    ) = DEFAULT
    interaction_cst: Field | str | Sequence | None = DEFAULT
    warm_start: Field | bool = DEFAULT
    early_stopping: Field | bool | str = DEFAULT
    scoring: Field | str | Callable | None = DEFAULT
    validation_fraction: Field | float | None = DEFAULT
    n_iter_no_change: Field | int = DEFAULT
    tol: Field | float = DEFAULT
    verbose: Field | int = DEFAULT
    random_state: Field | int | None = RANDOM_STATE


@dataclass(frozen=True, kw_only=True)
class RandomForestClassifierSpec(Spec):
    activations = MappingProxyType({
        "oob_score": Gate(Is("bootstrap", True)),
        "max_samples": Gate(Is("bootstrap", True)),
    })

    n_estimators: Field | int = DEFAULT
    criterion: Field | str = DEFAULT
    max_depth: Field | int | None = DEFAULT
    min_samples_split: Field | float | int = DEFAULT
    min_samples_leaf: Field | float | int = DEFAULT
    min_weight_fraction_leaf: Field | float = DEFAULT
    max_features: Field | float | int | str | None = DEFAULT
    max_leaf_nodes: Field | int | None = DEFAULT
    min_impurity_decrease: Field | float = DEFAULT
    bootstrap: Field | bool = DEFAULT
    oob_score: Field | bool | Callable = DEFAULT
    n_jobs: Field | int = N_JOBS
    random_state: Field | int | None = RANDOM_STATE
    verbose: Field | int = DEFAULT
    warm_start: Field | bool = DEFAULT
    class_weight: Field | dict | list[dict] | str | None = DEFAULT
    ccp_alpha: Field | float = DEFAULT
    max_samples: Field | float | int | None = DEFAULT
    monotonic_cst: Field | Sequence[Field | int] | ArrayLike | None = DEFAULT


@dataclass(frozen=True, kw_only=True)
class RandomForestRegressorSpec(Spec):
    activations = MappingProxyType({
        "oob_score": Gate(Is("bootstrap", True)),
        "max_samples": Gate(Is("bootstrap", True)),
    })

    n_estimators: Field | int = DEFAULT
    criterion: Field | str = DEFAULT
    max_depth: Field | int | None = DEFAULT
    min_samples_split: Field | float | int = DEFAULT
    min_samples_leaf: Field | float | int = DEFAULT
    min_weight_fraction_leaf: Field | float = DEFAULT
    max_features: Field | float | int | str | None = DEFAULT
    max_leaf_nodes: Field | int | None = DEFAULT
    min_impurity_decrease: Field | float = DEFAULT
    bootstrap: Field | bool = DEFAULT
    oob_score: Field | bool | Callable = DEFAULT
    n_jobs: Field | int = N_JOBS
    random_state: Field | int | None = RANDOM_STATE
    verbose: Field | int = DEFAULT
    warm_start: Field | bool = DEFAULT
    ccp_alpha: Field | float = DEFAULT
    max_samples: Field | float | int | None = DEFAULT
    monotonic_cst: Field | Sequence[Field | int] | ArrayLike | None = DEFAULT
