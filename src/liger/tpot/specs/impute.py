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


from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Protocol, runtime_checkable
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator
from sklearn.impute import (
    IterativeImputer,
    KNNImputer,
    SimpleImputer,
)
from liger.tpot.spaces import (
    Derived,
    Field,
    Gate,
    In,
    IsInstance,
    Spec,
    DEFAULT,
    RANDOM_STATE,
)


@runtime_checkable
class SupportsReturnStd(Protocol):
    def predict(self, x, /, return_std) -> Any: ...


@dataclass(frozen=True, kw_only=True)
class IterativeImputerSpec(Spec):
    estimator_cls = IterativeImputer
    gates = MappingProxyType({
        "sample_posterior": Gate(IsInstance("estimator", SupportsReturnStd)),
        "fill_value": Gate(In("initial_strategy", frozenset({"constant"}))),
    })

    estimator: Field | BaseEstimator = DEFAULT
    missing_values: Field | float | int = DEFAULT
    sample_posterior: Field | bool = DEFAULT
    max_iter: Field | int = DEFAULT
    tol: Field | float = DEFAULT
    n_nearest_features: Field | int | None = DEFAULT
    initial_strategy: Field | str = DEFAULT
    fill_value: Field | float | int | str | None = DEFAULT
    imputation_order: Field | str = DEFAULT
    skip_complete: Field | bool = DEFAULT
    min_value: Field | float | ArrayLike = DEFAULT
    max_value: Field | float | ArrayLike = DEFAULT
    verbose: Field | int = DEFAULT
    random_state: Derived | int | None = RANDOM_STATE
    add_indicator: Field | bool = DEFAULT
    keep_empty_features: Field | bool = DEFAULT


@dataclass(frozen=True, kw_only=True)
class KNNImputerSpec(Spec):
    estimator_cls = KNNImputer

    missing_values: Field | float | int = DEFAULT
    n_neighbors: Field | int = DEFAULT
    weights: Field | str | None = DEFAULT
    metric: Field | str | Callable = DEFAULT
    copy: Field | bool = DEFAULT
    add_indicator: Field | bool = DEFAULT
    keep_empty_features: Field | bool = DEFAULT


@dataclass(frozen=True, kw_only=True)
class SimpleImputerSpec(Spec):
    estimator_cls = SimpleImputer
    gates = MappingProxyType({
        "fill_value": Gate(In("initial_strategy", frozenset({"constant"}))),
    })

    missing_values: Field | float | int | str | None = DEFAULT
    strategy: Field | str | Callable = DEFAULT
    fill_value: Field | float | int | str | None = DEFAULT
    copy: Field | bool = DEFAULT
    add_indicator: Field | bool = DEFAULT
    keep_empty_features: Field | bool = DEFAULT
