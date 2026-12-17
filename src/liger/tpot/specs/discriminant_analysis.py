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
from typing import Any, Protocol

from cfgspec import DEFAULT, Field, Gate, Spec
from cfgspec.rules import In, Is
from numpy.typing import ArrayLike


class EstimatorLike(Protocol):
    def fit(self, x, y, /) -> Any: ...


@dataclass(frozen=True, kw_only=True)
class LinearDiscriminantAnalysisSpec(Spec):
    gates = MappingProxyType({
        "shrinkage": Gate(In("solver", frozenset({"lsqr", "eigen"}))
            & Is("covariance_estimator", None)),
    })

    solver: Field | str = DEFAULT
    shrinkage: Field | float | str | None = DEFAULT
    priors: Field | Sequence[Field | float] | ArrayLike | None = DEFAULT
    n_components: Field | int | None = DEFAULT
    store_covariance: Field | bool = DEFAULT
    tol: Field | float = DEFAULT
    covariance_estimator: Field | EstimatorLike | None = DEFAULT


@dataclass(frozen=True, kw_only=True)
class QuadraticDiscriminantAnalysisSpec(Spec):
    gates = MappingProxyType({
        "shrinkage": Gate(In("solver", frozenset({"eigen"}))
            & Is("covariance_estimator", None)),
    })

    solver: Field | str = DEFAULT
    shrinkage: Field | float | str | None = DEFAULT
    priors: Field | Sequence[Field | float] | ArrayLike | None = DEFAULT
    reg_param: Field | float = DEFAULT
    store_covariance: Field | bool = DEFAULT
    tol: Field | float = DEFAULT
    covariance_estimator: Field | EstimatorLike | None = DEFAULT
