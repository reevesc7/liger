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
from typing import Callable
from sklearn.feature_selection import (
    RFE,
    SelectFromModel,
    SelectFwe,
    SelectPercentile,
    VarianceThreshold,
)
from liger.tpot.spaces import (
    Field,
    Spec,
    DEFAULT,
)


@dataclass(frozen=True, kw_only=True)
class RFESpec(Spec):
    estimator_cls = RFE

    n_features_to_select: Field | float | int | None = DEFAULT
    step: Field | float | int | None = DEFAULT
    verbose: Field | int = DEFAULT
    importance_getter: Field | str | Callable = DEFAULT


@dataclass(frozen=True, kw_only=True)
class SelectFromModelSpec(Spec):
    estimator_cls = SelectFromModel

    threshold: Field | float | str | None = DEFAULT
    prefit: Field | bool = DEFAULT
    norm_order: Field | float | int = DEFAULT
    max_features: Field | int | Callable | None = DEFAULT
    importance_getter: Field | str | Callable = DEFAULT


@dataclass(frozen=True, kw_only=True)
class SelectFweSpec(Spec):
    estimator_cls = SelectFwe

    score_func: Field | Callable = DEFAULT
    alpha: Field | float = DEFAULT


@dataclass(frozen=True, kw_only=True)
class SelectPercentileSpec(Spec):
    estimator_cls = SelectPercentile

    score_func: Field | Callable = DEFAULT
    percentile: Field | int = DEFAULT


@dataclass(frozen=True, kw_only=True)
class VarianceThresholdSpec(Spec):
    estimator_cls = VarianceThreshold

    threshold: Field | float = DEFAULT
