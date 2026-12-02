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
from numpy.typing import ArrayLike
from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
)
from liger.tpot.spaces import (
    Derived,
    Field,
    Spec,
    DEFAULT,
    RANDOM_STATE,
)


@dataclass(frozen=True, kw_only=True)
class DecisionTreeClassifierSpec(Spec):
    estimator_cls = DecisionTreeClassifier

    criterion: Field | str = DEFAULT
    splitter: Field | str = DEFAULT
    max_depth: Field | int | None = DEFAULT
    min_samples_split: Field | float | int = DEFAULT
    min_samples_leaf: Field | float | int = DEFAULT
    min_weight_fraction_leaf: Field | float = DEFAULT
    max_features: Field | float | int | str | None = DEFAULT
    random_state: Derived | int | None = RANDOM_STATE
    max_leaf_nodes: Field | int | None = DEFAULT
    min_impurity_decrease: Field | float = DEFAULT
    class_weight: Field | str | dict | list[dict] | None = DEFAULT
    ccp_alpha: Field | float = DEFAULT
    monotonic_cst: Field | ArrayLike | None = DEFAULT


@dataclass(frozen=True, kw_only=True)
class DecisionTreeRegressorSpec(Spec):
    estimator_cls = DecisionTreeRegressor

    criterion: Field | str = DEFAULT
    splitter: Field | str = DEFAULT
    max_depth: Field | int | None = DEFAULT
    min_samples_split: Field | float | int = DEFAULT
    min_samples_leaf: Field | float | int = DEFAULT
    min_weight_fraction_leaf: Field | float = DEFAULT
    max_features: Field | float | int | str | None = DEFAULT
    random_state: Derived | int | None = RANDOM_STATE
    max_leaf_nodes: Field | int | None = DEFAULT
    min_impurity_decrease: Field | float = DEFAULT
    ccp_alpha: Field | float = DEFAULT
    monotonic_cst: Field | ArrayLike | None = DEFAULT
