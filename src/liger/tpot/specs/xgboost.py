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
from typing import Callable
from numpy.typing import ArrayLike
from xgboost import (
    XGBClassifier,
    XGBRegressor,
)
from liger.tpot.spaces import (
    Derived,
    Field,
    Gate,
    Is,
    Spec,
    DEFAULT,
    N_JOBS,
    RANDOM_STATE,
)


@dataclass(frozen=True, kw_only=True)
class XGBClassifierSpec(Spec):
    estimator_cls = XGBClassifier
    gates = MappingProxyType({
        "max_cat_to_onehot": Gate(Is("enable_categorical", True)),
        "max_cat_threshold": Gate(Is("enable_categorical", True)),
    })

    n_estimators: Field | int = DEFAULT
    max_depth: Field | int = DEFAULT
    max_leaves: Field | int = DEFAULT
    max_bin: Field | int = DEFAULT
    grow_policy: Field | str = DEFAULT
    learning_rate: Field | float = DEFAULT
    verbosity: Field | int = DEFAULT
    objective: Field | str | Callable | None = DEFAULT
    booster: Field | str = DEFAULT
    tree_method: Field | str = DEFAULT
    n_jobs: Derived | int | None = N_JOBS
    gamma: Field | float = DEFAULT
    min_child_weight: Field | float = DEFAULT
    max_delta_step: Field | float = DEFAULT
    subsample: Field | float = DEFAULT
    sampling_method: Field | str = DEFAULT
    colsample_bytree: Field | float = DEFAULT
    colsample_bylevel: Field | float = DEFAULT
    colsample_bynode: Field | float = DEFAULT
    reg_alpha: Field | float = DEFAULT
    reg_lambda: Field | float = DEFAULT
    scale_pos_weight: Field | float = DEFAULT
    base_score: Field | float | list[float] | None = DEFAULT
    random_state: Derived | int | None = RANDOM_STATE
    missing: Field | float = DEFAULT
    num_parallel_tree: Field | int = DEFAULT
    monotone_constraints: (Field
        | str
        | dict[str, int]
        | Sequence[Field | int]
        | None) = DEFAULT
    interaction_constraints: (Field
        | Sequence[Field | Sequence[Field | int | str]]
        | None) = DEFAULT
    importance_type: Field | str = DEFAULT
    device: Field | str = DEFAULT
    validate_parameters: Field | bool = DEFAULT
    enable_categorical: Field | bool = DEFAULT
    feature_types: Field | Sequence[Field | str] = DEFAULT
    feature_weights: Field | ArrayLike = DEFAULT
    max_cat_to_onehot: Field | int = DEFAULT
    max_cat_threshold: Field | int = DEFAULT
    multi_strategy: Field | str = DEFAULT
    eval_metric: Field | str | list[Field | str | Callable] | Callable | None = DEFAULT
    early_stopping_rounds: Field | int = DEFAULT
    callbacks: Field | list[Field | Callable] = DEFAULT
    nthread: Field | int = DEFAULT


@dataclass(frozen=True, kw_only=True)
class XGBRegressorSpec(Spec):
    estimator_cls = XGBRegressor
    gates = MappingProxyType({
        "max_cat_to_onehot": Gate(Is("enable_categorical", True)),
        "max_cat_threshold": Gate(Is("enable_categorical", True)),
    })

    n_estimators: Field | int = DEFAULT
    max_depth: Field | int = DEFAULT
    max_leaves: Field | int = DEFAULT
    max_bin: Field | int = DEFAULT
    grow_policy: Field | str = DEFAULT
    learning_rate: Field | float = DEFAULT
    verbosity: Field | int = DEFAULT
    objective: Field | str | Callable | None = DEFAULT
    booster: Field | str = DEFAULT
    tree_method: Field | str = DEFAULT
    n_jobs: Derived | int | None = N_JOBS
    gamma: Field | float = DEFAULT
    min_child_weight: Field | float = DEFAULT
    max_delta_step: Field | float = DEFAULT
    subsample: Field | float = DEFAULT
    sampling_method: Field | str = DEFAULT
    colsample_bytree: Field | float = DEFAULT
    colsample_bylevel: Field | float = DEFAULT
    colsample_bynode: Field | float = DEFAULT
    reg_alpha: Field | float = DEFAULT
    reg_lambda: Field | float = DEFAULT
    scale_pos_weight: Field | float = DEFAULT
    base_score: Field | float | list[float] | None = DEFAULT
    random_state: Derived | int | None = RANDOM_STATE
    missing: Field | float = DEFAULT
    num_parallel_tree: Field | int = DEFAULT
    monotone_constraints: (Field
        | str
        | dict[str, int]
        | Sequence[Field | int]
        | None) = DEFAULT
    interaction_constraints: (Field
        | Sequence[Field | Sequence[Field | int | str]]
        | None) = DEFAULT
    importance_type: Field | str = DEFAULT
    device: Field | str = DEFAULT
    validate_parameters: Field | bool = DEFAULT
    enable_categorical: Field | bool = DEFAULT
    feature_types: Field | Sequence[Field | str] = DEFAULT
    feature_weights: Field | ArrayLike = DEFAULT
    max_cat_to_onehot: Field | int = DEFAULT
    max_cat_threshold: Field | int = DEFAULT
    multi_strategy: Field | str = DEFAULT
    eval_metric: Field | str | list[Field | str | Callable] | Callable | None = DEFAULT
    early_stopping_rounds: Field | int = DEFAULT
    callbacks: Field | list[Field | Callable] = DEFAULT
    nthread: Field | int = DEFAULT
