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
from lightgbm import (
    LGBMClassifier,
    LGBMRegressor,
)
from liger.tpot.spaces import (
    Derived,
    Field,
    Spec,
    DEFAULT,
    N_JOBS,
    RANDOM_STATE,
)


@dataclass(frozen=True, kw_only=True)
class LGBMClassifierSpec(Spec):
    estimator_cls = LGBMClassifier

    boosting_type: Field | str = DEFAULT
    num_leaves: Field | int = DEFAULT
    max_depth: Field | int = DEFAULT
    learning_rate: Field | float = DEFAULT
    n_estimators: Field | int = DEFAULT
    subsample_for_bin: Field | int = DEFAULT
    objective: Field | str | Callable | None = DEFAULT
    class_weight: Field | str | dict | None = DEFAULT
    min_split_gain: Field | float = DEFAULT
    min_child_weight: Field | float = DEFAULT
    min_child_samples: Field | int = DEFAULT
    subsample: Field | float = DEFAULT
    subsample_freq: Field | int = DEFAULT
    colsample_bytree: Field | float = DEFAULT
    reg_alpha: Field | float = DEFAULT
    reg_lambda: Field | float = DEFAULT
    random_state: Derived | int | None = RANDOM_STATE
    n_jobs: Derived | int | None = N_JOBS
    importance_type: Field | str = DEFAULT
    verbosity: Field | int = DEFAULT


@dataclass(frozen=True, kw_only=True)
class LGBMRegressorSpec(Spec):
    estimator_cls = LGBMRegressor

    boosting_type: Field | str = DEFAULT
    num_leaves: Field | int = DEFAULT
    max_depth: Field | int = DEFAULT
    learning_rate: Field | float = DEFAULT
    n_estimators: Field | int = DEFAULT
    subsample_for_bin: Field | int = DEFAULT
    objective: Field | str | Callable | None = DEFAULT
    class_weight: Field | str | dict | None = DEFAULT
    min_split_gain: Field | float = DEFAULT
    min_child_weight: Field | float = DEFAULT
    min_child_samples: Field | int = DEFAULT
    subsample: Field | float = DEFAULT
    subsample_freq: Field | int = DEFAULT
    colsample_bytree: Field | float = DEFAULT
    reg_alpha: Field | float = DEFAULT
    reg_lambda: Field | float = DEFAULT
    random_state: Derived | int | None = RANDOM_STATE
    n_jobs: Derived | int | None = N_JOBS
    importance_type: Field | str = DEFAULT
    verbosity: Field | int = DEFAULT
