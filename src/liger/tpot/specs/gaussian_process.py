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
from numpy.typing import ArrayLike
from sklearn.gaussian_process import (
    kernels,
    GaussianProcessClassifier,
    GaussianProcessRegressor,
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
class GaussianProcessClassifierSpec(Spec):
    estimator_cls = GaussianProcessClassifier

    kernel: Field | kernels.Kernel | None = DEFAULT
    optimizer: Field | str | Callable | None = DEFAULT
    n_restarts_optimizer: Field | int = DEFAULT
    max_iter_predict: Field | int = DEFAULT
    warm_start: Field | bool = DEFAULT
    copy_X_train: Field | bool = DEFAULT
    random_state: Derived | int | None = RANDOM_STATE
    multi_class: Field | str = DEFAULT
    n_jobs: Derived | int | None = N_JOBS


@dataclass(frozen=True, kw_only=True)
class GaussianProcessRegressorSpec(Spec):
    estimator_cls = GaussianProcessRegressor

    kernel: Field | kernels.Kernel | None = DEFAULT
    alpha: Field | float | ArrayLike = DEFAULT
    optimizer: Field | str | Callable | None = DEFAULT
    n_restarts_optimizer: Field | int = DEFAULT
    normalize_y: Field | bool = DEFAULT
    copy_X_train: Field | bool = DEFAULT
    n_targets: Field | int | None = DEFAULT
    random_state: Derived | int | None = RANDOM_STATE
