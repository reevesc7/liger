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
from typing import Any, Callable, Iterable, Protocol
from numpy.typing import ArrayLike
from sklearn.linear_model import (
    Lasso,
    LassoLars,
)
from liger.tpot.spaces import (
    Derived,
    Field,
    Spec,
    DEFAULT,
    RANDOM_STATE,
)


@dataclass(frozen=True, kw_only=True)
class LassoSpec(Spec):
    estimator_cls = Lasso

    alpha: Field | float = DEFAULT
    fit_intercept: Field | bool = DEFAULT
    precompute: Field | bool | ArrayLike = DEFAULT
    copy_X: Field | bool = DEFAULT
    max_iter: Field | int = DEFAULT
    tol: Field | float = DEFAULT
    warm_start: Field | bool = DEFAULT
    positive: Field | bool = DEFAULT
    random_state: Derived | int | None = RANDOM_STATE
    selection: Field | str = DEFAULT


@dataclass(frozen=True, kw_only=True)
class LassoLarsSpec(Spec):
    estimator_cls = LassoLars

    alpha: Field | float = DEFAULT
    fit_intercept: Field | bool = DEFAULT
    verbose: Field | bool | int = DEFAULT
    precompute: Field | bool | str | ArrayLike = DEFAULT
    max_iter: Field | int = DEFAULT
    eps: Field | float = DEFAULT
    copy_X: Field | bool = DEFAULT
    fit_path: Field | bool = DEFAULT
    positive: Field | bool = DEFAULT
    jitter: Field | float | None = DEFAULT
    random_state: Derived | int | None = RANDOM_STATE
