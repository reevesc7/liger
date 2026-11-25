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
from typing import Callable, Literal
from numpy.typing import ArrayLike
from sklearn.decomposition import (
    FastICA,
    PCA,
    TruncatedSVD,
)
from liger.tpot.spaces import (
    Activation,
    Derived,
    Field,
    Spec,
    DEFAULT,
    RANDOM_STATE,
)


@dataclass(frozen=True, kw_only=True)
class FastICASpec(Spec):
    estimator_cls = FastICA
    activations = MappingProxyType({
        "whiten_solver": Activation("whiten", frozenset({
            True,
            "arbitrary-variance",
            "unit-variance",
        })),
    })

    n_components: Field | int | None = DEFAULT
    algorithm: Field | str = DEFAULT
    whiten: Field | str = DEFAULT
    fun: Field | Callable | str = DEFAULT
    fun_args: Field | dict | None = DEFAULT
    max_iter: Field | int = DEFAULT
    tol: Field | int = DEFAULT
    w_init: Field | ArrayLike | None = DEFAULT
    whiten_solver: Field | str = DEFAULT
    random_state: Derived | int | None = RANDOM_STATE


@dataclass(frozen=True, kw_only=True)
class PCASpec(Spec):
    estimator_cls = PCA
    activations = MappingProxyType({
        "tol": Activation("svd_solver", frozenset({"arpack"})),
        "iterated_power": Activation("svd_solver", frozenset({"randomized"})),
        "n_oversamples": Activation("svd_solver", frozenset({"randomized"})),
        "power_iteration_normalizer": Activation("svd_solver", frozenset({
            "randomized",
        })),
    })

    n_components: Field | int | float | Literal["mle"] | None = DEFAULT
    copy: Field | bool = DEFAULT
    whiten: Field | bool = DEFAULT
    svd_solver: Field | str = DEFAULT
    tol: Field | float = DEFAULT
    iterated_power: Field | int | Literal["auto"] = DEFAULT
    n_oversamples: Field | int = DEFAULT
    power_iteration_normalizer: Field | str = DEFAULT
    random_state: Derived | int | None = RANDOM_STATE


@dataclass(frozen=True, kw_only=True)
class TruncatedSVDSpec(Spec):
    estimator_cls = TruncatedSVD
    activations = MappingProxyType({
        "n_iter": Activation("svd_solver", frozenset({"randomized"})),
        "n_oversamples": Activation("svd_solver", frozenset({"randomized"})),
        "power_iteration_normalizer": Activation("svd_solver", frozenset({
            "randomized",
        })),
        "tol": Activation("svd_solver", frozenset({"arpack"})),
    })

    n_components: Field | int = DEFAULT
    algorithm: Field | str = DEFAULT
    n_iter: Field | int = DEFAULT
    n_oversamples: Field | int = DEFAULT
    power_iteration_normalizer: Field | str = DEFAULT
    random_state: Derived | int | None = RANDOM_STATE
    tol: Field | float = DEFAULT
