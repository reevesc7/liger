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
from sklearn.decomposition import (
    FastICA,
    PCA,
    TruncatedSVD,
)
from liger.tpot.presets import RANDOM_STATE
from ._spec import Activation, Spec
from .typing import BField, FField, IField, SField, IExtract, DefT, DEFAULT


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

    n_components: IField | None | DefT = DEFAULT
    algorithm: SField | DefT = DEFAULT
    whiten: BField | SField | DefT = DEFAULT
    fun: SField | DefT = DEFAULT
    # fun_args excluded for simplicity
    max_iter: IField | DefT = DEFAULT
    tol: FField | DefT = DEFAULT
    # w_init excluded for simplicity
    whiten_solver: SField | DefT = DEFAULT
    random_state: IExtract | None = RANDOM_STATE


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

    n_components: IField | FField | SField | None | DefT = DEFAULT
    whiten: BField | DefT = DEFAULT
    svd_solver: SField | DefT = DEFAULT
    tol: FField | DefT = DEFAULT
    iterated_power: IField | SField | DefT = DEFAULT
    n_oversamples: IField | DefT = DEFAULT
    power_iteration_normalizer: SField | DefT = DEFAULT
    random_state: IExtract | None = RANDOM_STATE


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

    n_components: IField | DefT = DEFAULT
    algorithm: SField | DefT = DEFAULT
    n_iter: IField | DefT = DEFAULT
    n_oversamples: IField | DefT = DEFAULT
    power_iteration_normalizer: SField | DefT = DEFAULT
    random_state: IExtract | None = RANDOM_STATE
    tol: FField | DefT = DEFAULT
