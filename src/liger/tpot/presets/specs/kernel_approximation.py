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
from sklearn.kernel_approximation import (
    Nystroem,
    RBFSampler,
)
from liger.tpot.presets import N_JOBS, RANDOM_STATE
from ._spec import Activation, Spec
from .typing import FField, IField, SField, IExtract, DefT, DEFAULT


@dataclass(frozen=True, kw_only=True)
class NystroemSpec(Spec):
    estimator_cls = Nystroem
    activations = MappingProxyType({
        "gamma": Activation("kernel", frozenset({
            "rbf",
            "laplacian",
            "poly",
            "polynomial",
            "chi2",
            "sigmoid",
        })),
        "coef0": Activation("kernel", frozenset({"poly", "polynomial", "sigmoid"})),
        "degree": Activation("kernel", frozenset({"poly", "polynomial"})),
    })

    kernel: SField | DefT = DEFAULT
    gamma: FField | None | DefT = DEFAULT
    coef0: FField | None | DefT = DEFAULT
    degree: FField | None | DefT = DEFAULT
    # kernel_params excluded for simplicity
    n_components: IField | DefT = DEFAULT
    random_state: IExtract | None = RANDOM_STATE
    n_jobs: IExtract | None = N_JOBS


@dataclass(frozen=True, kw_only=True)
class RBFSamplerSpec(Spec):
    estimator_cls = RBFSampler

    gamma: FField | SField | DefT = DEFAULT
    n_components: IField | DefT = DEFAULT
    random_state: IExtract | None = RANDOM_STATE
