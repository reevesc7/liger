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
from sklearn.neighbors import KNeighborsRegressor
from liger.tpot.presets import N_JOBS
from ._spec import Activation, Spec
from .typing import FField, IField, SField, IExtract, DefT, DEFAULT


@dataclass(frozen=True, kw_only=True)
class KNeighborsRegressorSpec(Spec):
    estimator_cls = KNeighborsRegressor
    activations = MappingProxyType({
        "leaf_size": Activation("algorithm", frozenset({
            "auto",
            "ball_tree",
            "kd_tree",
        })),
        "p": Activation("metric", frozenset({"minkowski"})),
    })

    n_neighbors: IField | DefT = DEFAULT
    weights: SField | None | DefT = DEFAULT
    algorithm: SField | DefT = DEFAULT
    p: FField | IField | DefT = DEFAULT
    metric: SField | DefT = DEFAULT
    n_jobs: IExtract = N_JOBS
