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
from types import MappingProxyType

from cfgspec import DEFAULT, Field, Gate, Spec
from cfgspec.rules import In, Is

from ._vocab import N_JOBS


@dataclass(frozen=True, kw_only=True)
class KNeighborsClassifierSpec(Spec):
    activations = MappingProxyType({
        "leaf_size": Gate(In("algorithm", frozenset({
            "auto",
            "ball_tree",
            "kd_tree",
        }))),
        "p": Gate(Is("metric", "minkowski")),
    })

    n_neighbors: Field | int = DEFAULT
    weights: Field | str | Callable | None = DEFAULT
    algorithm: Field | str = DEFAULT
    leaf_size: Field | int = DEFAULT
    p: Field | float | int = DEFAULT
    metric: Field | str | Callable = DEFAULT
    metric_params: Field | dict | None = DEFAULT
    n_jobs: Field | int | None = N_JOBS


@dataclass(frozen=True, kw_only=True)
class KNeighborsRegressorSpec(Spec):
    activations = MappingProxyType({
        "leaf_size": Gate(In("algorithm", frozenset({
            "auto",
            "ball_tree",
            "kd_tree",
        }))),
        "p": Gate(Is("metric", "minkowski")),
    })

    n_neighbors: Field | int = DEFAULT
    weights: Field | str | Callable | None = DEFAULT
    algorithm: Field | str = DEFAULT
    leaf_size: Field | int = DEFAULT
    p: Field | float | int = DEFAULT
    metric: Field | str | Callable = DEFAULT
    metric_params: Field | dict | None = DEFAULT
    n_jobs: Field | int | None = N_JOBS
