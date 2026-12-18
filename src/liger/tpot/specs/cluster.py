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
from typing import Any, Callable, Protocol

from cfgspec import DEFAULT, Field, Gate, Spec
from cfgspec.rules import In, Is
from numpy.typing import ArrayLike


class MemoryLike(Protocol):
    def cache(
        self,
        func,
        ignore,
        verbose,
        mmap_mode,
        cache_validation_callback,
        /,
    ) -> Any: ...


@dataclass(frozen=True, kw_only=True)
class FeatureAgglomerationSpec(Spec):
    gates = MappingProxyType({
        "n_clusters": Gate(Is("distance_threshold", None), None),
        "metric": Gate(In("linkage", frozenset({"complete", "average", "single"}))),
        "compute_full_tree": Gate(Is("distance_threshold", None)),
    })

    n_clusters: Field | int | None = DEFAULT
    # NOTE: If `linkage == "ward"`, must be in {"euclidean", "l2"}; default "euclidean"
    metric: Field | str | Callable = DEFAULT
    memory: Field | str | MemoryLike | None = DEFAULT
    connectivity: (
        Field | Sequence[Field | Sequence[Field | bool]] | ArrayLike | Callable | None
    ) = DEFAULT
    compute_full_tree: Field | bool | str = DEFAULT
    linkage: Field | str = DEFAULT
    pooling_func: Field | Callable = DEFAULT
    distance_threshold: Field | float | None = DEFAULT
    compute_distances: Field | bool = DEFAULT
