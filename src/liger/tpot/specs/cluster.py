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
from typing import Any, Callable, Literal, Protocol
from numpy.typing import ArrayLike
from sklearn.cluster import (
    FeatureAgglomeration,
)
from liger.tpot.spaces import (
    Field,
    Gate,
    In,
    Spec,
    DEFAULT,
)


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
    estimator_cls = FeatureAgglomeration
    activations = MappingProxyType({
        "n_clusters": Gate(In("distance_threshold", frozenset({None})), None),
        "metric": Gate(In("linkage", frozenset({"complete", "average", "single"}))),
        "compute_full_tree": Gate(In("distance_threshold", frozenset({None}))),
    })

    n_clusters: Field | int | None = DEFAULT
    metric: Field | str | Callable = DEFAULT
    memory: Field | str | MemoryLike | None = DEFAULT
    connectivity: Field | ArrayLike | Callable | None = DEFAULT
    compute_full_tree: Field | bool | Literal["auto"] = DEFAULT
    linkage: Field | str = DEFAULT
    pooling_func: Field | Callable = DEFAULT
    distance_threshold: Field | float | None = DEFAULT
    compute_distances: Field | bool = DEFAULT
