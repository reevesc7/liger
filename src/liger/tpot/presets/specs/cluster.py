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
from typing import Any
import numpy as np
from sklearn.cluster import (
    FeatureAgglomeration,
)
from ._spec import Activation, Spec
from .typing import BField, FField, IField, SField, DefT, DEFAULT


def _feature_agglomeration_hp_parser(hparams: dict[str, Any]) -> dict[str, Any]:
    parsed = dict(hparams)
    parsed["pooling_func"] = getattr(np, parsed["pooling_func"])
    return parsed


@dataclass(frozen=True, kw_only=True)
class FeatureAgglomerationSpec(Spec):
    estimator_cls = FeatureAgglomeration
    activations = MappingProxyType({
        "n_clusters": Activation("distance_threshold", frozenset({None}), None),
        "metric": Activation("linkage", frozenset({"complete", "average", "single"})),
        "compute_full_tree": Activation("distance_threshold", frozenset({None})),
    })
    hparam_parser = _feature_agglomeration_hp_parser

    n_clusters: IField | None | DefT = DEFAULT
    metric: SField | DefT = DEFAULT
    # connectivity excluded for simplicity
    compute_full_tree: BField | SField | DefT = DEFAULT
    linkage: SField | DefT = DEFAULT
    pooling_func: SField = "mean"
    distance_threshold: FField | None | DefT = DEFAULT
