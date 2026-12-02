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
from sklearn.ensemble import (
    BaggingRegressor,
)
from liger.tpot.spaces import (
    Derived,
    Field,
    Gate,
    In,
    Not,
    Spec,
    DEFAULT,
    N_JOBS,
    RANDOM_STATE,
)


@dataclass(frozen=True, kw_only=True)
class BaggingRegressorSpec(Spec):
    estimator_cls = BaggingRegressor
    activations = MappingProxyType({
        "oob_score": Gate(In("bootstrap", frozenset({True}))),
    })

    n_estimators: Field | int = DEFAULT
    max_samples: Field | float | int | None = DEFAULT
    max_features: Field | float | int = DEFAULT
    bootstrap: Field | bool = DEFAULT
    bootstrap_features: Field | bool = DEFAULT
    oob_score: Field | bool = DEFAULT
    warm_start: Field | bool = DEFAULT
    n_jobs: Derived | int = N_JOBS
    random_state: Derived | int | None = RANDOM_STATE
