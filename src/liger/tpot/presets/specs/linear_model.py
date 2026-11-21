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
from sklearn.linear_model import (
    Lasso,
    LassoLars,
)
from liger.tpot.presets import RANDOM_STATE
from ._spec import Spec
from .typing import BField, FField, IField, SField, IExtract, DefT, DEFAULT


@dataclass(frozen=True, kw_only=True)
class LassoSpec(Spec):
    estimator_cls = Lasso

    alpha: FField | DefT = DEFAULT
    fit_intercept: BField | DefT = DEFAULT
    precompute: BField | DefT = DEFAULT
    max_iter: IField | DefT = DEFAULT
    tol: FField | DefT = DEFAULT
    positive: BField | DefT = DEFAULT
    random_state: IExtract | None = RANDOM_STATE
    selection: SField | DefT = DEFAULT


@dataclass(frozen=True, kw_only=True)
class LassoLarsSpec(Spec):
    estimator_cls = LassoLars

    alpha: FField | DefT = DEFAULT
    fit_intercept: BField | DefT = DEFAULT
    precompute: BField | SField | DefT = DEFAULT
    max_iter: IField | DefT = DEFAULT
    eps: FField | DefT = DEFAULT
    positive: BField | DefT = DEFAULT
    jitter: FField | None | DefT = DEFAULT
    random_state: IExtract | None = RANDOM_STATE
