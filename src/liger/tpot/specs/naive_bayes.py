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

from cfgspec import DEFAULT, Field, Spec
from numpy.typing import ArrayLike


@dataclass(frozen=True, kw_only=True)
class BernoulliNBSpec(Spec):
    alpha: Field | float | Sequence[Field | float] | ArrayLike = DEFAULT
    force_alpha: Field | bool = DEFAULT
    binarize: Field | float | None = DEFAULT
    fit_prior: Field | bool = DEFAULT
    class_prior: Field | Sequence[Field | float] | ArrayLike | None = DEFAULT


@dataclass(frozen=True, kw_only=True)
class GaussianNBSpec(Spec):
    priors: Field | Sequence[Field | float] | ArrayLike | None = DEFAULT
    var_smoothing: Field | float = DEFAULT


@dataclass(frozen=True, kw_only=True)
class MultinomialNBSpec(Spec):
    alpha: Field | float | Sequence[Field | float] | ArrayLike = DEFAULT
    force_alpha: Field | bool = DEFAULT
    fit_prior: Field | bool = DEFAULT
    class_prior: Field | Sequence[Field | float] | ArrayLike | None = DEFAULT
