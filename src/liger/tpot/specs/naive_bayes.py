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
from numpy.typing import ArrayLike
from sklearn.naive_bayes import (
    BernoulliNB,
    GaussianNB,
    MultinomialNB,
)
from liger.tpot.spaces import (
    Field,
    Spec,
    DEFAULT,
)


@dataclass(frozen=True, kw_only=True)
class BernoulliNBSpec(Spec):
    estimator_cls = BernoulliNB

    alpha: Field | float | ArrayLike = DEFAULT
    force_alpha: Field | bool = DEFAULT
    binarize: Field | float | None = DEFAULT
    fit_prior: Field | bool = DEFAULT
    class_prior: Field | ArrayLike | None = DEFAULT


@dataclass(frozen=True, kw_only=True)
class GaussianNBSpec(Spec):
    estimator_cls = GaussianNB

    priors: Field | ArrayLike | None = DEFAULT
    var_smoothing: Field | float = DEFAULT


@dataclass(frozen=True, kw_only=True)
class MultinomialNBSpec(Spec):
    estimator_cls = MultinomialNB

    alpha: Field | float | ArrayLike = DEFAULT
    force_alpha: Field | bool = DEFAULT
    fit_prior: Field | bool = DEFAULT
    class_prior: Field | ArrayLike | None = DEFAULT
