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
from typing import Callable

from cfgspec import DEFAULT, Field, Gate, Spec
from cfgspec.rules import In
from numpy.typing import ArrayLike


@dataclass(frozen=True, kw_only=True)
class KernelRidgeSpec(Spec):
    activations = MappingProxyType({
        "gamma": Gate(In("kernel", frozenset({
            "rbf",
            "laplacian",
            "poly",
            "polynomial",
            "chi2",
            "sigmoid",
        }))),
        "degree": Gate(In("kernel", frozenset({"poly", "polynomial"}))),
        "coef0": Gate(In("kernel", frozenset({"poly", "polynomial", "sigmoid"}))),
    })

    alpha: Field | float | Sequence[Field | float] | ArrayLike = DEFAULT
    kernel: Field | str | Callable = DEFAULT
    gamma: Field | float | None = DEFAULT
    degree: Field | float = DEFAULT
    coef0: Field | float = DEFAULT
    kernel_params: Field | dict | None = DEFAULT
