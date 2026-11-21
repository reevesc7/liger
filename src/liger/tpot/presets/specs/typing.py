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


from enum import StrEnum
from typing import Literal
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    Constant,
    OrdinalHyperparameter,
)
from liger.tpot.presets import CParam, FParam, IParam, Derived


CHParam = CategoricalHyperparameter | OrdinalHyperparameter | Constant


BField = CParam | bool
FField = FParam | float
IField = IParam | int
SField = CParam | str


IExtract = Derived | int


class _Default(StrEnum):
    DEFAULT = "DEFAULT"


DEFAULT = _Default.DEFAULT
DefT = Literal[_Default.DEFAULT]
