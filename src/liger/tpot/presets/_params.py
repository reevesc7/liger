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
from typing import Any, Callable, Generic, TypeVar
from ConfigSpace import Categorical, Float, Integer
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    FloatHyperparameter,
    Hyperparameter,
    IntegerHyperparameter,
    OrdinalHyperparameter,
)
from liger.tpot.search_space import SearchSpaceContext
from ._derived import Derived, resolve_value


ADerived = Derived | Any
FDerived = Derived | float
IDerived = Derived | int


H = TypeVar("H", bound=Hyperparameter)


@dataclass(frozen=True, slots=True)
class Param(Generic[H]):
    factory: Callable[..., H]
    kwargs: dict[str, Any]

    def __init__(self, factory: Callable[..., H], **kwargs: Any) -> None:
        if "name" in kwargs:
            raise TypeError("'name' is assigned by the builder")
        object.__setattr__(self, "factory", factory)
        object.__setattr__(self, "kwargs", dict(kwargs))

    def bind(self, name: str, context: SearchSpaceContext) -> H:
        kwargs = {
            key: resolve_value(value, context)
            for key, value in self.kwargs.items()
        }
        return self.factory(name, **kwargs)


class CParam(Param[CategoricalHyperparameter | OrdinalHyperparameter]):
    __slots__ = ()

    def __init__(self, items: tuple[ADerived, ...], **kwargs: Any) -> None:
        super().__init__(Categorical, items=items, **kwargs)


class FParam(Param[FloatHyperparameter]):
    __slots__ = ()

    def __init__(self, bounds: tuple[FDerived, FDerived], **kwargs: Any) -> None:
        super().__init__(Float, bounds=bounds, **kwargs)


class IParam(Param[IntegerHyperparameter]):
    __slots__ = ()

    def __init__(self, bounds: tuple[IDerived, IDerived], **kwargs: Any) -> None:
        super().__init__(Integer, bounds=bounds, **kwargs)
