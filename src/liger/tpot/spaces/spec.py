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


from abc import ABC
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
import inspect
from types import MappingProxyType
from typing import Any, Callable, ClassVar, Mapping, Self
from ConfigSpace import ConfigurationSpace
import numpy as np
from liger import ToRng
from .fields import as_field
from .gating import Gate, gate
from .parser import KwargParser


@dataclass(frozen=True)
class CompiledSpec:
    target: Callable
    space: ConfigurationSpace
    parser: KwargParser

    def sample(self, seed: ToRng = None) -> dict[str, Any]:
        seed = np.random.default_rng(seed)
        self.space.seed(int(seed.integers(2 ** 32)))
        return self.parser(self.space.sample_configuration())


@dataclass(frozen=True, kw_only=True)
class Spec(ABC):
    gates: ClassVar[Mapping[str, Gate]] = MappingProxyType({})

    def replace(self, **changes) -> Self:
        return replace(self, **changes)

    def compile(
        self,
        target: Callable,
        context: Mapping[str, Any],
    ) -> CompiledSpec:
        bindings = {
            field.name: as_field(getattr(self, field.name)).bind(field.name, context)
            for field in fields(self)
        }
        hparams, conditions = gate(
            self.gates,
            bindings,
            inspect.signature(target).parameters,
        )
        space = ConfigurationSpace()
        space.add(*hparams, *conditions)
        parser = KwargParser(tuple(
            arg
            for binding in bindings.values()
            for arg in binding.composed_args
        ))
        return CompiledSpec(target, space, parser)
