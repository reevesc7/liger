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
from dataclasses import dataclass, fields, replace
import inspect
from types import MappingProxyType
from typing import ClassVar, Mapping, Self
from ConfigSpace import ConfigurationSpace
from tpot.search_spaces import SearchSpace
from tpot.search_spaces.nodes import EstimatorNode
from tpot.search_spaces.pipelines import WrapperPipeline
from .context import SearchSpaceContext
from .fields import as_field
from .gating import Gate, gate
from .parser import SpecParser


@dataclass(frozen=True, kw_only=True)
class Spec(ABC):
    estimator_cls: ClassVar[type]
    gates: ClassVar[Mapping[str, Gate]] = MappingProxyType({})

    def replace(self, **changes) -> Self:
        return replace(self, **changes)

    def compile(
        self,
        context: SearchSpaceContext,
    ) -> tuple[ConfigurationSpace, SpecParser]:
        bindings = {
            field.name: as_field(getattr(self, field.name)).bind(field.name, context)
            for field in fields(self)
        }
        hparams, conditions = gate(
            self.gates,
            bindings,
            inspect.signature(self.estimator_cls).parameters,
        )
        space = ConfigurationSpace()
        space.add(*hparams, *conditions)
        parser = SpecParser(tuple(
            arg
            for binding in bindings.values()
            for arg in binding.composed_args
        ))
        return space, parser

    def build(self, context: SearchSpaceContext) -> EstimatorNode:
        est_param = inspect.signature(self.estimator_cls).parameters.get("estimator")
        if (
            est_param is not None
            and est_param.default is inspect.Parameter.empty
            and "estimator" not in {field.name for field in fields(self)}
        ):
            raise TypeError(f"{self.estimator_cls.__name__!r} may only wrap an "
                f"estimator so cannot be a {EstimatorNode.__name__!r}")
        space, parser = self.compile(context)
        return EstimatorNode(self.estimator_cls, space, parser)

    def wrap_build(
        self,
        inner_space: SearchSpace,
        context: SearchSpaceContext,
    ) -> WrapperPipeline:
        if "estimator" not in inspect.signature(self.estimator_cls).parameters:
            raise TypeError(f"{self.estimator_cls.__name__!r} cannot wrap an estimator")
        space, parser = self.compile(context)
        if space.get("estimator") is not None:
            raise ValueError("An estimator was passed explicitly to "
                f"{self.estimator_cls.__name__!r}, so it cannot wrap another")
        return WrapperPipeline(self.estimator_cls, space, inner_space, parser)
