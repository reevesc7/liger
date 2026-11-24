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


from dataclasses import dataclass, fields, replace
from enum import IntEnum, auto
import inspect
from types import MappingProxyType
from typing import Any, ClassVar, Mapping, Self
from ConfigSpace import ConfigurationSpace
from ConfigSpace.conditions import InCondition
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    Constant,
    Hyperparameter,
    OrdinalHyperparameter,
)
from tpot.search_spaces import nodes, pipelines, SearchSpace
from liger.tpot.search_space import SearchSpaceContext
from liger.tpot.presets._fields import (
    Binding,
    ComposedArg,
    Default,
    ValueWrapper,
    DEFAULT,
    as_field,
)


CHParam = CategoricalHyperparameter | OrdinalHyperparameter | Constant


@dataclass(frozen=True)
class Activation:
    parent: str
    values: frozenset
    inactive_value: Any | Default = DEFAULT


def _unwrap(value: Any) -> Any:
    return value.value if isinstance(value, ValueWrapper) else value


def _choices(hparam: Hyperparameter) -> list:
    if not isinstance(hparam, CHParam):
        raise TypeError("'parent' must be a categorical hyperparameter, "
            f"got {type(hparam).__name__!r}")
    if isinstance(hparam, CategoricalHyperparameter):
        return list(hparam.choices)
    if isinstance(hparam, Constant):
        return [hparam.value]
    return list(hparam.sequence)


class ActivationType(IntEnum):
    NEVER = auto()
    ALWAYS = auto()


def _activation(
    hparam: Hyperparameter,
    activating: frozenset,
) -> ActivationType | list[Any]:
    choices = _choices(hparam)
    live_activating = [choice for choice in choices if _unwrap(choice) in activating]
    if len(live_activating) == 0:
        return ActivationType.NEVER
    if len(live_activating) == len(choices):
        return ActivationType.ALWAYS
    return live_activating


@dataclass(frozen=True)
class SpecParser:
    composed_args: tuple[ComposedArg, ...] = ()

    def __call__(self, kwargs: Mapping[str, Any]) -> dict[str, Any]:
        parsed = {key: _unwrap(value) for key, value in kwargs.items()}
        for composed in self.composed_args:
            active_keys = [key for key in composed.keys().values() if key in parsed]
            if len(active_keys) == 0:
                continue
            if len(active_keys) != len(composed.tags):
                raise ValueError(f"Key mismatch for {composed.name!r}: {active_keys}")
            parts = {tag: parsed.pop(key) for tag, key in composed.keys().items()}
            parsed[composed.name] = composed.combine(**parts)
        return parsed


@dataclass(frozen=True, kw_only=True)
class Spec:
    estimator_cls: ClassVar[type]
    activations: ClassVar[Mapping[str, Activation]] = MappingProxyType({})

    def replace(self, **changes) -> Self:
        return replace(self, **changes)

    def _sig_default(self, name: str) -> Any:
        return inspect.signature(self.estimator_cls).parameters[name].default

    def _get_gating_hparam(
        self,
        name: str,
        bindings: dict[str, Binding],
    ) -> Hyperparameter:
        binding = bindings.get(name)
        if binding is None or len(binding.hparams) == 0:
            return Constant(name, ValueWrapper(self._sig_default(name)))
        if len(binding.hparams) == 1:
            return binding.hparams[0]
        raise TypeError(f"{name!r} is a composed argument "
            "and cannot be used for gating")

    def _get_gated_hparams(
        self,
        bindings: dict[str, Binding],
    ) -> tuple[list[Hyperparameter], list[InCondition]]:
        hparams: list[Hyperparameter] = []
        conditions: list[InCondition] = []
        for name, binding in bindings.items():
            if len(binding.hparams) == 0:
                continue
            activation = self.activations.get(name)
            if activation is None:
                hparams += binding.hparams
                continue
            parent_hparam = self._get_gating_hparam(activation.parent, bindings)
            parent_activation = _activation(parent_hparam, activation.values)
            if parent_activation is ActivationType.NEVER:
                if activation.inactive_value is not DEFAULT:
                    hparams.append(
                        Constant(name, ValueWrapper(activation.inactive_value))
                    )
                continue
            if parent_activation is not ActivationType.ALWAYS:
                conditions += [
                    InCondition(hparam, parent_hparam, parent_activation)
                    for hparam in binding.hparams
                ]
            hparams += binding.hparams
        return hparams, conditions

    def _init_space_and_parser(
        self,
        context: SearchSpaceContext,
    ) -> tuple[ConfigurationSpace, SpecParser]:
        bindings = {
            field.name: as_field(getattr(self, field.name)).bind(field.name, context)
            for field in fields(self)
        }
        hparams, conditions = self._get_gated_hparams(bindings)
        space = ConfigurationSpace()
        space.add(*hparams, *conditions)
        parser = SpecParser(tuple(
            arg
            for binding in bindings.values()
            for arg in binding.composed_args
        ))
        return space, parser

    def build(self, context: SearchSpaceContext) -> nodes.EstimatorNode:
        est_param = inspect.signature(self.estimator_cls).parameters.get("estimator")
        if (
            est_param is not None
            and est_param.default is inspect.Parameter.empty
            and "estimator" not in {field.name for field in fields(self)}
        ):
            raise TypeError(f"{self.estimator_cls.__name__!r} may only wrap an "
                f"estimator so cannot be a {nodes.EstimatorNode.__name__!r}")
        space, parser = self._init_space_and_parser(context)
        return nodes.EstimatorNode(self.estimator_cls, space, parser)

    def wrap_build(
        self,
        inner_space: SearchSpace,
        context: SearchSpaceContext,
    ) -> pipelines.WrapperPipeline:
        if "estimator" not in inspect.signature(self.estimator_cls).parameters:
            raise TypeError(f"{self.estimator_cls.__name__!r} does not wrap an "
                f"estimator so cannot be a {pipelines.WrapperPipeline.__name__!r}")
        space, parser = self._init_space_and_parser(context)
        return pipelines.WrapperPipeline(self.estimator_cls, space, inner_space, parser)
