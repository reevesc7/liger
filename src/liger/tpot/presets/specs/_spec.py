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
import inspect
from types import MappingProxyType
from typing import Any, Callable, ClassVar, Mapping, Self
from ConfigSpace import ConfigurationSpace
from ConfigSpace.conditions import InCondition
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    Constant,
    Hyperparameter,
)
from tpot.search_spaces import nodes, pipelines, SearchSpace
from liger.tpot.presets._derived import resolve_value
from liger.tpot.presets._params import Param
from liger.tpot.search_space import SearchSpaceContext
from .typing import CHParam, DefT, DEFAULT


HParamParser = Callable[[dict[str, Any]], dict[str, Any]]
ParamMap = MappingProxyType[str, inspect.Parameter]
DefaultMap = Mapping[str, Callable[[ParamMap], Any]]


@dataclass(frozen=True)
class Activation:
    parent: str
    values: frozenset
    inactive_value: Any | DefT = DEFAULT


def _passthrough_hp_parser(hparams: dict[str, Any]) -> dict[str, Any]:
    return hparams


def _choices(hp: CHParam) -> set:
    if isinstance(hp, CategoricalHyperparameter):
        return set(hp.choices)
    if isinstance(hp, Constant):
        return {hp.value}
    return set(hp.sequence)


def _conditional(
    child: Hyperparameter,
    parent: Hyperparameter,
    activating: frozenset,
    inactive_value: Any | DefT = DEFAULT,
) -> list[Hyperparameter | InCondition]:
    if not isinstance(parent, CHParam):
        raise TypeError("'parent' must be a categorical hyperparameter, "
            f"got {type(parent).__name__!r}")
    parent_choices = _choices(parent)
    live_activating = activating & parent_choices
    live_activating = [value for value in parent_choices if value in activating]
    if len(live_activating) == 0:
        if inactive_value is DEFAULT:
            return []
        return [Constant(child.name, inactive_value)]
    if len(live_activating) == len(parent_choices):
        return [child]
    return [child, InCondition(child, parent, live_activating)]


@dataclass(frozen=True, kw_only=True)
class Spec:
    estimator_cls: ClassVar[type]
    activations: ClassVar[Mapping[str, Activation]] = MappingProxyType({})
    hparam_parser: ClassVar[HParamParser] = _passthrough_hp_parser
    default_map: ClassVar[DefaultMap] = MappingProxyType({})

    def replace(self, **changes) -> Self:
        return replace(self, **changes)

    def hyperparameters(self, context: SearchSpaceContext) -> dict[str, Hyperparameter]:
        hparams = {}
        for field in fields(self):
            value = resolve_value(getattr(self, field.name), context)
            if value is DEFAULT:
                continue
            if isinstance(value, Param):
                hparams[field.name] = value.bind(field.name, context)
            else:
                hparams[field.name] = Constant(field.name, value)
        return hparams

    @classmethod
    def _get_static_hparam_parser(cls) -> HParamParser:
        parser = inspect.getattr_static(cls, "hparam_parser")
        if isinstance(parser, staticmethod):
            return parser.__func__
        return parser

    def _get_default(self, name: str, params: ParamMap) -> Any:
        return self.default_map.get(name, lambda p: p[name].default)(params)

    def bind_as_cfg_space(self, context: SearchSpaceContext) -> ConfigurationSpace:
        hparams = self.hyperparameters(context)
        children = {
            name: hparams.pop(name)
            for name in self.activations
            if name in hparams
        }
        components = list(hparams.values())
        params = inspect.signature(self.estimator_cls).parameters
        for name, child in children.items():
            act = self.activations[name]
            parent = hparams.get(act.parent)
            if parent is None:
                parent = Constant(act.parent, self._get_default(act.parent, params))
            components += _conditional(child, parent, act.values, act.inactive_value)
        space = ConfigurationSpace()
        space.add(components)
        return space

    def bind(self, context: SearchSpaceContext) -> nodes.EstimatorNode:
        est_param = inspect.signature(self.estimator_cls).parameters.get("estimator")
        if (
            est_param is not None
            and est_param.default is inspect.Parameter.empty
            and "estimator" not in self.__dict__
        ):
            raise TypeError(f"{self.estimator_cls.__name__!r} may only wrap an "
                f"estimator so cannot be a {nodes.EstimatorNode.__name__!r}")
        return nodes.EstimatorNode(
            self.estimator_cls,
            self.bind_as_cfg_space(context),
            self._get_static_hparam_parser(),
        )

    def wrap_bind(
        self,
        inner_space: SearchSpace,
        context: SearchSpaceContext,
    ) -> pipelines.WrapperPipeline:
        if "estimator" not in inspect.signature(self.estimator_cls).parameters:
            raise TypeError(f"{self.estimator_cls.__name__!r} does not wrap an "
                f"estimator so cannot be a {pipelines.WrapperPipeline.__name__!r}")
        return pipelines.WrapperPipeline(
            self.estimator_cls,
            self.bind_as_cfg_space(context),
            inner_space,
            self._get_static_hparam_parser(),
        )
