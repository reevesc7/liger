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
from enum import IntEnum, auto
import inspect
from types import MappingProxyType
from typing import Any, Mapping
from ConfigSpace.conditions import InCondition
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    Constant,
    Hyperparameter,
    OrdinalHyperparameter,
)
from .binding import Binding, wrap, unwrap
from .fields import Default
from ._vocab import DEFAULT


CHParam = CategoricalHyperparameter | OrdinalHyperparameter | Constant


@dataclass(frozen=True)
class Activation:
    parent: str
    values: frozenset
    inactive_value: Any | Default = DEFAULT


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


def _get_gating_hparam(
    name: str,
    bindings: dict[str, Binding],
    parameters: MappingProxyType[str, inspect.Parameter],
) -> Hyperparameter:
    binding = bindings.get(name)
    if binding is None or len(binding.hparams) == 0:
        default = parameters[name].default
        if default is inspect.Parameter.empty:
            raise ValueError(f"A value must be provided for {name!r}")
        return Constant(name, wrap(default))
    if len(binding.hparams) == 1:
        return binding.hparams[0]
    raise TypeError(f"{name!r} is a composed argument "
        "and cannot be used for gating")


def _activation(
    hparam: Hyperparameter,
    activating: frozenset,
) -> ActivationType | list[Any]:
    choices = _choices(hparam)
    live_activating = [choice for choice in choices if unwrap(choice) in activating]
    if len(live_activating) == 0:
        return ActivationType.NEVER
    if len(live_activating) == len(choices):
        return ActivationType.ALWAYS
    return live_activating


def gate(
    activations: Mapping[str, Activation],
    bindings: dict[str, Binding],
    parameters: MappingProxyType[str, inspect.Parameter],
) -> tuple[list[Hyperparameter], list[InCondition]]:
    hparams: list[Hyperparameter] = []
    conditions: list[InCondition] = []
    for name, binding in bindings.items():
        if len(binding.hparams) == 0:
            continue
        activation = activations.get(name)
        if activation is None:
            hparams += binding.hparams
            continue
        parent_hparam = _get_gating_hparam(activation.parent, bindings, parameters)
        parent_activation = _activation(parent_hparam, activation.values)
        if parent_activation is ActivationType.NEVER:
            if activation.inactive_value is not DEFAULT:
                hparams.append(
                    Constant(name, wrap(activation.inactive_value))
                )
            continue
        if parent_activation is not ActivationType.ALWAYS:
            conditions += [
                InCondition(hparam, parent_hparam, parent_activation)
                for hparam in binding.hparams
            ]
        hparams += binding.hparams
    return hparams, conditions
