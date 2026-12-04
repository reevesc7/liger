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
from graphlib import TopologicalSorter
import inspect
from types import MappingProxyType
from typing import Any, Mapping
from ConfigSpace.conditions import (
    Condition,
    Conjunction,
)
from ConfigSpace.hyperparameters import (
    Constant,
    Hyperparameter,
)
from ._vocab import DEFAULT
from .binding import Binding, wrap
from .fields import Default
from .rules import Rule


def _get_gating_hparam(
    name: str,
    simple_hparams: dict[str, Hyperparameter],
    composed_hparams: set[str],
    parameters: MappingProxyType[str, inspect.Parameter],
) -> Hyperparameter:
    if (hparam := simple_hparams.get(name)) is not None:
        return hparam
    if name in composed_hparams:
        raise TypeError(f"{name!r} is a composed argument "
            "and cannot be used for gating")
    default = parameters[name].default
    if default is inspect.Parameter.empty:
        raise ValueError(f"A value must be provided for {name!r}")
    return Constant(name, wrap(default))


@dataclass(frozen=True)
class Gate:
    rule: Rule
    inactive_value: Any | Default = DEFAULT


def _topo_sorted_gates(gates: Mapping[str, Gate]) -> list[str]:
    graph = {name: gate.rule.parents() for name, gate in gates.items()}
    return list(TopologicalSorter(graph).static_order())


def gate(
    gates: Mapping[str, Gate],
    bindings: dict[str, Binding],
    parameters: MappingProxyType[str, inspect.Parameter],
) -> tuple[list[Hyperparameter], list[Condition | Conjunction]]:
    hparams: list[Hyperparameter] = []
    conditions: list[Condition | Conjunction] = []
    simple_hparams: dict[str, Hyperparameter] = {}
    composed_hparams: set[str] = set()
    gates_order = [name for name in _topo_sorted_gates(gates) if name in gates.keys()]
    for name in bindings.keys() - gates.keys():
        binding = bindings[name]
        if len(binding.hparams) == 0:
            continue
        hparams += binding.hparams
        if len(binding.hparams) == 1:
            simple_hparams[name] = binding.hparams[0]
        else:
            composed_hparams.add(name)
    for name in gates_order:
        binding = bindings[name]
        if len(binding.hparams) == 0:
            continue
        gate = gates[name]
        def lookup(n: str): return _get_gating_hparam(
            n,
            simple_hparams,
            composed_hparams,
            parameters,
        )
        is_actives = [gate.rule.is_active(hparam, lookup) for hparam in binding.hparams]
        if any(is_active is False for is_active in is_actives):
            if gate.inactive_value is not DEFAULT:
                hparams.append(Constant(name, wrap(gate.inactive_value)))
            continue
        active_conditions = [
            is_active
            for is_active in is_actives
            if not isinstance(is_active, bool)
        ]
        if len(active_conditions) != 0:
            if gate.inactive_value is not DEFAULT:
                raise ValueError(f"{name!r} has a non-default inactive value "
                    "and is conditionally active, which ConfigSpace cannot express")
            conditions += active_conditions
        hparams += binding.hparams
        if len(binding.hparams) == 1:
            simple_hparams[name] = binding.hparams[0]
        else:
            composed_hparams.add(name)
    return hparams, conditions
