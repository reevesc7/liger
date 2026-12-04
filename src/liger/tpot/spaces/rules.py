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


from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Iterable
from ConfigSpace.conditions import (
    AndConjunction,
    Condition,
    Conjunction,
    EqualsCondition,
    InCondition,
    NotEqualsCondition,
    OrConjunction,
)
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    Constant,
    Hyperparameter,
    OrdinalHyperparameter,
)
from .binding import unwrap


def _choices(hparam: Hyperparameter) -> list:
    if isinstance(hparam, CategoricalHyperparameter):
        return list(hparam.choices)
    if isinstance(hparam, OrdinalHyperparameter):
        return list(hparam.sequence)
    if isinstance(hparam, Constant):
        return [hparam.value]
    raise TypeError("'parent' must be a categorical hyperparameter or constant, "
        f"got {type(hparam).__name__!r}")


def _choices_match(
    hparam: Hyperparameter,
    to_match: Iterable,
) -> bool | list[Any]:
    choices = _choices(hparam)
    live_activating = [choice for choice in choices if unwrap(choice) in to_match]
    if len(live_activating) == 0:
        return False
    if len(live_activating) == len(choices):
        return True
    return live_activating


class Rule(ABC):
    @abstractmethod
    def is_active(
        self,
        child: Hyperparameter,
        lookup: Callable[[str], Hyperparameter],
    ) -> bool | Condition | Conjunction: ...
    @abstractmethod
    def parents(self) -> set[str]: ...
    def __and__(self, other: "Rule") -> "AllOf": return AllOf((self, other))
    def __or__(self, other: "Rule") -> "AnyOf": return AnyOf((self, other))


@dataclass(frozen=True)
class AllOf(Rule):
    rules: tuple[Rule, ...]

    def is_active(
        self,
        child: Hyperparameter,
        lookup: Callable[[str], Hyperparameter],
    ) -> bool | Condition | Conjunction:
        conditions: list[Condition | Conjunction] = []
        for rule in self.rules:
            is_active = rule.is_active(child, lookup)
            if is_active is False:
                return is_active
            if is_active is not True:
                conditions.append(is_active)
        if len(conditions) == 0:
            return True
        return conditions[0] if len(conditions) == 1 else AndConjunction(*conditions)

    def parents(self) -> set[str]:
        return set(parent for rule in self.rules for parent in rule.parents())


@dataclass(frozen=True)
class AnyOf(Rule):
    rules: tuple[Rule, ...]

    def is_active(
        self,
        child: Hyperparameter,
        lookup: Callable[[str], Hyperparameter],
    ) -> bool | Condition | Conjunction:
        conditions: list[Condition | Conjunction] = []
        for rule in self.rules:
            is_active = rule.is_active(child, lookup)
            if is_active is True:
                return is_active
            if is_active is not False:
                conditions.append(is_active)
        if len(conditions) == 0:
            return False
        return conditions[0] if len(conditions) == 1 else OrConjunction(*conditions)

    def parents(self) -> set[str]:
        return set(parent for rule in self.rules for parent in rule.parents())


@dataclass(frozen=True)
class In(Rule):
    parent: str
    values: frozenset

    def is_active(
        self,
        child: Hyperparameter,
        lookup: Callable[[str], Hyperparameter],
    ) -> bool | InCondition:
        parent_hparam = lookup(self.parent)
        parent_matches = _choices_match(parent_hparam, self.values)
        if isinstance(parent_matches, bool):
            return parent_matches
        return InCondition(child, parent_hparam, parent_matches)

    def parents(self) -> set[str]:
        return {self.parent}


@dataclass(frozen=True)
class Is(Rule):
    parent: str
    value: Any

    def is_active(
        self,
        child: Hyperparameter,
        lookup: Callable[[str], Hyperparameter],
    ) -> bool | EqualsCondition:
        parent_hparam = lookup(self.parent)
        parent_matches = _choices_match(parent_hparam, {self.value})
        if isinstance(parent_matches, bool):
            return parent_matches
        return EqualsCondition(child, parent_hparam, parent_matches[0])

    def parents(self) -> set[str]:
        return {self.parent}


@dataclass(frozen=True)
class IsInstance(Rule):
    parent: str
    kind: type | tuple[type]

    def is_active(
        self,
        child: Hyperparameter,
        lookup: Callable[[str], Hyperparameter],
    ) -> bool | InCondition:
        parent_hparam = lookup(self.parent)
        parent_choices = _choices(parent_hparam)
        parent_matches = [
            choice
            for choice in parent_choices
            if isinstance(unwrap(choice), self.kind)
        ]
        if len(parent_matches) == 0:
            return False
        if len(parent_matches) == len(parent_choices):
            return True
        return InCondition(child, parent_hparam, parent_matches)

    def parents(self) -> set[str]:
        return {self.parent}


@dataclass(frozen=True)
class Not(Rule):
    parent: str
    value: Any

    def is_active(
        self,
        child: Hyperparameter,
        lookup: Callable[[str], Hyperparameter],
    ) -> bool | NotEqualsCondition:
        parent_hparam = lookup(self.parent)
        parent_matches = _choices_match(parent_hparam, {self.value})
        if isinstance(parent_matches, bool):
            return not parent_matches
        return NotEqualsCondition(child, parent_hparam, parent_matches[0])

    def parents(self) -> set[str]:
        return {self.parent}
