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
from typing import Any, Callable#, Protocol, runtime_checkable
from liger.tpot.search_space import SearchSpaceContext


# @runtime_checkable
# class ContextValue(Protocol):
#     def __call__(self, context: SearchSpaceContext) -> Any: ...


@dataclass(frozen=True, slots=True)
class Derived:
    func: Callable[[SearchSpaceContext], Any]

    def __call__(self, context: SearchSpaceContext):
        return self.func(context)


# @dataclass(frozen=True, slots=True)
# class Extracted(ContextValue):
#     key: str
#
#     def __call__(self, context: SearchSpaceContext):
#         return context[self.key]


N_CLASSES = Derived(lambda c: c["n_classes"])
N_SAMPLES = Derived(lambda c: c["n_samples"])
N_FEATURES = Derived(lambda c: c["n_features"])
N_JOBS = Derived(lambda c: c["n_jobs"])
RANDOM_STATE = Derived(lambda c: c["random_state"])
# N_CLASSES = Extracted("n_classes")
# N_SAMPLES = Extracted("n_samples")
# N_FEATURES = Extracted("n_features")
# N_JOBS = Extracted("n_jobs")
# RANDOM_STATE = Extracted("random_state")


def resolve_value(value: Any, context: SearchSpaceContext) -> Any:
    if isinstance(value, Derived):
        return value(context)
    if isinstance(value, (tuple, list)):
        return type(value)(resolve_value(v, context) for v in value)
    return value
