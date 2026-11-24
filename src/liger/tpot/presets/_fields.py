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
from typing import (
    Any,
    Callable,
    Iterable,
    Mapping,
    Protocol,
    runtime_checkable
)
from ConfigSpace import Categorical, Float, Integer
from ConfigSpace.hyperparameters import Constant, Hyperparameter
from liger.tpot.search_space import SearchSpaceContext


@dataclass(frozen=True)
class ValueWrapper:
    value: Any


@dataclass(frozen=True)
class ComposedArg:
    name: str
    tags: tuple[str, ...]
    combine: Callable[..., Any]

    def keys(self) -> dict[str, str]:
        return {tag: _encode_tag(self.name, tag) for tag in self.tags}


@dataclass(frozen=True)
class Binding:
    hparams: tuple[Hyperparameter, ...] = ()
    composed_args: tuple[ComposedArg, ...] = ()


@runtime_checkable
class Field(Protocol):
    def bind(self, name: str, context: SearchSpaceContext, /) -> Binding: ...


@dataclass(frozen=True)
class Composed:
    parts: Mapping[str, Any]
    combine: Callable[..., Any]

    def bind(self, name: str, context: SearchSpaceContext) -> Binding:
        hparams: list[Hyperparameter] = []
        composed_args: list[ComposedArg] = []
        tags: list[str] = []
        for tag, part in self.parts.items():
            tagged_name = _encode_tag(name, tag)
            part_binding = as_field(part).bind(tagged_name, context)
            if len(part_binding.hparams) == 0:
                raise ValueError(f"{name!r} part {tag!r} must be non-default")
            hparams += part_binding.hparams
            composed_args += part_binding.composed_args
            tags.append(tag)
        composed_args.append(ComposedArg(name, tuple(tags), self.combine))
        return Binding(tuple(hparams), tuple(composed_args))


@dataclass(frozen=True)
class Const:
    value: Any

    def bind(self, name: str, _context: SearchSpaceContext) -> Binding:
        return Binding((Constant(name, ValueWrapper(self.value)),))


class Default:
    def bind(self, _name: str, _context: SearchSpaceContext) -> Binding:
        return Binding()


@dataclass(frozen=True)
class Derived:
    func: Callable[[SearchSpaceContext], Any]

    def __call__(self, context) -> Any:
        return self.func(context)

    def bind(self, name: str, context: SearchSpaceContext) -> Binding:
        return as_field(self.func(context)).bind(name, context)


@dataclass(frozen=True, slots=True)
class Searched:
    factory: Callable[..., Hyperparameter]
    kwargs: dict[str, Any]

    def __init__(self, factory: Callable[..., Hyperparameter], **kwargs: Any) -> None:
        if "name" in kwargs:
            raise TypeError("'name' is assigned by the builder")
        object.__setattr__(self, "factory", factory)
        object.__setattr__(self, "kwargs", dict(kwargs))

    def bind(self, name: str, context: SearchSpaceContext) -> Binding:
        kwargs = _resolve_value(self.kwargs, context)
        if self.factory is Categorical:
            kwargs["items"] = tuple(ValueWrapper(item) for item in kwargs["items"])
            default = kwargs.get("default")
            if default is not None:
                kwargs["default"] = ValueWrapper(default)
        return Binding((self.factory(name, **kwargs),))


@dataclass(frozen=True)
class AsSequence:
    kind: type

    def __call__(self, **parts: Any):
        return self.kind(parts[f"{index}"] for index in range(len(parts)))


DEFAULT = Default()
N_CLASSES = Derived(lambda c: c["n_classes"])
N_SAMPLES = Derived(lambda c: c["n_samples"])
N_FEATURES = Derived(lambda c: c["n_features"])
N_JOBS = Derived(lambda c: c["n_jobs"])
RANDOM_STATE = Derived(lambda c: c["random_state"])


def searched_c(items: tuple[Any | Derived, ...], **kwargs: Any) -> Searched:
    return Searched(Categorical, items=items, **kwargs)


def searched_f(
    bounds: tuple[float | Derived, float | Derived],
    **kwargs: Any,
) -> Searched:
    return Searched(Float, bounds=bounds, **kwargs)


def searched_i(bounds: tuple[int | Derived, int | Derived], **kwargs: Any) -> Searched:
    return Searched(Integer, bounds=bounds, **kwargs)


def _encode_tag(name: str, tag: str) -> str:
    return f"{name}_@{tag}"


def as_field(value: Any) -> Field:
    if isinstance(value, Field):
        return value
    if isinstance(value, (tuple, list)) and any(isinstance(el, Field) for el in value):
        return Composed({
            str(index): el
            for index, el in enumerate(value)
        }, AsSequence(type(value)))
    return Const(value)


def _rebuild(original: Any, items: Iterable[Any]) -> Any:
    items = list(items)
    if isinstance(original, tuple) and hasattr(original, "_fields"):
        return type(original)(*items)
    return type(original)(items)


def _resolve_value(value: Any, context: SearchSpaceContext) -> Any:
    if isinstance(value, Derived):
        return _resolve_value(value(context), context)
    if isinstance(value, Const):
        return value.value
    if isinstance(value, Field):
        raise TypeError("Cannot resolve value of field "
            f"{value!r}, type {type(value).__name__!r}")
    if isinstance(value, (tuple, list)):
        return _rebuild(value, (_resolve_value(v, context) for v in value))
    if isinstance(value, dict):
        return {key: _resolve_value(v, context) for key, v in value.items()}
    return value
