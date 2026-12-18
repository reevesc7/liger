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


from typing import Any
from collections.abc import Callable, Iterable, Mapping
import inspect
from functools import partial, singledispatch
from pathlib import Path
import numpy as np
import pandas as pd
from ._constants import ConfigTag
from .typing import Config, RawList, RawDict


def _attr_path(obj: Any) -> str:
    return f"{obj.__module__}.{obj.__qualname__}"


@singledispatch
def to_config(obj: Any) -> Config:
    assert hasattr(to_config, "__qualname__")
    raise TypeError(f"No {Config.__name__!r} encoder registered for "
        f"type '{type(obj).__module__}.{type(obj).__name__}'. "
        f"Type can be registered with\n'@{to_config.__qualname__}"
        f".register\ndef _(obj: {type(obj).__name__}) -> Config: ...'")


def instance_to_config(factory: Callable, *args, **kwargs) -> Config:
    config: dict[str, Any] = {ConfigTag.INSTANCE: _attr_path(factory)}
    if args:
        config[ConfigTag.ARGS] = args
    return to_config(config | kwargs)


def instance_init_args_to_config(obj: Any) -> Config:
    signature = inspect.signature(type(obj))
    return instance_to_config(type(obj), **{
        key: getattr(obj, key)
        for key in signature.parameters.keys()
        if key != "kwargs"
    })


@to_config.register(bool | int | float | str | None)
def _[VT: (bool, int, float, str, None)](obj: VT) -> VT:
    return obj


@to_config.register
def _(obj: Iterable) -> list[Config]:
    return [to_config(element) for element in obj]


@to_config.register
def _(obj: Mapping) -> dict[str, Config]:
    return {str(key): to_config(value) for key, value in obj.items()}


@to_config.register
def _(obj: Callable) -> dict[str, Config]:
    if hasattr(obj, "__qualname__"):
        return {ConfigTag.OBJECT: _attr_path(obj)}
    assert hasattr(to_config, "__qualname__")
    raise TypeError(f"No {Config!r} encoder registered for callable instance of"
        f"type '{type(obj).__module__}.{type(obj).__name__}'. "
        f"Type can be registered with\n'@{to_config.__qualname__}"
        f".register\ndef _(obj: {type(obj).__name__}) -> Config: ...'")


@to_config.register
def _(obj: partial) -> dict[str, Config]:
    func: dict[str, str] = {ConfigTag.PARTIAL: _attr_path(obj.func)}
    attrs: dict[str, Any] = {ConfigTag.ARGS: obj.args} if obj.args else {}
    config = to_config(attrs | obj.keywords)
    if not isinstance(config, dict):
        raise TypeError(
            f"Config should by type 'dict', but is type '{type(config).__name__!r}"
        )
    return func | config


@to_config.register
def _(obj: RawList) -> dict[str, Config]:
    return {ConfigTag.RAW: to_config(list(obj))}


@to_config.register
def _(obj: RawDict) -> dict[str, Config]:
    return {ConfigTag.RAW: to_config(dict(obj))}


@to_config.register
def _(obj: range) -> Config:
    return instance_to_config(range, obj.start, obj.stop, obj.step)


@to_config.register
def _(obj: Path) -> str:
    return str(obj.resolve())


@to_config.register
def _(obj: np.generic) -> Any:
    return obj.item()


@to_config.register
def _(obj: pd.RangeIndex) -> Config:
    return instance_to_config(type(obj), start=obj.start, stop=obj.stop, step=obj.step)


@to_config.register
def _(obj: pd.Index) -> Config:
    return instance_to_config(type(obj), data=obj.to_list(), name=obj.name)


@to_config.register
def _(obj: pd.Series) -> Config:
    return instance_to_config(
        type(obj),
        data=obj.to_list(),
        index=obj.index,
        name=obj.name,
    )


@to_config.register
def _(obj: pd.DataFrame) -> Config:
    return instance_to_config(
        type(obj),
        data=obj.to_numpy(),
        index=obj.index,
        columns=obj.columns,
    )
