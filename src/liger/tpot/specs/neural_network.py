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


from collections.abc import Sequence
from dataclasses import dataclass
from types import MappingProxyType

from cfgspec import DEFAULT, Field, Gate, Spec
from cfgspec.rules import Gt, In, Is
from numpy.typing import ArrayLike

from ._vocab import RANDOM_STATE


@dataclass(frozen=True, kw_only=True)
class MLPClassifierSpec(Spec):
    activations = MappingProxyType({
        "batch_size": Gate(In("solver", frozenset({"sgd", "adam"}))),
        "learning_rate": Gate(Is("solver", "sgd")),
        "learning_rate_init": Gate(In("solver", frozenset({"sgd", "adam"}))),
        "power_t": Gate(Is("solver", "sgd") & Is("learning_rate", "invscaling")),
        "shuffle": Gate(In("solver", frozenset({"sgd", "adam"}))),
        "random_state": Gate(In("solver", frozenset({"sgd", "adam"}))),
        "momentum": Gate(Is("solver", "sgd")),
        "nesterovs_momentum": Gate(Is("solver", "sgd") & Gt("momentum", 0.0)),
        "early_stopping": Gate(In("solver", frozenset({"sgd", "adam"}))),
        "validation_fraction": Gate(In("solver", frozenset({"sgd", "adam"}))
            & Is("early_stopping", True)),
        "beta_1": Gate(Is("solver", "adam")),
        "beta_2": Gate(Is("solver", "adam")),
        "epsilon": Gate(Is("solver", "adam")),
        "n_iter_no_change": Gate(In("solver", frozenset({"sgd", "adam"}))
            & Is("early_stopping", True)),
        "max_fun": Gate(Is("solver", "lbfgs")),
    })

    hidden_layer_sizes: Field | Sequence[Field | int] | ArrayLike = DEFAULT
    activation: Field | str = DEFAULT
    solver: Field | str = DEFAULT
    alpha: Field | float = DEFAULT
    batch_size: Field | int | str = DEFAULT
    learning_rate: Field | str = DEFAULT
    learning_rate_init: Field | float = DEFAULT
    power_t: Field | float = DEFAULT
    max_iter: Field | int = DEFAULT
    shuffle: Field | bool = DEFAULT
    random_state: Field | int | None = RANDOM_STATE
    tol: Field | float = DEFAULT
    verbose: Field | bool = DEFAULT
    warm_start: Field | bool = DEFAULT
    momentum: Field | float = DEFAULT
    nesterovs_momentum: Field | bool = DEFAULT
    early_stopping: Field | bool = DEFAULT
    validation_fraction: Field | float = DEFAULT
    beta_1: Field | float = DEFAULT
    beta_2: Field | float = DEFAULT
    epsilon: Field | float = DEFAULT
    n_iter_no_change: Field | int = DEFAULT
    max_fun: Field | int = DEFAULT


@dataclass(frozen=True, kw_only=True)
class MLPRegressorSpec(Spec):
    activations = MappingProxyType({
        "batch_size": Gate(In("solver", frozenset({"sgd", "adam"}))),
        "learning_rate": Gate(Is("solver", "sgd")),
        "learning_rate_init": Gate(In("solver", frozenset({"sgd", "adam"}))),
        "power_t": Gate(Is("solver", "sgd") & Is("learning_rate", "invscaling")),
        "shuffle": Gate(In("solver", frozenset({"sgd", "adam"}))),
        "random_state": Gate(In("solver", frozenset({"sgd", "adam"}))),
        "momentum": Gate(Is("solver", "sgd")),
        "nesterovs_momentum": Gate(Is("solver", "sgd") & Gt("momentum", 0.0)),
        "early_stopping": Gate(In("solver", frozenset({"sgd", "adam"}))),
        "validation_fraction": Gate(In("solver", frozenset({"sgd", "adam"}))
            & Is("early_stopping", True)),
        "beta_1": Gate(Is("solver", "adam")),
        "beta_2": Gate(Is("solver", "adam")),
        "epsilon": Gate(Is("solver", "adam")),
        "n_iter_no_change": Gate(In("solver", frozenset({"sgd", "adam"}))
            & Is("early_stopping", True)),
        "max_fun": Gate(Is("solver", "lbfgs")),
    })

    loss: Field | str = DEFAULT
    hidden_layer_sizes: Field | Sequence[Field | int] | ArrayLike = DEFAULT
    activation: Field | str = DEFAULT
    solver: Field | str = DEFAULT
    alpha: Field | float = DEFAULT
    batch_size: Field | int | str = DEFAULT
    learning_rate: Field | str = DEFAULT
    learning_rate_init: Field | float = DEFAULT
    power_t: Field | float = DEFAULT
    max_iter: Field | int = DEFAULT
    shuffle: Field | bool = DEFAULT
    random_state: Field | int | None = RANDOM_STATE
    tol: Field | float = DEFAULT
    verbose: Field | bool = DEFAULT
    warm_start: Field | bool = DEFAULT
    momentum: Field | float = DEFAULT
    nesterovs_momentum: Field | bool = DEFAULT
    early_stopping: Field | bool = DEFAULT
    validation_fraction: Field | float = DEFAULT
    beta_1: Field | float = DEFAULT
    beta_2: Field | float = DEFAULT
    epsilon: Field | float = DEFAULT
    n_iter_no_change: Field | int = DEFAULT
    max_fun: Field | int = DEFAULT
