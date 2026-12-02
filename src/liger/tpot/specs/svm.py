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
from types import MappingProxyType
from typing import Callable
from sklearn.svm import (
    LinearSVC,
    LinearSVR,
    SVC,
    SVR,
)
from liger.tpot.spaces import (
    Derived,
    Field,
    In,
    Is,
    Gate,
    Not,
    Spec,
    DEFAULT,
    RANDOM_STATE,
)


@dataclass(frozen=True, kw_only=True)
class LinearSVCSpec(Spec):
    estimator_cls = LinearSVC
    gates = MappingProxyType({
        "penalty": Gate(Is("multi_class", "ovr")),
        "loss": Gate(Not("penalty", "l1") & Is("multi_class", "ovr")),
        "dual": Gate(Is("multi_class", "ovr")),
        "intercept_scaling": Gate(Is("fit_intercept", True)),
    })

    penalty: Field | str = DEFAULT
    loss: Field | str = DEFAULT
    dual: Field | bool | str = DEFAULT
    tol: Field | float = DEFAULT
    C: Field | float = DEFAULT
    multi_class: Field | str = DEFAULT
    fit_intercept: Field | bool = DEFAULT
    intercept_scaling: Field | float = DEFAULT
    class_weight: Field | str | dict | None = DEFAULT
    verbose: Field | int = DEFAULT
    random_state: Derived | int | None = RANDOM_STATE
    max_iter: Field | int = DEFAULT


@dataclass(frozen=True, kw_only=True)
class LinearSVRSpec(Spec):
    estimator_cls = LinearSVR
    gates = MappingProxyType({
        "intercept_scaling": Gate(Is("fit_intercept", True)),
    })

    epsilon: Field | float = DEFAULT
    tol: Field | float = DEFAULT
    C: Field | float = DEFAULT
    loss: Field | str = DEFAULT
    fit_intercept: Field | bool = DEFAULT
    intercept_scaling: Field | float = DEFAULT
    dual: Field | bool | str = DEFAULT
    verbose: Field | int = DEFAULT
    random_state: Derived | int | None = RANDOM_STATE
    max_iter: Field | int = DEFAULT


@dataclass(frozen=True, kw_only=True)
class SVCSpec(Spec):
    estimator_cls = SVC
    gates = MappingProxyType({
        "degree": Gate(In("kernel", frozenset({"poly"}))),
        "gamma": Gate(In("kernel", frozenset({"rbf", "poly", "sigmoid"}))),
        "coef0": Gate(In("kernel", frozenset({"poly", "sigmoid"}))),
        "break_ties": Gate(Is("decision_function_shape", "ovr")),
    })

    C: Field | float = DEFAULT
    kernel: Field | str | Callable = DEFAULT
    degree: Field | int = DEFAULT
    gamma: Field | float | str = DEFAULT
    coef0: Field | float = DEFAULT
    shrinking: Field | bool = DEFAULT
    tol: Field | float = DEFAULT
    cache_size: Field | float = DEFAULT
    class_weight: Field | str | dict | None = DEFAULT
    verbose: Field | bool = DEFAULT
    max_iter: Field | int = DEFAULT
    decision_function_shape: Field | str = DEFAULT
    break_ties: Field | bool = DEFAULT
    random_state: Derived | int | None = RANDOM_STATE


@dataclass(frozen=True, kw_only=True)
class SVRSpec(Spec):
    estimator_cls = SVR
    gates = MappingProxyType({
        "degree": Gate(Is("kernel", "poly")),
        "gamma": Gate(In("kernel", frozenset({"rbf", "poly", "sigmoid"}))),
        "coef0": Gate(In("kernel", frozenset({"poly", "sigmoid"}))),
    })

    kernel: Field | str | Callable = DEFAULT
    degree: Field | int = DEFAULT
    gamma: Field | float | str = DEFAULT
    coef0: Field | float = DEFAULT
    tol: Field | float = DEFAULT
    C: Field | float = DEFAULT
    epsilon: Field | float = DEFAULT
    shrinking: Field | bool = DEFAULT
    cache_size: Field | float = DEFAULT
    verbose: Field | bool = DEFAULT
    max_iter: Field | int = DEFAULT
