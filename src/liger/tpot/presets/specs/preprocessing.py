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
from typing import Any
from sklearn.preprocessing import (
    Binarizer,
    MaxAbsScaler,
    MinMaxScaler,
    Normalizer,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)
from liger.tpot.presets import RANDOM_STATE
from ._spec import Spec
from .typing import BField, FField, IField, SField, IExtract, DefT, DEFAULT


@dataclass(frozen=True, kw_only=True)
class BinarizerSpec(Spec):
    estimator_cls = Binarizer

    threshold: FField | DefT = DEFAULT


@dataclass(frozen=True, kw_only=True)
class MaxAbsScalerSpec(Spec):
    estimator_cls = MaxAbsScaler

    clip: BField | DefT = DEFAULT


def _min_max_scaler_hp_parser(hparams: dict[str, Any]) -> dict[str, Any]:
    parsed = dict(hparams)
    parsed["feature_range"] = (parsed.pop("feature_min"), parsed.pop("feature_max"))
    return parsed


@dataclass(frozen=True, kw_only=True)
class MinMaxScalerSpec(Spec):
    estimator_cls = MinMaxScaler
    hparam_parser = _min_max_scaler_hp_parser
    default_map = MappingProxyType({
        "feature_min": lambda p: p["feature_range"].default[0],
        "feature_max": lambda p: p["feature_range"].default[1],
    })

    feature_min: FField | DefT = DEFAULT
    feature_max: FField | DefT = DEFAULT
    clip: BField | DefT = DEFAULT


@dataclass(frozen=True, kw_only=True)
class NormalizerSpec(Spec):
    estimator_cls = Normalizer

    norm: SField | DefT = DEFAULT


@dataclass(frozen=True, kw_only=True)
class PowerTransformerSpec(Spec):
    estimator_cls = PowerTransformer

    method: SField | DefT = DEFAULT
    standardize: BField | DefT = DEFAULT


@dataclass(frozen=True, kw_only=True)
class QuantileTransformerSpec(Spec):
    estimator_cls = QuantileTransformer

    n_quantiles: IField | DefT = DEFAULT
    output_distribution: SField | DefT = DEFAULT
    ignore_implicit_zeros: BField | DefT = DEFAULT
    subsample: IField | DefT = DEFAULT
    random_state: IExtract | None = RANDOM_STATE


def _robust_scaler_hp_parser(hparams: dict[str, Any]) -> dict[str, Any]:
    parsed = dict(hparams)
    parsed["quantile_range"] = (parsed.pop("q_min"), parsed.pop("q_max"))
    return parsed


@dataclass(frozen=True, kw_only=True)
class RobustScalerSpec(Spec):
    estimator_cls = RobustScaler
    hparam_parser = _robust_scaler_hp_parser
    default_map = MappingProxyType({
        "q_min": lambda p: p["quantile_range"].default[0],
        "q_max": lambda p: p["quantile_range"].default[1],
    })

    with_centering: BField | DefT = DEFAULT
    with_scaling: BField | DefT = DEFAULT
    q_min: FField | DefT = DEFAULT
    q_max: FField | DefT = DEFAULT
    unit_variance: BField | DefT = DEFAULT


@dataclass(frozen=True, kw_only=True)
class StandarScalerSpec(Spec):
    estimator_cls = StandardScaler

    with_mean: BField | DefT = DEFAULT
    with_std: BField | DefT = DEFAULT
